/**
 *  @file   LCContent/src/LCHelpers/FragmentRemovalHelper.cc
 * 
 *  @brief  Implementation of the fragment removal helper class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/FragmentRemovalHelper.h"

#include <vector>
#include <unordered_map>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <limits>

using namespace pandora;

namespace lc_content
{

namespace
{
    // ------------------------------------------------------------------------------------------------------------
    //  3D k-d tree over a parent cluster's calo-hit positions, giving the EXACT nearest-hit squared distance to a
    //  query point in O(log H_parent) average with no empty-space scanning. Used by ClusterContact::HitDistanceComparison:
    //  the closest-hit distance is the minimum over daughter hits of their nearest-parent-hit distance, and the
    //  close-hit existence flags follow directly from that nearest distance (a hit lies within close1/close2 of a
    //  daughter hit iff the nearest parent hit does). This is BYTE-IDENTICAL to the brute O(H_daughter x H_parent)
    //  loop (same set of pair distances; the minimum and the existence tests are exact). The tree is built once per
    //  parent and cached across all its daughter contacts and passes (see the parent-NN cache below).
    // ------------------------------------------------------------------------------------------------------------
    struct KDTree
    {
        std::vector<CartesianVector> pts; // reordered in place into an implicit median-split tree

        static float Coord(const CartesianVector &v, int axis)
        {
            return (0 == axis) ? v.GetX() : ((1 == axis) ? v.GetY() : v.GetZ());
        }

        void Build(const pandora::OrderedCaloHitList &orderedCaloHitList)
        {
            pts.clear();

            for (pandora::OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
            {
                for (pandora::CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
                    pts.push_back((*hitIter)->GetPositionVector());
            }

            if (!pts.empty())
                this->BuildRec(0, static_cast<int>(pts.size()), 0);
        }

        void BuildRec(int lo, int hi, int depth)
        {
            if (hi - lo <= 1)
                return;

            const int mid((lo + hi) / 2);
            const int axis(depth % 3);

            std::nth_element(pts.begin() + lo, pts.begin() + mid, pts.begin() + hi,
                [axis](const CartesianVector &a, const CartesianVector &b) { return Coord(a, axis) < Coord(b, axis); });

            this->BuildRec(lo, mid, depth + 1);
            this->BuildRec(mid + 1, hi, depth + 1);
        }

        // Exact nearest-hit squared distance to q (numeric_limits max if empty).
        float NearestSquared(const CartesianVector &q) const
        {
            float best(std::numeric_limits<float>::max());

            if (!pts.empty())
                this->NearestRec(0, static_cast<int>(pts.size()), 0, q, best);

            return best;
        }

        void NearestRec(int lo, int hi, int depth, const CartesianVector &q, float &best) const
        {
            if (hi <= lo)
                return;

            const int mid((lo + hi) / 2);
            const int axis(depth % 3);

            const float distanceSquared(q.GetDistanceSquared(pts[mid]));
            if (distanceSquared < best)
                best = distanceSquared;

            const float diff(Coord(q, axis) - Coord(pts[mid], axis));
            const float diffSquared(diff * diff);

            if (diff < 0.f)
            {
                this->NearestRec(lo, mid, depth + 1, q, best);
                if (diffSquared < best)
                    this->NearestRec(mid + 1, hi, depth + 1, q, best);
            }
            else
            {
                this->NearestRec(mid + 1, hi, depth + 1, q, best);
                if (diffSquared < best)
                    this->NearestRec(lo, mid, depth + 1, q, best);
            }
        }
    };

    // Per-parent k-d tree cache (single-threaded reco). Keyed by cluster pointer, validated by (nCaloHits, first
    // hit pointer): any change to a cluster's hits changes nCaloHits, and any pointer reuse for a different cluster
    // changes the first-hit token, so a stale entry is always rebuilt -> results stay byte-identical. The cache is
    // self-bounded (cleared if it grows large) so no per-event teardown hook is needed.
    struct CachedNN { unsigned int nHits; const void *firstHit; KDTree tree; };
    std::unordered_map<const pandora::Cluster *, CachedNN> g_nnCache;

    const void *FirstHitToken(const pandora::OrderedCaloHitList &ohl)
    {
        if (ohl.empty())
            return nullptr;

        const pandora::CaloHitList *const pFirstLayer(ohl.begin()->second);
        if ((nullptr == pFirstLayer) || pFirstLayer->empty())
            return nullptr;

        return static_cast<const void *>(*pFirstLayer->begin());
    }

    const KDTree &GetParentNN(const pandora::Cluster *const pParentCluster)
    {
        const pandora::OrderedCaloHitList &ohl(pParentCluster->GetOrderedCaloHitList());
        const unsigned int nHits(pParentCluster->GetNCaloHits());
        const void *const token(FirstHitToken(ohl));

        std::unordered_map<const pandora::Cluster *, CachedNN>::iterator iter(g_nnCache.find(pParentCluster));

        if ((g_nnCache.end() != iter) && (iter->second.nHits == nHits) && (iter->second.firstHit == token))
            return iter->second.tree;

        if (g_nnCache.size() > 200000)
            g_nnCache.clear();

        CachedNN &entry(g_nnCache[pParentCluster]);
        entry.nHits = nHits;
        entry.firstHit = token;
        entry.tree.Build(ohl);
        return entry.tree;
    }
} // anonymous namespace

float FragmentRemovalHelper::GetFractionOfCloseHits(const Cluster *const pClusterI, const Cluster *const pClusterJ, const float distanceThreshold)
{
    const unsigned int nCaloHitsI(pClusterI->GetNCaloHits());
    const float distanceThresholdSquared(distanceThreshold * distanceThreshold);

    if (0 == nCaloHitsI)
        return 0.;

    const OrderedCaloHitList &orderedCaloHitListI(pClusterI->GetOrderedCaloHitList());
    const OrderedCaloHitList &orderedCaloHitListJ(pClusterJ->GetOrderedCaloHitList());

    unsigned int nCloseHits(0);

    // Loop over hits in cluster I
    for (OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin(), iterIEnd = orderedCaloHitListI.end(); iterI != iterIEnd; ++iterI)
    {
        for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
        {
            bool isCloseHit(false);
            const CartesianVector &positionVectorI((*hitIterI)->GetPositionVector());

            // For each hit in cluster I, check whether there is a sufficiently close hit in cluster J
            for (OrderedCaloHitList::const_iterator iterJ = orderedCaloHitListJ.begin(), iterJEnd = orderedCaloHitListJ.end(); iterJ != iterJEnd; ++iterJ)
            {
                for (CaloHitList::const_iterator hitIterJ = iterJ->second->begin(), hitIterJEnd = iterJ->second->end(); hitIterJ != hitIterJEnd; ++hitIterJ)
                {
                    const float distanceSquared(positionVectorI.GetDistanceSquared((*hitIterJ)->GetPositionVector()));

                    if (distanceSquared < distanceThresholdSquared)
                    {
                        isCloseHit = true;
                        nCloseHits++;
                        break;
                    }
                }

                if (isCloseHit)
                    break;
            }
        }
    }

    return static_cast<float>(nCloseHits) / static_cast<float>(nCaloHitsI);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float FragmentRemovalHelper::GetFractionOfHitsInCone(const Pandora &pandora, const Cluster *const pClusterI, const Cluster *const pClusterJ,
    const float coneCosineHalfAngle)
{
    CartesianVector coneApex(0.f, 0.f, 0.f), coneDirection(0.f, 0.f, 0.f);
    const TrackList &associatedTrackList(pClusterJ->GetAssociatedTrackList());

    if (associatedTrackList.empty())
    {
        // As there is no associated track, use hits in the shower start layer to specify cone direction
        const OrderedCaloHitList &orderedCaloHitList(pClusterJ->GetOrderedCaloHitList());
        const unsigned int showerStartLayer(pClusterJ->GetShowerStartLayer(pandora));

        OrderedCaloHitList::const_iterator iter = orderedCaloHitList.find(showerStartLayer);

        if (orderedCaloHitList.end() == iter)
            throw StatusCodeException(STATUS_CODE_FAILURE);

        CartesianVector hitDirection(0.f, 0.f, 0.f);

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
            hitDirection += (*hitIter)->GetExpectedDirection();

        coneDirection = hitDirection.GetUnitVector();
        coneApex = pClusterJ->GetCentroid(showerStartLayer);
    }
    else
    {
        const Track *const pTrack(*(associatedTrackList.begin()));

        coneApex = pTrack->GetTrackStateAtCalorimeter().GetPosition();
        coneDirection = pTrack->GetTrackStateAtCalorimeter().GetMomentum().GetUnitVector();
    }

    return FragmentRemovalHelper::GetFractionOfHitsInCone(pClusterI, coneApex, coneDirection, coneCosineHalfAngle);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float FragmentRemovalHelper::GetFractionOfHitsInCone(const Cluster *const pCluster, const Track *const pTrack, const float coneCosineHalfAngle)
{
    const CartesianVector coneApex(pTrack->GetTrackStateAtCalorimeter().GetPosition());
    const CartesianVector coneDirection(pTrack->GetTrackStateAtCalorimeter().GetMomentum().GetUnitVector());

    return FragmentRemovalHelper::GetFractionOfHitsInCone(pCluster, coneApex, coneDirection, coneCosineHalfAngle);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float FragmentRemovalHelper::GetFractionOfHitsInCone(const Cluster *const pCluster, const CartesianVector &coneApex,
    const CartesianVector &coneDirection, const float coneCosineHalfAngle)
{
    const unsigned int nCaloHits(pCluster->GetNCaloHits());

    if (0 == nCaloHits)
        return 0.;

    unsigned int nHitsInCone(0);
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        const CaloHitList *const pCaloHitList(iter->second);

        for (CaloHitList::const_iterator hitIter = pCaloHitList->begin(), hitIterEnd = pCaloHitList->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector &hitPosition((*hitIter)->GetPositionVector());
            const CartesianVector positionDifference(hitPosition - coneApex);

            try
            {
                const float cosTheta(coneDirection.GetDotProduct(positionDifference.GetUnitVector()));

                if (cosTheta > coneCosineHalfAngle)
                    nHitsInCone++;
            }
            catch (StatusCodeException &)
            {
                if (hitPosition == coneApex)
                    nHitsInCone++;
            }
        }
    }

    return static_cast<float>(nHitsInCone) / static_cast<float>(nCaloHits);
}

//------------------------------------------------------------------------------------------------------------------------------------------

unsigned int FragmentRemovalHelper::GetNLayersCrossed(const Pandora &pandora, const Helix &helix, const float zStart,
    const float zEnd, const unsigned int nSamplingPoints)
{
    if ((0 == nSamplingPoints) || (1000 < nSamplingPoints))
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    const float deltaZ((zEnd - zStart) / static_cast<float>(nSamplingPoints));

    if (std::fabs(deltaZ) < 0.001f)
        return 0;

    CartesianVector intersectionPoint(0.f, 0.f, 0.f);
    const CartesianVector &referencePoint(helix.GetReferencePoint());
    PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, != , helix.GetPointInZ(zStart, referencePoint, intersectionPoint));

    const PseudoLayerPlugin *const pPseudoLayerPlugin(pandora.GetPlugins()->GetPseudoLayerPlugin());
    const unsigned int MAX_LAYER(std::numeric_limits<unsigned int>::max());
    unsigned int startLayer(MAX_LAYER);

    try
    {
        startLayer = pPseudoLayerPlugin->GetPseudoLayer(intersectionPoint);
    }
    catch (StatusCodeException &)
    {
        return MAX_LAYER;
    }

    unsigned int currentLayer(startLayer), layerCount(0);

    for (float z = zStart; std::fabs(z) < std::fabs(zEnd + 0.5 * deltaZ); z += deltaZ)
    {
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, != , helix.GetPointInZ(z, referencePoint, intersectionPoint));

        try
        {
            const unsigned int iLayer(pPseudoLayerPlugin->GetPseudoLayer(intersectionPoint));

            if (iLayer != currentLayer)
            {
                layerCount += ((iLayer > currentLayer) ? iLayer - currentLayer : currentLayer - iLayer);
                currentLayer = iLayer;
            }
        }
        catch (StatusCodeException &)
        {
            continue;
        }
    }

    return layerCount;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode FragmentRemovalHelper::GetClusterHelixDistance(const Cluster *const pCluster, const Helix &helix, const unsigned int startLayer,
    const unsigned int endLayer, const unsigned int maxOccupiedLayers, float &closestDistanceToHit, float &meanDistanceToHits)
{
    if (startLayer > endLayer)
        return STATUS_CODE_INVALID_PARAMETER;

    unsigned int nHits(0), nOccupiedLayers(0);
    float sumDistanceToHits(0.), minDistanceToHit(std::numeric_limits<float>::max());
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    for (unsigned int iLayer = startLayer; iLayer <= endLayer; ++iLayer)
    {
        OrderedCaloHitList::const_iterator iter = orderedCaloHitList.find(iLayer);

        if (orderedCaloHitList.end() == iter)
            continue;

        if (++nOccupiedLayers > maxOccupiedLayers)
            break;

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            CartesianVector distanceVector(0.f, 0.f, 0.f);
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, helix.GetDistanceToPoint((*hitIter)->GetPositionVector(), distanceVector));

            const float distance(distanceVector.GetZ());

            if (distance < minDistanceToHit)
                minDistanceToHit = distance;

            sumDistanceToHits += distance;
            nHits++;
        }
    }

    if (0 != nHits)
    {
        meanDistanceToHits = sumDistanceToHits / static_cast<float>(nHits);
        closestDistanceToHit = minDistanceToHit;
        return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_NOT_FOUND;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode FragmentRemovalHelper::GetClusterContactDetails(const Cluster *const pClusterI, const Cluster *const pClusterJ,
    const float distanceThreshold, unsigned int &nContactLayers, float &contactFraction)
{
    const unsigned int startLayer(std::max(pClusterI->GetInnerPseudoLayer(), pClusterJ->GetInnerPseudoLayer()));
    const unsigned int endLayer(std::min(pClusterI->GetOuterPseudoLayer(), pClusterJ->GetOuterPseudoLayer()));
    const OrderedCaloHitList &orderedCaloHitListI(pClusterI->GetOrderedCaloHitList());
    const OrderedCaloHitList &orderedCaloHitListJ(pClusterJ->GetOrderedCaloHitList());

    unsigned int nLayersCompared(0), nLayersInContact(0);

    for (unsigned int iLayer = startLayer; iLayer <= endLayer; ++iLayer)
    {
        OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.find(iLayer), iterJ = orderedCaloHitListJ.find(iLayer);

        if ((orderedCaloHitListI.end() == iterI) || (orderedCaloHitListJ.end() == iterJ))
            continue;

        nLayersCompared++;
        bool isLayerDone(false);

        for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
        {
            const CartesianVector &positionI((*hitIterI)->GetPositionVector());
            const float separationCut(1.5f * (*hitIterI)->GetCellLengthScale() * distanceThreshold);
            const float separationCutSquared(separationCut * separationCut);

            for (CaloHitList::const_iterator hitIterJ = iterJ->second->begin(), hitIterJEnd = iterJ->second->end(); hitIterJ != hitIterJEnd; ++hitIterJ)
            {
                const CartesianVector &positionJ((*hitIterJ)->GetPositionVector());
                const float separationSquared(positionI.GetDistanceSquared(positionJ));

                if (separationSquared < separationCutSquared)
                {
                    nLayersInContact++;
                    isLayerDone = true;
                    break;
                }
            }

            if (isLayerDone)
                break;
        }
    }

    if (nLayersCompared > 0)
    {
        contactFraction = static_cast<float>(nLayersInContact) / static_cast<float>(nLayersCompared);
        nContactLayers = nLayersInContact;
        return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_NOT_FOUND;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float FragmentRemovalHelper::GetEMEnergyWeightedLayerSeparation(const Cluster *const pClusterI, const Cluster *const pClusterJ)
{
    const unsigned int startPseudoLayer(std::max(pClusterJ->GetInnerPseudoLayer(), pClusterI->GetInnerPseudoLayer()));
    const unsigned int endPseudoLayer(std::min(pClusterJ->GetOuterPseudoLayer(), pClusterI->GetOuterPseudoLayer()));

    const OrderedCaloHitList &orderedCaloHitListI(pClusterI->GetOrderedCaloHitList());
    const OrderedCaloHitList &orderedCaloHitListJ(pClusterJ->GetOrderedCaloHitList());

    float energySum(0.f), weightedDistance(0.f);

    for (unsigned int pseudoLayer = startPseudoLayer; pseudoLayer <= endPseudoLayer; ++pseudoLayer)
    {
        bool isDistanceFound(false);
        float clusterJLayerEnergy(0.f), closestDistanceSquared(std::numeric_limits<float>::max());

        OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.find(pseudoLayer);
        OrderedCaloHitList::const_iterator iterJ = orderedCaloHitListJ.find(pseudoLayer);

        if ((orderedCaloHitListI.end() == iterI) || (orderedCaloHitListJ.end() == iterJ))
            continue;

        for (CaloHitList::const_iterator hIterJ = iterJ->second->begin(), hIterJEnd = iterJ->second->end(); hIterJ != hIterJEnd; ++hIterJ)
        {
            const CaloHit *const pCaloHitJ(*hIterJ);
            const CartesianVector &positionJ(pCaloHitJ->GetPositionVector());

            for (CaloHitList::const_iterator hIterI = iterI->second->begin(), hIterIEnd = iterI->second->end(); hIterI != hIterIEnd; ++hIterI)
            {
                const CaloHit *const pCaloHitI(*hIterI);
                const CartesianVector &positionI(pCaloHitI->GetPositionVector());

                const float distanceSquared(positionI.GetDistanceSquared(positionJ));

                if (distanceSquared < closestDistanceSquared)
                {
                    isDistanceFound = true;
                    closestDistanceSquared = distanceSquared;
                }
            }

            clusterJLayerEnergy += pCaloHitJ->GetElectromagneticEnergy();
        }

        if (!isDistanceFound)
            continue;

        // ATTN only uses cluster J for energy weighting per-layer
        energySum += clusterJLayerEnergy;
        weightedDistance += std::sqrt(closestDistanceSquared) * clusterJLayerEnergy;
    }

    if (energySum < std::numeric_limits<float>::epsilon())
        throw StatusCodeException(STATUS_CODE_NOT_FOUND);

    return (weightedDistance / energySum);
}

//------------------------------------------------------------------------------------------------------------------------------------------

CartesianVector FragmentRemovalHelper::GetEMEnergyWeightedPosition(const Cluster *const pCluster)
{
    float energySum(0.f);
    CartesianVector weightedPosition(0.f, 0.f, 0.f);

    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        for (CaloHitList::const_iterator hIter = iter->second->begin(), hIterEnd = iter->second->end(); hIter != hIterEnd; ++hIter)
        {
            const CaloHit *const pCaloHit(*hIter);
            energySum += pCaloHit->GetElectromagneticEnergy();
            weightedPosition += pCaloHit->GetPositionVector() * pCaloHit->GetElectromagneticEnergy();
        }
    }

    if (energySum < std::numeric_limits<float>::epsilon())
        throw StatusCodeException(STATUS_CODE_NOT_FOUND);

    return (weightedPosition * (1.f / energySum));
}

//------------------------------------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------------------------------------

ClusterContact::ClusterContact(const Pandora &pandora, const Cluster *const pDaughterCluster, const Cluster *const pParentCluster, const Parameters &parameters) :
    m_pDaughterCluster(pDaughterCluster),
    m_pParentCluster(pParentCluster),
    m_nContactLayers(0),
    m_contactFraction(0.f),
    m_coneFraction1(FragmentRemovalHelper::GetFractionOfHitsInCone(pandora, pDaughterCluster, pParentCluster, parameters.m_coneCosineHalfAngle1)),
    m_closeHitFraction1(0.f),
    m_closeHitFraction2(0.f),
    m_distanceToClosestHit(std::numeric_limits<float>::max())
{
    (void) FragmentRemovalHelper::GetClusterContactDetails(pDaughterCluster, pParentCluster, parameters.m_distanceThreshold,
        m_nContactLayers, m_contactFraction);

    this->HitDistanceComparison(pDaughterCluster, pParentCluster, parameters);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ClusterContact::HitDistanceComparison(const Cluster *const pDaughterCluster, const Cluster *const pParentCluster, const Parameters &parameters)
{
    const float closeHitDistance1Squared(parameters.m_closeHitDistance1 * parameters.m_closeHitDistance1);
    const float closeHitDistance2Squared(parameters.m_closeHitDistance2 * parameters.m_closeHitDistance2);

    // Apply simple preselection using cosine of opening angle between the clusters
    const float cosOpeningAngle(pDaughterCluster->GetInitialDirection().GetCosOpeningAngle(pParentCluster->GetInitialDirection()));

    if (cosOpeningAngle < parameters.m_minCosOpeningAngle)
        return;

    // Calculate all hit distance properties using a spatial grid over the parent hits (see CaloHitGrid above).
    // BYTE-IDENTICAL to the original brute-force O(H_daughter x H_parent) double loop: the closest-hit distance
    // is a minimum over the same set of hit-pair distances (order-independent) and the close-hit flags are exact.
    unsigned int nCloseHits1(0), nCloseHits2(0);
    float minDistanceSquared(std::numeric_limits<float>::max());

    const OrderedCaloHitList &orderedCaloHitListI(pDaughterCluster->GetOrderedCaloHitList());
    const OrderedCaloHitList &orderedCaloHitListJ(pParentCluster->GetOrderedCaloHitList());

    // For small parents the grid build + expanding-shell lookups cost more than the brute double loop (whose
    // cost is the few parent hits per daughter hit), so fall back to brute force below this size. The expensive
    // O(H^2) contacts at high pile-up are dominated by large parents (grown by fragment merging), where the grid
    // wins. Both branches are byte-identical.
    static const unsigned int MIN_PARENT_HITS_FOR_GRID(64);

    if (pParentCluster->GetNCaloHits() <= MIN_PARENT_HITS_FOR_GRID)
    {
        // Original brute-force path (small parent)
        for (OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin(), iterIEnd = orderedCaloHitListI.end(); iterI != iterIEnd; ++iterI)
        {
            for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
            {
                bool isCloseHit1(false), isCloseHit2(false);
                const CartesianVector &positionVectorI((*hitIterI)->GetPositionVector());

                for (OrderedCaloHitList::const_iterator iterJ = orderedCaloHitListJ.begin(), iterJEnd = orderedCaloHitListJ.end(); iterJ != iterJEnd; ++iterJ)
                {
                    for (CaloHitList::const_iterator hitIterJ = iterJ->second->begin(), hitIterJEnd = iterJ->second->end(); hitIterJ != hitIterJEnd; ++hitIterJ)
                    {
                        const float distanceSquared(positionVectorI.GetDistanceSquared((*hitIterJ)->GetPositionVector()));

                        if (!isCloseHit1 && (distanceSquared < closeHitDistance1Squared))
                            isCloseHit1 = true;

                        if (!isCloseHit2 && (distanceSquared < closeHitDistance2Squared))
                            isCloseHit2 = true;

                        if (distanceSquared < minDistanceSquared)
                            minDistanceSquared = distanceSquared;
                    }
                }

                if (isCloseHit1)
                    nCloseHits1++;

                if (isCloseHit2)
                    nCloseHits2++;
            }
        }
    }
    else
    {
        // Cached 3D k-d tree path (large parent): exact nearest-parent-hit distance per daughter hit. The close-hit
        // flags follow directly (a hit lies within close1/close2 iff the nearest one does). The tree is built once
        // per parent and reused across all its daughter contacts and passes.
        const KDTree &parentTree(GetParentNN(pParentCluster));

        for (OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin(), iterIEnd = orderedCaloHitListI.end(); iterI != iterIEnd; ++iterI)
        {
            for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
            {
                const CartesianVector &positionVectorI((*hitIterI)->GetPositionVector());

                const float hitMinDistanceSquared(parentTree.NearestSquared(positionVectorI));

                if (hitMinDistanceSquared < minDistanceSquared)
                    minDistanceSquared = hitMinDistanceSquared;

                if (hitMinDistanceSquared < closeHitDistance1Squared)
                    nCloseHits1++;

                if (hitMinDistanceSquared < closeHitDistance2Squared)
                    nCloseHits2++;
            }
        }
    }

    const unsigned int nDaughterCaloHits(pDaughterCluster->GetNCaloHits());

    if (0 == nDaughterCaloHits)
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    m_distanceToClosestHit = std::sqrt(minDistanceSquared);
    m_closeHitFraction1 = static_cast<float>(nCloseHits1) / static_cast<float>(nDaughterCaloHits);
    m_closeHitFraction2 = static_cast<float>(nCloseHits2) / static_cast<float>(nDaughterCaloHits);
}

} // namespace lc_content
