/**
 *  @file   LCContent/src/LCTopologicalAssociation/ConeBasedMergingAlgorithm.cc
 * 
 *  @brief  Implementation of the cone based merging algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/ConeBasedMergingAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace pandora;

namespace lc_content
{

ConeBasedMergingAlgorithm::ConeBasedMergingAlgorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minHitsInCluster(6),
    m_minLayersToShowerStart(4),
    m_minConeFraction(0.5f),
    m_maxInnerLayerSeparation(1000.f),
    m_maxInnerLayerSeparationNoTrack(250.f),
    m_coneCosineHalfAngle(0.9f),
    m_minDaughterHadronicEnergy(1.f),
    m_maxTrackClusterChi(2.5f),
    m_maxTrackClusterDChi2(1.f),
    m_minCosConeAngleWrtRadial(0.25f),
    m_cosConeAngleWrtRadialCut1(0.5f),
    m_minHitSeparationCut1(std::sqrt(1000.f)),
    m_cosConeAngleWrtRadialCut2(0.75f),
    m_minHitSeparationCut2(std::sqrt(1500.f))
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeBasedMergingAlgorithm::Run()
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RunDaughterAlgorithm(*this, m_trackClusterAssociationAlgName));

    const ClusterList *pCurrentClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pCurrentClusterList));
    if (pCurrentClusterList->size() < 2u)
    {
        // The reference still calls CanMergeCluster (which fills the Cluster photon-id cache) for a lone cluster
        for (ClusterList::const_iterator iter = pCurrentClusterList->begin(), iterEnd = pCurrentClusterList->end(); iter != iterEnd; ++iter)
        {
            if ((*iter)->GetNCaloHits() >= m_minHitsInCluster)
                (void) ClusterHelper::CanMergeCluster(this->GetPandora(), *iter, m_canMergeMinMipFraction, m_canMergeMaxRms);
        }
        return STATUS_CODE_SUCCESS;
    }

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->PrepareClustersFast());

    if ((m_daughterVector.size() < 2u) || m_parents.empty())
        return STATUS_CODE_SUCCESS;

    const size_t nDaughters(m_daughterVector.size());
    if (m_daughterSpheres.size() < nDaughters)
        m_daughterSpheres.resize(nDaughters, std::make_pair(CartesianVector(0.f, 0.f, 0.f), 0.f));
    m_daughterSphereValid.assign(nDaughters, 0u);

    std::sort(m_parents.begin(), m_parents.end(), [](const ParentConeEntry &lhs, const ParentConeEntry &rhs) -> bool
    {
        return (lhs.pCluster < rhs.pCluster);
    });
    std::sort(m_parents.begin(), m_parents.end(), [](const ParentConeEntry &lhs, const ParentConeEntry &rhs) -> bool
    {
        return SortingHelper::SortClustersByNHits(lhs.pCluster, rhs.pCluster);
    });

    const float maxInnerSepSlack(m_maxInnerLayerSeparation * 1.0001f + 1e-2f);
    const float maxInnerSepSlackSq(maxInnerSepSlack * maxInnerSepSlack);
    const float maxNoTrackSlack(m_maxInnerLayerSeparationNoTrack * 1.0001f + 1e-2f);
    const float maxNoTrackSlackSq(maxNoTrackSlack * maxNoTrackSlack);
    const float tanHalfAngle((m_coneCosineHalfAngle > 1.e-4f) ?
        (std::sqrt(std::max(0.f, 1.f - m_coneCosineHalfAngle * m_coneCosineHalfAngle)) / m_coneCosineHalfAngle) : 1.e6f);

    const Pandora &pandora(this->GetPandora());
    const size_t nParents(m_parents.size());

    std::vector<size_t> pendingParentRefresh;

    for (size_t dRev = nDaughters; dRev > 0u; --dRev)
    {
        const size_t dIdx(dRev - 1u);
        const Cluster *const pDaughterCluster(m_daughterVector[dIdx]);

        if (NULL == pDaughterCluster)
            continue;

        if (!ClusterHelper::CanMergeCluster(pandora, pDaughterCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
            continue;

        // Refresh parents enlarged by earlier merges (mipFitResult stays constant just as in parentFitResultMap). The
        // CanMergeCluster call fills the Cluster photon-id cache, so it is made here, where the reference makes it.
        if (!pendingParentRefresh.empty())
        {
            for (size_t pendIdx = 0u, nPend = pendingParentRefresh.size(); pendIdx < nPend; ++pendIdx)
            {
                ParentConeEntry &pendPe(m_parents[pendingParentRefresh[pendIdx]]);
                if (0u == pendPe.alive)
                    continue;

                const Cluster *const pPendCluster(pendPe.pCluster);
                pendPe.canMerge = ClusterHelper::CanMergeCluster(pandora, pPendCluster, m_canMergeMinMipFraction, m_canMergeMaxRms) ? 1u : 0u;
                if (0u != pendPe.canMerge)
                {
                    pendPe.showerStartLayer = pPendCluster->GetShowerStartLayer(pandora);
                    pendPe.innerCentroid = pPendCluster->GetCentroid(pPendCluster->GetInnerPseudoLayer());
                    pendPe.noTracks = pPendCluster->GetAssociatedTrackList().empty() ? 1u : 0u;
                    pendPe.coneReady = 0u;
                }
            }
            pendingParentRefresh.clear();
        }

        int bestParentIdx(-1);
        float bestParentClusterEnergy(0.f);
        float highestConeFraction(m_minConeFraction);

        const unsigned int daughterInnerLayer(pDaughterCluster->GetInnerPseudoLayer());
        const CartesianVector daughterInnerLayerCentroid(pDaughterCluster->GetCentroid(daughterInnerLayer));

        for (size_t pIdx = 0u; pIdx < nParents; ++pIdx)
        {
            ParentConeEntry &pe(m_parents[pIdx]);
            if (0u == pe.alive)
                continue;

            const Cluster *const pParentCluster(pe.pCluster);
            if (pDaughterCluster == pParentCluster)
                continue;

            if (0u == pe.canMerge)
                continue;

            if (daughterInnerLayer < pe.showerStartLayer)
                continue;

            const CartesianVector innerDiff(pe.innerCentroid - daughterInnerLayerCentroid);
            const float innerSepSq(innerDiff.GetMagnitudeSquared());

            if (innerSepSq > maxInnerSepSlackSq)
                continue;

            const bool noTracks(0u != pe.noTracks);
            if (noTracks && (innerSepSq > maxNoTrackSlackSq))
                continue;

            const float innerLayerSeparation(std::sqrt(innerSepSq));
            if (innerLayerSeparation > m_maxInnerLayerSeparation)
                continue;

            if (noTracks && (innerLayerSeparation > m_maxInnerLayerSeparationNoTrack))
                continue;

            const float fractionInCone(this->GetFractionInConeFast(pe, dIdx, pDaughterCluster, tanHalfAngle));
            const float parentClusterEnergy(pParentCluster->GetHadronicEnergy());

            if ((fractionInCone > highestConeFraction) || ((fractionInCone == highestConeFraction) && (parentClusterEnergy > bestParentClusterEnergy)))
            {
                highestConeFraction = fractionInCone;
                bestParentIdx = static_cast<int>(pIdx);
                bestParentClusterEnergy = parentClusterEnergy;
            }
        }

        if (bestParentIdx < 0)
            continue;

        ParentConeEntry &bestPe(m_parents[static_cast<size_t>(bestParentIdx)]);
        const Cluster *const pBestParentCluster(bestPe.pCluster);

        float trackEnergySum(0.);
        const TrackList &trackList(pBestParentCluster->GetAssociatedTrackList());

        for (TrackList::const_iterator trackIter = trackList.begin(), trackIterEnd = trackList.end(); trackIter != trackIterEnd; ++trackIter)
            trackEnergySum += (*trackIter)->GetEnergyAtDca();

        if (trackEnergySum > 0.)
        {
            const float hadronicEnergyResolution(PandoraContentApi::GetSettings(*this)->GetHadronicEnergyResolution());
            const float sigmaE(hadronicEnergyResolution * trackEnergySum / std::sqrt(trackEnergySum));

            if (sigmaE < std::numeric_limits<float>::epsilon())
                return STATUS_CODE_FAILURE;

            const float clusterEnergySum = (pBestParentCluster->GetHadronicEnergy() + pDaughterCluster->GetHadronicEnergy());

            const float chi((clusterEnergySum - trackEnergySum) / sigmaE);
            const float chi0((pBestParentCluster->GetHadronicEnergy() - trackEnergySum) / sigmaE);

            if (pDaughterCluster->GetHadronicEnergy() > m_minDaughterHadronicEnergy)
            {
                if ((chi > m_maxTrackClusterChi) || ((chi * chi - chi0 * chi0) > m_maxTrackClusterDChi2))
                    continue;
            }
        }

        m_daughterVector[dIdx] = NULL;
        for (size_t pIdx = 0u; pIdx < nParents; ++pIdx)
        {
            if (m_parents[pIdx].pCluster == pDaughterCluster)
            {
                m_parents[pIdx].alive = 0u;
                break;
            }
        }

        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));

        // The dynamic properties of the enlarged parent are refreshed when the next daughter reaches the parent loop (see
        // above): the reference calls CanMergeCluster for it there and nowhere earlier.
        pendingParentRefresh.push_back(static_cast<size_t>(bestParentIdx));

        // If pBestParentCluster also sits earlier in m_daughterVector, invalidate its cached sphere
        for (size_t k = 0u; k < dIdx; ++k)
        {
            if (m_daughterVector[k] == pBestParentCluster)
            {
                m_daughterSphereValid[k] = 0u;
                break;
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeBasedMergingAlgorithm::PrepareClustersFast()
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    m_daughterVector.clear();
    m_parents.clear();
    if (m_daughterVector.capacity() < pClusterList->size())
        m_daughterVector.reserve(pClusterList->size());

    const Pandora &pandora(this->GetPandora());

    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        if ((*iter)->GetNCaloHits() < m_minHitsInCluster)
            continue;

        if (ClusterHelper::CanMergeCluster(pandora, *iter, m_canMergeMinMipFraction, m_canMergeMaxRms))
            m_daughterVector.push_back(*iter);
    }

    if (m_daughterVector.size() < 2u)
        return STATUS_CODE_SUCCESS;

    std::sort(m_daughterVector.begin(), m_daughterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const unsigned int maxDaughterInner(m_daughterVector.back()->GetInnerPseudoLayer());
    const unsigned int secondMaxDaughterInner(m_daughterVector[m_daughterVector.size() - 2u]->GetInnerPseudoLayer());

    for (ClusterVector::const_iterator iter = m_daughterVector.begin(), iterEnd = m_daughterVector.end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;
        const unsigned int innerLayer(pCluster->GetInnerPseudoLayer());
        const unsigned int maxOtherInner((pCluster == m_daughterVector.back()) ? secondMaxDaughterInner : maxDaughterInner);
        if ((innerLayer + m_minLayersToShowerStart) > maxOtherInner)
            continue;

        const unsigned int showerStartLayer(pCluster->GetShowerStartLayer(pandora));

        if ((innerLayer > showerStartLayer) || ((showerStartLayer - innerLayer) < m_minLayersToShowerStart) || (showerStartLayer > maxOtherInner))
            continue;

        const unsigned int fitEndLayer((showerStartLayer > 1) ? showerStartLayer - 1 : 0);

        ClusterFitResult mipFitResult;
        if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitLayers(pCluster, innerLayer, fitEndLayer, mipFitResult))
            continue;

        if (!mipFitResult.IsFitSuccessful())
            continue;

        ParentConeEntry pe = {
            pCluster,
            mipFitResult,
            pCluster->GetCentroid(innerLayer),
            CartesianVector(0.f, 0.f, 0.f),
            0.f,
            showerStartLayer,
            static_cast<uint8_t>(pCluster->GetAssociatedTrackList().empty() ? 1u : 0u),
            1u,
            0u,
            1u
        };
        m_parents.push_back(pe);
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ConeBasedMergingAlgorithm::GetFractionInConeFast(ParentConeEntry &parentEntry, const size_t daughterIdx,
    const Cluster *const pDaughterCluster, const float tanHalfAngle)
{
    const unsigned int nDaughterCaloHits(pDaughterCluster->GetNCaloHits());
    if (0u == nDaughterCaloHits)
        return 0.f;

    const CartesianVector &parentMipFitDirection(parentEntry.mipFitResult.GetDirection());

    if (0u == parentEntry.coneReady)
    {
        const CartesianVector &parentMipFitIntercept(parentEntry.mipFitResult.GetIntercept());
        const CartesianVector showerStartDifference(parentEntry.pCluster->GetCentroid(parentEntry.showerStartLayer) - parentMipFitIntercept);
        const float parallelDistanceToShowerStart(showerStartDifference.GetDotProduct(parentMipFitDirection));
        parentEntry.coneApex = parentMipFitIntercept + (parentMipFitDirection * parallelDistanceToShowerStart);
        parentEntry.cosConeAngleWrtRadial = parentEntry.coneApex.GetUnitVector().GetDotProduct(parentMipFitDirection);
        parentEntry.coneReady = (parentEntry.cosConeAngleWrtRadial < m_minCosConeAngleWrtRadial) ? 2u : 1u;
    }

    if (2u == parentEntry.coneReady)
        return 0.f;

    const CartesianVector &coneApex(parentEntry.coneApex);
    const float cosConeAngleWrtRadial(parentEntry.cosConeAngleWrtRadial);

    // Conservative O(1) bounding-sphere prunes before daughter hit loop
    if ((nDaughterCaloHits >= 8u) || (0u != m_daughterSphereValid[daughterIdx]))
    {
        if (0u == m_daughterSphereValid[daughterIdx])
        {
            float radius(0.f);
            const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(pDaughterCluster, radius));
            m_daughterSpheres[daughterIdx] = std::make_pair(centre, radius);
            m_daughterSphereValid[daughterIdx] = 1u;
        }

        const CartesianVector &dCentre(m_daughterSpheres[daughterIdx].first);
        const float dRadius(m_daughterSpheres[daughterIdx].second);
        const CartesianVector vDiff(dCentre - coneApex);
        const float distCentre(vDiff.GetMagnitude());
        const float rSlack(dRadius * 1.001f + 5.e-2f);

        if (distCentre > (rSlack + 1.f))
        {
            const float minPossibleSep(distCentre - rSlack);
            if (((cosConeAngleWrtRadial < m_cosConeAngleWrtRadialCut1) && (minPossibleSep > m_minHitSeparationCut1)) ||
                ((cosConeAngleWrtRadial < m_cosConeAngleWrtRadialCut2) && (minPossibleSep > m_minHitSeparationCut2)))
            {
                return 0.f;
            }

            if (m_coneCosineHalfAngle > 1.e-4f)
            {
                const float proj(parentMipFitDirection.GetDotProduct(vDiff));
                if (proj <= -rSlack)
                    return 0.f;

                const float perp(parentMipFitDirection.GetCrossProduct(vDiff).GetMagnitude());
                if ((perp - rSlack) > ((proj + rSlack) * (tanHalfAngle * 1.001f + 1.e-4f)))
                    return 0.f;
            }
        }
    }

    unsigned int nHitsInCone(0u);
    float minHitSepSq(std::numeric_limits<float>::max());
    const OrderedCaloHitList &orderedCaloHitList(pDaughterCluster->GetOrderedCaloHitList());
    const float cosHalf(m_coneCosineHalfAngle);
    const float cosHalfSq(cosHalf * cosHalf);
    constexpr float eps(std::numeric_limits<float>::epsilon());
    constexpr float epsSq(eps * eps);

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector positionDifference((*hitIter)->GetPositionVector() - coneApex);
            const float sepSq(positionDifference.GetMagnitudeSquared());

            if (sepSq <= (epsSq * 4.f))
            {
                const float hitSeparation(std::sqrt(sepSq));
                if (hitSeparation < eps)
                    throw StatusCodeException(STATUS_CODE_FAILURE);
                if (sepSq < minHitSepSq)
                    minHitSepSq = sepSq;
                if ((parentMipFitDirection.GetDotProduct(positionDifference) / hitSeparation) > cosHalf)
                    ++nHitsInCone;
                continue;
            }

            if (sepSq < minHitSepSq)
                minHitSepSq = sepSq;

            const float dot(parentMipFitDirection.GetDotProduct(positionDifference));
            if (cosHalf >= 0.f)
            {
                if (dot <= 0.f)
                    continue;

                const float lhs(dot * dot);
                const float rhs(cosHalfSq * sepSq);
                if (lhs > (rhs * 1.0002f))
                {
                    ++nHitsInCone;
                    continue;
                }
                if (lhs < (rhs * 0.9998f))
                    continue;
            }

            const float hitSeparation(std::sqrt(sepSq));
            if ((dot / hitSeparation) > cosHalf)
                ++nHitsInCone;
        }
    }

    const float minHitSeparation(std::sqrt(minHitSepSq));
    if (((cosConeAngleWrtRadial < m_cosConeAngleWrtRadialCut1) && (minHitSeparation > m_minHitSeparationCut1)) ||
        ((cosConeAngleWrtRadial < m_cosConeAngleWrtRadialCut2) && (minHitSeparation > m_minHitSeparationCut2)))
    {
        return 0.f;
    }

    return static_cast<float>(nHitsInCone) / static_cast<float>(nDaughterCaloHits);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeBasedMergingAlgorithm::PrepareClusters(ClusterVector &daughterVector, ClusterFitResultMap &parentFitResultMap) const
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    daughterVector.reserve(pClusterList->size());
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        if ((*iter)->GetNCaloHits() < m_minHitsInCluster)
            continue;

        if (ClusterHelper::CanMergeCluster(this->GetPandora(), *iter, m_canMergeMinMipFraction, m_canMergeMaxRms))
            daughterVector.push_back(*iter);
    }

    if (daughterVector.size() < 2u)
        return STATUS_CODE_SUCCESS;

    std::sort(daughterVector.begin(), daughterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const unsigned int maxDaughterInner(daughterVector.back()->GetInnerPseudoLayer());
    const unsigned int secondMaxDaughterInner(daughterVector[daughterVector.size() - 2u]->GetInnerPseudoLayer());

    for (ClusterVector::const_iterator iter = daughterVector.begin(), iterEnd = daughterVector.end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;
        const unsigned int innerLayer(pCluster->GetInnerPseudoLayer());
        const unsigned int maxOtherInner((pCluster == daughterVector.back()) ? secondMaxDaughterInner : maxDaughterInner);
        if ((innerLayer + m_minLayersToShowerStart) > maxOtherInner)
            continue;

        const unsigned int showerStartLayer(pCluster->GetShowerStartLayer(this->GetPandora()));

        if ((innerLayer > showerStartLayer) || ((showerStartLayer - innerLayer) < m_minLayersToShowerStart) || (showerStartLayer > maxOtherInner))
            continue;

        const unsigned int fitEndLayer((showerStartLayer > 1) ? showerStartLayer - 1 : 0);

        ClusterFitResult mipFitResult;
        if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitLayers(pCluster, innerLayer, fitEndLayer, mipFitResult))
            continue;

        if (!mipFitResult.IsFitSuccessful())
            continue;

        if (!parentFitResultMap.insert(ClusterFitResultMap::value_type(pCluster, mipFitResult)).second)
            return STATUS_CODE_FAILURE;
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ConeBasedMergingAlgorithm::GetFractionInCone(const Cluster *const pParentCluster, const Cluster *const pDaughterCluster,
    const ClusterFitResult &parentMipFitResult) const
{
    const unsigned int nDaughterCaloHits(pDaughterCluster->GetNCaloHits());

    if (0 == nDaughterCaloHits)
        return 0.;

    const CartesianVector &parentMipFitDirection(parentMipFitResult.GetDirection());
    const CartesianVector &parentMipFitIntercept(parentMipFitResult.GetIntercept());

    const CartesianVector showerStartDifference(pParentCluster->GetCentroid(pParentCluster->GetShowerStartLayer(this->GetPandora())) - parentMipFitIntercept);
    const float parallelDistanceToShowerStart(showerStartDifference.GetDotProduct(parentMipFitDirection));
    const CartesianVector coneApex(parentMipFitIntercept + (parentMipFitDirection * parallelDistanceToShowerStart));

    const float cosConeAngleWrtRadial(coneApex.GetUnitVector().GetDotProduct(parentMipFitDirection));

    if (cosConeAngleWrtRadial < m_minCosConeAngleWrtRadial)
        return 0.;

    unsigned int nHitsInCone(0);
    float minHitSeparation(std::numeric_limits<float>::max());
    const OrderedCaloHitList &orderedCaloHitList(pDaughterCluster->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector positionDifference((*hitIter)->GetPositionVector() - coneApex);
            const float hitSeparation(positionDifference.GetMagnitude());

            if (hitSeparation < std::numeric_limits<float>::epsilon())
                throw StatusCodeException(STATUS_CODE_FAILURE);

            if (hitSeparation < minHitSeparation)
                minHitSeparation = hitSeparation;

            const float cosTheta(parentMipFitDirection.GetDotProduct(positionDifference) / hitSeparation);

            if (cosTheta > m_coneCosineHalfAngle)
                nHitsInCone++;
        }
    }

    if ( ((cosConeAngleWrtRadial < m_cosConeAngleWrtRadialCut1) && (minHitSeparation > m_minHitSeparationCut1)) ||
         ((cosConeAngleWrtRadial < m_cosConeAngleWrtRadialCut2) && (minHitSeparation > m_minHitSeparationCut2)) )
    {
        return 0.;
    }

    return static_cast<float>(nHitsInCone) / static_cast<float>(nDaughterCaloHits);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeBasedMergingAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ProcessFirstAlgorithm(*this, xmlHandle, m_trackClusterAssociationAlgName));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitsInCluster", m_minHitsInCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinLayersToShowerStart", m_minLayersToShowerStart));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinConeFraction", m_minConeFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxInnerLayerSeparation", m_maxInnerLayerSeparation));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxInnerLayerSeparationNoTrack", m_maxInnerLayerSeparationNoTrack));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeCosineHalfAngle", m_coneCosineHalfAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDaughterHadronicEnergy", m_minDaughterHadronicEnergy));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterChi", m_maxTrackClusterChi));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterDChi2", m_maxTrackClusterDChi2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCosConeAngleWrtRadial", m_minCosConeAngleWrtRadial));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CosConeAngleWrtRadialCut1", m_cosConeAngleWrtRadialCut1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitSeparationCut1", m_minHitSeparationCut1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CosConeAngleWrtRadialCut2", m_cosConeAngleWrtRadialCut2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitSeparationCut2", m_minHitSeparationCut2));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
