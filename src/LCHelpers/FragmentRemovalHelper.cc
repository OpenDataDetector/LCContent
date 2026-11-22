/**
 *  @file   LCContent/src/LCHelpers/FragmentRemovalHelper.cc
 * 
 *  @brief  Implementation of the fragment removal helper class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/FastClusterGeom.h"
#include "LCHelpers/FragmentRemovalHelper.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

using namespace pandora;

namespace lc_content
{

float FragmentRemovalHelper::GetFractionOfCloseHits(const Cluster *const pClusterI, const Cluster *const pClusterJ, const float distanceThreshold)
{
    const unsigned int nCaloHitsI(pClusterI->GetNCaloHits());
    const float distanceThresholdSquared(distanceThreshold * distanceThreshold);

    if (0U == nCaloHitsI)
        return 0.f;

    const unsigned int nCaloHitsJ(pClusterJ->GetNCaloHits());
    if ((0U == nCaloHitsJ) || (distanceThreshold <= 0.f))
        return 0.f;

    const OrderedCaloHitList &orderedCaloHitListI(pClusterI->GetOrderedCaloHitList());

    if ((nCaloHitsJ > 32U) && (nCaloHitsI > 4U))
    {
        FastClusterGeom geomJ;
        geomJ.Build(pClusterJ);

        unsigned int nCloseHits(0U);
        for (OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin(), iterIEnd = orderedCaloHitListI.end(); iterI != iterIEnd; ++iterI)
        {
            for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
            {
                const CartesianVector &posI((*hitIterI)->GetPositionVector());
                if (geomJ.NearestSquaredBounded(posI.GetX(), posI.GetY(), posI.GetZ(), distanceThresholdSquared) < distanceThresholdSquared)
                    ++nCloseHits;
            }
        }

        return static_cast<float>(nCloseHits) / static_cast<float>(nCaloHitsI);
    }

    const OrderedCaloHitList &orderedCaloHitListJ(pClusterJ->GetOrderedCaloHitList());
    std::vector<float> jxVec, jyVec, jzVec;
    jxVec.reserve(nCaloHitsJ);
    jyVec.reserve(nCaloHitsJ);
    jzVec.reserve(nCaloHitsJ);

    for (OrderedCaloHitList::const_iterator iterJ = orderedCaloHitListJ.begin(), iterJEnd = orderedCaloHitListJ.end(); iterJ != iterJEnd; ++iterJ)
    {
        for (CaloHitList::const_iterator hitIterJ = iterJ->second->begin(), hitIterJEnd = iterJ->second->end(); hitIterJ != hitIterJEnd; ++hitIterJ)
        {
            const CartesianVector &posJ((*hitIterJ)->GetPositionVector());
            jxVec.push_back(posJ.GetX());
            jyVec.push_back(posJ.GetY());
            jzVec.push_back(posJ.GetZ());
        }
    }

    const std::size_t actualJ(jxVec.size());
    if (0U == actualJ)
        return 0.f;

    const float *const jx(&jxVec[0]);
    const float *const jy(&jyVec[0]);
    const float *const jz(&jzVec[0]);
    unsigned int nCloseHits(0U);

    for (OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin(), iterIEnd = orderedCaloHitListI.end(); iterI != iterIEnd; ++iterI)
    {
        for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
        {
            const CartesianVector &posI((*hitIterI)->GetPositionVector());
            const float ix(posI.GetX());
            const float iy(posI.GetY());
            const float iz(posI.GetZ());

            for (std::size_t k = 0U; k < actualJ; ++k)
            {
                const float dx(ix - jx[k]);
                const float dy(iy - jy[k]);
                const float dz(iz - jz[k]);
                const float distanceSquared(((dx * dx) + (dy * dy)) + (dz * dz));

                if (distanceSquared < distanceThresholdSquared)
                {
                    ++nCloseHits;
                    break;
                }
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

    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());
    if (orderedCaloHitList.empty())
        return STATUS_CODE_NOT_FOUND;

    const float xCentre(helix.GetXCentre());
    const float yCentre(helix.GetYCentre());
    const float radius(helix.GetRadius());
    const float tanLambda(helix.GetTanLambda());
    const float charge(helix.GetCharge());
    const CartesianVector &refPt(helix.GetReferencePoint());
    const float refZ(refPt.GetZ());
    const float phi0Ref(std::atan2(refPt.GetY() - yCentre, refPt.GetX() - xCentre));
    const float twoPi(static_cast<float>(2. * std::acos(-1.0)));
    const float tanLambdaRadius(tanLambda * radius);
    const bool hasTanLambdaRadius(std::fabs(tanLambdaRadius) > 1.e-20);
    const float chargeRadiusTanLambda((charge * radius) * tanLambda);
    const float eps(std::numeric_limits<float>::epsilon());

    unsigned int nHits(0U), nOccupiedLayers(0U);
    float sumDistanceToHits(0.f), minDistanceToHit(std::numeric_limits<float>::max());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        const unsigned int iLayer(iter->first);
        if (iLayer < startLayer)
            continue;
        if (iLayer > endLayer)
            break;

        if (++nOccupiedLayers > maxOccupiedLayers)
            break;

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector &pos((*hitIter)->GetPositionVector());
            const float px(pos.GetX());
            const float py(pos.GetY());
            const float pz(pos.GetZ());

            const float phi(std::atan2(py - yCentre, px - xCentre));

            int nCircles(0);
            if (hasTanLambdaRadius)
            {
                const float xCircles(((phi0Ref - phi) - ((charge * (pz - refZ)) / tanLambdaRadius)) / twoPi);

                int n1(0), n2(0);
                if (xCircles >= eps)
                {
                    n1 = static_cast<int>(xCircles);
                    n2 = n1 + 1;
                }
                else
                {
                    n1 = static_cast<int>(xCircles) - 1;
                    n2 = n1 + 1;
                }

                nCircles = ((std::fabs(n1 - xCircles) < std::fabs(n2 - xCircles)) ? n1 : n2);
            }

            const float dPhi(((twoPi * static_cast<float>(nCircles)) + phi) - phi0Ref);
            const float zOnHelix(refZ - (chargeRadiusTanLambda * dPhi));

            const float distX(std::fabs(xCentre - px));
            const float distY(std::fabs(yCentre - py));
            const float distZ(std::fabs(zOnHelix - pz));

            float distXY(std::sqrt((distX * distX) + (distY * distY)));
            distXY = std::fabs(distXY - radius);

            const float hitDistance(std::sqrt((distXY * distXY) + (distZ * distZ)));

            if (hitDistance < minDistanceToHit)
                minDistanceToHit = hitDistance;

            sumDistanceToHits += hitDistance;
            ++nHits;
        }
    }

    if (0U != nHits)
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
    if (startLayer > endLayer)
        return STATUS_CODE_NOT_FOUND;

    const OrderedCaloHitList &orderedCaloHitListI(pClusterI->GetOrderedCaloHitList());
    const OrderedCaloHitList &orderedCaloHitListJ(pClusterJ->GetOrderedCaloHitList());

    OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin();
    OrderedCaloHitList::const_iterator iterJ = orderedCaloHitListJ.begin();
    const OrderedCaloHitList::const_iterator iterIEnd = orderedCaloHitListI.end();
    const OrderedCaloHitList::const_iterator iterJEnd = orderedCaloHitListJ.end();

    unsigned int nLayersCompared(0U), nLayersInContact(0U);

    while ((iterI != iterIEnd) && (iterJ != iterJEnd))
    {
        if (iterI->first < iterJ->first)
        {
            ++iterI;
            continue;
        }
        if (iterJ->first < iterI->first)
        {
            ++iterJ;
            continue;
        }

        const unsigned int iLayer(iterI->first);
        if (iLayer > endLayer)
            break;

        if (iLayer >= startLayer)
        {
            ++nLayersCompared;
            bool isLayerDone(false);

            for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
            {
                const CartesianVector &positionI((*hitIterI)->GetPositionVector());
                const float separationCut((1.5f * (*hitIterI)->GetCellLengthScale()) * distanceThreshold);
                const float separationCutSquared(separationCut * separationCut);

                for (CaloHitList::const_iterator hitIterJ = iterJ->second->begin(), hitIterJEnd = iterJ->second->end(); hitIterJ != hitIterJEnd; ++hitIterJ)
                {
                    const CartesianVector &positionJ((*hitIterJ)->GetPositionVector());
                    const float separationSquared(positionI.GetDistanceSquared(positionJ));

                    if (separationSquared < separationCutSquared)
                    {
                        ++nLayersInContact;
                        isLayerDone = true;
                        break;
                    }
                }

                if (isLayerDone)
                    break;
            }
        }

        ++iterI;
        ++iterJ;
    }

    if (nLayersCompared > 0U)
    {
        contactFraction = static_cast<float>(nLayersInContact) / static_cast<float>(nLayersCompared);
        nContactLayers = nLayersInContact;
        return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_NOT_FOUND;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode FragmentRemovalHelper::GetEMEnergyWeightedLayerSeparationFast(const Cluster *const pClusterI, const Cluster *const pClusterJ,
    float &weightedLayerSeparation)
{
    if ((0U == pClusterI->GetNCaloHits()) || (0U == pClusterJ->GetNCaloHits()))
        return STATUS_CODE_NOT_FOUND;

    const unsigned int startPseudoLayer(std::max(pClusterJ->GetInnerPseudoLayer(), pClusterI->GetInnerPseudoLayer()));
    const unsigned int endPseudoLayer(std::min(pClusterJ->GetOuterPseudoLayer(), pClusterI->GetOuterPseudoLayer()));
    if (startPseudoLayer > endPseudoLayer)
        return STATUS_CODE_NOT_FOUND;

    const OrderedCaloHitList &orderedCaloHitListI(pClusterI->GetOrderedCaloHitList());
    const OrderedCaloHitList &orderedCaloHitListJ(pClusterJ->GetOrderedCaloHitList());

    OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin();
    OrderedCaloHitList::const_iterator iterJ = orderedCaloHitListJ.begin();
    const OrderedCaloHitList::const_iterator iterIEnd = orderedCaloHitListI.end();
    const OrderedCaloHitList::const_iterator iterJEnd = orderedCaloHitListJ.end();

    float energySum(0.f), weightedDistance(0.f);

    while ((iterI != iterIEnd) && (iterJ != iterJEnd))
    {
        if (iterI->first < iterJ->first)
        {
            ++iterI;
            continue;
        }
        if (iterJ->first < iterI->first)
        {
            ++iterJ;
            continue;
        }

        const unsigned int pseudoLayer(iterI->first);
        if (pseudoLayer > endPseudoLayer)
            break;

        if (pseudoLayer >= startPseudoLayer)
        {
            bool isDistanceFound(false);
            float clusterJLayerEnergy(0.f), closestDistanceSquared(std::numeric_limits<float>::max());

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

            if (isDistanceFound)
            {
                // ATTN only uses cluster J for energy weighting per-layer
                energySum += clusterJLayerEnergy;
                weightedDistance += std::sqrt(closestDistanceSquared) * clusterJLayerEnergy;
            }
        }

        ++iterI;
        ++iterJ;
    }

    if (energySum < std::numeric_limits<float>::epsilon())
        return STATUS_CODE_NOT_FOUND;

    weightedLayerSeparation = (weightedDistance / energySum);
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float FragmentRemovalHelper::GetEMEnergyWeightedLayerSeparation(const Cluster *const pClusterI, const Cluster *const pClusterJ)
{
    (void) pClusterJ->GetInnerPseudoLayer();
    (void) pClusterI->GetInnerPseudoLayer();
    (void) pClusterJ->GetOuterPseudoLayer();
    (void) pClusterI->GetOuterPseudoLayer();

    float weightedLayerSeparation(0.f);
    if (STATUS_CODE_SUCCESS != FragmentRemovalHelper::GetEMEnergyWeightedLayerSeparationFast(pClusterI, pClusterJ, weightedLayerSeparation))
        throw StatusCodeException(STATUS_CODE_NOT_FOUND);

    return weightedLayerSeparation;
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

    const float cosOpeningAngle(pDaughterCluster->GetInitialDirection().GetCosOpeningAngle(pParentCluster->GetInitialDirection()));
    if (cosOpeningAngle < parameters.m_minCosOpeningAngle)
        return;

    FastClusterGeom dGeom, pGeom;
    dGeom.Build(pDaughterCluster);
    pGeom.Build(pParentCluster);

    (void) FastClusterGeom::ComputeHitDistanceBounded(dGeom, pGeom, closeHitDistance1Squared, closeHitDistance2Squared,
        std::numeric_limits<float>::max(), m_distanceToClosestHit, m_closeHitFraction1, m_closeHitFraction2);
}

} // namespace lc_content
