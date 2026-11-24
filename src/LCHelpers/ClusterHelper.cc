/**
 *  @file   LCContent/src/LCHelpers/ClusterHelper.cc
 * 
 *  @brief  Implementation of the cluster helper class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"

#include <cstdint>
#include <vector>

using namespace pandora;

namespace lc_content
{

StatusCode ClusterHelper::GetFitResultsClosestApproach(const ClusterFitResult &lhs, const ClusterFitResult &rhs, float &closestApproach)
{
    if (!lhs.IsFitSuccessful() || !rhs.IsFitSuccessful())
        return STATUS_CODE_INVALID_PARAMETER;

    const CartesianVector interceptDifference(lhs.GetIntercept() - rhs.GetIntercept());

    try
    {
        const CartesianVector directionNormal((lhs.GetDirection().GetCrossProduct(rhs.GetDirection())).GetUnitVector());
        closestApproach = std::fabs(directionNormal.GetDotProduct(interceptDifference));
    }
    catch (StatusCodeException &)
    {
        closestApproach = interceptDifference.GetMagnitude();
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ClusterHelper::GetDistanceToClosestHit(const ClusterFitResult &clusterFitResult, const Cluster *const pCluster,
    const unsigned int startLayer, const unsigned int endLayer)
{
    if (startLayer > endLayer)
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    bool distanceFound(false);
    float minDistanceSquared(std::numeric_limits<float>::max());
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    OrderedCaloHitList::const_iterator iter(orderedCaloHitList.lower_bound(startLayer));
    const OrderedCaloHitList::const_iterator iterEnd(orderedCaloHitList.end());

    if ((iter == iterEnd) || (iter->first > endLayer))
        return std::numeric_limits<float>::max();

    const CartesianVector &fitIntercept(clusterFitResult.GetIntercept());
    const CartesianVector &fitDirection(clusterFitResult.GetDirection());

    for (; (iter != iterEnd) && (iter->first <= endLayer); ++iter)
    {
        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector interceptDifference((*hitIter)->GetPositionVector() - fitIntercept);
            const float distanceSquared(interceptDifference.GetCrossProduct(fitDirection).GetMagnitudeSquared());

            if (distanceSquared < minDistanceSquared)
            {
                minDistanceSquared = distanceSquared;
                distanceFound = true;
            }
        }
    }

    if (!distanceFound)
        return std::numeric_limits<float>::max();

    return std::sqrt(minDistanceSquared);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ClusterHelper::GetDistanceToClosestHit(const Cluster *const pClusterI, const Cluster *const pClusterJ)
{
    bool distanceFound(false);
    float minDistanceSquared(std::numeric_limits<float>::max());
    const OrderedCaloHitList &orderedCaloHitListI(pClusterI->GetOrderedCaloHitList());
    const OrderedCaloHitList &orderedCaloHitListJ(pClusterJ->GetOrderedCaloHitList());

    // Loop over hits in cluster I
    for (OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin(), iterIEnd = orderedCaloHitListI.end(); iterI != iterIEnd; ++iterI)
    {
        for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
        {
            const CartesianVector &positionVectorI((*hitIterI)->GetPositionVector());

            // For each hit in cluster I, find closest distance to a hit in cluster J
            for (OrderedCaloHitList::const_iterator iterJ = orderedCaloHitListJ.begin(), iterJEnd = orderedCaloHitListJ.end(); iterJ != iterJEnd; ++iterJ)
            {
                for (CaloHitList::const_iterator hitIterJ = iterJ->second->begin(), hitIterJEnd = iterJ->second->end(); hitIterJ != hitIterJEnd; ++hitIterJ)
                {
                    const float distanceSquared(positionVectorI.GetDistanceSquared((*hitIterJ)->GetPositionVector()));

                    if (distanceSquared < minDistanceSquared)
                    {
                        minDistanceSquared = distanceSquared;
                        distanceFound = true;
                    }
                }
            }
        }
    }

    if (!distanceFound)
        return std::numeric_limits<float>::max();

    return std::sqrt(minDistanceSquared);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ClusterHelper::GetDistanceToClosestCentroid(const ClusterFitResult &clusterFitResult, const Cluster *const pCluster,
    const unsigned int startLayer, const unsigned int endLayer)
{
    if (startLayer > endLayer)
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    bool distanceFound(false);
    float minDistanceSquared(std::numeric_limits<float>::max());
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    OrderedCaloHitList::const_iterator iter(orderedCaloHitList.lower_bound(startLayer));
    const OrderedCaloHitList::const_iterator iterEnd(orderedCaloHitList.end());

    if ((iter == iterEnd) || (iter->first > endLayer))
        return std::numeric_limits<float>::max();

    const CartesianVector &fitIntercept(clusterFitResult.GetIntercept());
    const CartesianVector &fitDirection(clusterFitResult.GetDirection());

    for (; (iter != iterEnd) && (iter->first <= endLayer); ++iter)
    {
        const CartesianVector interceptDifference(pCluster->GetCentroid(iter->first) - fitIntercept);
        const float distanceSquared(interceptDifference.GetCrossProduct(fitDirection).GetMagnitudeSquared());

        if (distanceSquared < minDistanceSquared)
        {
            minDistanceSquared = distanceSquared;
            distanceFound = true;
        }
    }

    if (!distanceFound)
        return std::numeric_limits<float>::max();

    return std::sqrt(minDistanceSquared);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ClusterHelper::GetDistanceToClosestCentroid(const Cluster *const pClusterI, const Cluster *const pClusterJ, float &centroidDistance)
{
    // Return if clusters do not overlap
    if ((pClusterI->GetOuterPseudoLayer() < pClusterJ->GetInnerPseudoLayer()) || (pClusterJ->GetOuterPseudoLayer() < pClusterI->GetInnerPseudoLayer()))
        return STATUS_CODE_NOT_FOUND;

    const OrderedCaloHitList &orderedCaloHitListI(pClusterI->GetOrderedCaloHitList());
    const OrderedCaloHitList &orderedCaloHitListJ(pClusterJ->GetOrderedCaloHitList());

    thread_local std::vector<CartesianVector> t_centroidsI;
    thread_local std::vector<CartesianVector> t_centroidsJCommon;
    t_centroidsJCommon.clear();

    OrderedCaloHitList::const_iterator iterJ = orderedCaloHitListJ.begin();
    const OrderedCaloHitList::const_iterator iterJEnd = orderedCaloHitListJ.end();

    for (OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin(), iterIEnd = orderedCaloHitListI.end();
         (iterI != iterIEnd) && (iterJ != iterJEnd); ++iterI)
    {
        const unsigned int layerI(iterI->first);

        while ((iterJ != iterJEnd) && (iterJ->first < layerI))
            ++iterJ;

        if ((iterJ != iterJEnd) && (iterJ->first == layerI))
        {
            t_centroidsJCommon.push_back(pClusterJ->GetCentroid(layerI));
            ++iterJ;
        }
    }

    if (t_centroidsJCommon.empty())
        return STATUS_CODE_NOT_FOUND;

    t_centroidsI.clear();
    if (t_centroidsI.capacity() < orderedCaloHitListI.size())
        t_centroidsI.reserve(orderedCaloHitListI.size());

    for (OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin(), iterIEnd = orderedCaloHitListI.end(); iterI != iterIEnd; ++iterI)
    {
        t_centroidsI.push_back(pClusterI->GetCentroid(iterI->first));
    }

    bool distanceFound(false);
    float minDistanceSquared(std::numeric_limits<float>::max());

    for (size_t i = 0, iEnd = t_centroidsI.size(); i < iEnd; ++i)
    {
        const CartesianVector &centroidI(t_centroidsI[i]);

        for (size_t j = 0, jEnd = t_centroidsJCommon.size(); j < jEnd; ++j)
        {
            const float distanceSquared(centroidI.GetDistanceSquared(t_centroidsJCommon[j]));

            if (distanceSquared < minDistanceSquared)
            {
                minDistanceSquared = distanceSquared;
                distanceFound = true;
            }
        }
    }

    if (!distanceFound)
        return STATUS_CODE_NOT_FOUND;

    centroidDistance = std::sqrt(minDistanceSquared);
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

CartesianVector ClusterHelper::GetClusterBoundingSphere(const Cluster *const pCluster, float &radius)
{
    struct SphereCacheEntry
    {
        uint64_t        m_epoch = 0ULL;
        CartesianVector m_centre = CartesianVector(0.f, 0.f, 0.f);
        float           m_radius = 0.f;
    };

    constexpr uint32_t SPHERE_CACHE_MASK = 8191u;
    thread_local std::vector<SphereCacheEntry> t_sphereCache;

    const uint64_t epoch(pCluster->GetFitCacheEpoch());
    const uint32_t slot(static_cast<uint32_t>((epoch * 0x9E3779B97F4A7C15ULL) >> 32) & SPHERE_CACHE_MASK);
    if (!t_sphereCache.empty())
    {
        const SphereCacheEntry &cached(t_sphereCache[slot]);
        if (cached.m_epoch == epoch)
        {
            radius = cached.m_radius;
            return cached.m_centre;
        }
    }

    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    float sumX(0.f), sumY(0.f), sumZ(0.f);
    unsigned int nHits(0);

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector &position((*hitIter)->GetPositionVector());
            sumX += position.GetX();
            sumY += position.GetY();
            sumZ += position.GetZ();
            ++nHits;
        }
    }

    if (0 == nHits)
    {
        radius = 0.f;
        return pCluster->GetCentroid(pCluster->GetInnerPseudoLayer());
    }

    const CartesianVector centre(sumX / nHits, sumY / nHits, sumZ / nHits);

    float maxDistanceSquared(0.f);

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const float distanceSquared(centre.GetDistanceSquared((*hitIter)->GetPositionVector()));

            if (distanceSquared > maxDistanceSquared)
                maxDistanceSquared = distanceSquared;
        }
    }

    radius = std::sqrt(maxDistanceSquared);
    if (t_sphereCache.empty())
        t_sphereCache.resize(SPHERE_CACHE_MASK + 1u);
    SphereCacheEntry &dst(t_sphereCache[slot]);
    dst.m_epoch = epoch;
    dst.m_centre = centre;
    dst.m_radius = radius;
    return centre;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ClusterHelper::GetClosestIntraLayerDistance(const Cluster *const pClusterI, const Cluster *const pClusterJ, float &intraLayerDistance)
{
    // Return if clusters do not overlap
    if ((pClusterI->GetOuterPseudoLayer() < pClusterJ->GetInnerPseudoLayer()) || (pClusterJ->GetOuterPseudoLayer() < pClusterI->GetInnerPseudoLayer()))
        return STATUS_CODE_NOT_FOUND;

    bool distanceFound(false);
    float minDistanceSquared(std::numeric_limits<float>::max());
    const OrderedCaloHitList &orderedCaloHitListI(pClusterI->GetOrderedCaloHitList());
    const OrderedCaloHitList &orderedCaloHitListJ(pClusterJ->GetOrderedCaloHitList());

    OrderedCaloHitList::const_iterator iterJ = orderedCaloHitListJ.begin();
    const OrderedCaloHitList::const_iterator iterJEnd = orderedCaloHitListJ.end();

    for (OrderedCaloHitList::const_iterator iterI = orderedCaloHitListI.begin(), iterIEnd = orderedCaloHitListI.end();
         (iterI != iterIEnd) && (iterJ != iterJEnd); ++iterI)
    {
        const unsigned int pseudoLayer(iterI->first);
        while ((iterJ != iterJEnd) && (iterJ->first < pseudoLayer))
            ++iterJ;

        if ((iterJ == iterJEnd) || (iterJ->first != pseudoLayer))
            continue;

        ++iterJ;

        const CartesianVector centroidI(pClusterI->GetCentroid(pseudoLayer));
        const CartesianVector centroidJ(pClusterJ->GetCentroid(pseudoLayer));

        const float distanceSquared(centroidI.GetDistanceSquared(centroidJ));

        if (distanceSquared < minDistanceSquared)
        {
            minDistanceSquared = distanceSquared;
            distanceFound = true;
        }
    }

    if (!distanceFound)
        return STATUS_CODE_NOT_FOUND;

    intraLayerDistance = std::sqrt(minDistanceSquared);
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <>
StatusCode ClusterHelper::GetTrackClusterDistance(const TrackState *const pTrackState, const Cluster *const pCluster, const unsigned int maxSearchLayer,
    const float parallelDistanceCut, const float minTrackClusterCosAngle, float &trackClusterDistance)
{
    if ((0 == pCluster->GetNCaloHits()) || (pCluster->GetInnerPseudoLayer() > maxSearchLayer))
        return STATUS_CODE_NOT_FOUND;

    const CartesianVector &trackPosition(pTrackState->GetPosition());
    const CartesianVector trackDirection(pTrackState->GetMomentum().GetUnitVector());

    if (trackDirection.GetCosOpeningAngle(pCluster->GetInitialDirection()) < minTrackClusterCosAngle)
        return STATUS_CODE_NOT_FOUND;

    bool distanceFound(false);
    float minDistanceSquared(std::numeric_limits<float>::max());
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        if (iter->first > maxSearchLayer)
            break;

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector positionDifference((*hitIter)->GetPositionVector() - trackPosition);

            if (std::fabs(trackDirection.GetDotProduct(positionDifference)) > parallelDistanceCut)
                continue;

            const float perpendicularDistanceSquared((trackDirection.GetCrossProduct(positionDifference)).GetMagnitudeSquared());

            if (perpendicularDistanceSquared < minDistanceSquared)
            {
                minDistanceSquared = perpendicularDistanceSquared;
                distanceFound = true;
            }
        }
    }

    if (!distanceFound)
        return STATUS_CODE_NOT_FOUND;

    trackClusterDistance = std::sqrt(minDistanceSquared);
    return STATUS_CODE_SUCCESS;
}

template <>
StatusCode ClusterHelper::GetTrackClusterDistance(const Track *const pTrack, const Cluster *const pCluster, const unsigned int maxSearchLayer,
    const float parallelDistanceCut, const float minTrackClusterCosAngle, float &trackClusterDistance)
{
    return GetTrackClusterDistance(&(pTrack->GetTrackStateAtCalorimeter()), pCluster, maxSearchLayer, parallelDistanceCut, minTrackClusterCosAngle, trackClusterDistance);
}

template <>
StatusCode ClusterHelper::GetTrackClusterDistance(const TrackStateVector *const pTrackStates, const Cluster *const pCluster, const unsigned int maxSearchLayer,
    const float parallelDistanceCut, const float minTrackClusterCosAngle, float &trackClusterDistance)
{
    bool successful(false);

    for (auto const& trackState: *pTrackStates)
    {
        float trackClusterDistanceTemp(std::numeric_limits<float>::max());
        const StatusCode statusCode(GetTrackClusterDistance(&trackState, pCluster, maxSearchLayer, parallelDistanceCut, minTrackClusterCosAngle, trackClusterDistanceTemp));

        if (STATUS_CODE_SUCCESS == statusCode)
        {
            successful = true;
            if (trackClusterDistanceTemp < trackClusterDistance)
                 trackClusterDistance = trackClusterDistanceTemp;
        }
    }

    return successful ? STATUS_CODE_SUCCESS : STATUS_CODE_NOT_FOUND;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ClusterHelper::CanMergeCluster(const Pandora &pandora, const Cluster *const pCluster, const float minMipFraction, const float maxAllHitsFitRms)
{
    if (0 == pCluster->GetNCaloHits())
        return false;

#ifndef PANDORA_STRICT_BYTE_IDENTICAL
    if (pCluster->GetMipFraction() - minMipFraction > std::numeric_limits<float>::epsilon())
        return true;

    if (!(pCluster->PassPhotonId(pandora)))
        return true;
#else
    if (!(pCluster->PassPhotonId(pandora)))
        return true;

    if (pCluster->GetMipFraction() - minMipFraction > std::numeric_limits<float>::epsilon())
        return true;
#endif

    return (pCluster->GetFitToAllHitsResult().IsFitSuccessful() && (pCluster->GetFitToAllHitsResult().GetRms() < maxAllHitsFitRms));
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ClusterHelper::GetEnergyWeightedMeanTime(const Cluster *const pCluster)
{
    if (0 == pCluster->GetNCaloHits())
        throw StatusCodeException(STATUS_CODE_NOT_INITIALIZED);

    float energySum(0.f);
    float energyTimeProductSum(0.f);

    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const float hadronicEnergy((*hitIter)->GetHadronicEnergy());
            energySum += hadronicEnergy;
            energyTimeProductSum += (hadronicEnergy * (*hitIter)->GetTime());
        }
    }

    if ((energySum < std::numeric_limits<float>::epsilon()) || (energyTimeProductSum < std::numeric_limits<float>::epsilon()))
        throw StatusCodeException(STATUS_CODE_FAILURE);

    return energyTimeProductSum / energySum;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ClusterHelper::DoesClusterCrossGapRegion(const Pandora &pandora, const Cluster *const pCluster, const unsigned int startLayer,
    const unsigned int endLayer, const unsigned int nSamplingPoints)
{
    const unsigned int fitStartLayer(std::max(startLayer, pCluster->GetInnerPseudoLayer()));
    const unsigned int fitEndLayer(std::min(endLayer, pCluster->GetOuterPseudoLayer()));

    if (fitStartLayer > fitEndLayer)
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    ClusterFitResult fitResult;
    if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitLayers(pCluster, fitStartLayer, fitEndLayer, fitResult))
        return false;

    const CartesianVector startLayerCentroid(pCluster->GetCentroid(fitStartLayer));
    const float propagationDistance((pCluster->GetCentroid(fitEndLayer) - startLayerCentroid).GetDotProduct(fitResult.GetDirection()));

    return ClusterHelper::DoesFitCrossGapRegion(pandora, fitResult, startLayerCentroid, propagationDistance, nSamplingPoints);
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ClusterHelper::DoesFitCrossGapRegion(const Pandora &pandora, const ClusterFitResult &clusterFitResult, const CartesianVector &startPosition,
    const float propagationDistance, const unsigned int nSamplingPoints)
{
    const CartesianVector &fitDirection(clusterFitResult.GetDirection());
    const CartesianVector &fitIntercept(clusterFitResult.GetIntercept());

    const float fitStartDistance((startPosition - fitIntercept).GetDotProduct(fitDirection));
    const CartesianVector fitStartPosition(fitIntercept + (fitDirection * fitStartDistance));
    const CartesianVector fitPropagation(fitDirection * propagationDistance);

    const DetectorGapList &detectorGapList(pandora.GetGeometry()->GetDetectorGapList());

    for (unsigned int i = 0; i < nSamplingPoints; ++i)
    {
        const CartesianVector fitPosition(fitStartPosition + (fitPropagation * (static_cast<float>(i) / static_cast<float>(nSamplingPoints))));

        for (DetectorGapList::const_iterator iter = detectorGapList.begin(), iterEnd = detectorGapList.end(); iter != iterEnd; ++iter)
        {
            // ATTN Could pass (e.g. inner layer) hit type for cluster, but know that actually need to pass only any 3D hit type (hack)
            if ((*iter)->IsInGap(fitPosition, ECAL))
                return true;
        }
    }

    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ClusterHelper::IsClusterLeavingDetector(const Cluster *const pCluster, const unsigned int nOuterLayersToExamine,
    const unsigned int nMipLikeOccupiedLayers, const unsigned int nShowerLikeOccupiedLayers, const float showerLikeEnergyInOuterLayers)
{
    if (!ClusterHelper::ContainsHitInOuterSamplingLayer(pCluster))
        return false;

    if (ClusterHelper::ContainsHitType(pCluster, MUON))
        return true;

    // Examine occupancy and energy content of outer layers
    const unsigned int outerLayer(pCluster->GetOuterPseudoLayer());
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    if (nOuterLayersToExamine > outerLayer)
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    unsigned int nOccupiedOuterLayers(0);
    float hadronicEnergyInOuterLayers(0.f);

    for (unsigned int iLayer = outerLayer - nOuterLayersToExamine; iLayer <= outerLayer; ++iLayer)
    {
        OrderedCaloHitList::const_iterator iter = orderedCaloHitList.find(iLayer);

        if (orderedCaloHitList.end() != iter)
        {
            nOccupiedOuterLayers++;

            for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
            {
                hadronicEnergyInOuterLayers += (*hitIter)->GetHadronicEnergy();
            }
        }
    }

    if ((nOccupiedOuterLayers >= nMipLikeOccupiedLayers) ||
        ((nOccupiedOuterLayers == nShowerLikeOccupiedLayers) && (hadronicEnergyInOuterLayers > showerLikeEnergyInOuterLayers)))
    {
        return true;
    }

    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ClusterHelper::ContainsHitType(const Cluster *const pCluster, const HitType hitType)
{
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_reverse_iterator iter = orderedCaloHitList.rbegin(), iterEnd = orderedCaloHitList.rend(); iter != iterEnd; ++iter)
    {
        for (CaloHitList::const_iterator hIter = iter->second->begin(), hIterEnd = iter->second->end(); hIter != hIterEnd; ++hIter)
        {
            const CaloHit *const pCaloHit(*hIter);

            if (hitType == pCaloHit->GetHitType())
                return true;
        }
    }

    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ClusterHelper::ContainsHitInOuterSamplingLayer(const Cluster *const pCluster)
{
    return (0 != pCluster->GetNHitsInOuterLayer());
}

} // namespace lc_content
