/**
 *  @file   LCContent/src/LCTopologicalAssociation/ProximityBasedMergingAlgorithm.cc
 * 
 *  @brief  Implementation of the proximity based merging algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/FragmentRemovalHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/ProximityBasedMergingAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace pandora;

namespace lc_content
{

ProximityBasedMergingAlgorithm::ClusterMergeInfo::ClusterMergeInfo(const Cluster *const pClu) :
    pCluster(pClu),
    centre(0.f, 0.f, 0.f),
    radius(0.f),
    innerLayer(pClu->GetInnerPseudoLayer()),
    outerLayer(pClu->GetOuterPseudoLayer()),
    showerStartLayer(0u),
    hadronicEnergy(pClu->GetHadronicEnergy()),
    trackEnergySum(0.f),
    sphereValid(false),
    showerStartValid(false),
    canMerge(true),
    hasTracks(!pClu->GetAssociatedTrackList().empty())
{
    const TrackList &trackList(pClu->GetAssociatedTrackList());
    for (TrackList::const_iterator tIter = trackList.begin(), tIterEnd = trackList.end(); tIter != tIterEnd; ++tIter)
        trackEnergySum += (*tIter)->GetEnergyAtDca();
}

//------------------------------------------------------------------------------------------------------------------------------------------

ProximityBasedMergingAlgorithm::ProximityBasedMergingAlgorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minClusterInnerLayer(6),
    m_minLayerSpan(-2),
    m_minShowerLayerSpan(-4),
    m_maxTrackClusterChi(2.5f),
    m_maxTrackClusterDChi2(1.f),
    m_nGenericDistanceLayers(5),
    m_maxGenericDistance(50.f),
    m_nAdjacentLayersToExamine(2),
    m_maxParallelDistance(1000.f),
    m_maxInnerLayerSeparation(500.f),
    m_clusterContactThreshold(2.f),
    m_minContactFraction(0.3f),
    m_closeHitThreshold(50.f),
    m_minCloseHitFraction(0.2f),
    m_maxHelixPathlengthToDaughter(300.f),
    m_helixDistanceNLayers(20),
    m_helixDistanceMaxOccupiedLayers(10),
    m_maxClusterHelixDistance(50.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ProximityBasedMergingAlgorithm::Run()
{
    // Begin by recalculating track-cluster associations
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RunDaughterAlgorithm(*this, m_trackClusterAssociationAlgName));

    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    if (pClusterList->size() < 2u)
        return STATUS_CODE_SUCCESS;

    unsigned int nNonEmpty(0u);
    bool hasAnyTrackless(false);
    bool hasAnyAboveMinInner(false);
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster(*iter);
        if (0u == pCluster->GetNCaloHits())
            continue;
        ++nNonEmpty;
        if (pCluster->GetAssociatedTrackList().empty())
            hasAnyTrackless = true;
        if (pCluster->GetInnerPseudoLayer() >= m_minClusterInnerLayer)
            hasAnyAboveMinInner = true;
    }

    if ((nNonEmpty < 2u) || !hasAnyTrackless || !hasAnyAboveMinInner)
        return STATUS_CODE_SUCCESS;

    // Apply preselection and order clusters by inner layer
    m_clusterVector.clear();
    m_clusterVector.reserve(pClusterList->size());
    bool hasMergeableTrackless(false);
    bool hasMergeableAboveMinInner(false);
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster(*iter);
        if (ClusterHelper::CanMergeCluster(this->GetPandora(), pCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
        {
            m_clusterVector.push_back(pCluster);
            if (pCluster->GetAssociatedTrackList().empty())
                hasMergeableTrackless = true;
            if (pCluster->GetInnerPseudoLayer() >= m_minClusterInnerLayer)
                hasMergeableAboveMinInner = true;
        }
    }

    const size_t nClusters(m_clusterVector.size());
    if ((nClusters < 2u) || !hasMergeableTrackless || !hasMergeableAboveMinInner)
        return STATUS_CODE_SUCCESS;

    std::sort(m_clusterVector.begin(), m_clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const float maxBoundingSeparation(std::sqrt(m_maxGenericDistance * m_maxGenericDistance + m_maxParallelDistance * m_maxParallelDistance));
    const float hadronicEnergyResolution(PandoraContentApi::GetSettings(*this)->GetHadronicEnergyResolution());

    m_infos.clear();
    m_infos.reserve(nClusters);
    for (size_t k = 0; k < nClusters; ++k)
        m_infos.emplace_back(m_clusterVector[k]);

    for (int i = static_cast<int>(nClusters) - 1; i >= 0; --i)
    {
        ClusterMergeInfo &dInfo(m_infos[static_cast<size_t>(i)]);
        const Cluster *const pDaughterCluster(dInfo.pCluster);

        if ((NULL == pDaughterCluster) || dInfo.hasTracks || !dInfo.canMerge)
            continue;

        const unsigned int daughterInnerLayer(dInfo.innerLayer);
        const unsigned int daughterOuterLayer(dInfo.outerLayer);
        const float daughterHadronicEnergy(dInfo.hadronicEnergy);

        const unsigned int startLayer(daughterInnerLayer);
        const unsigned int endLayer(daughterInnerLayer + m_nGenericDistanceLayers);
        const unsigned int minExamLayer((startLayer > m_nAdjacentLayersToExamine) ? (startLayer - m_nAdjacentLayersToExamine) : 0u);
        const unsigned int maxExamLayer(endLayer + m_nAdjacentLayersToExamine);
        const unsigned int nExamSlots(maxExamLayer - minExamLayer + 1u);

        m_daughterHeadPositions.clear();
        m_daughterHeadPositions.reserve(pDaughterCluster->GetNCaloHits());
        m_daughterSlotOffsets.resize(nExamSlots + 1u);

        // Flatten daughter head hits [minExamLayer..maxExamLayer] and build tight headSphere
        const OrderedCaloHitList &ohlD(pDaughterCluster->GetOrderedCaloHitList());
        float headSumX(0.f), headSumY(0.f), headSumZ(0.f);
        unsigned int filledSlot(0u);

        for (OrderedCaloHitList::const_iterator lIter = ohlD.begin(), lIterEnd = ohlD.end(); lIter != lIterEnd; ++lIter)
        {
            const unsigned int layerD(lIter->first);
            if (layerD > maxExamLayer)
                break;

            if (layerD >= minExamLayer)
            {
                const unsigned int slot(layerD - minExamLayer);
                while (filledSlot <= slot)
                    m_daughterSlotOffsets[filledSlot++] = static_cast<uint32_t>(m_daughterHeadPositions.size());

                for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
                {
                    const CartesianVector &pos((*hIter)->GetPositionVector());
                    m_daughterHeadPositions.push_back(pos);
                    headSumX += pos.GetX();
                    headSumY += pos.GetY();
                    headSumZ += pos.GetZ();
                }
            }
        }

        while (filledSlot <= nExamSlots)
            m_daughterSlotOffsets[filledSlot++] = static_cast<uint32_t>(m_daughterHeadPositions.size());

        const unsigned int nHeadHits(static_cast<unsigned int>(m_daughterHeadPositions.size()));
        CartesianVector headCentre(0.f, 0.f, 0.f);
        float headRadius(0.f);
        if (nHeadHits > 0u)
        {
            const float invN(1.f / static_cast<float>(nHeadHits));
            headCentre = CartesianVector(headSumX * invN, headSumY * invN, headSumZ * invN);
            float maxHeadDist2(0.f);
            for (unsigned int hi = 0u; hi < nHeadHits; ++hi)
            {
                const float d2(headCentre.GetDistanceSquared(m_daughterHeadPositions[hi]));
                if (d2 > maxHeadDist2)
                    maxHeadDist2 = d2;
            }
            headRadius = std::sqrt(maxHeadDist2);
        }
        else
        {
            if (!dInfo.sphereValid)
            {
                dInfo.centre = ClusterHelper::GetClusterBoundingSphere(pDaughterCluster, dInfo.radius);
                dInfo.sphereValid = true;
            }
            headCentre = dInfo.centre;
            headRadius = dInfo.radius;
        }

        int bestParentIdx(-1);
        float bestParentHadronicEnergy(0.f);
        float minGenericDistance(m_maxGenericDistance);

        for (size_t j = 0; j < nClusters; ++j)
        {
            ClusterMergeInfo &pInfo(m_infos[j]);
            const Cluster *const pParentCluster(pInfo.pCluster);

            if ((NULL == pParentCluster) || (i == static_cast<int>(j)) || !pInfo.canMerge)
                continue;

            const unsigned int parentInnerLayer(pInfo.innerLayer);
            const unsigned int parentOuterLayer(pInfo.outerLayer);

            if ((daughterInnerLayer < m_minClusterInnerLayer) && (parentInnerLayer < m_minClusterInnerLayer))
                continue;

            const int layerSpan1(static_cast<int>(parentOuterLayer) - static_cast<int>(daughterInnerLayer));
            const int layerSpan2(static_cast<int>(daughterOuterLayer) - static_cast<int>(parentInnerLayer));
            const int layerSpan(std::min(layerSpan1, layerSpan2));
            if (layerSpan < m_minLayerSpan)
                continue;

            if (!pInfo.showerStartValid)
            {
                pInfo.showerStartLayer = pParentCluster->GetShowerStartLayer(this->GetPandora());
                pInfo.showerStartValid = true;
            }

            const int showerLayerSpan(static_cast<int>(daughterInnerLayer) - static_cast<int>(pInfo.showerStartLayer));
            if (showerLayerSpan < m_minShowerLayerSpan)
                continue;

            const float parentHadronicEnergy(pInfo.hadronicEnergy);
            if (pInfo.trackEnergySum > 0.f)
            {
                const float sigmaE(hadronicEnergyResolution * pInfo.trackEnergySum / std::sqrt(pInfo.trackEnergySum));
                if (sigmaE < std::numeric_limits<float>::epsilon())
                    return STATUS_CODE_FAILURE;

                const float clusterEnergySum(daughterHadronicEnergy + parentHadronicEnergy);
                const float chi((clusterEnergySum - pInfo.trackEnergySum) / sigmaE);
                const float chi0((parentHadronicEnergy - pInfo.trackEnergySum) / sigmaE);

                if ((chi > m_maxTrackClusterChi) || ((chi * chi - chi0 * chi0) > m_maxTrackClusterDChi2))
                    continue;
            }

            // Parent must have at least one layer in [startLayer, endLayer]
            if ((parentOuterLayer < startLayer) || (parentInnerLayer > endLayer))
                continue;

            if (!pInfo.sphereValid)
            {
                pInfo.centre = ClusterHelper::GetClusterBoundingSphere(pParentCluster, pInfo.radius);
                pInfo.sphereValid = true;
            }

            // Tight headSphere bounding check (squared, no sqrt)
            const float maxAllowedCentreDist(maxBoundingSeparation + headRadius + pInfo.radius + 1e-2f);
            if (headCentre.GetDistanceSquared(pInfo.centre) > (maxAllowedCentreDist * maxAllowedCentreDist))
                continue;

            float genericDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != this->GetGenericDistanceBetweenClusters(pParentCluster, headCentre, headRadius, minExamLayer, maxExamLayer,
                m_daughterHeadPositions.data(), m_daughterSlotOffsets.data(), startLayer, endLayer, minGenericDistance, genericDistance))
            {
                continue;
            }

            if ((genericDistance < minGenericDistance) ||
                ((genericDistance == minGenericDistance) && (parentHadronicEnergy > bestParentHadronicEnergy)))
            {
                minGenericDistance = genericDistance;
                bestParentIdx = static_cast<int>(j);
                bestParentHadronicEnergy = parentHadronicEnergy;
            }
        }

        if (bestParentIdx < 0)
            continue;

        ClusterMergeInfo &bestPInfo(m_infos[static_cast<size_t>(bestParentIdx)]);
        const Cluster *const pBestParentCluster(bestPInfo.pCluster);

        const CartesianVector parentInnerLayerCentroid(pBestParentCluster->GetCentroid(bestPInfo.innerLayer));
        const CartesianVector daughterInnerLayerCentroid(pDaughterCluster->GetCentroid(daughterInnerLayer));
        const float innerLayerSeparation((parentInnerLayerCentroid - daughterInnerLayerCentroid).GetMagnitude());

        if (innerLayerSeparation > m_maxInnerLayerSeparation)
            continue;

        if (this->IsClusterFragment(pBestParentCluster, pDaughterCluster))
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            dInfo.pCluster = NULL;

            bestPInfo = ClusterMergeInfo(pBestParentCluster);
            bestPInfo.canMerge = ClusterHelper::CanMergeCluster(this->GetPandora(), pBestParentCluster, m_canMergeMinMipFraction, m_canMergeMaxRms);
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ProximityBasedMergingAlgorithm::GetGenericDistanceBetweenClusters(const Cluster *const pParentCluster,
    const CartesianVector &headCentre, const float headRadius,
    const unsigned int minExamLayer, const unsigned int maxExamLayer,
    const CartesianVector *const daughterHeadPositions, const uint32_t *const daughterSlotOffsets,
    const unsigned int startLayer, const unsigned int endLayer, const float maxGenericDistCutoff, float &distance) const
{
    bool distanceFound(false);
    float minDistance(std::numeric_limits<float>::max());
    float activePerpCap(maxGenericDistCutoff);
    const float initBound(maxGenericDistCutoff * 1.0001f + 1e-3f);
    float minDistanceSqBound(initBound * initBound);
    const float headRadiusScaled(headRadius * 1.0001f + 1e-2f);
    const float maxHeadParallel(m_maxParallelDistance + headRadiusScaled);

    const OrderedCaloHitList &orderedCaloHitListP(pParentCluster->GetOrderedCaloHitList());
    const unsigned int actualStart(std::max(startLayer, pParentCluster->GetInnerPseudoLayer()));
    const unsigned int actualEnd(std::min(endLayer, pParentCluster->GetOuterPseudoLayer()));

    for (OrderedCaloHitList::const_iterator iterP = orderedCaloHitListP.lower_bound(actualStart), iterPEnd = orderedCaloHitListP.end();
         iterP != iterPEnd; ++iterP)
    {
        const unsigned int iLayer(iterP->first);
        if (iLayer > actualEnd)
            break;

        const unsigned int firstExaminationLayer((iLayer > m_nAdjacentLayersToExamine) ? (iLayer - m_nAdjacentLayersToExamine) : 0u);
        const unsigned int lastExaminationLayer(std::min(maxExamLayer, iLayer + m_nAdjacentLayersToExamine));
        const uint32_t dBegin(daughterSlotOffsets[firstExaminationLayer - minExamLayer]);
        const uint32_t dEnd(daughterSlotOffsets[lastExaminationLayer - minExamLayer + 1u]);

        if (dBegin == dEnd)
            continue;

        for (CaloHitList::const_iterator hitIterP = iterP->second->begin(), hitIterPEnd = iterP->second->end(); hitIterP != hitIterPEnd; ++hitIterP)
        {
            const CartesianVector &positionP((*hitIterP)->GetPositionVector());
            const CartesianVector &directionP((*hitIterP)->GetExpectedDirection());

            const CartesianVector headDiff(positionP - headCentre);
            if (std::fabs(directionP.GetDotProduct(headDiff)) > maxHeadParallel)
                continue;

            const float maxHeadPerp(activePerpCap + headRadiusScaled);
            if (directionP.GetCrossProduct(headDiff).GetMagnitudeSquared() > (maxHeadPerp * maxHeadPerp))
                continue;

            for (uint32_t di = dBegin; di < dEnd; ++di)
            {
                const CartesianVector positionDifference(positionP - daughterHeadPositions[di]);
                const float parallelDistance(std::fabs(directionP.GetDotProduct(positionDifference)));

                if (!(parallelDistance < m_maxParallelDistance))
                    continue;

                const float perpDist2(directionP.GetCrossProduct(positionDifference).GetMagnitudeSquared());
                if (perpDist2 > minDistanceSqBound)
                    continue;

                const float perpendicularDistance(std::sqrt(perpDist2));
                if (perpendicularDistance < minDistance)
                {
                    distanceFound = true;
                    minDistance = perpendicularDistance;
                    if (perpendicularDistance < activePerpCap)
                    {
                        activePerpCap = perpendicularDistance;
                        const float b(perpendicularDistance * 1.0001f + 1e-4f);
                        minDistanceSqBound = b * b;
                    }
                }
            }
        }
    }

    if (!distanceFound)
        return STATUS_CODE_NOT_FOUND;

    distance = minDistance;
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ProximityBasedMergingAlgorithm::IsClusterFragment(const Cluster *const pParentCluster, const Cluster *const pDaughterCluster) const
{
    // Must meet one of following criteria if we are to identify daughter cluster as a fragment of parent:

    // 1. Large fraction of hits in clusters that are deemed to be "close"
    const float closeHitFraction(FragmentRemovalHelper::GetFractionOfCloseHits(pDaughterCluster, pParentCluster, m_closeHitThreshold));

    if ((closeHitFraction - m_minCloseHitFraction) > std::numeric_limits<float>::epsilon())
    {
        return true;
    }

    // 2. Large fraction of cluster overlap layers that are deemed to be "in contact"
    float contactFraction(0.);
    unsigned int nContactLayers(0);

    StatusCode statusCode = FragmentRemovalHelper::GetClusterContactDetails(pDaughterCluster, pParentCluster, m_clusterContactThreshold,
        nContactLayers, contactFraction);

    if ((STATUS_CODE_SUCCESS == statusCode) && ((contactFraction - m_minContactFraction) > std::numeric_limits<float>::epsilon()))
    {
        return true;
    }

    // 3. Small distance between extrapolation of parent-associated track helices and daughter cluster
    const unsigned int daughterInnerLayer(pDaughterCluster->GetInnerPseudoLayer());
    const float daughterZCoordinate(pDaughterCluster->GetCentroid(daughterInnerLayer).GetZ());
    const TrackList &parentTrackList(pParentCluster->GetAssociatedTrackList());
    const float bField(PandoraContentApi::GetPlugins(*this)->GetBFieldPlugin()->GetBField(CartesianVector(0.f, 0.f, 0.f)));

    for (TrackList::const_iterator trackIter = parentTrackList.begin(), trackIterEnd = parentTrackList.end(); trackIter != trackIterEnd; ++trackIter)
    {
        // First sanity check helix pathlength from calorimeter surface to daughter cluster candidate
        const Track *const pTrack(*trackIter);
        const Helix helix(pTrack->GetTrackStateAtCalorimeter().GetPosition(), pTrack->GetTrackStateAtCalorimeter().GetMomentum(), pTrack->GetCharge(), bField);

        const CartesianVector &momentum(helix.GetMomentum());
        const float deltaZ(std::fabs(helix.GetReferencePoint().GetZ() - daughterZCoordinate));

        if ((std::fabs(momentum.GetZ()) < std::numeric_limits<float>::epsilon()) || ((momentum.GetMagnitude() / momentum.GetZ()) * deltaZ > m_maxHelixPathlengthToDaughter))
        {
            continue;
        }

        // Then check average distance between helix projection and daughter cluster
        float closestDistanceToHit(std::numeric_limits<float>::max()), meanDistanceToHits(std::numeric_limits<float>::max());

        if (STATUS_CODE_SUCCESS != FragmentRemovalHelper::GetClusterHelixDistance(pDaughterCluster, helix, daughterInnerLayer,
            daughterInnerLayer + m_helixDistanceNLayers, m_helixDistanceMaxOccupiedLayers, closestDistanceToHit, meanDistanceToHits))
        {
            continue;
        }

        if (meanDistanceToHits < m_maxClusterHelixDistance)
        {
            return true;
        }
    }

    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ProximityBasedMergingAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ProcessFirstAlgorithm(*this, xmlHandle, m_trackClusterAssociationAlgName));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinClusterInnerLayer", m_minClusterInnerLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinLayerSpan", m_minLayerSpan));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinShowerLayerSpan", m_minShowerLayerSpan));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterChi", m_maxTrackClusterChi));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterDChi2", m_maxTrackClusterDChi2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NGenericDistanceLayers", m_nGenericDistanceLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxGenericDistance", m_maxGenericDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NAdjacentLayersToExamine", m_nAdjacentLayersToExamine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxParallelDistance", m_maxParallelDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxInnerLayerSeparation", m_maxInnerLayerSeparation));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClusterContactThreshold", m_clusterContactThreshold));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinContactFraction", m_minContactFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CloseHitThreshold", m_closeHitThreshold));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCloseHitFraction", m_minCloseHitFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxHelixPathlengthToDaughter", m_maxHelixPathlengthToDaughter));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "HelixDistanceNLayers", m_helixDistanceNLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "HelixDistanceMaxOccupiedLayers", m_helixDistanceMaxOccupiedLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxClusterHelixDistance", m_maxClusterHelixDistance));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
