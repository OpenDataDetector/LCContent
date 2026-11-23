/**
 *  @file   LCContent/src/LCTrackClusterAssociation/TrackRecoveryInteractionsAlgorithm.cc
 * 
 *  @brief  Implementation of the track recovery interactions algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/ReclusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTrackClusterAssociation/TrackRecoveryInteractionsAlgorithm.h"

using namespace pandora;

namespace lc_content
{

TrackRecoveryInteractionsAlgorithm::TrackRecoveryInteractionsAlgorithm() :
    m_maxTrackClusterDistance(200.f),
    m_trackClusterDistanceCut(100.f),
    m_clusterEnergyCut(0.5f),
    m_directionCosineCut(0.9f),
    m_maxTrackAssociationChi(2.f),
    m_maxSearchLayer(19),
    m_parallelDistanceCut(100.f),
    m_minTrackClusterCosAngle(0.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackRecoveryInteractionsAlgorithm::Run()
{
    const TrackList *pTrackList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pTrackList));

    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    if (pTrackList->empty() || pClusterList->empty())
        return STATUS_CODE_SUCCESS;

    TrackVector trackVector;
    trackVector.reserve(pTrackList->size());
    for (TrackList::const_iterator iterT = pTrackList->begin(), iterTEnd = pTrackList->end(); iterT != iterTEnd; ++iterT)
    {
        const Track *const pTrack(*iterT);
        if (!pTrack->HasAssociatedCluster() && pTrack->CanFormPfo() && pTrack->GetDaughterList().empty())
            trackVector.push_back(pTrack);
    }

    if (trackVector.empty())
        return STATUS_CODE_SUCCESS;

    std::sort(trackVector.begin(), trackVector.end(), PointerLessThan<Track>());

    struct CandCluster
    {
        const Cluster  *pCluster;
        float           minX;
        float           minY;
        float           minZ;
        float           maxX;
        float           maxY;
        float           maxZ;
        float           hadEnergy;
        uint8_t         alive;
    };

    std::vector<CandCluster> candClusters;
    candClusters.reserve(pClusterList->size());

    for (ClusterList::const_iterator iterC = pClusterList->begin(), iterCEnd = pClusterList->end(); iterC != iterCEnd; ++iterC)
    {
        const Cluster *const pCluster(*iterC);
        if (!pCluster->GetAssociatedTrackList().empty() || (0 == pCluster->GetNCaloHits()) || (pCluster->GetInnerPseudoLayer() > m_maxSearchLayer))
            continue;

        float cMinX(std::numeric_limits<float>::max());
        float cMinY(std::numeric_limits<float>::max());
        float cMinZ(std::numeric_limits<float>::max());
        float cMaxX(-std::numeric_limits<float>::max());
        float cMaxY(-std::numeric_limits<float>::max());
        float cMaxZ(-std::numeric_limits<float>::max());
        bool hasHits(false);

        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator lIter = ohl.begin(), lIterEnd = ohl.end(); lIter != lIterEnd; ++lIter)
        {
            if (lIter->first > m_maxSearchLayer)
                break;

            for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
            {
                const CartesianVector &pos((*hIter)->GetPositionVector());
                const float hx(pos.GetX()), hy(pos.GetY()), hz(pos.GetZ());
                if (hx < cMinX) cMinX = hx;
                if (hy < cMinY) cMinY = hy;
                if (hz < cMinZ) cMinZ = hz;
                if (hx > cMaxX) cMaxX = hx;
                if (hy > cMaxY) cMaxY = hy;
                if (hz > cMaxZ) cMaxZ = hz;
                hasHits = true;
            }
        }

        if (!hasHits)
            continue;

        CandCluster cc;
        cc.pCluster = pCluster;
        cc.minX = cMinX;
        cc.minY = cMinY;
        cc.minZ = cMinZ;
        cc.maxX = cMaxX;
        cc.maxY = cMaxY;
        cc.maxZ = cMaxZ;
        cc.hadEnergy = pCluster->GetHadronicEnergy();
        cc.alive = 1u;
        candClusters.push_back(cc);
    }

    if (candClusters.empty())
        return STATUS_CODE_SUCCESS;

    const float parSafe((m_parallelDistanceCut * 1.0005f) + 1.f);
    const float perpSafe((m_maxTrackClusterDistance * 1.001f) + 1.f);

    // Loop over all unassociated tracks in the current track list
    for (TrackVector::const_iterator iterT = trackVector.begin(), iterTEnd = trackVector.end(); iterT != iterTEnd; ++iterT)
    {
        const Track *const pTrack = *iterT;
        if (pTrack->HasAssociatedCluster())
            continue;

        const TrackState &calState(pTrack->GetTrackStateAtCalorimeter());
        const CartesianVector &trackPos(calState.GetPosition());
        const CartesianVector trackDir(calState.GetMomentum().GetUnitVector());
        const float tx(trackPos.GetX()), ty(trackPos.GetY()), tz(trackPos.GetZ());
        const float halfX((parSafe * std::fabs(trackDir.GetX())) + perpSafe);
        const float halfY((parSafe * std::fabs(trackDir.GetY())) + perpSafe);
        const float halfZ((parSafe * std::fabs(trackDir.GetZ())) + perpSafe);
        const float qMinX(tx - halfX), qMaxX(tx + halfX);
        const float qMinY(ty - halfY), qMaxY(ty + halfY);
        const float qMinZ(tz - halfZ), qMaxZ(tz + halfZ);
        const float trackEnergy(pTrack->GetEnergyAtDca());

        // Identify best cluster to be associated with this track, based on energy consistency and proximity
        int bestIdx(-1);
        float minEnergyDifference(std::numeric_limits<float>::max());
        float smallestTrackClusterDistance(std::numeric_limits<float>::max());

        for (size_t ci = 0, ciEnd = candClusters.size(); ci < ciEnd; ++ci)
        {
            const CandCluster &cc(candClusters[ci]);
            if ((0u == cc.alive) ||
                (cc.maxX < qMinX) || (cc.minX > qMaxX) ||
                (cc.maxY < qMinY) || (cc.minY > qMaxY) ||
                (cc.maxZ < qMinZ) || (cc.minZ > qMaxZ))
            {
                continue;
            }

            float trackClusterDistance(std::numeric_limits<float>::max());

            if (STATUS_CODE_SUCCESS != ClusterHelper::GetTrackClusterDistance(pTrack, cc.pCluster, m_maxSearchLayer, m_parallelDistanceCut,
                m_minTrackClusterCosAngle, trackClusterDistance))
            {
                continue;
            }

            const float energyDifference(std::fabs(cc.hadEnergy - trackEnergy));

            if ((trackClusterDistance < smallestTrackClusterDistance) ||
                ((trackClusterDistance == smallestTrackClusterDistance) && (energyDifference < minEnergyDifference)))
            {
                smallestTrackClusterDistance = trackClusterDistance;
                bestIdx = static_cast<int>(ci);
                minEnergyDifference = energyDifference;
            }
        }

        if ((bestIdx < 0) || (smallestTrackClusterDistance > m_maxTrackClusterDistance))
            continue;

        CandCluster &bestCC(candClusters[bestIdx]);
        const Cluster *const pBestCluster(bestCC.pCluster);

        // Should track be associated with "best" cluster?
        const float clusterEnergy(pBestCluster->GetTrackComparisonEnergy(this->GetPandora()));

        if ((smallestTrackClusterDistance > m_trackClusterDistanceCut) && (clusterEnergy > m_clusterEnergyCut))
        {
            const CartesianVector &trackCalorimeterPosition(pTrack->GetTrackStateAtCalorimeter().GetPosition());
            const CartesianVector &trackerEndPosition(pTrack->GetTrackStateAtEnd().GetPosition());
            const CartesianVector innerLayerCentroid(pBestCluster->GetCentroid(pBestCluster->GetInnerPseudoLayer()));

            const CartesianVector trackerToTrackCalorimeterUnitVector((trackCalorimeterPosition - trackerEndPosition).GetUnitVector());
            const CartesianVector trackerToClusterUnitVector((innerLayerCentroid - trackerEndPosition).GetUnitVector());

            const float directionCosine(trackerToClusterUnitVector.GetDotProduct(trackerToTrackCalorimeterUnitVector));

            if (directionCosine < m_directionCosineCut)
                continue;
        }

        const float chi(ReclusterHelper::GetTrackClusterCompatibility(this->GetPandora(), clusterEnergy, trackEnergy));

        if (chi < m_maxTrackAssociationChi)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddTrackClusterAssociation(*this, pTrack, pBestCluster));
            bestCC.alive = 0u;
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackRecoveryInteractionsAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterDistance", m_maxTrackClusterDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TrackClusterDistanceCut", m_trackClusterDistanceCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClusterEnergyCut", m_clusterEnergyCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "DirectionCosineCut", m_directionCosineCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackAssociationChi", m_maxTrackAssociationChi));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxSearchLayer", m_maxSearchLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ParallelDistanceCut", m_parallelDistanceCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinTrackClusterCosAngle", m_minTrackClusterCosAngle));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
