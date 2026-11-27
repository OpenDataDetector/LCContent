/**
 *  @file   LCContent/src/LCTrackClusterAssociation/TrackRecoveryAlgorithm.cc
 * 
 *  @brief  Implementation of the track recovery algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTrackClusterAssociation/TrackRecoveryAlgorithm.h"

using namespace pandora;

namespace lc_content
{

TrackRecoveryAlgorithm::TrackRecoveryAlgorithm() :
    m_maxTrackZStart(100.f),
    m_maxAbsoluteTrackClusterChi(2.f),
    m_endCapMaxTrackClusterDistance1(100.f),
    m_endCapMaxTrackClusterDistance2(250.f),
    m_barrelMaxTrackClusterDistance(10.f),
    m_maxSearchLayer(19),
    m_parallelDistanceCut(100.f),
    m_minTrackClusterCosAngle(0.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackRecoveryAlgorithm::Run()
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
        if (pTrack->HasAssociatedCluster() || !pTrack->CanFormPfo() || !pTrack->GetDaughterList().empty())
            continue;

        const float zStart(std::fabs(pTrack->GetTrackStateAtStart().GetPosition().GetZ()));
        if ((zStart > m_maxTrackZStart) && pTrack->GetParentList().empty())
            continue;

        trackVector.push_back(pTrack);
    }

    if (trackVector.empty())
        return STATUS_CODE_SUCCESS;

    std::sort(trackVector.begin(), trackVector.end(), PointerLessThan<Track>());

    // For its first usable track the reference loops over every cluster without tracks and reads its track comparison
    // energy. That fills the Cluster energy-correction cache at a moment when the cluster has no track, and the cache is
    // not reset when a track is associated later. Reproduce those fills before any spatial pruning.
    if (!(trackVector.front()->GetEnergyAtDca() < std::numeric_limits<float>::epsilon()) &&
        !(PandoraContentApi::GetSettings(*this)->GetHadronicEnergyResolution() < std::numeric_limits<float>::epsilon()))
    {
        for (ClusterList::const_iterator iterC = pClusterList->begin(), iterCEnd = pClusterList->end(); iterC != iterCEnd; ++iterC)
        {
            const Cluster *const pCluster(*iterC);
            if (pCluster->GetAssociatedTrackList().empty() && (0 != pCluster->GetNCaloHits()))
                (void) pCluster->GetTrackComparisonEnergy(this->GetPandora());
        }
    }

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
        float           trackCompE;
        int8_t          isLeaving;
        uint8_t         hasMeta;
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
        cc.trackCompE = 0.f;
        cc.isLeaving = -1;
        cc.hasMeta = 0u;
        cc.alive = 1u;
        candClusters.push_back(cc);
    }

    if (candClusters.empty())
        return STATUS_CODE_SUCCESS;

    const Pandora &pandora(this->GetPandora());
    const float hadronicEnergyResolution(PandoraContentApi::GetSettings(*this)->GetHadronicEnergyResolution());
    const float maxEndCapDist(std::max(m_endCapMaxTrackClusterDistance1, m_endCapMaxTrackClusterDistance2));
    const float endCapBoxPad(std::sqrt(m_parallelDistanceCut * m_parallelDistanceCut + maxEndCapDist * maxEndCapDist) * 1.001f + 2.f);
    const float barrelBoxPad(std::sqrt(m_parallelDistanceCut * m_parallelDistanceCut + m_barrelMaxTrackClusterDistance * m_barrelMaxTrackClusterDistance) * 1.001f + 2.f);

    // Loop over all unassociated tracks in the current track list
    for (TrackVector::const_iterator iterT = trackVector.begin(), iterTEnd = trackVector.end(); iterT != iterTEnd; ++iterT)
    {
        const Track *const pTrack = *iterT;
        if (pTrack->HasAssociatedCluster())
            continue;

        // Extract track energy resolution information
        const float trackEnergy(pTrack->GetEnergyAtDca());

        if ((trackEnergy < std::numeric_limits<float>::epsilon()) || (hadronicEnergyResolution < std::numeric_limits<float>::epsilon()))
            return STATUS_CODE_FAILURE;

        const float sigmaE(hadronicEnergyResolution * trackEnergy / std::sqrt(trackEnergy));
        const CartesianVector &trackPos(pTrack->GetTrackStateAtCalorimeter().GetPosition());
        const float boxPad(pTrack->IsProjectedToEndCap() ? endCapBoxPad : barrelBoxPad);
        const float qMinX(trackPos.GetX() - boxPad), qMaxX(trackPos.GetX() + boxPad);
        const float qMinY(trackPos.GetY() - boxPad), qMaxY(trackPos.GetY() + boxPad);
        const float qMinZ(trackPos.GetZ() - boxPad), qMaxZ(trackPos.GetZ() + boxPad);

        // Identify best cluster to be associated with this track, based on energy consistency and proximity
        int bestIdx(-1);
        float minEnergyDifference(std::numeric_limits<float>::max());
        float smallestTrackClusterDistance(std::numeric_limits<float>::max());

        for (size_t ci = 0, ciEnd = candClusters.size(); ci < ciEnd; ++ci)
        {
            CandCluster &cc(candClusters[ci]);
            if ((0u == cc.alive) ||
                (cc.maxX < qMinX) || (cc.minX > qMaxX) ||
                (cc.maxY < qMinY) || (cc.minY > qMaxY) ||
                (cc.maxZ < qMinZ) || (cc.minZ > qMaxZ))
            {
                continue;
            }

            if (0u == cc.hasMeta)
            {
                cc.isLeaving = ClusterHelper::IsClusterLeavingDetector(cc.pCluster) ? 1 : 0;
                cc.trackCompE = cc.pCluster->GetTrackComparisonEnergy(pandora);
                cc.hasMeta = 1u;
            }

            const float deltaE(cc.trackCompE - trackEnergy);
            const float chi(deltaE / sigmaE);

            if ((std::fabs(chi) < m_maxAbsoluteTrackClusterChi) || ((0 != cc.isLeaving) && (chi < 0.f)))
            {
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
        }

        if (bestIdx < 0)
            continue;

        CandCluster &bestCC(candClusters[bestIdx]);
        const Cluster *const pBestCluster(bestCC.pCluster);

        // Should track be associated with "best" cluster? Depends on whether track reaches EndCap or Barrel:
        if (pTrack->IsProjectedToEndCap())
        {
            if ((smallestTrackClusterDistance < m_endCapMaxTrackClusterDistance1) ||
                ((smallestTrackClusterDistance < m_endCapMaxTrackClusterDistance2) && (bestCC.trackCompE < trackEnergy)))
            {
                PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddTrackClusterAssociation(*this, pTrack, pBestCluster));
                bestCC.alive = 0u;
            }
        }
        else
        {
            if (smallestTrackClusterDistance < m_barrelMaxTrackClusterDistance)
            {
                PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddTrackClusterAssociation(*this, pTrack, pBestCluster));
                bestCC.alive = 0u;
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackRecoveryAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackZStart", m_maxTrackZStart));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxAbsoluteTrackClusterChi", m_maxAbsoluteTrackClusterChi));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EndCapMaxTrackClusterDistance1", m_endCapMaxTrackClusterDistance1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EndCapMaxTrackClusterDistance2", m_endCapMaxTrackClusterDistance2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "BarrelMaxTrackClusterDistance", m_barrelMaxTrackClusterDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxSearchLayer", m_maxSearchLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ParallelDistanceCut", m_parallelDistanceCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinTrackClusterCosAngle", m_minTrackClusterCosAngle));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
