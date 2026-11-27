/**
 *  @file   LCContent/src/LCTrackClusterAssociation/TrackRecoveryHelixAlgorithm.cc
 * 
 *  @brief  Implementation of the track recovery helix algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/FastClusterGeom.h"
#include "LCHelpers/FragmentRemovalHelper.h"
#include "LCHelpers/ReclusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTrackClusterAssociation/TrackRecoveryHelixAlgorithm.h"

#include <cmath>
#include <limits>
#include <vector>

using namespace pandora;

namespace lc_content
{

TrackRecoveryHelixAlgorithm::TrackRecoveryHelixAlgorithm() :
    m_maxTrackClusterDeltaZ(250.f),
    m_maxAbsoluteTrackClusterChi(2.5f),
    m_maxLayersCrossed(50),
    m_maxSearchLayer(19),
    m_parallelDistanceCut(100.f),
    m_minTrackClusterCosAngle(0.f),
    m_helixComparisonNLayers(20),
    m_helixComparisonMaxOccupiedLayers(9),
    m_maxTrackClusterDistance(100.f),
    m_maxClosestHelixClusterDistance(100.f),
    m_maxMeanHelixClusterDistance(150.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackRecoveryHelixAlgorithm::Run()
{
    TrackAssociationInfoMap trackAssociationInfoMap;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetTrackAssociationInfoMap(trackAssociationInfoMap));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->MakeTrackClusterAssociations(trackAssociationInfoMap));

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackRecoveryHelixAlgorithm::GetTrackAssociationInfoMap(TrackAssociationInfoMap &trackAssociationInfoMap) const
{
    const TrackList *pTrackList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pTrackList));

    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    if (pTrackList->empty() || pClusterList->empty())
        return STATUS_CODE_SUCCESS;

    TrackVector unassocTracks;
    unassocTracks.reserve(pTrackList->size());
    for (TrackList::const_iterator iterT = pTrackList->begin(), iterTEnd = pTrackList->end(); iterT != iterTEnd; ++iterT)
    {
        const Track *const pTrack(*iterT);
        if (!pTrack->HasAssociatedCluster() && pTrack->CanFormPfo() && pTrack->GetDaughterList().empty())
            unassocTracks.push_back(pTrack);
    }

    if (unassocTracks.empty())
        return STATUS_CODE_SUCCESS;

    const Pandora &pandora(this->GetPandora());

    struct CandCluster
    {
        const Cluster      *pCluster;
        unsigned int        innerLayer;
        float               clusterZ;
        float               trackCompE;
        bool                hasTrackCompE;
        FastClusterGeom     geom;
    };

    std::vector<CandCluster> candClusters;
    candClusters.reserve(pClusterList->size());

    for (ClusterList::const_iterator iterC = pClusterList->begin(), iterCEnd = pClusterList->end(); iterC != iterCEnd; ++iterC)
    {
        const Cluster *const pCluster(*iterC);
        if (!pCluster->GetAssociatedTrackList().empty() || (0 == pCluster->GetNCaloHits()) || pCluster->PassPhotonId(pandora))
            continue;

        CandCluster cc;
        cc.pCluster = pCluster;
        cc.innerLayer = pCluster->GetInnerPseudoLayer();
        cc.clusterZ = pCluster->GetCentroid(cc.innerLayer).GetZ();
        // The track comparison energy is read on first use below, where the reference reads it: the call fills the
        // Cluster energy-correction cache, which is not reset when a track is associated later.
        cc.trackCompE = 0.f;
        cc.hasTrackCompE = false;
        cc.geom.Build(pCluster, false);
        candClusters.push_back(std::move(cc));
    }

    if (candClusters.empty())
        return STATUS_CODE_SUCCESS;

    const float bField(PandoraContentApi::GetPlugins(*this)->GetBFieldPlugin()->GetBField(CartesianVector(0.f, 0.f, 0.f)));
    const float parSafe((m_parallelDistanceCut * 1.0005f) + 1.f);
    const float trkDistSafe((m_maxTrackClusterDistance * 1.001f) + 1.f);
    const float hlxDistSafe((m_maxClosestHelixClusterDistance * 1.001f) + 1.f);

    // Loop over all unassociated tracks in the current track list
    for (size_t ti = 0, tiEnd = unassocTracks.size(); ti < tiEnd; ++ti)
    {
        const Track *const pTrack(unassocTracks[ti]);
        const TrackState &calState(pTrack->GetTrackStateAtCalorimeter());
        const CartesianVector &trackPos(calState.GetPosition());
        const CartesianVector trackDir(calState.GetMomentum().GetUnitVector());

        const Helix helix(trackPos, calState.GetMomentum(), pTrack->GetCharge(), bField);
        const CartesianVector &refPt(helix.GetReferencePoint());
        const float phi0Ref(std::atan2(refPt.GetY() - helix.GetYCentre(), refPt.GetX() - helix.GetXCentre()));
        const float xC(helix.GetXCentre());
        const float yC(helix.GetYCentre());
        const float rad(helix.GetRadius());
        const bool zeroMomZ(std::fabs(helix.GetMomentum().GetZ()) < std::numeric_limits<float>::epsilon());

        const float trackEnergy(pTrack->GetEnergyAtDca());
        const float trackCalorimeterZPosition(trackPos.GetZ());

        const float tx(trackPos.GetX()), ty(trackPos.GetY()), tz(trackPos.GetZ());
        const float halfX((parSafe * std::fabs(trackDir.GetX())) + trkDistSafe);
        const float halfY((parSafe * std::fabs(trackDir.GetY())) + trkDistSafe);
        const float halfZ((parSafe * std::fabs(trackDir.GetZ())) + trkDistSafe);
        const float qMinX(tx - halfX), qMaxX(tx + halfX);
        const float qMinY(ty - halfY), qMaxY(ty + halfY);
        const float qMinZ(tz - halfZ), qMaxZ(tz + halfZ);

        for (size_t ci = 0, ciEnd = candClusters.size(); ci < ciEnd; ++ci)
        {
            CandCluster &cc(candClusters[ci]);
            const Cluster *const pCluster(cc.pCluster);
            const unsigned int innerLayer(cc.innerLayer);
            const float clusterZPosition(cc.clusterZ);

            if ((std::fabs(trackCalorimeterZPosition) > (std::fabs(clusterZPosition) + m_maxTrackClusterDeltaZ)) ||
                (trackCalorimeterZPosition * clusterZPosition < 0.f))
            {
                continue;
            }

            // Check consistency of track momentum and cluster energy
            if (!cc.hasTrackCompE)
            {
                cc.trackCompE = pCluster->GetTrackComparisonEnergy(pandora);
                cc.hasTrackCompE = true;
            }
            const float chi(ReclusterHelper::GetTrackClusterCompatibility(pandora, cc.trackCompE, trackEnergy));
            if (std::fabs(chi) > m_maxAbsoluteTrackClusterChi)
                continue;

            if (zeroMomZ && (std::fabs((clusterZPosition - trackCalorimeterZPosition) / 100.f) >= 0.001f))
                throw StatusCodeException(STATUS_CODE_NOT_FOUND);

            const FastClusterGeom &dGeom(cc.geom);
            const bool canPassTrackDist = (innerLayer <= m_maxSearchLayer) &&
                (dGeom.m_maxX >= qMinX) && (dGeom.m_minX <= qMaxX) &&
                (dGeom.m_maxY >= qMinY) && (dGeom.m_minY <= qMaxY) &&
                (dGeom.m_maxZ >= qMinZ) && (dGeom.m_minZ <= qMaxZ);

            bool canOverlapHelixAnnulus(true);
            {
                const float dxMin = (xC < dGeom.m_minX) ? (dGeom.m_minX - xC) : ((xC > dGeom.m_maxX) ? (xC - dGeom.m_maxX) : 0.f);
                const float dyMin = (yC < dGeom.m_minY) ? (dGeom.m_minY - yC) : ((yC > dGeom.m_maxY) ? (yC - dGeom.m_maxY) : 0.f);
                const float outerR(rad + hlxDistSafe);
                if (((dxMin * dxMin) + (dyMin * dyMin)) > (outerR * outerR))
                {
                    canOverlapHelixAnnulus = false;
                }
                else if (rad > hlxDistSafe)
                {
                    const float dxMax = std::max(std::fabs(xC - dGeom.m_minX), std::fabs(xC - dGeom.m_maxX));
                    const float dyMax = std::max(std::fabs(yC - dGeom.m_minY), std::fabs(yC - dGeom.m_maxY));
                    const float innerR(rad - hlxDistSafe);
                    if (((dxMax * dxMax) + (dyMax * dyMax)) < (innerR * innerR))
                        canOverlapHelixAnnulus = false;
                }
            }

            if (!canPassTrackDist && !canOverlapHelixAnnulus)
                continue;

            // Get distance of closest approach between track projected direction and cluster
            float trackClusterDistance(std::numeric_limits<float>::max());
            if (canPassTrackDist)
            {
                if (STATUS_CODE_SUCCESS != ClusterHelper::GetTrackClusterDistance(pTrack, pCluster, m_maxSearchLayer, m_parallelDistanceCut,
                    m_minTrackClusterCosAngle, trackClusterDistance))
                {
                    trackClusterDistance = std::numeric_limits<float>::max();
                }
            }

            // Get distance of closest approach between track helix projection and cluster
            float closestDistanceToHit(std::numeric_limits<float>::max());
            float meanDistanceToHits(std::numeric_limits<float>::max());

            const bool needHelix = (trackClusterDistance > m_maxTrackClusterDistance) ? canOverlapHelixAnnulus : true;
            if (needHelix)
            {
                if (STATUS_CODE_SUCCESS != FastClusterGeom::ComputeClusterHelixDistanceFast(dGeom, helix, phi0Ref, innerLayer,
                    innerLayer + m_helixComparisonNLayers, m_helixComparisonMaxOccupiedLayers, closestDistanceToHit, meanDistanceToHits))
                {
                    closestDistanceToHit = std::numeric_limits<float>::max();
                    meanDistanceToHits = std::numeric_limits<float>::max();
                }
            }

            // Cut on closest distance of approach between track and cluster BEFORE expensive GetNLayersCrossed!
            if ((trackClusterDistance > m_maxTrackClusterDistance) &&
                ((closestDistanceToHit > m_maxClosestHelixClusterDistance) || (meanDistanceToHits > m_maxMeanHelixClusterDistance)))
            {
                continue;
            }

            // Cut on number of layers crossed by track helix in its motion between calorimeter projection and the cluster
            const unsigned int nLayersCrossed(FragmentRemovalHelper::GetNLayersCrossed(pandora, helix, trackCalorimeterZPosition, clusterZPosition));
            if (nLayersCrossed > m_maxLayersCrossed)
                continue;

            AssociationInfo associationInfo(pCluster, std::min(closestDistanceToHit, trackClusterDistance));

            if (!(trackAssociationInfoMap[pTrack].insert(AssociationInfoSet::value_type(associationInfo)).second))
                return STATUS_CODE_FAILURE;
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackRecoveryHelixAlgorithm::MakeTrackClusterAssociations(TrackAssociationInfoMap &trackAssociationInfoMap) const
{
    bool shouldContinue(true);

    while (shouldContinue)
    {
        shouldContinue = false;

        const Track *pBestTrack(NULL);
        const Cluster *pBestCluster(NULL);
        float minEnergyDifference(std::numeric_limits<float>::max());
        float closestApproach(std::numeric_limits<float>::max());

        TrackList trackList;
        for (const auto &mapEntry : trackAssociationInfoMap) trackList.push_back(mapEntry.first);
        trackList.sort(PointerLessThan<Track>());

        // Find the closest track-cluster pairing
        for (const Track *const pTrack : trackList)
        {
            const AssociationInfoSet &associationInfoSet(trackAssociationInfoMap.at(pTrack));

            for (const AssociationInfo &associationInfo : associationInfoSet)
            {
                const float approach(associationInfo.GetClosestApproach());
                const float energyDifference(std::fabs(associationInfo.GetCluster()->GetHadronicEnergy() - pTrack->GetEnergyAtDca()));

                if ((approach < closestApproach) || ((approach == closestApproach) && (energyDifference < minEnergyDifference)))
                {
                    closestApproach = approach;
                    pBestTrack = pTrack;
                    pBestCluster = associationInfo.GetCluster();
                    minEnergyDifference = energyDifference;
                }
            }
        }

        // Make the track-cluster association
        if ((NULL != pBestTrack) && (NULL != pBestCluster))
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddTrackClusterAssociation(*this, pBestTrack, pBestCluster));

            // Clear information to prevent multiple associations to same track/cluster
            trackAssociationInfoMap.erase(pBestTrack);

            for (TrackAssociationInfoMap::iterator iter = trackAssociationInfoMap.begin(), iterEnd = trackAssociationInfoMap.end(); iter != iterEnd; ++iter)
            {
                for (AssociationInfoSet::iterator infoIter = iter->second.begin(), infoIterEnd = iter->second.end(); infoIter != infoIterEnd;)
                {
                    if (infoIter->GetCluster() == pBestCluster)
                    {
                        iter->second.erase(infoIter++);
                    }
                    else
                    {
                        infoIter++;
                    }
                }
            }

            shouldContinue = true;
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------------------------------------

bool TrackRecoveryHelixAlgorithm::AssociationInfo::operator< (const TrackRecoveryHelixAlgorithm::AssociationInfo &rhs) const
{
    return (SortingHelper::SortClustersByNHits(this->m_pCluster, rhs.m_pCluster));
}

//------------------------------------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackRecoveryHelixAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterDeltaZ", m_maxTrackClusterDeltaZ));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxAbsoluteTrackClusterChi", m_maxAbsoluteTrackClusterChi));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayersCrossed", m_maxLayersCrossed));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxSearchLayer", m_maxSearchLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ParallelDistanceCut", m_parallelDistanceCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinTrackClusterCosAngle", m_minTrackClusterCosAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "HelixComparisonNLayers", m_helixComparisonNLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "HelixComparisonMaxOccupiedLayers", m_helixComparisonMaxOccupiedLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterDistance", m_maxTrackClusterDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxClosestHelixClusterDistance", m_maxClosestHelixClusterDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxMeanHelixClusterDistance", m_maxMeanHelixClusterDistance));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
