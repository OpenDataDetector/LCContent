/**
 *  @file   LCContent/src/LCTrackClusterAssociation/TrackClusterAssociationAlgorithm.cc
 * 
 *  @brief  Implementation of the track-cluster association algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTrackClusterAssociation/TrackClusterAssociationAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace pandora;

namespace lc_content
{

TrackClusterAssociationAlgorithm::TrackClusterAssociationAlgorithm() :
    m_lowEnergyCut(0.2f),
    m_maxTrackClusterDistance(10.f),
    m_maxSearchLayer(9),
    m_parallelDistanceCut(100.f),
    m_minTrackClusterCosAngle(0.f)
{
    m_singleStateVec.reserve(1u);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackClusterAssociationAlgorithm::Run()
{
    if (PandoraContentApi::IsTrackClusterAssociationValid(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
            m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle))
    {
        return STATUS_CODE_SUCCESS;
    }

    const TrackList *pTrackList = nullptr;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pTrackList));

    const ClusterList *pClusterList = nullptr;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    // Clear any existing track - cluster associations
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RemoveCurrentTrackClusterAssociations(*this));

    if (pTrackList->empty() || pClusterList->empty())
    {
        PandoraContentApi::RecordTrackClusterAssociation(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
            m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle);
        return STATUS_CODE_SUCCESS;
    }

    // Build trackVector FIRST and return immediately if empty before scanning any cluster hits
    m_trackVector.clear();
    m_trackVector.reserve(pTrackList->size());
    for (const Track *const pTrack : *pTrackList)
    {
        if (pTrack->CanFormPfo() && pTrack->GetDaughterList().empty())
            m_trackVector.push_back(pTrack);
    }

    if (m_trackVector.empty())
    {
        PandoraContentApi::RecordTrackClusterAssociation(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
            m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle);
        return STATUS_CODE_SUCCESS;
    }

    m_candClusters.clear();
    m_candClusters.reserve(pClusterList->size());
    m_clusterHitPositions.clear();

    float globalMinX(std::numeric_limits<float>::max());
    float globalMinY(std::numeric_limits<float>::max());
    float globalMinZ(std::numeric_limits<float>::max());
    float globalMaxX(-std::numeric_limits<float>::max());
    float globalMaxY(-std::numeric_limits<float>::max());
    float globalMaxZ(-std::numeric_limits<float>::max());
    bool anyHitInRange(false);

    for (const Cluster *const pCluster : *pClusterList)
    {
        if ((0u == pCluster->GetNCaloHits()) || (pCluster->GetInnerPseudoLayer() > m_maxSearchLayer))
            continue;

        const uint32_t hitOffset(static_cast<uint32_t>(m_clusterHitPositions.size()));
        float cMinX(std::numeric_limits<float>::max());
        float cMinY(std::numeric_limits<float>::max());
        float cMinZ(std::numeric_limits<float>::max());
        float cMaxX(-std::numeric_limits<float>::max());
        float cMaxY(-std::numeric_limits<float>::max());
        float cMaxZ(-std::numeric_limits<float>::max());

        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
        {
            if (iter->first > m_maxSearchLayer)
                break;

            for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
            {
                const CartesianVector &pos((*hitIter)->GetPositionVector());
                const float hx(pos.GetX()), hy(pos.GetY()), hz(pos.GetZ());
                m_clusterHitPositions.push_back(pos);

                if (hx < cMinX) cMinX = hx;
                if (hy < cMinY) cMinY = hy;
                if (hz < cMinZ) cMinZ = hz;
                if (hx > cMaxX) cMaxX = hx;
                if (hy > cMaxY) cMaxY = hy;
                if (hz > cMaxZ) cMaxZ = hz;
                anyHitInRange = true;
            }
        }

        const uint32_t hitCount(static_cast<uint32_t>(m_clusterHitPositions.size()) - hitOffset);
        if (0u == hitCount)
            continue;

        if (cMinX < globalMinX) globalMinX = cMinX;
        if (cMinY < globalMinY) globalMinY = cMinY;
        if (cMinZ < globalMinZ) globalMinZ = cMinZ;
        if (cMaxX > globalMaxX) globalMaxX = cMaxX;
        if (cMaxY > globalMaxY) globalMaxY = cMaxY;
        if (cMaxZ > globalMaxZ) globalMaxZ = cMaxZ;

        CandClusterInfo cInfo;
        cInfo.pCluster = pCluster;
        cInfo.initialDir.SetValues(0.f, 0.f, 0.f);
        cInfo.hadEnergy = pCluster->GetHadronicEnergy();
        cInfo.minX = cMinX;
        cInfo.minY = cMinY;
        cInfo.minZ = cMinZ;
        cInfo.maxX = cMaxX;
        cInfo.maxY = cMaxY;
        cInfo.maxZ = cMaxZ;
        cInfo.hitOffset = hitOffset;
        cInfo.hitCount = hitCount;
        cInfo.initialDirValid = 0u;
        m_candClusters.push_back(cInfo);
    }

    if (!anyHitInRange || m_candClusters.empty())
    {
        PandoraContentApi::RecordTrackClusterAssociation(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
            m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle);
        return STATUS_CODE_SUCCESS;
    }

    std::sort(m_trackVector.begin(), m_trackVector.end(), PointerLessThan<Track>());

    const CartesianVector *const allHitPositions(m_clusterHitPositions.data());
    const uint32_t nCandClusters(static_cast<uint32_t>(m_candClusters.size()));
    const bool useHitKdTree((nCandClusters > 24u) && (m_clusterHitPositions.size() > 64u) && (m_trackVector.size() > 2u));

    m_hitTree.clear();
    if (useHitKdTree)
    {
        m_allHitNodes.clear();
        m_allHitNodes.reserve(m_clusterHitPositions.size());
        for (uint32_t cid = 0u; cid < nCandClusters; ++cid)
        {
            const CandClusterInfo &cInfo(m_candClusters[cid]);
            const CartesianVector *const cluHits(allHitPositions + cInfo.hitOffset);
            for (uint32_t hi = 0u; hi < cInfo.hitCount; ++hi)
            {
                m_allHitNodes.emplace_back(cid, cluHits[hi].GetX(), cluHits[hi].GetY(), cluHits[hi].GetZ());
            }
        }
        const KDTreeCube bounds(globalMinX, globalMaxX, globalMinY, globalMaxY, globalMinZ, globalMaxZ);
        m_hitTree.build(m_allHitNodes, bounds);
    }

    m_seenStamp.assign(nCandClusters, 0u);
    uint32_t curStamp(0u);
    const float perpSafe((m_maxTrackClusterDistance * 1.001f) + 0.5f);
    const float parSafe((m_parallelDistanceCut * 1.0005f) + 0.5f);

    for (const Track *const pTrack : m_trackVector)
    {
        const Cluster *pBestCluster = nullptr;
        const Cluster *pBestLowEnergyCluster = nullptr;

        float minDistance(m_maxTrackClusterDistance);
        float minLowEnergyDistance(m_maxTrackClusterDistance);

        float minEnergyDifference(std::numeric_limits<float>::max());
        float minLowEnergyDifference(std::numeric_limits<float>::max());

        const LCTrack *const lcTrack = dynamic_cast<const LCTrack *>(pTrack);
        const LCTrackStates *pTrackStates = nullptr;
        if (nullptr != lcTrack)
        {
            pTrackStates = &(lcTrack->GetTrackStates());
        }
        else
        {
            m_singleStateVec.clear();
            m_singleStateVec.push_back(pTrack->GetTrackStateAtCalorimeter());
            pTrackStates = &m_singleStateVec;
        }

        const float trackEnergyAtDca(pTrack->GetEnergyAtDca());

        for (size_t si = 0, siEnd = pTrackStates->size(); si < siEnd; ++si)
        {
            const TrackState &trackState((*pTrackStates)[si]);
            const CartesianVector &trackPosition(trackState.GetPosition());
            const CartesianVector trackDirection(trackState.GetMomentum().GetUnitVector());

            const float tx(trackPosition.GetX()), ty(trackPosition.GetY()), tz(trackPosition.GetZ());
            const float ux(trackDirection.GetX()), uy(trackDirection.GetY()), uz(trackDirection.GetZ());

            // Exact Cauchy-Schwarz bounding box for cylinder |u . d| <= parallelCut && |u x d| <= maxTrackClusterDistance
            const float halfX((parSafe * std::fabs(ux)) + perpSafe);
            const float halfY((parSafe * std::fabs(uy)) + perpSafe);
            const float halfZ((parSafe * std::fabs(uz)) + perpSafe);
            const float qMinX(tx - halfX), qMaxX(tx + halfX);
            const float qMinY(ty - halfY), qMaxY(ty + halfY);
            const float qMinZ(tz - halfZ), qMaxZ(tz + halfZ);

            m_nearbyClusterIds.clear();

            if (useHitKdTree)
            {
                if (++curStamp == 0u)
                {
                    std::fill(m_seenStamp.begin(), m_seenStamp.end(), 0u);
                    curStamp = 1u;
                }

                const KDTreeCube searchRegionHits(qMinX, qMaxX, qMinY, qMaxY, qMinZ, qMaxZ);
                m_hitTree.searchUntil(searchRegionHits, [&](const LayerClusterKDNode3D &node) -> bool
                {
                    const uint32_t cid(node.data);
                    if (m_seenStamp[cid] != curStamp)
                    {
                        m_seenStamp[cid] = curStamp;
                        m_nearbyClusterIds.push_back(cid);
                    }
                    return true;
                });
            }
            else
            {
                for (uint32_t cid = 0u; cid < nCandClusters; ++cid)
                {
                    const CandClusterInfo &cInfo(m_candClusters[cid]);
                    if ((cInfo.maxX >= qMinX) && (cInfo.minX <= qMaxX) &&
                        (cInfo.maxY >= qMinY) && (cInfo.minY <= qMaxY) &&
                        (cInfo.maxZ >= qMinZ) && (cInfo.minZ <= qMaxZ))
                    {
                        m_nearbyClusterIds.push_back(cid);
                    }
                }
            }

            if (m_nearbyClusterIds.empty())
                continue;

            if (m_nearbyClusterIds.size() > 1u)
            {
                std::sort(m_nearbyClusterIds.begin(), m_nearbyClusterIds.end(),
                    [&](const uint32_t lhs, const uint32_t rhs) -> bool
                    {
                        if (lhs == rhs)
                            return false;
                        return SortingHelper::SortClustersByNHits(m_candClusters[lhs].pCluster, m_candClusters[rhs].pCluster);
                    });
            }

            for (size_t ci = 0, ciEnd = m_nearbyClusterIds.size(); ci < ciEnd; ++ci)
            {
                CandClusterInfo &cInfo(m_candClusters[m_nearbyClusterIds[ci]]);
                const float cluHadEnergy(cInfo.hadEnergy);

                if ((cluHadEnergy <= m_lowEnergyCut) && (nullptr != pBestCluster))
                    continue;

                if (0u == cInfo.initialDirValid)
                {
                    cInfo.initialDir = cInfo.pCluster->GetInitialDirection();
                    cInfo.initialDirValid = 1u;
                }

                if (trackDirection.GetCosOpeningAngle(cInfo.initialDir) < m_minTrackClusterCosAngle)
                    continue;

                bool distanceFound(false);
                float minDistanceSquared(std::numeric_limits<float>::max());
                const CartesianVector *const cluHits(allHitPositions + cInfo.hitOffset);
                const uint32_t nCluHits(cInfo.hitCount);

                for (uint32_t hi = 0; hi < nCluHits; ++hi)
                {
                    const CartesianVector positionDifference(cluHits[hi] - trackPosition);

                    if (std::fabs(trackDirection.GetDotProduct(positionDifference)) > m_parallelDistanceCut)
                        continue;

                    const float perpendicularDistanceSquared((trackDirection.GetCrossProduct(positionDifference)).GetMagnitudeSquared());
                    if (perpendicularDistanceSquared < minDistanceSquared)
                    {
                        minDistanceSquared = perpendicularDistanceSquared;
                        distanceFound = true;
                    }
                }

                if (!distanceFound)
                    continue;

                const float trackClusterDistance(std::sqrt(minDistanceSquared));
                const float energyDifference(std::fabs(cluHadEnergy - trackEnergyAtDca));

                if (cluHadEnergy > m_lowEnergyCut)
                {
                    if ((trackClusterDistance < minDistance) ||
                        ((trackClusterDistance == minDistance) && (energyDifference < minEnergyDifference)))
                    {
                        minDistance = trackClusterDistance;
                        pBestCluster = cInfo.pCluster;
                        minEnergyDifference = energyDifference;
                    }
                }
                else
                {
                    if ((trackClusterDistance < minLowEnergyDistance) ||
                        ((trackClusterDistance == minLowEnergyDistance) && (energyDifference < minLowEnergyDifference)))
                    {
                        minLowEnergyDistance = trackClusterDistance;
                        pBestLowEnergyCluster = cInfo.pCluster;
                        minLowEnergyDifference = energyDifference;
                    }
                }
            }
        }

        const Cluster *pMatchedCluster = nullptr;
        if (nullptr != pBestCluster)
        {
            pMatchedCluster = pBestCluster;
        }
        else if (nullptr != pBestLowEnergyCluster)
        {
            pMatchedCluster = pBestLowEnergyCluster;
        }

        if (nullptr != pMatchedCluster)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddTrackClusterAssociation(*this, pTrack, pMatchedCluster));
        }
    }

    if (useHitKdTree)
        m_hitTree.clear();

    PandoraContentApi::RecordTrackClusterAssociation(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
        m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackClusterAssociationAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyCut", m_lowEnergyCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterDistance", m_maxTrackClusterDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxSearchLayer", m_maxSearchLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ParallelDistanceCut", m_parallelDistanceCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinTrackClusterCosAngle", m_minTrackClusterCosAngle));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
