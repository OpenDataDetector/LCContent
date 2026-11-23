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
    const TrackList *pTrackList = nullptr;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pTrackList));

    const ClusterList *pClusterList = nullptr;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    // Clear any existing track - cluster associations
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RemoveCurrentTrackClusterAssociations(*this));

    if (pTrackList->empty() || pClusterList->empty())
        return STATUS_CODE_SUCCESS;

    // Build trackVector FIRST and return immediately if empty before scanning any cluster hits
    m_trackVector.clear();
    m_trackVector.reserve(pTrackList->size());
    for (const Track *const pTrack : *pTrackList)
    {
        if (pTrack->CanFormPfo() && pTrack->GetDaughterList().empty())
            m_trackVector.push_back(pTrack);
    }

    if (m_trackVector.empty())
        return STATUS_CODE_SUCCESS;

    const unsigned int nSearchLayers(m_maxSearchLayer + 1u);
    if (m_perLayerNodes.size() < nSearchLayers)
    {
        m_perLayerNodes.resize(nSearchLayers);
        m_layerMin.resize(nSearchLayers, std::array<float, 3>{ {0.f, 0.f, 0.f} });
        m_layerMax.resize(nSearchLayers, std::array<float, 3>{ {0.f, 0.f, 0.f} });
    }
    for (unsigned int layer = 0u; layer < nSearchLayers; ++layer)
        m_perLayerNodes[layer].clear();

    m_candClusters.clear();
    m_candClusters.reserve(pClusterList->size());
    m_clusterHitPositions.clear();

    unsigned int maxPresentLayer(0u);
    bool anyHitInRange(false);

    for (const Cluster *const pCluster : *pClusterList)
    {
        if ((0u == pCluster->GetNCaloHits()) || (pCluster->GetInnerPseudoLayer() > m_maxSearchLayer))
            continue;

        const uint32_t cid(static_cast<uint32_t>(m_candClusters.size()));
        const uint32_t hitOffset(static_cast<uint32_t>(m_clusterHitPositions.size()));

        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
        {
            const unsigned int layer(iter->first);
            if (layer > m_maxSearchLayer)
                break;

            if (layer > maxPresentLayer)
                maxPresentLayer = layer;

            std::vector<LayerClusterKDNode3D> &nodes(m_perLayerNodes[layer]);
            std::array<float, 3> &lmin(m_layerMin[layer]);
            std::array<float, 3> &lmax(m_layerMax[layer]);

            for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
            {
                const CartesianVector &pos((*hitIter)->GetPositionVector());
                const bool firstInLayer(nodes.empty());
                nodes.emplace_back(cid, pos.GetX(), pos.GetY(), pos.GetZ());
                m_clusterHitPositions.push_back(pos);

                if (firstInLayer)
                {
                    lmin[0] = pos.GetX(); lmin[1] = pos.GetY(); lmin[2] = pos.GetZ();
                    lmax[0] = pos.GetX(); lmax[1] = pos.GetY(); lmax[2] = pos.GetZ();
                }
                else
                {
                    lmin[0] = std::min(pos.GetX(), lmin[0]);
                    lmin[1] = std::min(pos.GetY(), lmin[1]);
                    lmin[2] = std::min(pos.GetZ(), lmin[2]);
                    lmax[0] = std::max(pos.GetX(), lmax[0]);
                    lmax[1] = std::max(pos.GetY(), lmax[1]);
                    lmax[2] = std::max(pos.GetZ(), lmax[2]);
                }
                anyHitInRange = true;
            }
        }

        const uint32_t hitCount(static_cast<uint32_t>(m_clusterHitPositions.size()) - hitOffset);
        CandClusterInfo cInfo;
        cInfo.pCluster = pCluster;
        cInfo.initialDir.SetValues(0.f, 0.f, 0.f);
        cInfo.hadEnergy = pCluster->GetHadronicEnergy();
        cInfo.hitOffset = hitOffset;
        cInfo.hitCount = hitCount;
        cInfo.initialDirValid = 0u;
        m_candClusters.push_back(cInfo);
    }

    if (!anyHitInRange)
        return STATUS_CODE_SUCCESS;

    std::sort(m_trackVector.begin(), m_trackVector.end(), PointerLessThan<Track>());

    const unsigned int activeLayers(maxPresentLayer + 1u);
    const bool allowKdTreeBuild(m_candClusters.size() > 8u);
    if (m_layerTrees.size() < activeLayers)
        m_layerTrees.resize(activeLayers);
    m_useLayerTree.assign(activeLayers, 0u);

    if (allowKdTreeBuild)
    {
        for (unsigned int layer = 0u; layer < activeLayers; ++layer)
        {
            m_layerTrees[layer].clear();
            if (m_perLayerNodes[layer].size() > 16u)
            {
                const KDTreeCube bounds(m_layerMin[layer][0], m_layerMax[layer][0],
                    m_layerMin[layer][1], m_layerMax[layer][1], m_layerMin[layer][2], m_layerMax[layer][2]);
                m_layerTrees[layer].build(m_perLayerNodes[layer], bounds);
                m_useLayerTree[layer] = 1u;
            }
        }
    }

    m_seenStamp.assign(m_candClusters.size(), 0u);
    uint32_t curStamp(0u);
    if (m_cachedNonEmpty.size() < activeLayers)
        m_cachedNonEmpty.resize(activeLayers, 0u);
    if (m_cachedClustersPerLayer.size() < activeLayers)
        m_cachedClustersPerLayer.resize(activeLayers);

    const CartesianVector *const allHitPositions(m_clusterHitPositions.data());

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

        const bool multiState(pTrackStates->size() > 1u);
        if (multiState)
        {
            for (unsigned int layer = 0u; layer < activeLayers; ++layer)
            {
                m_cachedNonEmpty[layer] = 0u;
                m_cachedClustersPerLayer[layer].clear();
            }
        }

        const float trackEnergyAtDca(pTrack->GetEnergyAtDca());

        for (size_t si = 0, siEnd = pTrackStates->size(); si < siEnd; ++si)
        {
            const TrackState &trackState((*pTrackStates)[si]);
            const CartesianVector &trackPosition(trackState.GetPosition());
            const KDTreeCube searchRegionHits(build_3d_kd_search_region(trackPosition, m_parallelDistanceCut,
                m_parallelDistanceCut, m_parallelDistanceCut));

            if (++curStamp == 0u)
            {
                std::fill(m_seenStamp.begin(), m_seenStamp.end(), 0u);
                curStamp = 1u;
            }
            m_nearbyClusterIds.clear();

            for (unsigned int iPseudoLayer = 0u; iPseudoLayer < activeLayers; ++iPseudoLayer)
            {
                if (multiState && (0u != m_cachedNonEmpty[iPseudoLayer]))
                {
                    const std::vector<uint32_t> &cached(m_cachedClustersPerLayer[iPseudoLayer]);
                    for (size_t ci = 0, ciEnd = cached.size(); ci < ciEnd; ++ci)
                    {
                        const uint32_t cid(cached[ci]);
                        if (m_seenStamp[cid] != curStamp)
                        {
                            m_seenStamp[cid] = curStamp;
                            m_nearbyClusterIds.push_back(cid);
                        }
                    }
                }
                else if (0u != m_useLayerTree[iPseudoLayer])
                {
                    m_layerTrees[iPseudoLayer].searchUntil(searchRegionHits, [&](const LayerClusterKDNode3D &node) -> bool
                    {
                        const uint32_t cid(node.data);
                        if (multiState)
                        {
                            m_cachedNonEmpty[iPseudoLayer] = 1u;
                            m_cachedClustersPerLayer[iPseudoLayer].push_back(cid);
                        }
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
                    const std::vector<LayerClusterKDNode3D> &nodes(m_perLayerNodes[iPseudoLayer]);
                    const float minX(searchRegionHits.dimmin[0]), maxX(searchRegionHits.dimmax[0]);
                    const float minY(searchRegionHits.dimmin[1]), maxY(searchRegionHits.dimmax[1]);
                    const float minZ(searchRegionHits.dimmin[2]), maxZ(searchRegionHits.dimmax[2]);

                    for (size_t ni = 0, niEnd = nodes.size(); ni < niEnd; ++ni)
                    {
                        const LayerClusterKDNode3D &node(nodes[ni]);
                        if ((node.dims[0] >= minX) && (node.dims[0] <= maxX) &&
                            (node.dims[1] >= minY) && (node.dims[1] <= maxY) &&
                            (node.dims[2] >= minZ) && (node.dims[2] <= maxZ))
                        {
                            const uint32_t cid(node.data);
                            if (multiState)
                            {
                                m_cachedNonEmpty[iPseudoLayer] = 1u;
                                m_cachedClustersPerLayer[iPseudoLayer].push_back(cid);
                            }
                            if (m_seenStamp[cid] != curStamp)
                            {
                                m_seenStamp[cid] = curStamp;
                                m_nearbyClusterIds.push_back(cid);
                            }
                        }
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

            const CartesianVector trackDirection(trackState.GetMomentum().GetUnitVector());

            for (size_t ci = 0, ciEnd = m_nearbyClusterIds.size(); ci < ciEnd; ++ci)
            {
                CandClusterInfo &cInfo(m_candClusters[m_nearbyClusterIds[ci]]);
                const float cluHadEnergy(cInfo.hadEnergy);

                if ((cluHadEnergy <= m_lowEnergyCut) && (nullptr != pBestCluster))
                    continue;

                if (0u == cInfo.hitCount)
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

    if (allowKdTreeBuild)
    {
        for (unsigned int layer = 0u; layer < activeLayers; ++layer)
            m_layerTrees[layer].clear();
    }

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
