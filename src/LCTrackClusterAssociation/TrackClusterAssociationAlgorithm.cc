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

#include "LCUtility/KDTreeLinkerAlgoT.h"

#include "LCObjects/LCTrack.h"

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

    // Collect only clusters with inner layer <= m_maxSearchLayer and hits in layers 0 .. m_maxSearchLayer
    ClusterVector candClusters;
    candClusters.reserve(pClusterList->size());

    const unsigned int nSearchLayers(m_maxSearchLayer + 1u);
    std::vector<std::vector<LayerClusterKDNode3D> > perLayerNodes(nSearchLayers);
    std::vector<std::array<float, 3> > layerMin(nSearchLayers, std::array<float, 3>{ {0.f, 0.f, 0.f} });
    std::vector<std::array<float, 3> > layerMax(nSearchLayers, std::array<float, 3>{ {0.f, 0.f, 0.f} });
    unsigned int maxPresentLayer(0u);
    bool anyHitInRange(false);

    for (const Cluster *const pCluster : *pClusterList)
    {
        if ((0u == pCluster->GetNCaloHits()) || (pCluster->GetInnerPseudoLayer() > m_maxSearchLayer))
            continue;

        const uint32_t cid(static_cast<uint32_t>(candClusters.size()));
        candClusters.push_back(pCluster);

        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
        {
            const unsigned int layer(iter->first);
            if (layer > m_maxSearchLayer)
                break;

            if (layer > maxPresentLayer)
                maxPresentLayer = layer;

            std::vector<LayerClusterKDNode3D> &nodes(perLayerNodes[layer]);
            std::array<float, 3> &lmin(layerMin[layer]);
            std::array<float, 3> &lmax(layerMax[layer]);

            for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
            {
                const CartesianVector &pos((*hitIter)->GetPositionVector());
                const bool firstInLayer(nodes.empty());
                nodes.emplace_back(cid, pos.GetX(), pos.GetY(), pos.GetZ());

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
    }

    if (!anyHitInRange)
        return STATUS_CODE_SUCCESS;

    TrackVector trackVector;
    trackVector.reserve(pTrackList->size());
    for (const Track *const pTrack : *pTrackList)
    {
        if (pTrack->CanFormPfo() && pTrack->GetDaughterList().empty())
            trackVector.push_back(pTrack);
    }

    if (trackVector.empty())
        return STATUS_CODE_SUCCESS;

    std::sort(trackVector.begin(), trackVector.end(), PointerLessThan<Track>());

    const unsigned int activeLayers(maxPresentLayer + 1u);
    std::vector<LayerClusterKDTree3D> layerTrees(activeLayers);
    for (unsigned int layer = 0u; layer < activeLayers; ++layer)
    {
        if (!perLayerNodes[layer].empty())
        {
            const KDTreeCube bounds(layerMin[layer][0], layerMax[layer][0],
                layerMin[layer][1], layerMax[layer][1], layerMin[layer][2], layerMax[layer][2]);
            layerTrees[layer].build(perLayerNodes[layer], bounds);
        }
    }

    std::vector<uint32_t> seenStamp(candClusters.size(), 0u);
    uint32_t curStamp(0u);
    std::vector<uint32_t> nearbyClusterIds;
    std::vector<uint8_t> cachedNonEmpty(activeLayers, 0u);
    std::vector<std::vector<uint32_t> > cachedClustersPerLayer(activeLayers);
    LCTrackStates singleStateVec;
    singleStateVec.reserve(1u);

    for (const Track *const pTrack : trackVector)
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
            singleStateVec.clear();
            singleStateVec.push_back(pTrack->GetTrackStateAtCalorimeter());
            pTrackStates = &singleStateVec;
        }

        if (pTrackStates->size() > 1u)
        {
            for (unsigned int layer = 0u; layer < activeLayers; ++layer)
            {
                cachedNonEmpty[layer] = 0u;
                cachedClustersPerLayer[layer].clear();
            }
        }

        const bool multiState(pTrackStates->size() > 1u);
        const float trackEnergyAtDca(pTrack->GetEnergyAtDca());

        for (size_t si = 0, siEnd = pTrackStates->size(); si < siEnd; ++si)
        {
            const TrackState &trackState((*pTrackStates)[si]);
            const CartesianVector &trackPosition(trackState.GetPosition());
            const KDTreeCube searchRegionHits(build_3d_kd_search_region(trackPosition, m_parallelDistanceCut,
                m_parallelDistanceCut, m_parallelDistanceCut));

            ++curStamp;
            nearbyClusterIds.clear();

            for (unsigned int iPseudoLayer = 0u; iPseudoLayer < activeLayers; ++iPseudoLayer)
            {
                if (layerTrees[iPseudoLayer].empty())
                    continue;

                if (multiState && (0u != cachedNonEmpty[iPseudoLayer]))
                {
                    const std::vector<uint32_t> &cached(cachedClustersPerLayer[iPseudoLayer]);
                    for (size_t ci = 0, ciEnd = cached.size(); ci < ciEnd; ++ci)
                    {
                        const uint32_t cid(cached[ci]);
                        if (seenStamp[cid] != curStamp)
                        {
                            seenStamp[cid] = curStamp;
                            nearbyClusterIds.push_back(cid);
                        }
                    }
                }
                else
                {
                    layerTrees[iPseudoLayer].searchUntil(searchRegionHits, [&](const LayerClusterKDNode3D &node) -> bool
                    {
                        const uint32_t cid(node.data);
                        if (multiState)
                        {
                            cachedNonEmpty[iPseudoLayer] = 1u;
                            cachedClustersPerLayer[iPseudoLayer].push_back(cid);
                        }
                        if (seenStamp[cid] != curStamp)
                        {
                            seenStamp[cid] = curStamp;
                            nearbyClusterIds.push_back(cid);
                        }
                        return true;
                    });
                }
            }

            if (nearbyClusterIds.empty())
                continue;

            if (nearbyClusterIds.size() > 1u)
            {
                std::sort(nearbyClusterIds.begin(), nearbyClusterIds.end(),
                    [&](const uint32_t lhs, const uint32_t rhs) -> bool
                    {
                        if (lhs == rhs)
                            return false;
                        return SortingHelper::SortClustersByNHits(candClusters[lhs], candClusters[rhs]);
                    });
            }

            for (size_t ci = 0, ciEnd = nearbyClusterIds.size(); ci < ciEnd; ++ci)
            {
                const Cluster *const pCluster(candClusters[nearbyClusterIds[ci]]);

                float trackClusterDistance(std::numeric_limits<float>::max());
                if (STATUS_CODE_SUCCESS != lc_content::ClusterHelper::GetTrackClusterDistance(&trackState, pCluster, m_maxSearchLayer,
                    m_parallelDistanceCut, m_minTrackClusterCosAngle, trackClusterDistance))
                {
                    continue;
                }

                const float cluHadEnergy(pCluster->GetHadronicEnergy());
                const float energyDifference(std::fabs(cluHadEnergy - trackEnergyAtDca));

                if (cluHadEnergy > m_lowEnergyCut)
                {
                    if ((trackClusterDistance < minDistance) ||
                        ((trackClusterDistance == minDistance) && (energyDifference < minEnergyDifference)))
                    {
                        minDistance = trackClusterDistance;
                        pBestCluster = pCluster;
                        minEnergyDifference = energyDifference;
                    }
                }
                else
                {
                    if ((trackClusterDistance < minLowEnergyDistance) ||
                        ((trackClusterDistance == minLowEnergyDistance) && (energyDifference < minLowEnergyDifference)))
                    {
                        minLowEnergyDistance = trackClusterDistance;
                        pBestLowEnergyCluster = pCluster;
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
