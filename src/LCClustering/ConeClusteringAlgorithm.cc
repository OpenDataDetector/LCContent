/**
 *  @file   LCContent/src/LCClustering/ConeClusteringAlgorithm.cc
 * 
 *  @brief  Implementation of the clustering algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCClustering/ConeClusteringAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace pandora;

namespace lc_content
{

CartesianVector ConeClusteringAlgorithm::LayerSpan::GetCentroid() const
{
    const float invDenom(static_cast<float>(count));
    return CartesianVector(
        static_cast<float>(sumPosX / invDenom),
        static_cast<float>(sumPosY / invDenom),
        static_cast<float>(sumPosZ / invDenom));
}

//------------------------------------------------------------------------------------------------------------------------------------------

ConeClusteringAlgorithm::ClusterState::ClusterState() :
    pCluster(nullptr),
    pFirstHit(nullptr),
    fitResult(),
    nCaloHits(0u),
    nPossibleMipHits(0u),
    fittedNHits(0u),
    hadronicEnergy(0.),
    trackSeedEnergy(0.f),
    isTrackSeeded(false),
    initialDirDirty(false),
    initialDirection(0.f, 0.f, 0.f),
    innerExpectedDirSum(0.f, 0.f, 0.f),
    trackSeedPos(0.f, 0.f, 0.f),
    trackDirection(0.f, 0.f, 0.f)
{
    trackLikeBits[0] = 0ULL;
    trackLikeBits[1] = 0ULL;
    trackLikeBits[2] = 0ULL;
    trackLikeBits[3] = 0ULL;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::ClusterState::Reset()
{
    pCluster = nullptr;
    pFirstHit = nullptr;
    fitResult.Reset();
    nCaloHits = 0u;
    nPossibleMipHits = 0u;
    fittedNHits = 0u;
    hadronicEnergy = 0.;
    trackSeedEnergy = 0.f;
    isTrackSeeded = false;
    initialDirDirty = false;
    initialDirection.SetValues(0.f, 0.f, 0.f);
    innerExpectedDirSum.SetValues(0.f, 0.f, 0.f);
    trackSeedPos.SetValues(0.f, 0.f, 0.f);
    trackDirection.SetValues(0.f, 0.f, 0.f);
    trackLikeBits[0] = 0ULL;
    trackLikeBits[1] = 0ULL;
    trackLikeBits[2] = 0ULL;
    trackLikeBits[3] = 0ULL;
    trackLikeExtra.clear();
    hitPositions.clear();
    layerSpans.clear();
    cachedFitPoints.clear();
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::ClusterState::RecordHit(const HitEvalContext &ctx)
{
    const CaloHit *const pHit(ctx.pCaloHit);
    const unsigned int layer(ctx.pseudoLayer);
    const CartesianVector &pos(ctx.hitPosition);

    if (nullptr == pFirstHit)
        pFirstHit = pHit;

    ++nCaloHits;
    if (pHit->IsPossibleMip())
        ++nPossibleMipHits;

    hadronicEnergy += pHit->GetHadronicEnergy();

    const uint32_t posIdx(static_cast<uint32_t>(hitPositions.size()));
    hitPositions.push_back(pos);

    const float px(pos.GetX());
    const float py(pos.GetY());
    const float pz(pos.GetZ());

    if (!layerSpans.empty() && (layerSpans.back().layer == layer))
    {
        LayerSpan &ls(layerSpans.back());
        ++ls.count;
        if (px < ls.minX) ls.minX = px;
        if (px > ls.maxX) ls.maxX = px;
        if (py < ls.minY) ls.minY = py;
        if (py > ls.maxY) ls.maxY = py;
        if (pz < ls.minZ) ls.minZ = pz;
        if (pz > ls.maxZ) ls.maxZ = pz;
        ls.sumPosX += px;
        ls.sumPosY += py;
        ls.sumPosZ += pz;
        ls.sumNormal += pHit->GetCellNormalVector();
        ls.sumCellLengthScale += ctx.cellLengthScale;
        ls.sumInputEnergy += pHit->GetInputEnergy();

        if (1u == layerSpans.size())
        {
            innerExpectedDirSum += ctx.expectedDirection;
            initialDirDirty = true;
        }
    }
    else
    {
        const bool isFirstLayer(layerSpans.empty());
        LayerSpan ls;
        ls.layer = layer;
        ls.offset = posIdx;
        ls.count = 1u;
        ls.minX = px;
        ls.minY = py;
        ls.minZ = pz;
        ls.maxX = px;
        ls.maxY = py;
        ls.maxZ = pz;
        ls.sumPosX = px;
        ls.sumPosY = py;
        ls.sumPosZ = pz;
        ls.sumNormal = CartesianVector(0.f, 0.f, 0.f);
        ls.sumNormal += pHit->GetCellNormalVector();
        ls.sumCellLengthScale = 0.f + ctx.cellLengthScale;
        ls.sumInputEnergy = 0.f + pHit->GetInputEnergy();
        ls.fitPointState = 0u;
        ls.fitPointIndex = 0u;
        layerSpans.push_back(ls);

        if (isFirstLayer)
        {
            innerExpectedDirSum = CartesianVector(0.f, 0.f, 0.f);
            innerExpectedDirSum += ctx.expectedDirection;
            initialDirDirty = true;
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

const CartesianVector &ConeClusteringAlgorithm::ClusterState::GetInitialDirection() const
{
    if ((0u == nCaloHits) && !isTrackSeeded)
        throw StatusCodeException(STATUS_CODE_NOT_INITIALIZED);

    if (initialDirDirty)
    {
        initialDirection = innerExpectedDirSum.GetUnitVector();
        initialDirDirty = false;
    }

    return initialDirection;
}

//------------------------------------------------------------------------------------------------------------------------------------------

const ConeClusteringAlgorithm::LayerSpan *ConeClusteringAlgorithm::ClusterState::FindLayerSpan(const unsigned int searchLayer) const
{
    for (int idx = static_cast<int>(layerSpans.size()) - 1; idx >= 0; --idx)
    {
        const unsigned int l(layerSpans[idx].layer);
        if (l == searchLayer)
            return &layerSpans[idx];
        if (l < searchLayer)
            return nullptr;
    }

    return nullptr;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::ClusterState::HasLayer(const unsigned int searchLayer) const
{
    return (nullptr != this->FindLayerSpan(searchLayer));
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::ClusterState::SetTrackLikeHitInLayer(const unsigned int layer)
{
    if (layer < 256u)
    {
        trackLikeBits[layer >> 6] |= (uint64_t(1) << (layer & 63u));
    }
    else
    {
        const size_t extraIdx(layer - 256u);
        if (trackLikeExtra.size() <= extraIdx)
            trackLikeExtra.resize(extraIdx + 1u, 0u);
        trackLikeExtra[extraIdx] = 1u;
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::ClusterState::HasTrackLikeHitInLayer(const unsigned int layer) const
{
    if (layer < 256u)
        return (0ULL != ((trackLikeBits[layer >> 6] >> (layer & 63u)) & uint64_t(1)));

    const size_t extraIdx(layer - 256u);
    return ((extraIdx < trackLikeExtra.size()) && (0u != trackLikeExtra[extraIdx]));
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::ClusterState::HasTrackLikeHitInRange(const int startLayer, const int endLayerExclusive) const
{
    for (int iLayer = startLayer; iLayer < endLayerExclusive; ++iLayer)
    {
        if (this->HasTrackLikeHitInLayer(static_cast<unsigned int>(iLayer)))
            return true;
    }

    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------------------------------------

ConeClusteringAlgorithm::ConeClusteringAlgorithm() :
    m_pGeometry(nullptr),
    m_clusterSeedStrategy(2),
    m_shouldUseOnlyECalHits(false),
    m_shouldUseIsolatedHits(false),
    m_layersToStepBackFine(3),
    m_layersToStepBackCoarse(3),
    m_clusterFormationStrategy(0),
    m_genericDistanceCut(1.f),
    m_minHitTrackCosAngle(0.f),
    m_minHitClusterCosAngle(0.f),
    m_shouldUseTrackSeed(true),
    m_trackSeedCutOffLayer(0),
    m_shouldFollowInitialDirection(false),
    m_sameLayerPadWidthsFine(2.8f),
    m_sameLayerPadWidthsCoarse(1.8f),
    m_coneApproachMaxSeparation2(1000.f * 1000.f),
    m_tanConeAngleFine(0.3f),
    m_tanConeAngleCoarse(0.5f),
    m_additionalPadWidthsFine(2.5f),
    m_additionalPadWidthsCoarse(2.5f),
    m_maxClusterDirProjection(200.f),
    m_minClusterDirProjection(-10.f),
    m_trackPathWidth(2.f),
    m_maxTrackSeedSeparation2(250.f * 250.f),
    m_maxLayersToTrackSeed(3),
    m_maxLayersToTrackLikeHit(3),
    m_nLayersSpannedForFit(6),
    m_nLayersSpannedForApproxFit(10),
    m_nLayersToFit(8),
    m_nLayersToFitLowMipCut(0.5f),
    m_nLayersToFitLowMipMultiplier(2),
    m_fitSuccessDotProductCut1(0.75f),
    m_fitSuccessChi2Cut1(5.0f),
    m_fitSuccessDotProductCut2(0.50f),
    m_fitSuccessChi2Cut2(2.5f),
    m_mipTrackChi2Cut(2.5f),
    m_firstLayer(1)
{
    for (unsigned int i = 0; i < 16u; ++i)
        m_isFineGranularity[i] = -1;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::SortClusterStatesByNHits(const ClusterState &lhs, const ClusterState &rhs)
{
    if (lhs.nCaloHits != rhs.nCaloHits)
        return (lhs.nCaloHits > rhs.nCaloHits);

    if ((0u == lhs.nCaloHits) && (0u == rhs.nCaloHits))
    {
        if (std::fabs(lhs.trackSeedEnergy - rhs.trackSeedEnergy) > std::numeric_limits<float>::epsilon())
            return (lhs.trackSeedEnergy > rhs.trackSeedEnergy);
    }

    const float energyLhs(static_cast<float>(lhs.hadronicEnergy));
    const float energyRhs(static_cast<float>(rhs.hadronicEnergy));

    if (std::fabs(energyLhs - energyRhs) > std::numeric_limits<float>::epsilon())
        return (energyLhs > energyRhs);

    if ((lhs.nCaloHits > 0u) && (rhs.nCaloHits > 0u))
        return (*(lhs.pFirstHit) < *(rhs.pFirstHit));

    throw StatusCodeException(STATUS_CODE_NOT_FOUND);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ConeClusteringAlgorithm::PointToSpanBoxDistSq(const float hx, const float hy, const float hz, const LayerSpan &span)
{
    const float dx((hx < span.minX) ? (span.minX - hx) : ((hx > span.maxX) ? (hx - span.maxX) : 0.f));
    const float dy((hy < span.minY) ? (span.minY - hy) : ((hy > span.maxY) ? (hy - span.maxY) : 0.f));
    const float dz((hz < span.minZ) ? (span.minZ - hz) : ((hz > span.maxZ) ? (hz - span.maxZ) : 0.f));
    return (dx * dx + dy * dy + dz * dz);
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::IsFineGranularity(const HitType hitType) const
{
    const unsigned int htIdx(static_cast<unsigned int>(hitType));
    if (htIdx < 16u)
    {
        if (m_isFineGranularity[htIdx] < 0)
            m_isFineGranularity[htIdx] = (m_pGeometry->GetHitTypeGranularity(hitType) <= FINE) ? 1 : 0;
        return (m_isFineGranularity[htIdx] != 0);
    }

    return (m_pGeometry->GetHitTypeGranularity(hitType) <= FINE);
}

//------------------------------------------------------------------------------------------------------------------------------------------

ConeClusteringAlgorithm::HitEvalContext ConeClusteringAlgorithm::MakeHitEvalContext(const CaloHit *const pCaloHit) const
{
    const bool isFine(this->IsFineGranularity(pCaloHit->GetHitType()));
    const float cellScale(pCaloHit->GetCellLengthScale());
    const float sameLayerDCut((isFine ? m_sameLayerPadWidthsFine : m_sameLayerPadWidthsCoarse) * cellScale);
    const float invSameLayerCutSq((sameLayerDCut >= std::numeric_limits<float>::epsilon()) ? (1.f / (sameLayerDCut * sameLayerDCut)) : 0.f);

    const HitEvalContext ctx = {
        pCaloHit,
        pCaloHit->GetPositionVector(),
        pCaloHit->GetExpectedDirection(),
        pCaloHit->GetPseudoLayer(),
        isFine,
        cellScale,
        sameLayerDCut,
        invSameLayerCutSq,
        isFine ? m_tanConeAngleFine : m_tanConeAngleCoarse,
        (isFine ? m_additionalPadWidthsFine : m_additionalPadWidthsCoarse) * cellScale
    };
    return ctx;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::Run()
{
    m_firstLayer = PandoraContentApi::GetPlugins(*this)->GetPseudoLayerPlugin()->GetPseudoLayerAtIp();
    m_pGeometry = PandoraContentApi::GetGeometry(*this);
    for (unsigned int i = 0; i < 16u; ++i)
        m_isFineGranularity[i] = -1;

    const CaloHitList *pCaloHitList = nullptr;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pCaloHitList));

    if (pCaloHitList->empty())
        return STATUS_CODE_SUCCESS;

    const TrackList *pTrackList = nullptr;
    if (0 != m_clusterSeedStrategy)
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pTrackList));

    std::vector<HitKDNode4D> &hitNodes4D(m_workspace.hitNodes4D);
    std::vector<const CaloHit *> &selectableHits(m_workspace.selectableHits);
    std::vector<HitEvalContext> &hitContexts(m_workspace.hitContexts);
    ClusterVector &clusterVector(m_workspace.clusterVector);
    ClusterStatePool &clusterStates(m_workspace.clusterStates);

    hitNodes4D.clear();
    selectableHits.clear();
    hitContexts.clear();
    clusterVector.clear();
    clusterStates.clear();
    m_tracksKdTree.clear();
    m_hitsKdTree.clear();

    const size_t nInputHits(pCaloHitList->size());
    selectableHits.reserve(nInputHits);
    hitContexts.reserve(nInputHits);
    hitNodes4D.reserve(nInputHits);

    std::array<float, 4> minpos4{ {0.f, 0.f, 0.f, 0.f} }, maxpos4{ {0.f, 0.f, 0.f, 0.f} };
    unsigned int minPseudoLayer(std::numeric_limits<unsigned int>::max());
    unsigned int maxPseudoLayer(0u);
    unsigned int nAvailHits(0u);

    for (const CaloHit *const pCaloHit : *pCaloHitList)
    {
        if (!PandoraContentApi::IsAvailable(*this, pCaloHit))
            continue;

        const unsigned int pseudoLayer(pCaloHit->GetPseudoLayer());
        int32_t selId(-1);

        if ((m_shouldUseIsolatedHits || !pCaloHit->IsIsolated()) &&
            (!m_shouldUseOnlyECalHits || (ECAL == pCaloHit->GetHitType())))
        {
            selId = static_cast<int32_t>(selectableHits.size());
            selectableHits.push_back(pCaloHit);
            hitContexts.push_back(this->MakeHitEvalContext(pCaloHit));
            if (pseudoLayer < minPseudoLayer) minPseudoLayer = pseudoLayer;
            if (pseudoLayer > maxPseudoLayer) maxPseudoLayer = pseudoLayer;
        }

        const CartesianVector &pos(pCaloHit->GetPositionVector());
        const float layerF(static_cast<float>(pseudoLayer));
        hitNodes4D.emplace_back(selId, pos.GetX(), pos.GetY(), pos.GetZ(), layerF);

        if (0u == nAvailHits)
        {
            minpos4[0] = pos.GetX(); minpos4[1] = pos.GetY(); minpos4[2] = pos.GetZ(); minpos4[3] = layerF;
            maxpos4[0] = pos.GetX(); maxpos4[1] = pos.GetY(); maxpos4[2] = pos.GetZ(); maxpos4[3] = layerF;
        }
        else
        {
            minpos4[0] = std::min(pos.GetX(), minpos4[0]);
            minpos4[1] = std::min(pos.GetY(), minpos4[1]);
            minpos4[2] = std::min(pos.GetZ(), minpos4[2]);
            minpos4[3] = std::min(layerF, minpos4[3]);
            maxpos4[0] = std::max(pos.GetX(), maxpos4[0]);
            maxpos4[1] = std::max(pos.GetY(), maxpos4[1]);
            maxpos4[2] = std::max(pos.GetZ(), maxpos4[2]);
            maxpos4[3] = std::max(layerF, maxpos4[3]);
        }

        ++nAvailHits;
    }

    if (selectableHits.empty())
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->SeedClustersAndBuildTrackKDTree(pTrackList, clusterVector, clusterStates));
        m_tracksKdTree.clear();
        return this->RemoveEmptyClusters(clusterVector, clusterStates);
    }

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->SeedClustersAndBuildTrackKDTree(pTrackList, clusterVector, clusterStates));

    const KDTreeTesseract hitsBoundingRegion(minpos4[0], maxpos4[0], minpos4[1], maxpos4[1], minpos4[2], maxpos4[2], minpos4[3], maxpos4[3]);
    m_hitsKdTree.build(hitNodes4D, hitsBoundingRegion);

    const unsigned int layerSpan(maxPseudoLayer - minPseudoLayer + 1u);
    std::vector<std::vector<uint32_t> > &layerSelectableIds(m_workspace.layerSelectableIds);
    if (layerSelectableIds.size() < layerSpan)
        layerSelectableIds.resize(layerSpan);
    for (unsigned int offset = 0; offset < layerSpan; ++offset)
        layerSelectableIds[offset].clear();

    const uint32_t nSel(static_cast<uint32_t>(selectableHits.size()));
    for (uint32_t selId = 0; selId < nSel; ++selId)
    {
        layerSelectableIds[hitContexts[selId].pseudoLayer - minPseudoLayer].push_back(selId);
    }

    std::vector<int32_t> &selHitClusterId(m_workspace.selHitClusterId);
    selHitClusterId.assign(nSel, -1);

    std::vector<int32_t> &selHitLocalIdx(m_workspace.selHitLocalIdx);
    if (selHitLocalIdx.size() < nSel)
        selHitLocalIdx.resize(nSel, -1);

    std::vector<HitClusterKDTree3D> &layerClusteredTrees(m_workspace.layerClusteredTrees);
    if (layerClusteredTrees.size() < layerSpan)
        layerClusteredTrees.resize(layerSpan);
    for (unsigned int offset = 0; offset < layerSpan; ++offset)
        layerClusteredTrees[offset].clear();

    std::vector<uint32_t> &seenStamp(m_workspace.seenStamp);
    seenStamp.assign(clusterStates.size(), 0u);
    uint32_t curStamp(0u);

    std::vector<HitClusterKDNode3D> &clusteredLayerNodes(m_workspace.clusteredLayerNodes);
    const bool trackHistoryActive(m_shouldUseTrackSeed && !m_shouldFollowInitialDirection && (m_maxLayersToTrackLikeHit > 0u));

    for (unsigned int offset = 0; offset < layerSpan; ++offset)
    {
        const std::vector<uint32_t> &layerSelIds(layerSelectableIds[offset]);
        if (layerSelIds.empty())
            continue;

        const unsigned int pseudoLayer(minPseudoLayer + offset);

        this->UpdateClusterFitResults(clusterStates);

        const StatusCode statusPrev(this->FindHitsInPreviousLayers(pseudoLayer, minPseudoLayer, layerSelIds, curStamp));
        if (STATUS_CODE_SUCCESS != statusPrev)
        {
            m_tracksKdTree.clear();
            m_hitsKdTree.clear();
            return statusPrev;
        }

        const StatusCode statusSame(this->FindHitsInSameLayer(pseudoLayer, layerSelIds, curStamp));
        if (STATUS_CODE_SUCCESS != statusSame)
        {
            m_tracksKdTree.clear();
            m_hitsKdTree.clear();
            return statusSame;
        }

        // Build per-layer 3D tree of clustered hits and update track-like hit flags for subsequent layers
        if (pseudoLayer < maxPseudoLayer)
        {
            clusteredLayerNodes.clear();
            clusteredLayerNodes.reserve(layerSelIds.size());
            std::array<float, 3> lmin{ {0.f, 0.f, 0.f} }, lmax{ {0.f, 0.f, 0.f} };
            unsigned int nClusteredInLayer(0u);

            for (size_t li = 0, liEnd = layerSelIds.size(); li < liEnd; ++li)
            {
                const uint32_t selId(layerSelIds[li]);
                const int32_t cid(selHitClusterId[selId]);
                if (cid < 0)
                    continue;

                const HitEvalContext &ctx(hitContexts[selId]);
                const CartesianVector &pos(ctx.hitPosition);
                clusteredLayerNodes.emplace_back(static_cast<uint32_t>(cid), pos.GetX(), pos.GetY(), pos.GetZ());

                if (0u == nClusteredInLayer)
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
                ++nClusteredInLayer;

                if (trackHistoryActive)
                {
                    ClusterState &st(clusterStates[static_cast<size_t>(cid)]);
                    if (st.isTrackSeeded && !st.HasTrackLikeHitInLayer(pseudoLayer))
                    {
                        float tempDistance(std::numeric_limits<float>::max());
                        const StatusCode tkSc(this->GetDistanceToTrackSeed(st, pos, ctx.isFine, ctx.cellLengthScale, tempDistance));
                        if ((STATUS_CODE_SUCCESS != tkSc) && (STATUS_CODE_UNCHANGED != tkSc))
                        {
                            m_tracksKdTree.clear();
                            m_hitsKdTree.clear();
                            return tkSc;
                        }
                        if ((STATUS_CODE_SUCCESS == tkSc) && (tempDistance < m_genericDistanceCut))
                            st.SetTrackLikeHitInLayer(pseudoLayer);
                    }
                }
            }

            if (nClusteredInLayer > 0u)
            {
                const KDTreeCube layerBounds(lmin[0], lmax[0], lmin[1], lmax[1], lmin[2], lmax[2]);
                layerClusteredTrees[offset].build(clusteredLayerNodes, layerBounds);
            }
        }
    }

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->RemoveEmptyClusters(clusterVector, clusterStates));

    m_tracksKdTree.clear();
    m_hitsKdTree.clear();

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::SeedClustersAndBuildTrackKDTree(const TrackList *const pTrackList,
    ClusterVector &clusterVector, ClusterStatePool &clusterStates)
{
    m_tracksKdTree.clear();

    if (0 == m_clusterSeedStrategy)
        return STATUS_CODE_SUCCESS;

    if (nullptr == pTrackList)
        return STATUS_CODE_FAILURE;

    std::vector<TrackKDNode3D> &trackNodes(m_workspace.trackNodes);
    trackNodes.clear();
    const size_t nTracks(pTrackList->size());
    trackNodes.reserve(nTracks);
    clusterVector.reserve(nTracks);
    clusterStates.reserve(nTracks);

    std::array<float, 3> tmin{ {0.f, 0.f, 0.f} }, tmax{ {0.f, 0.f, 0.f} };
    unsigned int nFormTracks(0u);

    for (TrackList::const_iterator iter = pTrackList->begin(), iterEnd = pTrackList->end(); iter != iterEnd; ++iter)
    {
        const Track *const pTrack(*iter);
        if (!pTrack->CanFormPfo())
            continue;

        bool useTrack(false);
        if (2 == m_clusterSeedStrategy)
        {
            useTrack = true;
        }
        else if ((1 == m_clusterSeedStrategy) && pTrack->IsProjectedToEndCap())
        {
            useTrack = true;
        }

        int32_t clusterId(-1);
        if (useTrack)
        {
            const Cluster *pCluster = nullptr;
            PandoraContentApi::Cluster::Parameters parameters;
            parameters.m_pTrack = pTrack;
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Cluster::Create(*this, parameters, pCluster));

            clusterId = static_cast<int32_t>(clusterVector.size());
            clusterVector.push_back(pCluster);

            const TrackState &trackState(pTrack->GetTrackStateAtCalorimeter());
            ClusterState &st(clusterStates.alloc());
            st.pCluster = pCluster;
            st.isTrackSeeded = true;
            st.trackSeedEnergy = pTrack->GetEnergyAtDca();
            st.trackSeedPos = trackState.GetPosition();
            st.trackDirection = trackState.GetMomentum().GetUnitVector();
            st.initialDirection = st.trackDirection;
            st.initialDirDirty = false;
        }

        const CartesianVector &pos(pTrack->GetTrackStateAtCalorimeter().GetPosition());
        trackNodes.emplace_back(clusterId, pos.GetX(), pos.GetY(), pos.GetZ());

        if (0u == nFormTracks)
        {
            tmin[0] = pos.GetX(); tmin[1] = pos.GetY(); tmin[2] = pos.GetZ();
            tmax[0] = pos.GetX(); tmax[1] = pos.GetY(); tmax[2] = pos.GetZ();
        }
        else
        {
            tmin[0] = std::min(pos.GetX(), tmin[0]);
            tmin[1] = std::min(pos.GetY(), tmin[1]);
            tmin[2] = std::min(pos.GetZ(), tmin[2]);
            tmax[0] = std::max(pos.GetX(), tmax[0]);
            tmax[1] = std::max(pos.GetY(), tmax[1]);
            tmax[2] = std::max(pos.GetZ(), tmax[2]);
        }

        ++nFormTracks;
    }

    if (nFormTracks > 0u)
    {
        const KDTreeCube tracksBoundingRegion(tmin[0], tmax[0], tmin[1], tmax[1], tmin[2], tmax[2]);
        m_tracksKdTree.build(trackNodes, tracksBoundingRegion);
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::UpdateClusterFitResults(ClusterStatePool &clusterStates) const
{
    ClusterFitPointList &fitPoints(m_workspace.fitPoints);

    for (size_t ci = 0, ciEnd = clusterStates.size(); ci < ciEnd; ++ci)
    {
        ClusterState &st(clusterStates[ci]);
        const unsigned int nHits(st.nCaloHits);

        if (nHits == st.fittedNHits)
            continue;

        st.fitResult.Reset();

        if ((nHits > 1u) && !st.layerSpans.empty())
        {
            const unsigned int innerLayer(st.layerSpans.front().layer);
            const unsigned int outerLayer(st.layerSpans.back().layer);
            const unsigned int nLayersSpanned(outerLayer - innerLayer);

            if (nLayersSpanned > m_nLayersSpannedForFit)
            {
                unsigned int nLayersToFit(m_nLayersToFit);
                const float mipFraction(static_cast<float>(st.nPossibleMipHits) / static_cast<float>(nHits));

                if ((mipFraction - m_nLayersToFitLowMipCut) < std::numeric_limits<float>::epsilon())
                    nLayersToFit *= m_nLayersToFitLowMipMultiplier;

                const unsigned int startLayer((nLayersSpanned > nLayersToFit) ? (outerLayer - nLayersToFit) : innerLayer);
                const size_t nOccupiedLayers(st.layerSpans.size());

                if ((startLayer < outerLayer) && (nOccupiedLayers >= 2u))
                {
                    fitPoints.clear();
                    fitPoints.reserve(std::min(nOccupiedLayers, static_cast<size_t>(outerLayer - startLayer + 1u)));

                    int firstIdx(static_cast<int>(nOccupiedLayers) - 1);
                    while ((firstIdx > 0) && (st.layerSpans[static_cast<size_t>(firstIdx - 1)].layer >= startLayer))
                        --firstIdx;

                    bool buildFailed(false);
                    for (size_t si = static_cast<size_t>(firstIdx); si < nOccupiedLayers; ++si)
                    {
                        LayerSpan &ls(st.layerSpans[si]);
                        if (ls.layer < startLayer)
                            continue;
                        if (ls.layer > outerLayer)
                            break;

                        if (0u == ls.fitPointState)
                        {
                            try
                            {
                                const float invCount(static_cast<float>(ls.count));
                                const uint32_t fpIdx(static_cast<uint32_t>(st.cachedFitPoints.size()));
                                st.cachedFitPoints.push_back(ClusterFitPoint(ls.GetCentroid(), ls.sumNormal.GetUnitVector(),
                                    ls.sumCellLengthScale / invCount, ls.sumInputEnergy / invCount, ls.layer));
                                ls.fitPointIndex = fpIdx;
                                ls.fitPointState = 1u;
                            }
                            catch (StatusCodeException &)
                            {
                                ls.fitPointState = 2u;
                                st.fitResult.SetSuccessFlag(false);
                                buildFailed = true;
                                break;
                            }
                        }
                        else if (2u == ls.fitPointState)
                        {
                            st.fitResult.SetSuccessFlag(false);
                            buildFailed = true;
                            break;
                        }

                        fitPoints.push_back(st.cachedFitPoints[ls.fitPointIndex]);
                    }

                    if (!buildFailed)
                    {
                        (void) ClusterFitHelper::FitPoints(fitPoints, st.fitResult);

                        if (st.fitResult.IsFitSuccessful())
                        {
                            const float dotProduct(st.fitResult.GetDirection().GetDotProduct(st.GetInitialDirection()));
                            const float chi2(st.fitResult.GetChi2());

                            if (((dotProduct < m_fitSuccessDotProductCut1) && (chi2 > m_fitSuccessChi2Cut1)) ||
                                ((dotProduct < m_fitSuccessDotProductCut2) && (chi2 > m_fitSuccessChi2Cut2)))
                            {
                                st.fitResult.SetSuccessFlag(false);
                            }
                        }
                    }
                }
            }
            else if (nLayersSpanned > m_nLayersSpannedForApproxFit)
            {
                const CartesianVector centroidChange(st.layerSpans.back().GetCentroid() - st.layerSpans.front().GetCentroid());
                st.fitResult.Reset();
                st.fitResult.SetDirection(centroidChange.GetUnitVector());
                st.fitResult.SetSuccessFlag(true);
            }
        }

        st.fittedNHits = nHits;
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::FindHitsInPreviousLayers(const unsigned int pseudoLayer, const unsigned int minPseudoLayer,
    const std::vector<uint32_t> &layerSelIds, uint32_t &curStamp)
{
    if (0u == pseudoLayer)
        return STATUS_CODE_SUCCESS;

    const std::vector<HitEvalContext> &hitContexts(m_workspace.hitContexts);
    const std::vector<HitClusterKDTree3D> &layerClusteredTrees(m_workspace.layerClusteredTrees);
    std::vector<int32_t> &selHitClusterId(m_workspace.selHitClusterId);
    ClusterStatePool &clusterStates(m_workspace.clusterStates);
    std::vector<uint32_t> &seenStamp(m_workspace.seenStamp);
    std::vector<TrackKDNode3D> &foundTracks(m_workspace.foundTracks);
    std::vector<uint32_t> &nearbyTrackClusterIds(m_workspace.nearbyTrackClusterIds);
    std::vector<uint32_t> &nearbyClusterIds(m_workspace.nearbyClusterIds);

    const float maxTrackSeedSeparation(std::sqrt(m_maxTrackSeedSeparation2) * 1.0001f + 1e-3f);
    const float maxConeSep(std::sqrt(m_coneApproachMaxSeparation2));
    const float maxConeSepBound(maxConeSep * 1.0001f + 1e-3f);
    const float maxAbsClusterDirProj(std::max(std::fabs(m_maxClusterDirProjection), std::fabs(m_minClusterDirProjection)));
    const float maxProj(std::min(maxAbsClusterDirProj, maxConeSep));
    const bool hasTracksTree(!m_tracksKdTree.empty());

    if (seenStamp.size() < clusterStates.size())
        seenStamp.resize(clusterStates.size(), 0u);

    for (size_t li = 0, liEnd = layerSelIds.size(); li < liEnd; ++li)
    {
        const uint32_t selId(layerSelIds[li]);
        if (selHitClusterId[selId] >= 0)
            continue;

        const HitEvalContext &ctx(hitContexts[selId]);
        const unsigned int layersToStepBack(ctx.isFine ? m_layersToStepBackFine : m_layersToStepBackCoarse);

        if (0u == layersToStepBack)
            continue;

        nearbyTrackClusterIds.clear();
        if (hasTracksTree)
        {
            float tkSearchWidth(maxTrackSeedSeparation);
            if ((pseudoLayer <= layersToStepBack) || (pseudoLayer < (m_firstLayer + layersToStepBack)))
            {
                const float seedPerp((m_genericDistanceCut * 1.0002f + 1e-4f) * (maxProj * ctx.tanConeAngle + ctx.conePadTerm));
                const float seedConeRad(std::min(maxConeSepBound, std::sqrt(maxProj * maxProj + seedPerp * seedPerp) * 1.001f + 1e-3f));
                if (seedConeRad > tkSearchWidth)
                    tkSearchWidth = seedConeRad;
            }

            const KDTreeCube searchRegionTks(build_3d_kd_search_region(ctx.hitPosition, tkSearchWidth, tkSearchWidth, tkSearchWidth));
            foundTracks.clear();
            m_tracksKdTree.search(searchRegionTks, foundTracks);
            for (size_t ti = 0, tiEnd = foundTracks.size(); ti < tiEnd; ++ti)
            {
                const int32_t cid(foundTracks[ti].data);
                if (cid >= 0)
                    nearbyTrackClusterIds.push_back(static_cast<uint32_t>(cid));
            }
        }

        const float queryPt[3] = { ctx.hitPosition.GetX(), ctx.hitPosition.GetY(), ctx.hitPosition.GetZ() };

        int32_t bestClusterId(-1);
        float bestClusterEnergy(0.f);
        float smallestGenericDistance(m_genericDistanceCut);

        for (unsigned int stepBackLayer = 1u; (stepBackLayer <= layersToStepBack) && (stepBackLayer <= pseudoLayer); ++stepBackLayer)
        {
            const unsigned int searchLayer(pseudoLayer - stepBackLayer);
            if (++curStamp == 0u)
            {
                std::fill(seenStamp.begin(), seenStamp.end(), 0u);
                curStamp = 1u;
            }
            nearbyClusterIds.clear();

            const bool allowSeedOnly((0u == searchLayer) || (searchLayer < m_firstLayer));
            for (size_t ti = 0, tiEnd = nearbyTrackClusterIds.size(); ti < tiEnd; ++ti)
            {
                const uint32_t cid(nearbyTrackClusterIds[ti]);
                if ((seenStamp[cid] != curStamp) && (allowSeedOnly || clusterStates[cid].HasLayer(searchLayer)))
                {
                    seenStamp[cid] = curStamp;
                    nearbyClusterIds.push_back(cid);
                }
            }

            if (searchLayer >= minPseudoLayer)
            {
                const HitClusterKDTree3D &layerTree(layerClusteredTrees[searchLayer - minPseudoLayer]);
                if (!layerTree.empty())
                {
                    float maxPossibleRaw(0.f);
                    if (m_shouldFollowInitialDirection)
                    {
                        maxPossibleRaw = smallestGenericDistance * 5.001f + 1e-4f;
                    }
                    else if (m_shouldUseTrackSeed || (0u != m_clusterSeedStrategy))
                    {
                        maxPossibleRaw = std::min(m_genericDistanceCut * 1.0002f, smallestGenericDistance * 5.001f + 1e-4f);
                    }
                    else
                    {
                        maxPossibleRaw = smallestGenericDistance * 1.0002f + 1e-4f;
                    }

                    const float maxPerp(maxPossibleRaw * (maxProj * ctx.tanConeAngle + ctx.conePadTerm));
                    const float coneSearchRadius(std::min(maxConeSepBound,
                        std::sqrt(maxProj * maxProj + maxPerp * maxPerp) * 1.001f + 1e-3f));
                    float coneSearchRadiusSq(coneSearchRadius * coneSearchRadius);
                    const KDTreeCube searchRegionHits(build_3d_kd_search_region(ctx.hitPosition,
                        coneSearchRadius, coneSearchRadius, coneSearchRadius));

                    layerTree.searchRadiusBox(searchRegionHits, queryPt, coneSearchRadiusSq, [&](const HitClusterKDNode3D &node)
                    {
                        const uint32_t cid(node.data);
                        if (seenStamp[cid] == curStamp)
                            return;

                        const float dx(node.dims[0] - queryPt[0]);
                        const float dy(node.dims[1] - queryPt[1]);
                        const float dz(node.dims[2] - queryPt[2]);
                        if ((dx * dx + dy * dy + dz * dz) > coneSearchRadiusSq)
                            return;

                        seenStamp[cid] = curStamp;
                        nearbyClusterIds.push_back(cid);
                    });
                }
            }

            if (nearbyClusterIds.size() > 1u)
            {
                std::sort(nearbyClusterIds.begin(), nearbyClusterIds.end(),
                    [&](const uint32_t lhs, const uint32_t rhs) -> bool
                    {
                        if (lhs == rhs)
                            return false;
                        return ConeClusteringAlgorithm::SortClusterStatesByNHits(clusterStates[lhs], clusterStates[rhs]);
                    });
            }

            for (size_t ci = 0, ciEnd = nearbyClusterIds.size(); ci < ciEnd; ++ci)
            {
                const uint32_t cid(nearbyClusterIds[ci]);
                const ClusterState &st(clusterStates[cid]);
                float genericDistance(std::numeric_limits<float>::max());
                const float clusterEnergy(static_cast<float>(st.hadronicEnergy));

                PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_UNCHANGED, !=,
                    this->GetGenericDistanceToHit(st, ctx, searchLayer, smallestGenericDistance, genericDistance));

                if ((genericDistance < smallestGenericDistance) ||
                    ((genericDistance == smallestGenericDistance) && (clusterEnergy > bestClusterEnergy)))
                {
                    bestClusterId = static_cast<int32_t>(cid);
                    bestClusterEnergy = clusterEnergy;
                    smallestGenericDistance = genericDistance;
                }
            }

            if ((0u == m_clusterFormationStrategy) && (bestClusterId >= 0))
            {
                ClusterState &bestSt(clusterStates[static_cast<size_t>(bestClusterId)]);
                PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddToCluster(*this, bestSt.pCluster, ctx.pCaloHit));
                selHitClusterId[selId] = bestClusterId;
                bestSt.RecordHit(ctx);
                break;
            }
        }

        if ((1u == m_clusterFormationStrategy) && (bestClusterId >= 0))
        {
            ClusterState &bestSt(clusterStates[static_cast<size_t>(bestClusterId)]);
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddToCluster(*this, bestSt.pCluster, ctx.pCaloHit));
            selHitClusterId[selId] = bestClusterId;
            bestSt.RecordHit(ctx);
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::FindHitsInSameLayer(const unsigned int pseudoLayer, const std::vector<uint32_t> &layerSelIds,
    uint32_t &curStamp)
{
    const unsigned int nLayerHits(static_cast<unsigned int>(layerSelIds.size()));
    if (0u == nLayerHits)
        return STATUS_CODE_SUCCESS;

    const std::vector<HitEvalContext> &hitContexts(m_workspace.hitContexts);
    std::vector<int32_t> &selHitClusterId(m_workspace.selHitClusterId);
    std::vector<int32_t> &selHitLocalIdx(m_workspace.selHitLocalIdx);
    ClusterVector &clusterVector(m_workspace.clusterVector);
    ClusterStatePool &clusterStates(m_workspace.clusterStates);
    std::vector<uint32_t> &seenStamp(m_workspace.seenStamp);
    std::vector<TrackKDNode3D> &foundTracks(m_workspace.foundTracks);
    std::vector<HitKDNode4D> &foundHits4D(m_workspace.foundHits4D);
    std::vector<uint32_t> &trackCachePool(m_workspace.trackCachePool);
    std::vector<uint32_t> &hitCachePool(m_workspace.hitCachePool);
    std::vector<uint32_t> &nearbyClusterIds(m_workspace.nearbyClusterIds);

    const float maxTrackSeedSeparation(std::sqrt(m_maxTrackSeedSeparation2));
    const bool hasTracksTree(!m_tracksKdTree.empty());

    std::vector<uint8_t> &available(m_workspace.available);
    std::vector<uint8_t> &inWorklist(m_workspace.inWorklist);
    std::vector<uint32_t> &workRing(m_workspace.workRing);
    available.assign(nLayerHits, 0u);
    inWorklist.assign(nLayerHits, 0u);

    uint32_t ringCap(16u);
    while (ringCap <= nLayerHits)
        ringCap <<= 1u;
    if (workRing.size() < ringCap)
        workRing.resize(ringCap);
    const uint32_t ringMask(ringCap - 1u);
    uint32_t ringHead(0u), ringTail(0u);

    for (unsigned int i = 0; i < nLayerHits; ++i)
    {
        const uint32_t selId(layerSelIds[i]);
        selHitLocalIdx[selId] = static_cast<int32_t>(i);
        if (selHitClusterId[selId] < 0)
        {
            available[i] = 1u;
            inWorklist[i] = 1u;
            workRing[ringTail] = i;
            ringTail = (ringTail + 1u) & ringMask;
        }
    }

    CacheSlice zeroSlice;
    zeroSlice.offset = 0u;
    zeroSlice.length = 0u;

    std::vector<uint8_t> &tracksCached(m_workspace.tracksCached);
    std::vector<uint8_t> &hitsCached(m_workspace.hitsCached);
    std::vector<CacheSlice> &trackSlices(m_workspace.trackSlices);
    std::vector<CacheSlice> &hitSlices(m_workspace.hitSlices);

    tracksCached.assign(nLayerHits, 0u);
    hitsCached.assign(nLayerHits, 0u);
    if (trackSlices.size() < nLayerHits)
        trackSlices.resize(nLayerHits, zeroSlice);
    if (hitSlices.size() < nLayerHits)
        hitSlices.resize(nLayerHits, zeroSlice);

    trackCachePool.clear();
    hitCachePool.clear();

    unsigned int seedCursor(0u);

    while (true)
    {
        while (ringHead != ringTail)
        {
            const unsigned int hitIndex(workRing[ringHead]);
            ringHead = (ringHead + 1u) & ringMask;
            inWorklist[hitIndex] = 0u;

            if (0u == available[hitIndex])
                continue;

            const uint32_t selId(layerSelIds[hitIndex]);
            const HitEvalContext &ctx(hitContexts[selId]);
            const float hitSearchWidth(ctx.sameLayerDCut);

            if (seenStamp.size() < clusterStates.size())
                seenStamp.resize(clusterStates.size(), 0u);
            if (++curStamp == 0u)
            {
                std::fill(seenStamp.begin(), seenStamp.end(), 0u);
                curStamp = 1u;
            }
            nearbyClusterIds.clear();

            // Nearby tracks (cached per hitIndex, including empty results)
            if (hasTracksTree)
            {
                if (0u != tracksCached[hitIndex])
                {
                    const CacheSlice ts(trackSlices[hitIndex]);
                    for (uint32_t k = 0; k < ts.length; ++k)
                    {
                        const uint32_t cid(trackCachePool[ts.offset + k]);
                        if (seenStamp[cid] != curStamp)
                        {
                            seenStamp[cid] = curStamp;
                            nearbyClusterIds.push_back(cid);
                        }
                    }
                }
                else
                {
                    tracksCached[hitIndex] = 1u;
                    const uint32_t startOff(static_cast<uint32_t>(trackCachePool.size()));
                    const KDTreeCube searchRegionTks(build_3d_kd_search_region(ctx.hitPosition, maxTrackSeedSeparation,
                        maxTrackSeedSeparation, maxTrackSeedSeparation));
                    foundTracks.clear();
                    m_tracksKdTree.search(searchRegionTks, foundTracks);
                    for (int k = static_cast<int>(foundTracks.size()) - 1; k >= 0; --k)
                    {
                        const int32_t cid(foundTracks[k].data);
                        if (cid >= 0)
                        {
                            const uint32_t ucid(static_cast<uint32_t>(cid));
                            trackCachePool.push_back(ucid);
                            if (seenStamp[ucid] != curStamp)
                            {
                                seenStamp[ucid] = curStamp;
                                nearbyClusterIds.push_back(ucid);
                            }
                        }
                    }
                    CacheSlice ts;
                    ts.offset = startOff;
                    ts.length = static_cast<uint32_t>(trackCachePool.size()) - startOff;
                    trackSlices[hitIndex] = ts;
                }
            }

            // Nearby same-layer hits (stored in reverse found_hits order matching std::unordered_multimap::equal_range)
            if (0u != hitsCached[hitIndex])
            {
                const CacheSlice hs(hitSlices[hitIndex]);
                for (uint32_t k = 0; k < hs.length; ++k)
                {
                    const uint32_t nbSelId(hitCachePool[hs.offset + k]);
                    const int32_t cid(selHitClusterId[nbSelId]);
                    if ((cid >= 0) && (seenStamp[cid] != curStamp))
                    {
                        seenStamp[cid] = curStamp;
                        nearbyClusterIds.push_back(static_cast<uint32_t>(cid));
                    }
                }
            }
            else
            {
                hitsCached[hitIndex] = 1u;
                const uint32_t startOff(static_cast<uint32_t>(hitCachePool.size()));
                const KDTreeTesseract searchRegionHits(build_4d_kd_search_region(ctx.hitPosition, hitSearchWidth,
                    hitSearchWidth, hitSearchWidth, static_cast<float>(pseudoLayer)));
                foundHits4D.clear();
                m_hitsKdTree.search(searchRegionHits, foundHits4D);

                for (int k = static_cast<int>(foundHits4D.size()) - 1; k >= 0; --k)
                {
                    const int32_t nbSelId(foundHits4D[k].data);
                    if (nbSelId >= 0)
                    {
                        hitCachePool.push_back(static_cast<uint32_t>(nbSelId));
                        const int32_t cid(selHitClusterId[nbSelId]);
                        if ((cid >= 0) && (seenStamp[cid] != curStamp))
                        {
                            seenStamp[cid] = curStamp;
                            nearbyClusterIds.push_back(static_cast<uint32_t>(cid));
                        }
                    }
                }
                CacheSlice hs;
                hs.offset = startOff;
                hs.length = static_cast<uint32_t>(hitCachePool.size()) - startOff;
                hitSlices[hitIndex] = hs;
            }

            if (nearbyClusterIds.size() > 1u)
            {
                std::sort(nearbyClusterIds.begin(), nearbyClusterIds.end(),
                    [&](const uint32_t lhs, const uint32_t rhs) -> bool
                    {
                        if (lhs == rhs)
                            return false;
                        return ConeClusteringAlgorithm::SortClusterStatesByNHits(clusterStates[lhs], clusterStates[rhs]);
                    });
            }

            int32_t bestClusterId(-1);
            float bestClusterEnergy(0.f);
            float smallestGenericDistance(m_genericDistanceCut);

            for (size_t ci = 0, ciEnd = nearbyClusterIds.size(); ci < ciEnd; ++ci)
            {
                const uint32_t cid(nearbyClusterIds[ci]);
                const ClusterState &st(clusterStates[cid]);
                float genericDistance(std::numeric_limits<float>::max());
                const float clusterEnergy(static_cast<float>(st.hadronicEnergy));

                const StatusCode gdSc(this->GetGenericDistanceToHit(st, ctx, pseudoLayer, smallestGenericDistance, genericDistance));
                if ((STATUS_CODE_SUCCESS != gdSc) && (STATUS_CODE_UNCHANGED != gdSc))
                {
                    for (unsigned int i = 0; i < nLayerHits; ++i)
                        selHitLocalIdx[layerSelIds[i]] = -1;
                    return gdSc;
                }

                if ((genericDistance < smallestGenericDistance) ||
                    ((genericDistance == smallestGenericDistance) && (clusterEnergy > bestClusterEnergy)))
                {
                    bestClusterId = static_cast<int32_t>(cid);
                    bestClusterEnergy = clusterEnergy;
                    smallestGenericDistance = genericDistance;
                }
            }

            if (bestClusterId >= 0)
            {
                ClusterState &bestSt(clusterStates[static_cast<size_t>(bestClusterId)]);
                const StatusCode addSc(PandoraContentApi::AddToCluster(*this, bestSt.pCluster, ctx.pCaloHit));
                if (STATUS_CODE_SUCCESS != addSc)
                {
                    for (unsigned int i = 0; i < nLayerHits; ++i)
                        selHitLocalIdx[layerSelIds[i]] = -1;
                    return addSc;
                }

                selHitClusterId[selId] = bestClusterId;
                bestSt.RecordHit(ctx);
                available[hitIndex] = 0u;

                const CacheSlice hs(hitSlices[hitIndex]);
                for (uint32_t k = 0; k < hs.length; ++k)
                {
                    const int32_t nbLocal(selHitLocalIdx[hitCachePool[hs.offset + k]]);
                    if ((nbLocal >= 0) && (0u != available[nbLocal]) && (0u == inWorklist[nbLocal]))
                    {
                        inWorklist[nbLocal] = 1u;
                        workRing[ringTail] = static_cast<uint32_t>(nbLocal);
                        ringTail = (ringTail + 1u) & ringMask;
                    }
                }
            }
        }

        while ((seedCursor < nLayerHits) && (0u == available[seedCursor]))
            ++seedCursor;

        if (seedCursor >= nLayerHits)
            break;

        available[seedCursor] = 0u;
        const uint32_t seedSelId(layerSelIds[seedCursor]);
        const HitEvalContext &seedCtx(hitContexts[seedSelId]);

        const Cluster *pCluster = nullptr;
        PandoraContentApi::Cluster::Parameters parameters;
        parameters.m_caloHitList.push_back(seedCtx.pCaloHit);
        const StatusCode createSc(PandoraContentApi::Cluster::Create(*this, parameters, pCluster));
        if (STATUS_CODE_SUCCESS != createSc)
        {
            for (unsigned int i = 0; i < nLayerHits; ++i)
                selHitLocalIdx[layerSelIds[i]] = -1;
            return createSc;
        }

        const int32_t newClusterId(static_cast<int32_t>(clusterVector.size()));
        clusterVector.push_back(pCluster);

        ClusterState &newSt(clusterStates.alloc());
        newSt.pCluster = pCluster;
        newSt.RecordHit(seedCtx);

        selHitClusterId[seedSelId] = newClusterId;

        if (0u != hitsCached[seedCursor])
        {
            const CacheSlice seedHs(hitSlices[seedCursor]);
            for (uint32_t k = 0; k < seedHs.length; ++k)
            {
                const int32_t nbLocal(selHitLocalIdx[hitCachePool[seedHs.offset + k]]);
                if ((nbLocal >= 0) && (0u != available[nbLocal]) && (0u == inWorklist[nbLocal]))
                {
                    inWorklist[nbLocal] = 1u;
                    workRing[ringTail] = static_cast<uint32_t>(nbLocal);
                    ringTail = (ringTail + 1u) & ringMask;
                }
            }
        }
    }

    for (unsigned int i = 0; i < nLayerHits; ++i)
        selHitLocalIdx[layerSelIds[i]] = -1;

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetGenericDistanceToHit(const ClusterState &state, const HitEvalContext &ctx,
    const unsigned int searchLayer, const float cutoff, float &genericDistance) const
{
    if (((0u == searchLayer) || (searchLayer < m_firstLayer)) && state.isTrackSeeded)
    {
        if (ctx.expectedDirection.GetCosOpeningAngle(state.trackDirection) < m_minHitTrackCosAngle)
            return STATUS_CODE_UNCHANGED;

        return this->GetConeApproachDistanceToHit(ctx, state.trackSeedPos, state.trackDirection,
            cutoff * 1.0001f + 1e-4f, genericDistance);
    }

    const LayerSpan *const pSpan(state.FindLayerSpan(searchLayer));
    if (nullptr == pSpan)
        return STATUS_CODE_UNCHANGED;

    const bool fitOk(state.fitResult.IsFitSuccessful());
    const CartesianVector &initialDir(state.GetInitialDirection());
    const CartesianVector &clusterDirection(fitOk ? state.fitResult.GetDirection() : initialDir);

    if (ctx.expectedDirection.GetCosOpeningAngle(clusterDirection) < m_minHitClusterCosAngle)
        return STATUS_CODE_UNCHANGED;

    float initialDirectionDistance(std::numeric_limits<float>::max());
    float currentDirectionDistance(std::numeric_limits<float>::max());
    float trackSeedDistance(std::numeric_limits<float>::max());

    const bool useTrackSeed(m_shouldUseTrackSeed && state.isTrackSeeded);
    const bool followInitialDirection(m_shouldFollowInitialDirection && state.isTrackSeeded && (searchLayer > m_trackSeedCutOffLayer));

    if (!useTrackSeed || (searchLayer > m_trackSeedCutOffLayer))
    {
        const CartesianVector *const layerPositions(&state.hitPositions[pSpan->offset]);

        if (searchLayer == ctx.pseudoLayer)
        {
            return this->GetDistanceToHitInSameLayer(ctx, *pSpan, layerPositions, cutoff, genericDistance);
        }

        const float initMaxRaw(followInitialDirection ? (cutoff * 5.001f + 1e-3f) : (cutoff * 1.0001f + 1e-4f));
        const StatusCode initialStatusCode(this->GetConeApproachDistanceToHit(ctx, *pSpan, layerPositions,
            initialDir, initMaxRaw, initialDirectionDistance));

        if (STATUS_CODE_SUCCESS == initialStatusCode)
        {
            if (followInitialDirection)
                initialDirectionDistance /= 5.;
        }
        else if (STATUS_CODE_UNCHANGED != initialStatusCode)
        {
            return initialStatusCode;
        }

        if (fitOk)
        {
            const float target(std::min(cutoff, initialDirectionDistance));
            const float curMaxRaw((state.isTrackSeeded ? std::min(m_genericDistanceCut, target * 5.001f) : target) * 1.0001f + 1e-4f);
            const StatusCode currentStatusCode(this->GetConeApproachDistanceToHit(ctx, *pSpan, layerPositions,
                state.fitResult.GetDirection(), curMaxRaw, currentDirectionDistance));

            if (STATUS_CODE_SUCCESS == currentStatusCode)
            {
                if ((currentDirectionDistance < m_genericDistanceCut) && state.isTrackSeeded)
                {
                    try
                    {
                        if (state.fitResult.GetChi2() < m_mipTrackChi2Cut)
                            currentDirectionDistance /= 5.;
                    }
                    catch (StatusCodeException &) {}
                }
            }
            else if (STATUS_CODE_UNCHANGED != currentStatusCode)
            {
                return currentStatusCode;
            }
        }
    }

    if (useTrackSeed && !followInitialDirection)
    {
        const StatusCode trackStatusCode(this->GetDistanceToTrackSeed(state, ctx, searchLayer, trackSeedDistance));

        if (STATUS_CODE_SUCCESS == trackStatusCode)
        {
            if (trackSeedDistance < m_genericDistanceCut)
                trackSeedDistance /= 5.;
        }
        else if (STATUS_CODE_UNCHANGED != trackStatusCode)
        {
            return trackStatusCode;
        }
    }

    const float smallestDistance(std::min(trackSeedDistance, std::min(initialDirectionDistance, currentDirectionDistance)));
    if (smallestDistance < genericDistance)
    {
        genericDistance = smallestDistance;

        if (std::numeric_limits<float>::max() != genericDistance)
            return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_UNCHANGED;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetDistanceToHitInSameLayer(const HitEvalContext &ctx, const LayerSpan &span,
    const CartesianVector *const layerPositions, const float cutoff, float &distance) const
{
    const float dCut(ctx.sameLayerDCut);

    if (dCut < std::numeric_limits<float>::epsilon())
        return STATUS_CODE_FAILURE;

    const uint32_t nPositions(span.count);
    const float rDCutSquared(ctx.invSameLayerCutSq);

    if (nPositions >= 3u)
    {
        const float boxDistSq(ConeClusteringAlgorithm::PointToSpanBoxDistSq(
            ctx.hitPosition.GetX(), ctx.hitPosition.GetY(), ctx.hitPosition.GetZ(), span));
        const float cutoffBound(cutoff * 1.0001f + 1e-4f);
        if ((boxDistSq * rDCutSquared) >= (cutoffBound * cutoffBound))
            return STATUS_CODE_UNCHANGED;
    }

    bool hitFound(false);
    float smallestDistanceSquared(std::numeric_limits<float>::max());

    for (uint32_t k = 0; k < nPositions; ++k)
    {
        const float separationSquared((ctx.hitPosition - layerPositions[k]).GetMagnitudeSquared());
        const float hitDistanceSquared(separationSquared * rDCutSquared);

        if (hitDistanceSquared < smallestDistanceSquared)
        {
            smallestDistanceSquared = hitDistanceSquared;
            hitFound = true;
        }
    }

    if (!hitFound)
        return STATUS_CODE_UNCHANGED;

    distance = std::sqrt(smallestDistanceSquared);
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetConeApproachDistanceToHit(const HitEvalContext &ctx, const LayerSpan &span,
    const CartesianVector *const layerPositions, const CartesianVector &clusterDirection, const float maxRawDistance, float &distance) const
{
    const uint32_t nPositions(span.count);

    if ((nPositions >= 3u) && (ctx.conePadTerm >= 1e-4f))
    {
        const float hx(ctx.hitPosition.GetX());
        const float hy(ctx.hitPosition.GetY());
        const float hz(ctx.hitPosition.GetZ());
        const float boxDistSq(ConeClusteringAlgorithm::PointToSpanBoxDistSq(hx, hy, hz, span));

        if (boxDistSq >= m_coneApproachMaxSeparation2)
        {
            if (boxDistSq > m_coneApproachMaxSeparation2)
                return STATUS_CODE_UNCHANGED;
        }

        const float dxLo(hx - span.maxX), dxHi(hx - span.minX);
        const float dyLo(hy - span.maxY), dyHi(hy - span.minY);
        const float dzLo(hz - span.maxZ), dzHi(hz - span.minZ);
        const float ux(clusterDirection.GetX()), uy(clusterDirection.GetY()), uz(clusterDirection.GetZ());

        const float dAlongLo((ux >= 0.f ? ux * dxLo : ux * dxHi) + (uy >= 0.f ? uy * dyLo : uy * dyHi) + (uz >= 0.f ? uz * dzLo : uz * dzHi));
        const float dAlongHi((ux >= 0.f ? ux * dxHi : ux * dxLo) + (uy >= 0.f ? uy * dyHi : uy * dyLo) + (uz >= 0.f ? uz * dzHi : uz * dzLo));

        if (((dAlongHi + 0.1f) <= m_minClusterDirProjection) || ((dAlongLo - 0.1f) >= m_maxClusterDirProjection))
            return STATUS_CODE_UNCHANGED;

        if (maxRawDistance < (std::numeric_limits<float>::max() * 0.1f))
        {
            const float clampedLo(std::max(m_minClusterDirProjection, dAlongLo - 0.1f));
            const float clampedHi(std::min(m_maxClusterDirProjection, dAlongHi + 0.1f));
            const float maxAbsAlong(std::max(std::fabs(clampedLo), std::fabs(clampedHi)));
            const float spanMaxPerp(maxRawDistance * (maxAbsAlong * ctx.tanConeAngle + ctx.conePadTerm));
            if (boxDistSq > ((maxAbsAlong * maxAbsAlong + spanMaxPerp * spanMaxPerp * 1.0002f) * 1.002f + 0.5f))
                return STATUS_CODE_UNCHANGED;
        }
    }

    bool hitFound(false);
    float smallestDistance(std::numeric_limits<float>::max());
    float currentBound(maxRawDistance);

    for (uint32_t k = 0; k < nPositions; ++k)
    {
        const CartesianVector positionDifference(ctx.hitPosition - layerPositions[k]);

        if (positionDifference.GetMagnitudeSquared() > m_coneApproachMaxSeparation2)
            continue;

        const float dAlong(clusterDirection.GetDotProduct(positionDifference));

        if ((dAlong < m_maxClusterDirProjection) && (dAlong > m_minClusterDirProjection))
        {
            const float dCut((std::fabs(dAlong) * ctx.tanConeAngle) + ctx.conePadTerm);

            if (dCut < std::numeric_limits<float>::epsilon())
                return STATUS_CODE_FAILURE;

            const CartesianVector crossProd(clusterDirection.GetCrossProduct(positionDifference));
            const float dPerp2(crossProd.GetMagnitudeSquared());

            if (currentBound < (std::numeric_limits<float>::max() * 0.1f))
            {
                const float maxPerp(currentBound * dCut);
                if (dPerp2 > (maxPerp * maxPerp * 1.0001f + 1e-6f))
                    continue;
            }

            const float hitDistance(std::sqrt(dPerp2) / dCut);

            if (hitDistance < smallestDistance)
            {
                smallestDistance = hitDistance;
                hitFound = true;
                if (hitDistance < currentBound)
                    currentBound = hitDistance * 1.0001f + 1e-4f;
            }
        }
    }

    if (!hitFound)
        return STATUS_CODE_UNCHANGED;

    distance = smallestDistance;
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetConeApproachDistanceToHit(const HitEvalContext &ctx, const CartesianVector &clusterPosition,
    const CartesianVector &clusterDirection, const float maxRawDistance, float &distance) const
{
    const CartesianVector positionDifference(ctx.hitPosition - clusterPosition);

    if (positionDifference.GetMagnitudeSquared() > m_coneApproachMaxSeparation2)
        return STATUS_CODE_UNCHANGED;

    const float dAlong(clusterDirection.GetDotProduct(positionDifference));

    if ((dAlong < m_maxClusterDirProjection) && (dAlong > m_minClusterDirProjection))
    {
        const float dCut((std::fabs(dAlong) * ctx.tanConeAngle) + ctx.conePadTerm);

        if (dCut < std::numeric_limits<float>::epsilon())
            return STATUS_CODE_FAILURE;

        const CartesianVector crossProd(clusterDirection.GetCrossProduct(positionDifference));
        const float dPerp2(crossProd.GetMagnitudeSquared());

        if (maxRawDistance < (std::numeric_limits<float>::max() * 0.1f))
        {
            const float maxPerp(maxRawDistance * dCut);
            if (dPerp2 > (maxPerp * maxPerp * 1.0001f + 1e-6f))
                return STATUS_CODE_UNCHANGED;
        }

        distance = std::sqrt(dPerp2) / dCut;
        return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_UNCHANGED;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetDistanceToTrackSeed(const ClusterState &state, const HitEvalContext &ctx,
    const unsigned int searchLayer, float &distance) const
{
    if (searchLayer < m_maxLayersToTrackSeed)
        return this->GetDistanceToTrackSeed(state, ctx.hitPosition, ctx.isFine, ctx.cellLengthScale, distance);

    const int searchLayerInt(static_cast<int>(searchLayer));
    const int startLayer(std::max(0, searchLayerInt - static_cast<int>(m_maxLayersToTrackLikeHit)));

    if (state.HasTrackLikeHitInRange(startLayer, searchLayerInt))
        return this->GetDistanceToTrackSeed(state, ctx.hitPosition, ctx.isFine, ctx.cellLengthScale, distance);

    return STATUS_CODE_UNCHANGED;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetDistanceToTrackSeed(const ClusterState &state, const CartesianVector &hitPosition,
    const bool isFine, const float cellLengthScale, float &distance) const
{
    const CartesianVector positionDifference(hitPosition - state.trackSeedPos);
    const float separationSquared(positionDifference.GetMagnitudeSquared());

    if (separationSquared < m_maxTrackSeedSeparation2)
    {
        const float flexibility(1.f + (m_trackPathWidth * std::sqrt(separationSquared / m_maxTrackSeedSeparation2)));

        const float dCut(isFine ?
            flexibility * (m_additionalPadWidthsFine * cellLengthScale) :
            flexibility * (m_additionalPadWidthsCoarse * cellLengthScale));

        if (dCut < std::numeric_limits<float>::epsilon())
            return STATUS_CODE_FAILURE;

        const float dPerp((state.GetInitialDirection().GetCrossProduct(positionDifference)).GetMagnitude());

        distance = dPerp / dCut;
        return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_UNCHANGED;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::RemoveEmptyClusters(const ClusterVector &clusterVector, const ClusterStatePool &clusterStates) const
{
    ClusterList clusterDeletionList;

    for (size_t i = 0, iEnd = clusterVector.size(); i < iEnd; ++i)
    {
        if (0u == clusterStates[i].nCaloHits)
        {
            clusterDeletionList.push_back(clusterVector[i]);
        }
    }

    if (!clusterDeletionList.empty())
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Delete(*this, &clusterDeletionList));
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    // Track seeding parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClusterSeedStrategy", m_clusterSeedStrategy));

    // High level clustering parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldUseOnlyECalHits", m_shouldUseOnlyECalHits));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldUseIsolatedHits", m_shouldUseIsolatedHits));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayersToStepBackFine", m_layersToStepBackFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayersToStepBackCoarse", m_layersToStepBackCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClusterFormationStrategy", m_clusterFormationStrategy));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "GenericDistanceCut", m_genericDistanceCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitTrackCosAngle", m_minHitTrackCosAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitClusterCosAngle", m_minHitClusterCosAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldUseTrackSeed", m_shouldUseTrackSeed));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TrackSeedCutOffLayer", m_trackSeedCutOffLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldFollowInitialDirection", m_shouldFollowInitialDirection));

    // Same layer distance parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "SameLayerPadWidthsFine", m_sameLayerPadWidthsFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "SameLayerPadWidthsCoarse", m_sameLayerPadWidthsCoarse));

    // Cone approach distance parameters
    float coneApproachMaxSeparation = std::sqrt(m_coneApproachMaxSeparation2);
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeApproachMaxSeparation", coneApproachMaxSeparation));
    m_coneApproachMaxSeparation2 = coneApproachMaxSeparation * coneApproachMaxSeparation;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TanConeAngleFine", m_tanConeAngleFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TanConeAngleCoarse", m_tanConeAngleCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "AdditionalPadWidthsFine", m_additionalPadWidthsFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "AdditionalPadWidthsCoarse", m_additionalPadWidthsCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxClusterDirProjection", m_maxClusterDirProjection));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinClusterDirProjection", m_minClusterDirProjection));

    // Track seed distance parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TrackPathWidth", m_trackPathWidth));

    float maxTrackSeedSeparation = std::sqrt(m_maxTrackSeedSeparation2);
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackSeedSeparation", maxTrackSeedSeparation));
    m_maxTrackSeedSeparation2 = maxTrackSeedSeparation * maxTrackSeedSeparation;

    if (m_shouldUseTrackSeed && (m_maxTrackSeedSeparation2 < std::numeric_limits<float>::epsilon()))
        return STATUS_CODE_INVALID_PARAMETER;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayersToTrackSeed", m_maxLayersToTrackSeed));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayersToTrackLikeHit", m_maxLayersToTrackLikeHit));

    // Cluster current direction and mip track parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersSpannedForFit", m_nLayersSpannedForFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersSpannedForApproxFit", m_nLayersSpannedForApproxFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersToFit", m_nLayersToFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersToFitLowMipCut", m_nLayersToFitLowMipCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersToFitLowMipMultiplier", m_nLayersToFitLowMipMultiplier));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitSuccessDotProductCut1", m_fitSuccessDotProductCut1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitSuccessChi2Cut1", m_fitSuccessChi2Cut1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitSuccessDotProductCut2", m_fitSuccessDotProductCut2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitSuccessChi2Cut2", m_fitSuccessChi2Cut2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MipTrackChi2Cut", m_mipTrackChi2Cut));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
