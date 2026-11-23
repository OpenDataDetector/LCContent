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
    dir0(0.f, 0.f, 0.f),
    radius(0.f),
    deltaDirMax(0.f),
    dirNormMax(1.0001f),
    sMinX(0.f),
    sMaxX(0.f),
    sMinY(0.f),
    sMaxY(0.f),
    sMinZ(0.f),
    sMaxZ(0.f),
    innerLayer(pClu->GetInnerPseudoLayer()),
    outerLayer(pClu->GetOuterPseudoLayer()),
    showerStartLayer(0u),
    hitPoolOffset(0u),
    layerOffsetBase(0u),
    hadronicEnergy(pClu->GetHadronicEnergy()),
    trackEnergySum(0.f),
    geomValid(false),
    sweptValid(false),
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

void ProximityBasedMergingAlgorithm::SpatialBitsetIndex::Init(const std::size_t nClusters, const unsigned int genDistLayers)
{
    m_nWords = (nClusters + 63u) >> 6u;
    m_genDistLayers = genDistLayers;
    m_xSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
    m_ySlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
    m_zSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
    m_layerSlabs.assign(static_cast<std::size_t>(N_LAYERS) * m_nWords, 0ULL);
    m_xLo.resize(nClusters);
    m_xHi.resize(nClusters);
    m_yLo.resize(nClusters);
    m_yHi.resize(nClusters);
    m_zLo.resize(nClusters);
    m_zHi.resize(nClusters);
    m_lLo.resize(nClusters);
    m_lHi.resize(nClusters);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ProximityBasedMergingAlgorithm::SpatialBitsetIndex::InsertCluster(const std::size_t idx, const ClusterMergeInfo &info)
{
    const std::size_t w(idx >> 6u);
    const uint64_t bit(1ULL << (idx & 63u));
    const int xLo(SlabXY(info.sMinX)), xHi(SlabXY(info.sMaxX));
    const int yLo(SlabXY(info.sMinY)), yHi(SlabXY(info.sMaxY));
    const int zLo(SlabZ(info.sMinZ)), zHi(SlabZ(info.sMaxZ));
    const int lLo(ClampLayer(static_cast<int>(info.innerLayer) - static_cast<int>(m_genDistLayers)));
    const int lHi(ClampLayer(static_cast<int>(info.outerLayer)));

    m_xLo[idx] = static_cast<uint8_t>(xLo); m_xHi[idx] = static_cast<uint8_t>(xHi);
    m_yLo[idx] = static_cast<uint8_t>(yLo); m_yHi[idx] = static_cast<uint8_t>(yHi);
    m_zLo[idx] = static_cast<uint8_t>(zLo); m_zHi[idx] = static_cast<uint8_t>(zHi);
    m_lLo[idx] = static_cast<uint8_t>(lLo); m_lHi[idx] = static_cast<uint8_t>(lHi);

    for (int s = xLo; s <= xHi; ++s)
        m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    for (int s = yLo; s <= yHi; ++s)
        m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    for (int s = zLo; s <= zHi; ++s)
        m_zSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    for (int s = lLo; s <= lHi; ++s)
        m_layerSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ProximityBasedMergingAlgorithm::SpatialBitsetIndex::RemoveCluster(const std::size_t idx)
{
    const std::size_t w(idx >> 6u);
    const uint64_t mask(~(1ULL << (idx & 63u)));
    const int xLo(m_xLo[idx]), xHi(m_xHi[idx]);
    const int yLo(m_yLo[idx]), yHi(m_yHi[idx]);
    const int zLo(m_zLo[idx]), zHi(m_zHi[idx]);
    const int lLo(m_lLo[idx]), lHi(m_lHi[idx]);

    for (int s = xLo; s <= xHi; ++s)
        m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] &= mask;
    for (int s = yLo; s <= yHi; ++s)
        m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] &= mask;
    for (int s = zLo; s <= zHi; ++s)
        m_zSlabs[static_cast<std::size_t>(s) * m_nWords + w] &= mask;
    for (int s = lLo; s <= lHi; ++s)
        m_layerSlabs[static_cast<std::size_t>(s) * m_nWords + w] &= mask;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ProximityBasedMergingAlgorithm::SpatialBitsetIndex::ExpandCluster(const std::size_t idx, const ClusterMergeInfo &info)
{
    const std::size_t w(idx >> 6u);
    const uint64_t bit(1ULL << (idx & 63u));

    const int newXLo(std::min<int>(m_xLo[idx], SlabXY(info.sMinX)));
    const int newXHi(std::max<int>(m_xHi[idx], SlabXY(info.sMaxX)));
    for (int s = newXLo; s < static_cast<int>(m_xLo[idx]); ++s)
        m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    for (int s = static_cast<int>(m_xHi[idx]) + 1; s <= newXHi; ++s)
        m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    m_xLo[idx] = static_cast<uint8_t>(newXLo);
    m_xHi[idx] = static_cast<uint8_t>(newXHi);

    const int newYLo(std::min<int>(m_yLo[idx], SlabXY(info.sMinY)));
    const int newYHi(std::max<int>(m_yHi[idx], SlabXY(info.sMaxY)));
    for (int s = newYLo; s < static_cast<int>(m_yLo[idx]); ++s)
        m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    for (int s = static_cast<int>(m_yHi[idx]) + 1; s <= newYHi; ++s)
        m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    m_yLo[idx] = static_cast<uint8_t>(newYLo);
    m_yHi[idx] = static_cast<uint8_t>(newYHi);

    const int newZLo(std::min<int>(m_zLo[idx], SlabZ(info.sMinZ)));
    const int newZHi(std::max<int>(m_zHi[idx], SlabZ(info.sMaxZ)));
    for (int s = newZLo; s < static_cast<int>(m_zLo[idx]); ++s)
        m_zSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    for (int s = static_cast<int>(m_zHi[idx]) + 1; s <= newZHi; ++s)
        m_zSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    m_zLo[idx] = static_cast<uint8_t>(newZLo);
    m_zHi[idx] = static_cast<uint8_t>(newZHi);

    const int newLLo(std::min<int>(m_lLo[idx], ClampLayer(static_cast<int>(info.innerLayer) - static_cast<int>(m_genDistLayers))));
    const int newLHi(std::max<int>(m_lHi[idx], ClampLayer(static_cast<int>(info.outerLayer))));
    for (int s = newLLo; s < static_cast<int>(m_lLo[idx]); ++s)
        m_layerSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    for (int s = static_cast<int>(m_lHi[idx]) + 1; s <= newLHi; ++s)
        m_layerSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    m_lLo[idx] = static_cast<uint8_t>(newLLo);
    m_lHi[idx] = static_cast<uint8_t>(newLHi);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ProximityBasedMergingAlgorithm::EnsureParentGeom(ClusterMergeInfo &pInfo)
{
    if (pInfo.geomValid)
        return;

    pInfo.geomValid = true;
    const Cluster *const pCluster(pInfo.pCluster);
    const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());

    const uint32_t hitStart(static_cast<uint32_t>(m_parentHitPool.size()));
    pInfo.hitPoolOffset = hitStart;

    const unsigned int innerL(pInfo.innerLayer);
    const unsigned int outerL(pInfo.outerLayer);
    const unsigned int nLayerSlots((outerL >= innerL) ? (outerL - innerL + 2u) : 1u);
    const uint32_t offsetBase(static_cast<uint32_t>(m_parentLayerOffsetsPool.size()));
    pInfo.layerOffsetBase = offsetBase;
    m_parentLayerOffsetsPool.resize(offsetBase + nLayerSlots, 0u);

    float sumX(0.f), sumY(0.f), sumZ(0.f);
    float sMinX(std::numeric_limits<float>::max()), sMinY(sMinX), sMinZ(sMinX);
    float sMaxX(-sMinX), sMaxY(-sMinX), sMaxZ(-sMinX);
    CartesianVector refDir(0.f, 0.f, 0.f);
    bool hasRefDir(false);
    float maxDeltaDirSq(0.f);
    float maxDirNormSq(0.f);
    unsigned int filledSlot(0u);

    const float parCut(m_maxParallelDistance);
    const float perpCut(m_maxGenericDistance);

    for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
    {
        const unsigned int layer(iter->first);
        if ((layer >= innerL) && (layer <= outerL))
        {
            const unsigned int slot(layer - innerL);
            while (filledSlot <= slot)
                m_parentLayerOffsetsPool[offsetBase + filledSlot++] = static_cast<uint32_t>(m_parentHitPool.size()) - hitStart;

            for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
            {
                const CaloHit *const pCaloHit(*hitIter);
                const CartesianVector &pos(pCaloHit->GetPositionVector());
                const CartesianVector &dir(pCaloHit->GetExpectedDirection());
                m_parentHitPool.push_back(ParentHit{pos, dir});

                const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
                const float ux(dir.GetX()), uy(dir.GetY()), uz(dir.GetZ());

                sumX += px;
                sumY += py;
                sumZ += pz;

                const float dNormSq(ux * ux + uy * uy + uz * uz);
                if (dNormSq > maxDirNormSq)
                    maxDirNormSq = dNormSq;

                if (dNormSq > 1.e-12f)
                {
                    const float invNorm(1.f / std::sqrt(dNormSq));
                    const float parLim(parCut * invNorm);
                    const float perpLim(perpCut * invNorm);
                    const float uux(std::fabs(ux) * invNorm);
                    const float uuy(std::fabs(uy) * invNorm);
                    const float uuz(std::fabs(uz) * invNorm);
                    const float rx(parLim * uux + perpLim * std::sqrt(std::max(0.f, 1.f - uux * uux)) + 1.f);
                    const float ry(parLim * uuy + perpLim * std::sqrt(std::max(0.f, 1.f - uuy * uuy)) + 1.f);
                    const float rz(parLim * uuz + perpLim * std::sqrt(std::max(0.f, 1.f - uuz * uuz)) + 1.f);

                    if ((px - rx) < sMinX) sMinX = px - rx;
                    if ((px + rx) > sMaxX) sMaxX = px + rx;
                    if ((py - ry) < sMinY) sMinY = py - ry;
                    if ((py + ry) > sMaxY) sMaxY = py + ry;
                    if ((pz - rz) < sMinZ) sMinZ = pz - rz;
                    if ((pz + rz) > sMaxZ) sMaxZ = pz + rz;
                }
                else
                {
                    sMinX = -1.e6f; sMaxX = 1.e6f;
                    sMinY = -1.e6f; sMaxY = 1.e6f;
                    sMinZ = -1.e6f; sMaxZ = 1.e6f;
                }

                if (!hasRefDir)
                {
                    refDir = dir;
                    hasRefDir = true;
                }
                else
                {
                    const float ddSq((dir - refDir).GetMagnitudeSquared());
                    if (ddSq > maxDeltaDirSq)
                        maxDeltaDirSq = ddSq;
                }
            }
        }
    }

    const uint32_t nHits(static_cast<uint32_t>(m_parentHitPool.size()) - hitStart);
    while (filledSlot < nLayerSlots)
        m_parentLayerOffsetsPool[offsetBase + filledSlot++] = nHits;

    pInfo.dir0 = refDir;
    pInfo.deltaDirMax = std::sqrt(maxDeltaDirSq) * 1.0001f + 1e-5f;
    pInfo.dirNormMax = std::sqrt(maxDirNormSq) * 1.0001f + 1e-5f;

    if (0u == nHits)
    {
        pInfo.radius = 0.f;
        pInfo.centre = pCluster->GetCentroid(innerL);
        pInfo.sMinX = -1.e6f; pInfo.sMaxX = 1.e6f;
        pInfo.sMinY = -1.e6f; pInfo.sMaxY = 1.e6f;
        pInfo.sMinZ = -1.e6f; pInfo.sMaxZ = 1.e6f;
        pInfo.sweptValid = true;
        pInfo.sphereValid = true;
        return;
    }

    pInfo.sMinX = sMinX; pInfo.sMaxX = sMaxX;
    pInfo.sMinY = sMinY; pInfo.sMaxY = sMaxY;
    pInfo.sMinZ = sMinZ; pInfo.sMaxZ = sMaxZ;
    pInfo.sweptValid = true;

    const CartesianVector centre(sumX / nHits, sumY / nHits, sumZ / nHits);
    float maxDistanceSquared(0.f);
    const ParentHit *const hits(m_parentHitPool.data() + hitStart);
    for (uint32_t hi = 0u; hi < nHits; ++hi)
    {
        const float d2(centre.GetDistanceSquared(hits[hi].pos));
        if (d2 > maxDistanceSquared)
            maxDistanceSquared = d2;
    }

    pInfo.centre = centre;
    pInfo.radius = std::sqrt(maxDistanceSquared);
    pInfo.sphereValid = true;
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

    m_clusterVector.clear();
    m_clusterVector.reserve(pClusterList->size());
    bool hasMergeableTrackless(false);
    bool hasMergeableAboveMinInner(false);
    size_t totalMergeableHits(0u);
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster(*iter);
        if (ClusterHelper::CanMergeCluster(this->GetPandora(), pCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
        {
            m_clusterVector.push_back(pCluster);
            totalMergeableHits += pCluster->GetNCaloHits();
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

    m_parentHitPool.clear();
    m_parentHitPool.reserve(totalMergeableHits + (totalMergeableHits >> 1u));
    m_parentLayerOffsetsPool.clear();
    m_infos.clear();
    m_infos.reserve(nClusters);
    m_parentFilters.resize(nClusters);

    bool anySigmaUnsafe(false);
    for (size_t k = 0; k < nClusters; ++k)
    {
        m_infos.emplace_back(m_clusterVector[k]);
        const ClusterMergeInfo &ci(m_infos[k]);
        uint8_t sigmaSafe(1u);
        if (ci.trackEnergySum > 0.f)
        {
            const float sigmaE(hadronicEnergyResolution * ci.trackEnergySum / std::sqrt(ci.trackEnergySum));
            if (sigmaE < std::numeric_limits<float>::epsilon())
            {
                sigmaSafe = 0u;
                anySigmaUnsafe = true;
            }
        }
        m_parentFilters[k] = ParentLayerFilter{ci.innerLayer, ci.outerLayer, 0u, 1u, 0u, sigmaSafe};
    }

    const bool useSpatialIndex((nClusters >= 64u) && !anySigmaUnsafe);
    if (useSpatialIndex)
    {
        m_spatialIndex.Init(nClusters, m_nGenericDistanceLayers);
        for (size_t k = 0; k < nClusters; ++k)
        {
            this->EnsureParentGeom(m_infos[k]);
            m_spatialIndex.InsertCluster(k, m_infos[k]);
        }
    }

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

        bool headBuilt(false);
        CartesianVector headCentre(0.f, 0.f, 0.f);
        float headRadius(0.f);
        float dHeadMinX(0.f), dHeadMaxX(0.f), dHeadMinY(0.f), dHeadMaxY(0.f), dHeadMinZ(0.f), dHeadMaxZ(0.f);

        auto buildDaughterHead = [&]() -> bool
        {
            headBuilt = true;
            m_daughterHeadPositions.clear();
            m_daughterHeadPositions.reserve(pDaughterCluster->GetNCaloHits());
            m_daughterSlotOffsets.resize(nExamSlots + 1u);

            float headSumX(0.f), headSumY(0.f), headSumZ(0.f);
            float hMinX(std::numeric_limits<float>::max()), hMinY(hMinX), hMinZ(hMinX);
            float hMaxX(-hMinX), hMaxY(-hMinX), hMaxZ(-hMinX);
            unsigned int filledSlot(0u);

            if (dInfo.geomValid)
            {
                const ParentHit *const dHits(m_parentHitPool.data() + dInfo.hitPoolOffset);
                const uint32_t *const dOffsets(m_parentLayerOffsetsPool.data() + dInfo.layerOffsetBase);
                const unsigned int lBegin(std::max(minExamLayer, daughterInnerLayer));
                const unsigned int lEnd(std::min(maxExamLayer, daughterOuterLayer));
                for (unsigned int layerD = lBegin; layerD <= lEnd; ++layerD)
                {
                    const uint32_t hb(dOffsets[layerD - daughterInnerLayer]);
                    const uint32_t he(dOffsets[layerD - daughterInnerLayer + 1u]);
                    if (hb == he)
                        continue;

                    const unsigned int slot(layerD - minExamLayer);
                    while (filledSlot <= slot)
                        m_daughterSlotOffsets[filledSlot++] = static_cast<uint32_t>(m_daughterHeadPositions.size());

                    for (uint32_t hi = hb; hi < he; ++hi)
                    {
                        const CartesianVector &pos(dHits[hi].pos);
                        m_daughterHeadPositions.push_back(pos);
                        const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
                        headSumX += px; headSumY += py; headSumZ += pz;
                        if (px < hMinX) hMinX = px;
                        if (px > hMaxX) hMaxX = px;
                        if (py < hMinY) hMinY = py;
                        if (py > hMaxY) hMaxY = py;
                        if (pz < hMinZ) hMinZ = pz;
                        if (pz > hMaxZ) hMaxZ = pz;
                    }
                }
            }
            else
            {
                const OrderedCaloHitList &ohlD(pDaughterCluster->GetOrderedCaloHitList());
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
                            const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
                            headSumX += px; headSumY += py; headSumZ += pz;
                            if (px < hMinX) hMinX = px;
                            if (px > hMaxX) hMaxX = px;
                            if (py < hMinY) hMinY = py;
                            if (py > hMaxY) hMaxY = py;
                            if (pz < hMinZ) hMinZ = pz;
                            if (pz > hMaxZ) hMaxZ = pz;
                        }
                    }
                }
            }

            while (filledSlot <= nExamSlots)
                m_daughterSlotOffsets[filledSlot++] = static_cast<uint32_t>(m_daughterHeadPositions.size());

            const unsigned int nHeadHits(static_cast<unsigned int>(m_daughterHeadPositions.size()));
            if (0u == nHeadHits)
                return false;

            dHeadMinX = hMinX; dHeadMaxX = hMaxX;
            dHeadMinY = hMinY; dHeadMaxY = hMaxY;
            dHeadMinZ = hMinZ; dHeadMaxZ = hMaxZ;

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
            return true;
        };

        int bestParentIdx(-1);
        float bestParentHadronicEnergy(0.f);
        float minGenericDistance(m_maxGenericDistance);

        auto evalCandidateParent = [&](const size_t j) -> StatusCode
        {
            const ParentLayerFilter &pf(m_parentFilters[j]);
            if ((0u == pf.active) || (i == static_cast<int>(j)))
                return STATUS_CODE_SUCCESS;

            const unsigned int parentInnerLayer(pf.innerLayer);
            const unsigned int parentOuterLayer(pf.outerLayer);

            if ((parentOuterLayer < startLayer) || (parentInnerLayer > endLayer))
                return STATUS_CODE_SUCCESS;

            if ((daughterInnerLayer < m_minClusterInnerLayer) && (parentInnerLayer < m_minClusterInnerLayer))
                return STATUS_CODE_SUCCESS;

            const int layerSpan1(static_cast<int>(parentOuterLayer) - static_cast<int>(daughterInnerLayer));
            const int layerSpan2(static_cast<int>(daughterOuterLayer) - static_cast<int>(parentInnerLayer));
            if (std::min(layerSpan1, layerSpan2) < m_minLayerSpan)
                return STATUS_CODE_SUCCESS;

            if ((0u != pf.sigmaSafe) && (0u != pf.showerStartValid) &&
                ((static_cast<int>(daughterInnerLayer) - static_cast<int>(pf.showerStartLayer)) < m_minShowerLayerSpan))
            {
                return STATUS_CODE_SUCCESS;
            }

            ClusterMergeInfo &pInfo(m_infos[j]);
            if (useSpatialIndex && headBuilt)
            {
                if ((dHeadMaxX < pInfo.sMinX) || (dHeadMinX > pInfo.sMaxX) ||
                    (dHeadMaxY < pInfo.sMinY) || (dHeadMinY > pInfo.sMaxY) ||
                    (dHeadMaxZ < pInfo.sMinZ) || (dHeadMinZ > pInfo.sMaxZ))
                {
                    return STATUS_CODE_SUCCESS;
                }
            }

            const Cluster *const pParentCluster(pInfo.pCluster);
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
                    return STATUS_CODE_SUCCESS;
            }

            if (!pInfo.showerStartValid)
            {
                pInfo.showerStartLayer = pParentCluster->GetShowerStartLayer(this->GetPandora());
                pInfo.showerStartValid = true;
                m_parentFilters[j].showerStartLayer = pInfo.showerStartLayer;
                m_parentFilters[j].showerStartValid = 1u;
            }

            if ((static_cast<int>(daughterInnerLayer) - static_cast<int>(pInfo.showerStartLayer)) < m_minShowerLayerSpan)
                return STATUS_CODE_SUCCESS;

            if (!headBuilt && !buildDaughterHead())
                return STATUS_CODE_NOT_FOUND;

            this->EnsureParentGeom(pInfo);

            if ((dHeadMaxX < pInfo.sMinX) || (dHeadMinX > pInfo.sMaxX) ||
                (dHeadMaxY < pInfo.sMinY) || (dHeadMinY > pInfo.sMaxY) ||
                (dHeadMaxZ < pInfo.sMinZ) || (dHeadMinZ > pInfo.sMaxZ))
            {
                return STATUS_CODE_SUCCESS;
            }

            const CartesianVector dCentre(pInfo.centre - headCentre);
            const float centreDistSq(dCentre.GetMagnitudeSquared());
            const float maxAllowedCentreDist(maxBoundingSeparation + headRadius + pInfo.radius + 1e-2f);
            if (centreDistSq > (maxAllowedCentreDist * maxAllowedCentreDist))
                return STATUS_CODE_SUCCESS;

            const float centreDist(std::sqrt(centreDistSq));
            const float dirSlack((pInfo.deltaDirMax * centreDist + pInfo.dirNormMax * (pInfo.radius + headRadius)) * 1.0002f + 1e-2f);
            if (std::fabs(pInfo.dir0.GetDotProduct(dCentre)) > (m_maxParallelDistance + dirSlack))
                return STATUS_CODE_SUCCESS;

            const float perpAllow(minGenericDistance + dirSlack);
            if (pInfo.dir0.GetCrossProduct(dCentre).GetMagnitudeSquared() > (perpAllow * perpAllow))
                return STATUS_CODE_SUCCESS;

            float genericDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != this->GetGenericDistanceBetweenClusters(pInfo, headCentre, headRadius, minExamLayer, maxExamLayer,
                m_daughterHeadPositions.data(), m_daughterSlotOffsets.data(), startLayer, endLayer, minGenericDistance, genericDistance))
            {
                return STATUS_CODE_SUCCESS;
            }

            if ((genericDistance < minGenericDistance) ||
                ((genericDistance == minGenericDistance) && (parentHadronicEnergy > bestParentHadronicEnergy)))
            {
                minGenericDistance = genericDistance;
                bestParentIdx = static_cast<int>(j);
                bestParentHadronicEnergy = parentHadronicEnergy;
            }

            return STATUS_CODE_SUCCESS;
        };

        if (useSpatialIndex)
        {
            if (!buildDaughterHead())
                continue;

            const std::size_t nWords(m_spatialIndex.m_nWords);
            const int lSlot(SpatialBitsetIndex::ClampLayer(static_cast<int>(startLayer)));
            const int xLo(SpatialBitsetIndex::SlabXY(dHeadMinX)), xHi(SpatialBitsetIndex::SlabXY(dHeadMaxX));
            const int yLo(SpatialBitsetIndex::SlabXY(dHeadMinY)), yHi(SpatialBitsetIndex::SlabXY(dHeadMaxY));
            const int zLo(SpatialBitsetIndex::SlabZ(dHeadMinZ)), zHi(SpatialBitsetIndex::SlabZ(dHeadMaxZ));

            const uint64_t *const lRow(&m_spatialIndex.m_layerSlabs[static_cast<std::size_t>(lSlot) * nWords]);
            const uint64_t *const xSlabs(m_spatialIndex.m_xSlabs.data());
            const uint64_t *const ySlabs(m_spatialIndex.m_ySlabs.data());
            const uint64_t *const zSlabs(m_spatialIndex.m_zSlabs.data());

            for (std::size_t w = 0u; w < nWords; ++w)
            {
                uint64_t m(lRow[w]);
                if (0ULL == m)
                    continue;

                uint64_t mx(xSlabs[static_cast<std::size_t>(xLo) * nWords + w]);
                for (int s = xLo + 1; s <= xHi; ++s)
                    mx |= xSlabs[static_cast<std::size_t>(s) * nWords + w];
                m &= mx;
                if (0ULL == m)
                    continue;

                uint64_t my(ySlabs[static_cast<std::size_t>(yLo) * nWords + w]);
                for (int s = yLo + 1; s <= yHi; ++s)
                    my |= ySlabs[static_cast<std::size_t>(s) * nWords + w];
                m &= my;
                if (0ULL == m)
                    continue;

                uint64_t mz(zSlabs[static_cast<std::size_t>(zLo) * nWords + w]);
                for (int s = zLo + 1; s <= zHi; ++s)
                    mz |= zSlabs[static_cast<std::size_t>(s) * nWords + w];
                m &= mz;

                while (0ULL != m)
                {
                    const int bit(__builtin_ctzll(m));
                    m &= (m - 1ULL);
                    const std::size_t j((w << 6u) + static_cast<std::size_t>(bit));
                    const StatusCode sc(evalCandidateParent(j));
                    if (STATUS_CODE_FAILURE == sc)
                        return STATUS_CODE_FAILURE;
                }
            }
        }
        else
        {
            for (size_t j = 0; j < nClusters; ++j)
            {
                const StatusCode sc(evalCandidateParent(j));
                if (STATUS_CODE_FAILURE == sc)
                    return STATUS_CODE_FAILURE;
                if (STATUS_CODE_NOT_FOUND == sc)
                    break;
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
            const float mergedSMinX(std::min(bestPInfo.sMinX, dInfo.sMinX));
            const float mergedSMaxX(std::max(bestPInfo.sMaxX, dInfo.sMaxX));
            const float mergedSMinY(std::min(bestPInfo.sMinY, dInfo.sMinY));
            const float mergedSMaxY(std::max(bestPInfo.sMaxY, dInfo.sMaxY));
            const float mergedSMinZ(std::min(bestPInfo.sMinZ, dInfo.sMinZ));
            const float mergedSMaxZ(std::max(bestPInfo.sMaxZ, dInfo.sMaxZ));
            const bool hadBothSwept(bestPInfo.sweptValid && dInfo.sweptValid);

            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            dInfo.pCluster = NULL;
            m_parentFilters[static_cast<size_t>(i)].active = 0u;
            if (useSpatialIndex)
                m_spatialIndex.RemoveCluster(static_cast<size_t>(i));

            bestPInfo = ClusterMergeInfo(pBestParentCluster);
            bestPInfo.canMerge = ClusterHelper::CanMergeCluster(this->GetPandora(), pBestParentCluster, m_canMergeMinMipFraction, m_canMergeMaxRms);
            if (hadBothSwept)
            {
                bestPInfo.sMinX = mergedSMinX; bestPInfo.sMaxX = mergedSMaxX;
                bestPInfo.sMinY = mergedSMinY; bestPInfo.sMaxY = mergedSMaxY;
                bestPInfo.sMinZ = mergedSMinZ; bestPInfo.sMaxZ = mergedSMaxZ;
                bestPInfo.sweptValid = true;
            }

            uint8_t sigmaSafe(1u);
            if (bestPInfo.trackEnergySum > 0.f)
            {
                const float sigmaE(hadronicEnergyResolution * bestPInfo.trackEnergySum / std::sqrt(bestPInfo.trackEnergySum));
                if (sigmaE < std::numeric_limits<float>::epsilon())
                    sigmaSafe = 0u;
            }
            m_parentFilters[static_cast<size_t>(bestParentIdx)] = ParentLayerFilter{
                bestPInfo.innerLayer, bestPInfo.outerLayer, 0u,
                static_cast<uint8_t>(bestPInfo.canMerge ? 1u : 0u), 0u, sigmaSafe};

            if (useSpatialIndex)
            {
                if (!bestPInfo.canMerge)
                {
                    m_spatialIndex.RemoveCluster(static_cast<size_t>(bestParentIdx));
                }
                else
                {
                    if (!bestPInfo.sweptValid)
                        this->EnsureParentGeom(bestPInfo);
                    m_spatialIndex.ExpandCluster(static_cast<size_t>(bestParentIdx), bestPInfo);
                }
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ProximityBasedMergingAlgorithm::GetGenericDistanceBetweenClusters(const ClusterMergeInfo &pInfo,
    const CartesianVector &headCentre, const float headRadius,
    const unsigned int minExamLayer, const unsigned int maxExamLayer,
    const CartesianVector *const daughterHeadPositions, const uint32_t *const daughterSlotOffsets,
    const unsigned int startLayer, const unsigned int endLayer, const float maxGenericDistCutoff, float &distance) const
{
    const unsigned int parentInner(pInfo.innerLayer);
    const unsigned int parentOuter(pInfo.outerLayer);
    const unsigned int actualStart(std::max(startLayer, parentInner));
    const unsigned int actualEnd(std::min(endLayer, parentOuter));
    if (actualStart > actualEnd)
        return STATUS_CODE_NOT_FOUND;

    bool distanceFound(false);
    float minDistance(std::numeric_limits<float>::max());
    float activePerpCap(maxGenericDistCutoff);
    const float initBound(maxGenericDistCutoff * 1.0001f + 1e-3f);
    float minDistanceSqBound(initBound * initBound);
    const float headRadiusScaled(headRadius * 1.0001f + 1e-2f);
    const float maxHeadParallel(m_maxParallelDistance + headRadiusScaled);

    const ParentHit *const pHits(m_parentHitPool.data() + pInfo.hitPoolOffset);
    const uint32_t *const pLayerOffsets(m_parentLayerOffsetsPool.data() + pInfo.layerOffsetBase);

    for (unsigned int iLayer = actualStart; iLayer <= actualEnd; ++iLayer)
    {
        const uint32_t pBegin(pLayerOffsets[iLayer - parentInner]);
        const uint32_t pEnd(pLayerOffsets[iLayer - parentInner + 1u]);
        if (pBegin == pEnd)
            continue;

        const unsigned int firstExaminationLayer((iLayer > m_nAdjacentLayersToExamine) ? (iLayer - m_nAdjacentLayersToExamine) : 0u);
        const unsigned int lastExaminationLayer(std::min(maxExamLayer, iLayer + m_nAdjacentLayersToExamine));
        const uint32_t dBegin(daughterSlotOffsets[firstExaminationLayer - minExamLayer]);
        const uint32_t dEnd(daughterSlotOffsets[lastExaminationLayer - minExamLayer + 1u]);

        if (dBegin == dEnd)
            continue;

        for (uint32_t pi = pBegin; pi < pEnd; ++pi)
        {
            const CartesianVector &positionP(pHits[pi].pos);
            const CartesianVector &directionP(pHits[pi].dir);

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

bool ProximityBasedMergingAlgorithm::HasSufficientCloseHits(const Cluster *const pDaughterCluster, const Cluster *const pParentCluster) const
{
    if (pDaughterCluster == pParentCluster)
        return ((1.f - m_minCloseHitFraction) > std::numeric_limits<float>::epsilon());

    const unsigned int nTotalDaughterHits(pDaughterCluster->GetNCaloHits());
    if (0u == nTotalDaughterHits)
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    if (m_minCloseHitFraction < -std::numeric_limits<float>::epsilon())
        return true;

    if ((0u == pParentCluster->GetNCaloHits()) || !(m_closeHitThreshold > 0.f))
        return ((0.f - m_minCloseHitFraction) > std::numeric_limits<float>::epsilon());

    m_daughterScratchPos.clear();
    m_daughterScratchPos.reserve(nTotalDaughterHits);

    float dMinX(std::numeric_limits<float>::max()), dMinY(dMinX), dMinZ(dMinX);
    float dMaxX(-dMinX), dMaxY(-dMinX), dMaxZ(-dMinX);

    const OrderedCaloHitList &ohlD(pDaughterCluster->GetOrderedCaloHitList());
    for (OrderedCaloHitList::const_iterator lIter = ohlD.begin(), lIterEnd = ohlD.end(); lIter != lIterEnd; ++lIter)
    {
        for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
        {
            const CartesianVector &pos((*hIter)->GetPositionVector());
            m_daughterScratchPos.push_back(pos);
            const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
            if (px < dMinX) dMinX = px;
            if (px > dMaxX) dMaxX = px;
            if (py < dMinY) dMinY = py;
            if (py > dMaxY) dMaxY = py;
            if (pz < dMinZ) dMinZ = pz;
            if (pz > dMaxZ) dMaxZ = pz;
        }
    }

    const size_t nD(m_daughterScratchPos.size());
    if (0u == nD)
        return ((0.f - m_minCloseHitFraction) > std::numeric_limits<float>::epsilon());

    const float pad(m_closeHitThreshold * 1.0002f + 1e-2f);
    dMinX -= pad; dMaxX += pad;
    dMinY -= pad; dMaxY += pad;
    dMinZ -= pad; dMaxZ += pad;

    m_parentCloseScratchPos.clear();
    const OrderedCaloHitList &ohlP(pParentCluster->GetOrderedCaloHitList());
    for (OrderedCaloHitList::const_iterator lIter = ohlP.begin(), lIterEnd = ohlP.end(); lIter != lIterEnd; ++lIter)
    {
        for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
        {
            const CartesianVector &pos((*hIter)->GetPositionVector());
            if ((pos.GetX() >= dMinX) && (pos.GetX() <= dMaxX) &&
                (pos.GetY() >= dMinY) && (pos.GetY() <= dMaxY) &&
                (pos.GetZ() >= dMinZ) && (pos.GetZ() <= dMaxZ))
            {
                m_parentCloseScratchPos.push_back(pos);
            }
        }
    }

    const size_t nP(m_parentCloseScratchPos.size());
    if (0u == nP)
        return ((0.f - m_minCloseHitFraction) > std::numeric_limits<float>::epsilon());

    const float distThresh2(m_closeHitThreshold * m_closeHitThreshold);
    const float invDenom(1.f / static_cast<float>(nTotalDaughterHits));
    const float eps(std::numeric_limits<float>::epsilon());
    const CartesianVector *const dPtr(m_daughterScratchPos.data());
    const CartesianVector *const pPtr(m_parentCloseScratchPos.data());

    unsigned int nCloseHits(0u);
    for (size_t di = 0u; di < nD; ++di)
    {
        const unsigned int maxPossibleClose(nCloseHits + static_cast<unsigned int>(nD - di));
        if (((static_cast<float>(maxPossibleClose) * invDenom) - m_minCloseHitFraction) <= eps)
            return false;

        const CartesianVector &dPos(dPtr[di]);
        for (size_t pi = 0u; pi < nP; ++pi)
        {
            if ((dPos - pPtr[pi]).GetMagnitudeSquared() < distThresh2)
            {
                ++nCloseHits;
                if (((static_cast<float>(nCloseHits) * invDenom) - m_minCloseHitFraction) > eps)
                    return true;
                break;
            }
        }
    }

    return (((static_cast<float>(nCloseHits) * invDenom) - m_minCloseHitFraction) > eps);
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ProximityBasedMergingAlgorithm::IsClusterFragment(const Cluster *const pParentCluster, const Cluster *const pDaughterCluster) const
{
    if (this->HasSufficientCloseHits(pDaughterCluster, pParentCluster))
        return true;

    float contactFraction(0.);
    unsigned int nContactLayers(0);

    StatusCode statusCode = FragmentRemovalHelper::GetClusterContactDetails(pDaughterCluster, pParentCluster, m_clusterContactThreshold,
        nContactLayers, contactFraction);

    if ((STATUS_CODE_SUCCESS == statusCode) && ((contactFraction - m_minContactFraction) > std::numeric_limits<float>::epsilon()))
        return true;

    const unsigned int daughterInnerLayer(pDaughterCluster->GetInnerPseudoLayer());
    const float daughterZCoordinate(pDaughterCluster->GetCentroid(daughterInnerLayer).GetZ());
    const TrackList &parentTrackList(pParentCluster->GetAssociatedTrackList());
    const float bField(PandoraContentApi::GetPlugins(*this)->GetBFieldPlugin()->GetBField(CartesianVector(0.f, 0.f, 0.f)));

    for (TrackList::const_iterator trackIter = parentTrackList.begin(), trackIterEnd = parentTrackList.end(); trackIter != trackIterEnd; ++trackIter)
    {
        const Track *const pTrack(*trackIter);
        const Helix helix(pTrack->GetTrackStateAtCalorimeter().GetPosition(), pTrack->GetTrackStateAtCalorimeter().GetMomentum(), pTrack->GetCharge(), bField);

        const CartesianVector &momentum(helix.GetMomentum());
        const float deltaZ(std::fabs(helix.GetReferencePoint().GetZ() - daughterZCoordinate));

        if ((std::fabs(momentum.GetZ()) < std::numeric_limits<float>::epsilon()) || ((momentum.GetMagnitude() / momentum.GetZ()) * deltaZ > m_maxHelixPathlengthToDaughter))
            continue;

        float closestDistanceToHit(std::numeric_limits<float>::max()), meanDistanceToHits(std::numeric_limits<float>::max());

        if (STATUS_CODE_SUCCESS != FragmentRemovalHelper::GetClusterHelixDistance(pDaughterCluster, helix, daughterInnerLayer,
            daughterInnerLayer + m_helixDistanceNLayers, m_helixDistanceMaxOccupiedLayers, closestDistanceToHit, meanDistanceToHits))
        {
            continue;
        }

        if (meanDistanceToHits < m_maxClusterHelixDistance)
            return true;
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
