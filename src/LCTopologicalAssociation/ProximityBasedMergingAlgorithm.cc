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
    minDirNormSq(1.f),
    nMinX(2.f),
    nMaxX(-2.f),
    nMinY(2.f),
    nMaxY(-2.f),
    nMinZ(2.f),
    nMaxZ(-2.f),
    maxRho(0.f),
    minHitR(std::numeric_limits<float>::max()),
    minMarginR(-1.f),
    uMinX(-2.f),
    uMaxX(2.f),
    uMinY(-2.f),
    uMaxY(2.f),
    uMinZ(-2.f),
    uMaxZ(2.f),
    innerLayer(pClu->GetInnerPseudoLayer()),
    outerLayer(pClu->GetOuterPseudoLayer()),
    showerStartLayer(0u),
    hitPoolOffset(0u),
    layerOffsetBase(0u),
    layerBoxBase(0u),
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
    const int xLo(SlabUnit(info.uMinX)), xHi(SlabUnit(info.uMaxX));
    const int yLo(SlabUnit(info.uMinY)), yHi(SlabUnit(info.uMaxY));
    const int zLo(SlabUnit(info.uMinZ)), zHi(SlabUnit(info.uMaxZ));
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

    const int newXLo(std::min<int>(m_xLo[idx], SlabUnit(info.uMinX)));
    const int newXHi(std::max<int>(m_xHi[idx], SlabUnit(info.uMaxX)));
    for (int s = newXLo; s < static_cast<int>(m_xLo[idx]); ++s)
        m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    for (int s = static_cast<int>(m_xHi[idx]) + 1; s <= newXHi; ++s)
        m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    m_xLo[idx] = static_cast<uint8_t>(newXLo);
    m_xHi[idx] = static_cast<uint8_t>(newXHi);

    const int newYLo(std::min<int>(m_yLo[idx], SlabUnit(info.uMinY)));
    const int newYHi(std::max<int>(m_yHi[idx], SlabUnit(info.uMaxY)));
    for (int s = newYLo; s < static_cast<int>(m_yLo[idx]); ++s)
        m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    for (int s = static_cast<int>(m_yHi[idx]) + 1; s <= newYHi; ++s)
        m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
    m_yLo[idx] = static_cast<uint8_t>(newYLo);
    m_yHi[idx] = static_cast<uint8_t>(newYHi);

    const int newZLo(std::min<int>(m_zLo[idx], SlabUnit(info.uMinZ)));
    const int newZHi(std::max<int>(m_zHi[idx], SlabUnit(info.uMaxZ)));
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

void ProximityBasedMergingAlgorithm::EnsureParentGeom(ClusterMergeInfo &pInfo, const bool computeUnitBounds)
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
    const unsigned int nLayerBoxes((outerL >= innerL) ? (outerL - innerL + 1u) : 1u);

    const uint32_t offsetBase(static_cast<uint32_t>(m_parentLayerOffsetsPool.size()));
    pInfo.layerOffsetBase = offsetBase;
    m_parentLayerOffsetsPool.resize(offsetBase + nLayerSlots, 0u);

    const float posInf(std::numeric_limits<float>::max());
    const ParentLayerBox emptyBox = { posInf, posInf, posInf, -posInf, -posInf, -posInf };
    const uint32_t boxBase(static_cast<uint32_t>(m_parentLayerBoxPool.size()));
    pInfo.layerBoxBase = boxBase;
    m_parentLayerBoxPool.resize(boxBase + nLayerBoxes, emptyBox);

    float sumX(0.f), sumY(0.f), sumZ(0.f);
    CartesianVector refDir(0.f, 0.f, 0.f);
    bool hasRefDir(false);
    float maxDeltaDirSq(0.f);
    float maxDirNormSq(0.f);
    float minDirNormSq(posInf);
    unsigned int filledSlot(0u);

    float nMinX(2.f), nMaxX(-2.f), nMinY(2.f), nMaxY(-2.f), nMinZ(2.f), nMaxZ(-2.f);
    float maxRho(0.f);
    float minHitR(posInf);
    float minMarginR(posInf);
    bool unitBoundsOk(true);

    const float parCut(m_maxParallelDistance);
    const float perpCut(m_maxGenericDistance * 1.0002f + 1.e-2f);

    for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
    {
        const unsigned int layer(iter->first);
        if ((layer >= innerL) && (layer <= outerL))
        {
            const unsigned int slot(layer - innerL);
            while (filledSlot <= slot)
                m_parentLayerOffsetsPool[offsetBase + filledSlot++] = static_cast<uint32_t>(m_parentHitPool.size()) - hitStart;

            float lMinX(posInf), lMinY(posInf), lMinZ(posInf);
            float lMaxX(-posInf), lMaxY(-posInf), lMaxZ(-posInf);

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

                if (px < lMinX) lMinX = px;
                if (px > lMaxX) lMaxX = px;
                if (py < lMinY) lMinY = py;
                if (py > lMaxY) lMaxY = py;
                if (pz < lMinZ) lMinZ = pz;
                if (pz > lMaxZ) lMaxZ = pz;

                const float dNormSq(ux * ux + uy * uy + uz * uz);
                if (dNormSq > maxDirNormSq)
                    maxDirNormSq = dNormSq;
                if (dNormSq < minDirNormSq)
                    minDirNormSq = dNormSq;

                if (computeUnitBounds)
                {
                    const float rSq(px * px + py * py + pz * pz);
                    if ((rSq > 1.e-6f) && (dNormSq > 1.e-12f))
                    {
                        const float rP(std::sqrt(rSq));
                        const float invRp(1.f / rP);
                        const float nx(px * invRp), ny(py * invRp), nz(pz * invRp);

                        float invDirNorm(1.0001f);
                        float epsU(0.f);
                        if (std::fabs(dNormSq - 1.f) < 1.e-4f)
                        {
                            epsU = std::fabs(ux - nx) + std::fabs(uy - ny) + std::fabs(uz - nz) + 1.e-4f;
                        }
                        else
                        {
                            const float invExact(1.f / std::sqrt(dNormSq));
                            invDirNorm = invExact * 1.0001f;
                            epsU = std::fabs(ux * invExact - nx) + std::fabs(uy * invExact - ny) + std::fabs(uz * invExact - nz) + 1.e-4f;
                        }

                        const float parLim(parCut * invDirNorm);
                        const float perpLim(perpCut * invDirNorm);
                        const float rhoP(parLim * epsU + perpLim + 0.1f);
                        const float marginR(rP - parLim - rhoP);

                        if (nx < nMinX) nMinX = nx;
                        if (nx > nMaxX) nMaxX = nx;
                        if (ny < nMinY) nMinY = ny;
                        if (ny > nMaxY) nMaxY = ny;
                        if (nz < nMinZ) nMinZ = nz;
                        if (nz > nMaxZ) nMaxZ = nz;
                        if (rP < minHitR) minHitR = rP;
                        if (marginR < minMarginR) minMarginR = marginR;
                        if (rhoP > maxRho) maxRho = rhoP;
                    }
                    else
                    {
                        unitBoundsOk = false;
                        minHitR = 0.f;
                        minMarginR = -1.f;
                    }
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

            if (lMinX <= lMaxX)
                m_parentLayerBoxPool[boxBase + slot] = ParentLayerBox{lMinX, lMinY, lMinZ, lMaxX, lMaxY, lMaxZ};
        }
    }

    const uint32_t nHits(static_cast<uint32_t>(m_parentHitPool.size()) - hitStart);
    while (filledSlot < nLayerSlots)
        m_parentLayerOffsetsPool[offsetBase + filledSlot++] = nHits;

    pInfo.dir0 = refDir;
    pInfo.deltaDirMax = (maxDeltaDirSq > 0.f) ? (std::sqrt(maxDeltaDirSq) * 1.0001f + 1e-5f) : 1e-5f;
    pInfo.dirNormMax = (std::fabs(maxDirNormSq - 1.f) < 1.e-4f) ? 1.0002f : (std::sqrt(maxDirNormSq) * 1.0001f + 1e-5f);
    pInfo.minDirNormSq = (nHits > 0u) ? minDirNormSq : 0.f;

    if (0u == nHits)
    {
        pInfo.radius = 0.f;
        pInfo.centre = pCluster->GetCentroid(innerL);
        pInfo.minHitR = 0.f;
        pInfo.minMarginR = -1.f;
        pInfo.sphereValid = true;
        return;
    }

    if (computeUnitBounds)
    {
        if (unitBoundsOk)
        {
            pInfo.nMinX = nMinX; pInfo.nMaxX = nMaxX;
            pInfo.nMinY = nMinY; pInfo.nMaxY = nMaxY;
            pInfo.nMinZ = nMinZ; pInfo.nMaxZ = nMaxZ;
            pInfo.maxRho = maxRho;
            pInfo.minHitR = minHitR;
            pInfo.minMarginR = minMarginR;
        }
        else
        {
            pInfo.minHitR = 0.f;
            pInfo.minMarginR = -1.f;
        }
    }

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
    m_parentLayerBoxPool.clear();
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

    const bool useSpatialIndex((nClusters >= 192u) && !anySigmaUnsafe);
    if (useSpatialIndex)
    {
        float rMinGlobal(std::numeric_limits<float>::max());
        for (size_t k = 0; k < nClusters; ++k)
        {
            this->EnsureParentGeom(m_infos[k], true);
            if (m_infos[k].minHitR < rMinGlobal)
                rMinGlobal = m_infos[k].minHitR;
        }

        m_spatialIndex.Init(nClusters, m_nGenericDistanceLayers);
        for (size_t k = 0; k < nClusters; ++k)
        {
            ClusterMergeInfo &ci(m_infos[k]);
            if ((rMinGlobal > (2.f * ci.maxRho)) && (ci.minMarginR > 1.f))
            {
                const float uPad(1.04f * (ci.maxRho / rMinGlobal) + 5.e-4f);
                ci.uMinX = ci.nMinX - uPad; ci.uMaxX = ci.nMaxX + uPad;
                ci.uMinY = ci.nMinY - uPad; ci.uMaxY = ci.nMaxY + uPad;
                ci.uMinZ = ci.nMinZ - uPad; ci.uMaxZ = ci.nMaxZ + uPad;
            }
            else
            {
                ci.uMinX = -2.f; ci.uMaxX = 2.f;
                ci.uMinY = -2.f; ci.uMaxY = 2.f;
                ci.uMinZ = -2.f; ci.uMaxZ = 2.f;
            }
            ci.sweptValid = true;
            m_spatialIndex.InsertCluster(k, ci);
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
        float dUMinX(-2.f), dUMaxX(2.f), dUMinY(-2.f), dUMaxY(2.f), dUMinZ(-2.f), dUMaxZ(2.f);

        auto buildDaughterHead = [&]() -> bool
        {
            headBuilt = true;
            m_daughterHeadPositions.clear();
            m_daughterHeadPositions.reserve(pDaughterCluster->GetNCaloHits());
            m_daughterSlotOffsets.resize(nExamSlots + 1u);

            float headSumX(0.f), headSumY(0.f), headSumZ(0.f);
            float hMinX(std::numeric_limits<float>::max()), hMinY(hMinX), hMinZ(hMinX);
            float hMaxX(-hMinX), hMaxY(-hMinX), hMaxZ(-hMinX);
            float huMinX(2.f), huMinY(2.f), huMinZ(2.f);
            float huMaxX(-2.f), huMaxY(-2.f), huMaxZ(-2.f);
            bool uAllFallback(false);
            unsigned int filledSlot(0u);

            auto recordHeadPos = [&](const CartesianVector &pos)
            {
                m_daughterHeadPositions.push_back(pos);
                const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
                headSumX += px; headSumY += py; headSumZ += pz;
                if (px < hMinX) hMinX = px;
                if (px > hMaxX) hMaxX = px;
                if (py < hMinY) hMinY = py;
                if (py > hMaxY) hMaxY = py;
                if (pz < hMinZ) hMinZ = pz;
                if (pz > hMaxZ) hMaxZ = pz;

                if (useSpatialIndex && !uAllFallback)
                {
                    const float rSq(px * px + py * py + pz * pz);
                    if (rSq > 1.e-6f)
                    {
                        const float invR(1.f / std::sqrt(rSq));
                        const float nx(px * invR), ny(py * invR), nz(pz * invR);
                        if (nx < huMinX) huMinX = nx;
                        if (nx > huMaxX) huMaxX = nx;
                        if (ny < huMinY) huMinY = ny;
                        if (ny > huMaxY) huMaxY = ny;
                        if (nz < huMinZ) huMinZ = nz;
                        if (nz > huMaxZ) huMaxZ = nz;
                    }
                    else
                    {
                        uAllFallback = true;
                    }
                }
            };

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
                        recordHeadPos(dHits[hi].pos);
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
                            recordHeadPos((*hIter)->GetPositionVector());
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

            if (useSpatialIndex && !uAllFallback)
            {
                dUMinX = huMinX; dUMaxX = huMaxX;
                dUMinY = huMinY; dUMaxY = huMaxY;
                dUMinZ = huMinZ; dUMaxZ = huMaxZ;
            }
            else
            {
                dUMinX = -2.f; dUMaxX = 2.f;
                dUMinY = -2.f; dUMaxY = 2.f;
                dUMinZ = -2.f; dUMaxZ = 2.f;
            }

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
            if (useSpatialIndex && headBuilt && pInfo.sweptValid)
            {
                if ((dUMaxX < pInfo.uMinX) || (dUMinX > pInfo.uMaxX) ||
                    (dUMaxY < pInfo.uMinY) || (dUMinY > pInfo.uMaxY) ||
                    (dUMaxZ < pInfo.uMinZ) || (dUMinZ > pInfo.uMaxZ))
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

            if (!headBuilt && !buildDaughterHead())
                return STATUS_CODE_NOT_FOUND;

            this->EnsureParentGeom(pInfo, false);

            const CartesianVector dCentre(pInfo.centre - headCentre);
            const float centreDistSq(dCentre.GetMagnitudeSquared());
            const float maxAllowedCentreDist(maxBoundingSeparation + headRadius + pInfo.radius + 1e-2f);
            if ((pInfo.minDirNormSq > 0.999f) && (centreDistSq > (maxAllowedCentreDist * maxAllowedCentreDist)))
                return STATUS_CODE_SUCCESS;

            const unsigned int actualStart(std::max(startLayer, parentInnerLayer));
            const unsigned int actualEnd(std::min(endLayer, parentOuterLayer));
            const uint32_t *const pLayerOffsets(m_parentLayerOffsetsPool.data() + pInfo.layerOffsetBase);
            const ParentLayerBox *const pLayerBoxes(m_parentLayerBoxPool.data() + pInfo.layerBoxBase);

            float wMinX(std::numeric_limits<float>::max()), wMinY(wMinX), wMinZ(wMinX);
            float wMaxX(-wMinX), wMaxY(-wMinX), wMaxZ(-wMinX);
            bool anyWinHits(false);

            for (unsigned int l = actualStart; l <= actualEnd; ++l)
            {
                const unsigned int slot(l - parentInnerLayer);
                if (pLayerOffsets[slot] == pLayerOffsets[slot + 1u])
                    continue;

                const ParentLayerBox &lb(pLayerBoxes[slot]);
                if (lb.minX < wMinX) wMinX = lb.minX;
                if (lb.maxX > wMaxX) wMaxX = lb.maxX;
                if (lb.minY < wMinY) wMinY = lb.minY;
                if (lb.maxY > wMaxY) wMaxY = lb.maxY;
                if (lb.minZ < wMinZ) wMinZ = lb.minZ;
                if (lb.maxZ > wMaxZ) wMaxZ = lb.maxZ;
                anyWinHits = true;
            }

            if (!anyWinHits)
                return STATUS_CODE_SUCCESS;

            if (pInfo.minDirNormSq > 1.e-12f)
            {
                const float dxB((wMinX > dHeadMaxX) ? (wMinX - dHeadMaxX) : ((dHeadMinX > wMaxX) ? (dHeadMinX - wMaxX) : 0.f));
                const float dyB((wMinY > dHeadMaxY) ? (wMinY - dHeadMaxY) : ((dHeadMinY > wMaxY) ? (dHeadMinY - wMaxY) : 0.f));
                const float dzB((wMinZ > dHeadMaxZ) ? (wMinZ - dHeadMaxZ) : ((dHeadMinZ > wMaxZ) ? (dHeadMinZ - wMaxZ) : 0.f));
                const float winBoxDistSq(dxB * dxB + dyB * dyB + dzB * dzB);
                const float perpB(minGenericDistance * 1.0002f + 1.e-2f);
                const float maxWinDistSq(((m_maxParallelDistance * m_maxParallelDistance + perpB * perpB) / pInfo.minDirNormSq) * 1.0005f + 1.f);
                if (winBoxDistSq > maxWinDistSq)
                    return STATUS_CODE_SUCCESS;
            }

            const CartesianVector wCentre(0.5f * (wMinX + wMaxX), 0.5f * (wMinY + wMaxY), 0.5f * (wMinZ + wMaxZ));
            const float wx(wMaxX - wMinX), wy(wMaxY - wMinY), wz(wMaxZ - wMinZ);
            const float wHalfDiag(0.5f * std::sqrt(wx * wx + wy * wy + wz * wz));
            const CartesianVector dWin(wCentre - headCentre);
            const float dWinDist(std::sqrt(dWin.GetMagnitudeSquared()));
            const float dirSlack((pInfo.deltaDirMax * dWinDist + pInfo.dirNormMax * (wHalfDiag + headRadius)) * 1.0002f + 1e-2f);
            if (std::fabs(pInfo.dir0.GetDotProduct(dWin)) > (m_maxParallelDistance + dirSlack))
                return STATUS_CODE_SUCCESS;

            const float perpAllow(minGenericDistance + dirSlack);
            if (pInfo.dir0.GetCrossProduct(dWin).GetMagnitudeSquared() > (perpAllow * perpAllow))
                return STATUS_CODE_SUCCESS;

            if (!pInfo.showerStartValid)
            {
                pInfo.showerStartLayer = pParentCluster->GetShowerStartLayer(this->GetPandora());
                pInfo.showerStartValid = true;
                m_parentFilters[j].showerStartLayer = pInfo.showerStartLayer;
                m_parentFilters[j].showerStartValid = 1u;
            }

            if ((static_cast<int>(daughterInnerLayer) - static_cast<int>(pInfo.showerStartLayer)) < m_minShowerLayerSpan)
                return STATUS_CODE_SUCCESS;

            float genericDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != this->GetGenericDistanceBetweenClusters(pInfo, headCentre, headRadius,
                dHeadMinX, dHeadMinY, dHeadMinZ, dHeadMaxX, dHeadMaxY, dHeadMaxZ, minExamLayer, maxExamLayer,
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
            const int xLo(SpatialBitsetIndex::SlabUnit(dUMinX)), xHi(SpatialBitsetIndex::SlabUnit(dUMaxX));
            const int yLo(SpatialBitsetIndex::SlabUnit(dUMinY)), yHi(SpatialBitsetIndex::SlabUnit(dUMaxY));
            const int zLo(SpatialBitsetIndex::SlabUnit(dUMinZ)), zHi(SpatialBitsetIndex::SlabUnit(dUMaxZ));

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

        if (this->IsClusterFragment(bestPInfo, dInfo))
        {
            const float mergedUMinX(std::min(bestPInfo.uMinX, dInfo.uMinX));
            const float mergedUMaxX(std::max(bestPInfo.uMaxX, dInfo.uMaxX));
            const float mergedUMinY(std::min(bestPInfo.uMinY, dInfo.uMinY));
            const float mergedUMaxY(std::max(bestPInfo.uMaxY, dInfo.uMaxY));
            const float mergedUMinZ(std::min(bestPInfo.uMinZ, dInfo.uMinZ));
            const float mergedUMaxZ(std::max(bestPInfo.uMaxZ, dInfo.uMaxZ));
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
                bestPInfo.uMinX = mergedUMinX; bestPInfo.uMaxX = mergedUMaxX;
                bestPInfo.uMinY = mergedUMinY; bestPInfo.uMaxY = mergedUMaxY;
                bestPInfo.uMinZ = mergedUMinZ; bestPInfo.uMaxZ = mergedUMaxZ;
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
                    {
                        bestPInfo.uMinX = -2.f; bestPInfo.uMaxX = 2.f;
                        bestPInfo.uMinY = -2.f; bestPInfo.uMaxY = 2.f;
                        bestPInfo.uMinZ = -2.f; bestPInfo.uMaxZ = 2.f;
                        bestPInfo.sweptValid = true;
                    }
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
    const float dHeadMinX, const float dHeadMinY, const float dHeadMinZ,
    const float dHeadMaxX, const float dHeadMaxY, const float dHeadMaxZ,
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
    const float maxParSq(m_maxParallelDistance * m_maxParallelDistance);
    const bool hasInvMinDirNorm(pInfo.minDirNormSq > 1.e-12f);
    const float invMinDirNormSq(hasInvMinDirNorm ? (1.f / pInfo.minDirNormSq) : 0.f);

    const ParentHit *const pHits(m_parentHitPool.data() + pInfo.hitPoolOffset);
    const uint32_t *const pLayerOffsets(m_parentLayerOffsetsPool.data() + pInfo.layerOffsetBase);
    const ParentLayerBox *const pLayerBoxes(m_parentLayerBoxPool.data() + pInfo.layerBoxBase);

    for (unsigned int iLayer = actualStart; iLayer <= actualEnd; ++iLayer)
    {
        const unsigned int slot(iLayer - parentInner);
        const uint32_t pBegin(pLayerOffsets[slot]);
        const uint32_t pEnd(pLayerOffsets[slot + 1u]);
        if (pBegin == pEnd)
            continue;

        const unsigned int firstExaminationLayer((iLayer > m_nAdjacentLayersToExamine) ? (iLayer - m_nAdjacentLayersToExamine) : 0u);
        const unsigned int lastExaminationLayer(std::min(maxExamLayer, iLayer + m_nAdjacentLayersToExamine));
        const uint32_t dBegin(daughterSlotOffsets[firstExaminationLayer - minExamLayer]);
        const uint32_t dEnd(daughterSlotOffsets[lastExaminationLayer - minExamLayer + 1u]);

        if (dBegin == dEnd)
            continue;

        if (hasInvMinDirNorm)
        {
            const ParentLayerBox &lb(pLayerBoxes[slot]);
            const float dxB((lb.minX > dHeadMaxX) ? (lb.minX - dHeadMaxX) : ((dHeadMinX > lb.maxX) ? (dHeadMinX - lb.maxX) : 0.f));
            const float dyB((lb.minY > dHeadMaxY) ? (lb.minY - dHeadMaxY) : ((dHeadMinY > lb.maxY) ? (dHeadMinY - lb.maxY) : 0.f));
            const float dzB((lb.minZ > dHeadMaxZ) ? (lb.minZ - dHeadMaxZ) : ((dHeadMinZ > lb.maxZ) ? (dHeadMinZ - lb.maxZ) : 0.f));
            const float lBoxDistSq(dxB * dxB + dyB * dyB + dzB * dzB);
            const float maxLayerDistSq(((maxParSq + minDistanceSqBound) * invMinDirNormSq) * 1.0005f + 0.5f);
            if (lBoxDistSq > maxLayerDistSq)
                continue;
        }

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

bool ProximityBasedMergingAlgorithm::HasSufficientCloseHits(const ClusterMergeInfo &dInfo, const ClusterMergeInfo &bestPInfo) const
{
    const Cluster *const pDaughterCluster(dInfo.pCluster);
    const Cluster *const pParentCluster(bestPInfo.pCluster);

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

    if (dInfo.geomValid)
    {
        const uint32_t *const dOffsets(m_parentLayerOffsetsPool.data() + dInfo.layerOffsetBase);
        const unsigned int dSlots((dInfo.outerLayer >= dInfo.innerLayer) ? (dInfo.outerLayer - dInfo.innerLayer + 1u) : 0u);
        const uint32_t nPoolD((dSlots > 0u) ? dOffsets[dSlots] : 0u);
        const ParentHit *const dHits(m_parentHitPool.data() + dInfo.hitPoolOffset);
        for (uint32_t hi = 0u; hi < nPoolD; ++hi)
        {
            const CartesianVector &pos(dHits[hi].pos);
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
    else
    {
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
    }

    const size_t nD(m_daughterScratchPos.size());
    if (0u == nD)
        return ((0.f - m_minCloseHitFraction) > std::numeric_limits<float>::epsilon());

    const float pad(m_closeHitThreshold * 1.0002f + 1e-2f);
    dMinX -= pad; dMaxX += pad;
    dMinY -= pad; dMaxY += pad;
    dMinZ -= pad; dMaxZ += pad;

    m_parentCloseScratchPos.clear();
    if (bestPInfo.geomValid)
    {
        const ParentHit *const pHits(m_parentHitPool.data() + bestPInfo.hitPoolOffset);
        const uint32_t *const pOffsets(m_parentLayerOffsetsPool.data() + bestPInfo.layerOffsetBase);
        const ParentLayerBox *const pBoxes(m_parentLayerBoxPool.data() + bestPInfo.layerBoxBase);
        const unsigned int pSlots((bestPInfo.outerLayer >= bestPInfo.innerLayer) ? (bestPInfo.outerLayer - bestPInfo.innerLayer + 1u) : 0u);
        for (unsigned int s = 0u; s < pSlots; ++s)
        {
            const uint32_t hb(pOffsets[s]);
            const uint32_t he(pOffsets[s + 1u]);
            if (hb == he)
                continue;

            const ParentLayerBox &lb(pBoxes[s]);
            if ((lb.maxX < dMinX) || (lb.minX > dMaxX) ||
                (lb.maxY < dMinY) || (lb.minY > dMaxY) ||
                (lb.maxZ < dMinZ) || (lb.minZ > dMaxZ))
            {
                continue;
            }

            for (uint32_t hi = hb; hi < he; ++hi)
            {
                const CartesianVector &pos(pHits[hi].pos);
                if ((pos.GetX() >= dMinX) && (pos.GetX() <= dMaxX) &&
                    (pos.GetY() >= dMinY) && (pos.GetY() <= dMaxY) &&
                    (pos.GetZ() >= dMinZ) && (pos.GetZ() <= dMaxZ))
                {
                    m_parentCloseScratchPos.push_back(pos);
                }
            }
        }
    }
    else
    {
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

bool ProximityBasedMergingAlgorithm::IsClusterFragment(const ClusterMergeInfo &bestPInfo, const ClusterMergeInfo &dInfo) const
{
    const Cluster *const pParentCluster(bestPInfo.pCluster);
    const Cluster *const pDaughterCluster(dInfo.pCluster);

    if (this->HasSufficientCloseHits(dInfo, bestPInfo))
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
