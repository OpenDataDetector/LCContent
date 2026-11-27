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
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <vector>

using namespace pandora;

namespace lc_content
{

namespace
{
    inline float HorizontalMax256(const __m256 v)
    {
        const __m128 lo(_mm256_castps256_ps128(v));
        const __m128 hi(_mm256_extractf128_ps(v, 1));
        __m128 m(_mm_max_ps(lo, hi));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        return _mm_cvtss_f32(m);
    }

    inline float HorizontalMin256(const __m256 v)
    {
        const __m128 lo(_mm256_castps256_ps128(v));
        const __m128 hi(_mm256_extractf128_ps(v, 1));
        __m128 m(_mm_min_ps(lo, hi));
        m = _mm_min_ps(m, _mm_movehl_ps(m, m));
        m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
        return _mm_cvtss_f32(m);
    }

    inline float ComputeMaxDaughterEnergy(const float trackEnergySum, const float hadronicEnergy,
        const float sigmaE, const float chi0Sq, const float maxChi, const float maxDChi2)
    {
        if (!(trackEnergySum > 0.f) || (sigmaE < std::numeric_limits<float>::epsilon()))
            return std::numeric_limits<float>::max();

        const float scale(trackEnergySum + std::fabs(hadronicEnergy) + sigmaE * (std::fabs(maxChi) + 1.f));
        const float slack(scale * 1.e-4f + 1.e-2f);
        float maxDE((trackEnergySum + maxChi * sigmaE - hadronicEnergy) + slack);

        const float maxChi2(chi0Sq + maxDChi2);
        if (maxChi2 < -1.e-3f)
            return -std::numeric_limits<float>::max();

        const float maxAbsChi(std::sqrt(std::max(0.f, maxChi2)) * 1.0002f + 1.e-4f);
        const float lim2((trackEnergySum + maxAbsChi * sigmaE - hadronicEnergy) + slack);
        if (lim2 < maxDE)
            maxDE = lim2;
        return maxDE;
    }
} // namespace

//------------------------------------------------------------------------------------------------------------------------------------------

ProximityBasedMergingAlgorithm::ClusterMergeInfo::ClusterMergeInfo(const Cluster *const pClu, const float hadEnergyRes, const uint8_t initMergeState) :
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
    sigmaE(0.f),
    chi0Sq(0.f),
    canMergeState(initMergeState),
    geomValid(false),
    sweptValid(false),
    sphereValid(false),
    showerStartValid(false),
    hasTracks(!pClu->GetAssociatedTrackList().empty())
{
    const TrackList &trackList(pClu->GetAssociatedTrackList());
    for (TrackList::const_iterator tIter = trackList.begin(), tIterEnd = trackList.end(); tIter != tIterEnd; ++tIter)
        trackEnergySum += (*tIter)->GetEnergyAtDca();

    if (trackEnergySum > 0.f)
    {
        sigmaE = hadEnergyRes * trackEnergySum / std::sqrt(trackEnergySum);
        if (!(sigmaE < std::numeric_limits<float>::epsilon()))
        {
            const float chi0((hadronicEnergy - trackEnergySum) / sigmaE);
            chi0Sq = chi0 * chi0;
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ProximityBasedMergingAlgorithm::EnsureCanMerge(ClusterMergeInfo &info) const
{
    if (0u != info.canMergeState)
        return (1u == info.canMergeState);

    const bool ok(ClusterHelper::CanMergeCluster(this->GetPandora(), info.pCluster, m_canMergeMinMipFraction, m_canMergeMaxRms));
    info.canMergeState = ok ? 1u : 2u;
    return ok;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ProximityBasedMergingAlgorithm::SpatialBitsetIndex::Init(const std::size_t nClusters, const unsigned int genDistLayers)
{
    m_nWords = (((nClusters + 63u) >> 6u) + 3u) & ~std::size_t(3u);
    m_genDistLayers = genDistLayers;
    m_xSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
    m_ySlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
    m_zSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
    m_layerSlabs.assign(static_cast<std::size_t>(N_LAYERS) * m_nWords, 0ULL);
    m_layerWordLo.assign(static_cast<std::size_t>(N_LAYERS), 0xFFFFu);
    m_layerWordHi.assign(static_cast<std::size_t>(N_LAYERS), 0u);
    m_xLo.resize(nClusters);
    m_xHi.resize(nClusters);
    m_yLo.resize(nClusters);
    m_yHi.resize(nClusters);
    m_zLo.resize(nClusters);
    m_zHi.resize(nClusters);
    m_lLo.resize(nClusters);
    m_lHi.resize(nClusters);
    m_inIndex.assign(nClusters, 0u);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ProximityBasedMergingAlgorithm::SpatialBitsetIndex::InsertCluster(const std::size_t idx, const ClusterMergeInfo &info)
{
    m_inIndex[idx] = 1u;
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

    const uint16_t wBlockLo(static_cast<uint16_t>(w & ~std::size_t(3u)));
    const uint16_t wBlockHi(static_cast<uint16_t>(w | std::size_t(3u)));
    for (int s = lLo; s <= lHi; ++s)
    {
        m_layerSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
        if (wBlockLo < m_layerWordLo[static_cast<std::size_t>(s)])
            m_layerWordLo[static_cast<std::size_t>(s)] = wBlockLo;
        if (wBlockHi > m_layerWordHi[static_cast<std::size_t>(s)])
            m_layerWordHi[static_cast<std::size_t>(s)] = wBlockHi;
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ProximityBasedMergingAlgorithm::SpatialBitsetIndex::RemoveCluster(const std::size_t idx)
{
    if (0u == m_inIndex[idx])
        return;

    m_inIndex[idx] = 0u;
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
    if (0u == m_inIndex[idx])
    {
        this->InsertCluster(idx, info);
        return;
    }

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

    const uint16_t wBlockLo(static_cast<uint16_t>(w & ~std::size_t(3u)));
    const uint16_t wBlockHi(static_cast<uint16_t>(w | std::size_t(3u)));
    const int newLLo(std::min<int>(m_lLo[idx], ClampLayer(static_cast<int>(info.innerLayer) - static_cast<int>(m_genDistLayers))));
    const int newLHi(std::max<int>(m_lHi[idx], ClampLayer(static_cast<int>(info.outerLayer))));
    for (int s = newLLo; s < static_cast<int>(m_lLo[idx]); ++s)
    {
        m_layerSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
        if (wBlockLo < m_layerWordLo[static_cast<std::size_t>(s)])
            m_layerWordLo[static_cast<std::size_t>(s)] = wBlockLo;
        if (wBlockHi > m_layerWordHi[static_cast<std::size_t>(s)])
            m_layerWordHi[static_cast<std::size_t>(s)] = wBlockHi;
    }
    for (int s = static_cast<int>(m_lHi[idx]) + 1; s <= newLHi; ++s)
    {
        m_layerSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
        if (wBlockLo < m_layerWordLo[static_cast<std::size_t>(s)])
            m_layerWordLo[static_cast<std::size_t>(s)] = wBlockLo;
        if (wBlockHi > m_layerWordHi[static_cast<std::size_t>(s)])
            m_layerWordHi[static_cast<std::size_t>(s)] = wBlockHi;
    }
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

    const uint32_t hitStart(m_pPoolSize);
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

    const size_t minReq(static_cast<size_t>(hitStart) + static_cast<size_t>(pCluster->GetNCaloHits()) + 16u);
    if (m_pPosX.size() < minReq)
    {
        const size_t newCap(std::max(minReq, m_pPosX.size() * 2u + 256u));
        m_pPosX.resize(newCap, 0.f);
        m_pPosY.resize(newCap, 0.f);
        m_pPosZ.resize(newCap, 0.f);
        m_pDirX.resize(newCap, 0.f);
        m_pDirY.resize(newCap, 0.f);
        m_pDirZ.resize(newCap, 0.f);
    }

    float *pxOut(m_pPosX.data() + hitStart);
    float *pyOut(m_pPosY.data() + hitStart);
    float *pzOut(m_pPosZ.data() + hitStart);
    float *uxOut(m_pDirX.data() + hitStart);
    float *uyOut(m_pDirY.data() + hitStart);
    float *uzOut(m_pDirZ.data() + hitStart);

    float sumX(0.f), sumY(0.f), sumZ(0.f);
    unsigned int filledSlot(0u);
    uint32_t nHits(0u);

    for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
    {
        const unsigned int layer(iter->first);
        if ((layer >= innerL) && (layer <= outerL))
        {
            const unsigned int slot(layer - innerL);
            while (filledSlot <= slot)
                m_parentLayerOffsetsPool[offsetBase + filledSlot++] = nHits;

            const size_t layerNeed(static_cast<size_t>(hitStart) + static_cast<size_t>(nHits) + iter->second->size() + 16u);
            if (layerNeed > m_pPosX.size())
            {
                const size_t newCap(std::max(layerNeed, m_pPosX.size() * 2u + 256u));
                m_pPosX.resize(newCap, 0.f);
                m_pPosY.resize(newCap, 0.f);
                m_pPosZ.resize(newCap, 0.f);
                m_pDirX.resize(newCap, 0.f);
                m_pDirY.resize(newCap, 0.f);
                m_pDirZ.resize(newCap, 0.f);
                pxOut = m_pPosX.data() + hitStart;
                pyOut = m_pPosY.data() + hitStart;
                pzOut = m_pPosZ.data() + hitStart;
                uxOut = m_pDirX.data() + hitStart;
                uyOut = m_pDirY.data() + hitStart;
                uzOut = m_pDirZ.data() + hitStart;
            }

            float lMinX(posInf), lMinY(posInf), lMinZ(posInf);
            float lMaxX(-posInf), lMaxY(-posInf), lMaxZ(-posInf);

            for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
            {
                const CaloHit *const pCaloHit(*hitIter);
                const CartesianVector &pos(pCaloHit->GetPositionVector());
                const CartesianVector &dir(pCaloHit->GetExpectedDirection());

                const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
                const float ux(dir.GetX()), uy(dir.GetY()), uz(dir.GetZ());

                pxOut[nHits] = px;
                pyOut[nHits] = py;
                pzOut[nHits] = pz;
                uxOut[nHits] = ux;
                uyOut[nHits] = uy;
                uzOut[nHits] = uz;
                ++nHits;

                sumX += px;
                sumY += py;
                sumZ += pz;

                if (px < lMinX) lMinX = px;
                if (px > lMaxX) lMaxX = px;
                if (py < lMinY) lMinY = py;
                if (py > lMaxY) lMaxY = py;
                if (pz < lMinZ) lMinZ = pz;
                if (pz > lMaxZ) lMaxZ = pz;
            }

            if (lMinX <= lMaxX)
                m_parentLayerBoxPool[boxBase + slot] = ParentLayerBox{lMinX, lMinY, lMinZ, lMaxX, lMaxY, lMaxZ};
        }
    }

    m_pPoolSize = hitStart + nHits;
    while (filledSlot < nLayerSlots)
        m_parentLayerOffsetsPool[offsetBase + filledSlot++] = nHits;

    if (0u == nHits)
    {
        pInfo.dir0 = CartesianVector(0.f, 0.f, 0.f);
        pInfo.deltaDirMax = 1e-5f;
        pInfo.dirNormMax = 1.0001f;
        pInfo.minDirNormSq = 0.f;
        pInfo.radius = 0.f;
        pInfo.centre = pCluster->GetCentroid(innerL);
        pInfo.minHitR = 0.f;
        pInfo.minMarginR = -1.f;
        pInfo.sphereValid = true;
        return;
    }

    for (uint32_t pad = 0u; pad < 8u; ++pad)
    {
        pxOut[nHits + pad] = pxOut[0];
        pyOut[nHits + pad] = pyOut[0];
        pzOut[nHits + pad] = pzOut[0];
        uxOut[nHits + pad] = uxOut[0];
        uyOut[nHits + pad] = uyOut[0];
        uzOut[nHits + pad] = uzOut[0];
    }

    const float cx(sumX / nHits), cy(sumY / nHits), cz(sumZ / nHits);
    const CartesianVector centre(cx, cy, cz);
    const float refUx(uxOut[0]), refUy(uyOut[0]), refUz(uzOut[0]);
    pInfo.dir0 = CartesianVector(refUx, refUy, refUz);

    const __m256 vCx(_mm256_set1_ps(cx));
    const __m256 vCy(_mm256_set1_ps(cy));
    const __m256 vCz(_mm256_set1_ps(cz));
    const __m256 vRefUx(_mm256_set1_ps(refUx));
    const __m256 vRefUy(_mm256_set1_ps(refUy));
    const __m256 vRefUz(_mm256_set1_ps(refUz));

    __m256 vMaxDirNormSq(_mm256_setzero_ps());
    __m256 vMinDirNormSq(_mm256_set1_ps(posInf));
    __m256 vMaxDeltaDirSq(_mm256_setzero_ps());
    __m256 vMaxCentreDistSq(_mm256_setzero_ps());

    bool unitBoundsOk(true);
    __m256 vNMinX(_mm256_set1_ps(2.f)), vNMaxX(_mm256_set1_ps(-2.f));
    __m256 vNMinY(_mm256_set1_ps(2.f)), vNMaxY(_mm256_set1_ps(-2.f));
    __m256 vNMinZ(_mm256_set1_ps(2.f)), vNMaxZ(_mm256_set1_ps(-2.f));
    __m256 vMinHitR(_mm256_set1_ps(posInf));
    __m256 vMinMarginR(_mm256_set1_ps(posInf));
    __m256 vMaxRho(_mm256_setzero_ps());

    const __m256 vSignMask(_mm256_set1_ps(-0.f));
    const __m256 vOne(_mm256_set1_ps(1.f));
    const __m256 v1e4(_mm256_set1_ps(1.e-4f));
    const __m256 v1e6(_mm256_set1_ps(1.e-6f));
    const __m256 v1e12(_mm256_set1_ps(1.e-12f));
    const __m256 v10001(_mm256_set1_ps(1.0001f));
    const __m256 v0p1(_mm256_set1_ps(0.1f));
    const __m256 vParCut(_mm256_set1_ps(m_maxParallelDistance));
    const __m256 vPerpCut(_mm256_set1_ps(m_maxGenericDistance * 1.0002f + 1.e-2f));

    for (uint32_t hi = 0u; hi < nHits; hi += 8u)
    {
        const __m256 px(_mm256_loadu_ps(pxOut + hi));
        const __m256 py(_mm256_loadu_ps(pyOut + hi));
        const __m256 pz(_mm256_loadu_ps(pzOut + hi));
        const __m256 ux(_mm256_loadu_ps(uxOut + hi));
        const __m256 uy(_mm256_loadu_ps(uyOut + hi));
        const __m256 uz(_mm256_loadu_ps(uzOut + hi));

        const __m256 dNormSq(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ux, ux), _mm256_mul_ps(uy, uy)), _mm256_mul_ps(uz, uz)));
        vMaxDirNormSq = _mm256_max_ps(vMaxDirNormSq, dNormSq);
        vMinDirNormSq = _mm256_min_ps(vMinDirNormSq, dNormSq);

        const __m256 dux(_mm256_sub_ps(ux, vRefUx));
        const __m256 duy(_mm256_sub_ps(uy, vRefUy));
        const __m256 duz(_mm256_sub_ps(uz, vRefUz));
        const __m256 ddSq(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dux, dux), _mm256_mul_ps(duy, duy)), _mm256_mul_ps(duz, duz)));
        vMaxDeltaDirSq = _mm256_max_ps(vMaxDeltaDirSq, ddSq);

        const __m256 dcx(_mm256_sub_ps(vCx, px));
        const __m256 dcy(_mm256_sub_ps(vCy, py));
        const __m256 dcz(_mm256_sub_ps(vCz, pz));
        const __m256 cdSq(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dcx, dcx), _mm256_mul_ps(dcy, dcy)), _mm256_mul_ps(dcz, dcz)));
        vMaxCentreDistSq = _mm256_max_ps(vMaxCentreDistSq, cdSq);

        if (computeUnitBounds && unitBoundsOk)
        {
            const __m256 rSq(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(px, px), _mm256_mul_ps(py, py)), _mm256_mul_ps(pz, pz)));
            const __m256 valid(_mm256_and_ps(_mm256_cmp_ps(rSq, v1e6, _CMP_GT_OQ), _mm256_cmp_ps(dNormSq, v1e12, _CMP_GT_OQ)));
            if (0xFF != _mm256_movemask_ps(valid))
            {
                unitBoundsOk = false;
            }
            else
            {
                const __m256 rP(_mm256_sqrt_ps(rSq));
                const __m256 invRp(_mm256_div_ps(vOne, rP));
                const __m256 nx(_mm256_mul_ps(px, invRp));
                const __m256 ny(_mm256_mul_ps(py, invRp));
                const __m256 nz(_mm256_mul_ps(pz, invRp));

                const __m256 absDiff1(_mm256_andnot_ps(vSignMask, _mm256_sub_ps(dNormSq, vOne)));
                const __m256 isUnit(_mm256_cmp_ps(absDiff1, v1e4, _CMP_LT_OQ));

                __m256 invDirNorm(v10001);
                __m256 epsU;
                if (0xFF == _mm256_movemask_ps(isUnit))
                {
                    epsU = _mm256_add_ps(
                        _mm256_add_ps(
                            _mm256_add_ps(_mm256_andnot_ps(vSignMask, _mm256_sub_ps(ux, nx)),
                                          _mm256_andnot_ps(vSignMask, _mm256_sub_ps(uy, ny))),
                            _mm256_andnot_ps(vSignMask, _mm256_sub_ps(uz, nz))),
                        v1e4);
                }
                else
                {
                    const __m256 invExact(_mm256_div_ps(vOne, _mm256_sqrt_ps(dNormSq)));
                    invDirNorm = _mm256_blendv_ps(_mm256_mul_ps(invExact, v10001), v10001, isUnit);
                    const __m256 scale(_mm256_blendv_ps(invExact, vOne, isUnit));
                    epsU = _mm256_add_ps(
                        _mm256_add_ps(
                            _mm256_add_ps(_mm256_andnot_ps(vSignMask, _mm256_sub_ps(_mm256_mul_ps(ux, scale), nx)),
                                          _mm256_andnot_ps(vSignMask, _mm256_sub_ps(_mm256_mul_ps(uy, scale), ny))),
                            _mm256_andnot_ps(vSignMask, _mm256_sub_ps(_mm256_mul_ps(uz, scale), nz))),
                        v1e4);
                }

                const __m256 parLim(_mm256_mul_ps(vParCut, invDirNorm));
                const __m256 perpLim(_mm256_mul_ps(vPerpCut, invDirNorm));
                const __m256 rhoP(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(parLim, epsU), perpLim), v0p1));
                const __m256 marginR(_mm256_sub_ps(_mm256_sub_ps(rP, parLim), rhoP));

                vNMinX = _mm256_min_ps(vNMinX, nx);
                vNMaxX = _mm256_max_ps(vNMaxX, nx);
                vNMinY = _mm256_min_ps(vNMinY, ny);
                vNMaxY = _mm256_max_ps(vNMaxY, ny);
                vNMinZ = _mm256_min_ps(vNMinZ, nz);
                vNMaxZ = _mm256_max_ps(vNMaxZ, nz);
                vMinHitR = _mm256_min_ps(vMinHitR, rP);
                vMinMarginR = _mm256_min_ps(vMinMarginR, marginR);
                vMaxRho = _mm256_max_ps(vMaxRho, rhoP);
            }
        }
    }

    const float maxDirNormSq(HorizontalMax256(vMaxDirNormSq));
    const float minDirNormSq(HorizontalMin256(vMinDirNormSq));
    const float maxDeltaDirSq(HorizontalMax256(vMaxDeltaDirSq));
    const float maxDistanceSquared(HorizontalMax256(vMaxCentreDistSq));

    pInfo.deltaDirMax = (maxDeltaDirSq > 0.f) ? (std::sqrt(maxDeltaDirSq) * 1.0001f + 1e-5f) : 1e-5f;
    pInfo.dirNormMax = (std::fabs(maxDirNormSq - 1.f) < 1.e-4f) ? 1.0002f : (std::sqrt(maxDirNormSq) * 1.0001f + 1e-5f);
    pInfo.minDirNormSq = minDirNormSq;

    if (computeUnitBounds)
    {
        if (unitBoundsOk)
        {
            pInfo.nMinX = HorizontalMin256(vNMinX); pInfo.nMaxX = HorizontalMax256(vNMaxX);
            pInfo.nMinY = HorizontalMin256(vNMinY); pInfo.nMaxY = HorizontalMax256(vNMaxY);
            pInfo.nMinZ = HorizontalMin256(vNMinZ); pInfo.nMaxZ = HorizontalMax256(vNMaxZ);
            pInfo.maxRho = HorizontalMax256(vMaxRho);
            pInfo.minHitR = HorizontalMin256(vMinHitR);
            pInfo.minMarginR = HorizontalMin256(vMinMarginR);
        }
        else
        {
            pInfo.minHitR = 0.f;
            pInfo.minMarginR = -1.f;
        }
    }

    pInfo.centre = centre;
    pInfo.radius = std::sqrt(maxDistanceSquared);
    pInfo.sphereValid = true;
}

//------------------------------------------------------------------------------------------------------------------------------------------

ProximityBasedMergingAlgorithm::ProximityBasedMergingAlgorithm() :
    m_pPoolSize(0u),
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

    // The reference implementation calls CanMergeCluster for every cluster of the list before anything else. That call
    // fills the Cluster photon-id cache, which is not reset when track associations change later, so it must not be skipped.
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
        (void)ClusterHelper::CanMergeCluster(this->GetPandora(), *iter, m_canMergeMinMipFraction, m_canMergeMaxRms);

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
    m_clusterVector.reserve(nNonEmpty);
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
    float cachedBField(0.f);
    bool bFieldValid(false);

    m_pPoolSize = 0u;
    const size_t estPoolCap(totalMergeableHits + (totalMergeableHits >> 1u) + 32u);
    if (m_pPosX.size() < estPoolCap)
    {
        m_pPosX.resize(estPoolCap, 0.f);
        m_pPosY.resize(estPoolCap, 0.f);
        m_pPosZ.resize(estPoolCap, 0.f);
        m_pDirX.resize(estPoolCap, 0.f);
        m_pDirY.resize(estPoolCap, 0.f);
        m_pDirZ.resize(estPoolCap, 0.f);
    }
    m_parentLayerOffsetsPool.clear();
    m_parentLayerBoxPool.clear();
    m_infos.clear();
    m_infos.reserve(nClusters);
    m_parentFilters.resize(nClusters);

    bool anySigmaUnsafe(false);
    float minTracklessHadEnergy(std::numeric_limits<float>::max());
    unsigned int minDInner(std::numeric_limits<unsigned int>::max());
    unsigned int maxDInner(0u);
    unsigned int maxDOuter(0u);

    for (size_t k = 0; k < nClusters; ++k)
    {
        m_infos.emplace_back(m_clusterVector[k], hadronicEnergyResolution, 1u);
        const ClusterMergeInfo &ci(m_infos[k]);
        if (!ci.hasTracks)
        {
            if (ci.hadronicEnergy < minTracklessHadEnergy)
                minTracklessHadEnergy = ci.hadronicEnergy;
            if (ci.innerLayer < minDInner)
                minDInner = ci.innerLayer;
            if (ci.innerLayer > maxDInner)
                maxDInner = ci.innerLayer;
            if (ci.outerLayer > maxDOuter)
                maxDOuter = ci.outerLayer;
        }
        if ((ci.trackEnergySum > 0.f) && (ci.sigmaE < std::numeric_limits<float>::epsilon()))
            anySigmaUnsafe = true;
    }

    const unsigned int maxParentInnerAllowed(maxDInner + m_nGenericDistanceLayers);
    for (size_t k = 0; k < nClusters; ++k)
    {
        const ClusterMergeInfo &ci(m_infos[k]);
        const uint8_t sigmaSafe(((ci.trackEnergySum > 0.f) && (ci.sigmaE < std::numeric_limits<float>::epsilon())) ? 0u : 1u);
        const float maxDE(ComputeMaxDaughterEnergy(ci.trackEnergySum, ci.hadronicEnergy,
            ci.sigmaE, ci.chi0Sq, m_maxTrackClusterChi, m_maxTrackClusterDChi2));

        uint8_t isActive(1u);
        if ((minTracklessHadEnergy >= 0.f) && (0u != sigmaSafe) && (maxDE < minTracklessHadEnergy))
        {
            isActive = 0u;
        }
        else if ((ci.outerLayer < minDInner) || (ci.innerLayer > maxParentInnerAllowed))
        {
            isActive = 0u;
        }
        else if ((maxDInner < m_minClusterInnerLayer) && (ci.innerLayer < m_minClusterInnerLayer))
        {
            isActive = 0u;
        }
        else if (((static_cast<int>(ci.outerLayer) - static_cast<int>(minDInner)) < m_minLayerSpan) ||
                 ((static_cast<int>(maxDOuter) - static_cast<int>(ci.innerLayer)) < m_minLayerSpan))
        {
            isActive = 0u;
        }

        m_parentFilters[k] = ParentLayerFilter{ci.innerLayer, ci.outerLayer, 0u, maxDE, isActive, 0u, sigmaSafe};
    }

    const bool useSpatialIndex((nClusters >= 32u) && !anySigmaUnsafe);
    if (useSpatialIndex)
    {
        float rMinGlobal(std::numeric_limits<float>::max());
        for (size_t k = 0; k < nClusters; ++k)
        {
            if ((0u == m_parentFilters[k].active) && m_infos[k].hasTracks)
                continue;

            this->EnsureParentGeom(m_infos[k], true);
            if (m_infos[k].minHitR < rMinGlobal)
                rMinGlobal = m_infos[k].minHitR;
        }

        m_spatialIndex.Init(nClusters, m_nGenericDistanceLayers);
        for (size_t k = 0; k < nClusters; ++k)
        {
            ClusterMergeInfo &ci(m_infos[k]);
            if (ci.geomValid)
            {
                if ((rMinGlobal > (2.f * ci.maxRho)) && (ci.minMarginR > 1.f))
                {
                    const float uPad(1.12f * (ci.maxRho / rMinGlobal) + 1.5e-3f);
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
            }
            if (0u != m_parentFilters[k].active)
                m_spatialIndex.InsertCluster(k, ci);
        }
    }

    std::vector<std::size_t> pendingCanMerge;

    for (int i = static_cast<int>(nClusters) - 1; i >= 0; --i)
    {
        ClusterMergeInfo &dInfo(m_infos[static_cast<size_t>(i)]);
        const Cluster *const pDaughterCluster(dInfo.pCluster);

        if ((NULL == pDaughterCluster) || dInfo.hasTracks || (2u == dInfo.canMergeState))
            continue;

        if ((0u == dInfo.canMergeState) && !this->EnsureCanMerge(dInfo))
        {
            m_parentFilters[static_cast<size_t>(i)].active = 0u;
            if (useSpatialIndex)
                m_spatialIndex.RemoveCluster(static_cast<size_t>(i));
            continue;
        }

        // The reference parent loop of this daughter calls CanMergeCluster for every remaining cluster, so clusters enlarged
        // by an earlier merge get their photon-id cache filled here, and only here.
        if (!pendingCanMerge.empty())
        {
            for (std::size_t pendIdx = 0u, nPend = pendingCanMerge.size(); pendIdx < nPend; ++pendIdx)
            {
                ClusterMergeInfo &pendInfo(m_infos[pendingCanMerge[pendIdx]]);
                if ((NULL != pendInfo.pCluster) && (0u == pendInfo.canMergeState))
                    (void)this->EnsureCanMerge(pendInfo);
            }
            pendingCanMerge.clear();
        }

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
            const size_t capNeed(static_cast<size_t>(pDaughterCluster->GetNCaloHits()) + 16u);
            m_daughterHeadX.clear();
            m_daughterHeadY.clear();
            m_daughterHeadZ.clear();
            m_daughterHeadX.reserve(capNeed);
            m_daughterHeadY.reserve(capNeed);
            m_daughterHeadZ.reserve(capNeed);
            m_daughterSlotOffsets.resize(nExamSlots + 1u);

            float headSumX(0.f), headSumY(0.f), headSumZ(0.f);
            float hMinX(std::numeric_limits<float>::max()), hMinY(hMinX), hMinZ(hMinX);
            float hMaxX(-hMinX), hMaxY(-hMinX), hMaxZ(-hMinX);
            unsigned int filledSlot(0u);

            if (dInfo.geomValid)
            {
                const float *const dPx(m_pPosX.data() + dInfo.hitPoolOffset);
                const float *const dPy(m_pPosY.data() + dInfo.hitPoolOffset);
                const float *const dPz(m_pPosZ.data() + dInfo.hitPoolOffset);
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
                        m_daughterSlotOffsets[filledSlot++] = static_cast<uint32_t>(m_daughterHeadX.size());

                    for (uint32_t hi = hb; hi < he; ++hi)
                    {
                        const float px(dPx[hi]), py(dPy[hi]), pz(dPz[hi]);
                        m_daughterHeadX.push_back(px);
                        m_daughterHeadY.push_back(py);
                        m_daughterHeadZ.push_back(pz);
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
                            m_daughterSlotOffsets[filledSlot++] = static_cast<uint32_t>(m_daughterHeadX.size());

                        for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
                        {
                            const CartesianVector &pos((*hIter)->GetPositionVector());
                            const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
                            m_daughterHeadX.push_back(px);
                            m_daughterHeadY.push_back(py);
                            m_daughterHeadZ.push_back(pz);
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

            const unsigned int nHeadHits(static_cast<unsigned int>(m_daughterHeadX.size()));
            while (filledSlot <= nExamSlots)
                m_daughterSlotOffsets[filledSlot++] = nHeadHits;

            if (0u == nHeadHits)
                return false;

            const float hx0(m_daughterHeadX[0]), hy0(m_daughterHeadY[0]), hz0(m_daughterHeadZ[0]);
            for (unsigned int pad = 0u; pad < 8u; ++pad)
            {
                m_daughterHeadX.push_back(hx0);
                m_daughterHeadY.push_back(hy0);
                m_daughterHeadZ.push_back(hz0);
            }

            dHeadMinX = hMinX; dHeadMaxX = hMaxX;
            dHeadMinY = hMinY; dHeadMaxY = hMaxY;
            dHeadMinZ = hMinZ; dHeadMaxZ = hMaxZ;

            const float invN(1.f / static_cast<float>(nHeadHits));
            const float hcx(headSumX * invN), hcy(headSumY * invN), hcz(headSumZ * invN);
            headCentre = CartesianVector(hcx, hcy, hcz);

            const float *const dhx(m_daughterHeadX.data());
            const float *const dhy(m_daughterHeadY.data());
            const float *const dhz(m_daughterHeadZ.data());

            const __m256 vHcx(_mm256_set1_ps(hcx));
            const __m256 vHcy(_mm256_set1_ps(hcy));
            const __m256 vHcz(_mm256_set1_ps(hcz));
            __m256 vMaxHeadD2(_mm256_setzero_ps());

            bool uAllFallback(false);
            __m256 vHuMinX(_mm256_set1_ps(2.f)), vHuMaxX(_mm256_set1_ps(-2.f));
            __m256 vHuMinY(_mm256_set1_ps(2.f)), vHuMaxY(_mm256_set1_ps(-2.f));
            __m256 vHuMinZ(_mm256_set1_ps(2.f)), vHuMaxZ(_mm256_set1_ps(-2.f));
            const __m256 vOne(_mm256_set1_ps(1.f));
            const __m256 v1e6(_mm256_set1_ps(1.e-6f));

            for (unsigned int hi = 0u; hi < nHeadHits; hi += 8u)
            {
                const __m256 px(_mm256_loadu_ps(dhx + hi));
                const __m256 py(_mm256_loadu_ps(dhy + hi));
                const __m256 pz(_mm256_loadu_ps(dhz + hi));

                const __m256 dx(_mm256_sub_ps(vHcx, px));
                const __m256 dy(_mm256_sub_ps(vHcy, py));
                const __m256 dz(_mm256_sub_ps(vHcz, pz));
                const __m256 d2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz)));
                vMaxHeadD2 = _mm256_max_ps(vMaxHeadD2, d2);

                if (useSpatialIndex && !uAllFallback)
                {
                    const __m256 rSq(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(px, px), _mm256_mul_ps(py, py)), _mm256_mul_ps(pz, pz)));
                    if (0xFF != _mm256_movemask_ps(_mm256_cmp_ps(rSq, v1e6, _CMP_GT_OQ)))
                    {
                        uAllFallback = true;
                    }
                    else
                    {
                        const __m256 invR(_mm256_div_ps(vOne, _mm256_sqrt_ps(rSq)));
                        const __m256 nx(_mm256_mul_ps(px, invR));
                        const __m256 ny(_mm256_mul_ps(py, invR));
                        const __m256 nz(_mm256_mul_ps(pz, invR));
                        vHuMinX = _mm256_min_ps(vHuMinX, nx);
                        vHuMaxX = _mm256_max_ps(vHuMaxX, nx);
                        vHuMinY = _mm256_min_ps(vHuMinY, ny);
                        vHuMaxY = _mm256_max_ps(vHuMaxY, ny);
                        vHuMinZ = _mm256_min_ps(vHuMinZ, nz);
                        vHuMaxZ = _mm256_max_ps(vHuMaxZ, nz);
                    }
                }
            }

            if (useSpatialIndex && !uAllFallback)
            {
                dUMinX = HorizontalMin256(vHuMinX); dUMaxX = HorizontalMax256(vHuMaxX);
                dUMinY = HorizontalMin256(vHuMinY); dUMaxY = HorizontalMax256(vHuMaxY);
                dUMinZ = HorizontalMin256(vHuMinZ); dUMaxZ = HorizontalMax256(vHuMaxZ);
            }
            else
            {
                dUMinX = -2.f; dUMaxX = 2.f;
                dUMinY = -2.f; dUMaxY = 2.f;
                dUMinZ = -2.f; dUMaxZ = 2.f;
            }

            headRadius = std::sqrt(HorizontalMax256(vMaxHeadD2));
            return true;
        };

        int bestParentIdx(-1);
        float bestParentHadronicEnergy(0.f);
        float minGenericDistance(m_maxGenericDistance);

        auto evalCandidateParent = [&](const size_t j) -> StatusCode
        {
            ParentLayerFilter &pf(m_parentFilters[j]);
            if ((0u == pf.active) || (i == static_cast<int>(j)))
                return STATUS_CODE_SUCCESS;

            if (daughterHadronicEnergy > pf.maxDaughterE)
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
            if (2u == pInfo.canMergeState)
                return STATUS_CODE_SUCCESS;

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
                if (pInfo.sigmaE < std::numeric_limits<float>::epsilon())
                {
                    if ((0u == pInfo.canMergeState) && !this->EnsureCanMerge(pInfo))
                    {
                        pf.active = 0u;
                        if (useSpatialIndex)
                            m_spatialIndex.RemoveCluster(j);
                        return STATUS_CODE_SUCCESS;
                    }
                    return STATUS_CODE_FAILURE;
                }

                const float clusterEnergySum(daughterHadronicEnergy + parentHadronicEnergy);
                const float chi((clusterEnergySum - pInfo.trackEnergySum) / pInfo.sigmaE);

                if ((chi > m_maxTrackClusterChi) || ((chi * chi - pInfo.chi0Sq) > m_maxTrackClusterDChi2))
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
            const ParentLayerBox *const pLayerBoxes(m_parentLayerBoxPool.data() + pInfo.layerBoxBase);

            float wMinX(std::numeric_limits<float>::max()), wMinY(wMinX), wMinZ(wMinX);
            float wMaxX(-wMinX), wMaxY(-wMinX), wMaxZ(-wMinX);

            for (unsigned int l = actualStart; l <= actualEnd; ++l)
            {
                const ParentLayerBox &lb(pLayerBoxes[l - parentInnerLayer]);
                if (lb.minX < wMinX) wMinX = lb.minX;
                if (lb.maxX > wMaxX) wMaxX = lb.maxX;
                if (lb.minY < wMinY) wMinY = lb.minY;
                if (lb.maxY > wMaxY) wMaxY = lb.maxY;
                if (lb.minZ < wMinZ) wMinZ = lb.minZ;
                if (lb.maxZ > wMaxZ) wMaxZ = lb.maxZ;
            }

            if (wMinX > wMaxX)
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

            float genericDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != this->GetGenericDistanceBetweenClusters(pInfo, headCentre, headRadius,
                dHeadMinX, dHeadMinY, dHeadMinZ, dHeadMaxX, dHeadMaxY, dHeadMaxZ, minExamLayer, maxExamLayer,
                m_daughterHeadX.data(), m_daughterHeadY.data(), m_daughterHeadZ.data(), m_daughterSlotOffsets.data(),
                startLayer, endLayer, minGenericDistance, genericDistance))
            {
                return STATUS_CODE_SUCCESS;
            }

            if ((genericDistance < minGenericDistance) ||
                ((genericDistance == minGenericDistance) && (parentHadronicEnergy > bestParentHadronicEnergy)))
            {
                if (0u == pInfo.canMergeState)
                {
                    if (!this->EnsureCanMerge(pInfo))
                    {
                        pf.active = 0u;
                        if (useSpatialIndex)
                            m_spatialIndex.RemoveCluster(j);
                        return STATUS_CODE_SUCCESS;
                    }
                }

                if (!pInfo.showerStartValid)
                {
                    pInfo.showerStartLayer = pParentCluster->GetShowerStartLayer(this->GetPandora());
                    pInfo.showerStartValid = true;
                    pf.showerStartLayer = pInfo.showerStartLayer;
                    pf.showerStartValid = 1u;
                }

                if ((static_cast<int>(daughterInnerLayer) - static_cast<int>(pInfo.showerStartLayer)) < m_minShowerLayerSpan)
                    return STATUS_CODE_SUCCESS;

                minGenericDistance = genericDistance;
                bestParentIdx = static_cast<int>(j);
                bestParentHadronicEnergy = parentHadronicEnergy;
            }

            return STATUS_CODE_SUCCESS;
        };

        if (useSpatialIndex)
        {
            const std::size_t lSlot(static_cast<std::size_t>(SpatialBitsetIndex::ClampLayer(static_cast<int>(startLayer))));
            const uint16_t wLo(m_spatialIndex.m_layerWordLo[lSlot]);
            const uint16_t wHi(m_spatialIndex.m_layerWordHi[lSlot]);
            if (wLo > wHi)
                continue;

            if (!buildDaughterHead())
                continue;

            const std::size_t nWords(m_spatialIndex.m_nWords);
            const int xLo(SpatialBitsetIndex::SlabUnit(dUMinX)), xHi(SpatialBitsetIndex::SlabUnit(dUMaxX));
            const int yLo(SpatialBitsetIndex::SlabUnit(dUMinY)), yHi(SpatialBitsetIndex::SlabUnit(dUMaxY));
            const int zLo(SpatialBitsetIndex::SlabUnit(dUMinZ)), zHi(SpatialBitsetIndex::SlabUnit(dUMaxZ));

            const uint64_t *const lRow(&m_spatialIndex.m_layerSlabs[lSlot * nWords]);
            const uint64_t *const xSlabs(m_spatialIndex.m_xSlabs.data());
            const uint64_t *const ySlabs(m_spatialIndex.m_ySlabs.data());
            const uint64_t *const zSlabs(m_spatialIndex.m_zSlabs.data());

            for (std::size_t w = static_cast<std::size_t>(wLo); w <= static_cast<std::size_t>(wHi); w += 4u)
            {
                __m256i vM(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(lRow + w)));
                if (_mm256_testz_si256(vM, vM))
                    continue;

                __m256i vMx(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xSlabs + static_cast<std::size_t>(xLo) * nWords + w)));
                for (int s = xLo + 1; s <= xHi; ++s)
                    vMx = _mm256_or_si256(vMx, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xSlabs + static_cast<std::size_t>(s) * nWords + w)));
                vM = _mm256_and_si256(vM, vMx);
                if (_mm256_testz_si256(vM, vM))
                    continue;

                __m256i vMy(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(ySlabs + static_cast<std::size_t>(yLo) * nWords + w)));
                for (int s = yLo + 1; s <= yHi; ++s)
                    vMy = _mm256_or_si256(vMy, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ySlabs + static_cast<std::size_t>(s) * nWords + w)));
                vM = _mm256_and_si256(vM, vMy);
                if (_mm256_testz_si256(vM, vM))
                    continue;

                __m256i vMz(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(zSlabs + static_cast<std::size_t>(zLo) * nWords + w)));
                for (int s = zLo + 1; s <= zHi; ++s)
                    vMz = _mm256_or_si256(vMz, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(zSlabs + static_cast<std::size_t>(s) * nWords + w)));
                vM = _mm256_and_si256(vM, vMz);
                if (_mm256_testz_si256(vM, vM))
                    continue;

                alignas(32) uint64_t mWords[4];
                _mm256_store_si256(reinterpret_cast<__m256i *>(mWords), vM);
                for (std::size_t sub = 0u; sub < 4u; ++sub)
                {
                    uint64_t m(mWords[sub]);
                    const std::size_t baseIdx((w + sub) << 6u);
                    while (0ULL != m)
                    {
                        const int bit(__builtin_ctzll(m));
                        m &= (m - 1ULL);
                        const std::size_t j(baseIdx + static_cast<std::size_t>(bit));
                        const StatusCode sc(evalCandidateParent(j));
                        if (STATUS_CODE_FAILURE == sc)
                            return STATUS_CODE_FAILURE;
                    }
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

        if (this->IsClusterFragment(bestPInfo, dInfo, cachedBField, bFieldValid))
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

            // CanMergeCluster of the enlarged parent is evaluated when the next daughter reaches its parent loop (see above)
            bestPInfo = ClusterMergeInfo(pBestParentCluster, hadronicEnergyResolution, 0u);
            pendingCanMerge.push_back(static_cast<std::size_t>(bestParentIdx));
            if (hadBothSwept)
            {
                bestPInfo.uMinX = mergedUMinX; bestPInfo.uMaxX = mergedUMaxX;
                bestPInfo.uMinY = mergedUMinY; bestPInfo.uMaxY = mergedUMaxY;
                bestPInfo.uMinZ = mergedUMinZ; bestPInfo.uMaxZ = mergedUMaxZ;
                bestPInfo.sweptValid = true;
            }

            uint8_t sigmaSafe(1u);
            if ((bestPInfo.trackEnergySum > 0.f) && (bestPInfo.sigmaE < std::numeric_limits<float>::epsilon()))
                sigmaSafe = 0u;

            const float bestMaxDE(ComputeMaxDaughterEnergy(bestPInfo.trackEnergySum, bestPInfo.hadronicEnergy,
                bestPInfo.sigmaE, bestPInfo.chi0Sq, m_maxTrackClusterChi, m_maxTrackClusterDChi2));
            uint8_t bestIsActive(1u);
            if ((minTracklessHadEnergy >= 0.f) && (0u != sigmaSafe) && (bestMaxDE < minTracklessHadEnergy))
                bestIsActive = 0u;

            m_parentFilters[static_cast<size_t>(bestParentIdx)] = ParentLayerFilter{
                bestPInfo.innerLayer, bestPInfo.outerLayer, 0u, bestMaxDE, bestIsActive, 0u, sigmaSafe};

            if (useSpatialIndex)
            {
                if (0u == bestIsActive)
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

    // Clusters enlarged after the last daughter that reached its parent loop keep an empty photon-id cache, as in the
    // reference implementation: no flush here.

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ProximityBasedMergingAlgorithm::GetGenericDistanceBetweenClusters(const ClusterMergeInfo &pInfo,
    const CartesianVector &headCentre, const float headRadius,
    const float dHeadMinX, const float dHeadMinY, const float dHeadMinZ,
    const float dHeadMaxX, const float dHeadMaxY, const float dHeadMaxZ,
    const unsigned int minExamLayer, const unsigned int maxExamLayer,
    const float *const daughterHeadX, const float *const daughterHeadY, const float *const daughterHeadZ,
    const uint32_t *const daughterSlotOffsets,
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

    const float *const pPosX(m_pPosX.data() + pInfo.hitPoolOffset);
    const float *const pPosY(m_pPosY.data() + pInfo.hitPoolOffset);
    const float *const pPosZ(m_pPosZ.data() + pInfo.hitPoolOffset);
    const float *const pDirX(m_pDirX.data() + pInfo.hitPoolOffset);
    const float *const pDirY(m_pDirY.data() + pInfo.hitPoolOffset);
    const float *const pDirZ(m_pDirZ.data() + pInfo.hitPoolOffset);
    const uint32_t *const pLayerOffsets(m_parentLayerOffsetsPool.data() + pInfo.layerOffsetBase);
    const ParentLayerBox *const pLayerBoxes(m_parentLayerBoxPool.data() + pInfo.layerBoxBase);

    const __m256 vSignMask(_mm256_set1_ps(-0.f));
    const __m256 vHeadCx(_mm256_set1_ps(headCentre.GetX()));
    const __m256 vHeadCy(_mm256_set1_ps(headCentre.GetY()));
    const __m256 vHeadCz(_mm256_set1_ps(headCentre.GetZ()));
    const __m256 vMaxHeadPar(_mm256_set1_ps(maxHeadParallel));
    const __m256 vMaxPar(_mm256_set1_ps(m_maxParallelDistance));
    __m256 vMinDistSqBound(_mm256_set1_ps(minDistanceSqBound));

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

        uint32_t pBase(pBegin);
        uint32_t pRem(pEnd - pBegin);
        while (pRem > 0u)
        {
            const uint32_t pStep((pRem >= 8u) ? 8u : pRem);
            const uint32_t pLaneMask((8u == pStep) ? 0xFFu : ((1u << pStep) - 1u));

            const __m256 pxP(_mm256_loadu_ps(pPosX + pBase));
            const __m256 pyP(_mm256_loadu_ps(pPosY + pBase));
            const __m256 pzP(_mm256_loadu_ps(pPosZ + pBase));
            const __m256 uxP(_mm256_loadu_ps(pDirX + pBase));
            const __m256 uyP(_mm256_loadu_ps(pDirY + pBase));
            const __m256 uzP(_mm256_loadu_ps(pDirZ + pBase));

            const __m256 hdx(_mm256_sub_ps(pxP, vHeadCx));
            const __m256 hdy(_mm256_sub_ps(pyP, vHeadCy));
            const __m256 hdz(_mm256_sub_ps(pzP, vHeadCz));

            const __m256 hDot(_mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(uxP, hdx), _mm256_mul_ps(uyP, hdy)),
                _mm256_mul_ps(uzP, hdz)));
            const __m256 hAbsDot(_mm256_andnot_ps(vSignMask, hDot));

            const __m256 hcx(_mm256_sub_ps(_mm256_mul_ps(uyP, hdz), _mm256_mul_ps(hdy, uzP)));
            const __m256 hcy(_mm256_sub_ps(_mm256_mul_ps(uzP, hdx), _mm256_mul_ps(hdz, uxP)));
            const __m256 hcz(_mm256_sub_ps(_mm256_mul_ps(uxP, hdy), _mm256_mul_ps(hdx, uyP)));
            const __m256 hCrossSq(_mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(hcx, hcx), _mm256_mul_ps(hcy, hcy)),
                _mm256_mul_ps(hcz, hcz)));

            const float maxHeadPerpInit(activePerpCap + headRadiusScaled);
            const __m256 vMaxHeadPerpSq(_mm256_set1_ps(maxHeadPerpInit * maxHeadPerpInit));

            const __m256 mHead(_mm256_and_ps(
                _mm256_cmp_ps(hAbsDot, vMaxHeadPar, _CMP_LE_OQ),
                _mm256_cmp_ps(hCrossSq, vMaxHeadPerpSq, _CMP_LE_OQ)));

            unsigned int maskP(static_cast<unsigned int>(_mm256_movemask_ps(mHead)) & pLaneMask);
            while (0u != maskP)
            {
                const int laneP(__builtin_ctz(maskP));
                maskP &= (maskP - 1u);
                const uint32_t pi(pBase + static_cast<uint32_t>(laneP));

                const __m256 vPx(_mm256_set1_ps(pPosX[pi]));
                const __m256 vPy(_mm256_set1_ps(pPosY[pi]));
                const __m256 vPz(_mm256_set1_ps(pPosZ[pi]));
                const __m256 vUx(_mm256_set1_ps(pDirX[pi]));
                const __m256 vUy(_mm256_set1_ps(pDirY[pi]));
                const __m256 vUz(_mm256_set1_ps(pDirZ[pi]));

                uint32_t dBase(dBegin);
                uint32_t dRem(dEnd - dBegin);
                while (dRem > 0u)
                {
                    const uint32_t dStep((dRem >= 8u) ? 8u : dRem);
                    const uint32_t dLaneMask((8u == dStep) ? 0xFFu : ((1u << dStep) - 1u));

                    const __m256 dhx(_mm256_loadu_ps(daughterHeadX + dBase));
                    const __m256 dhy(_mm256_loadu_ps(daughterHeadY + dBase));
                    const __m256 dhz(_mm256_loadu_ps(daughterHeadZ + dBase));

                    const __m256 dx(_mm256_sub_ps(vPx, dhx));
                    const __m256 dy(_mm256_sub_ps(vPy, dhy));
                    const __m256 dz(_mm256_sub_ps(vPz, dhz));

                    const __m256 dot(_mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(vUx, dx), _mm256_mul_ps(vUy, dy)),
                        _mm256_mul_ps(vUz, dz)));
                    const __m256 absDot(_mm256_andnot_ps(vSignMask, dot));
                    const __m256 mPar(_mm256_cmp_ps(absDot, vMaxPar, _CMP_LT_OQ));

                    const __m256 cx(_mm256_sub_ps(_mm256_mul_ps(vUy, dz), _mm256_mul_ps(dy, vUz)));
                    const __m256 cy(_mm256_sub_ps(_mm256_mul_ps(vUz, dx), _mm256_mul_ps(dz, vUx)));
                    const __m256 cz(_mm256_sub_ps(_mm256_mul_ps(vUx, dy), _mm256_mul_ps(dx, vUy)));
                    const __m256 perpSq(_mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(cx, cx), _mm256_mul_ps(cy, cy)),
                        _mm256_mul_ps(cz, cz)));

                    const __m256 mPerp(_mm256_cmp_ps(perpSq, vMinDistSqBound, _CMP_LE_OQ));
                    unsigned int maskD(static_cast<unsigned int>(_mm256_movemask_ps(_mm256_and_ps(mPar, mPerp))) & dLaneMask);

                    if (0u != maskD)
                    {
                        const __m256 perpVec(_mm256_sqrt_ps(perpSq));
                        alignas(32) float perpArr[8];
                        _mm256_store_ps(perpArr, perpVec);
                        do
                        {
                            const int laneD(__builtin_ctz(maskD));
                            maskD &= (maskD - 1u);
                            const float perpendicularDistance(perpArr[laneD]);
                            if (perpendicularDistance < minDistance)
                            {
                                distanceFound = true;
                                minDistance = perpendicularDistance;
                                if (perpendicularDistance < activePerpCap)
                                {
                                    activePerpCap = perpendicularDistance;
                                    const float b(perpendicularDistance * 1.0001f + 1e-4f);
                                    minDistanceSqBound = b * b;
                                    vMinDistSqBound = _mm256_set1_ps(minDistanceSqBound);
                                }
                            }
                        }
                        while (0u != maskD);
                    }

                    dBase += dStep;
                    dRem -= dStep;
                }
            }

            pBase += pStep;
            pRem -= pStep;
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

    float dMinX(std::numeric_limits<float>::max()), dMinY(dMinX), dMinZ(dMinX);
    float dMaxX(-dMinX), dMaxY(-dMinX), dMaxZ(-dMinX);
    const float *dxPtr(nullptr);
    const float *dyPtr(nullptr);
    const float *dzPtr(nullptr);
    size_t nD(0u);

    if (dInfo.geomValid)
    {
        const uint32_t *const dOffsets(m_parentLayerOffsetsPool.data() + dInfo.layerOffsetBase);
        const ParentLayerBox *const dBoxes(m_parentLayerBoxPool.data() + dInfo.layerBoxBase);
        const unsigned int dSlots((dInfo.outerLayer >= dInfo.innerLayer) ? (dInfo.outerLayer - dInfo.innerLayer + 1u) : 0u);
        nD = (dSlots > 0u) ? static_cast<size_t>(dOffsets[dSlots]) : 0u;
        dxPtr = m_pPosX.data() + dInfo.hitPoolOffset;
        dyPtr = m_pPosY.data() + dInfo.hitPoolOffset;
        dzPtr = m_pPosZ.data() + dInfo.hitPoolOffset;
        for (unsigned int s = 0u; s < dSlots; ++s)
        {
            if (dOffsets[s] == dOffsets[s + 1u])
                continue;
            const ParentLayerBox &lb(dBoxes[s]);
            if (lb.minX < dMinX) dMinX = lb.minX;
            if (lb.maxX > dMaxX) dMaxX = lb.maxX;
            if (lb.minY < dMinY) dMinY = lb.minY;
            if (lb.maxY > dMaxY) dMaxY = lb.maxY;
            if (lb.minZ < dMinZ) dMinZ = lb.minZ;
            if (lb.maxZ > dMaxZ) dMaxZ = lb.maxZ;
        }
    }
    else
    {
        m_daughterScratchX.clear();
        m_daughterScratchY.clear();
        m_daughterScratchZ.clear();
        m_daughterScratchX.reserve(nTotalDaughterHits);
        m_daughterScratchY.reserve(nTotalDaughterHits);
        m_daughterScratchZ.reserve(nTotalDaughterHits);

        const OrderedCaloHitList &ohlD(pDaughterCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator lIter = ohlD.begin(), lIterEnd = ohlD.end(); lIter != lIterEnd; ++lIter)
        {
            for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
            {
                const CartesianVector &pos((*hIter)->GetPositionVector());
                const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
                m_daughterScratchX.push_back(px);
                m_daughterScratchY.push_back(py);
                m_daughterScratchZ.push_back(pz);
                if (px < dMinX) dMinX = px;
                if (px > dMaxX) dMaxX = px;
                if (py < dMinY) dMinY = py;
                if (py > dMaxY) dMaxY = py;
                if (pz < dMinZ) dMinZ = pz;
                if (pz > dMaxZ) dMaxZ = pz;
            }
        }
        nD = m_daughterScratchX.size();
        dxPtr = m_daughterScratchX.data();
        dyPtr = m_daughterScratchY.data();
        dzPtr = m_daughterScratchZ.data();
    }

    if (0u == nD)
        return ((0.f - m_minCloseHitFraction) > std::numeric_limits<float>::epsilon());

    const float pad(m_closeHitThreshold * 1.0002f + 1e-2f);
    dMinX -= pad; dMaxX += pad;
    dMinY -= pad; dMaxY += pad;
    dMinZ -= pad; dMaxZ += pad;

    const float distThresh2(m_closeHitThreshold * m_closeHitThreshold);
    const __m256 vDistThresh2(_mm256_set1_ps(distThresh2));
    const float invDenom(1.f / static_cast<float>(nTotalDaughterHits));
    const float eps(std::numeric_limits<float>::epsilon());

    if (bestPInfo.geomValid && (nD <= 16u))
    {
        const float *const pPx(m_pPosX.data() + bestPInfo.hitPoolOffset);
        const float *const pPy(m_pPosY.data() + bestPInfo.hitPoolOffset);
        const float *const pPz(m_pPosZ.data() + bestPInfo.hitPoolOffset);
        const uint32_t *const pOffsets(m_parentLayerOffsetsPool.data() + bestPInfo.layerOffsetBase);
        const ParentLayerBox *const pBoxes(m_parentLayerBoxPool.data() + bestPInfo.layerBoxBase);
        const unsigned int pSlots((bestPInfo.outerLayer >= bestPInfo.innerLayer) ? (bestPInfo.outerLayer - bestPInfo.innerLayer + 1u) : 0u);

        uint32_t unmatched((1u << nD) - 1u);
        unsigned int nCloseHits(0u);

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

            uint32_t m(unmatched);
            while (0u != m)
            {
                const int di(__builtin_ctz(m));
                m &= (m - 1u);

                const __m256 vDx(_mm256_set1_ps(dxPtr[di]));
                const __m256 vDy(_mm256_set1_ps(dyPtr[di]));
                const __m256 vDz(_mm256_set1_ps(dzPtr[di]));

                uint32_t pj(hb);
                while (pj < he)
                {
                    const uint32_t rem(he - pj);
                    const uint32_t laneMask((rem >= 8u) ? 0xFFu : ((1u << rem) - 1u));

                    const __m256 px(_mm256_loadu_ps(pPx + pj));
                    const __m256 py(_mm256_loadu_ps(pPy + pj));
                    const __m256 pz(_mm256_loadu_ps(pPz + pj));

                    const __m256 rx(_mm256_sub_ps(vDx, px));
                    const __m256 ry(_mm256_sub_ps(vDy, py));
                    const __m256 rz(_mm256_sub_ps(vDz, pz));
                    const __m256 d2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rx, rx), _mm256_mul_ps(ry, ry)), _mm256_mul_ps(rz, rz)));

                    if (0u != (static_cast<unsigned int>(_mm256_movemask_ps(_mm256_cmp_ps(d2, vDistThresh2, _CMP_LT_OQ))) & laneMask))
                    {
                        unmatched &= ~(1u << di);
                        ++nCloseHits;
                        if (((static_cast<float>(nCloseHits) * invDenom) - m_minCloseHitFraction) > eps)
                            return true;
                        break;
                    }
                    pj += 8u;
                }
            }
        }

        return (((static_cast<float>(nCloseHits) * invDenom) - m_minCloseHitFraction) > eps);
    }

    m_parentCloseScratchX.clear();
    m_parentCloseScratchY.clear();
    m_parentCloseScratchZ.clear();

    if (bestPInfo.geomValid)
    {
        const float *const pPx(m_pPosX.data() + bestPInfo.hitPoolOffset);
        const float *const pPy(m_pPosY.data() + bestPInfo.hitPoolOffset);
        const float *const pPz(m_pPosZ.data() + bestPInfo.hitPoolOffset);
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
                const float px(pPx[hi]), py(pPy[hi]), pz(pPz[hi]);
                if ((px >= dMinX) && (px <= dMaxX) &&
                    (py >= dMinY) && (py <= dMaxY) &&
                    (pz >= dMinZ) && (pz <= dMaxZ))
                {
                    m_parentCloseScratchX.push_back(px);
                    m_parentCloseScratchY.push_back(py);
                    m_parentCloseScratchZ.push_back(pz);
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
                const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
                if ((px >= dMinX) && (px <= dMaxX) &&
                    (py >= dMinY) && (py <= dMaxY) &&
                    (pz >= dMinZ) && (pz <= dMaxZ))
                {
                    m_parentCloseScratchX.push_back(px);
                    m_parentCloseScratchY.push_back(py);
                    m_parentCloseScratchZ.push_back(pz);
                }
            }
        }
    }

    const size_t nP(m_parentCloseScratchX.size());
    if (0u == nP)
        return ((0.f - m_minCloseHitFraction) > std::numeric_limits<float>::epsilon());

    for (size_t padIdx = 0u; padIdx < 8u; ++padIdx)
    {
        m_parentCloseScratchX.push_back(1.e30f);
        m_parentCloseScratchY.push_back(1.e30f);
        m_parentCloseScratchZ.push_back(1.e30f);
    }

    const float *const pxPtr(m_parentCloseScratchX.data());
    const float *const pyPtr(m_parentCloseScratchY.data());
    const float *const pzPtr(m_parentCloseScratchZ.data());

    unsigned int nCloseHits(0u);
    for (size_t di = 0u; di < nD; ++di)
    {
        const unsigned int maxPossibleClose(nCloseHits + static_cast<unsigned int>(nD - di));
        if (((static_cast<float>(maxPossibleClose) * invDenom) - m_minCloseHitFraction) <= eps)
            return false;

        const __m256 vDx(_mm256_set1_ps(dxPtr[di]));
        const __m256 vDy(_mm256_set1_ps(dyPtr[di]));
        const __m256 vDz(_mm256_set1_ps(dzPtr[di]));

        size_t pi(0u);
        while (pi < nP)
        {
            const size_t rem(nP - pi);
            const uint32_t laneMask((rem >= 8u) ? 0xFFu : ((1u << rem) - 1u));

            const __m256 px(_mm256_loadu_ps(pxPtr + pi));
            const __m256 py(_mm256_loadu_ps(pyPtr + pi));
            const __m256 pz(_mm256_loadu_ps(pzPtr + pi));

            const __m256 rx(_mm256_sub_ps(vDx, px));
            const __m256 ry(_mm256_sub_ps(vDy, py));
            const __m256 rz(_mm256_sub_ps(vDz, pz));
            const __m256 d2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rx, rx), _mm256_mul_ps(ry, ry)), _mm256_mul_ps(rz, rz)));

            if (0u != (static_cast<unsigned int>(_mm256_movemask_ps(_mm256_cmp_ps(d2, vDistThresh2, _CMP_LT_OQ))) & laneMask))
            {
                ++nCloseHits;
                if (((static_cast<float>(nCloseHits) * invDenom) - m_minCloseHitFraction) > eps)
                    return true;
                break;
            }
            pi += 8u;
        }
    }

    return (((static_cast<float>(nCloseHits) * invDenom) - m_minCloseHitFraction) > eps);
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ProximityBasedMergingAlgorithm::HasContactLayersFast(const ClusterMergeInfo &dInfo, const ClusterMergeInfo &bestPInfo) const
{
    const Cluster *const pDaughterCluster(dInfo.pCluster);
    const Cluster *const pParentCluster(bestPInfo.pCluster);

    if (!bestPInfo.geomValid)
    {
        float contactFraction(0.f);
        unsigned int nContactLayers(0u);
        const StatusCode sc(FragmentRemovalHelper::GetClusterContactDetails(pDaughterCluster, pParentCluster, m_clusterContactThreshold,
            nContactLayers, contactFraction));
        return ((STATUS_CODE_SUCCESS == sc) && ((contactFraction - m_minContactFraction) > std::numeric_limits<float>::epsilon()));
    }

    const unsigned int parentInner(bestPInfo.innerLayer);
    const unsigned int startLayer(std::max(dInfo.innerLayer, parentInner));
    const unsigned int endLayer(std::min(dInfo.outerLayer, bestPInfo.outerLayer));
    if (startLayer > endLayer)
        return false;

    const float *const pPx(m_pPosX.data() + bestPInfo.hitPoolOffset);
    const float *const pPy(m_pPosY.data() + bestPInfo.hitPoolOffset);
    const float *const pPz(m_pPosZ.data() + bestPInfo.hitPoolOffset);
    const uint32_t *const pOffsets(m_parentLayerOffsetsPool.data() + bestPInfo.layerOffsetBase);
    const ParentLayerBox *const pBoxes(m_parentLayerBoxPool.data() + bestPInfo.layerBoxBase);

    const OrderedCaloHitList &ohlD(pDaughterCluster->GetOrderedCaloHitList());
    unsigned int nLayersCompared(0u), nLayersInContact(0u);
    const float threshScale(1.5f * m_clusterContactThreshold);

    for (OrderedCaloHitList::const_iterator iterI = ohlD.begin(), iterIEnd = ohlD.end(); iterI != iterIEnd; ++iterI)
    {
        const unsigned int iLayer(iterI->first);
        if (iLayer < startLayer)
            continue;
        if (iLayer > endLayer)
            break;

        const unsigned int pSlot(iLayer - parentInner);
        const uint32_t hb(pOffsets[pSlot]);
        const uint32_t he(pOffsets[pSlot + 1u]);
        if (hb == he)
            continue;

        ++nLayersCompared;
        const ParentLayerBox &lb(pBoxes[pSlot]);

        for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
        {
            const CaloHit *const pHitI(*hitIterI);
            const CartesianVector &posI(pHitI->GetPositionVector());
            const float ix(posI.GetX()), iy(posI.GetY()), iz(posI.GetZ());
            const float separationCut((1.5f * pHitI->GetCellLengthScale()) * m_clusterContactThreshold);
            const float pad(separationCut * 1.0002f + 1.e-2f);

            if (((ix + pad) < lb.minX) || ((ix - pad) > lb.maxX) ||
                ((iy + pad) < lb.minY) || ((iy - pad) > lb.maxY) ||
                ((iz + pad) < lb.minZ) || ((iz - pad) > lb.maxZ))
            {
                continue;
            }

            const __m256 vSepCutSq(_mm256_set1_ps(separationCut * separationCut));
            const __m256 vIx(_mm256_set1_ps(ix));
            const __m256 vIy(_mm256_set1_ps(iy));
            const __m256 vIz(_mm256_set1_ps(iz));

            bool isLayerDone(false);
            uint32_t pj(hb);
            while (pj < he)
            {
                const uint32_t rem(he - pj);
                const uint32_t laneMask((rem >= 8u) ? 0xFFu : ((1u << rem) - 1u));

                const __m256 jx(_mm256_loadu_ps(pPx + pj));
                const __m256 jy(_mm256_loadu_ps(pPy + pj));
                const __m256 jz(_mm256_loadu_ps(pPz + pj));

                const __m256 dx(_mm256_sub_ps(vIx, jx));
                const __m256 dy(_mm256_sub_ps(vIy, jy));
                const __m256 dz(_mm256_sub_ps(vIz, jz));
                const __m256 d2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz)));

                if (0u != (static_cast<unsigned int>(_mm256_movemask_ps(_mm256_cmp_ps(d2, vSepCutSq, _CMP_LT_OQ))) & laneMask))
                {
                    ++nLayersInContact;
                    isLayerDone = true;
                    break;
                }
                pj += 8u;
            }

            if (isLayerDone)
                break;
        }
    }

    if (0u == nLayersCompared)
        return false;

    const float contactFraction(static_cast<float>(nLayersInContact) / static_cast<float>(nLayersCompared));
    (void)threshScale;
    return ((contactFraction - m_minContactFraction) > std::numeric_limits<float>::epsilon());
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ProximityBasedMergingAlgorithm::IsClusterFragment(const ClusterMergeInfo &bestPInfo, const ClusterMergeInfo &dInfo,
    float &cachedBField, bool &bFieldValid) const
{
    const Cluster *const pParentCluster(bestPInfo.pCluster);
    const Cluster *const pDaughterCluster(dInfo.pCluster);

    if (this->HasSufficientCloseHits(dInfo, bestPInfo))
        return true;

    if (this->HasContactLayersFast(dInfo, bestPInfo))
        return true;

    const TrackList &parentTrackList(pParentCluster->GetAssociatedTrackList());
    if (parentTrackList.empty())
        return false;

    if (!bFieldValid)
    {
        cachedBField = PandoraContentApi::GetPlugins(*this)->GetBFieldPlugin()->GetBField(CartesianVector(0.f, 0.f, 0.f));
        bFieldValid = true;
    }

    const unsigned int daughterInnerLayer(dInfo.innerLayer);
    const float daughterZCoordinate(pDaughterCluster->GetCentroid(daughterInnerLayer).GetZ());

    for (TrackList::const_iterator trackIter = parentTrackList.begin(), trackIterEnd = parentTrackList.end(); trackIter != trackIterEnd; ++trackIter)
    {
        const Track *const pTrack(*trackIter);
        const Helix helix(pTrack->GetTrackStateAtCalorimeter().GetPosition(), pTrack->GetTrackStateAtCalorimeter().GetMomentum(), pTrack->GetCharge(), cachedBField);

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
