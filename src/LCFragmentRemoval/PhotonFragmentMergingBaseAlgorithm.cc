/**
 *  @file   LCContent/src/LCFragmentRemoval/PhotonFragmentMergingBaseAlgorithm.cc
 *
 *  @brief  Implementation of the photon fragment merging algorithm base class.
 *
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "Helpers/ClusterFitHelper.h"

#include "LCFragmentRemoval/PhotonFragmentMergingBaseAlgorithm.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/FastClusterGeom.h"
#include "LCHelpers/FragmentRemovalHelper.h"
#include "LCHelpers/SortingHelper.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

using namespace pandora;

namespace lc_content
{

namespace
{
    struct PfmClusterCache
    {
        FastClusterGeom             m_geom;
        std::vector<float>          m_lEmEnergy;
        float                       m_emEnergyLeMaxLayer;
        bool                        m_hasInvalidCellScale;
        CartesianVector             m_emWeightedPos;
        int8_t                      m_emPosState;       // 1 = valid, -1 = throws NOT_FOUND
        mutable int8_t              m_crossedGapState;  // -1 = uncomputed, 0 = false, 1 = true, -2 = throws
        mutable int8_t              m_hasCosineZ;
        mutable float               m_cosineZ;

        PfmClusterCache() :
            m_emEnergyLeMaxLayer(0.f),
            m_hasInvalidCellScale(false),
            m_emWeightedPos(0.f, 0.f, 0.f),
            m_emPosState(-1),
            m_crossedGapState(-1),
            m_hasCosineZ(0),
            m_cosineZ(-std::numeric_limits<float>::max())
        {
        }

        void Build(const Cluster *const pCluster, const unsigned int maxProfileLayer)
        {
            m_geom.Build(pCluster);
            m_lEmEnergy.clear();
            m_emEnergyLeMaxLayer = 0.f;
            m_hasInvalidCellScale = false;
            m_emWeightedPos.SetValues(0.f, 0.f, 0.f);
            m_emPosState = -1;
            m_crossedGapState = -1;
            m_hasCosineZ = 0;

            if (0U == m_geom.m_actualHits)
                return;

            m_lEmEnergy.reserve(m_geom.m_actualHits);
            float energySum(0.f);
            CartesianVector weightedPosition(0.f, 0.f, 0.f);
            const float eps(std::numeric_limits<float>::epsilon());

            const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
            for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
            {
                const CaloHitList *const pCaloHitList(iter->second);
                if ((nullptr == pCaloHitList) || pCaloHitList->empty())
                    continue;

                const bool leMaxLayer(iter->first <= maxProfileLayer);
                for (CaloHitList::const_iterator hIter = pCaloHitList->begin(), hIterEnd = pCaloHitList->end(); hIter != hIterEnd; ++hIter)
                {
                    const CaloHit *const pCaloHit(*hIter);
                    const float emE(pCaloHit->GetElectromagneticEnergy());
                    m_lEmEnergy.push_back(emE);
                    if (leMaxLayer)
                        m_emEnergyLeMaxLayer += emE;
                    if (pCaloHit->GetCellLengthScale() < eps)
                        m_hasInvalidCellScale = true;

                    energySum += emE;
                    weightedPosition += pCaloHit->GetPositionVector() * emE;
                }
            }

            if (energySum >= eps)
            {
                m_emWeightedPos = (weightedPosition * (1.f / energySum));
                m_emPosState = 1;
            }
        }

        inline const CartesianVector &GetEMWeightedPosition() const
        {
            if (m_emPosState < 0)
                throw StatusCodeException(STATUS_CODE_NOT_FOUND);
            return m_emWeightedPos;
        }

        inline bool DoesClusterCrossGap(const Pandora &pandora, const int maxLayer) const
        {
            if (-1 == m_crossedGapState)
            {
                try
                {
                    const bool crossed(ClusterHelper::DoesClusterCrossGapRegion(pandora, m_geom.m_pCluster, 0, maxLayer));
                    m_crossedGapState = crossed ? 1 : 0;
                }
                catch (StatusCodeException &)
                {
                    m_crossedGapState = -2;
                    throw;
                }
            }
            else if (-2 == m_crossedGapState)
            {
                throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);
            }
            return (1 == m_crossedGapState);
        }

        inline float GetCosineZ() const
        {
            if (!m_hasCosineZ)
            {
                const ClusterFitResult &fitResult(m_geom.m_pCluster->GetFitToAllHitsResult());
                m_cosineZ = fitResult.IsFitSuccessful() ?
                    fitResult.GetDirection().GetCosOpeningAngle(CartesianVector(0.f, 0.f, 1.f)) :
                    -std::numeric_limits<float>::max();
                m_hasCosineZ = 1;
            }
            return m_cosineZ;
        }
    };

    struct PfmParentSoA
    {
        enum { N_SLABS = 64 };

        std::vector<unsigned int>   m_actualHits;
        std::vector<unsigned int>   m_innerLayer;
        std::vector<unsigned int>   m_outerLayer;
        std::vector<float>          m_minX;
        std::vector<float>          m_maxX;
        std::vector<float>          m_minY;
        std::vector<float>          m_maxY;
        std::vector<float>          m_minZ;
        std::vector<float>          m_maxZ;

        std::size_t                 m_nWords;
        bool                        m_useGrid;
        float                       m_padSep;
        std::vector<uint64_t>       m_xSlabs;
        std::vector<uint64_t>       m_ySlabs;
        std::vector<uint64_t>       m_zSlabs;

        PfmParentSoA() :
            m_nWords(0U),
            m_useGrid(false),
            m_padSep(0.f)
        {
        }

        static inline int SlabXY(const float v)
        {
            const int s(static_cast<int>(std::floor((v + 3200.f) * 0.01f)));
            return (s < 0) ? 0 : ((s >= static_cast<int>(N_SLABS)) ? (static_cast<int>(N_SLABS) - 1) : s);
        }

        static inline int SlabZ(const float z)
        {
            const int s(static_cast<int>(std::floor((z + 4800.f) * (1.f / 150.f))));
            return (s < 0) ? 0 : ((s >= static_cast<int>(N_SLABS)) ? (static_cast<int>(N_SLABS) - 1) : s);
        }

        void Init(const std::vector<PfmClusterCache> &caches, const float maxWeightedLayerSep)
        {
            const std::size_t n(caches.size());
            m_actualHits.resize(n);
            m_innerLayer.resize(n);
            m_outerLayer.resize(n);
            m_minX.resize(n);
            m_maxX.resize(n);
            m_minY.resize(n);
            m_maxY.resize(n);
            m_minZ.resize(n);
            m_maxZ.resize(n);

            m_nWords = (n + 63U) >> 6U;
            m_useGrid = (maxWeightedLayerSep >= 0.f) && (maxWeightedLayerSep < 1.e5f);
            m_padSep = m_useGrid ? ((maxWeightedLayerSep * 1.001f) + 1.f) : 0.f;

            if (m_useGrid)
            {
                m_xSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
                m_ySlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
                m_zSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
            }

            for (std::size_t i = 0U; i < n; ++i)
                this->SetEntryInitial(i, caches[i]);
        }

        inline void SetEntryInitial(const std::size_t idx, const PfmClusterCache &c)
        {
            m_actualHits[idx] = c.m_geom.m_actualHits;
            m_innerLayer[idx] = c.m_geom.m_innerLayer;
            m_outerLayer[idx] = c.m_geom.m_outerLayer;
            m_minX[idx] = c.m_geom.m_minX;
            m_maxX[idx] = c.m_geom.m_maxX;
            m_minY[idx] = c.m_geom.m_minY;
            m_maxY[idx] = c.m_geom.m_maxY;
            m_minZ[idx] = c.m_geom.m_minZ;
            m_maxZ[idx] = c.m_geom.m_maxZ;

            if (m_useGrid && (c.m_geom.m_actualHits > 0U))
            {
                const std::size_t w(idx >> 6U);
                const uint64_t bit(1ULL << (idx & 63U));
                const int xLo(SlabXY(m_minX[idx] - m_padSep)), xHi(SlabXY(m_maxX[idx] + m_padSep));
                const int yLo(SlabXY(m_minY[idx] - m_padSep)), yHi(SlabXY(m_maxY[idx] + m_padSep));
                const int zLo(SlabZ(m_minZ[idx] - m_padSep)), zHi(SlabZ(m_maxZ[idx] + m_padSep));

                for (int s = xLo; s <= xHi; ++s)
                    m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
                for (int s = yLo; s <= yHi; ++s)
                    m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
                for (int s = zLo; s <= zHi; ++s)
                    m_zSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
            }
        }

        inline void ClearEntry(const std::size_t idx)
        {
            m_actualHits[idx] = 0U;
            if (m_useGrid)
            {
                const std::size_t w(idx >> 6U);
                const uint64_t clr(~(1ULL << (idx & 63U)));
                for (int s = 0; s < static_cast<int>(N_SLABS); ++s)
                {
                    const std::size_t off(static_cast<std::size_t>(s) * m_nWords + w);
                    m_xSlabs[off] &= clr;
                    m_ySlabs[off] &= clr;
                    m_zSlabs[off] &= clr;
                }
            }
        }

        inline void UpdateEntry(const std::size_t idx, const PfmClusterCache &c)
        {
            this->ClearEntry(idx);
            this->SetEntryInitial(idx, c);
        }
    };

    /**
     *  @brief  Non-throwing O(L_P + L_D) exact SoA equivalent of
     *          FragmentRemovalHelper::GetEMEnergyWeightedLayerSeparation(pParentCluster, pDaughterCluster)
     */
    inline bool ComputeEMWeightedLayerSepFast(const PfmClusterCache &parentCache, const PfmClusterCache &daughterCache,
        float &weightedLayerSeparation)
    {
        const FastClusterGeom &geomI(parentCache.m_geom);
        const FastClusterGeom &geomJ(daughterCache.m_geom);

        const std::size_t nLI(geomI.m_layers.size());
        const std::size_t nLJ(geomJ.m_layers.size());
        if ((0U == nLI) || (0U == nLJ))
            return false;

        const FastLayerSpan *const layersI(&geomI.m_layers[0]);
        const FastLayerSpan *const layersJ(&geomJ.m_layers[0]);
        const float *const lxI(&geomI.m_lx[0]);
        const float *const lyI(&geomI.m_ly[0]);
        const float *const lzI(&geomI.m_lz[0]);
        const float *const lxJ(&geomJ.m_lx[0]);
        const float *const lyJ(&geomJ.m_ly[0]);
        const float *const lzJ(&geomJ.m_lz[0]);
        const float *const emJ(&daughterCache.m_lEmEnergy[0]);

        std::size_t idxI(0U), idxJ(0U);
        float energySum(0.f), weightedDistance(0.f);

        while ((idxI < nLI) && (idxJ < nLJ))
        {
            const unsigned int layerI(layersI[idxI].m_pseudoLayer);
            const unsigned int layerJ(layersJ[idxJ].m_pseudoLayer);

            if (layerI < layerJ)
            {
                ++idxI;
                continue;
            }
            if (layerJ < layerI)
            {
                ++idxJ;
                continue;
            }

            const FastLayerSpan &sI(layersI[idxI]);
            const FastLayerSpan &sJ(layersJ[idxJ]);
            ++idxI;
            ++idxJ;

            bool isDistanceFound(false);
            float clusterJLayerEnergy(0.f);
            float closestDistanceSquared(std::numeric_limits<float>::max());

            const unsigned int endI(sI.m_start + sI.m_count);
            const unsigned int endJ(sJ.m_start + sJ.m_count);

            for (unsigned int b = sJ.m_start; b < endJ; ++b)
            {
                const float jx(lxJ[b]);
                const float jy(lyJ[b]);
                const float jz(lzJ[b]);

                for (unsigned int a = sI.m_start; a < endI; ++a)
                {
                    const float dx(lxI[a] - jx);
                    const float dy(lyI[a] - jy);
                    const float dz(lzI[a] - jz);
                    const float distanceSquared(((dx * dx) + (dy * dy)) + (dz * dz));

                    if (distanceSquared < closestDistanceSquared)
                    {
                        isDistanceFound = true;
                        closestDistanceSquared = distanceSquared;
                    }
                }

                clusterJLayerEnergy += emJ[b];
            }

            if (!isDistanceFound)
                continue;

            energySum += clusterJLayerEnergy;
            weightedDistance += std::sqrt(closestDistanceSquared) * clusterJLayerEnergy;
        }

        if (energySum < std::numeric_limits<float>::epsilon())
            return false;

        weightedLayerSeparation = (weightedDistance / energySum);
        return true;
    }

    /**
     *  @brief  Exact bounded closest hit-to-hit distance: returns exact distance if <= maxHitCut, else FLT_MAX
     */
    inline float ComputeBoundedClosestHitDistance(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom, const float maxHitCut)
    {
        if (!(maxHitCut > 0.f) || (0U == dGeom.m_actualHits) || (0U == pGeom.m_actualHits))
            return std::numeric_limits<float>::max();

        const float cutoffSq = (maxHitCut < 1.e18f) ? (((maxHitCut * maxHitCut) * 1.0001f) + 1.e-3f) : std::numeric_limits<float>::max();
        float minDistanceSquared(cutoffSq);

        dGeom.EnsureBVH();
        pGeom.EnsureBVH();

        if (!dGeom.m_leafNodes.empty())
        {
            const FastBVHNode *const leaves(&dGeom.m_leafNodes[0]);
            const std::size_t nLeaves(dGeom.m_leafNodes.size());
            const float *const dbx(&dGeom.m_bx[0]);
            const float *const dby(&dGeom.m_by[0]);
            const float *const dbz(&dGeom.m_bz[0]);

            for (std::size_t leafIdx = 0U; leafIdx < nLeaves; ++leafIdx)
            {
                const FastBVHNode &leaf(leaves[leafIdx]);
                const float boxDistSq = FastClusterGeom::BoxBoxDistSq(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);

                if (boxDistSq >= minDistanceSquared)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float d2(pGeom.NearestSquaredBounded(dbx[i], dby[i], dbz[i], minDistanceSquared));
                    if (d2 < minDistanceSquared)
                        minDistanceSquared = d2;
                }
            }
        }
        else
        {
            const float *const dlx(&dGeom.m_lx[0]);
            const float *const dly(&dGeom.m_ly[0]);
            const float *const dlz(&dGeom.m_lz[0]);
            const unsigned int nD(dGeom.m_actualHits);

            for (unsigned int i = 0U; i < nD; ++i)
            {
                const float d2(pGeom.NearestSquaredBounded(dlx[i], dly[i], dlz[i], minDistanceSquared));
                if (d2 < minDistanceSquared)
                    minDistanceSquared = d2;
            }
        }

        return (minDistanceSquared < cutoffSq) ? std::sqrt(minDistanceSquared) : std::numeric_limits<float>::max();
    }

    struct PfmProfileScratch
    {
        struct RawPeak
        {
            float                           m_energy;
            float                           m_sqrtEnergy;
            int                             m_uBin;
            int                             m_vBin;
            bool                            m_isAvailable;
            std::vector<std::pair<int, int> > m_associatedBins;
        };

        struct PeakOut
        {
            float   m_binTotalEnergy;
            float   m_hitSumEnergy;
        };

        std::vector<float>                  m_hitEmPool;
        std::vector<int>                    m_hitNextPool;
        std::vector<RawPeak>                m_peaks;
        std::vector<std::pair<int, int> >   m_discardedBins;
        std::vector<PeakOut>                m_peakOuts;
    };

    /**
     *  @brief  Zero-allocation bit-exact combined transverse shower profile over (pCache, dCache),
     *          matching GetShowerPeakList + LCShowerProfilePlugin::CalculateTransverseProfile(..., false) bit-for-bit.
     */
    inline void ComputeCombinedPeakEnergiesFast(const PfmClusterCache &pCache, const PfmClusterCache &dCache,
        const int maxProfileLayer, PfmProfileScratch &scratch, float &mainPeakEnergy, float &candidatePeakEnergy)
    {
        mainPeakEnergy = 0.f;
        candidatePeakEnergy = 0.f;

        const FastClusterGeom &dGeom(dCache.m_geom);
        const FastClusterGeom &pGeom(pCache.m_geom);

        if ((0U == dGeom.m_actualHits) && (0U == pGeom.m_actualHits))
            return;

        if (dCache.m_hasInvalidCellScale || pCache.m_hasInvalidCellScale)
            return;

        const unsigned int minInnerLayer = (0U == dGeom.m_actualHits) ? pGeom.m_innerLayer :
            ((0U == pGeom.m_actualHits) ? dGeom.m_innerLayer : std::min(dGeom.m_innerLayer, pGeom.m_innerLayer));

        double sumX(0.), sumY(0.), sumZ(0.);
        unsigned int nInnerHits(0U);

        if (!dGeom.m_layers.empty() && (dGeom.m_layers[0].m_pseudoLayer == minInnerLayer))
        {
            const FastLayerSpan &sD(dGeom.m_layers[0]);
            const unsigned int endD(sD.m_start + sD.m_count);
            for (unsigned int h = sD.m_start; h < endD; ++h)
            {
                if (0U == nInnerHits)
                {
                    sumX = dGeom.m_lx[h];
                    sumY = dGeom.m_ly[h];
                    sumZ = dGeom.m_lz[h];
                }
                else
                {
                    sumX += dGeom.m_lx[h];
                    sumY += dGeom.m_ly[h];
                    sumZ += dGeom.m_lz[h];
                }
                ++nInnerHits;
            }
        }

        if (!pGeom.m_layers.empty() && (pGeom.m_layers[0].m_pseudoLayer == minInnerLayer))
        {
            const FastLayerSpan &sP(pGeom.m_layers[0]);
            const unsigned int endP(sP.m_start + sP.m_count);
            for (unsigned int h = sP.m_start; h < endP; ++h)
            {
                if (0U == nInnerHits)
                {
                    sumX = pGeom.m_lx[h];
                    sumY = pGeom.m_ly[h];
                    sumZ = pGeom.m_lz[h];
                }
                else
                {
                    sumX += pGeom.m_lx[h];
                    sumY += pGeom.m_ly[h];
                    sumZ += pGeom.m_lz[h];
                }
                ++nInnerHits;
            }
        }

        if (0U == nInnerHits)
            return;

        const float denomInner(static_cast<float>(nInnerHits));
        const CartesianVector innerLayerCentroid(
            static_cast<float>(sumX / denomInner),
            static_cast<float>(sumY / denomInner),
            static_cast<float>(sumZ / denomInner));

        const float eps(std::numeric_limits<float>::epsilon());
        if (innerLayerCentroid.GetMagnitudeSquared() < eps)
            return;

        CartesianVector uAxis(0.f, 0.f, 0.f);
        if ((std::fabs(innerLayerCentroid.GetX()) < eps) && (std::fabs(innerLayerCentroid.GetY()) < eps))
        {
            uAxis.SetValues(1.f, 0.f, 0.f);
        }
        else
        {
            uAxis = CartesianVector(innerLayerCentroid.GetY(), -innerLayerCentroid.GetX(), 0.f).GetUnitVector();
        }
        const CartesianVector vAxis(uAxis.GetCrossProduct(innerLayerCentroid).GetUnitVector());

        enum { N_BINS = 41, N_TOTAL_BINS = 41 * 41, OFFSET_BINS = 20 };
        float binEnergy[N_TOTAL_BINS];
        int binHead[N_TOTAL_BINS];
        int binTail[N_TOTAL_BINS];
        uint8_t isAvail[N_TOTAL_BINS];
        uint8_t potPeak[N_TOTAL_BINS];

        std::memset(binEnergy, 0, sizeof(binEnergy));
        std::memset(binHead, -1, sizeof(binHead));

        scratch.m_hitEmPool.clear();
        scratch.m_hitNextPool.clear();
        scratch.m_hitEmPool.reserve(dGeom.m_actualHits + pGeom.m_actualHits);
        scratch.m_hitNextPool.reserve(dGeom.m_actualHits + pGeom.m_actualHits);

        const unsigned int maxPseudoLayer(static_cast<unsigned int>(maxProfileLayer));

        auto addSpanHits = [&](const FastClusterGeom &geom, const std::vector<float> &emVec, const FastLayerSpan &span)
        {
            const float *const lx(&geom.m_lx[0]);
            const float *const ly(&geom.m_ly[0]);
            const float *const lz(&geom.m_lz[0]);
            const float *const cs(&geom.m_lCellScale[0]);
            const float *const em(&emVec[0]);
            const unsigned int endH(span.m_start + span.m_count);

            for (unsigned int h = span.m_start; h < endH; ++h)
            {
                const CartesianVector hitCoordinates((CartesianVector(lx[h], ly[h], lz[h]) - innerLayerCentroid) * (1.f / cs[h]));
                const float uValue(hitCoordinates.GetDotProduct(uAxis));
                const float vValue(hitCoordinates.GetDotProduct(vAxis));
                const int uBin(static_cast<int>(uValue + 0.5f + OFFSET_BINS));
                const int vBin(static_cast<int>(vValue + 0.5f + OFFSET_BINS));

                if ((uBin >= 0) && (vBin >= 0) && (uBin < static_cast<int>(N_BINS)) && (vBin < static_cast<int>(N_BINS)))
                {
                    const int bIdx((uBin * static_cast<int>(N_BINS)) + vBin);
                    binEnergy[bIdx] += em[h];
                    const int nodeIdx(static_cast<int>(scratch.m_hitEmPool.size()));
                    scratch.m_hitEmPool.push_back(em[h]);
                    scratch.m_hitNextPool.push_back(-1);
                    if (binHead[bIdx] < 0)
                        binHead[bIdx] = nodeIdx;
                    else
                        scratch.m_hitNextPool[static_cast<std::size_t>(binTail[bIdx])] = nodeIdx;
                    binTail[bIdx] = nodeIdx;
                }
            }
        };

        const std::size_t nLD(dGeom.m_layers.size());
        const std::size_t nLP(pGeom.m_layers.size());
        std::size_t idxD(0U), idxP(0U);

        while ((idxD < nLD) || (idxP < nLP))
        {
            const unsigned int layerD = (idxD < nLD) ? dGeom.m_layers[idxD].m_pseudoLayer : std::numeric_limits<unsigned int>::max();
            const unsigned int layerP = (idxP < nLP) ? pGeom.m_layers[idxP].m_pseudoLayer : std::numeric_limits<unsigned int>::max();
            const unsigned int curLayer = (layerD < layerP) ? layerD : layerP;

            if (curLayer > maxPseudoLayer)
                break;

            if ((idxD < nLD) && (layerD == curLayer))
            {
                addSpanHits(dGeom, dCache.m_lEmEnergy, dGeom.m_layers[idxD]);
                ++idxD;
            }
            if ((idxP < nLP) && (layerP == curLayer))
            {
                addSpanHits(pGeom, pCache.m_lEmEnergy, pGeom.m_layers[idxP]);
                ++idxP;
            }
        }

        // MaskLowHeightRegions
        for (int b = 0; b < static_cast<int>(N_TOTAL_BINS); ++b)
        {
            const uint8_t ok = (binEnergy[b] < eps) ? 0U : 1U;
            isAvail[b] = ok;
            potPeak[b] = ok;
        }

        // FindRawPeaksInTwoDShowerProfile
        scratch.m_peaks.clear();
        for (int uBin = 0; uBin < static_cast<int>(N_BINS); ++uBin)
        {
            for (int vBin = 0; vBin < static_cast<int>(N_BINS); ++vBin)
            {
                const int bIdx((uBin * static_cast<int>(N_BINS)) + vBin);
                if (!isAvail[bIdx] || !potPeak[bIdx])
                    continue;

                const float curE(binEnergy[bIdx]);
                bool isLocalPeak(true);
                for (int uNbr = uBin - 1; uNbr <= uBin + 1; ++uNbr)
                {
                    for (int vNbr = vBin - 1; vNbr <= vBin + 1; ++vNbr)
                    {
                        if ((uNbr == uBin) && (vNbr == vBin))
                            continue;
                        if ((uNbr < 0) || (uNbr >= static_cast<int>(N_BINS)) || (vNbr < 0) || (vNbr >= static_cast<int>(N_BINS)))
                            continue;

                        const int nIdx((uNbr * static_cast<int>(N_BINS)) + vNbr);
                        if (!isAvail[nIdx])
                            continue;

                        if (binEnergy[nIdx] > curE)
                        {
                            potPeak[bIdx] = 0U;
                            isLocalPeak = false;
                            break;
                        }
                        else
                        {
                            potPeak[nIdx] = 0U;
                        }
                    }
                    if (!isLocalPeak)
                        break;
                }

                if (isLocalPeak)
                {
                    PfmProfileScratch::RawPeak pk;
                    pk.m_energy = curE;
                    pk.m_sqrtEnergy = std::sqrt(curE);
                    pk.m_uBin = uBin;
                    pk.m_vBin = vBin;
                    pk.m_isAvailable = true;
                    pk.m_associatedBins.push_back(std::make_pair(uBin, vBin));
                    scratch.m_peaks.push_back(pk);
                }
            }
        }

        if (scratch.m_peaks.empty())
            return;

        auto associateBin = [&](const int uBin, const int vBin)
        {
            float minMetric(std::numeric_limits<float>::max());
            int bestPeakIdx(-1);
            const std::size_t nPeaks(scratch.m_peaks.size());

            for (std::size_t p = 0U; p < nPeaks; ++p)
            {
                const PfmProfileScratch::RawPeak &pk(scratch.m_peaks[p]);
                if (!pk.m_isAvailable)
                    continue;

                if ((uBin == pk.m_uBin) && (vBin == pk.m_vBin))
                    return;

                const int du(uBin - pk.m_uBin);
                const int dv(vBin - pk.m_vBin);
                const int dist2((du * du) + (dv * dv));
                const float metric(std::sqrt(static_cast<float>(dist2)) / pk.m_sqrtEnergy);
                if (metric < minMetric)
                {
                    minMetric = metric;
                    bestPeakIdx = static_cast<int>(p);
                }
            }

            if (bestPeakIdx >= 0)
                scratch.m_peaks[static_cast<std::size_t>(bestPeakIdx)].m_associatedBins.push_back(std::make_pair(uBin, vBin));
        };

        // AssociateBinsToPeaks (initial)
        for (int uBin = 0; uBin < static_cast<int>(N_BINS); ++uBin)
        {
            for (int vBin = 0; vBin < static_cast<int>(N_BINS); ++vBin)
            {
                if (isAvail[(uBin * static_cast<int>(N_BINS)) + vBin])
                    associateBin(uBin, vBin);
            }
        }

        // ApplyQualityCutPeakNBin (m_transProfileMinNBinsCut = 2)
        scratch.m_discardedBins.clear();
        for (std::size_t p = 0U, nPeaks = scratch.m_peaks.size(); p < nPeaks; ++p)
        {
            PfmProfileScratch::RawPeak &pk(scratch.m_peaks[p]);
            if (pk.m_associatedBins.size() <= 2U)
            {
                scratch.m_discardedBins.insert(scratch.m_discardedBins.end(),
                    pk.m_associatedBins.begin(), pk.m_associatedBins.end());
                pk.m_isAvailable = false;
            }
        }

        // AssociateBinsToPeaks (discarded bins)
        for (std::size_t d = 0U, nDisc = scratch.m_discardedBins.size(); d < nDisc; ++d)
            associateBin(scratch.m_discardedBins[d].first, scratch.m_discardedBins[d].second);

        // ConvertBinsToShowerLists + SortShowerPeakListByEnergy
        scratch.m_peakOuts.clear();
        bool threwInConvert(false);
        const float *const hitEmPtr = scratch.m_hitEmPool.empty() ? nullptr : &scratch.m_hitEmPool[0];
        const int *const hitNextPtr = scratch.m_hitNextPool.empty() ? nullptr : &scratch.m_hitNextPool[0];

        for (std::size_t p = 0U, nPeaks = scratch.m_peaks.size(); p < nPeaks; ++p)
        {
            const PfmProfileScratch::RawPeak &pk(scratch.m_peaks[p]);
            if (!pk.m_isAvailable)
                continue;

            float peakTotalEnergy(0.f);
            float hitSumEnergy(0.f);

            for (std::size_t b = 0U, nAssoc = pk.m_associatedBins.size(); b < nAssoc; ++b)
            {
                const int bIdx((pk.m_associatedBins[b].first * static_cast<int>(N_BINS)) + pk.m_associatedBins[b].second);
                peakTotalEnergy += binEnergy[bIdx];
                for (int hNode = binHead[bIdx]; hNode >= 0; hNode = hitNextPtr[hNode])
                    hitSumEnergy += hitEmPtr[hNode];
            }

            if (peakTotalEnergy < eps)
            {
                threwInConvert = true;
                break;
            }

            scratch.m_peakOuts.push_back(PfmProfileScratch::PeakOut{peakTotalEnergy, hitSumEnergy});
        }

        if (!threwInConvert)
        {
            std::sort(scratch.m_peakOuts.begin(), scratch.m_peakOuts.end(),
                [](const PfmProfileScratch::PeakOut &lhs, const PfmProfileScratch::PeakOut &rhs)
                {
                    return (lhs.m_binTotalEnergy > rhs.m_binTotalEnergy);
                });
        }

        if (scratch.m_peakOuts.size() > 0U)
            mainPeakEnergy = scratch.m_peakOuts[0].m_hitSumEnergy;
        if (scratch.m_peakOuts.size() > 1U)
            candidatePeakEnergy = scratch.m_peakOuts[1].m_hitSumEnergy;
    }
} // anonymous namespace

PhotonFragmentMergingBaseAlgorithm::PhotonFragmentMergingBaseAlgorithm() :
    m_transProfileEcalOnly(true),
    m_transProfileMaxLayer(0),
    m_minWeightedLayerSeparation(0.f),
    m_maxWeightedLayerSeparation(80.f),
    m_lowEnergyOfCandidateClusterThreshold(1.f),
    m_minRatioTotalShowerPeakEnergyToTotalEnergyThreshold(0.9f),
    m_weightedLayerSeparationPhotonNeutralThresholdLow1(20.f),
    m_weightedLayerSeparationPhotonNeutralThresholdLow2(50.f),
    m_hitSeparationPhotonNeutralThresholdLow2(50.f),
    m_nCaloHitsCandidatePhotonNeutralThresholdLow2(10),
    m_hitSeparationPhotonNeutralThresholdLow3(15.f),
    m_energyRatioCandidateToMainNeutralThresholdLow3(0.01f),
    m_weightedLayerSeparationPhotonNeutralThresholdLow3(40.f),
    m_weightedLayerSeparationPhotonNeutralThresholdHigh1(12.f),
    m_energyRatioCandidatePeakToClusterNeutralThresholdHigh1(0.4f),
    m_energyRatioMainPeakToClusterNeutralThresholdHigh1(0.9f),
    m_triangularEnergyRatioMainPeakToClusterNeutralThresholdHigh1(0.5f),
    m_triangularSumEnergyRatioMainPeakToClusterNeutralThresholdHigh1(0.85f),
    m_squareEnergyRatioCandidatePeakToClusterNeutralThresholdHigh1(0.1f),
    m_squareEnergyRatioMainPeakToClusterNeutralThresholdHigh1(1.5f),
    m_energyRatioCandidateToMainNeutralThresholdHigh1(0.1f),
    m_hitSeparationPhotonNeutralThresholdHigh2(20.f),
    m_energyRatioCandidateToMainNeutralThresholdHigh2(0.02f),
    m_weightedLayerSeparationPhotonNeutralThresholdHigh2(40.f),
    m_weightedLayerSeparationPhotonPhotonThresholdLow1(20.f),
    m_energyRatioCandidatePeakToClusterPhotonThresholdLow1(0.7f),
    m_weightedLayerSeparationPhotonPhotonThresholdLow2(20.f),
    m_energyOfCandidateClusterPhotonPhotonThresholdLow2(0.2f),
    m_weightedLayerSeparationPhotonPhotonThresholdLow3(30.f),
    m_nCaloHitsCandidatePhotonPhotonThresholdLow3(20),
    m_centroidSeparationPhotonPhotonThresholdLow4(30.f),
    m_nCaloHitsCandidatePhotonPhotonThresholdLow4(10),
    m_weightedLayerSeparationPhotonPhotonThresholdHigh1(15.f),
    m_energyRatioCandidatePeakToClusterPhotonThresholdHigh1(0.4f),
    m_energyRatioMainPeakToClusterPhotonThresholdHigh1(0.9f),
    m_triangularEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1(0.5f),
    m_triangularSumEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1(0.85f),
    m_linearEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1(0.1f),
    m_linearEnergyRatioMainPeakToClusterPhotonThresholdHigh1(1.5f),
    m_smallCandidateFractionThresholdLow(0.5f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::Run()
{
    // ATTN Implicit assumption that individual physical layers in the ECAL will always correspond to individual pseudo layers
    // Also ECAL BARREL has same layer as ECAL ENDCAP and ecal is the first inner detector
    if (m_transProfileEcalOnly && m_transProfileMaxLayer <= 0)
    {
        m_transProfileMaxLayer = PandoraContentApi::GetPlugins(*this)->GetPseudoLayerPlugin()->GetPseudoLayerAtIp() +
            PandoraContentApi::GetGeometry(*this)->GetSubDetector(ECAL_BARREL).GetNLayers();
    }

    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetAffectedClusterList(pClusterList));

    std::unordered_map<const Cluster *, uint64_t> clusterSeq;
    clusterSeq.reserve(pClusterList->size() * 2U + 1U);
    uint64_t nextSeq(0ULL);
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
        clusterSeq.emplace(*iter, nextSeq++);
    const uint64_t initSeqEnd(nextSeq);

    ClusterVector photonClusterVec, neutralClusterVec, unusedClusterVec;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetAffectedClusterVec(pClusterList, photonClusterVec, neutralClusterVec, unusedClusterVec));

    std::vector<uint64_t> photonSeq(photonClusterVec.size(), 0ULL);
    for (std::size_t i = 0U, n = photonClusterVec.size(); i < n; ++i)
        photonSeq[i] = clusterSeq[photonClusterVec[i]];

    std::vector<uint64_t> neutralSeq(neutralClusterVec.size(), 0ULL);
    for (std::size_t i = 0U, n = neutralClusterVec.size(); i < n; ++i)
        neutralSeq[i] = clusterSeq[neutralClusterVec[i]];

    if (!photonClusterVec.empty())
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->MergePhotonFragmentWithPhotons(photonClusterVec, photonSeq, nextSeq));

    if (!photonClusterVec.empty() && !neutralClusterVec.empty())
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->MergeNeutralFragmentWithPhotons(photonClusterVec, neutralClusterVec, photonSeq, neutralSeq, nextSeq));

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->DeleteClusters(photonClusterVec, neutralClusterVec, unusedClusterVec));

    if (nextSeq > initSeqEnd)
    {
        for (std::size_t i = 0U, n = photonClusterVec.size(); i < n; ++i)
        {
            if (NULL != photonClusterVec[i])
                clusterSeq[photonClusterVec[i]] = photonSeq[i];
        }
        for (std::size_t i = 0U, n = neutralClusterVec.size(); i < n; ++i)
        {
            if (NULL != neutralClusterVec[i])
                clusterSeq[neutralClusterVec[i]] = neutralSeq[i];
        }

        const ClusterList *pSurvivingList = NULL;
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pSurvivingList));

        if (pSurvivingList->size() > 1U)
        {
            std::vector<std::pair<uint64_t, const Cluster *> > orderVec;
            orderVec.reserve(pSurvivingList->size());
            for (ClusterList::const_iterator iter = pSurvivingList->begin(), iterEnd = pSurvivingList->end(); iter != iterEnd; ++iter)
                orderVec.push_back(std::make_pair(clusterSeq[*iter], *iter));

            std::sort(orderVec.begin(), orderVec.end(),
                [](const std::pair<uint64_t, const Cluster *> &a, const std::pair<uint64_t, const Cluster *> &b)
                {
                    return (a.first < b.first);
                });

            ClusterList orderedClusterList;
            for (std::size_t i = 0U, n = orderVec.size(); i < n; ++i)
                orderedClusterList.push_back(orderVec[i].second);

            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::ReorderCurrentClusterList(*this, orderedClusterList));
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float PhotonFragmentMergingBaseAlgorithm::GetMaxHitSeparationCut(const bool /*isPhotonPhoton*/, const Parameters &/*parameters*/) const
{
    return std::numeric_limits<float>::max();
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool PhotonFragmentMergingBaseAlgorithm::EvaluateMergingWithoutPeaks(const bool /*isPhotonPhoton*/, const Parameters &/*parameters*/,
    const float /*maxPossiblePeakEnergySum*/, bool &/*mergeDecision*/) const
{
    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::GetAffectedClusterVec(const ClusterList *const pClusterList, ClusterVector &photonClusterVec,
    ClusterVector &neutralClusterVec, ClusterVector &unusedClusterVec) const
{
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;

        if (pCluster->GetParticleId() == PHOTON)
        {
            photonClusterVec.push_back(pCluster);
        }
        else if (!pCluster->GetAssociatedTrackList().empty())
        {
            unusedClusterVec.push_back(pCluster);
        }
        else if (pCluster->GetElectromagneticEnergy() < std::numeric_limits<float>::epsilon())
        {
            unusedClusterVec.push_back(pCluster);
        }
        else if (pCluster->PassPhotonId(this->GetPandora()))
        {
            photonClusterVec.push_back(pCluster);
        }
        else
        {
            neutralClusterVec.push_back(pCluster);
        }
    }

    std::sort(photonClusterVec.begin(), photonClusterVec.end(), SortingHelper::SortClustersByNHits);
    std::sort(neutralClusterVec.begin(), neutralClusterVec.end(), SortingHelper::SortClustersByNHits);
    std::sort(unusedClusterVec.begin(), unusedClusterVec.end(), SortingHelper::SortClustersByNHits);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::MergePhotonFragmentWithPhotons(ClusterVector &photonClusterVec,
    std::vector<uint64_t> &photonSeq, uint64_t &nextSeq) const
{
    const std::size_t nPhotons(photonClusterVec.size());
    if (nPhotons < 2U)
        return STATUS_CODE_SUCCESS;

    const unsigned int maxProfileLayer(static_cast<unsigned int>(m_transProfileMaxLayer));
    std::vector<PfmClusterCache> photonCaches(nPhotons);
    for (std::size_t i = 0U; i < nPhotons; ++i)
    {
        if (NULL != photonClusterVec[i])
            photonCaches[i].Build(photonClusterVec[i], maxProfileLayer);
    }

    PfmParentSoA pSoA;
    pSoA.Init(photonCaches, m_maxWeightedLayerSeparation);

    const unsigned int *const pHits(&pSoA.m_actualHits[0]);
    const unsigned int *const pInner(&pSoA.m_innerLayer[0]);
    const unsigned int *const pOuter(&pSoA.m_outerLayer[0]);
    const float *const pMinX(&pSoA.m_minX[0]);
    const float *const pMaxX(&pSoA.m_maxX[0]);
    const float *const pMinY(&pSoA.m_minY[0]);
    const float *const pMaxY(&pSoA.m_maxY[0]);
    const float *const pMinZ(&pSoA.m_minZ[0]);
    const float *const pMaxZ(&pSoA.m_maxZ[0]);

    const std::size_t nWords(pSoA.m_nWords);
    const bool useGrid(pSoA.m_useGrid);
    PfmProfileScratch profileScratch;

    for (int iD = static_cast<int>(nPhotons) - 1; iD > 0; --iD)
    {
        const Cluster *const pDaughterCluster(photonClusterVec[iD]);
        if (NULL == pDaughterCluster)
            continue;

        const PfmClusterCache &dCache(photonCaches[iD]);
        if (0U == dCache.m_geom.m_actualHits)
            continue;

        const unsigned int dInner(dCache.m_geom.m_innerLayer);
        const unsigned int dOuter(dCache.m_geom.m_outerLayer);
        const float dMinX(dCache.m_geom.m_minX), dMaxX(dCache.m_geom.m_maxX);
        const float dMinY(dCache.m_geom.m_minY), dMaxY(dCache.m_geom.m_maxY);
        const float dMinZ(dCache.m_geom.m_minZ), dMaxZ(dCache.m_geom.m_maxZ);

        const Cluster *pBestParentCluster(NULL);
        int bestParentIdx(-1);
        float bestClusterSeparation(std::numeric_limits<float>::max());

        auto evalPair = [&](const int iP) -> StatusCode
        {
            const Cluster *const pParentCluster(photonClusterVec[iP]);
            if (NULL == pParentCluster)
                return STATUS_CODE_SUCCESS;

            if ((0U == pHits[iP]) || (pInner[iP] > dOuter) || (dInner > pOuter[iP]))
                return STATUS_CODE_SUCCESS;

            const float maxAllowedSep = (m_maxWeightedLayerSeparation < bestClusterSeparation) ?
                m_maxWeightedLayerSeparation : bestClusterSeparation;

            if (maxAllowedSep < 0.f)
                return STATUS_CODE_SUCCESS;

            if (maxAllowedSep < 1.e18f)
            {
                const float safeSep(maxAllowedSep * 1.001f + 1.e-2f);
                const float ax = (dMinX > pMaxX[iP]) ? (dMinX - pMaxX[iP]) : ((pMinX[iP] > dMaxX) ? (pMinX[iP] - dMaxX) : 0.f);
                if (ax > safeSep)
                    return STATUS_CODE_SUCCESS;

                const float ay = (dMinY > pMaxY[iP]) ? (dMinY - pMaxY[iP]) : ((pMinY[iP] > dMaxY) ? (pMinY[iP] - dMaxY) : 0.f);
                if (ay > safeSep)
                    return STATUS_CODE_SUCCESS;

                const float az = (dMinZ > pMaxZ[iP]) ? (dMinZ - pMaxZ[iP]) : ((pMinZ[iP] > dMaxZ) ? (pMinZ[iP] - dMaxZ) : 0.f);
                if (az > safeSep)
                    return STATUS_CODE_SUCCESS;

                const float aabbDistSq(((ax * ax) + (ay * ay)) + (az * az));
                if (aabbDistSq > (safeSep * safeSep))
                    return STATUS_CODE_SUCCESS;
            }

            float clusterSeparation(0.f);
            const PfmClusterCache &pCache(photonCaches[iP]);
            if (!ComputeEMWeightedLayerSepFast(pCache, dCache, clusterSeparation))
                return STATUS_CODE_SUCCESS;

            if ((clusterSeparation > m_maxWeightedLayerSeparation) ||
                (clusterSeparation < m_minWeightedLayerSeparation) ||
                (clusterSeparation > bestClusterSeparation))
            {
                return STATUS_CODE_SUCCESS;
            }

            photonSeq[static_cast<std::size_t>(iP)] = nextSeq++;
            photonSeq[static_cast<std::size_t>(iD)] = nextSeq++;

            try
            {
                const CartesianVector &parentCentroid(pCache.GetEMWeightedPosition());
                const CartesianVector &daughterCentroid(dCache.GetEMWeightedPosition());
                const bool hasCrossedGap(pCache.DoesClusterCrossGap(this->GetPandora(), m_transProfileMaxLayer));

                PhotonFragmentMergingBaseAlgorithm::Parameters parameters;
                parameters.m_weightedLayerSeparation = clusterSeparation;
                parameters.m_energyOfMainCluster = pParentCluster->GetElectromagneticEnergy();
                parameters.m_energyOfCandidateCluster = pDaughterCluster->GetElectromagneticEnergy();
                parameters.m_centroidSeparation = (parentCentroid - daughterCentroid).GetMagnitude();
                parameters.m_nCaloHitsMain = pParentCluster->GetNCaloHits();
                parameters.m_nCaloHitsCandidate = pDaughterCluster->GetNCaloHits();
                parameters.m_cosineMain = pCache.GetCosineZ();
                parameters.m_hasCrossedGap = hasCrossedGap;

                const float maxHitCut(this->GetMaxHitSeparationCut(true, parameters));
                parameters.m_hitSeparation = (maxHitCut > 0.f) ?
                    ComputeBoundedClosestHitDistance(dCache.m_geom, pCache.m_geom, maxHitCut) :
                    std::numeric_limits<float>::max();

                bool shouldMerge(false);
                if (!this->EvaluateMergingWithoutPeaks(true, parameters,
                        pCache.m_emEnergyLeMaxLayer + dCache.m_emEnergyLeMaxLayer, shouldMerge))
                {
                    parameters.m_cosineCandidate = dCache.GetCosineZ();
                    ComputeCombinedPeakEnergiesFast(pCache, dCache, m_transProfileMaxLayer, profileScratch,
                        parameters.m_energyOfMainPeak, parameters.m_energyOfCandidatePeak);
                    shouldMerge = this->GetPhotonPhotonMergingFlag(parameters);
                }

                if (shouldMerge)
                {
                    pBestParentCluster = pParentCluster;
                    bestParentIdx = iP;
                    bestClusterSeparation = clusterSeparation;
                }
            }
            catch (StatusCodeException &)
            {
            }

            return STATUS_CODE_SUCCESS;
        };

        if (useGrid)
        {
            const int xLo(PfmParentSoA::SlabXY(dMinX)), xHi(PfmParentSoA::SlabXY(dMaxX));
            const int yLo(PfmParentSoA::SlabXY(dMinY)), yHi(PfmParentSoA::SlabXY(dMaxY));
            const int zLo(PfmParentSoA::SlabZ(dMinZ)), zHi(PfmParentSoA::SlabZ(dMaxZ));

            const uint64_t *const xSlabs(&pSoA.m_xSlabs[0]);
            const uint64_t *const ySlabs(&pSoA.m_ySlabs[0]);
            const uint64_t *const zSlabs(&pSoA.m_zSlabs[0]);

            const int maxIP(iD - 1);
            const int topWord(maxIP >> 6);
            const uint64_t topMask = ((maxIP & 63) == 63) ? ~0ULL : ((1ULL << ((maxIP & 63) + 1)) - 1ULL);

            for (int w = topWord; w >= 0; --w)
            {
                const std::size_t uw(static_cast<std::size_t>(w));
                uint64_t xm(xSlabs[static_cast<std::size_t>(xLo) * nWords + uw]);
                for (int s = xLo + 1; s <= xHi; ++s)
                    xm |= xSlabs[static_cast<std::size_t>(s) * nWords + uw];
                if (w == topWord)
                    xm &= topMask;
                if (0ULL == xm)
                    continue;

                uint64_t ym(ySlabs[static_cast<std::size_t>(yLo) * nWords + uw]);
                for (int s = yLo + 1; s <= yHi; ++s)
                    ym |= ySlabs[static_cast<std::size_t>(s) * nWords + uw];
                xm &= ym;
                if (0ULL == xm)
                    continue;

                uint64_t zm(zSlabs[static_cast<std::size_t>(zLo) * nWords + uw]);
                for (int s = zLo + 1; s <= zHi; ++s)
                    zm |= zSlabs[static_cast<std::size_t>(s) * nWords + uw];
                uint64_t cand(xm & zm);

                while (0ULL != cand)
                {
                    const int bit(63 - __builtin_clzll(cand));
                    cand ^= (1ULL << bit);
                    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, evalPair((w << 6) + bit));
                }
            }
        }
        else
        {
            for (int iP = iD - 1; iP >= 0; --iP)
                PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, evalPair(iP));
        }

        if (NULL != pBestParentCluster)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            photonClusterVec[iD] = NULL;
            pSoA.ClearEntry(static_cast<std::size_t>(iD));
            photonCaches[bestParentIdx].Build(pBestParentCluster, maxProfileLayer);
            pSoA.UpdateEntry(static_cast<std::size_t>(bestParentIdx), photonCaches[bestParentIdx]);
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::MergeNeutralFragmentWithPhotons(ClusterVector &photonClusterVec, ClusterVector &neutralClusterVec,
    std::vector<uint64_t> &photonSeq, std::vector<uint64_t> &neutralSeq, uint64_t &nextSeq) const
{
    const std::size_t nPhotons(photonClusterVec.size());
    const std::size_t nNeutrals(neutralClusterVec.size());
    if ((0U == nPhotons) || (0U == nNeutrals))
        return STATUS_CODE_SUCCESS;

    const unsigned int maxProfileLayer(static_cast<unsigned int>(m_transProfileMaxLayer));
    std::vector<PfmClusterCache> photonCaches(nPhotons);
    for (std::size_t i = 0U; i < nPhotons; ++i)
    {
        if (NULL != photonClusterVec[i])
            photonCaches[i].Build(photonClusterVec[i], maxProfileLayer);
    }

    PfmParentSoA pSoA;
    pSoA.Init(photonCaches, m_maxWeightedLayerSeparation);

    const unsigned int *const pHits(&pSoA.m_actualHits[0]);
    const unsigned int *const pInner(&pSoA.m_innerLayer[0]);
    const unsigned int *const pOuter(&pSoA.m_outerLayer[0]);
    const float *const pMinX(&pSoA.m_minX[0]);
    const float *const pMaxX(&pSoA.m_maxX[0]);
    const float *const pMinY(&pSoA.m_minY[0]);
    const float *const pMaxY(&pSoA.m_maxY[0]);
    const float *const pMinZ(&pSoA.m_minZ[0]);
    const float *const pMaxZ(&pSoA.m_maxZ[0]);

    const std::size_t nWords(pSoA.m_nWords);
    const bool useGrid(pSoA.m_useGrid);
    PfmClusterCache dCache;
    PfmProfileScratch profileScratch;

    const int maxIP(static_cast<int>(nPhotons) - 1);
    const int topWord(maxIP >> 6);
    const uint64_t topMask = ((maxIP & 63) == 63) ? ~0ULL : ((1ULL << ((maxIP & 63) + 1)) - 1ULL);

    for (int iD = static_cast<int>(nNeutrals) - 1; iD >= 0; --iD)
    {
        const Cluster *const pDaughterCluster(neutralClusterVec[iD]);
        if (NULL == pDaughterCluster)
            continue;

        dCache.Build(pDaughterCluster, maxProfileLayer);
        if (0U == dCache.m_geom.m_actualHits)
            continue;

        const unsigned int dInner(dCache.m_geom.m_innerLayer);
        const unsigned int dOuter(dCache.m_geom.m_outerLayer);
        const float dMinX(dCache.m_geom.m_minX), dMaxX(dCache.m_geom.m_maxX);
        const float dMinY(dCache.m_geom.m_minY), dMaxY(dCache.m_geom.m_maxY);
        const float dMinZ(dCache.m_geom.m_minZ), dMaxZ(dCache.m_geom.m_maxZ);

        const Cluster *pBestParentCluster(NULL);
        int bestParentIdx(-1);
        float bestClusterSeparation(std::numeric_limits<float>::max());

        auto evalPair = [&](const int iP) -> StatusCode
        {
            const Cluster *const pParentCluster(photonClusterVec[iP]);
            if (NULL == pParentCluster)
                return STATUS_CODE_SUCCESS;

            if ((0U == pHits[iP]) || (pInner[iP] > dOuter) || (dInner > pOuter[iP]))
                return STATUS_CODE_SUCCESS;

            const float maxAllowedSep = (m_maxWeightedLayerSeparation < bestClusterSeparation) ?
                m_maxWeightedLayerSeparation : bestClusterSeparation;

            if (maxAllowedSep < 0.f)
                return STATUS_CODE_SUCCESS;

            if (maxAllowedSep < 1.e18f)
            {
                const float safeSep(maxAllowedSep * 1.001f + 1.e-2f);
                const float ax = (dMinX > pMaxX[iP]) ? (dMinX - pMaxX[iP]) : ((pMinX[iP] > dMaxX) ? (pMinX[iP] - dMaxX) : 0.f);
                if (ax > safeSep)
                    return STATUS_CODE_SUCCESS;

                const float ay = (dMinY > pMaxY[iP]) ? (dMinY - pMaxY[iP]) : ((pMinY[iP] > dMaxY) ? (pMinY[iP] - dMaxY) : 0.f);
                if (ay > safeSep)
                    return STATUS_CODE_SUCCESS;

                const float az = (dMinZ > pMaxZ[iP]) ? (dMinZ - pMaxZ[iP]) : ((pMinZ[iP] > dMaxZ) ? (pMinZ[iP] - dMaxZ) : 0.f);
                if (az > safeSep)
                    return STATUS_CODE_SUCCESS;

                const float aabbDistSq(((ax * ax) + (ay * ay)) + (az * az));
                if (aabbDistSq > (safeSep * safeSep))
                    return STATUS_CODE_SUCCESS;
            }

            float clusterSeparation(0.f);
            const PfmClusterCache &pCache(photonCaches[iP]);
            if (!ComputeEMWeightedLayerSepFast(pCache, dCache, clusterSeparation))
                return STATUS_CODE_SUCCESS;

            if ((clusterSeparation > m_maxWeightedLayerSeparation) ||
                (clusterSeparation < m_minWeightedLayerSeparation) ||
                (clusterSeparation > bestClusterSeparation))
            {
                return STATUS_CODE_SUCCESS;
            }

            photonSeq[static_cast<std::size_t>(iP)] = nextSeq++;
            neutralSeq[static_cast<std::size_t>(iD)] = nextSeq++;

            try
            {
                const CartesianVector &parentCentroid(pCache.GetEMWeightedPosition());
                const CartesianVector &daughterCentroid(dCache.GetEMWeightedPosition());
                const bool hasCrossedGap(pCache.DoesClusterCrossGap(this->GetPandora(), m_transProfileMaxLayer));

                PhotonFragmentMergingBaseAlgorithm::Parameters parameters;
                parameters.m_weightedLayerSeparation = clusterSeparation;
                parameters.m_energyOfMainCluster = pParentCluster->GetElectromagneticEnergy();
                parameters.m_energyOfCandidateCluster = pDaughterCluster->GetElectromagneticEnergy();
                parameters.m_centroidSeparation = (parentCentroid - daughterCentroid).GetMagnitude();
                parameters.m_nCaloHitsMain = pParentCluster->GetNCaloHits();
                parameters.m_nCaloHitsCandidate = pDaughterCluster->GetNCaloHits();
                parameters.m_cosineMain = pCache.GetCosineZ();
                parameters.m_hasCrossedGap = hasCrossedGap;

                const float maxHitCut(this->GetMaxHitSeparationCut(false, parameters));
                parameters.m_hitSeparation = (maxHitCut > 0.f) ?
                    ComputeBoundedClosestHitDistance(dCache.m_geom, pCache.m_geom, maxHitCut) :
                    std::numeric_limits<float>::max();

                bool shouldMerge(false);
                if (!this->EvaluateMergingWithoutPeaks(false, parameters,
                        pCache.m_emEnergyLeMaxLayer + dCache.m_emEnergyLeMaxLayer, shouldMerge))
                {
                    parameters.m_cosineCandidate = dCache.GetCosineZ();
                    ComputeCombinedPeakEnergiesFast(pCache, dCache, m_transProfileMaxLayer, profileScratch,
                        parameters.m_energyOfMainPeak, parameters.m_energyOfCandidatePeak);
                    shouldMerge = this->GetPhotonNeutralMergingFlag(parameters);
                }

                if (shouldMerge)
                {
                    pBestParentCluster = pParentCluster;
                    bestParentIdx = iP;
                    bestClusterSeparation = clusterSeparation;
                }
            }
            catch (StatusCodeException &)
            {
            }

            return STATUS_CODE_SUCCESS;
        };

        if (useGrid)
        {
            const int xLo(PfmParentSoA::SlabXY(dMinX)), xHi(PfmParentSoA::SlabXY(dMaxX));
            const int yLo(PfmParentSoA::SlabXY(dMinY)), yHi(PfmParentSoA::SlabXY(dMaxY));
            const int zLo(PfmParentSoA::SlabZ(dMinZ)), zHi(PfmParentSoA::SlabZ(dMaxZ));

            const uint64_t *const xSlabs(&pSoA.m_xSlabs[0]);
            const uint64_t *const ySlabs(&pSoA.m_ySlabs[0]);
            const uint64_t *const zSlabs(&pSoA.m_zSlabs[0]);

            for (int w = topWord; w >= 0; --w)
            {
                const std::size_t uw(static_cast<std::size_t>(w));
                uint64_t xm(xSlabs[static_cast<std::size_t>(xLo) * nWords + uw]);
                for (int s = xLo + 1; s <= xHi; ++s)
                    xm |= xSlabs[static_cast<std::size_t>(s) * nWords + uw];
                if (w == topWord)
                    xm &= topMask;
                if (0ULL == xm)
                    continue;

                uint64_t ym(ySlabs[static_cast<std::size_t>(yLo) * nWords + uw]);
                for (int s = yLo + 1; s <= yHi; ++s)
                    ym |= ySlabs[static_cast<std::size_t>(s) * nWords + uw];
                xm &= ym;
                if (0ULL == xm)
                    continue;

                uint64_t zm(zSlabs[static_cast<std::size_t>(zLo) * nWords + uw]);
                for (int s = zLo + 1; s <= zHi; ++s)
                    zm |= zSlabs[static_cast<std::size_t>(s) * nWords + uw];
                uint64_t cand(xm & zm);

                while (0ULL != cand)
                {
                    const int bit(63 - __builtin_clzll(cand));
                    cand ^= (1ULL << bit);
                    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, evalPair((w << 6) + bit));
                }
            }
        }
        else
        {
            for (int iP = maxIP; iP >= 0; --iP)
                PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, evalPair(iP));
        }

        if (NULL != pBestParentCluster)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            neutralClusterVec[iD] = NULL;
            photonCaches[bestParentIdx].Build(pBestParentCluster, maxProfileLayer);
            pSoA.UpdateEntry(static_cast<std::size_t>(bestParentIdx), photonCaches[bestParentIdx]);
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::GetEvidenceForMerging(const Cluster *const pParentCluster, const Cluster *const pDaughterCluster,
    const float clusterSeparation, Parameters &parameters) const
{
    ShowerProfilePlugin::ShowerPeakList showerPeakList;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetShowerPeakList(pParentCluster, pDaughterCluster, showerPeakList));

    ClusterFitResult parentFitResult =  (pParentCluster->GetFitToAllHitsResult());
    ClusterFitResult daughterFitResult =  (pDaughterCluster->GetFitToAllHitsResult());
    const CartesianVector parentCentroid(FragmentRemovalHelper::GetEMEnergyWeightedPosition(pParentCluster));
    const CartesianVector daughterCentroid(FragmentRemovalHelper::GetEMEnergyWeightedPosition(pDaughterCluster));

    parameters.m_weightedLayerSeparation = clusterSeparation;
    parameters.m_energyOfMainCluster = pParentCluster->GetElectromagneticEnergy();
    parameters.m_energyOfCandidateCluster = pDaughterCluster->GetElectromagneticEnergy();

    parameters.m_energyOfMainPeak = 0.f;
    if (showerPeakList.size() > 0)
    {
        for (CaloHitList::const_iterator iter = showerPeakList.at(0).GetPeakCaloHitList().begin(); iter !=  showerPeakList.at(0).GetPeakCaloHitList().end(); ++iter)
            parameters.m_energyOfMainPeak += (*iter)->GetElectromagneticEnergy();
    }
    parameters.m_energyOfCandidatePeak = 0.f;
    if (showerPeakList.size() > 1)
    {
        for (CaloHitList::const_iterator iter = showerPeakList.at(1).GetPeakCaloHitList().begin(); iter !=  showerPeakList.at(1).GetPeakCaloHitList().end(); ++iter)
            parameters.m_energyOfCandidatePeak += (*iter)->GetElectromagneticEnergy();
    }
    parameters.m_hitSeparation = ClusterHelper::GetDistanceToClosestHit(pDaughterCluster, pParentCluster);
    parameters.m_centroidSeparation = (parentCentroid - daughterCentroid).GetMagnitude();
    parameters.m_nCaloHitsMain = pParentCluster->GetNCaloHits();
    parameters.m_nCaloHitsCandidate = pDaughterCluster->GetNCaloHits();
    parameters.m_cosineMain = parentFitResult.IsFitSuccessful() ? parentFitResult.GetDirection().GetCosOpeningAngle(CartesianVector(0.f, 0.f, 1.f)) :
        -std::numeric_limits<float>::max();
    parameters.m_cosineCandidate = daughterFitResult.IsFitSuccessful() ? daughterFitResult.GetDirection().GetCosOpeningAngle(CartesianVector(0.f, 0.f, 1.f)) :
        -std::numeric_limits<float>::max();
    parameters.m_hasCrossedGap = ClusterHelper::DoesClusterCrossGapRegion(this->GetPandora(), pParentCluster, 0, m_transProfileMaxLayer);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::GetShowerPeakList(const Cluster *const pParentCluster, const Cluster *const pDaughterCluster,
    ShowerProfilePlugin::ShowerPeakList &showerPeakList) const
{
    ClusterList temporaryList(1, pParentCluster);
    temporaryList.push_back(pDaughterCluster);
    std::string originalClusterListName, peakClusterListName;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::InitializeFragmentation(*this, temporaryList, originalClusterListName,
        peakClusterListName));

    try
    {
        const Cluster *pTempCluster = NULL;
        PandoraContentApi::Cluster::Parameters clusterParameters;
        pDaughterCluster->GetOrderedCaloHitList().FillCaloHitList(clusterParameters.m_caloHitList);
        pParentCluster->GetOrderedCaloHitList().FillCaloHitList(clusterParameters.m_caloHitList);
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Cluster::Create(*this, clusterParameters, pTempCluster));

        const ShowerProfilePlugin *const pShowerProfilePlugin(PandoraContentApi::GetPlugins(*this)->GetShowerProfilePlugin());
        pShowerProfilePlugin->CalculateTransverseProfile(pTempCluster, m_transProfileMaxLayer, showerPeakList, false);
    }
    catch (const StatusCodeException &)
    {
        std::cout << "PhotonFragmentMergingBaseAlgorithm::GetShowerPeakList: StatusCodeException caught during fragmentation process." << std::endl;
    }

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::EndFragmentation(*this, originalClusterListName, peakClusterListName));

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileEcalOnly", m_transProfileEcalOnly));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileMaxLayer", m_transProfileMaxLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinWeightedLayerSeparation", m_minWeightedLayerSeparation));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxWeightedLayerSeparation", m_maxWeightedLayerSeparation));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinRatioTotalShowerPeakEnergyToTotalEnergyThreshold", m_minRatioTotalShowerPeakEnergyToTotalEnergyThreshold));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyOfCandidateClusterThreshold", m_lowEnergyOfCandidateClusterThreshold));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdLow1", m_weightedLayerSeparationPhotonNeutralThresholdLow1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdLow2", m_weightedLayerSeparationPhotonNeutralThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestDistanceSeparationPhotonNeutralThresholdLow2", m_hitSeparationPhotonNeutralThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NCaloHitsCandidatePhotonNeutralThresholdLow2", m_nCaloHitsCandidatePhotonNeutralThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestDistanceSeparationPhotonNeutralThresholdLow3", m_hitSeparationPhotonNeutralThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidateToMainNeutralThresholdLow3", m_energyRatioCandidateToMainNeutralThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdLow3", m_weightedLayerSeparationPhotonNeutralThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdHigh1", m_weightedLayerSeparationPhotonNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidatePeakToClusterNeutralThresholdHigh1", m_energyRatioCandidatePeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioMainPeakToClusterNeutralThresholdHigh1", m_energyRatioMainPeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TriangularEnergyRatioMainPeakToClusterNeutralThresholdHigh1", m_triangularEnergyRatioMainPeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TriangularSumEnergyRatioMainPeakToClusterNeutralThresholdHigh1", m_triangularSumEnergyRatioMainPeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "SquareEnergyRatioCandidatePeakToClusterNeutralThresholdHigh1", m_squareEnergyRatioCandidatePeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "SquareEnergyRatioMainPeakToClusterNeutralThresholdHigh1", m_squareEnergyRatioMainPeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidateToMainNeutralThresholdHigh1", m_energyRatioCandidateToMainNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestDistanceSeparationPhotonNeutralThresholdHigh2", m_hitSeparationPhotonNeutralThresholdHigh2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidateToMainNeutralThresholdHigh2", m_energyRatioCandidateToMainNeutralThresholdHigh2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdHigh2", m_weightedLayerSeparationPhotonNeutralThresholdHigh2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonPhotonThresholdLow1", m_weightedLayerSeparationPhotonPhotonThresholdLow1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidatePeakToClusterPhotonThresholdLow1", m_energyRatioCandidatePeakToClusterPhotonThresholdLow1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonPhotonThresholdLow2", m_weightedLayerSeparationPhotonPhotonThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyOfCandidateClusterPhotonPhotonThresholdLow2", m_energyOfCandidateClusterPhotonPhotonThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonPhotonThresholdLow3", m_weightedLayerSeparationPhotonPhotonThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NCaloHitsCandidatePhotonPhotonThresholdLow3", m_nCaloHitsCandidatePhotonPhotonThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CentroidSeparationPhotonPhotonThresholdLow4", m_centroidSeparationPhotonPhotonThresholdLow4));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NCaloHitsCandidatePhotonPhotonThresholdLow4", m_nCaloHitsCandidatePhotonPhotonThresholdLow4));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonPhotonThresholdHigh1", m_weightedLayerSeparationPhotonPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidatePeakToClusterPhotonThresholdHigh1", m_energyRatioCandidatePeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioMainPeakToClusterPhotonThresholdHigh1", m_energyRatioMainPeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TriangularEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1", m_triangularEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TriangularSumEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1", m_triangularSumEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LinearEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1", m_linearEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LinearEnergyRatioMainPeakToClusterPhotonThresholdHigh1", m_linearEnergyRatioMainPeakToClusterPhotonThresholdHigh1));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
