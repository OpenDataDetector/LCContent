/**
 *  @file   LCContent/src/LCUtility/CaloHitPreparationAlgorithm.cc
 * 
 *  @brief  Implementation of the calo hit preparation algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCUtility/CaloHitPreparationAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>

using namespace pandora;

namespace lc_content
{

namespace
{
    constexpr uint64_t EMPTY_CELL_KEY = ~uint64_t(0);

    inline int16_t GridCoord(const float v, const float invCellSize)
    {
        return static_cast<int16_t>(std::floor(v * invCellSize));
    }

    inline uint64_t PackCellKey(const int16_t gx, const int16_t gy, const int16_t gz)
    {
        return (static_cast<uint64_t>(static_cast<uint16_t>(gx)) << 32u) |
               (static_cast<uint64_t>(static_cast<uint16_t>(gy)) << 16u) |
               static_cast<uint64_t>(static_cast<uint16_t>(gz));
    }

    inline uint32_t HashGridCoords(const int16_t gx, const int16_t gy, const int16_t gz, const uint32_t mask)
    {
        const uint32_t h = (static_cast<uint32_t>(static_cast<int32_t>(gx)) * 73856093u) ^
                           (static_cast<uint32_t>(static_cast<int32_t>(gy)) * 19349663u) ^
                           (static_cast<uint32_t>(static_cast<int32_t>(gz)) * 83492791u);
        return (h & mask);
    }

    // hx, hy, hz are padded with 8 elements at the end of the layer array, so _mm256_loadu_ps(hx + k)
    // is always 100% in-bounds even on the final partial vector (sEnd - k < 8), masked via tailMask.
    template <bool IsSameLayer>
    inline bool ScanIsoSpanAVX2(const float *const hx, const float *const hy, const float *const hz,
        const uint32_t sBeg, const uint32_t sEnd, const uint32_t selfIdx,
        const CartesianVector &positionVector, const float positionMagnitudeSquared,
        const float isolationCutDistanceSquared,
        const __m256 &vqx, const __m256 &vqy, const __m256 &vqz,
        const __m256 &vminX, const __m256 &vmaxX, const __m256 &vminY, const __m256 &vmaxY,
        const __m256 &vminZ, const __m256 &vmaxZ, const __m256 &vmaxIsoSep2, const __m256 &vsafeCauchy2,
        unsigned int &count, const unsigned int maxCountNeeded)
    {
        for (uint32_t k = sBeg; k < sEnd; k += 8u)
        {
            const uint32_t rem(sEnd - k);
            const unsigned int tailMask((rem >= 8u) ? 0xFFu : ((1u << rem) - 1u));

            const __m256 vx = _mm256_loadu_ps(hx + k);
            const __m256 mX = _mm256_and_ps(_mm256_cmp_ps(vx, vminX, _CMP_GE_OQ), _mm256_cmp_ps(vx, vmaxX, _CMP_LE_OQ));
            if (0u == (static_cast<unsigned int>(_mm256_movemask_ps(mX)) & tailMask))
                continue;

            const __m256 vy = _mm256_loadu_ps(hy + k);
            const __m256 mXY = _mm256_and_ps(mX, _mm256_and_ps(_mm256_cmp_ps(vy, vminY, _CMP_GE_OQ), _mm256_cmp_ps(vy, vmaxY, _CMP_LE_OQ)));
            if (0u == (static_cast<unsigned int>(_mm256_movemask_ps(mXY)) & tailMask))
                continue;

            const __m256 vz = _mm256_loadu_ps(hz + k);
            const __m256 mXYZ = _mm256_and_ps(mXY, _mm256_and_ps(_mm256_cmp_ps(vz, vminZ, _CMP_GE_OQ), _mm256_cmp_ps(vz, vmaxZ, _CMP_LE_OQ)));
            unsigned int mask = static_cast<unsigned int>(_mm256_movemask_ps(mXYZ)) & tailMask;
            if (0u == mask)
                continue;

            if (IsSameLayer && ((selfIdx - k) < 8u))
            {
                mask &= ~(1u << (selfIdx - k));
                if (0u == mask)
                    continue;
            }

            const __m256 dx = _mm256_sub_ps(vqx, vx);
            const __m256 dy = _mm256_sub_ps(vqy, vy);
            const __m256 dz = _mm256_sub_ps(vqz, vz);
            const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));

            const unsigned int validSepMask = mask & static_cast<unsigned int>(_mm256_movemask_ps(_mm256_cmp_ps(d2, vmaxIsoSep2, _CMP_LE_OQ)));
            if (0u == validSepMask)
                continue;

            const unsigned int sureMask = validSepMask & static_cast<unsigned int>(_mm256_movemask_ps(_mm256_cmp_ps(d2, vsafeCauchy2, _CMP_LT_OQ)));
            if (0u != sureMask)
            {
                count += static_cast<unsigned int>(__builtin_popcount(sureMask));
                if (count >= maxCountNeeded)
                {
                    count = maxCountNeeded;
                    return true;
                }
            }

            unsigned int remMask = validSepMask & ~sureMask;
            while (0u != remMask)
            {
                const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(remMask));
                remMask &= (remMask - 1u);
                const uint32_t idx = k + lane;
                const CartesianVector otherPos(hx[idx], hy[idx], hz[idx]);
                const CartesianVector positionDifference(positionVector - otherPos);
                const CartesianVector crossProduct(positionVector.GetCrossProduct(positionDifference));
                if ((crossProduct.GetMagnitudeSquared() / positionMagnitudeSquared) < isolationCutDistanceSquared)
                {
                    if (++count >= maxCountNeeded)
                        return true;
                }
            }
        }

        return false;
    }
} // namespace

//------------------------------------------------------------------------------------------------------------------------------------------

int32_t CaloHitPreparationAlgorithm::LayerGrid::FindCell(const int16_t gx, const int16_t gy, const int16_t gz) const
{
    if (cellHash.empty())
        return -1;

    const uint64_t key(PackCellKey(gx, gy, gz));
    const uint32_t mask(hashMask);
    const CellHashSlot *const table(cellHash.data());
    uint32_t slot(HashGridCoords(gx, gy, gz, mask));

    for (;;)
    {
        const uint64_t k(table[slot].key);
        if (k == key)
            return static_cast<int32_t>(table[slot].cellId);
        if (EMPTY_CELL_KEY == k)
            return -1;
        slot = (slot + 1u) & mask;
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void CaloHitPreparationAlgorithm::LayerGrid::EnsureSameLayerNbrs(const uint32_t cellId) const
{
    CellInfo &c(const_cast<CellInfo &>(cells[cellId]));
    if (std::numeric_limits<uint32_t>::max() != c.sameNbrOffset)
        return;

    if (cells.size() <= 1u)
    {
        c.sameNbrOffset = 0u;
        c.sameNbrCount = 0u;
        return;
    }

    const uint32_t offset(static_cast<uint32_t>(sameNbrPool.size()));
    const int16_t cx0(c.gx), cy0(c.gy), cz0(c.gz);

    for (int dgx = -1; dgx <= 1; ++dgx)
    {
        for (int dgy = -1; dgy <= 1; ++dgy)
        {
            for (int dgz = -1; dgz <= 1; ++dgz)
            {
                if ((0 == dgx) && (0 == dgy) && (0 == dgz))
                    continue;

                const int32_t nid(this->FindCell(static_cast<int16_t>(cx0 + dgx),
                    static_cast<int16_t>(cy0 + dgy), static_cast<int16_t>(cz0 + dgz)));
                if (nid >= 0)
                {
                    const CellInfo &nc(cells[nid]);
                    const NbrCellSpan sp = {nc.gx, nc.gy, nc.gz, 0, nc.start, nc.end};
                    sameNbrPool.push_back(sp);
                }
            }
        }
    }

    c.sameNbrOffset = offset;
    c.sameNbrCount = static_cast<uint16_t>(sameNbrPool.size() - offset);
}

//------------------------------------------------------------------------------------------------------------------------------------------

CaloHitPreparationAlgorithm::CaloHitPreparationAlgorithm() :
    m_caloHitMaxSeparation2(100.f * 100.f),
    m_isolationCaloHitMaxSeparation2(1000.f * 1000.f),
    m_isolationNLayers(2),
    m_isolationCutDistanceFine2(25.f * 25.f),
    m_isolationCutDistanceCoarse2(200.f * 200.f),
    m_isolationSearchSafetyFactor(2.f),
    m_isolationMaxNearbyHits(2),
    m_mipLikeMipCut(5.f),
    m_mipNCellsForNearbyHit(2),
    m_mipMaxNearbyHits(1),
    m_mipSearchDistance(100.f),
    m_isoSearchDistanceFine(50.f),
    m_isoSearchDistanceCoarse(400.f),
    m_activeLayers(0u)
{
    for (unsigned int i = 0; i < 16u; ++i)
        m_isFineGranularity[i] = -1;
}

//------------------------------------------------------------------------------------------------------------------------------------------

CaloHitPreparationAlgorithm::~CaloHitPreparationAlgorithm()
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode CaloHitPreparationAlgorithm::Run()
{
    try
    {
        for (unsigned int i = 0; i < 16u; ++i)
            m_isFineGranularity[i] = -1;

        m_mipSearchDistance = std::sqrt(m_caloHitMaxSeparation2);
        m_isoSearchDistanceFine = m_isolationSearchSafetyFactor * std::sqrt(m_isolationCutDistanceFine2);
        m_isoSearchDistanceCoarse = m_isolationSearchSafetyFactor * std::sqrt(m_isolationCutDistanceCoarse2);

        const CaloHitList *pCaloHitList(NULL);
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pCaloHitList));

        if (!pCaloHitList->empty())
        {
            const GeometryManager *const pGeometry(PandoraContentApi::GetGeometry(*this));
            const size_t totalHits(pCaloHitList->size());
            const CaloHit *const *const rawHits(pCaloHitList->data());

            m_rawHitInfos.resize(totalHits);
            RawInputHit *const rawInfos(m_rawHitInfos.data());
            m_layerCounts.clear();

            unsigned int maxLayer(0u);
            bool strictlyInc(true);
            bool strictlyDec(true);
            uintptr_t prevAddr(0u);
            uintptr_t minAddr(~uintptr_t(0));
            uintptr_t maxAddr(0u);
            uintptr_t alignXorOr(0u);
            const uintptr_t firstAddr(reinterpret_cast<uintptr_t>(rawHits[0]));

            // Single prefetched pass over CaloHit objects to extract all fields while cache-resident
            for (size_t i = 0u; i < totalHits; ++i)
            {
                if ((i + 16u) < totalHits)
                    __builtin_prefetch(rawHits[i + 16u], 0, 1);

                const CaloHit *const pHit(rawHits[i]);
                const uintptr_t addr(reinterpret_cast<uintptr_t>(pHit));
                if (i > 0u)
                {
                    if (addr <= prevAddr)
                        strictlyInc = false;
                    if (addr >= prevAddr)
                        strictlyDec = false;
                }
                if (addr < minAddr)
                    minAddr = addr;
                if (addr > maxAddr)
                    maxAddr = addr;
                alignXorOr |= (addr ^ firstAddr);
                prevAddr = addr;

                const unsigned int pl(pHit->GetPseudoLayer());
                if (pl >= m_layerCounts.size())
                    m_layerCounts.resize(pl + 1u, 0u);
                ++m_layerCounts[pl];
                if (pl > maxLayer)
                    maxLayer = pl;

                const CartesianVector &pos(pHit->GetPositionVector());
                const float x(pos.GetX()), y(pos.GetY()), z(pos.GetZ());
                const HitType ht(pHit->GetHitType());
                const unsigned int htIdx(static_cast<unsigned int>(ht));
                bool isFine(false);
                if (htIdx < 16u)
                {
                    if (m_isFineGranularity[htIdx] < 0)
                        m_isFineGranularity[htIdx] = (pGeometry->GetHitTypeGranularity(ht) <= FINE) ? 1 : 0;
                    isFine = (m_isFineGranularity[htIdx] != 0);
                }
                else
                {
                    isFine = (pGeometry->GetHitTypeGranularity(ht) <= FINE);
                }

                RawInputHit &ri(rawInfos[i]);
                ri.x = x;
                ri.y = y;
                ri.z = z;
                ri.pseudoLayer = pl;
                ri.props.pCaloHit = pHit;
                ri.props.posMagSq = x * x + y * y + z * z;
                ri.props.cellScale = pHit->GetCellLengthScale();
                ri.props.mipEnergy = pHit->GetMipEquivalentEnergy();
                ri.props.isBarrel = (BARREL == pHit->GetHitRegion()) ? 1u : 0u;
                ri.props.isMuon = (MUON == ht) ? 1u : 0u;
                ri.props.isDigital = pHit->IsDigital() ? 1u : 0u;
                ri.props.isFine = isFine ? 1u : 0u;
            }

            if (!strictlyInc && !strictlyDec)
            {
                if ((0u == (alignXorOr & 7u)) && (((maxAddr - minAddr) >> 3u) <= 0xFFFFFFFFULL))
                {
                    m_radixA.resize(totalHits);
                    m_radixB.resize(totalHits);
                    uint32_t *src(m_radixA.data());
                    uint32_t *dst(m_radixB.data());

                    uint32_t counts0[256] = {0u};
                    uint32_t counts1[256] = {0u};
                    uint32_t counts2[256] = {0u};
                    uint32_t counts3[256] = {0u};

                    for (size_t i = 0u; i < totalHits; ++i)
                    {
                        const uint32_t v(static_cast<uint32_t>((reinterpret_cast<uintptr_t>(rawHits[i]) - minAddr) >> 3u));
                        src[i] = v;
                        ++counts0[v & 0xFFu];
                        ++counts1[(v >> 8u) & 0xFFu];
                        ++counts2[(v >> 16u) & 0xFFu];
                        ++counts3[(v >> 24u) & 0xFFu];
                    }

                    uint32_t *const histPtrs[4] = {counts0, counts1, counts2, counts3};
                    for (unsigned int pass = 0u; pass < 4u; ++pass)
                    {
                        uint32_t *const hist(histPtrs[pass]);
                        const unsigned int shift(pass * 8u);
                        bool trivialPass(false);
                        uint32_t sum(0u);
                        for (unsigned int b = 0u; b < 256u; ++b)
                        {
                            const uint32_t c(hist[b]);
                            if (c == totalHits)
                            {
                                trivialPass = true;
                                break;
                            }
                            hist[b] = sum;
                            sum += c;
                        }
                        if (trivialPass)
                            continue;

                        for (size_t i = 0u; i < totalHits; ++i)
                        {
                            const uint32_t v(src[i]);
                            dst[hist[(v >> shift) & 0xFFu]++] = v;
                        }
                        std::swap(src, dst);
                    }

                    for (size_t i = 1u; i < totalHits; ++i)
                    {
                        if (src[i] == src[i - 1u])
                            throw StatusCodeException(STATUS_CODE_ALREADY_PRESENT);
                    }
                }
                else
                {
                    m_sortedHits.assign(rawHits, rawHits + totalHits);
                    std::sort(m_sortedHits.begin(), m_sortedHits.end());
                    if (std::adjacent_find(m_sortedHits.begin(), m_sortedHits.end()) != m_sortedHits.end())
                        throw StatusCodeException(STATUS_CODE_ALREADY_PRESENT);
                }
            }

            m_activeLayers = maxLayer + 1u;
            if (m_rawIdxByLayer.size() < m_activeLayers)
                m_rawIdxByLayer.resize(m_activeLayers);

            for (unsigned int pl = 0u; pl <= maxLayer; ++pl)
            {
                m_rawIdxByLayer[pl].clear();
                if (m_layerCounts[pl] > 0u)
                    m_rawIdxByLayer[pl].reserve(m_layerCounts[pl]);
            }

            for (uint32_t i = 0u; i < static_cast<uint32_t>(totalHits); ++i)
            {
                m_rawIdxByLayer[rawInfos[i].pseudoLayer].push_back(i);
            }

            this->InitializeLayerGrids(maxLayer);

            for (unsigned int pl = 0u; pl <= maxLayer; ++pl)
            {
                const uint32_t nCells(static_cast<uint32_t>(m_layerGrids[pl].cells.size()));
                for (uint32_t c = 0u; c < nCells; ++c)
                {
                    this->ProcessCellHits(pl, c);
                }
            }
        }
    }
    catch (StatusCodeException &statusCodeException)
    {
        std::cout << "CaloHitPreparationAlgorithm: Failed to calculate calo hit properties, " << statusCodeException.ToString() << std::endl;
        return statusCodeException.GetStatusCode();
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void CaloHitPreparationAlgorithm::InitializeLayerGrids(const unsigned int maxLayer)
{
    const unsigned int nLayers(maxLayer + 1u);
    if (m_layerGrids.size() < nLayers)
        m_layerGrids.resize(nLayers);

    const RawInputHit *const rawInfos(m_rawHitInfos.data());
    const CellHashSlot emptySlot = {EMPTY_CELL_KEY, 0u, 0u};

    for (unsigned int pl = 0u; pl < nLayers; ++pl)
    {
        LayerGrid &grid(m_layerGrids[pl]);
        grid.cells.clear();
        grid.sameNbrPool.clear();

        const std::vector<uint32_t> &rawIndices(m_rawIdxByLayer[pl]);
        const uint32_t n(static_cast<uint32_t>(rawIndices.size()));
        if (0u == n)
        {
            grid.hx.clear();
            grid.hy.clear();
            grid.hz.clear();
            grid.props.clear();
            grid.cellHash.clear();
            grid.hashMask = 0u;
            continue;
        }

        uint32_t hashCap(128u);
        const uint32_t targetInitCap(std::max<uint32_t>(128u, n / 3u));
        while (hashCap < targetInitCap)
            hashCap <<= 1u;

        grid.hashMask = hashCap - 1u;
        grid.cellHash.assign(hashCap, emptySlot);
        if (grid.cells.capacity() < (n / 12u + 16u))
            grid.cells.reserve(n / 12u + 16u);

        m_buildScratch.resize(n);
        BuildHitScratch *const scratch(m_buildScratch.data());
        const uint32_t *const idxSrc(rawIndices.data());

        bool hasCoarse(false);
        for (uint32_t i = 0u; i < n; ++i)
        {
            if (0u == rawInfos[idxSrc[i]].props.isFine)
            {
                hasCoarse = true;
                break;
            }
        }

        const float fineCellSize(std::max(100.f, std::max(m_isoSearchDistanceFine + 25.f, m_mipSearchDistance)));
        grid.cellSize = hasCoarse ?
            std::max(5.f * fineCellSize, std::max(m_isoSearchDistanceCoarse + 50.f, m_mipSearchDistance)) :
            fineCellSize;
        grid.invCellSize = 1.f / grid.cellSize;
        const float invCell(grid.invCellSize);

        auto insertOrFindCell = [&](const int16_t gx, const int16_t gy, const int16_t gz) -> uint32_t
        {
            const uint64_t key(PackCellKey(gx, gy, gz));
            uint32_t mask(grid.hashMask);
            CellHashSlot *table(grid.cellHash.data());
            uint32_t slot(HashGridCoords(gx, gy, gz, mask));

            for (;;)
            {
                const uint64_t k(table[slot].key);
                if (k == key)
                    return table[slot].cellId;
                if (EMPTY_CELL_KEY == k)
                    break;
                slot = (slot + 1u) & mask;
            }

            const uint32_t newCellId(static_cast<uint32_t>(grid.cells.size()));
            if (((newCellId + 1u) * 4u) > hashCap)
            {
                hashCap <<= 1u;
                mask = hashCap - 1u;
                grid.hashMask = mask;
                grid.cellHash.assign(hashCap, emptySlot);
                table = grid.cellHash.data();

                for (uint32_t ci = 0u; ci < newCellId; ++ci)
                {
                    const CellInfo &existing(grid.cells[ci]);
                    uint32_t rSlot(HashGridCoords(existing.gx, existing.gy, existing.gz, mask));
                    while (EMPTY_CELL_KEY != table[rSlot].key)
                        rSlot = (rSlot + 1u) & mask;
                    table[rSlot].key = PackCellKey(existing.gx, existing.gy, existing.gz);
                    table[rSlot].cellId = ci;
                }

                slot = HashGridCoords(gx, gy, gz, mask);
                while (EMPTY_CELL_KEY != table[slot].key)
                    slot = (slot + 1u) & mask;
            }

            table[slot].key = key;
            table[slot].cellId = newCellId;

            CellInfo ci;
            ci.gx = gx;
            ci.gy = gy;
            ci.gz = gz;
            ci.sameNbrCount = 0u;
            ci.start = 0u;
            ci.end = 0u;
            ci.sameNbrOffset = std::numeric_limits<uint32_t>::max();
            grid.cells.push_back(ci);
            return newCellId;
        };

        for (uint32_t i = 0u; i < n; ++i)
        {
            const uint32_t rawIdx(idxSrc[i]);
            const RawInputHit &ri(rawInfos[rawIdx]);
            const uint32_t cellId(insertOrFindCell(GridCoord(ri.x, invCell), GridCoord(ri.y, invCell), GridCoord(ri.z, invCell)));
            ++grid.cells[cellId].end;
            scratch[i].rawIdx = rawIdx;
            scratch[i].cellId = cellId;
        }

        const uint32_t nCells(static_cast<uint32_t>(grid.cells.size()));
        m_cellWriteCursors.resize(nCells);
        uint32_t *const cursors(m_cellWriteCursors.data());
        uint32_t running(0u);
        for (uint32_t c = 0u; c < nCells; ++c)
        {
            const uint32_t cnt(grid.cells[c].end);
            grid.cells[c].start = running;
            cursors[c] = running;
            running += cnt;
            grid.cells[c].end = running;
        }

        grid.hx.resize(n + 8u, 1.e30f);
        grid.hy.resize(n + 8u, 1.e30f);
        grid.hz.resize(n + 8u, 1.e30f);
        grid.props.resize(n);

        float *const hx(grid.hx.data());
        float *const hy(grid.hy.data());
        float *const hz(grid.hz.data());
        HitProps *const dstProps(grid.props.data());

        for (uint32_t i = 0u; i < n; ++i)
        {
            const RawInputHit &ri(rawInfos[scratch[i].rawIdx]);
            const uint32_t pos(cursors[scratch[i].cellId]++);
            hx[pos] = ri.x;
            hy[pos] = ri.y;
            hz[pos] = ri.z;
            dstProps[pos] = ri.props;
        }
        for (uint32_t pad = 0u; pad < 8u; ++pad)
        {
            hx[n + pad] = 1.e30f;
            hy[n + pad] = 1.e30f;
            hz[n + pad] = 1.e30f;
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void CaloHitPreparationAlgorithm::ProcessCellHits(const unsigned int pseudoLayer, const uint32_t cellId)
{
    static const PandoraContentApi::CaloHit::Metadata mipOnlyMeta = []() {
        PandoraContentApi::CaloHit::Metadata m;
        m.m_isPossibleMip = true;
        return m;
    }();
    static const PandoraContentApi::CaloHit::Metadata isoOnlyMeta = []() {
        PandoraContentApi::CaloHit::Metadata m;
        m.m_isIsolated = true;
        return m;
    }();
    static const PandoraContentApi::CaloHit::Metadata mipAndIsoMeta = []() {
        PandoraContentApi::CaloHit::Metadata m;
        m.m_isPossibleMip = true;
        m.m_isIsolated = true;
        return m;
    }();

    const LayerGrid &grid(m_layerGrids[pseudoLayer]);
    const CellInfo &cell(grid.cells[cellId]);
    const int16_t cx0(cell.gx), cy0(cell.gy), cz0(cell.gz);
    const float srcCellSize(grid.cellSize);
    const float cellMidX((static_cast<float>(cx0) + 0.5f) * srcCellSize);
    const float cellMidY((static_cast<float>(cy0) + 0.5f) * srcCellSize);
    const float cellMidZ((static_cast<float>(cz0) + 0.5f) * srcCellSize);
    const uint32_t sBeg(cell.start), sEnd(cell.end);
    const float *const hx(grid.hx.data());
    const float *const hy(grid.hy.data());
    const float *const hz(grid.hz.data());
    const HitProps *const propsArr(grid.props.data());

    const unsigned int isolationMaxLayer(pseudoLayer + m_isolationNLayers);
    const unsigned int isolationMinLayer((pseudoLayer < m_isolationNLayers) ? 0u : pseudoLayer - m_isolationNLayers);

    AdjLayerNbrCache plusCache[4];
    AdjLayerNbrCache minusCache[4];
    for (unsigned int d = 0u; d < 4u; ++d)
    {
        plusCache[d].count = -1;
        minusCache[d].count = -1;
    }

    for (uint32_t idx = sBeg; idx < sEnd; ++idx)
    {
        const HitProps &hp(propsArr[idx]);
        const float qx(hx[idx]), qy(hy[idx]), qz(hz[idx]);
        const CartesianVector positionVector(qx, qy, qz);

        bool setMip(false);
        if (0u != hp.isMuon)
        {
            setMip = true;
        }
        else
        {
            bool passMipEnergy(0u != hp.isDigital);
            if (!passMipEnergy)
            {
                const float posMag(std::sqrt(hp.posMagSq));
                const float angularCorrection((0u != hp.isBarrel) ?
                    posMag / std::sqrt(qx * qx + qy * qy) :
                    posMag / std::fabs(qz));
                passMipEnergy = (hp.mipEnergy <= (m_mipLikeMipCut * angularCorrection));
            }

            if (passMipEnergy && (m_mipMaxNearbyHits >= this->MipCountNearbyHits(pseudoLayer, cellId, idx, qx, qy, qz, hp)))
                setMip = true;
        }

        const float positionMagnitudeSquared(hp.posMagSq);
        const bool isFine(0u != hp.isFine);
        const float isolationCutDistanceSquared(isFine ? m_isolationCutDistanceFine2 : m_isolationCutDistanceCoarse2);
        const float searchDistance(isFine ? m_isoSearchDistanceFine : m_isoSearchDistanceCoarse);
        const KDTreeCube searchRegionIso(build_3d_kd_search_region(positionVector, searchDistance, searchDistance, searchDistance));

        const float srcInvCell(grid.invCellSize);
        const int16_t srcGxLo(GridCoord(searchRegionIso.dimmin[0], srcInvCell));
        const int16_t srcGxHi(GridCoord(searchRegionIso.dimmax[0], srcInvCell));
        const int16_t srcGyLo(GridCoord(searchRegionIso.dimmin[1], srcInvCell));
        const int16_t srcGyHi(GridCoord(searchRegionIso.dimmax[1], srcInvCell));
        const int16_t srcGzLo(GridCoord(searchRegionIso.dimmin[2], srcInvCell));
        const int16_t srcGzHi(GridCoord(searchRegionIso.dimmax[2], srcInvCell));

        bool isIsolated(true);
        unsigned int isolationNearbyHits(0u);

        if (m_isolationMaxNearbyHits > 0u)
        {
            isolationNearbyHits += this->IsolationCountSameLayer(pseudoLayer, cellId, idx,
                srcGxLo, srcGxHi, srcGyLo, srcGyHi, srcGzLo, srcGzHi,
                positionVector, positionMagnitudeSquared, isolationCutDistanceSquared, searchRegionIso, m_isolationMaxNearbyHits);
            isIsolated = (isolationNearbyHits < m_isolationMaxNearbyHits);
        }

        for (unsigned int d = 1u; isIsolated && (d <= m_isolationNLayers); ++d)
        {
            const unsigned int plusLayer(pseudoLayer + d);
            if ((plusLayer <= isolationMaxLayer) && (plusLayer < m_activeLayers) && !m_layerGrids[plusLayer].cells.empty())
            {
                const LayerGrid &adjGrid(m_layerGrids[plusLayer]);
                const bool sameGrid(adjGrid.cellSize == srcCellSize);
                const float adjInv(adjGrid.invCellSize);
                const int16_t acx(sameGrid ? cx0 : GridCoord(cellMidX, adjInv));
                const int16_t acy(sameGrid ? cy0 : GridCoord(cellMidY, adjInv));
                const int16_t acz(sameGrid ? cz0 : GridCoord(cellMidZ, adjInv));
                const int16_t agxLo(sameGrid ? srcGxLo : GridCoord(searchRegionIso.dimmin[0], adjInv));
                const int16_t agxHi(sameGrid ? srcGxHi : GridCoord(searchRegionIso.dimmax[0], adjInv));
                const int16_t agyLo(sameGrid ? srcGyLo : GridCoord(searchRegionIso.dimmin[1], adjInv));
                const int16_t agyHi(sameGrid ? srcGyHi : GridCoord(searchRegionIso.dimmax[1], adjInv));
                const int16_t agzLo(sameGrid ? srcGzLo : GridCoord(searchRegionIso.dimmin[2], adjInv));
                const int16_t agzHi(sameGrid ? srcGzHi : GridCoord(searchRegionIso.dimmax[2], adjInv));
                const unsigned int maxNeeded(m_isolationMaxNearbyHits - isolationNearbyHits);
                AdjLayerNbrCache *const pCache((d <= 4u) ? &plusCache[d - 1u] : NULL);
                isolationNearbyHits += this->IsolationCountAdjLayer(plusLayer, acx, acy, acz,
                    agxLo, agxHi, agyLo, agyHi, agzLo, agzHi,
                    pCache, positionVector, positionMagnitudeSquared, isolationCutDistanceSquared, searchRegionIso, maxNeeded);
                isIsolated = (isolationNearbyHits < m_isolationMaxNearbyHits);
            }

            if (isIsolated && (pseudoLayer >= d))
            {
                const unsigned int minusLayer(pseudoLayer - d);
                if ((minusLayer >= isolationMinLayer) && (minusLayer < m_activeLayers) && !m_layerGrids[minusLayer].cells.empty())
                {
                    const LayerGrid &adjGrid(m_layerGrids[minusLayer]);
                    const bool sameGrid(adjGrid.cellSize == srcCellSize);
                    const float adjInv(adjGrid.invCellSize);
                    const int16_t acx(sameGrid ? cx0 : GridCoord(cellMidX, adjInv));
                    const int16_t acy(sameGrid ? cy0 : GridCoord(cellMidY, adjInv));
                    const int16_t acz(sameGrid ? cz0 : GridCoord(cellMidZ, adjInv));
                    const int16_t agxLo(sameGrid ? srcGxLo : GridCoord(searchRegionIso.dimmin[0], adjInv));
                    const int16_t agxHi(sameGrid ? srcGxHi : GridCoord(searchRegionIso.dimmax[0], adjInv));
                    const int16_t agyLo(sameGrid ? srcGyLo : GridCoord(searchRegionIso.dimmin[1], adjInv));
                    const int16_t agyHi(sameGrid ? srcGyHi : GridCoord(searchRegionIso.dimmax[1], adjInv));
                    const int16_t agzLo(sameGrid ? srcGzLo : GridCoord(searchRegionIso.dimmin[2], adjInv));
                    const int16_t agzHi(sameGrid ? srcGzHi : GridCoord(searchRegionIso.dimmax[2], adjInv));
                    const unsigned int maxNeeded(m_isolationMaxNearbyHits - isolationNearbyHits);
                    AdjLayerNbrCache *const pCache((d <= 4u) ? &minusCache[d - 1u] : NULL);
                    isolationNearbyHits += this->IsolationCountAdjLayer(minusLayer, acx, acy, acz,
                        agxLo, agxHi, agyLo, agyHi, agzLo, agzHi,
                        pCache, positionVector, positionMagnitudeSquared, isolationCutDistanceSquared, searchRegionIso, maxNeeded);
                    isIsolated = (isolationNearbyHits < m_isolationMaxNearbyHits);
                }
            }
        }

        if (setMip)
        {
            const PandoraContentApi::CaloHit::Metadata &meta(isIsolated ? mipAndIsoMeta : mipOnlyMeta);
            PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, hp.pCaloHit, meta));
        }
        else if (isIsolated)
        {
            PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, hp.pCaloHit, isoOnlyMeta));
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

unsigned int CaloHitPreparationAlgorithm::IsolationCountSameLayer(const unsigned int searchLayer, const uint32_t queryCellId,
    const uint32_t selfLocalIdx, const int16_t gxLo, const int16_t gxHi, const int16_t gyLo, const int16_t gyHi,
    const int16_t gzLo, const int16_t gzHi, const CartesianVector &positionVector, const float positionMagnitudeSquared,
    const float isolationCutDistanceSquared, const KDTreeCube &searchRegionIso, const unsigned int maxCountNeeded) const
{
    const LayerGrid &grid(m_layerGrids[searchLayer]);
    const float *const hx(grid.hx.data());
    const float *const hy(grid.hy.data());
    const float *const hz(grid.hz.data());
    const CellInfo *const cells(grid.cells.data());
    const CellInfo &qCell(cells[queryCellId]);

    const float qx(positionVector.GetX()), qy(positionVector.GetY()), qz(positionVector.GetZ());
    const float minX(searchRegionIso.dimmin[0]), maxX(searchRegionIso.dimmax[0]);
    const float minY(searchRegionIso.dimmin[1]), maxY(searchRegionIso.dimmax[1]);
    const float minZ(searchRegionIso.dimmin[2]), maxZ(searchRegionIso.dimmax[2]);
    const float maxIsoSep2(m_isolationCaloHitMaxSeparation2);
    const float safeCauchyCut2(std::min(maxIsoSep2, isolationCutDistanceSquared * 0.9998f));

    const __m256 vqx(_mm256_set1_ps(qx)), vqy(_mm256_set1_ps(qy)), vqz(_mm256_set1_ps(qz));
    const __m256 vminX(_mm256_set1_ps(minX)), vmaxX(_mm256_set1_ps(maxX));
    const __m256 vminY(_mm256_set1_ps(minY)), vmaxY(_mm256_set1_ps(maxY));
    const __m256 vminZ(_mm256_set1_ps(minZ)), vmaxZ(_mm256_set1_ps(maxZ));
    const __m256 vmaxIsoSep2(_mm256_set1_ps(maxIsoSep2));
    const __m256 vsafeCauchy2(_mm256_set1_ps(safeCauchyCut2));

    unsigned int count(0u);

    // 1. Center cell first (zero hash lookups!)
    if (ScanIsoSpanAVX2<true>(hx, hy, hz, qCell.start, qCell.end, selfLocalIdx, positionVector, positionMagnitudeSquared,
            isolationCutDistanceSquared, vqx, vqy, vqz, vminX, vmaxX, vminY, vmaxY, vminZ, vmaxZ, vmaxIsoSep2, vsafeCauchy2, count, maxCountNeeded))
    {
        return count;
    }

    const int16_t cx0(qCell.gx), cy0(qCell.gy), cz0(qCell.gz);

    if ((gxLo == cx0) && (gxHi == cx0) && (gyLo == cy0) && (gyHi == cy0) && (gzLo == cz0) && (gzHi == cz0))
        return count;

    // 2. Remaining 3x3x3 core neighbor cells (cached once per occupied cell!)
    grid.EnsureSameLayerNbrs(queryCellId);
    const NbrCellSpan *const nbrSpans(grid.sameNbrPool.data() + qCell.sameNbrOffset);
    const uint16_t nNbrs(qCell.sameNbrCount);
    for (uint16_t m = 0u; m < nNbrs; ++m)
    {
        const NbrCellSpan &nc(nbrSpans[m]);
        if ((nc.gx < gxLo) || (nc.gx > gxHi) || (nc.gy < gyLo) || (nc.gy > gyHi) || (nc.gz < gzLo) || (nc.gz > gzHi))
            continue;

        if (ScanIsoSpanAVX2<false>(hx, hy, hz, nc.start, nc.end, selfLocalIdx, positionVector, positionMagnitudeSquared,
                isolationCutDistanceSquared, vqx, vqy, vqz, vminX, vmaxX, vminY, vmaxY, vminZ, vmaxZ, vmaxIsoSep2, vsafeCauchy2, count, maxCountNeeded))
        {
            return count;
        }
    }

    // 3. Outer shell only if searchRegionIso extends beyond 3x3x3 core (e.g. coarse granularity 400 mm)
    if ((gxLo < cx0 - 1) || (gxHi > cx0 + 1) || (gyLo < cy0 - 1) || (gyHi > cy0 + 1) || (gzLo < cz0 - 1) || (gzHi > cz0 + 1))
    {
        const uint64_t boxCells = static_cast<uint64_t>(gxHi - gxLo + 1) *
                                  static_cast<uint64_t>(gyHi - gyLo + 1) *
                                  static_cast<uint64_t>(gzHi - gzLo + 1);
        const uint32_t nCellsTotal(static_cast<uint32_t>(grid.cells.size()));

        if (boxCells <= nCellsTotal)
        {
            for (int16_t gx = gxLo; gx <= gxHi; ++gx)
            {
                for (int16_t gy = gyLo; gy <= gyHi; ++gy)
                {
                    for (int16_t gz = gzLo; gz <= gzHi; ++gz)
                    {
                        if ((gx >= cx0 - 1) && (gx <= cx0 + 1) && (gy >= cy0 - 1) && (gy <= cy0 + 1) && (gz >= cz0 - 1) && (gz <= cz0 + 1))
                            continue;

                        const int32_t nid(grid.FindCell(gx, gy, gz));
                        if (nid >= 0)
                        {
                            const CellInfo &nc(cells[nid]);
                            if (ScanIsoSpanAVX2<false>(hx, hy, hz, nc.start, nc.end, selfLocalIdx, positionVector, positionMagnitudeSquared,
                                    isolationCutDistanceSquared, vqx, vqy, vqz, vminX, vmaxX, vminY, vmaxY, vminZ, vmaxZ, vmaxIsoSep2, vsafeCauchy2, count, maxCountNeeded))
                            {
                                return count;
                            }
                        }
                    }
                }
            }
        }
        else
        {
            for (uint32_t ci = 0u; ci < nCellsTotal; ++ci)
            {
                const CellInfo &nc(cells[ci]);
                if ((nc.gx < gxLo) || (nc.gx > gxHi) || (nc.gy < gyLo) || (nc.gy > gyHi) || (nc.gz < gzLo) || (nc.gz > gzHi))
                    continue;
                if ((nc.gx >= cx0 - 1) && (nc.gx <= cx0 + 1) && (nc.gy >= cy0 - 1) && (nc.gy <= cy0 + 1) && (nc.gz >= cz0 - 1) && (nc.gz <= cz0 + 1))
                    continue;

                if (ScanIsoSpanAVX2<false>(hx, hy, hz, nc.start, nc.end, selfLocalIdx, positionVector, positionMagnitudeSquared,
                        isolationCutDistanceSquared, vqx, vqy, vqz, vminX, vmaxX, vminY, vmaxY, vminZ, vmaxZ, vmaxIsoSep2, vsafeCauchy2, count, maxCountNeeded))
                {
                    return count;
                }
            }
        }
    }

    return count;
}

//------------------------------------------------------------------------------------------------------------------------------------------

unsigned int CaloHitPreparationAlgorithm::IsolationCountAdjLayer(const unsigned int searchLayer,
    const int16_t cx0, const int16_t cy0, const int16_t cz0,
    const int16_t gxLo, const int16_t gxHi, const int16_t gyLo, const int16_t gyHi, const int16_t gzLo, const int16_t gzHi,
    AdjLayerNbrCache *const pAdjCache, const CartesianVector &positionVector, const float positionMagnitudeSquared,
    const float isolationCutDistanceSquared, const KDTreeCube &searchRegionIso, const unsigned int maxCountNeeded) const
{
    const LayerGrid &grid(m_layerGrids[searchLayer]);
    const float *const hx(grid.hx.data());
    const float *const hy(grid.hy.data());
    const float *const hz(grid.hz.data());
    const CellInfo *const cells(grid.cells.data());

    const float qx(positionVector.GetX()), qy(positionVector.GetY()), qz(positionVector.GetZ());
    const float minX(searchRegionIso.dimmin[0]), maxX(searchRegionIso.dimmax[0]);
    const float minY(searchRegionIso.dimmin[1]), maxY(searchRegionIso.dimmax[1]);
    const float minZ(searchRegionIso.dimmin[2]), maxZ(searchRegionIso.dimmax[2]);
    const float maxIsoSep2(m_isolationCaloHitMaxSeparation2);
    const float safeCauchyCut2(std::min(maxIsoSep2, isolationCutDistanceSquared * 0.9998f));

    const __m256 vqx(_mm256_set1_ps(qx)), vqy(_mm256_set1_ps(qy)), vqz(_mm256_set1_ps(qz));
    const __m256 vminX(_mm256_set1_ps(minX)), vmaxX(_mm256_set1_ps(maxX));
    const __m256 vminY(_mm256_set1_ps(minY)), vmaxY(_mm256_set1_ps(maxY));
    const __m256 vminZ(_mm256_set1_ps(minZ)), vmaxZ(_mm256_set1_ps(maxZ));
    const __m256 vmaxIsoSep2(_mm256_set1_ps(maxIsoSep2));
    const __m256 vsafeCauchy2(_mm256_set1_ps(safeCauchyCut2));

    unsigned int count(0u);

    AdjLayerNbrCache localCache;
    AdjLayerNbrCache *const cache((NULL != pAdjCache) ? pAdjCache : &localCache);
    if (NULL == pAdjCache)
        localCache.count = -1;

    if (cache->count < 0)
    {
        int8_t cnt(0);
        const int32_t centerId(grid.FindCell(cx0, cy0, cz0));
        if (centerId >= 0)
        {
            const CellInfo &cc(cells[centerId]);
            cache->spans[cnt++] = NbrCellSpan{cc.gx, cc.gy, cc.gz, 0, cc.start, cc.end};
        }

        for (int dgx = -1; dgx <= 1; ++dgx)
        {
            for (int dgy = -1; dgy <= 1; ++dgy)
            {
                for (int dgz = -1; dgz <= 1; ++dgz)
                {
                    if ((0 == dgx) && (0 == dgy) && (0 == dgz))
                        continue;

                    const int32_t nid(grid.FindCell(static_cast<int16_t>(cx0 + dgx),
                        static_cast<int16_t>(cy0 + dgy), static_cast<int16_t>(cz0 + dgz)));
                    if (nid >= 0)
                    {
                        const CellInfo &nc(cells[nid]);
                        cache->spans[cnt++] = NbrCellSpan{nc.gx, nc.gy, nc.gz, 0, nc.start, nc.end};
                    }
                }
            }
        }
        cache->count = cnt;
    }

    const uint8_t nCore(static_cast<uint8_t>(cache->count));
    for (uint8_t m = 0u; m < nCore; ++m)
    {
        const NbrCellSpan &nc(cache->spans[m]);
        if ((nc.gx < gxLo) || (nc.gx > gxHi) || (nc.gy < gyLo) || (nc.gy > gyHi) || (nc.gz < gzLo) || (nc.gz > gzHi))
            continue;

        if (ScanIsoSpanAVX2<false>(hx, hy, hz, nc.start, nc.end, 0u, positionVector, positionMagnitudeSquared,
                isolationCutDistanceSquared, vqx, vqy, vqz, vminX, vmaxX, vminY, vmaxY, vminZ, vmaxZ, vmaxIsoSep2, vsafeCauchy2, count, maxCountNeeded))
        {
            return count;
        }
    }

    if ((gxLo < cx0 - 1) || (gxHi > cx0 + 1) || (gyLo < cy0 - 1) || (gyHi > cy0 + 1) || (gzLo < cz0 - 1) || (gzHi > cz0 + 1))
    {
        const uint64_t boxCells = static_cast<uint64_t>(gxHi - gxLo + 1) *
                                  static_cast<uint64_t>(gyHi - gyLo + 1) *
                                  static_cast<uint64_t>(gzHi - gzLo + 1);
        const uint32_t nCellsTotal(static_cast<uint32_t>(grid.cells.size()));

        if (boxCells <= nCellsTotal)
        {
            for (int16_t gx = gxLo; gx <= gxHi; ++gx)
            {
                for (int16_t gy = gyLo; gy <= gyHi; ++gy)
                {
                    for (int16_t gz = gzLo; gz <= gzHi; ++gz)
                    {
                        if ((gx >= cx0 - 1) && (gx <= cx0 + 1) && (gy >= cy0 - 1) && (gy <= cy0 + 1) && (gz >= cz0 - 1) && (gz <= cz0 + 1))
                            continue;

                        const int32_t nid(grid.FindCell(gx, gy, gz));
                        if (nid >= 0)
                        {
                            const CellInfo &nc(cells[nid]);
                            if (ScanIsoSpanAVX2<false>(hx, hy, hz, nc.start, nc.end, 0u, positionVector, positionMagnitudeSquared,
                                    isolationCutDistanceSquared, vqx, vqy, vqz, vminX, vmaxX, vminY, vmaxY, vminZ, vmaxZ, vmaxIsoSep2, vsafeCauchy2, count, maxCountNeeded))
                            {
                                return count;
                            }
                        }
                    }
                }
            }
        }
        else
        {
            for (uint32_t ci = 0u; ci < nCellsTotal; ++ci)
            {
                const CellInfo &nc(cells[ci]);
                if ((nc.gx < gxLo) || (nc.gx > gxHi) || (nc.gy < gyLo) || (nc.gy > gyHi) || (nc.gz < gzLo) || (nc.gz > gzHi))
                    continue;
                if ((nc.gx >= cx0 - 1) && (nc.gx <= cx0 + 1) && (nc.gy >= cy0 - 1) && (nc.gy <= cy0 + 1) && (nc.gz >= cz0 - 1) && (nc.gz <= cz0 + 1))
                    continue;

                if (ScanIsoSpanAVX2<false>(hx, hy, hz, nc.start, nc.end, 0u, positionVector, positionMagnitudeSquared,
                        isolationCutDistanceSquared, vqx, vqy, vqz, vminX, vmaxX, vminY, vmaxY, vminZ, vmaxZ, vmaxIsoSep2, vsafeCauchy2, count, maxCountNeeded))
                {
                    return count;
                }
            }
        }
    }

    return count;
}

//------------------------------------------------------------------------------------------------------------------------------------------

unsigned int CaloHitPreparationAlgorithm::MipCountNearbyHits(const unsigned int searchLayer, const uint32_t queryCellId,
    const uint32_t selfLocalIdx, const float qx, const float qy, const float qz, const HitProps &hitProps) const
{
    const float mipNCellsForNearbyHit(m_mipNCellsForNearbyHit + 0.5f);
    const float cellCut(mipNCellsForNearbyHit * hitProps.cellScale);

    const bool isHitInBarrelRegion(0u != hitProps.isBarrel);
    const float xySpan(std::min(m_mipSearchDistance, cellCut * 1.0001f + 1e-2f));
    const float zSpan(isHitInBarrelRegion ? xySpan : m_mipSearchDistance);

    const float minX(qx - xySpan), maxX(qx + xySpan);
    const float minY(qy - xySpan), maxY(qy + xySpan);
    const float minZ(qz - zSpan), maxZ(qz + zSpan);

    const LayerGrid &grid(m_layerGrids[searchLayer]);
    const float *const hx(grid.hx.data());
    const float *const hy(grid.hy.data());
    const float *const hz(grid.hz.data());
    const CellInfo *const cells(grid.cells.data());
    const CellInfo &qCell(cells[queryCellId]);

    const unsigned int maxAllowed(m_mipMaxNearbyHits);
    const float maxSep2(m_caloHitMaxSeparation2);
    const CartesianVector queryPos(qx, qy, qz);

    const __m256 vminX(_mm256_set1_ps(minX)), vmaxX(_mm256_set1_ps(maxX));
    const __m256 vminY(_mm256_set1_ps(minY)), vmaxY(_mm256_set1_ps(maxY));
    const __m256 vminZ(_mm256_set1_ps(minZ)), vmaxZ(_mm256_set1_ps(maxZ));

    unsigned int nearbyHitsFound(0u);

    auto checkExactMipHit = [&](const uint32_t idx) -> bool
    {
        const CartesianVector otherPos(hx[idx], hy[idx], hz[idx]);
        const CartesianVector positionDifference(queryPos - otherPos);
        if (positionDifference.GetMagnitudeSquared() > maxSep2)
            return false;

        const float adx(std::fabs(positionDifference.GetX()));
        const float ady(std::fabs(positionDifference.GetY()));
        if ((adx < cellCut) && (ady < cellCut))
        {
            if (isHitInBarrelRegion)
            {
                if ((std::fabs(positionDifference.GetZ()) < cellCut) && (std::sqrt(adx * adx + ady * ady) < cellCut))
                {
                    ++nearbyHitsFound;
                    return (nearbyHitsFound > maxAllowed);
                }
            }
            else
            {
                ++nearbyHitsFound;
                return (nearbyHitsFound > maxAllowed);
            }
        }
        return false;
    };

    auto scanSpan = [&](const uint32_t sBeg, const uint32_t sEnd, const bool excludeSelf) -> bool
    {
        for (uint32_t k = sBeg; k < sEnd; k += 8u)
        {
            const uint32_t rem(sEnd - k);
            const unsigned int tailMask((rem >= 8u) ? 0xFFu : ((1u << rem) - 1u));

            const __m256 vx = _mm256_loadu_ps(hx + k);
            const __m256 mX = _mm256_and_ps(_mm256_cmp_ps(vx, vminX, _CMP_GE_OQ), _mm256_cmp_ps(vx, vmaxX, _CMP_LE_OQ));
            if (0u == (static_cast<unsigned int>(_mm256_movemask_ps(mX)) & tailMask))
                continue;

            const __m256 vy = _mm256_loadu_ps(hy + k);
            const __m256 mXY = _mm256_and_ps(mX, _mm256_and_ps(_mm256_cmp_ps(vy, vminY, _CMP_GE_OQ), _mm256_cmp_ps(vy, vmaxY, _CMP_LE_OQ)));
            if (0u == (static_cast<unsigned int>(_mm256_movemask_ps(mXY)) & tailMask))
                continue;

            const __m256 vz = _mm256_loadu_ps(hz + k);
            const __m256 mXYZ = _mm256_and_ps(mXY, _mm256_and_ps(_mm256_cmp_ps(vz, vminZ, _CMP_GE_OQ), _mm256_cmp_ps(vz, vmaxZ, _CMP_LE_OQ)));
            unsigned int mask = static_cast<unsigned int>(_mm256_movemask_ps(mXYZ)) & tailMask;
            if (excludeSelf && ((selfLocalIdx - k) < 8u))
                mask &= ~(1u << (selfLocalIdx - k));

            while (0u != mask)
            {
                const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                if (checkExactMipHit(k + lane))
                    return true;
            }
        }
        return false;
    };

    // 1. Center cell first
    if (scanSpan(qCell.start, qCell.end, true))
        return nearbyHitsFound;

    const int16_t cx0(qCell.gx), cy0(qCell.gy), cz0(qCell.gz);
    const float invCell(grid.invCellSize);
    const int16_t gxLo(GridCoord(minX, invCell)), gxHi(GridCoord(maxX, invCell));
    const int16_t gyLo(GridCoord(minY, invCell)), gyHi(GridCoord(maxY, invCell));
    const int16_t gzLo(GridCoord(minZ, invCell)), gzHi(GridCoord(maxZ, invCell));

    // Skip neighbor resolution altogether when search box lies strictly inside center cell!
    if ((gxLo == cx0) && (gxHi == cx0) && (gyLo == cy0) && (gyHi == cy0) && (gzLo == cz0) && (gzHi == cz0))
        return nearbyHitsFound;

    // 2. Cached 3x3x3 neighbor cells
    grid.EnsureSameLayerNbrs(queryCellId);
    const NbrCellSpan *const nbrSpans(grid.sameNbrPool.data() + qCell.sameNbrOffset);
    const uint16_t nNbrs(qCell.sameNbrCount);
    for (uint16_t m = 0u; m < nNbrs; ++m)
    {
        const NbrCellSpan &nc(nbrSpans[m]);
        if ((nc.gx < gxLo) || (nc.gx > gxHi) || (nc.gy < gyLo) || (nc.gy > gyHi) || (nc.gz < gzLo) || (nc.gz > gzHi))
            continue;
        if (scanSpan(nc.start, nc.end, false))
            return nearbyHitsFound;
    }

    // 3. Outer shell if search box exceeds 3x3x3
    if ((gxLo < cx0 - 1) || (gxHi > cx0 + 1) || (gyLo < cy0 - 1) || (gyHi > cy0 + 1) || (gzLo < cz0 - 1) || (gzHi > cz0 + 1))
    {
        const uint64_t boxCells = static_cast<uint64_t>(gxHi - gxLo + 1) *
                                  static_cast<uint64_t>(gyHi - gyLo + 1) *
                                  static_cast<uint64_t>(gzHi - gzLo + 1);
        const uint32_t nCellsTotal(static_cast<uint32_t>(grid.cells.size()));

        if (boxCells <= nCellsTotal)
        {
            for (int16_t gx = gxLo; gx <= gxHi; ++gx)
            {
                for (int16_t gy = gyLo; gy <= gyHi; ++gy)
                {
                    for (int16_t gz = gzLo; gz <= gzHi; ++gz)
                    {
                        if ((gx >= cx0 - 1) && (gx <= cx0 + 1) && (gy >= cy0 - 1) && (gy <= cy0 + 1) && (gz >= cz0 - 1) && (gz <= cz0 + 1))
                            continue;

                        const int32_t nid(grid.FindCell(gx, gy, gz));
                        if (nid >= 0)
                        {
                            const CellInfo &nc(cells[nid]);
                            if (scanSpan(nc.start, nc.end, false))
                                return nearbyHitsFound;
                        }
                    }
                }
            }
        }
        else
        {
            for (uint32_t ci = 0u; ci < nCellsTotal; ++ci)
            {
                const CellInfo &nc(cells[ci]);
                if ((nc.gx < gxLo) || (nc.gx > gxHi) || (nc.gy < gyLo) || (nc.gy > gyHi) || (nc.gz < gzLo) || (nc.gz > gzHi))
                    continue;
                if ((nc.gx >= cx0 - 1) && (nc.gx <= cx0 + 1) && (nc.gy >= cy0 - 1) && (nc.gy <= cy0 + 1) && (nc.gz >= cz0 - 1) && (nc.gz <= cz0 + 1))
                    continue;
                if (scanSpan(nc.start, nc.end, false))
                    return nearbyHitsFound;
            }
        }
    }

    return nearbyHitsFound;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode CaloHitPreparationAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    float caloHitMaxSeparation(std::sqrt(m_caloHitMaxSeparation2));
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CaloHitMaxSeparation", caloHitMaxSeparation));
    m_caloHitMaxSeparation2 = caloHitMaxSeparation * caloHitMaxSeparation;

    float isolationCaloHitMaxSeparation(std::sqrt(m_isolationCaloHitMaxSeparation2));
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "IsolationCaloHitMaxSeparation", isolationCaloHitMaxSeparation));
    m_isolationCaloHitMaxSeparation2 = isolationCaloHitMaxSeparation * isolationCaloHitMaxSeparation;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "IsolationNLayers", m_isolationNLayers));

    float isolationCutDistanceFine(std::sqrt(m_isolationCutDistanceFine2));
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "IsolationCutDistanceFine", isolationCutDistanceFine));
    m_isolationCutDistanceFine2 = isolationCutDistanceFine * isolationCutDistanceFine;

    float isolationCutDistanceCoarse(std::sqrt(m_isolationCutDistanceCoarse2));
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "IsolationCutDistanceCoarse", isolationCutDistanceCoarse));
    m_isolationCutDistanceCoarse2 = isolationCutDistanceCoarse * isolationCutDistanceCoarse;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "IsolationSearchSafetyFactor", m_isolationSearchSafetyFactor));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "IsolationMaxNearbyHits", m_isolationMaxNearbyHits));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MipLikeMipCut", m_mipLikeMipCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MipNCellsForNearbyHit", m_mipNCellsForNearbyHit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MipMaxNearbyHits", m_mipMaxNearbyHits));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
