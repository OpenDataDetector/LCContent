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

using namespace pandora;

namespace lc_content
{

namespace
{
    constexpr float GRID_CELL_SIZE = 50.f;
    constexpr float INV_GRID_CELL_SIZE = 1.f / GRID_CELL_SIZE;

    inline int16_t GridCoord(const float v)
    {
        return static_cast<int16_t>(std::floor(v * INV_GRID_CELL_SIZE));
    }

    inline uint32_t HashGridCoords(const int gx, const int gy, const int gz, const uint32_t mask)
    {
        const uint32_t h = (static_cast<uint32_t>(gx) * 73856093u) ^
                           (static_cast<uint32_t>(gy) * 19349663u) ^
                           (static_cast<uint32_t>(gz) * 83492791u);
        return (h & mask);
    }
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
            const size_t totalHits(pCaloHitList->size());
            m_inputHits.clear();
            m_inputHits.reserve(totalHits);
            m_layerCounts.clear();

            unsigned int maxLayer(0u);
            for (const CaloHit *const pCaloHit : *pCaloHitList)
            {
                m_inputHits.push_back(pCaloHit);
                const unsigned int pl(pCaloHit->GetPseudoLayer());
                if (pl >= m_layerCounts.size())
                    m_layerCounts.resize(pl + 1u, 0u);
                ++m_layerCounts[pl];
                if (pl > maxLayer)
                    maxLayer = pl;
            }

            // Duplicate check via flat vector sort + adjacent_find
            m_sortedHits.assign(m_inputHits.begin(), m_inputHits.end());
            std::sort(m_sortedHits.begin(), m_sortedHits.end());
            if (std::adjacent_find(m_sortedHits.begin(), m_sortedHits.end()) != m_sortedHits.end())
                throw StatusCodeException(STATUS_CODE_ALREADY_PRESENT);

            m_activeLayers = maxLayer + 1u;
            if (m_hitsByLayer.size() < m_activeLayers)
                m_hitsByLayer.resize(m_activeLayers);

            for (unsigned int pl = 0u; pl <= maxLayer; ++pl)
            {
                m_hitsByLayer[pl].clear();
                if (m_layerCounts[pl] > 0u)
                    m_hitsByLayer[pl].reserve(m_layerCounts[pl]);
            }

            for (size_t i = 0u, n = m_inputHits.size(); i < n; ++i)
            {
                const CaloHit *const pCaloHit(m_inputHits[i]);
                m_hitsByLayer[pCaloHit->GetPseudoLayer()].push_back(pCaloHit);
            }

            this->InitializeLayerGrids(maxLayer);

            for (unsigned int pl = 0u; pl <= maxLayer; ++pl)
            {
                const std::vector<LayerHitEntry> &entries(m_layerGrids[pl].hits);
                for (uint32_t i = 0u, n = static_cast<uint32_t>(entries.size()); i < n; ++i)
                {
                    this->CalculateCaloHitProperties(pl, i, entries[i]);
                }
            }

            for (unsigned int pl = 0u; pl <= maxLayer; ++pl)
            {
                if (0u != m_layerGrids[pl].kdTreeBuilt)
                {
                    m_layerKdTrees[pl].clear();
                    m_layerGrids[pl].kdTreeBuilt = 0u;
                }
            }
        }
    }
    catch (StatusCodeException &statusCodeException)
    {
        for (size_t pl = 0u; pl < m_layerKdTrees.size(); ++pl)
            m_layerKdTrees[pl].clear();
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
    if (m_layerKdTrees.size() < nLayers)
        m_layerKdTrees.resize(nLayers);

    const GeometryManager *const pGeometry(PandoraContentApi::GetGeometry(*this));

    for (unsigned int pl = 0u; pl < nLayers; ++pl)
    {
        LayerGrid &grid(m_layerGrids[pl]);
        grid.hits.clear();
        grid.kdTreeBuilt = 0u;
        m_layerKdTrees[pl].clear();

        const CaloHitVector &vec(m_hitsByLayer[pl]);
        const uint32_t n(static_cast<uint32_t>(vec.size()));
        if (0u == n)
        {
            grid.hashMask = 0u;
            continue;
        }

        uint32_t hashCap(16u);
        while (hashCap < (n * 2u))
            hashCap <<= 1u;
        grid.hashMask = hashCap - 1u;
        grid.bucketHeads.assign(hashCap, -1);
        grid.hits.resize(n);

        LayerHitEntry *const dst(grid.hits.data());
        int32_t *const heads(grid.bucketHeads.data());
        const uint32_t mask(grid.hashMask);

        for (uint32_t i = 0u; i < n; ++i)
        {
            const CaloHit *const pHit(vec[i]);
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

            const int16_t gx(GridCoord(x));
            const int16_t gy(GridCoord(y));
            const int16_t gz(GridCoord(z));
            const uint32_t bucket(HashGridCoords(gx, gy, gz, mask));

            LayerHitEntry &e(dst[i]);
            e.x = x;
            e.y = y;
            e.z = z;
            e.posMagSq = x * x + y * y + z * z;
            e.cellScale = pHit->GetCellLengthScale();
            e.mipEnergy = pHit->GetMipEquivalentEnergy();
            e.gx = gx;
            e.gy = gy;
            e.gz = gz;
            e.isBarrel = (BARREL == pHit->GetHitRegion()) ? 1u : 0u;
            e.isMuon = (MUON == ht) ? 1u : 0u;
            e.isDigital = pHit->IsDigital() ? 1u : 0u;
            e.isFine = isFine ? 1u : 0u;
            e.nextInBucket = heads[bucket];
            e.pCaloHit = pHit;
            heads[bucket] = static_cast<int32_t>(i);
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void CaloHitPreparationAlgorithm::EnsureLayerKDTree(const unsigned int layer) const
{
    LayerGrid &grid(const_cast<LayerGrid &>(m_layerGrids[layer]));
    if (0u != grid.kdTreeBuilt)
        return;

    grid.kdTreeBuilt = 1u;
    const std::vector<LayerHitEntry> &entries(grid.hits);
    const uint32_t n(static_cast<uint32_t>(entries.size()));
    if (0u == n)
        return;

    m_layerNodes.clear();
    m_layerNodes.reserve(n);
    float minX(entries[0].x), maxX(entries[0].x);
    float minY(entries[0].y), maxY(entries[0].y);
    float minZ(entries[0].z), maxZ(entries[0].z);

    for (uint32_t i = 0u; i < n; ++i)
    {
        const LayerHitEntry &e(entries[i]);
        m_layerNodes.emplace_back(i, e.x, e.y, e.z);
        if (e.x < minX) minX = e.x;
        if (e.x > maxX) maxX = e.x;
        if (e.y < minY) minY = e.y;
        if (e.y > maxY) maxY = e.y;
        if (e.z < minZ) minZ = e.z;
        if (e.z > maxZ) maxZ = e.z;
    }

    const KDTreeCube layerBounds(minX, maxX, minY, maxY, minZ, maxZ);
    m_layerKdTrees[layer].build(m_layerNodes, layerBounds);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void CaloHitPreparationAlgorithm::CalculateCaloHitProperties(const unsigned int pseudoLayer, const uint32_t selfLocalIdx,
    const LayerHitEntry &hitEntry)
{
    const CaloHit *const pCaloHit(hitEntry.pCaloHit);
    const unsigned int isolationMaxLayer(pseudoLayer + m_isolationNLayers);
    const unsigned int isolationMinLayer((pseudoLayer < m_isolationNLayers) ? 0u : pseudoLayer - m_isolationNLayers);
    const CartesianVector positionVector(hitEntry.x, hitEntry.y, hitEntry.z);

    // Possible mip flag on hit's own pseudolayer
    if ((pseudoLayer < m_activeLayers) && !m_layerGrids[pseudoLayer].hits.empty())
    {
        if (0u != hitEntry.isMuon)
        {
            PandoraContentApi::CaloHit::Metadata metadata;
            metadata.m_isPossibleMip = true;
            PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, pCaloHit, metadata));
        }
        else
        {
            bool passMipEnergy(0u != hitEntry.isDigital);
            if (!passMipEnergy)
            {
                const float posMag(std::sqrt(hitEntry.posMagSq));
                const float angularCorrection((0u != hitEntry.isBarrel) ?
                    posMag / std::sqrt(hitEntry.x * hitEntry.x + hitEntry.y * hitEntry.y) :
                    posMag / std::fabs(hitEntry.z));
                passMipEnergy = (hitEntry.mipEnergy <= (m_mipLikeMipCut * angularCorrection));
            }

            if (passMipEnergy && (m_mipMaxNearbyHits >= this->MipCountNearbyHits(pseudoLayer, selfLocalIdx, hitEntry)))
            {
                PandoraContentApi::CaloHit::Metadata metadata;
                metadata.m_isPossibleMip = true;
                PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, pCaloHit, metadata));
            }
        }
    }

    const float positionMagnitudeSquared(hitEntry.posMagSq);
    const bool isFine(0u != hitEntry.isFine);
    const float isolationCutDistanceSquared(isFine ? m_isolationCutDistanceFine2 : m_isolationCutDistanceCoarse2);
    const float searchDistance(isFine ? m_isoSearchDistanceFine : m_isoSearchDistanceCoarse);
    const KDTreeCube searchRegionIso(build_3d_kd_search_region(positionVector, searchDistance, searchDistance, searchDistance));

    bool isIsolated(true);
    unsigned int isolationNearbyHits(0u);

    if ((pseudoLayer < m_activeLayers) && !m_layerGrids[pseudoLayer].hits.empty() && (m_isolationMaxNearbyHits > 0u))
    {
        isolationNearbyHits += this->IsolationCountNearbyHits<true>(pseudoLayer, selfLocalIdx, positionVector,
            positionMagnitudeSquared, isolationCutDistanceSquared, searchDistance, searchRegionIso, m_isolationMaxNearbyHits);
        isIsolated = (isolationNearbyHits < m_isolationMaxNearbyHits);
    }

    for (unsigned int d = 1u; isIsolated && (d <= m_isolationNLayers); ++d)
    {
        const unsigned int plusLayer(pseudoLayer + d);
        if ((plusLayer <= isolationMaxLayer) && (plusLayer < m_activeLayers) && !m_layerGrids[plusLayer].hits.empty())
        {
            const unsigned int maxNeeded(m_isolationMaxNearbyHits - isolationNearbyHits);
            isolationNearbyHits += this->IsolationCountNearbyHits<false>(plusLayer, selfLocalIdx, positionVector,
                positionMagnitudeSquared, isolationCutDistanceSquared, searchDistance, searchRegionIso, maxNeeded);
            isIsolated = (isolationNearbyHits < m_isolationMaxNearbyHits);
        }

        if (isIsolated && (pseudoLayer >= d))
        {
            const unsigned int minusLayer(pseudoLayer - d);
            if ((minusLayer >= isolationMinLayer) && (minusLayer < m_activeLayers) && !m_layerGrids[minusLayer].hits.empty())
            {
                const unsigned int maxNeeded(m_isolationMaxNearbyHits - isolationNearbyHits);
                isolationNearbyHits += this->IsolationCountNearbyHits<false>(minusLayer, selfLocalIdx, positionVector,
                    positionMagnitudeSquared, isolationCutDistanceSquared, searchDistance, searchRegionIso, maxNeeded);
                isIsolated = (isolationNearbyHits < m_isolationMaxNearbyHits);
            }
        }
    }

    if (isIsolated)
    {
        PandoraContentApi::CaloHit::Metadata metadata;
        metadata.m_isIsolated = true;
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, pCaloHit, metadata));
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <bool IsSameLayer>
unsigned int CaloHitPreparationAlgorithm::IsolationCountNearbyHits(const unsigned int searchLayer, const uint32_t selfLocalIdx,
    const CartesianVector &positionVector, const float positionMagnitudeSquared, const float isolationCutDistanceSquared,
    const float searchDistance, const KDTreeCube &searchRegionIso, const unsigned int maxCountNeeded) const
{
    const LayerGrid &grid(m_layerGrids[searchLayer]);
    const LayerHitEntry *const entries(grid.hits.data());
    const int32_t *const heads(grid.bucketHeads.data());
    const uint32_t mask(grid.hashMask);

    const float qx(positionVector.GetX()), qy(positionVector.GetY()), qz(positionVector.GetZ());
    const float minX(searchRegionIso.dimmin[0]), maxX(searchRegionIso.dimmax[0]);
    const float minY(searchRegionIso.dimmin[1]), maxY(searchRegionIso.dimmax[1]);
    const float minZ(searchRegionIso.dimmin[2]), maxZ(searchRegionIso.dimmax[2]);
    const float maxIsoSep2(m_isolationCaloHitMaxSeparation2);
    // By Cauchy-Schwarz, |p x dp|^2 / |p|^2 <= |dp|^2; any pair with |dp|^2 < safeCauchyCut2 && <= maxIsoSep2 is guaranteed nearby
    const float safeCauchyCut2(std::min(maxIsoSep2, isolationCutDistanceSquared * 0.9998f));

    auto testHit = [&](const uint32_t idx, unsigned int &count) -> bool
    {
        if (IsSameLayer && (selfLocalIdx == idx))
            return false;

        const LayerHitEntry &other(entries[idx]);
        if ((other.x < minX) || (other.x > maxX) || (other.y < minY) || (other.y > maxY) || (other.z < minZ) || (other.z > maxZ))
            return false;

        const CartesianVector otherPos(other.x, other.y, other.z);
        const CartesianVector positionDifference(positionVector - otherPos);
        const float d2(positionDifference.GetMagnitudeSquared());

        if (d2 > maxIsoSep2)
            return false;

        if (d2 < safeCauchyCut2)
        {
            ++count;
            return (count >= maxCountNeeded);
        }

        const CartesianVector crossProduct(positionVector.GetCrossProduct(positionDifference));
        if ((crossProduct.GetMagnitudeSquared() / positionMagnitudeSquared) < isolationCutDistanceSquared)
        {
            ++count;
            return (count >= maxCountNeeded);
        }
        return false;
    };

    if (searchDistance <= 105.f)
    {
        unsigned int nearbyHitsFound(0u);
        const int16_t cx0(GridCoord(qx)), cy0(GridCoord(qy)), cz0(GridCoord(qz));

        // Probe center cell first (resolves ~95% of non-isolated hits immediately)
        for (int32_t idx = heads[HashGridCoords(cx0, cy0, cz0, mask)]; idx >= 0; idx = entries[idx].nextInBucket)
        {
            const LayerHitEntry &e(entries[idx]);
            if ((e.gx == cx0) && (e.gy == cy0) && (e.gz == cz0))
            {
                if (testHit(static_cast<uint32_t>(idx), nearbyHitsFound))
                    return nearbyHitsFound;
            }
        }

        const int16_t gxLo(GridCoord(minX)), gxHi(GridCoord(maxX));
        const int16_t gyLo(GridCoord(minY)), gyHi(GridCoord(maxY));
        const int16_t gzLo(GridCoord(minZ)), gzHi(GridCoord(maxZ));

        for (int16_t gx = gxLo; gx <= gxHi; ++gx)
        {
            for (int16_t gy = gyLo; gy <= gyHi; ++gy)
            {
                for (int16_t gz = gzLo; gz <= gzHi; ++gz)
                {
                    if ((gx == cx0) && (gy == cy0) && (gz == cz0))
                        continue;

                    for (int32_t idx = heads[HashGridCoords(gx, gy, gz, mask)]; idx >= 0; idx = entries[idx].nextInBucket)
                    {
                        const LayerHitEntry &e(entries[idx]);
                        if ((e.gx == gx) && (e.gy == gy) && (e.gz == gz))
                        {
                            if (testHit(static_cast<uint32_t>(idx), nearbyHitsFound))
                                return nearbyHitsFound;
                        }
                    }
                }
            }
        }
        return nearbyHitsFound;
    }

    // Coarse searchDistance (e.g. 400 mm): probe 3x3x3 core cells first; if >= maxCountNeeded found, skip KDTree completely!
    {
        unsigned int fastCount(0u);
        const int16_t cx0(GridCoord(qx)), cy0(GridCoord(qy)), cz0(GridCoord(qz));
        for (int16_t gx = static_cast<int16_t>(cx0 - 1); gx <= static_cast<int16_t>(cx0 + 1); ++gx)
        {
            for (int16_t gy = static_cast<int16_t>(cy0 - 1); gy <= static_cast<int16_t>(cy0 + 1); ++gy)
            {
                for (int16_t gz = static_cast<int16_t>(cz0 - 1); gz <= static_cast<int16_t>(cz0 + 1); ++gz)
                {
                    for (int32_t idx = heads[HashGridCoords(gx, gy, gz, mask)]; idx >= 0; idx = entries[idx].nextInBucket)
                    {
                        const LayerHitEntry &e(entries[idx]);
                        if ((e.gx == gx) && (e.gy == gy) && (e.gz == gz))
                        {
                            if (testHit(static_cast<uint32_t>(idx), fastCount))
                                return fastCount;
                        }
                    }
                }
            }
        }
    }

    // Fallback for sparse/isolated coarse candidates: exact KDTree range scan
    this->EnsureLayerKDTree(searchLayer);
    unsigned int nearbyHitsFound(0u);

    m_layerKdTrees[searchLayer].searchUntil(searchRegionIso, [&](const HitKDNode3D &node) -> bool
    {
        if (IsSameLayer && (selfLocalIdx == node.data))
            return true;

        const CartesianVector otherPos(node.dims[0], node.dims[1], node.dims[2]);
        const CartesianVector positionDifference(positionVector - otherPos);

        if (positionDifference.GetMagnitudeSquared() > maxIsoSep2)
            return true;

        const CartesianVector crossProduct(positionVector.GetCrossProduct(positionDifference));

        if ((crossProduct.GetMagnitudeSquared() / positionMagnitudeSquared) < isolationCutDistanceSquared)
        {
            ++nearbyHitsFound;
            if (nearbyHitsFound >= maxCountNeeded)
                return false;
        }

        return true;
    });

    return nearbyHitsFound;
}

//------------------------------------------------------------------------------------------------------------------------------------------

unsigned int CaloHitPreparationAlgorithm::MipCountNearbyHits(const unsigned int searchLayer, const uint32_t selfLocalIdx,
    const LayerHitEntry &hitEntry) const
{
    const float mipNCellsForNearbyHit(m_mipNCellsForNearbyHit + 0.5f);
    const float cellCut(mipNCellsForNearbyHit * hitEntry.cellScale);

    const bool isHitInBarrelRegion(0u != hitEntry.isBarrel);
    const float xySpan(std::min(m_mipSearchDistance, cellCut * 1.0001f + 1e-2f));
    const float zSpan(isHitInBarrelRegion ? xySpan : m_mipSearchDistance);

    const float qx(hitEntry.x), qy(hitEntry.y), qz(hitEntry.z);
    const float minX(qx - xySpan), maxX(qx + xySpan);
    const float minY(qy - xySpan), maxY(qy + xySpan);
    const float minZ(qz - zSpan), maxZ(qz + zSpan);

    const LayerGrid &grid(m_layerGrids[searchLayer]);
    const LayerHitEntry *const entries(grid.hits.data());
    const uint32_t nEntries(static_cast<uint32_t>(grid.hits.size()));
    const unsigned int maxAllowed(m_mipMaxNearbyHits);
    const float maxSep2(m_caloHitMaxSeparation2);

    const int16_t gxLo(GridCoord(minX)), gxHi(GridCoord(maxX));
    const int16_t gyLo(GridCoord(minY)), gyHi(GridCoord(maxY));
    const int16_t gzLo(GridCoord(minZ)), gzHi(GridCoord(maxZ));
    const uint32_t nCells(static_cast<uint32_t>(gxHi - gxLo + 1) *
                          static_cast<uint32_t>(gyHi - gyLo + 1) *
                          static_cast<uint32_t>(gzHi - gzLo + 1));

    unsigned int nearbyHitsFound(0u);

    auto checkIdx = [&](const uint32_t idx) -> bool
    {
        if (selfLocalIdx == idx)
            return false;

        const LayerHitEntry &other(entries[idx]);
        if ((other.x < minX) || (other.x > maxX) || (other.y < minY) || (other.y > maxY) || (other.z < minZ) || (other.z > maxZ))
            return false;

        const CartesianVector otherPos(other.x, other.y, other.z);
        const CartesianVector positionDifference(CartesianVector(qx, qy, qz) - otherPos);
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

    if (nCells <= nEntries)
    {
        const int32_t *const heads(grid.bucketHeads.data());
        const uint32_t mask(grid.hashMask);
        for (int16_t gx = gxLo; gx <= gxHi; ++gx)
        {
            for (int16_t gy = gyLo; gy <= gyHi; ++gy)
            {
                for (int16_t gz = gzLo; gz <= gzHi; ++gz)
                {
                    for (int32_t idx = heads[HashGridCoords(gx, gy, gz, mask)]; idx >= 0; idx = entries[idx].nextInBucket)
                    {
                        const LayerHitEntry &e(entries[idx]);
                        if ((e.gx == gx) && (e.gy == gy) && (e.gz == gz))
                        {
                            if (checkIdx(static_cast<uint32_t>(idx)))
                                return nearbyHitsFound;
                        }
                    }
                }
            }
        }
    }
    else
    {
        for (uint32_t idx = 0u; idx < nEntries; ++idx)
        {
            if (checkIdx(idx))
                return nearbyHitsFound;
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
