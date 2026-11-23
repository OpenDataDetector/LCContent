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

            // Duplicate check via flat vector sort + adjacent_find instead of 110k-node std::unordered_set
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

            this->InitializeKDTree(maxLayer);

            for (unsigned int pl = 0u; pl <= maxLayer; ++pl)
            {
                const CaloHitVector &vec(m_hitsByLayer[pl]);
                for (uint32_t i = 0u, n = static_cast<uint32_t>(vec.size()); i < n; ++i)
                {
                    this->CalculateCaloHitProperties(pl, i, vec[i]);
                }
            }

            for (unsigned int pl = 0u; pl <= maxLayer; ++pl)
                m_layerKdTrees[pl].clear();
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

void CaloHitPreparationAlgorithm::InitializeKDTree(const unsigned int maxLayer)
{
    const unsigned int nLayers(maxLayer + 1u);
    if (m_layerKdTrees.size() < nLayers)
        m_layerKdTrees.resize(nLayers);

    for (unsigned int pl = 0u; pl < nLayers; ++pl)
    {
        m_layerKdTrees[pl].clear();
        const CaloHitVector &vec(m_hitsByLayer[pl]);
        if (vec.empty())
            continue;

        m_layerNodes.clear();
        m_layerNodes.reserve(vec.size());
        float minX(0.f), minY(0.f), minZ(0.f), maxX(0.f), maxY(0.f), maxZ(0.f);
        for (uint32_t i = 0u, n = static_cast<uint32_t>(vec.size()); i < n; ++i)
        {
            const CaloHit *const pHit(vec[i]);
            const CartesianVector &pos(pHit->GetPositionVector());
            m_layerNodes.emplace_back(i, pos.GetX(), pos.GetY(), pos.GetZ());
            if (0u == i)
            {
                minX = maxX = pos.GetX();
                minY = maxY = pos.GetY();
                minZ = maxZ = pos.GetZ();
            }
            else
            {
                minX = std::min(pos.GetX(), minX);
                minY = std::min(pos.GetY(), minY);
                minZ = std::min(pos.GetZ(), minZ);
                maxX = std::max(pos.GetX(), maxX);
                maxY = std::max(pos.GetY(), maxY);
                maxZ = std::max(pos.GetZ(), maxZ);
            }
        }
        const KDTreeCube layerBounds(minX, maxX, minY, maxY, minZ, maxZ);
        m_layerKdTrees[pl].build(m_layerNodes, layerBounds);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void CaloHitPreparationAlgorithm::CalculateCaloHitProperties(const unsigned int pseudoLayer, const uint32_t selfLocalIdx,
    const CaloHit *const pCaloHit)
{
    const unsigned int isolationMaxLayer(pseudoLayer + m_isolationNLayers);
    const unsigned int isolationMinLayer((pseudoLayer < m_isolationNLayers) ? 0u : pseudoLayer - m_isolationNLayers);
    const CartesianVector &positionVector(pCaloHit->GetPositionVector());

    // Possible mip flag on hit's own pseudolayer (executed before m_isIsolated AlterMetadata, matching stock order)
    if ((pseudoLayer < m_activeLayers) && !m_layerKdTrees[pseudoLayer].empty())
    {
        if (MUON == pCaloHit->GetHitType())
        {
            PandoraContentApi::CaloHit::Metadata metadata;
            metadata.m_isPossibleMip = true;
            PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, pCaloHit, metadata));
        }
        else
        {
            const float x(positionVector.GetX());
            const float y(positionVector.GetY());
            const float angularCorrection((BARREL == pCaloHit->GetHitRegion()) ?
                positionVector.GetMagnitude() / std::sqrt(x * x + y * y) :
                positionVector.GetMagnitude() / std::fabs(positionVector.GetZ()));

            if ((pCaloHit->GetMipEquivalentEnergy() <= (m_mipLikeMipCut * angularCorrection) || pCaloHit->IsDigital()) &&
                (m_mipMaxNearbyHits >= this->MipCountNearbyHits(pseudoLayer, selfLocalIdx, pCaloHit)))
            {
                PandoraContentApi::CaloHit::Metadata metadata;
                metadata.m_isPossibleMip = true;
                PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, pCaloHit, metadata));
            }
        }
    }

    // Hoist per-hit isolation invariants once outside the 5-layer IsolationCountNearbyHits loop
    const float positionMagnitudeSquared(positionVector.GetMagnitudeSquared());
    const HitType hitType(pCaloHit->GetHitType());
    const unsigned int htIdx(static_cast<unsigned int>(hitType));
    bool isFine(false);
    if (htIdx < 16u)
    {
        if (m_isFineGranularity[htIdx] < 0)
            m_isFineGranularity[htIdx] = (PandoraContentApi::GetGeometry(*this)->GetHitTypeGranularity(hitType) <= FINE) ? 1 : 0;
        isFine = (m_isFineGranularity[htIdx] != 0);
    }
    else
    {
        isFine = (PandoraContentApi::GetGeometry(*this)->GetHitTypeGranularity(hitType) <= FINE);
    }

    const float isolationCutDistanceSquared(isFine ? m_isolationCutDistanceFine2 : m_isolationCutDistanceCoarse2);
    const float searchDistance(isFine ? m_isoSearchDistanceFine : m_isoSearchDistanceCoarse);
    const KDTreeCube searchRegionIso(build_3d_kd_search_region(positionVector, searchDistance, searchDistance, searchDistance));

    bool isIsolated(true);
    unsigned int isolationNearbyHits(0u);

    if ((pseudoLayer < m_activeLayers) && !m_layerKdTrees[pseudoLayer].empty() && (m_isolationMaxNearbyHits > 0u))
    {
        isolationNearbyHits += this->IsolationCountNearbyHits<true>(pseudoLayer, selfLocalIdx, positionVector,
            positionMagnitudeSquared, isolationCutDistanceSquared, searchRegionIso, m_isolationMaxNearbyHits);
        isIsolated = (isolationNearbyHits < m_isolationMaxNearbyHits);
    }

    for (unsigned int d = 1u; isIsolated && (d <= m_isolationNLayers); ++d)
    {
        const unsigned int plusLayer(pseudoLayer + d);
        if ((plusLayer <= isolationMaxLayer) && (plusLayer < m_activeLayers) && !m_layerKdTrees[plusLayer].empty())
        {
            const unsigned int maxNeeded(m_isolationMaxNearbyHits - isolationNearbyHits);
            isolationNearbyHits += this->IsolationCountNearbyHits<false>(plusLayer, selfLocalIdx, positionVector,
                positionMagnitudeSquared, isolationCutDistanceSquared, searchRegionIso, maxNeeded);
            isIsolated = (isolationNearbyHits < m_isolationMaxNearbyHits);
        }

        if (isIsolated && (pseudoLayer >= d))
        {
            const unsigned int minusLayer(pseudoLayer - d);
            if ((minusLayer >= isolationMinLayer) && (minusLayer < m_activeLayers) && !m_layerKdTrees[minusLayer].empty())
            {
                const unsigned int maxNeeded(m_isolationMaxNearbyHits - isolationNearbyHits);
                isolationNearbyHits += this->IsolationCountNearbyHits<false>(minusLayer, selfLocalIdx, positionVector,
                    positionMagnitudeSquared, isolationCutDistanceSquared, searchRegionIso, maxNeeded);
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
    const KDTreeCube &searchRegionIso, const unsigned int maxCountNeeded) const
{
    unsigned int nearbyHitsFound(0u);
    const float maxIsoSep2(m_isolationCaloHitMaxSeparation2);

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
    const CaloHit *const pCaloHit) const
{
    const float mipNCellsForNearbyHit(m_mipNCellsForNearbyHit + 0.5f);
    const float cellLengthScale(pCaloHit->GetCellLengthScale());
    const float cellCut(mipNCellsForNearbyHit * cellLengthScale);

    unsigned int nearbyHitsFound(0u);
    const CartesianVector &positionVector(pCaloHit->GetPositionVector());
    const bool isHitInBarrelRegion(pCaloHit->GetHitRegion() == BARREL);

    const float xySpan(std::min(m_mipSearchDistance, cellCut * 1.0001f + 1e-2f));
    const float zSpan(isHitInBarrelRegion ? xySpan : m_mipSearchDistance);
    const KDTreeCube searchRegionHits(build_3d_kd_search_region(positionVector, xySpan, xySpan, zSpan));

    const unsigned int maxAllowed(m_mipMaxNearbyHits);
    const float maxSep2(m_caloHitMaxSeparation2);

    m_layerKdTrees[searchLayer].searchUntil(searchRegionHits, [&](const HitKDNode3D &node) -> bool
    {
        if (selfLocalIdx == node.data)
            return true;

        const CartesianVector otherPos(node.dims[0], node.dims[1], node.dims[2]);
        const CartesianVector positionDifference(positionVector - otherPos);

        if (positionDifference.GetMagnitudeSquared() > maxSep2)
            return true;

        if (isHitInBarrelRegion)
        {
            const float dZ(std::fabs(positionDifference.GetZ()));
            if (dZ < cellCut)
            {
                const float dX(std::fabs(positionDifference.GetX()));
                const float dY(std::fabs(positionDifference.GetY()));
                if ((dX < cellCut) && (dY < cellCut) && (std::sqrt(dX * dX + dY * dY) < cellCut))
                {
                    ++nearbyHitsFound;
                    if (nearbyHitsFound > maxAllowed)
                        return false;
                }
            }
        }
        else
        {
            const float dX(std::fabs(positionDifference.GetX()));
            const float dY(std::fabs(positionDifference.GetY()));

            if ((dX < cellCut) && (dY < cellCut))
            {
                ++nearbyHitsFound;
                if (nearbyHitsFound > maxAllowed)
                    return false;
            }
        }

        return true;
    });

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
