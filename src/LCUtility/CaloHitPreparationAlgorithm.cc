/**
 *  @file   LCContent/src/LCUtility/CaloHitPreparationAlgorithm.cc
 * 
 *  @brief  Implementation of the calo hit preparation algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCUtility/CaloHitPreparationAlgorithm.h"
#include "LCUtility/KDTreeLinkerAlgoT.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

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
    m_mipMaxNearbyHits(1)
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

        const CaloHitList *pCaloHitList(NULL);
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pCaloHitList));

        if (!pCaloHitList->empty())
        {
            unsigned int maxLayer(0u);
            size_t totalHits(0u);
            for (const CaloHit *const pCaloHit : *pCaloHitList)
            {
                const unsigned int pl(pCaloHit->GetPseudoLayer());
                if (pl > maxLayer)
                    maxLayer = pl;
                ++totalHits;
            }

            std::vector<unsigned int> layerCounts(maxLayer + 1u, 0u);
            for (const CaloHit *const pCaloHit : *pCaloHitList)
                ++layerCounts[pCaloHit->GetPseudoLayer()];

            std::vector<CaloHitVector> hitsByLayer(maxLayer + 1u);
            for (unsigned int pl = 0u; pl <= maxLayer; ++pl)
            {
                if (layerCounts[pl] > 0u)
                    hitsByLayer[pl].reserve(layerCounts[pl]);
            }

            std::unordered_set<const CaloHit *> seenHits;
            seenHits.reserve(totalHits);
            for (const CaloHit *const pCaloHit : *pCaloHitList)
            {
                if (!seenHits.insert(pCaloHit).second)
                    throw StatusCodeException(STATUS_CODE_ALREADY_PRESENT);
                hitsByLayer[pCaloHit->GetPseudoLayer()].push_back(pCaloHit);
            }
            std::unordered_set<const CaloHit *>().swap(seenHits);

            this->InitializeKDTree(hitsByLayer);

            for (unsigned int pl = 0u; pl <= maxLayer; ++pl)
            {
                const CaloHitVector &vec(hitsByLayer[pl]);
                for (size_t i = 0u, n = vec.size(); i < n; ++i)
                {
                    this->CalculateCaloHitProperties(vec[i]);
                }
            }
        }

        std::vector<HitKDTree3D>().swap(m_layerKdTrees);
    }
    catch (StatusCodeException &statusCodeException)
    {
        std::vector<HitKDTree3D>().swap(m_layerKdTrees);
        std::cout << "CaloHitPreparationAlgorithm: Failed to calculate calo hit properties, " << statusCodeException.ToString() << std::endl;
        return statusCodeException.GetStatusCode();
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void CaloHitPreparationAlgorithm::InitializeKDTree(const std::vector<CaloHitVector> &hitsByLayer)
{
    std::vector<HitKDTree3D>().swap(m_layerKdTrees);

    if (hitsByLayer.empty())
        return;

    m_layerKdTrees.resize(hitsByLayer.size());

    std::vector<HitKDNode3D> layerNodes;

    for (size_t pl = 0u; pl < hitsByLayer.size(); ++pl)
    {
        const CaloHitVector &vec(hitsByLayer[pl]);
        if (vec.empty())
            continue;
        layerNodes.clear();
        layerNodes.reserve(vec.size());
        float minX(0.f), minY(0.f), minZ(0.f), maxX(0.f), maxY(0.f), maxZ(0.f);
        for (size_t i = 0u, n = vec.size(); i < n; ++i)
        {
            const CaloHit *const pHit(vec[i]);
            const CartesianVector &pos(pHit->GetPositionVector());
            layerNodes.emplace_back(pHit, pos.GetX(), pos.GetY(), pos.GetZ());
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
        m_layerKdTrees[pl].build(layerNodes, layerBounds);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void CaloHitPreparationAlgorithm::CalculateCaloHitProperties(const CaloHit *const pCaloHit)
{
    // Calculate number of adjacent pseudolayers to examine
    const unsigned int pseudoLayer(pCaloHit->GetPseudoLayer());
    const unsigned int isolationMaxLayer(pseudoLayer + m_isolationNLayers);
    const unsigned int isolationMinLayer((pseudoLayer < m_isolationNLayers) ? 0 : pseudoLayer - m_isolationNLayers);

    // Possible mip flag on hit's own pseudolayer (executed before m_isIsolated AlterMetadata, matching stock order)
    if ((pseudoLayer < m_layerKdTrees.size()) && !m_layerKdTrees[pseudoLayer].empty())
    {
        if (MUON == pCaloHit->GetHitType())
        {
            PandoraContentApi::CaloHit::Metadata metadata;
            metadata.m_isPossibleMip = true;
            PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, pCaloHit, metadata));
        }
        else
        {
            const CartesianVector &positionVector(pCaloHit->GetPositionVector());
            const float x(positionVector.GetX());
            const float y(positionVector.GetY());
            const float angularCorrection((BARREL == pCaloHit->GetHitRegion()) ?
                positionVector.GetMagnitude() / std::sqrt(x * x + y * y) :
                positionVector.GetMagnitude() / std::fabs(positionVector.GetZ()));

            if ((pCaloHit->GetMipEquivalentEnergy() <= (m_mipLikeMipCut * angularCorrection) || pCaloHit->IsDigital()) &&
                (m_mipMaxNearbyHits >= this->MipCountNearbyHits(pseudoLayer, pCaloHit)))
            {
                PandoraContentApi::CaloHit::Metadata metadata;
                metadata.m_isPossibleMip = true;
                PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, pCaloHit, metadata));
            }
        }
    }

    // IsIsolated flag: probe hit's own pseudolayer first, then outward +/-1, +/-2, ... for fastest early exit
    bool isIsolated = true;
    unsigned int isolationNearbyHits = 0;

    auto probeIsolationLayer = [&](unsigned int iPseudoLayer)
    {
        if (!isIsolated || (iPseudoLayer >= m_layerKdTrees.size()) || m_layerKdTrees[iPseudoLayer].empty())
            return;
        const unsigned int maxNeeded((m_isolationMaxNearbyHits > isolationNearbyHits) ? (m_isolationMaxNearbyHits - isolationNearbyHits) : 0u);
        if (maxNeeded > 0u)
            isolationNearbyHits += this->IsolationCountNearbyHits(iPseudoLayer, pCaloHit, maxNeeded);
        isIsolated = isolationNearbyHits < m_isolationMaxNearbyHits;
    };

    probeIsolationLayer(pseudoLayer);
    for (unsigned int d = 1u; isIsolated && (d <= m_isolationNLayers); ++d)
    {
        if (pseudoLayer + d <= isolationMaxLayer)
            probeIsolationLayer(pseudoLayer + d);
        if (isIsolated && (pseudoLayer >= d) && (pseudoLayer - d >= isolationMinLayer))
            probeIsolationLayer(pseudoLayer - d);
    }

    if (isIsolated)
    {
        PandoraContentApi::CaloHit::Metadata metadata;
        metadata.m_isIsolated = true;
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::CaloHit::AlterMetadata(*this, pCaloHit, metadata));
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

unsigned int CaloHitPreparationAlgorithm::IsolationCountNearbyHits(unsigned int searchLayer, const CaloHit *const pCaloHit, unsigned int maxCountNeeded)
{
    const CartesianVector &positionVector(pCaloHit->GetPositionVector());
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
    const float searchDistance(m_isolationSearchSafetyFactor * std::sqrt(isolationCutDistanceSquared));
    const KDTreeCube searchRegionHits(build_3d_kd_search_region(pCaloHit, searchDistance, searchDistance, searchDistance));

    unsigned int nearbyHitsFound = 0;

    m_layerKdTrees[searchLayer].searchUntil(searchRegionHits, [&](const HitKDNode3D &node) -> bool
    {
        if (pCaloHit == node.data)
            return true;

        const CartesianVector otherPos(node.dims[0], node.dims[1], node.dims[2]);
        const CartesianVector positionDifference(positionVector - otherPos);
        const CartesianVector crossProduct(positionVector.GetCrossProduct(positionDifference));

        if (positionDifference.GetMagnitudeSquared() > m_isolationCaloHitMaxSeparation2)
            return true;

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

unsigned int CaloHitPreparationAlgorithm::MipCountNearbyHits(unsigned int searchLayer, const CaloHit *const pCaloHit)
{
    const float mipNCellsForNearbyHit(m_mipNCellsForNearbyHit + 0.5f);
    const float cellLengthScale(pCaloHit->GetCellLengthScale());
    const float cellCut(mipNCellsForNearbyHit * cellLengthScale);

    unsigned int nearbyHitsFound = 0;
    const CartesianVector &positionVector(pCaloHit->GetPositionVector());
    const bool isHitInBarrelRegion(pCaloHit->GetHitRegion() == BARREL);

    const float searchDistance(std::sqrt(m_caloHitMaxSeparation2));
    const float xySpan(std::min(searchDistance, cellCut * 1.0001f + 1e-2f));
    const float zSpan(isHitInBarrelRegion ? xySpan : searchDistance);
    const KDTreeCube searchRegionHits(build_3d_kd_search_region(pCaloHit, xySpan, xySpan, zSpan));

    const unsigned int maxAllowed(m_mipMaxNearbyHits);
    const float maxSep2(m_caloHitMaxSeparation2);

    m_layerKdTrees[searchLayer].searchUntil(searchRegionHits, [&](const HitKDNode3D &node) -> bool
    {
        if (pCaloHit == node.data)
            return true;

        const CartesianVector otherPos(node.dims[0], node.dims[1], node.dims[2]);
        const CartesianVector positionDifference(positionVector - otherPos);

        if (positionDifference.GetMagnitudeSquared() > maxSep2)
            return true;

        if (isHitInBarrelRegion)
        {
            const float dX(std::fabs(positionDifference.GetX()));
            const float dY(std::fabs(positionDifference.GetY()));
            const float dZ(std::fabs(positionDifference.GetZ()));
            const float dPhi(std::sqrt(dX * dX + dY * dY));

            if ((dZ < cellCut) && (dPhi < cellCut))
            {
                ++nearbyHitsFound;
                if (nearbyHitsFound > maxAllowed)
                    return false;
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
