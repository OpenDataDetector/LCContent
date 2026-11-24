/**
 *  @file   LCContent/src/LCTopologicalAssociation/ShowerMipMerging2Algorithm.cc
 * 
 *  @brief  Implementation of the shower mip merging 2 algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/ShowerMipMerging2Algorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace pandora;

namespace lc_content
{

ShowerMipMerging2Algorithm::ShowerMipMerging2Algorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minHitsInCluster(4),
    m_minOccupiedLayersInCluster(2),
    m_fitToAllHitsChi2Cut(5.f),
    m_nPointsToFit(8),
    m_maxLayerDifference(6),
    m_maxCentroidDifference(2000.f),
    m_maxFitDirectionDotProduct(-0.8f),
    m_perpendicularDistanceCutFine(50.f),
    m_perpendicularDistanceCutCoarse(75.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging2Algorithm::Run()
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    if (pClusterList->size() < 2u)
    {
        if (1u == pClusterList->size())
        {
            const Cluster *const pOnly(pClusterList->front());
            if (pOnly->GetNCaloHits() > 0u)
                (void) pOnly->PassPhotonId(this->GetPandora());
        }
        return STATUS_CODE_SUCCESS;
    }

    m_clusterVector.clear();
    if (m_clusterVector.capacity() < pClusterList->size())
        m_clusterVector.reserve(pClusterList->size());

    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        if (ClusterHelper::CanMergeCluster(this->GetPandora(), *iter, m_canMergeMinMipFraction, m_canMergeMaxRms))
            m_clusterVector.push_back(*iter);
    }

    const size_t nClusters(m_clusterVector.size());
    if (nClusters < 2u)
        return STATUS_CODE_SUCCESS;

    std::sort(m_clusterVector.begin(), m_clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    m_innerLayers.resize(nClusters);
    m_outerLayers.resize(nClusters);
    if (m_innerCentroids.size() < nClusters)
        m_innerCentroids.resize(nClusters, CartesianVector(0.f, 0.f, 0.f));
    m_innerCentroidValid.assign(nClusters, 0u);
    m_innerFine.assign(nClusters, -1);

    for (size_t k = 0; k < nClusters; ++k)
    {
        m_innerLayers[k] = m_clusterVector[k]->GetInnerPseudoLayer();
        m_outerLayers[k] = m_clusterVector[k]->GetOuterPseudoLayer();
    }

    auto ensureInnerCentroid = [&](const size_t idx) -> const CartesianVector &
    {
        if (0u == m_innerCentroidValid[idx])
        {
            m_innerCentroids[idx] = m_clusterVector[idx]->GetCentroid(m_innerLayers[idx]);
            m_innerCentroidValid[idx] = 1u;
        }
        return m_innerCentroids[idx];
    };

    const float maxCentSlack(m_maxCentroidDifference * 1.0001f + 1e-2f);
    const float maxCentSlackSq(maxCentSlack * maxCentSlack);
    const float maxPerpCut(std::max(m_perpendicularDistanceCutFine, m_perpendicularDistanceCutCoarse));
    const float maxPerpSlack(maxPerpCut * 1.0001f + 1e-2f);
    const float maxPerpSlackSq(maxPerpSlack * maxPerpSlack);

    const GeometryManager *const pGeometry(PandoraContentApi::GetGeometry(*this));
    bool innerOrderPreserved(true);

    size_t i(0u);
    while (i < nClusters)
    {
        const Cluster *const pParentCluster(m_clusterVector[i]);

        if ((NULL == pParentCluster) ||
            (pParentCluster->GetNCaloHits() < m_minHitsInCluster) ||
            (pParentCluster->GetOrderedCaloHitList().size() < m_minOccupiedLayersInCluster))
        {
            ++i;
            continue;
        }

        const unsigned int parentOuterLayer(m_outerLayers[i]);
        const CartesianVector parentOuterCentroid(pParentCluster->GetCentroid(parentOuterLayer));

        const size_t jStart(innerOrderPreserved ?
            static_cast<size_t>(std::upper_bound(m_innerLayers.begin(), m_innerLayers.end(), parentOuterLayer) - m_innerLayers.begin()) : 0u);

        // Pre-check whether at least one plausible daughter exists before running FitEnd
        bool anyPlausibleDaughter(false);
        for (size_t j = jStart; j < nClusters; ++j)
        {
            const unsigned int daughterInnerLayer(m_innerLayers[j]);
            if ((daughterInnerLayer > parentOuterLayer) && ((daughterInnerLayer - parentOuterLayer) > m_maxLayerDifference))
            {
                if (innerOrderPreserved || (j > i))
                    break;
                continue;
            }
            if ((NULL == m_clusterVector[j]) || (i == j) || (daughterInnerLayer <= parentOuterLayer))
                continue;
            if ((parentOuterCentroid - ensureInnerCentroid(j)).GetMagnitudeSquared() <= maxCentSlackSq)
            {
                anyPlausibleDaughter = true;
                break;
            }
        }

        if (!anyPlausibleDaughter)
        {
            ++i;
            continue;
        }

        ClusterFitResult parentClusterFitResult;
        if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitEnd(pParentCluster, m_nPointsToFit, parentClusterFitResult))
        {
            ++i;
            continue;
        }

        if (!parentClusterFitResult.IsFitSuccessful() || (parentClusterFitResult.GetChi2() > m_fitToAllHitsChi2Cut))
        {
            ++i;
            continue;
        }

        const CartesianVector &fitDir(parentClusterFitResult.GetDirection());

        float minPerpendicularDistance(std::numeric_limits<float>::max());
        int bestDaughterIdx(-1);
        float bestDaughterClusterEnergy(std::numeric_limits<float>::max());

        for (size_t j = jStart; j < nClusters; ++j)
        {
            const unsigned int daughterInnerLayer(m_innerLayers[j]);
            if ((daughterInnerLayer > parentOuterLayer) && ((daughterInnerLayer - parentOuterLayer) > m_maxLayerDifference))
            {
                if (innerOrderPreserved || (j > i))
                    break;
                continue;
            }

            const Cluster *const pDaughterCluster(m_clusterVector[j]);

            if ((NULL == pDaughterCluster) || (i == j))
                continue;

            if (daughterInnerLayer <= parentOuterLayer)
                continue;

            const CartesianVector centroidDifference(parentOuterCentroid - ensureInnerCentroid(j));
            const float centMagSq(centroidDifference.GetMagnitudeSquared());

            if (centMagSq > maxCentSlackSq)
                continue;

            const CartesianVector parentCrossProduct(fitDir.GetCrossProduct(centroidDifference));
            const float perpDistSq(parentCrossProduct.GetMagnitudeSquared());
            if ((centMagSq >= 1.e-4f) && (perpDistSq > maxPerpSlackSq))
                continue;

            if ((centMagSq >= 1.e-4f) && (m_maxFitDirectionDotProduct < 0.f) && (centroidDifference.GetDotProduct(fitDir) >= 0.f))
                continue;

            const float centMag(std::sqrt(centMagSq));
            if (centMag > m_maxCentroidDifference)
                continue;

            if (centroidDifference.GetUnitVector().GetDotProduct(fitDir) > m_maxFitDirectionDotProduct)
                continue;

            if (perpDistSq > maxPerpSlackSq)
                continue;

            const float perpendicularDistance(std::sqrt(perpDistSq));
            if (perpendicularDistance > minPerpendicularDistance)
                continue;

            if (m_innerFine[j] < 0)
                m_innerFine[j] = (pGeometry->GetHitTypeGranularity(pDaughterCluster->GetInnerLayerHitType()) <= FINE) ? 1 : 0;

            const float perpendicularDistanceCut((0 != m_innerFine[j]) ?
                m_perpendicularDistanceCutFine : m_perpendicularDistanceCutCoarse);

            if (perpendicularDistance > perpendicularDistanceCut)
                continue;

            const float daughterClusterEnergy(pDaughterCluster->GetHadronicEnergy());

            if ((perpendicularDistance < minPerpendicularDistance) ||
                ((perpendicularDistance == minPerpendicularDistance) && (daughterClusterEnergy < bestDaughterClusterEnergy)))
            {
                bestDaughterIdx = static_cast<int>(j);
                minPerpendicularDistance = perpendicularDistance;
                bestDaughterClusterEnergy = daughterClusterEnergy;
            }
        }

        if (bestDaughterIdx >= 0)
        {
            const size_t bd(static_cast<size_t>(bestDaughterIdx));
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, m_clusterVector[bd]));
            m_clusterVector[bd] = NULL;
            const unsigned int newInner(pParentCluster->GetInnerPseudoLayer());
            if (newInner != m_innerLayers[i])
            {
                m_innerLayers[i] = newInner;
                m_innerCentroidValid[i] = 0u;
                m_innerFine[i] = -1;
                innerOrderPreserved = false;
            }
            m_outerLayers[i] = pParentCluster->GetOuterPseudoLayer();
            continue;
        }

        ++i;
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging2Algorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitsInCluster", m_minHitsInCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinOccupiedLayersInCluster", m_minOccupiedLayersInCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitToAllHitsChi2Cut", m_fitToAllHitsChi2Cut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NPointsToFit", m_nPointsToFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayerDifference", m_maxLayerDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxCentroidDifference", m_maxCentroidDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitDirectionDotProduct", m_maxFitDirectionDotProduct));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PerpendicularDistanceCutFine", m_perpendicularDistanceCutFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PerpendicularDistanceCutCoarse", m_perpendicularDistanceCutCoarse));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
