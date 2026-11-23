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

    ClusterVector clusterVector;
    clusterVector.reserve(pClusterList->size());
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        if (ClusterHelper::CanMergeCluster(this->GetPandora(), *iter, m_canMergeMinMipFraction, m_canMergeMaxRms))
            clusterVector.push_back(*iter);
    }

    const size_t nClusters(clusterVector.size());
    if (nClusters < 2u)
        return STATUS_CODE_SUCCESS;

    std::sort(clusterVector.begin(), clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    std::vector<unsigned int> innerLayers(nClusters, 0u);
    std::vector<unsigned int> outerLayers(nClusters, 0u);
    for (size_t k = 0; k < nClusters; ++k)
    {
        innerLayers[k] = clusterVector[k]->GetInnerPseudoLayer();
        outerLayers[k] = clusterVector[k]->GetOuterPseudoLayer();
    }

    const float maxCentSlack(m_maxCentroidDifference * 1.0001f + 1e-2f);
    const float maxCentSlackSq(maxCentSlack * maxCentSlack);
    const GeometryManager *const pGeometry(PandoraContentApi::GetGeometry(*this));
    bool innerOrderPreserved(true);

    size_t i(0u);
    while (i < nClusters)
    {
        const Cluster *const pParentCluster(clusterVector[i]);

        if ((NULL == pParentCluster) ||
            (pParentCluster->GetNCaloHits() < m_minHitsInCluster) ||
            (pParentCluster->GetOrderedCaloHitList().size() < m_minOccupiedLayersInCluster))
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

        const unsigned int parentOuterLayer(outerLayers[i]);
        const CartesianVector parentOuterCentroid(pParentCluster->GetCentroid(parentOuterLayer));
        const CartesianVector &fitDir(parentClusterFitResult.GetDirection());

        float minPerpendicularDistance(std::numeric_limits<float>::max());
        int bestDaughterIdx(-1);
        float bestDaughterClusterEnergy(std::numeric_limits<float>::max());

        const size_t jStart(innerOrderPreserved ?
            static_cast<size_t>(std::upper_bound(innerLayers.begin(), innerLayers.end(), parentOuterLayer) - innerLayers.begin()) : 0u);

        for (size_t j = jStart; j < nClusters; ++j)
        {
            const unsigned int daughterInnerLayer(innerLayers[j]);
            if ((daughterInnerLayer > parentOuterLayer) && ((daughterInnerLayer - parentOuterLayer) > m_maxLayerDifference))
            {
                if (innerOrderPreserved || (j > i))
                    break;
                continue;
            }

            const Cluster *const pDaughterCluster(clusterVector[j]);

            if ((NULL == pDaughterCluster) || (i == j))
                continue;

            if (daughterInnerLayer <= parentOuterLayer)
                continue;

            const CartesianVector daughterInnerCentroid(pDaughterCluster->GetCentroid(daughterInnerLayer));
            const CartesianVector centroidDifference(parentOuterCentroid - daughterInnerCentroid);

            if (centroidDifference.GetMagnitudeSquared() > maxCentSlackSq)
                continue;

            if (centroidDifference.GetMagnitude() > m_maxCentroidDifference)
                continue;

            if (centroidDifference.GetUnitVector().GetDotProduct(fitDir) > m_maxFitDirectionDotProduct)
                continue;

            const CartesianVector parentCrossProduct(fitDir.GetCrossProduct(centroidDifference));
            const float perpendicularDistance(parentCrossProduct.GetMagnitude());

            const float perpendicularDistanceCut((pGeometry->GetHitTypeGranularity(pDaughterCluster->GetInnerLayerHitType()) <= FINE) ?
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
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, clusterVector[bestDaughterIdx]));
            clusterVector[bestDaughterIdx] = NULL;
            const unsigned int newInner(pParentCluster->GetInnerPseudoLayer());
            if (newInner != innerLayers[i])
            {
                innerLayers[i] = newInner;
                innerOrderPreserved = false;
            }
            outerLayers[i] = pParentCluster->GetOuterPseudoLayer();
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
