/**
 *  @file   LCContent/src/LCTopologicalAssociation/ShowerMipMergingAlgorithm.cc
 * 
 *  @brief  Implementation of the shower mip merging algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/ShowerMipMergingAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

using namespace pandora;

namespace lc_content
{

ShowerMipMergingAlgorithm::ShowerMipMergingAlgorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minHitsInCluster(6),
    m_minOccupiedLayersInCluster(2),
    m_nPointsToFit(10),
    m_mipFractionCut(0.5f),
    m_fitToAllHitsRmsCut(10.f),
    m_maxCentroidDifference(1000.f),
    m_nFitProjectionLayers(5),
    m_maxDistanceToClosestHit(100.f),
    m_maxDistanceToClosestCentroid(25.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMergingAlgorithm::Run()
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    ClusterVector clusterVector;
    clusterVector.reserve(pClusterList->size());
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;

        if (pCluster->GetNCaloHits() < m_minHitsInCluster)
            continue;

        if (!ClusterHelper::CanMergeCluster(this->GetPandora(), pCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
            continue;

        clusterVector.push_back(pCluster);
    }

    const size_t nClusters(clusterVector.size());
    if (nClusters < 2u)
        return STATUS_CODE_SUCCESS;

    std::sort(clusterVector.begin(), clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    std::vector<std::pair<CartesianVector, float> > spheres;
    spheres.reserve(nClusters);
    std::vector<unsigned int> innerLayers(nClusters, 0u);
    std::vector<unsigned int> outerLayers(nClusters, 0u);

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(clusterVector[k]);
        float radius(0.f);
        const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(pClu, radius));
        spheres.push_back(std::make_pair(centre, radius));
        innerLayers[k] = pClu->GetInnerPseudoLayer();
        outerLayers[k] = pClu->GetOuterPseudoLayer();
    }

    const float maxCentroidDiffWithSlack(m_maxCentroidDifference * 1.0001f + 1e-2f);
    const float maxCentroidDiffSq(maxCentroidDiffWithSlack * maxCentroidDiffWithSlack);

    size_t i(0u);
    while (i < nClusters)
    {
        const Cluster *const pParentCluster(clusterVector[i]);

        if (NULL == pParentCluster)
        {
            ++i;
            continue;
        }

        if ((pParentCluster->GetMipFraction() - m_mipFractionCut) < std::numeric_limits<float>::epsilon())
        {
            ++i;
            continue;
        }

        if (pParentCluster->GetOrderedCaloHitList().size() < m_minOccupiedLayersInCluster)
        {
            ++i;
            continue;
        }

        if (!pParentCluster->GetFitToAllHitsResult().IsFitSuccessful() || (pParentCluster->GetFitToAllHitsResult().GetRms() > m_fitToAllHitsRmsCut))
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

        const unsigned int parentInnerLayer(innerLayers[i]);
        const unsigned int parentOuterLayer(outerLayers[i]);
        const unsigned int projEndLayer(parentOuterLayer + m_nFitProjectionLayers);
        const CartesianVector parentOuterCentroid(pParentCluster->GetCentroid(parentOuterLayer));
        const CartesianVector &fitIntercept(parentClusterFitResult.GetIntercept());
        const CartesianVector &fitDirection(parentClusterFitResult.GetDirection());

        float minDistanceToCentroid(m_maxDistanceToClosestCentroid);
        int bestDaughterIdx(-1);
        float bestDaughterClusterEnergy(std::numeric_limits<float>::max());

        for (size_t j = 0; j < nClusters; ++j)
        {
            const Cluster *const pDaughterCluster(clusterVector[j]);

            if ((NULL == pDaughterCluster) || (i == j))
                continue;

            const unsigned int daughterInnerLayer(innerLayers[j]);
            if ((daughterInnerLayer < parentInnerLayer) || (daughterInnerLayer > projEndLayer) || (outerLayers[j] < parentOuterLayer))
                continue;

            const std::pair<CartesianVector, float> &daughterSphere(spheres[j]);
            const float maxCylDist(m_maxDistanceToClosestHit + daughterSphere.second * 1.0001f + 1e-2f);
            if ((daughterSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                continue;

            const CartesianVector centroidDifference(parentOuterCentroid - pDaughterCluster->GetCentroid(daughterInnerLayer));
            if (centroidDifference.GetMagnitudeSquared() > maxCentroidDiffSq)
                continue;

            if (centroidDifference.GetMagnitude() > m_maxCentroidDifference)
                continue;

            const float distanceToClosestHit(ClusterHelper::GetDistanceToClosestHit(parentClusterFitResult, pDaughterCluster,
                parentOuterLayer, projEndLayer));

            if (distanceToClosestHit > m_maxDistanceToClosestHit)
                continue;

            const float distanceToClosestCentroid(ClusterHelper::GetDistanceToClosestCentroid(parentClusterFitResult, pDaughterCluster,
                parentOuterLayer, projEndLayer));

            const float daughterClusterEnergy(pDaughterCluster->GetHadronicEnergy());

            if ((distanceToClosestCentroid < minDistanceToCentroid) ||
                ((distanceToClosestCentroid == minDistanceToCentroid) && (daughterClusterEnergy < bestDaughterClusterEnergy)))
            {
                bestDaughterIdx = static_cast<int>(j);
                minDistanceToCentroid = distanceToClosestCentroid;
                bestDaughterClusterEnergy = daughterClusterEnergy;
            }
        }

        if (bestDaughterIdx >= 0)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, clusterVector[bestDaughterIdx]));
            clusterVector[bestDaughterIdx] = NULL;

            float updatedRadius(0.f);
            const CartesianVector updatedCentre(ClusterHelper::GetClusterBoundingSphere(pParentCluster, updatedRadius));
            spheres[i] = std::make_pair(updatedCentre, updatedRadius);
            innerLayers[i] = pParentCluster->GetInnerPseudoLayer();
            outerLayers[i] = pParentCluster->GetOuterPseudoLayer();
            continue;
        }

        ++i;
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMergingAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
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
        "NPointsToFit", m_nPointsToFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MipFractionCut", m_mipFractionCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitToAllHitsRmsCut", m_fitToAllHitsRmsCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxCentroidDifference", m_maxCentroidDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NFitProjectionLayers", m_nFitProjectionLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxDistanceToClosestHit", m_maxDistanceToClosestHit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxDistanceToClosestCentroid", m_maxDistanceToClosestCentroid));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
