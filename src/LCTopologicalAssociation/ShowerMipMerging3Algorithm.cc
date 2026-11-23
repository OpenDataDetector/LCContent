/**
 *  @file   LCContent/src/LCTopologicalAssociation/ShowerMipMerging3Algorithm.cc
 * 
 *  @brief  Implementation of the shower mip merging 3 algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/ShowerMipMerging3Algorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

using namespace pandora;

namespace lc_content
{

ShowerMipMerging3Algorithm::ShowerMipMerging3Algorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minCaloHitsInDaughter(6),
    m_minOccupiedLayersInDaughter(4),
    m_minCaloHitsInParent(3),
    m_nPointsToFit(10),
    m_maxFitChi2(10.f),
    m_nFitProjectionLayers(4),
    m_maxFitDistanceToClosestHit(30.f),
    m_maxClusterApproach(250.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging3Algorithm::Run()
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    if (pClusterList->size() < 2u)
        return STATUS_CODE_SUCCESS;

    ClusterVector clusterVector(pClusterList->begin(), pClusterList->end());
    std::sort(clusterVector.begin(), clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const size_t nClusters(clusterVector.size());
    std::vector<std::pair<CartesianVector, float> > spheres(nClusters, std::make_pair(CartesianVector(0.f, 0.f, 0.f), 0.f));
    std::vector<uint8_t> sphereValid(nClusters, 0u);
    std::vector<unsigned int> innerLayers(nClusters, 0u);
    std::vector<unsigned int> outerLayers(nClusters, 0u);
    std::vector<unsigned int> nHitsVec(nClusters, 0u);

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(clusterVector[k]);
        nHitsVec[k] = pClu->GetNCaloHits();
        if (nHitsVec[k] > 0u)
        {
            innerLayers[k] = pClu->GetInnerPseudoLayer();
            outerLayers[k] = pClu->GetOuterPseudoLayer();
        }
    }

    auto ensureSphere = [&](const size_t idx) -> const std::pair<CartesianVector, float> &
    {
        if (!sphereValid[idx])
        {
            float radius(0.f);
            const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(clusterVector[idx], radius));
            spheres[idx] = std::make_pair(centre, radius);
            sphereValid[idx] = 1u;
        }
        return spheres[idx];
    };

    for (size_t i = 0; i < nClusters; ++i)
    {
        const Cluster *const pDaughterCluster(clusterVector[i]);

        if ((NULL == pDaughterCluster) || (nHitsVec[i] < m_minCaloHitsInDaughter))
            continue;

        if (pDaughterCluster->GetOrderedCaloHitList().size() < m_minOccupiedLayersInDaughter)
            continue;

        if (!ClusterHelper::CanMergeCluster(this->GetPandora(), pDaughterCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
            continue;

        ClusterFitResult daughterClusterFitResult;
        if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitStart(pDaughterCluster, m_nPointsToFit, daughterClusterFitResult))
            continue;

        if (daughterClusterFitResult.GetChi2() > m_maxFitChi2)
            continue;

        const CartesianVector &fitIntercept(daughterClusterFitResult.GetIntercept());
        const CartesianVector &fitDirection(daughterClusterFitResult.GetDirection());
        const unsigned int daughterInnerLayer(innerLayers[i]);

        int bestParentIdx(-1);
        float bestParentClusterEnergy(0.f);
        float minFitDistanceToClosestHit(m_maxFitDistanceToClosestHit);

        for (size_t j = 0; j < nClusters; ++j)
        {
            const Cluster *const pParentCluster(clusterVector[j]);

            if ((NULL == pParentCluster) || (i == j) || (nHitsVec[j] < m_minCaloHitsInParent))
                continue;

            const unsigned int parentOuterLayer(outerLayers[j]);
            if (daughterInnerLayer < parentOuterLayer)
                continue;

            const std::pair<CartesianVector, float> &parentSphere(ensureSphere(j));

            // Cylinder prune around daughter fit line (30 mm)
            const float maxCylDist(minFitDistanceToClosestHit + parentSphere.second * 1.0001f + 1e-2f);
            if ((parentSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                continue;

            const std::pair<CartesianVector, float> &daughterSphere(ensureSphere(i));

            // Squared bounding-sphere prune for cluster approach (250 mm)
            const float maxAppDist(m_maxClusterApproach + daughterSphere.second + parentSphere.second + 1e-2f);
            if (daughterSphere.first.GetDistanceSquared(parentSphere.first) > (maxAppDist * maxAppDist))
                continue;

            const float clusterApproach(ClusterHelper::GetDistanceToClosestHit(pDaughterCluster, pParentCluster));
            if (clusterApproach > m_maxClusterApproach)
                continue;

            const unsigned int fitProjectionInnerLayer((parentOuterLayer > m_nFitProjectionLayers) ? (parentOuterLayer - m_nFitProjectionLayers) : 0u);
            const float fitDistanceToClosestHit(ClusterHelper::GetDistanceToClosestHit(daughterClusterFitResult, pParentCluster, fitProjectionInnerLayer, parentOuterLayer));

            const float parentClusterEnergy(pParentCluster->GetHadronicEnergy());

            if ((fitDistanceToClosestHit < minFitDistanceToClosestHit) ||
                ((fitDistanceToClosestHit == minFitDistanceToClosestHit) && (parentClusterEnergy > bestParentClusterEnergy)))
            {
                minFitDistanceToClosestHit = fitDistanceToClosestHit;
                bestParentIdx = static_cast<int>(j);
                bestParentClusterEnergy = parentClusterEnergy;
            }
        }

        if (bestParentIdx >= 0)
        {
            const Cluster *const pBestParentCluster(clusterVector[bestParentIdx]);
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            clusterVector[i] = NULL;
            sphereValid[bestParentIdx] = 0u;
            nHitsVec[bestParentIdx] = pBestParentCluster->GetNCaloHits();
            innerLayers[bestParentIdx] = pBestParentCluster->GetInnerPseudoLayer();
            outerLayers[bestParentIdx] = pBestParentCluster->GetOuterPseudoLayer();
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging3Algorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsInDaughter", m_minCaloHitsInDaughter));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinOccupiedLayersInDaughter", m_minOccupiedLayersInDaughter));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsInParent", m_minCaloHitsInParent));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NPointsToFit", m_nPointsToFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitChi2", m_maxFitChi2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NFitProjectionLayers", m_nFitProjectionLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitDistanceToClosestHit", m_maxFitDistanceToClosestHit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxClusterApproach", m_maxClusterApproach));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
