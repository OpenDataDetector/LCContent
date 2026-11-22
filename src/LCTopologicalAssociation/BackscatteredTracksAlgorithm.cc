/**
 *  @file   LCContent/src/LCTopologicalAssociation/BackscatteredTracksAlgorithm.cc
 * 
 *  @brief  Implementation of the backscattered tracks algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/BackscatteredTracksAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

using namespace pandora;

namespace lc_content
{

BackscatteredTracksAlgorithm::BackscatteredTracksAlgorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minCaloHitsPerCluster(6),
    m_fitToAllHitsRmsCut(10.f),
    m_nOuterFitExclusionLayers(2),
    m_nFitProjectionLayers(2),
    m_maxFitDistanceToClosestHit(30.f),
    m_maxCentroidDistance(100.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode BackscatteredTracksAlgorithm::Run()
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    // Apply preselection and order clusters by inner layer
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

    std::vector<std::pair<CartesianVector, float> > spheres;
    spheres.reserve(nClusters);
    std::vector<unsigned int> innerLayers(nClusters, 0u);
    std::vector<unsigned int> outerLayers(nClusters, 0u);
    std::vector<uint8_t> canMerge(nClusters, 1u);

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(clusterVector[k]);
        float radius(0.f);
        const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(pClu, radius));
        spheres.push_back(std::make_pair(centre, radius));
        innerLayers[k] = pClu->GetInnerPseudoLayer();
        outerLayers[k] = pClu->GetOuterPseudoLayer();
    }

    for (size_t i = 0; i < nClusters; ++i)
    {
        const Cluster *const pDaughterCluster(clusterVector[i]);

        if ((NULL == pDaughterCluster) || !canMerge[i])
            continue;

        if (pDaughterCluster->GetNCaloHits() < m_minCaloHitsPerCluster)
            continue;

        if (!pDaughterCluster->GetFitToAllHitsResult().IsFitSuccessful() || (pDaughterCluster->GetFitToAllHitsResult().GetRms() > m_fitToAllHitsRmsCut))
            continue;

        const unsigned int daughterInnerLayer(innerLayers[i]);
        const unsigned int daughterOuterLayer(outerLayers[i]);
        const unsigned int daughterOuterFitLayer((daughterOuterLayer > m_nOuterFitExclusionLayers) ? daughterOuterLayer - m_nOuterFitExclusionLayers : 0u);

        ClusterFitResult daughterClusterFitResult;
        if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitLayers(pDaughterCluster, daughterInnerLayer, daughterOuterFitLayer, daughterClusterFitResult))
            continue;

        const CartesianVector &fitIntercept(daughterClusterFitResult.GetIntercept());
        const CartesianVector &fitDirection(daughterClusterFitResult.GetDirection());
        const std::pair<CartesianVector, float> &daughterSphere(spheres[i]);

        int bestParentIdx(-1);
        float bestParentClusterEnergy(0.f);
        float minFitDistanceToClosestHit(m_maxFitDistanceToClosestHit);

        const unsigned int fitProjectionInnerLayer((daughterOuterLayer > m_nFitProjectionLayers) ? daughterOuterLayer - m_nFitProjectionLayers : 0u);
        const unsigned int fitProjectionOuterLayer(daughterOuterLayer + m_nFitProjectionLayers);

        for (size_t j = 0; j < nClusters; ++j)
        {
            const Cluster *const pParentCluster(clusterVector[j]);

            if ((NULL == pParentCluster) || (i == j) || !canMerge[j])
                continue;

            if ((outerLayers[j] <= daughterOuterLayer) || (innerLayers[j] >= daughterOuterLayer))
                continue;

            const std::pair<CartesianVector, float> &parentSphere(spheres[j]);

            // Cylinder prune around daughter fit line
            const float maxCylDist(minFitDistanceToClosestHit + parentSphere.second * 1.0001f + 1e-2f);
            if ((parentSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                continue;

            // Squared bounding-sphere prune for centroid distance
            const float maxCentDist(m_maxCentroidDistance + daughterSphere.second + parentSphere.second + 1e-2f);
            if (daughterSphere.first.GetDistanceSquared(parentSphere.first) > (maxCentDist * maxCentDist))
                continue;

            float centroidDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != ClusterHelper::GetDistanceToClosestCentroid(pParentCluster, pDaughterCluster, centroidDistance))
                continue;

            if (centroidDistance > m_maxCentroidDistance)
                continue;

            const float fitDistanceToClosestHit(ClusterHelper::GetDistanceToClosestHit(daughterClusterFitResult, pParentCluster,
                fitProjectionInnerLayer, fitProjectionOuterLayer));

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

            float updatedRadius(0.f);
            const CartesianVector updatedCentre(ClusterHelper::GetClusterBoundingSphere(pBestParentCluster, updatedRadius));
            spheres[bestParentIdx] = std::make_pair(updatedCentre, updatedRadius);
            innerLayers[bestParentIdx] = pBestParentCluster->GetInnerPseudoLayer();
            outerLayers[bestParentIdx] = pBestParentCluster->GetOuterPseudoLayer();
            canMerge[bestParentIdx] = ClusterHelper::CanMergeCluster(this->GetPandora(), pBestParentCluster, m_canMergeMinMipFraction, m_canMergeMaxRms) ? 1u : 0u;
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode BackscatteredTracksAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsPerCluster", m_minCaloHitsPerCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitToAllHitsRmsCut", m_fitToAllHitsRmsCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NOuterFitExclusionLayers", m_nOuterFitExclusionLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NFitProjectionLayers", m_nFitProjectionLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitDistanceToClosestHit", m_maxFitDistanceToClosestHit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxCentroidDistance", m_maxCentroidDistance));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
