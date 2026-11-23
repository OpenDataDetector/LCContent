/**
 *  @file   LCContent/src/LCTopologicalAssociation/ShowerMipMerging4Algorithm.cc
 * 
 *  @brief  Implementation of the shower mip merging 4 algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/ShowerMipMerging4Algorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

using namespace pandora;

namespace lc_content
{

ShowerMipMerging4Algorithm::ShowerMipMerging4Algorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minCaloHitsPerDaughterCluster(6),
    m_minCaloHitsPerParentCluster(11),
    m_maxLayerDifference(4),
    m_maxProjectionDistance(50.f),
    m_maxProjectionDistanceRatio(0.9f),
    m_nProjectionExaminationLayers(4),
    m_maxCentroidDistance(500.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging4Algorithm::Run()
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
    struct ParentProjCache
    {
        CartesianVector innerCentroid;
        CartesianVector projDir;
    };
    std::vector<ParentProjCache> parentProjs(nClusters, ParentProjCache{CartesianVector(0.f, 0.f, 0.f), CartesianVector(0.f, 0.f, 0.f)});
    std::vector<uint8_t> parentProjValid(nClusters, 0u);
    std::vector<unsigned int> innerLayers(nClusters, 0u);
    std::vector<unsigned int> outerLayers(nClusters, 0u);
    std::vector<unsigned int> nHitsVec(nClusters, 0u);
    std::vector<uint8_t> alive(nClusters, 1u);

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

    for (size_t i = 0; i < nClusters; ++i)
    {
        if ((0u == alive[i]) || (nHitsVec[i] < m_minCaloHitsPerDaughterCluster))
            continue;

        const Cluster *const pDaughterCluster(clusterVector[i]);

        if (!ClusterHelper::CanMergeCluster(this->GetPandora(), pDaughterCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
            continue;

        int bestParentIdx(-1);
        float bestParentClusterEnergy(0.f);
        float minProjectionDistance(m_maxProjectionDistance);

        const unsigned int daughterInnerLayer(innerLayers[i]);

        for (size_t j = 0; j < nClusters; ++j)
        {
            if ((0u == alive[j]) || (i == j) || (nHitsVec[j] < m_minCaloHitsPerParentCluster))
                continue;

            const unsigned int parentOuterLayer(outerLayers[j]);
            const unsigned int minDaughterInnerLayer((parentOuterLayer > m_maxLayerDifference) ? (parentOuterLayer - m_maxLayerDifference) : 0u);

            if (daughterInnerLayer < minDaughterInnerLayer)
                continue;

            if (!sphereValid[i])
            {
                float radius(0.f);
                const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(pDaughterCluster, radius));
                spheres[i] = std::make_pair(centre, radius);
                sphereValid[i] = 1u;
            }
            const std::pair<CartesianVector, float> &daughterSphere(spheres[i]);

            const Cluster *const pParentCluster(clusterVector[j]);
            if (0u == parentProjValid[j])
            {
                parentProjs[j].innerCentroid = pParentCluster->GetCentroid(innerLayers[j]);
                parentProjs[j].projDir = pParentCluster->GetInitialDirection();
                parentProjValid[j] = 1u;
            }

            // Cylinder prune around parent initial projection line
            const ParentProjCache &pProj(parentProjs[j]);
            const float maxCylDist(minProjectionDistance + daughterSphere.second * 1.0001f + 1e-2f);
            if ((daughterSphere.first - pProj.innerCentroid).GetCrossProduct(pProj.projDir).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                continue;

            const float projectionDistance(this->GetDistanceFromInitialProjection(pParentCluster, pDaughterCluster));
            if (projectionDistance > minProjectionDistance)
                continue;

            const float parentClusterEnergy(pParentCluster->GetHadronicEnergy());

            if ((projectionDistance < minProjectionDistance) ||
                ((projectionDistance == minProjectionDistance) && (parentClusterEnergy > bestParentClusterEnergy)))
            {
                minProjectionDistance = projectionDistance;
                bestParentIdx = static_cast<int>(j);
                bestParentClusterEnergy = parentClusterEnergy;
            }
        }

        if (bestParentIdx < 0)
            continue;

        const Cluster *const pBestParentCluster(clusterVector[bestParentIdx]);

        float centroidDistance(std::numeric_limits<float>::max());
        if (STATUS_CODE_SUCCESS != ClusterHelper::GetDistanceToClosestCentroid(pBestParentCluster, pDaughterCluster, centroidDistance))
            continue;

        if (centroidDistance < m_maxCentroidDistance)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            clusterVector[i] = NULL;
            alive[i] = 0u;
            sphereValid[bestParentIdx] = 0u;
            parentProjValid[bestParentIdx] = 0u;
            nHitsVec[bestParentIdx] = pBestParentCluster->GetNCaloHits();
            innerLayers[bestParentIdx] = pBestParentCluster->GetInnerPseudoLayer();
            outerLayers[bestParentIdx] = pBestParentCluster->GetOuterPseudoLayer();
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ShowerMipMerging4Algorithm::GetDistanceFromInitialProjection(const Cluster *const pClusterToProject, const Cluster *const pClusterToExamine) const
{
    const CartesianVector innerCentroidI(pClusterToProject->GetCentroid(pClusterToProject->GetInnerPseudoLayer()));
    const CartesianVector &projectedDirection(pClusterToProject->GetInitialDirection());

    float minDistance(std::numeric_limits<float>::max());
    const unsigned int lastLayer(pClusterToExamine->GetInnerPseudoLayer() + m_nProjectionExaminationLayers);
    const OrderedCaloHitList &orderedCaloHitList(pClusterToExamine->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        if (iter->first > lastLayer)
            break;

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector separation((*hitIter)->GetPositionVector() - innerCentroidI);
            const float parallelDistance(std::fabs(projectedDirection.GetDotProduct(separation)));
            if (0.f == parallelDistance)
                continue;

            const CartesianVector directionCrossSeparation(projectedDirection.GetCrossProduct(separation));
            const float perpendicularDistance(directionCrossSeparation.GetMagnitude());

            if ((perpendicularDistance / parallelDistance) > m_maxProjectionDistanceRatio)
                continue;

            if (perpendicularDistance < minDistance)
                minDistance = perpendicularDistance;
        }
    }

    return minDistance;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging4Algorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsPerDaughterCluster", m_minCaloHitsPerDaughterCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsPerParentCluster", m_minCaloHitsPerParentCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayerDifference", m_maxLayerDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxProjectionDistance", m_maxProjectionDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxProjectionDistanceRatio", m_maxProjectionDistanceRatio));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NProjectionExaminationLayers", m_nProjectionExaminationLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxCentroidDistance", m_maxCentroidDistance));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
