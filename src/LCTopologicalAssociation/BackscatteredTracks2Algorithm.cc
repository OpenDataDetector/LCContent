/**
 *  @file   LCContent/src/LCTopologicalAssociation/BackscatteredTracks2Algorithm.cc
 * 
 *  @brief  Implementation of the backscattered tracks 2 algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/BackscatteredTracks2Algorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

using namespace pandora;

namespace lc_content
{

BackscatteredTracks2Algorithm::BackscatteredTracks2Algorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minCaloHitsPerCluster(6),
    m_maxFitRms(15.f),
    m_nFitProjectionLayers(2),
    m_maxFitDistanceToClosestHit(30.f),
    m_maxCentroidDistance(1000.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode BackscatteredTracks2Algorithm::Run()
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

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(clusterVector[k]);
        float radius(0.f);
        const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(pClu, radius));
        spheres.push_back(std::make_pair(centre, radius));
        innerLayers[k] = pClu->GetInnerPseudoLayer();
        outerLayers[k] = pClu->GetOuterPseudoLayer();
    }

    // Loop over candidate daughter/parent cluster combinations
    size_t i(0u);
    while (i < nClusters)
    {
        const Cluster *const pParentCluster(clusterVector[i]);

        if ((NULL == pParentCluster) || (pParentCluster->GetNCaloHits() < m_minCaloHitsPerCluster))
        {
            ++i;
            continue;
        }

        const unsigned int parentInnerLayer(innerLayers[i]);
        const unsigned int parentShowerStartLayer(pParentCluster->GetShowerStartLayer(this->GetPandora()));

        ClusterFitResult parentClusterFitResult;
        if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitLayers(pParentCluster, parentInnerLayer, parentShowerStartLayer, parentClusterFitResult))
        {
            ++i;
            continue;
        }

        if (!parentClusterFitResult.IsFitSuccessful() || (parentClusterFitResult.GetRms() > m_maxFitRms))
        {
            ++i;
            continue;
        }

        const CartesianVector &fitIntercept(parentClusterFitResult.GetIntercept());
        const CartesianVector &fitDirection(parentClusterFitResult.GetDirection());
        const std::pair<CartesianVector, float> &parentSphere(spheres[i]);

        float minFitDistanceToClosestHit(m_maxFitDistanceToClosestHit);
        int bestDaughterIdx(-1);
        float bestDaughterClusterEnergy(std::numeric_limits<float>::max());

        for (size_t j = 0; j < nClusters; ++j)
        {
            const Cluster *const pDaughterCluster(clusterVector[j]);

            if ((NULL == pDaughterCluster) || (i == j))
                continue;

            const unsigned int daughterOuterLayer(outerLayers[j]);
            if ((parentShowerStartLayer <= daughterOuterLayer) || (parentInnerLayer >= daughterOuterLayer))
                continue;

            const unsigned int daughterInnerLayer(innerLayers[j]);
            const unsigned int fitProjectionOuterLayer((daughterOuterLayer > m_nFitProjectionLayers) ? (daughterOuterLayer - m_nFitProjectionLayers) : 0u);
            if (daughterInnerLayer > fitProjectionOuterLayer)
                continue;

            const std::pair<CartesianVector, float> &daughterSphere(spheres[j]);

            // Cylinder prune around parent MIP fit line
            const float maxCylDist(minFitDistanceToClosestHit + daughterSphere.second * 1.0001f + 1e-2f);
            if ((daughterSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                continue;

            // Bounding-sphere prune for centroid distance
            const float maxCentDist(m_maxCentroidDistance + parentSphere.second + daughterSphere.second + 1e-2f);
            if (parentSphere.first.GetDistanceSquared(daughterSphere.first) > (maxCentDist * maxCentDist))
                continue;

            float centroidDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != ClusterHelper::GetDistanceToClosestCentroid(pParentCluster, pDaughterCluster, centroidDistance))
                continue;

            if (centroidDistance > m_maxCentroidDistance)
                continue;

            const float fitDistanceToClosestHit(ClusterHelper::GetDistanceToClosestHit(parentClusterFitResult, pDaughterCluster,
                daughterInnerLayer, fitProjectionOuterLayer));

            const float daughterClusterEnergy(pDaughterCluster->GetHadronicEnergy());

            if ((fitDistanceToClosestHit < minFitDistanceToClosestHit) ||
                ((fitDistanceToClosestHit == minFitDistanceToClosestHit) && (daughterClusterEnergy < bestDaughterClusterEnergy)))
            {
                bestDaughterIdx = static_cast<int>(j);
                minFitDistanceToClosestHit = fitDistanceToClosestHit;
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

StatusCode BackscatteredTracks2Algorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsPerCluster", m_minCaloHitsPerCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitRms", m_maxFitRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NFitProjectionLayers", m_nFitProjectionLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitDistanceToClosestHit", m_maxFitDistanceToClosestHit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxCentroidDistance", m_maxCentroidDistance));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
