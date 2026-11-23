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

    std::vector<std::pair<CartesianVector, float> > spheres(nClusters, std::make_pair(CartesianVector(0.f, 0.f, 0.f), 0.f));
    std::vector<uint8_t> sphereValid(nClusters, 0u);
    std::vector<unsigned int> innerLayers(nClusters, 0u);
    std::vector<unsigned int> outerLayers(nClusters, 0u);
    std::vector<uint8_t> alive(nClusters, 1u);

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(clusterVector[k]);
        innerLayers[k] = pClu->GetInnerPseudoLayer();
        outerLayers[k] = pClu->GetOuterPseudoLayer();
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

    // Loop over candidate daughter/parent cluster combinations
    size_t i(0u);
    while (i < nClusters)
    {
        if (0u == alive[i])
        {
            ++i;
            continue;
        }

        const Cluster *const pParentCluster(clusterVector[i]);

        if (pParentCluster->GetNCaloHits() < m_minCaloHitsPerCluster)
        {
            ++i;
            continue;
        }

        const unsigned int parentInnerLayer(innerLayers[i]);
        bool anyPlausibleDaughter(false);
        for (size_t j = 0; j < nClusters; ++j)
        {
            if ((0u == alive[j]) || (i == j))
                continue;
            const unsigned int dOut(outerLayers[j]);
            if (parentInnerLayer >= dOut)
                continue;
            const unsigned int projOut((dOut > m_nFitProjectionLayers) ? (dOut - m_nFitProjectionLayers) : 0u);
            if (innerLayers[j] <= projOut)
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

        float minFitDistanceToClosestHit(m_maxFitDistanceToClosestHit);
        int bestDaughterIdx(-1);
        float bestDaughterClusterEnergy(std::numeric_limits<float>::max());

        for (size_t j = 0; j < nClusters; ++j)
        {
            if ((0u == alive[j]) || (i == j))
                continue;

            const unsigned int daughterOuterLayer(outerLayers[j]);
            if ((parentShowerStartLayer <= daughterOuterLayer) || (parentInnerLayer >= daughterOuterLayer))
                continue;

            const unsigned int daughterInnerLayer(innerLayers[j]);
            const unsigned int fitProjectionOuterLayer((daughterOuterLayer > m_nFitProjectionLayers) ? (daughterOuterLayer - m_nFitProjectionLayers) : 0u);
            if (daughterInnerLayer > fitProjectionOuterLayer)
                continue;

            const std::pair<CartesianVector, float> &daughterSphere(ensureSphere(j));

            // Cylinder prune around parent MIP fit line
            const float maxCylDist(minFitDistanceToClosestHit + daughterSphere.second * 1.0001f + 1e-2f);
            if ((daughterSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                continue;

            const std::pair<CartesianVector, float> &parentSphere(ensureSphere(i));

            // Bounding-sphere prune for centroid distance
            const float maxCentDist(m_maxCentroidDistance + parentSphere.second + daughterSphere.second + 1e-2f);
            if (parentSphere.first.GetDistanceSquared(daughterSphere.first) > (maxCentDist * maxCentDist))
                continue;

            const Cluster *const pDaughterCluster(clusterVector[j]);
            const float fitDistanceToClosestHit(ClusterHelper::GetDistanceToClosestHit(parentClusterFitResult, pDaughterCluster,
                daughterInnerLayer, fitProjectionOuterLayer));

            if (fitDistanceToClosestHit > minFitDistanceToClosestHit)
                continue;

            const float daughterClusterEnergy(pDaughterCluster->GetHadronicEnergy());
            if ((fitDistanceToClosestHit == minFitDistanceToClosestHit) && !(daughterClusterEnergy < bestDaughterClusterEnergy))
                continue;

            float centroidDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != ClusterHelper::GetDistanceToClosestCentroid(pParentCluster, pDaughterCluster, centroidDistance))
                continue;

            if (centroidDistance > m_maxCentroidDistance)
                continue;

            bestDaughterIdx = static_cast<int>(j);
            minFitDistanceToClosestHit = fitDistanceToClosestHit;
            bestDaughterClusterEnergy = daughterClusterEnergy;
        }

        if (bestDaughterIdx >= 0)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, clusterVector[bestDaughterIdx]));
            clusterVector[bestDaughterIdx] = NULL;
            alive[bestDaughterIdx] = 0u;
            sphereValid[i] = 0u;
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
