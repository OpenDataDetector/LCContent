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

    if (pClusterList->size() < 2u)
    {
        // The reference still calls CanMergeCluster (which fills the Cluster photon-id cache) for a lone cluster
        for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
        {
            if ((*iter)->GetNCaloHits() >= m_minHitsInCluster)
                (void) ClusterHelper::CanMergeCluster(this->GetPandora(), *iter, m_canMergeMinMipFraction, m_canMergeMaxRms);
        }
        return STATUS_CODE_SUCCESS;
    }

    m_clusterVector.clear();
    if (m_clusterVector.capacity() < pClusterList->size())
        m_clusterVector.reserve(pClusterList->size());

    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;

        if (pCluster->GetNCaloHits() < m_minHitsInCluster)
            continue;

        if (!ClusterHelper::CanMergeCluster(this->GetPandora(), pCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
            continue;

        m_clusterVector.push_back(pCluster);
    }

    const size_t nClusters(m_clusterVector.size());
    if (nClusters < 2u)
        return STATUS_CODE_SUCCESS;

    std::sort(m_clusterVector.begin(), m_clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    if (m_spheres.size() < nClusters)
        m_spheres.resize(nClusters, std::make_pair(CartesianVector(0.f, 0.f, 0.f), 0.f));
    m_sphereValid.assign(nClusters, 0u);
    if (m_innerCentroids.size() < nClusters)
        m_innerCentroids.resize(nClusters, CartesianVector(0.f, 0.f, 0.f));
    m_innerCentroidValid.assign(nClusters, 0u);
    m_innerLayers.resize(nClusters);
    m_outerLayers.resize(nClusters);

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(m_clusterVector[k]);
        m_innerLayers[k] = pClu->GetInnerPseudoLayer();
        m_outerLayers[k] = pClu->GetOuterPseudoLayer();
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

    const float maxCentroidDiffWithSlack(m_maxCentroidDifference * 1.0001f + 1e-2f);
    const float maxCentroidDiffSq(maxCentroidDiffWithSlack * maxCentroidDiffWithSlack);
    bool innerOrderPreserved(true);

    size_t i(0u);
    while (i < nClusters)
    {
        const Cluster *const pParentCluster(m_clusterVector[i]);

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

        const unsigned int parentInnerLayer(m_innerLayers[i]);
        const unsigned int parentOuterLayer(m_outerLayers[i]);
        const unsigned int projEndLayer(parentOuterLayer + m_nFitProjectionLayers);
        const CartesianVector parentOuterCentroid(pParentCluster->GetCentroid(parentOuterLayer));

        const size_t jStart(innerOrderPreserved ?
            static_cast<size_t>(std::lower_bound(m_innerLayers.begin(), m_innerLayers.end(), parentInnerLayer) - m_innerLayers.begin()) : 0u);

        // Pre-check whether at least one plausible daughter exists within layer + centroid bounds before FitEnd
        bool anyPlausibleDaughter(false);
        for (size_t j = jStart; j < nClusters; ++j)
        {
            const unsigned int daughterInnerLayer(m_innerLayers[j]);
            if (daughterInnerLayer > projEndLayer)
            {
                if (innerOrderPreserved || (j > i))
                    break;
                continue;
            }
            if ((NULL == m_clusterVector[j]) || (i == j))
                continue;
            if ((daughterInnerLayer < parentInnerLayer) || (m_outerLayers[j] < parentOuterLayer))
                continue;
            if ((parentOuterCentroid - ensureInnerCentroid(j)).GetMagnitudeSquared() <= maxCentroidDiffSq)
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

        const CartesianVector &fitIntercept(parentClusterFitResult.GetIntercept());
        const CartesianVector &fitDirection(parentClusterFitResult.GetDirection());

        float minDistanceToCentroid(m_maxDistanceToClosestCentroid);
        int bestDaughterIdx(-1);
        float bestDaughterClusterEnergy(std::numeric_limits<float>::max());

        for (size_t j = jStart; j < nClusters; ++j)
        {
            const unsigned int daughterInnerLayer(m_innerLayers[j]);
            if (daughterInnerLayer > projEndLayer)
            {
                if (innerOrderPreserved || (j > i))
                    break;
                continue;
            }

            const Cluster *const pDaughterCluster(m_clusterVector[j]);

            if ((NULL == pDaughterCluster) || (i == j))
                continue;

            if ((daughterInnerLayer < parentInnerLayer) || (m_outerLayers[j] < parentOuterLayer))
                continue;

            // Cheap O(1) centroid separation check BEFORE computing daughter bounding sphere
            const CartesianVector centroidDifference(parentOuterCentroid - ensureInnerCentroid(j));
            if (centroidDifference.GetMagnitudeSquared() > maxCentroidDiffSq)
                continue;

            if (!m_sphereValid[j])
            {
                float radius(0.f);
                const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(pDaughterCluster, radius));
                m_spheres[j] = std::make_pair(centre, radius);
                m_sphereValid[j] = 1u;
            }
            const std::pair<CartesianVector, float> &daughterSphere(m_spheres[j]);
            const float maxCylDist(m_maxDistanceToClosestHit + daughterSphere.second * 1.0001f + 1e-2f);
            if ((daughterSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                continue;

            if (centroidDifference.GetMagnitude() > m_maxCentroidDifference)
                continue;

            // Check tight 25mm O(layers) centroid distance BEFORE looser 100mm O(hits) hit distance
            const float distanceToClosestCentroid(ClusterHelper::GetDistanceToClosestCentroid(parentClusterFitResult, pDaughterCluster,
                parentOuterLayer, projEndLayer));

            if (distanceToClosestCentroid > minDistanceToCentroid)
                continue;

            const float daughterClusterEnergy(pDaughterCluster->GetHadronicEnergy());
            if ((distanceToClosestCentroid == minDistanceToCentroid) && !(daughterClusterEnergy < bestDaughterClusterEnergy))
                continue;

            const float distanceToClosestHit(ClusterHelper::GetDistanceToClosestHit(parentClusterFitResult, pDaughterCluster,
                parentOuterLayer, projEndLayer));

            if (distanceToClosestHit > m_maxDistanceToClosestHit)
                continue;

            bestDaughterIdx = static_cast<int>(j);
            minDistanceToCentroid = distanceToClosestCentroid;
            bestDaughterClusterEnergy = daughterClusterEnergy;
        }

        if (bestDaughterIdx >= 0)
        {
            const size_t bd(static_cast<size_t>(bestDaughterIdx));
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, m_clusterVector[bd]));
            m_clusterVector[bd] = NULL;
            m_sphereValid[i] = 0u;
            m_innerCentroidValid[i] = 0u;
            const unsigned int newInner(pParentCluster->GetInnerPseudoLayer());
            if (newInner != m_innerLayers[i])
            {
                m_innerLayers[i] = newInner;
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
