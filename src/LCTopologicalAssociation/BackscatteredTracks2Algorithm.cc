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

    if (m_spheres.size() < nClusters)
        m_spheres.resize(nClusters, std::make_pair(CartesianVector(0.f, 0.f, 0.f), 0.f));
    m_sphereValid.assign(nClusters, 0u);
    m_innerLayers.resize(nClusters);
    m_outerLayers.resize(nClusters);
    m_isSpanEnough.resize(nClusters);
    m_alive.assign(nClusters, 1u);

    unsigned int maxDOutBucket(0u);
    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(m_clusterVector[k]);
        const unsigned int inL(pClu->GetInnerPseudoLayer());
        const unsigned int outL(pClu->GetOuterPseudoLayer());
        const unsigned int projOut((outL > m_nFitProjectionLayers) ? (outL - m_nFitProjectionLayers) : 0u);
        const uint8_t spanOk((inL <= projOut) ? 1u : 0u);
        m_innerLayers[k] = inL;
        m_outerLayers[k] = outL;
        m_isSpanEnough[k] = spanOk;
        if ((0u != spanOk) && (outL > maxDOutBucket))
            maxDOutBucket = outL;
    }

    unsigned int maxPlausibleOuter(0u);
    unsigned int secondMaxPlausibleOuter(0u);
    size_t maxPlausibleOwner(nClusters);

    auto recomputeMaxPlausible = [&]()
    {
        maxPlausibleOuter = 0u;
        secondMaxPlausibleOuter = 0u;
        maxPlausibleOwner = nClusters;
        for (size_t k = 0; k < nClusters; ++k)
        {
            if ((0u == m_alive[k]) || (0u == m_isSpanEnough[k]))
                continue;
            const unsigned int dOut(m_outerLayers[k]);
            if (dOut >= maxPlausibleOuter)
            {
                secondMaxPlausibleOuter = maxPlausibleOuter;
                maxPlausibleOuter = dOut;
                maxPlausibleOwner = k;
            }
            else if (dOut > secondMaxPlausibleOuter)
            {
                secondMaxPlausibleOuter = dOut;
            }
        }
    };
    recomputeMaxPlausible();

    const bool useBuckets(nClusters >= 48u);
    if (useBuckets)
    {
        if (m_daughtersByOuterLayer.size() <= maxDOutBucket)
            m_daughtersByOuterLayer.resize(maxDOutBucket + 1u);
        for (unsigned int l = 0u; l <= maxDOutBucket; ++l)
            m_daughtersByOuterLayer[l].clear();

        for (uint32_t j = 0u; j < static_cast<uint32_t>(nClusters); ++j)
        {
            if (0u != m_isSpanEnough[j])
                m_daughtersByOuterLayer[m_outerLayers[j]].push_back(j);
        }
    }

    auto ensureSphere = [&](const size_t idx) -> const std::pair<CartesianVector, float> &
    {
        if (!m_sphereValid[idx])
        {
            float radius(0.f);
            const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(m_clusterVector[idx], radius));
            m_spheres[idx] = std::make_pair(centre, radius);
            m_sphereValid[idx] = 1u;
        }
        return m_spheres[idx];
    };

    size_t i(0u);
    while (i < nClusters)
    {
        if (0u == m_alive[i])
        {
            ++i;
            continue;
        }

        const Cluster *const pParentCluster(m_clusterVector[i]);

        if (pParentCluster->GetNCaloHits() < m_minCaloHitsPerCluster)
        {
            ++i;
            continue;
        }

        // O(1) exact replacement for the O(N) anyPlausibleDaughter pre-scan
        const unsigned int parentInnerLayer(m_innerLayers[i]);
        const unsigned int bestOtherOuter((i == maxPlausibleOwner) ? secondMaxPlausibleOuter : maxPlausibleOuter);
        if (parentInnerLayer >= bestOtherOuter)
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

        auto evalDaughter = [&](const size_t j)
        {
            if ((0u == m_alive[j]) || (i == j) || (0u == m_isSpanEnough[j]))
                return;

            const unsigned int daughterOuterLayer(m_outerLayers[j]);
            if ((parentShowerStartLayer <= daughterOuterLayer) || (parentInnerLayer >= daughterOuterLayer))
                return;

            const unsigned int daughterInnerLayer(m_innerLayers[j]);
            const unsigned int fitProjectionOuterLayer((daughterOuterLayer > m_nFitProjectionLayers) ? (daughterOuterLayer - m_nFitProjectionLayers) : 0u);
            if (daughterInnerLayer > fitProjectionOuterLayer)
                return;

            const std::pair<CartesianVector, float> &daughterSphere(ensureSphere(j));

            // Cylinder prune around parent MIP fit line
            const float maxCylDist(minFitDistanceToClosestHit + daughterSphere.second * 1.0001f + 1e-2f);
            if ((daughterSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                return;

            const std::pair<CartesianVector, float> &parentSphere(ensureSphere(i));

            // Bounding-sphere prune for centroid distance
            const float maxCentDist(m_maxCentroidDistance + parentSphere.second + daughterSphere.second + 1e-2f);
            if (parentSphere.first.GetDistanceSquared(daughterSphere.first) > (maxCentDist * maxCentDist))
                return;

            const Cluster *const pDaughterCluster(m_clusterVector[j]);
            const float fitDistanceToClosestHit(ClusterHelper::GetDistanceToClosestHit(parentClusterFitResult, pDaughterCluster,
                daughterInnerLayer, fitProjectionOuterLayer));

            if (fitDistanceToClosestHit > minFitDistanceToClosestHit)
                return;

            const float daughterClusterEnergy(pDaughterCluster->GetHadronicEnergy());
            if ((fitDistanceToClosestHit == minFitDistanceToClosestHit) && !(daughterClusterEnergy < bestDaughterClusterEnergy))
                return;

            float centroidDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != ClusterHelper::GetDistanceToClosestCentroid(pParentCluster, pDaughterCluster, centroidDistance))
                return;

            if (centroidDistance > m_maxCentroidDistance)
                return;

            bestDaughterIdx = static_cast<int>(j);
            minFitDistanceToClosestHit = fitDistanceToClosestHit;
            bestDaughterClusterEnergy = daughterClusterEnergy;
        };

        if (useBuckets)
        {
            if (parentShowerStartLayer > (parentInnerLayer + 1u))
            {
                const unsigned int loL(parentInnerLayer + 1u);
                const unsigned int hiL(std::min(parentShowerStartLayer - 1u, maxDOutBucket));
                m_candJ.clear();
                for (unsigned int dOut = loL; dOut <= hiL; ++dOut)
                {
                    const std::vector<uint32_t> &bucket(m_daughtersByOuterLayer[dOut]);
                    for (size_t bi = 0, biEnd = bucket.size(); bi < biEnd; ++bi)
                    {
                        const uint32_t j(bucket[bi]);
                        if ((0u == m_alive[j]) || (i == static_cast<size_t>(j)) || (m_outerLayers[j] != dOut) || (0u == m_isSpanEnough[j]))
                            continue;

                        const std::pair<CartesianVector, float> &dSphere(ensureSphere(j));
                        const float maxCylDist(m_maxFitDistanceToClosestHit + dSphere.second * 1.0001f + 1e-2f);
                        if ((dSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() <= (maxCylDist * maxCylDist))
                            m_candJ.push_back(j);
                    }
                }

                if (m_candJ.size() > 1u)
                {
                    std::sort(m_candJ.begin(), m_candJ.end());
                    m_candJ.erase(std::unique(m_candJ.begin(), m_candJ.end()), m_candJ.end());
                }

                for (size_t ci = 0, ciEnd = m_candJ.size(); ci < ciEnd; ++ci)
                    evalDaughter(static_cast<size_t>(m_candJ[ci]));
            }
        }
        else
        {
            for (size_t j = 0; j < nClusters; ++j)
                evalDaughter(j);
        }

        if (bestDaughterIdx >= 0)
        {
            const size_t bd(static_cast<size_t>(bestDaughterIdx));
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, m_clusterVector[bd]));
            m_clusterVector[bd] = NULL;
            m_alive[bd] = 0u;
            m_sphereValid[i] = 0u;

            const unsigned int newIn(pParentCluster->GetInnerPseudoLayer());
            const unsigned int newOut(pParentCluster->GetOuterPseudoLayer());
            const unsigned int projOut((newOut > m_nFitProjectionLayers) ? (newOut - m_nFitProjectionLayers) : 0u);
            const uint8_t newSpanOk((newIn <= projOut) ? 1u : 0u);
            m_innerLayers[i] = newIn;
            m_outerLayers[i] = newOut;
            m_isSpanEnough[i] = newSpanOk;

            if (useBuckets && (0u != newSpanOk))
            {
                if (newOut > maxDOutBucket)
                {
                    if (m_daughtersByOuterLayer.size() <= newOut)
                        m_daughtersByOuterLayer.resize(newOut + 1u);
                    for (unsigned int l = maxDOutBucket + 1u; l <= newOut; ++l)
                        m_daughtersByOuterLayer[l].clear();
                    maxDOutBucket = newOut;
                }
                m_daughtersByOuterLayer[newOut].push_back(static_cast<uint32_t>(i));
            }

            if ((bd == maxPlausibleOwner) || (i == maxPlausibleOwner) || ((0u != newSpanOk) && (newOut > secondMaxPlausibleOuter)))
                recomputeMaxPlausible();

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
