/**
 *  @file   LCContent/src/LCTopologicalAssociation/BackscatteredTracksAlgorithm.cc
 * 
 *  @brief  Implementation of the backscattered tracks algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/FastClusterGeom.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/BackscatteredTracksAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

using namespace pandora;

namespace lc_content
{

namespace
{
    inline float GetFitDistanceToClosestHitFast(const CartesianVector &fitIntercept, const CartesianVector &fitDirection,
        const FastClusterGeom &pGeom, const unsigned int startLayer, const unsigned int endLayer)
    {
        if (startLayer > endLayer)
            throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

        const std::size_t nL(pGeom.m_layers.size());
        if (0U == nL)
            return std::numeric_limits<float>::max();

        const FastLayerSpan *const layers(&pGeom.m_layers[0]);
        std::size_t lo(0U), hi(nL);
        while (lo < hi)
        {
            const std::size_t mid(lo + ((hi - lo) >> 1U));
            if (layers[mid].m_pseudoLayer < startLayer)
                lo = mid + 1U;
            else
                hi = mid;
        }

        if ((lo >= nL) || (layers[lo].m_pseudoLayer > endLayer))
            return std::numeric_limits<float>::max();

        const float *const lx(&pGeom.m_lx[0]);
        const float *const ly(&pGeom.m_ly[0]);
        const float *const lz(&pGeom.m_lz[0]);

        bool distanceFound(false);
        float minDistanceSquared(std::numeric_limits<float>::max());

        for (std::size_t idx = lo; (idx < nL) && (layers[idx].m_pseudoLayer <= endLayer); ++idx)
        {
            const unsigned int endHit(layers[idx].m_start + layers[idx].m_count);
            for (unsigned int h = layers[idx].m_start; h < endHit; ++h)
            {
                const CartesianVector interceptDifference(CartesianVector(lx[h], ly[h], lz[h]) - fitIntercept);
                const float distanceSquared(interceptDifference.GetCrossProduct(fitDirection).GetMagnitudeSquared());

                if (distanceSquared < minDistanceSquared)
                {
                    minDistanceSquared = distanceSquared;
                    distanceFound = true;
                }
            }
        }

        return distanceFound ? std::sqrt(minDistanceSquared) : std::numeric_limits<float>::max();
    }
} // anonymous namespace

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

    std::vector<FastClusterGeom> geoms(nClusters);
    std::vector<uint8_t> hasGeom(nClusters, 0u);
    std::vector<std::pair<CartesianVector, float> > spheres(nClusters, std::make_pair(CartesianVector(0.f, 0.f, 0.f), 0.f));
    std::vector<uint8_t> hasSphere(nClusters, 0u);

    struct ParentState
    {
        unsigned int    inner;
        unsigned int    outer;
        uint8_t         active;
    };
    std::vector<ParentState> pStates(nClusters);

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(clusterVector[k]);
        pStates[k] = ParentState{pClu->GetInnerPseudoLayer(), pClu->GetOuterPseudoLayer(), 1u};
    }

    auto ensureSphere = [&](const size_t idx) -> const std::pair<CartesianVector, float> &
    {
        if (!hasSphere[idx])
        {
            float radius(0.f);
            const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(clusterVector[idx], radius));
            spheres[idx] = std::make_pair(centre, radius);
            hasSphere[idx] = 1u;
        }
        return spheres[idx];
    };

    auto ensureGeom = [&](const size_t idx) -> const FastClusterGeom &
    {
        if (!hasGeom[idx])
        {
            geoms[idx].Build(clusterVector[idx], false);
            hasGeom[idx] = 1u;
            spheres[idx] = std::make_pair(geoms[idx].m_sphereCentre, geoms[idx].m_sphereRadius);
            hasSphere[idx] = 1u;
        }
        return geoms[idx];
    };

    for (size_t i = 0; i < nClusters; ++i)
    {
        if (0u == pStates[i].active)
            continue;

        const Cluster *const pDaughterCluster(clusterVector[i]);

        if (pDaughterCluster->GetNCaloHits() < m_minCaloHitsPerCluster)
            continue;

        if (!pDaughterCluster->GetFitToAllHitsResult().IsFitSuccessful() || (pDaughterCluster->GetFitToAllHitsResult().GetRms() > m_fitToAllHitsRmsCut))
            continue;

        const unsigned int daughterInnerLayer(pStates[i].inner);
        const unsigned int daughterOuterLayer(pStates[i].outer);
        const unsigned int daughterOuterFitLayer((daughterOuterLayer > m_nOuterFitExclusionLayers) ? daughterOuterLayer - m_nOuterFitExclusionLayers : 0u);

        ClusterFitResult daughterClusterFitResult;
        if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitLayers(pDaughterCluster, daughterInnerLayer, daughterOuterFitLayer, daughterClusterFitResult))
            continue;

        const CartesianVector &fitIntercept(daughterClusterFitResult.GetIntercept());
        const CartesianVector &fitDirection(daughterClusterFitResult.GetDirection());

        int bestParentIdx(-1);
        float bestParentClusterEnergy(0.f);
        float minFitDistanceToClosestHit(m_maxFitDistanceToClosestHit);

        const unsigned int fitProjectionInnerLayer((daughterOuterLayer > m_nFitProjectionLayers) ? daughterOuterLayer - m_nFitProjectionLayers : 0u);
        const unsigned int fitProjectionOuterLayer(daughterOuterLayer + m_nFitProjectionLayers);

        for (size_t j = 0; j < nClusters; ++j)
        {
            const ParentState &ps(pStates[j]);
            if ((0u == ps.active) || (i == j))
                continue;

            if ((ps.outer <= daughterOuterLayer) || (ps.inner >= daughterOuterLayer))
                continue;

            const std::pair<CartesianVector, float> &parentSphere(ensureSphere(j));

            // Cylinder prune around daughter fit line BEFORE allocating FastClusterGeom
            const float maxCylDist(minFitDistanceToClosestHit + parentSphere.second * 1.0001f + 1e-2f);
            if ((parentSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                continue;

            const FastClusterGeom &parentGeom(ensureGeom(j));

            // Fast contiguous 5-layer fit-to-hit check BEFORE expensive O(L_P * L_common) centroid scan
            const float fitDistanceToClosestHit(GetFitDistanceToClosestHitFast(fitIntercept, fitDirection, parentGeom,
                fitProjectionInnerLayer, fitProjectionOuterLayer));

            if (fitDistanceToClosestHit > minFitDistanceToClosestHit)
                continue;

            const Cluster *const pParentCluster(clusterVector[j]);
            const float parentClusterEnergy(pParentCluster->GetHadronicEnergy());
            if ((fitDistanceToClosestHit == minFitDistanceToClosestHit) && !(parentClusterEnergy > bestParentClusterEnergy))
                continue;

            const std::pair<CartesianVector, float> &daughterSphere(ensureSphere(i));

            // Squared bounding-sphere prune for centroid distance
            const float maxCentDist(m_maxCentroidDistance + daughterSphere.second + parentSphere.second + 1e-2f);
            if (daughterSphere.first.GetDistanceSquared(parentSphere.first) > (maxCentDist * maxCentDist))
                continue;

            float centroidDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != ClusterHelper::GetDistanceToClosestCentroid(pParentCluster, pDaughterCluster, centroidDistance))
                continue;

            if (centroidDistance > m_maxCentroidDistance)
                continue;

            minFitDistanceToClosestHit = fitDistanceToClosestHit;
            bestParentIdx = static_cast<int>(j);
            bestParentClusterEnergy = parentClusterEnergy;
        }

        if (bestParentIdx >= 0)
        {
            const Cluster *const pBestParentCluster(clusterVector[bestParentIdx]);
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            clusterVector[i] = NULL;
            pStates[i].active = 0u;

            hasGeom[bestParentIdx] = 0u;
            hasSphere[bestParentIdx] = 0u;
            const uint8_t canStillMerge(ClusterHelper::CanMergeCluster(this->GetPandora(), pBestParentCluster,
                m_canMergeMinMipFraction, m_canMergeMaxRms) ? 1u : 0u);
            pStates[bestParentIdx] = ParentState{
                pBestParentCluster->GetInnerPseudoLayer(),
                pBestParentCluster->GetOuterPseudoLayer(),
                canStillMerge};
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
