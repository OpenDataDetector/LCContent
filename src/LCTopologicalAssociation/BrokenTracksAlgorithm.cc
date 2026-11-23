/**
 *  @file   LCContent/src/LCTopologicalAssociation/BrokenTracksAlgorithm.cc
 * 
 *  @brief  Implementation of the broken tracks algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/BrokenTracksAlgorithm.h"

#include <algorithm>
#include <cmath>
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
    struct FastBrokenRelation
    {
        const Cluster      *m_pCluster;
        ClusterFitResult    m_startFitResult;
        ClusterFitResult    m_endFitResult;
        unsigned int        m_innerLayer;
        unsigned int        m_outerLayer;
        CartesianVector     m_innerCentroid;
        CartesianVector     m_outerCentroid;
        bool                m_isInnerFine;
        bool                m_isDefunct;
    };

    inline bool GetFitResultsClosestApproachBrokenFast(const ClusterFitResult &lhs, const ClusterFitResult &rhs, float &closestApproach)
    {
        if (!lhs.IsFitSuccessful() || !rhs.IsFitSuccessful())
            return false;

        const CartesianVector interceptDifference(lhs.GetIntercept() - rhs.GetIntercept());
        const CartesianVector crossProd(lhs.GetDirection().GetCrossProduct(rhs.GetDirection()));
        const float crossMag(crossProd.GetMagnitude());

        if (std::fabs(crossMag) >= std::numeric_limits<float>::epsilon())
        {
            const CartesianVector directionNormal(crossProd.GetX() / crossMag, crossProd.GetY() / crossMag, crossProd.GetZ() / crossMag);
            closestApproach = std::fabs(directionNormal.GetDotProduct(interceptDifference));
        }
        else
        {
            closestApproach = interceptDifference.GetMagnitude();
        }

        return true;
    }
} // anonymous namespace

BrokenTracksAlgorithm::BrokenTracksAlgorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_minHitsInCluster(4),
    m_minOccupiedLayersForStartFit(4),
    m_minOccupiedLayersForEndFit(2),
    m_nStartLayersToFit(5),
    m_nEndLayersToFit(8),
    m_maxFitRms(35.f),
    m_fitDirectionDotProductCut(0.5f),
    m_trackMergeCutFine(45.f),
    m_trackMergeCutCoarse(45.f),
    m_trackMergePerpCutFine(50.f),
    m_trackMergePerpCutCoarse(75.f),
    m_maxLayerDifference(10),
    m_maxCentroidDifference(2000.f),
    m_shouldPerformGapCheck(true),
    m_maxChi2ForGapCheck(2.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode BrokenTracksAlgorithm::Run()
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

    ClusterVector clusterVector(pClusterList->begin(), pClusterList->end());
    std::sort(clusterVector.begin(), clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const Pandora &pandora(this->GetPandora());
    const GeometryManager *const pGeometry(PandoraContentApi::GetGeometry(*this));

    // Fit a straight line to start and end of all clusters in the current list
    std::vector<FastBrokenRelation> relations;
    relations.reserve(clusterVector.size());
    const unsigned int minRequiredOccupiedLayers(std::max(m_minOccupiedLayersForStartFit, m_minOccupiedLayersForEndFit));

    for (ClusterVector::const_iterator iter = clusterVector.begin(), iterEnd = clusterVector.end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;

        if (!ClusterHelper::CanMergeCluster(pandora, pCluster, m_canMergeMinMipFraction, m_maxFitRms))
            continue;

        if (pCluster->GetNCaloHits() < m_minHitsInCluster)
            continue;

        const unsigned int nOccupiedLayers(pCluster->GetOrderedCaloHitList().size());
        if (nOccupiedLayers < minRequiredOccupiedLayers)
            continue;

        ClusterFitResult startFitResult;
        (void) ClusterFitHelper::FitStart(pCluster, m_nStartLayersToFit, startFitResult);
        if (!startFitResult.IsFitSuccessful() || !(startFitResult.GetRms() < m_maxFitRms))
            continue;

        ClusterFitResult endFitResult;
        (void) ClusterFitHelper::FitEnd(pCluster, m_nEndLayersToFit, endFitResult);
        if (!endFitResult.IsFitSuccessful() || !(endFitResult.GetRms() < m_maxFitRms))
            continue;

        const unsigned int innerLayer(pCluster->GetInnerPseudoLayer());
        const unsigned int outerLayer(pCluster->GetOuterPseudoLayer());

        FastBrokenRelation rel{
            pCluster,
            startFitResult,
            endFitResult,
            innerLayer,
            outerLayer,
            pCluster->GetCentroid(innerLayer),
            pCluster->GetCentroid(outerLayer),
            (pGeometry->GetHitTypeGranularity(pCluster->GetInnerLayerHitType()) <= FINE),
            false
        };
        relations.push_back(rel);
    }

    const std::size_t nRel(relations.size());

    // Loop over cluster combinations, comparing fit results to determine whether clusters should be merged
    for (int i = 0, iEnd = static_cast<int>(nRel); i < iEnd; ++i)
    {
        const std::size_t ui(static_cast<std::size_t>(i));
        if (relations[ui].m_isDefunct)
            continue;

        const Cluster *const pParentCluster(relations[ui].m_pCluster);
        const ClusterFitResult &parentClusterFitResult(relations[ui].m_endFitResult);
        const unsigned int parentOuterLayer(relations[ui].m_outerLayer);
        const CartesianVector &parentOuterCentroid(relations[ui].m_outerCentroid);

        int bestIdx(-1);
        float minDistanceProduct(std::numeric_limits<float>::max());

        const std::size_t jStart = static_cast<std::size_t>(std::upper_bound(
            relations.begin() + static_cast<std::ptrdiff_t>(ui + 1U),
            relations.end(),
            parentOuterLayer,
            [](const unsigned int layerCut, const FastBrokenRelation &rel)
            {
                return (layerCut < rel.m_innerLayer);
            }) - relations.begin());

        for (std::size_t j = jStart; j < nRel; ++j)
        {
            const FastBrokenRelation &relJ(relations[j]);
            if (relJ.m_isDefunct)
                continue;

            const Cluster *const pDaughterCluster(relJ.m_pCluster);
            if (pParentCluster == pDaughterCluster)
                continue;

            const unsigned int daughterInnerLayer(relJ.m_innerLayer);
            if (daughterInnerLayer <= parentOuterLayer)
                continue;

            const ClusterFitResult &daughterClusterFitResult(relJ.m_startFitResult);
            const float fitDirectionDotProduct(parentClusterFitResult.GetDirection().GetDotProduct(daughterClusterFitResult.GetDirection()));

            if (fitDirectionDotProduct < m_fitDirectionDotProductCut)
                continue;

            float fitResultsClosestApproach(std::numeric_limits<float>::max());
            if (!GetFitResultsClosestApproachBrokenFast(parentClusterFitResult, daughterClusterFitResult, fitResultsClosestApproach))
                continue;

            const bool isDaughterFineGranularity(relJ.m_isInnerFine);
            const float trackMergeCut(isDaughterFineGranularity ? m_trackMergeCutFine : m_trackMergeCutCoarse);

            if (fitResultsClosestApproach > trackMergeCut)
                continue;

            const CartesianVector &daughterInnerCentroid(relJ.m_innerCentroid);
            const CartesianVector centroidDifference(daughterInnerCentroid - parentOuterCentroid);
            const float trackMergePerpCut(isDaughterFineGranularity ? m_trackMergePerpCutFine : m_trackMergePerpCutCoarse);

            const CartesianVector parentCrossProduct(parentClusterFitResult.GetDirection().GetCrossProduct(centroidDifference));
            const float parentPerpendicularDistance(parentCrossProduct.GetMagnitude());

            const CartesianVector daughterCrossProduct(daughterClusterFitResult.GetDirection().GetCrossProduct(centroidDifference));
            const float daughterPerpendicularDistance(daughterCrossProduct.GetMagnitude());

            if ((parentPerpendicularDistance > trackMergePerpCut) && (daughterPerpendicularDistance > trackMergePerpCut))
                continue;

            const float centroidSeparation(centroidDifference.GetMagnitude());
            if ((daughterInnerLayer - parentOuterLayer > m_maxLayerDifference) || (centroidSeparation > m_maxCentroidDifference))
            {
                if (!m_shouldPerformGapCheck)
                    continue;

                if (parentClusterFitResult.GetChi2() > m_maxChi2ForGapCheck || daughterClusterFitResult.GetChi2() > m_maxChi2ForGapCheck)
                    continue;

                if (!ClusterHelper::DoesFitCrossGapRegion(pandora, parentClusterFitResult, parentOuterCentroid, centroidSeparation) &&
                    !ClusterHelper::DoesFitCrossGapRegion(pandora, daughterClusterFitResult, daughterInnerCentroid, -centroidSeparation))
                {
                    continue;
                }
            }

            const float distanceProduct(parentPerpendicularDistance * daughterPerpendicularDistance);

            if (distanceProduct < minDistanceProduct)
            {
                bestIdx = static_cast<int>(j);
                minDistanceProduct = distanceProduct;
            }
        }

        if (bestIdx >= 0)
        {
            FastBrokenRelation &bestRel(relations[static_cast<std::size_t>(bestIdx)]);
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, bestRel.m_pCluster));
            bestRel.m_isDefunct = true;

            ClusterFitResult endFitResult;
            (void) ClusterFitHelper::FitEnd(pParentCluster, m_nEndLayersToFit, endFitResult);

            if (endFitResult.IsFitSuccessful() && (endFitResult.GetRms() < m_maxFitRms))
            {
                relations[ui].m_endFitResult = endFitResult;
                relations[ui].m_outerLayer = pParentCluster->GetOuterPseudoLayer();
                relations[ui].m_outerCentroid = pParentCluster->GetCentroid(relations[ui].m_outerLayer);
                --i;
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode BrokenTracksAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitsInCluster", m_minHitsInCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinOccupiedLayersForStartFit", m_minOccupiedLayersForStartFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinOccupiedLayersForEndFit", m_minOccupiedLayersForEndFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NStartLayersToFit", m_nStartLayersToFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NEndLayersToFit", m_nEndLayersToFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitRms", m_maxFitRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitDirectionDotProductCut", m_fitDirectionDotProductCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TrackMergeCutFine", m_trackMergeCutFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TrackMergeCutCoarse", m_trackMergeCutCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TrackMergePerpCutFine", m_trackMergePerpCutFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TrackMergePerpCutCoarse", m_trackMergePerpCutCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayerDifference", m_maxLayerDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxCentroidDifference", m_maxCentroidDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldPerformGapCheck", m_shouldPerformGapCheck));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxChi2ForGapCheck", m_maxChi2ForGapCheck));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
