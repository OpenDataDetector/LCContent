/**
 *  @file   LCContent/src/LCTopologicalAssociation/LoopingTracksAlgorithm.cc
 * 
 *  @brief  Implementation of the looping tracks algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/LoopingTracksAlgorithm.h"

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
    struct FastLoopingRelation
    {
        const Cluster      *m_pCluster;
        ClusterFitResult    m_fitResult;
        unsigned int        m_outerLayer;
        CartesianVector     m_outerCentroid;
        const CaloHitList  *m_pOuterHits;
        float               m_mipFraction;
        bool                m_isFine;
        bool                m_isDefunct;

        FastLoopingRelation() :
            m_pCluster(nullptr),
            m_outerLayer(0U),
            m_outerCentroid(0.f, 0.f, 0.f),
            m_pOuterHits(nullptr),
            m_mipFraction(0.f),
            m_isFine(false),
            m_isDefunct(true)
        {
        }
    };

    inline void PopulateLoopingRelation(const GeometryManager *const pGeometry, const Cluster *const pCluster,
        const ClusterFitResult &fitResult, FastLoopingRelation &rel)
    {
        const unsigned int outerLayer(pCluster->GetOuterPseudoLayer());
        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        OrderedCaloHitList::const_iterator itOut = ohl.find(outerLayer);

        rel.m_pCluster = pCluster;
        rel.m_fitResult = fitResult;
        rel.m_outerLayer = outerLayer;
        rel.m_outerCentroid = pCluster->GetCentroid(outerLayer);
        rel.m_pOuterHits = (ohl.end() != itOut) ? itOut->second : nullptr;
        rel.m_mipFraction = pCluster->GetMipFraction();
        rel.m_isFine = (pGeometry->GetHitTypeGranularity(pCluster->GetOuterLayerHitType()) <= FINE);
        rel.m_isDefunct = false;
    }

    inline bool GetFitResultsClosestApproachFast(const ClusterFitResult &lhs, const ClusterFitResult &rhs, float &closestApproach)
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

    inline float GetClosestOuterHitsDistFast(const CaloHitList *const pHitsI, const CaloHitList *const pHitsJ)
    {
        if ((nullptr == pHitsI) || (nullptr == pHitsJ))
            throw StatusCodeException(STATUS_CODE_NOT_FOUND);

        float closestDistanceSquared(std::numeric_limits<float>::max());
        bool found(false);

        for (CaloHitList::const_iterator iterI = pHitsI->begin(), iterIEnd = pHitsI->end(); iterI != iterIEnd; ++iterI)
        {
            const CartesianVector &posI((*iterI)->GetPositionVector());

            for (CaloHitList::const_iterator iterJ = pHitsJ->begin(), iterJEnd = pHitsJ->end(); iterJ != iterJEnd; ++iterJ)
            {
                const float distanceSquared((posI - (*iterJ)->GetPositionVector()).GetMagnitudeSquared());
                if (distanceSquared < closestDistanceSquared)
                {
                    closestDistanceSquared = distanceSquared;
                    found = true;
                }
            }
        }

        return (found ? std::sqrt(closestDistanceSquared) : std::numeric_limits<float>::max());
    }
} // anonymous namespace

LoopingTracksAlgorithm::LoopingTracksAlgorithm() :
    m_nLayersToFit(5),
    m_fitChi2Cut(100.f),
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minHitsInCluster(4),
    m_minOccupiedLayersInCluster(2),
    m_maxOuterLayerDifference(6),
    m_maxCentroidDifference(2000.f),
    m_fitDirectionDotProductCutFine(-0.1f),
    m_fitDirectionDotProductCutCoarse(0.f),
    m_closestHitDistanceCutFine(250.f),
    m_closestHitDistanceCutCoarse(500.f),
    m_fitResultsClosestApproachCutFine(50.f),
    m_fitResultsClosestApproachCutCoarse(200.f),
    m_nGoodFeaturesForClusterMerge(2),
    m_goodFeaturesMaxFitDotProduct(-0.5f),
    m_goodFeaturesMaxFitApproach(50.f),
    m_goodFeaturesMaxLayerDifference(4),
    m_goodFeaturesMinMipFraction(0.9f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode LoopingTracksAlgorithm::Run()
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

    // Fit a straight line to the last n occupied pseudo layers in each cluster and store results by value
    std::vector<FastLoopingRelation> relations;
    relations.reserve(clusterVector.size());

    for (ClusterVector::const_iterator iter = clusterVector.begin(), iterEnd = clusterVector.end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;

        if (!ClusterHelper::CanMergeCluster(pandora, pCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
            continue;

        if ((pCluster->GetNCaloHits() < m_minHitsInCluster) || (pCluster->GetOrderedCaloHitList().size() < m_minOccupiedLayersInCluster))
            continue;

        ClusterFitResult clusterFitResult;
        (void) ClusterFitHelper::FitEnd(pCluster, m_nLayersToFit, clusterFitResult);

        if (clusterFitResult.IsFitSuccessful() && (clusterFitResult.GetChi2() < m_fitChi2Cut))
        {
            relations.push_back(FastLoopingRelation());
            PopulateLoopingRelation(pGeometry, pCluster, clusterFitResult, relations.back());
        }
    }

    const std::size_t nRel(relations.size());
    struct LoopingFilter
    {
        unsigned int    outerLayer;
        uint8_t         isDefunct;
    };
    std::vector<LoopingFilter> filters(nRel);
    for (std::size_t k = 0; k < nRel; ++k)
        filters[k] = LoopingFilter{relations[k].m_outerLayer, 0u};

    const float maxCentSlack(m_maxCentroidDifference * 1.0001f + 1e-2f);
    const float maxCentSlackSq(maxCentSlack * maxCentSlack);
    const float eps(std::numeric_limits<float>::epsilon());

    // Loop over cluster combinations, comparing fit results to determine whether clusters should be merged
    for (int i = 0, iEnd = static_cast<int>(nRel); i < iEnd; ++i)
    {
        const std::size_t ui(static_cast<std::size_t>(i));
        if (0u != filters[ui].isDefunct)
            continue;

        const Cluster *const pParentCluster(relations[ui].m_pCluster);
        const ClusterFitResult &parentClusterFitResult(relations[ui].m_fitResult);
        const CartesianVector &parentFitDir(parentClusterFitResult.GetDirection());
        const unsigned int parentOuterLayer(filters[ui].outerLayer);
        const CartesianVector &parentOuterCentroid(relations[ui].m_outerCentroid);
        const bool isParentFineGranularity(relations[ui].m_isFine);
        const float parentMipFraction(relations[ui].m_mipFraction);
        const CaloHitList *const pParentOuterHits(relations[ui].m_pOuterHits);

        int bestIdx(-1);
        float minFitResultsApproach(std::numeric_limits<float>::max());

        for (std::size_t j = ui + 1U; j < nRel; ++j)
        {
            const LoopingFilter &fj(filters[j]);
            if (0u != fj.isDefunct)
                continue;

            const unsigned int daughterOuterLayer(fj.outerLayer);
            const unsigned int outerLayerDifference((parentOuterLayer > daughterOuterLayer) ?
                (parentOuterLayer - daughterOuterLayer) : (daughterOuterLayer - parentOuterLayer));

            if (outerLayerDifference > m_maxOuterLayerDifference)
                continue;

            const FastLoopingRelation &relJ(relations[j]);
            const CartesianVector centroidDifference(parentOuterCentroid - relJ.m_outerCentroid);
            if (centroidDifference.GetMagnitudeSquared() > maxCentSlackSq)
                continue;

            const bool isFineGranularity(isParentFineGranularity && relJ.m_isFine);
            const ClusterFitResult &daughterClusterFitResult(relJ.m_fitResult);

            const float fitDirectionDotProductCut(isFineGranularity ? m_fitDirectionDotProductCutFine : m_fitDirectionDotProductCutCoarse);
            const float fitDirectionDotProduct(parentFitDir.GetDotProduct(daughterClusterFitResult.GetDirection()));

            if (fitDirectionDotProduct > fitDirectionDotProductCut)
                continue;

            if (centroidDifference.GetMagnitude() > m_maxCentroidDifference)
                continue;

            if (std::fabs(centroidDifference.GetDotProduct(daughterClusterFitResult.GetDirection() - parentFitDir)) < eps)
                continue;

            // Evaluate O(1) non-throwing fit approach + good features BEFORE O(H_i * H_j) outer layer hit distance
            const float fitResultsClosestApproachCut(isFineGranularity ? m_fitResultsClosestApproachCutFine : m_fitResultsClosestApproachCutCoarse);
            float fitResultsClosestApproach(std::numeric_limits<float>::max());

            if (!GetFitResultsClosestApproachFast(parentClusterFitResult, daughterClusterFitResult, fitResultsClosestApproach))
                continue;

            if ((fitResultsClosestApproach > fitResultsClosestApproachCut) || (fitResultsClosestApproach > minFitResultsApproach))
                continue;

            unsigned int nGoodFeatures(0U);
            if (isFineGranularity)
            {
                if (fitDirectionDotProduct < m_goodFeaturesMaxFitDotProduct)
                    ++nGoodFeatures;

                if (fitResultsClosestApproach < m_goodFeaturesMaxFitApproach)
                    ++nGoodFeatures;

                if (outerLayerDifference < m_goodFeaturesMaxLayerDifference)
                    ++nGoodFeatures;

                if ((parentMipFraction > m_goodFeaturesMinMipFraction) && (relJ.m_mipFraction > m_goodFeaturesMinMipFraction))
                    ++nGoodFeatures;
            }

            if (isFineGranularity && (nGoodFeatures < m_nGoodFeaturesForClusterMerge))
                continue;

            const float closestHitDistance(GetClosestOuterHitsDistFast(pParentOuterHits, relJ.m_pOuterHits));
            const float closestHitDistanceCut(isFineGranularity ? m_closestHitDistanceCutFine : m_closestHitDistanceCutCoarse);

            if (closestHitDistance > closestHitDistanceCut)
                continue;

            bestIdx = static_cast<int>(j);
            minFitResultsApproach = fitResultsClosestApproach;
        }

        if (bestIdx >= 0)
        {
            FastLoopingRelation &bestRel(relations[static_cast<std::size_t>(bestIdx)]);
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, bestRel.m_pCluster));
            bestRel.m_isDefunct = true;
            filters[static_cast<std::size_t>(bestIdx)].isDefunct = 1u;

            ClusterFitResult clusterFitResult;
            (void) ClusterFitHelper::FitEnd(pParentCluster, m_nLayersToFit, clusterFitResult);

            if (clusterFitResult.IsFitSuccessful() && (clusterFitResult.GetChi2() < m_fitChi2Cut))
            {
                PopulateLoopingRelation(pGeometry, pParentCluster, clusterFitResult, relations[ui]);
                filters[ui].outerLayer = relations[ui].m_outerLayer;
                --i;
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float LoopingTracksAlgorithm::GetClosestDistanceBetweenOuterLayerHits(const Cluster *const pClusterI, const Cluster *const pClusterJ) const
{
    float closestDistanceSquared(std::numeric_limits<float>::max());
    bool found(false);

    const unsigned int outerLayerI(pClusterI->GetOuterPseudoLayer());
    const unsigned int outerLayerJ(pClusterJ->GetOuterPseudoLayer());

    CaloHitList *pCaloHitListI = NULL;
    PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, pClusterI->GetOrderedCaloHitList().GetCaloHitsInPseudoLayer(outerLayerI, pCaloHitListI));

    CaloHitList *pCaloHitListJ = NULL;
    PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, pClusterJ->GetOrderedCaloHitList().GetCaloHitsInPseudoLayer(outerLayerJ, pCaloHitListJ));

    for (CaloHitList::const_iterator iterI = pCaloHitListI->begin(), iterIEnd = pCaloHitListI->end(); iterI != iterIEnd; ++iterI)
    {
        const CartesianVector &posI((*iterI)->GetPositionVector());

        for (CaloHitList::const_iterator iterJ = pCaloHitListJ->begin(), iterJEnd = pCaloHitListJ->end(); iterJ != iterJEnd; ++iterJ)
        {
            const float distanceSquared((posI - (*iterJ)->GetPositionVector()).GetMagnitudeSquared());

            if (distanceSquared < closestDistanceSquared)
            {
                closestDistanceSquared = distanceSquared;
                found = true;
            }
        }
    }

    return (found ? std::sqrt(closestDistanceSquared) : std::numeric_limits<float>::max());
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode LoopingTracksAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersToFit", m_nLayersToFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitChi2Cut", m_fitChi2Cut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitsInCluster", m_minHitsInCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinOccupiedLayersInCluster", m_minOccupiedLayersInCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxOuterLayerDifference", m_maxOuterLayerDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxCentroidDifference", m_maxCentroidDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitDirectionDotProductCutFine", m_fitDirectionDotProductCutFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitDirectionDotProductCutCoarse", m_fitDirectionDotProductCutCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestHitDistanceCutFine", m_closestHitDistanceCutFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestHitDistanceCutCoarse", m_closestHitDistanceCutCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitResultsClosestApproachCutFine", m_fitResultsClosestApproachCutFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitResultsClosestApproachCutCoarse", m_fitResultsClosestApproachCutCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NGoodFeaturesForClusterMerge", m_nGoodFeaturesForClusterMerge));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NGoodFeaturesForClusterMerge", m_nGoodFeaturesForClusterMerge));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "GoodFeaturesMaxFitApproach", m_goodFeaturesMaxFitApproach));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "GoodFeaturesMaxLayerDifference", m_goodFeaturesMaxLayerDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "GoodFeaturesMinMipFraction", m_goodFeaturesMinMipFraction));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
