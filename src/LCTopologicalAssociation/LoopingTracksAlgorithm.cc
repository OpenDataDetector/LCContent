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
    template <typename RelType>
    inline void PopulateLoopingRelation(const GeometryManager *const pGeometry, const Cluster *const pCluster,
        const ClusterFitResult &fitResult, RelType &rel)
    {
        const unsigned int outerLayer(pCluster->GetOuterPseudoLayer());
        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        OrderedCaloHitList::const_iterator itOut = ohl.find(outerLayer);

        rel.m_pCluster = pCluster;
        rel.m_fitResult = fitResult;
        rel.m_outerLayer = outerLayer;
        rel.m_outerCentroid = pCluster->GetCentroid(outerLayer);
        rel.m_pOuterHits = (ohl.end() != itOut) ? itOut->second : nullptr;
        float maxOuterRadSq(0.f);
        if ((nullptr != rel.m_pOuterHits) && (rel.m_pOuterHits->size() > 1u))
        {
            for (CaloHitList::const_iterator hIt = rel.m_pOuterHits->begin(), hItEnd = rel.m_pOuterHits->end(); hIt != hItEnd; ++hIt)
            {
                const float d2(rel.m_outerCentroid.GetDistanceSquared((*hIt)->GetPositionVector()));
                if (d2 > maxOuterRadSq)
                    maxOuterRadSq = d2;
            }
        }
        rel.m_outerRadius = (nullptr == rel.m_pOuterHits) ? 1.e6f : ((maxOuterRadSq > 0.f) ? std::sqrt(maxOuterRadSq) : 0.f);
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

    m_clusterVector.clear();
    if (m_clusterVector.capacity() < pClusterList->size())
        m_clusterVector.reserve(pClusterList->size());

    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster(*iter);
        const unsigned int nHits(pCluster->GetNCaloHits());
        if (0u == nHits)
            continue;
        if ((nHits < m_minHitsInCluster) || (pCluster->GetOrderedCaloHitList().size() < m_minOccupiedLayersInCluster))
        {
            (void) pCluster->PassPhotonId(this->GetPandora()); // as CanMergeCluster in the reference: fills the photon-id cache
            continue;
        }
        m_clusterVector.push_back(pCluster);
    }

    if (m_clusterVector.size() < 2u)
    {
        if (1u == m_clusterVector.size())
            (void) m_clusterVector[0]->PassPhotonId(this->GetPandora()); // as CanMergeCluster in the reference: fills the photon-id cache
        return STATUS_CODE_SUCCESS;
    }

    std::sort(m_clusterVector.begin(), m_clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const Pandora &pandora(this->GetPandora());
    const GeometryManager *const pGeometry(PandoraContentApi::GetGeometry(*this));

    m_relations.clear();
    if (m_relations.capacity() < m_clusterVector.size())
        m_relations.reserve(m_clusterVector.size());

    unsigned int maxOuterLayer(0u);
    for (ClusterVector::const_iterator iter = m_clusterVector.begin(), iterEnd = m_clusterVector.end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;

        if (!ClusterHelper::CanMergeCluster(pandora, pCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
            continue;

        ClusterFitResult clusterFitResult;
        (void) ClusterFitHelper::FitEnd(pCluster, m_nLayersToFit, clusterFitResult);

        if (clusterFitResult.IsFitSuccessful() && (clusterFitResult.GetChi2() < m_fitChi2Cut))
        {
            m_relations.push_back(FastLoopingRelation());
            PopulateLoopingRelation(pGeometry, pCluster, clusterFitResult, m_relations.back());
            if (m_relations.back().m_outerLayer > maxOuterLayer)
                maxOuterLayer = m_relations.back().m_outerLayer;
        }
    }

    const std::size_t nRel(m_relations.size());
    if (nRel < 2u)
        return STATUS_CODE_SUCCESS;

    m_filters.resize(nRel);
    for (std::size_t k = 0; k < nRel; ++k)
        m_filters[k] = LoopingFilter{m_relations[k].m_outerLayer, 0u};

    const bool useBuckets(nRel >= 48u);
    if (useBuckets)
    {
        if (m_outerLayerBuckets.size() <= maxOuterLayer)
            m_outerLayerBuckets.resize(maxOuterLayer + 1u);
        for (unsigned int l = 0u; l <= maxOuterLayer; ++l)
            m_outerLayerBuckets[l].clear();

        for (uint32_t j = 0u; j < static_cast<uint32_t>(nRel); ++j)
        {
            const FastLoopingRelation &rj(m_relations[j]);
            const CartesianVector &oc(rj.m_outerCentroid);
            const CartesianVector &fd(rj.m_fitResult.GetDirection());
            const LoopBucketItem item = {
                j | (rj.m_isFine ? 0x80000000u : 0u),
                oc.GetX(), oc.GetY(), oc.GetZ(),
                rj.m_outerRadius,
                fd.GetX(), fd.GetY(), fd.GetZ()
            };
            m_outerLayerBuckets[rj.m_outerLayer].push_back(item);
        }
    }

    const float maxCentSlack(m_maxCentroidDifference * 1.0001f + 1e-2f);
    const float maxCentSlackSq(maxCentSlack * maxCentSlack);
    const float eps(std::numeric_limits<float>::epsilon());

    for (int i = 0, iEnd = static_cast<int>(nRel); i < iEnd; ++i)
    {
        const std::size_t ui(static_cast<std::size_t>(i));
        if (0u != m_filters[ui].isDefunct)
            continue;

        const Cluster *const pParentCluster(m_relations[ui].m_pCluster);
        const ClusterFitResult &parentClusterFitResult(m_relations[ui].m_fitResult);
        const CartesianVector &parentFitDir(parentClusterFitResult.GetDirection());
        const unsigned int parentOuterLayer(m_filters[ui].outerLayer);
        const CartesianVector &parentOuterCentroid(m_relations[ui].m_outerCentroid);
        const bool isParentFineGranularity(m_relations[ui].m_isFine);
        const float parentMipFraction(m_relations[ui].m_mipFraction);
        const CaloHitList *const pParentOuterHits(m_relations[ui].m_pOuterHits);
        const float parentOuterRadius((nullptr != pParentOuterHits) ? m_relations[ui].m_outerRadius : 1.e6f);

        int bestIdx(-1);
        float minFitResultsApproach(std::numeric_limits<float>::max());

        auto evalDaughter = [&](const std::size_t j)
        {
            const LoopingFilter &fj(m_filters[j]);
            if (0u != fj.isDefunct)
                return;

            const unsigned int daughterOuterLayer(fj.outerLayer);
            const unsigned int outerLayerDifference((parentOuterLayer > daughterOuterLayer) ?
                (parentOuterLayer - daughterOuterLayer) : (daughterOuterLayer - parentOuterLayer));

            if (outerLayerDifference > m_maxOuterLayerDifference)
                return;

            const FastLoopingRelation &relJ(m_relations[j]);
            const bool isFineGranularity(isParentFineGranularity && relJ.m_isFine);
            const ClusterFitResult &daughterClusterFitResult(relJ.m_fitResult);

            const float fitDirectionDotProductCut(isFineGranularity ? m_fitDirectionDotProductCutFine : m_fitDirectionDotProductCutCoarse);
            const float fitDirectionDotProduct(parentFitDir.GetDotProduct(daughterClusterFitResult.GetDirection()));

            if (fitDirectionDotProduct > fitDirectionDotProductCut)
                return;

            const float closestHitDistanceCut(isFineGranularity ? m_closestHitDistanceCutFine : m_closestHitDistanceCutCoarse);
            const float tightBound(std::min(maxCentSlack, (closestHitDistanceCut + parentOuterRadius + relJ.m_outerRadius) * 1.0002f + 5.e-2f));
            const CartesianVector centroidDifference(parentOuterCentroid - relJ.m_outerCentroid);
            if (centroidDifference.GetMagnitudeSquared() > (tightBound * tightBound))
                return;

            if (centroidDifference.GetMagnitude() > m_maxCentroidDifference)
                return;

            if (std::fabs(centroidDifference.GetDotProduct(daughterClusterFitResult.GetDirection() - parentFitDir)) < eps)
                return;

            const float fitResultsClosestApproachCut(isFineGranularity ? m_fitResultsClosestApproachCutFine : m_fitResultsClosestApproachCutCoarse);
            float fitResultsClosestApproach(std::numeric_limits<float>::max());

            if (!GetFitResultsClosestApproachFast(parentClusterFitResult, daughterClusterFitResult, fitResultsClosestApproach))
                return;

            if ((fitResultsClosestApproach > fitResultsClosestApproachCut) || (fitResultsClosestApproach > minFitResultsApproach))
                return;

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
                return;

            const float closestHitDistance(GetClosestOuterHitsDistFast(pParentOuterHits, relJ.m_pOuterHits));

            if (closestHitDistance > closestHitDistanceCut)
                return;

            bestIdx = static_cast<int>(j);
            minFitResultsApproach = fitResultsClosestApproach;
        };

        if (useBuckets)
        {
            const unsigned int loL((parentOuterLayer > m_maxOuterLayerDifference) ? (parentOuterLayer - m_maxOuterLayerDifference) : 0u);
            const unsigned int hiL(std::min(parentOuterLayer + m_maxOuterLayerDifference, maxOuterLayer));
            const uint32_t ui32(static_cast<uint32_t>(ui));
            const float pox(parentOuterCentroid.GetX()), poy(parentOuterCentroid.GetY()), poz(parentOuterCentroid.GetZ());
            const float pdx(parentFitDir.GetX()), pdy(parentFitDir.GetY()), pdz(parentFitDir.GetZ());
            m_candJ.clear();

            for (unsigned int l = loL; l <= hiL; ++l)
            {
                const std::vector<LoopBucketItem> &bucket(m_outerLayerBuckets[l]);
                std::vector<LoopBucketItem>::const_iterator it = std::upper_bound(bucket.begin(), bucket.end(), ui32,
                    [](const uint32_t val, const LoopBucketItem &item) { return val < (item.jAndFine & 0x7FFFFFFFu); });

                for (std::vector<LoopBucketItem>::const_iterator itEnd = bucket.end(); it != itEnd; ++it)
                {
                    const uint32_t j(it->jAndFine & 0x7FFFFFFFu);
                    if ((0u != m_filters[j].isDefunct) || (m_filters[j].outerLayer != l))
                        continue;

                    const bool bothFine(isParentFineGranularity && (0u != (it->jAndFine >> 31u)));
                    const float dotCut(bothFine ? m_fitDirectionDotProductCutFine : m_fitDirectionDotProductCutCoarse);
                    const float dot((pdx * it->dx) + (pdy * it->dy) + (pdz * it->dz));
                    if (dot > dotCut)
                        continue;

                    const float hitCut(bothFine ? m_closestHitDistanceCutFine : m_closestHitDistanceCutCoarse);
                    const float bound(std::min(maxCentSlack, (hitCut + parentOuterRadius + it->outerRad) * 1.0002f + 5.e-2f));
                    const float cdx(pox - it->ox), cdy(poy - it->oy), cdz(poz - it->oz);
                    if (((cdx * cdx) + (cdy * cdy) + (cdz * cdz)) <= (bound * bound))
                        m_candJ.push_back(j);
                }
            }

            if (m_candJ.size() > 1u)
                std::sort(m_candJ.begin(), m_candJ.end());

            for (size_t ci = 0, ciEnd = m_candJ.size(); ci < ciEnd; ++ci)
                evalDaughter(static_cast<std::size_t>(m_candJ[ci]));
        }
        else
        {
            for (std::size_t j = ui + 1U; j < nRel; ++j)
                evalDaughter(j);
        }

        if (bestIdx >= 0)
        {
            FastLoopingRelation &bestRel(m_relations[static_cast<std::size_t>(bestIdx)]);
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, bestRel.m_pCluster));
            bestRel.m_isDefunct = true;
            m_filters[static_cast<std::size_t>(bestIdx)].isDefunct = 1u;

            ClusterFitResult clusterFitResult;
            (void) ClusterFitHelper::FitEnd(pParentCluster, m_nLayersToFit, clusterFitResult);

            if (clusterFitResult.IsFitSuccessful() && (clusterFitResult.GetChi2() < m_fitChi2Cut))
            {
                PopulateLoopingRelation(pGeometry, pParentCluster, clusterFitResult, m_relations[ui]);
                const unsigned int newOut(m_relations[ui].m_outerLayer);
                m_filters[ui].outerLayer = newOut;
                if (useBuckets && (newOut > maxOuterLayer))
                {
                    if (m_outerLayerBuckets.size() <= newOut)
                        m_outerLayerBuckets.resize(newOut + 1u);
                    for (unsigned int l = maxOuterLayer + 1u; l <= newOut; ++l)
                        m_outerLayerBuckets[l].clear();
                    maxOuterLayer = newOut;
                }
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
