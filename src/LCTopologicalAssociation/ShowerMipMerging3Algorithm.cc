/**
 *  @file   LCContent/src/LCTopologicalAssociation/ShowerMipMerging3Algorithm.cc
 * 
 *  @brief  Implementation of the shower mip merging 3 algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/ShowerMipMerging3Algorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

using namespace pandora;

namespace lc_content
{

namespace
{
    // Exact equivalent to !(ClusterHelper::GetDistanceToClosestHit(pClusterI, pClusterJ) > maxApproach),
    // exiting on the very first witness hit pair within maxApproach (testing inner-vs-outer layers first).
    inline bool HasHitPairWithinApproach(const Cluster *const pDaughter, const Cluster *const pParent, const float maxApproach)
    {
        const OrderedCaloHitList &ohlD(pDaughter->GetOrderedCaloHitList());
        const OrderedCaloHitList &ohlP(pParent->GetOrderedCaloHitList());
        if (ohlD.empty() || ohlP.empty())
            return !(std::numeric_limits<float>::max() > maxApproach);

        const float slack(maxApproach * 1.0001f + 1.e-2f);
        const float slackSq(slack * slack);

        // Quick witness check: daughter inner layer vs parent outer layer (almost always hits immediately!)
        const CaloHitList &dFirst(*ohlD.begin()->second);
        const CaloHitList &pLast(*ohlP.rbegin()->second);
        for (CaloHitList::const_iterator itD = dFirst.begin(), itDEnd = dFirst.end(); itD != itDEnd; ++itD)
        {
            const CartesianVector &posD((*itD)->GetPositionVector());
            for (CaloHitList::const_iterator itP = pLast.begin(), itPEnd = pLast.end(); itP != itPEnd; ++itP)
            {
                const float d2(posD.GetDistanceSquared((*itP)->GetPositionVector()));
                if ((d2 <= slackSq) && !(std::sqrt(d2) > maxApproach))
                    return true;
            }
        }

        // Full scan over remaining pairs if witness was not in inner/outer boundary layers
        for (OrderedCaloHitList::const_iterator iterI = ohlD.begin(), iterIEnd = ohlD.end(); iterI != iterIEnd; ++iterI)
        {
            const bool isFirstD(iterI == ohlD.begin());
            for (CaloHitList::const_iterator hitIterI = iterI->second->begin(), hitIterIEnd = iterI->second->end(); hitIterI != hitIterIEnd; ++hitIterI)
            {
                const CartesianVector &posI((*hitIterI)->GetPositionVector());
                for (OrderedCaloHitList::const_reverse_iterator iterJ = ohlP.rbegin(), iterJEnd = ohlP.rend(); iterJ != iterJEnd; ++iterJ)
                {
                    if (isFirstD && (iterJ == ohlP.rbegin()))
                        continue;

                    for (CaloHitList::const_iterator hitIterJ = iterJ->second->begin(), hitIterJEnd = iterJ->second->end(); hitIterJ != hitIterJEnd; ++hitIterJ)
                    {
                        const float d2(posI.GetDistanceSquared((*hitIterJ)->GetPositionVector()));
                        if ((d2 <= slackSq) && !(std::sqrt(d2) > maxApproach))
                            return true;
                    }
                }
            }
        }

        return false;
    }
} // namespace

ShowerMipMerging3Algorithm::ShowerMipMerging3Algorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minCaloHitsInDaughter(6),
    m_minOccupiedLayersInDaughter(4),
    m_minCaloHitsInParent(3),
    m_nPointsToFit(10),
    m_maxFitChi2(10.f),
    m_nFitProjectionLayers(4),
    m_maxFitDistanceToClosestHit(30.f),
    m_maxClusterApproach(250.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging3Algorithm::Run()
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    if (pClusterList->size() < 2u)
    {
        // The reference still calls CanMergeCluster (which fills the Cluster photon-id cache) for a lone daughter candidate
        for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
        {
            if (((*iter)->GetNCaloHits() >= m_minCaloHitsInDaughter) && ((*iter)->GetOrderedCaloHitList().size() >= m_minOccupiedLayersInDaughter))
                (void) ClusterHelper::CanMergeCluster(this->GetPandora(), *iter, m_canMergeMinMipFraction, m_canMergeMaxRms);
        }
        return STATUS_CODE_SUCCESS;
    }

    m_clusterVector.assign(pClusterList->begin(), pClusterList->end());
    std::sort(m_clusterVector.begin(), m_clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const size_t nClusters(m_clusterVector.size());
    if (m_spheres.size() < nClusters)
        m_spheres.resize(nClusters, std::make_pair(CartesianVector(0.f, 0.f, 0.f), 0.f));
    m_sphereValid.assign(nClusters, 0u);
    m_innerLayers.assign(nClusters, 0u);
    m_outerLayers.assign(nClusters, 0u);
    m_nHitsVec.resize(nClusters);

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(m_clusterVector[k]);
        m_nHitsVec[k] = pClu->GetNCaloHits();
        if (m_nHitsVec[k] > 0u)
        {
            m_innerLayers[k] = pClu->GetInnerPseudoLayer();
            m_outerLayers[k] = pClu->GetOuterPseudoLayer();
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

    for (size_t i = 0; i < nClusters; ++i)
    {
        const Cluster *const pDaughterCluster(m_clusterVector[i]);

        if ((NULL == pDaughterCluster) || (m_nHitsVec[i] < m_minCaloHitsInDaughter))
            continue;

        if (pDaughterCluster->GetOrderedCaloHitList().size() < m_minOccupiedLayersInDaughter)
            continue;

        if (!ClusterHelper::CanMergeCluster(this->GetPandora(), pDaughterCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
            continue;

        ClusterFitResult daughterClusterFitResult;
        if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitStart(pDaughterCluster, m_nPointsToFit, daughterClusterFitResult))
            continue;

        if (daughterClusterFitResult.GetChi2() > m_maxFitChi2)
            continue;

        const CartesianVector &fitIntercept(daughterClusterFitResult.GetIntercept());
        const CartesianVector &fitDirection(daughterClusterFitResult.GetDirection());
        const unsigned int daughterInnerLayer(m_innerLayers[i]);

        int bestParentIdx(-1);
        float bestParentClusterEnergy(0.f);
        float minFitDistanceToClosestHit(m_maxFitDistanceToClosestHit);

        for (size_t j = 0; j < nClusters; ++j)
        {
            const Cluster *const pParentCluster(m_clusterVector[j]);

            if ((NULL == pParentCluster) || (i == j) || (m_nHitsVec[j] < m_minCaloHitsInParent))
                continue;

            const unsigned int parentOuterLayer(m_outerLayers[j]);
            if (daughterInnerLayer < parentOuterLayer)
                continue;

            const std::pair<CartesianVector, float> &parentSphere(ensureSphere(j));

            // Cylinder prune around daughter fit line (30 mm)
            const float maxCylDist(minFitDistanceToClosestHit + parentSphere.second * 1.0001f + 1e-2f);
            if ((parentSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                continue;

            const std::pair<CartesianVector, float> &daughterSphere(ensureSphere(i));

            // Squared bounding-sphere prune for cluster approach (250 mm)
            const float maxAppDist(m_maxClusterApproach + daughterSphere.second + parentSphere.second + 1e-2f);
            if (daughterSphere.first.GetDistanceSquared(parentSphere.first) > (maxAppDist * maxAppDist))
                continue;

            // Evaluate cheap 5-layer fitDistanceToClosestHit BEFORE O(H_D * H_P) clusterApproach!
            const unsigned int fitProjectionInnerLayer((parentOuterLayer > m_nFitProjectionLayers) ? (parentOuterLayer - m_nFitProjectionLayers) : 0u);
            const float fitDistanceToClosestHit(ClusterHelper::GetDistanceToClosestHit(daughterClusterFitResult, pParentCluster, fitProjectionInnerLayer, parentOuterLayer));

            if (fitDistanceToClosestHit > minFitDistanceToClosestHit)
                continue;

            const float parentClusterEnergy(pParentCluster->GetHadronicEnergy());
            if ((fitDistanceToClosestHit == minFitDistanceToClosestHit) && !(parentClusterEnergy > bestParentClusterEnergy))
                continue;

            if (!HasHitPairWithinApproach(pDaughterCluster, pParentCluster, m_maxClusterApproach))
                continue;

            minFitDistanceToClosestHit = fitDistanceToClosestHit;
            bestParentIdx = static_cast<int>(j);
            bestParentClusterEnergy = parentClusterEnergy;
        }

        if (bestParentIdx >= 0)
        {
            const size_t bp(static_cast<size_t>(bestParentIdx));
            const Cluster *const pBestParentCluster(m_clusterVector[bp]);
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            m_clusterVector[i] = NULL;
            m_sphereValid[bp] = 0u;
            m_nHitsVec[bp] = pBestParentCluster->GetNCaloHits();
            m_innerLayers[bp] = pBestParentCluster->GetInnerPseudoLayer();
            m_outerLayers[bp] = pBestParentCluster->GetOuterPseudoLayer();
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging3Algorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsInDaughter", m_minCaloHitsInDaughter));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinOccupiedLayersInDaughter", m_minOccupiedLayersInDaughter));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsInParent", m_minCaloHitsInParent));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NPointsToFit", m_nPointsToFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitChi2", m_maxFitChi2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NFitProjectionLayers", m_nFitProjectionLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitDistanceToClosestHit", m_maxFitDistanceToClosestHit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxClusterApproach", m_maxClusterApproach));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
