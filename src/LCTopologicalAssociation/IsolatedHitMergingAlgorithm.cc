/**
 *  @file   LCContent/src/LCTopologicalAssociation/IsolatedHitMergingAlgorithm.cc
 * 
 *  @brief  Implementation of the isolated hit merging algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/IsolatedHitMergingAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <vector>

using namespace pandora;

namespace lc_content
{

namespace
{
    struct HostClusterInfo
    {
        const Cluster                  *pCluster;
        CartesianVector                 centre;
        float                           radius;
        CartesianVector                 initialDir;
        unsigned int                    nCaloHits;
        uint8_t                         inInputList;
        uint8_t                         centroidsReady;
        std::vector<CartesianVector>    centroids;

        HostClusterInfo(const Cluster *const pClu, const uint8_t inInp) :
            pCluster(pClu),
            centre(0.f, 0.f, 0.f),
            radius(0.f),
            initialDir(0.f, 0.f, 0.f),
            nCaloHits(pClu->GetNCaloHits()),
            inInputList(inInp),
            centroidsReady(0u)
        {
        }

        void EnsureCentroids()
        {
            if (0u != centroidsReady)
                return;

            centroidsReady = 1u;
            const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
            if (ohl.empty())
                return;

            initialDir = pCluster->GetInitialDirection();
            centroids.reserve(ohl.size());

            float sumX(0.f), sumY(0.f), sumZ(0.f);
            for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
            {
                const CartesianVector c(pCluster->GetCentroid(iter->first));
                centroids.push_back(c);
                sumX += c.GetX();
                sumY += c.GetY();
                sumZ += c.GetZ();
            }

            const float invN(1.f / static_cast<float>(centroids.size()));
            centre = CartesianVector(sumX * invN, sumY * invN, sumZ * invN);
            float maxDist2(0.f);
            for (size_t i = 0, iEnd = centroids.size(); i < iEnd; ++i)
            {
                const float d2(centre.GetDistanceSquared(centroids[i]));
                if (d2 > maxDist2)
                    maxDist2 = d2;
            }
            radius = std::sqrt(maxDist2);
        }
    };

    inline float EvaluateDistanceToHost(const HostClusterInfo &hInfo, const CaloHit *const pCaloHit,
        const float minCosOpeningAngle, const float maxAllowedDist)
    {
        if (hInfo.centroids.empty())
        {
            if (pCaloHit->GetExpectedDirection().GetCosOpeningAngle(hInfo.pCluster->GetInitialDirection()) < minCosOpeningAngle)
                return std::numeric_limits<float>::max();
            return std::numeric_limits<float>::max();
        }

        if (pCaloHit->GetExpectedDirection().GetCosOpeningAngle(hInfo.initialDir) < minCosOpeningAngle)
            return std::numeric_limits<float>::max();

        const CartesianVector &hitPosition(pCaloHit->GetPositionVector());
        float minDistanceSquared(std::numeric_limits<float>::max());

        for (size_t i = 0, iEnd = hInfo.centroids.size(); i < iEnd; ++i)
        {
            const float distanceSquared((hInfo.centroids[i] - hitPosition).GetMagnitudeSquared());
            if (distanceSquared < minDistanceSquared)
                minDistanceSquared = distanceSquared;
        }

        const float slackBound(maxAllowedDist * 1.0001f + 1e-3f);
        if (minDistanceSquared > (slackBound * slackBound))
            return std::numeric_limits<float>::max();

        return std::sqrt(minDistanceSquared);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

IsolatedHitMergingAlgorithm::IsolatedHitMergingAlgorithm() :
    m_shouldUseCurrentClusterList(true),
    m_minHitsInCluster(4),
    m_maxRecombinationDistance(250.f),
    m_minCosOpeningAngle(0.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode IsolatedHitMergingAlgorithm::Run()
{
    const ClusterList *pInputClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pInputClusterList));

    std::unordered_set<const Cluster *> inputClusterSet(pInputClusterList->begin(), pInputClusterList->end());

    // Read specified lists of input clusters
    ClusterList clusterList;

    if (m_shouldUseCurrentClusterList)
    {
        const ClusterList *pClusterList = NULL;
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

        clusterList.insert(clusterList.end(), pClusterList->begin(), pClusterList->end());
    }

    for (StringVector::const_iterator iter = m_additionalClusterListNames.begin(), iterEnd = m_additionalClusterListNames.end(); iter != iterEnd; ++iter)
    {
        const ClusterList *pClusterList = NULL;

        if (STATUS_CODE_SUCCESS == PandoraContentApi::GetList(*this, *iter, pClusterList))
        {
            clusterList.insert(clusterList.end(), pClusterList->begin(), pClusterList->end());
        }
        else
        {
            std::cout << "IsolatedHitMergingAlgorithm: Failed to obtain cluster list " << *iter << std::endl;
        }
    }

    ClusterVector clusterVector(clusterList.begin(), clusterList.end());
    std::sort(clusterVector.begin(), clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const size_t nClusters(clusterVector.size());
    std::vector<HostClusterInfo> hostInfos;
    hostInfos.reserve(nClusters);

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(clusterVector[k]);
        const uint8_t inInp((inputClusterSet.find(pClu) != inputClusterSet.end()) ? 1u : 0u);
        hostInfos.push_back(HostClusterInfo(pClu, inInp));
    }

    // FIRST PART - find "small" clusters, below threshold number of calo hits, delete them and associate hits with other clusters
    CaloHitList caloHitList;
    for (size_t i = 0; i < nClusters; ++i)
    {
        HostClusterInfo &delInfo(hostInfos[i]);
        const Cluster *const pClusterToDelete(delInfo.pCluster);

        if (NULL == pClusterToDelete)
            continue;

        const unsigned int nCaloHits(delInfo.nCaloHits);
        if ((nCaloHits > m_minHitsInCluster) || (0u == delInfo.inInputList))
            continue;

        caloHitList.clear();
        pClusterToDelete->GetOrderedCaloHitList().FillCaloHitList(caloHitList);

        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Delete(*this, pClusterToDelete));
        delInfo.pCluster = NULL;

        for (CaloHitList::const_iterator hitIter = caloHitList.begin(), hitIterEnd = caloHitList.end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CaloHit *const pCaloHit(*hitIter);
            const CartesianVector &hitPos(pCaloHit->GetPositionVector());

            const Cluster *pBestHostCluster(NULL);
            float bestHostClusterEnergy(0.f);
            float minDistance(m_maxRecombinationDistance);

            for (size_t j = 0; j < nClusters; ++j)
            {
                HostClusterInfo &hInfo(hostInfos[j]);
                const Cluster *const pNewHostCluster(hInfo.pCluster);

                if ((NULL == pNewHostCluster) || (hInfo.nCaloHits < nCaloHits))
                    continue;

                hInfo.EnsureCentroids();

                const float maxCentreDist(minDistance + hInfo.radius + 1e-2f);
                if (hitPos.GetDistanceSquared(hInfo.centre) > (maxCentreDist * maxCentreDist))
                    continue;

                const float distance(EvaluateDistanceToHost(hInfo, pCaloHit, m_minCosOpeningAngle, minDistance));
                if (distance > minDistance)
                    continue;

                const float hostClusterEnergy(pNewHostCluster->GetHadronicEnergy());

                if ((distance < minDistance) || ((distance == minDistance) && (hostClusterEnergy > bestHostClusterEnergy)))
                {
                    minDistance = distance;
                    pBestHostCluster = pNewHostCluster;
                    bestHostClusterEnergy = hostClusterEnergy;
                }
            }

            if (NULL != pBestHostCluster)
            {
                PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddIsolatedToCluster(*this, pBestHostCluster, pCaloHit));
            }
        }
    }

    // Compact remaining live host clusters for SECOND PART
    std::vector<HostClusterInfo> liveHosts;
    liveHosts.reserve(nClusters);
    for (size_t k = 0; k < nClusters; ++k)
    {
        if (NULL != hostInfos[k].pCluster)
        {
            hostInfos[k].EnsureCentroids();
            liveHosts.push_back(hostInfos[k]);
        }
    }

    if (liveHosts.empty())
        return STATUS_CODE_SUCCESS;

    // SECOND PART - loop over the remaining available isolated hits, and associate them with other clusters
    const CaloHitList *pCaloHitList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pCaloHitList));

    const size_t nLiveHosts(liveHosts.size());

    for (CaloHitList::const_iterator hitIterI = pCaloHitList->begin(), hitIterIEnd = pCaloHitList->end(); hitIterI != hitIterIEnd; ++hitIterI)
    {
        const CaloHit *const pCaloHit(*hitIterI);

        if (!pCaloHit->IsIsolated() || !PandoraContentApi::IsAvailable(*this, pCaloHit))
            continue;

        const CartesianVector &hitPos(pCaloHit->GetPositionVector());

        const Cluster *pBestHostCluster(NULL);
        float bestHostClusterEnergy(0.f);
        float minDistance(m_maxRecombinationDistance);

        for (size_t j = 0; j < nLiveHosts; ++j)
        {
            const HostClusterInfo &hInfo(liveHosts[j]);
            const Cluster *const pCluster(hInfo.pCluster);

            const float maxCentreDist(minDistance + hInfo.radius + 1e-2f);
            if (hitPos.GetDistanceSquared(hInfo.centre) > (maxCentreDist * maxCentreDist))
                continue;

            const float distance(EvaluateDistanceToHost(hInfo, pCaloHit, m_minCosOpeningAngle, minDistance));
            if (distance > minDistance)
                continue;

            const float hostClusterEnergy(pCluster->GetHadronicEnergy());

            if ((distance < minDistance) || ((distance == minDistance) && (hostClusterEnergy > bestHostClusterEnergy)))
            {
                minDistance = distance;
                pBestHostCluster = pCluster;
                bestHostClusterEnergy = hostClusterEnergy;
            }
        }

        if (NULL != pBestHostCluster)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddIsolatedToCluster(*this, pBestHostCluster, pCaloHit));
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float IsolatedHitMergingAlgorithm::GetDistanceToHit(const Cluster *const pCluster, const CaloHit *const pCaloHit) const
{
    // Apply simple preselection using cosine of opening angle between the hit and cluster directions
    if (pCaloHit->GetExpectedDirection().GetCosOpeningAngle(pCluster->GetInitialDirection()) < m_minCosOpeningAngle)
        return std::numeric_limits<float>::max();

    float minDistanceSquared(std::numeric_limits<float>::max());
    const CartesianVector &hitPosition(pCaloHit->GetPositionVector());
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        const float distanceSquared((pCluster->GetCentroid(iter->first) - hitPosition).GetMagnitudeSquared());

        if (distanceSquared < minDistanceSquared)
            minDistanceSquared = distanceSquared;
    }

    if (minDistanceSquared < std::numeric_limits<float>::max())
        return std::sqrt(minDistanceSquared);

    return std::numeric_limits<float>::max();
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode IsolatedHitMergingAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldUseCurrentClusterList", m_shouldUseCurrentClusterList));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadVectorOfValues(xmlHandle,
        "AdditionalClusterListNames", m_additionalClusterListNames));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitsInCluster", m_minHitsInCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxRecombinationDistance", m_maxRecombinationDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCosOpeningAngle", m_minCosOpeningAngle));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
