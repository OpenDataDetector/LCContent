/**
 *  @file   LCContent/src/LCTopologicalAssociation/ShowerMipMerging4Algorithm.cc
 * 
 *  @brief  Implementation of the shower mip merging 4 algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/ShowerMipMerging4Algorithm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace pandora;

namespace lc_content
{

ShowerMipMerging4Algorithm::ShowerMipMerging4Algorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minCaloHitsPerDaughterCluster(6),
    m_minCaloHitsPerParentCluster(11),
    m_maxLayerDifference(4),
    m_maxProjectionDistance(50.f),
    m_maxProjectionDistanceRatio(0.9f),
    m_nProjectionExaminationLayers(4),
    m_maxCentroidDistance(500.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ShowerMipMerging4Algorithm::EnsureDaughterExamHits(const size_t idx)
{
    DaughterExamInfo &info(m_examInfos[idx]);
    if (0u != info.valid)
        return;

    info.valid = 1u;
    const Cluster *const pCluster(m_clusterVector[idx]);
    const unsigned int lastLayer(m_innerLayers[idx] + m_nProjectionExaminationLayers);
    const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());

    const uint32_t startOff(static_cast<uint32_t>(m_examHx.size()));
    float sumX(0.f), sumY(0.f), sumZ(0.f);
    uint32_t count(0u);

    for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
    {
        if (iter->first > lastLayer)
            break;

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector &pos((*hitIter)->GetPositionVector());
            const float x(pos.GetX()), y(pos.GetY()), z(pos.GetZ());
            m_examHx.push_back(x);
            m_examHy.push_back(y);
            m_examHz.push_back(z);
            sumX += x;
            sumY += y;
            sumZ += z;
            ++count;
        }
    }

    info.hitOffset = startOff;
    info.hitCount = count;

    if (0u == count)
    {
        info.examCentre.SetValues(0.f, 0.f, 0.f);
        info.examRadius = 0.f;
        return;
    }

    const float cx(sumX / static_cast<float>(count));
    const float cy(sumY / static_cast<float>(count));
    const float cz(sumZ / static_cast<float>(count));
    info.examCentre.SetValues(cx, cy, cz);

    float maxDistSq(0.f);
    const float *const hx(m_examHx.data() + startOff);
    const float *const hy(m_examHy.data() + startOff);
    const float *const hz(m_examHz.data() + startOff);

    for (uint32_t h = 0u; h < count; ++h)
    {
        const float dx(cx - hx[h]);
        const float dy(cy - hy[h]);
        const float dz(cz - hz[h]);
        const float d2(((dx * dx) + (dy * dy)) + (dz * dz));
        if (d2 > maxDistSq)
            maxDistSq = d2;
    }

    info.examRadius = std::sqrt(maxDistSq);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging4Algorithm::Run()
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    if (pClusterList->size() < 2u)
    {
        // The reference still calls CanMergeCluster (which fills the Cluster photon-id cache) for a lone daughter candidate
        for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
        {
            if ((*iter)->GetNCaloHits() >= m_minCaloHitsPerDaughterCluster)
                (void) ClusterHelper::CanMergeCluster(this->GetPandora(), *iter, m_canMergeMinMipFraction, m_canMergeMaxRms);
        }
        return STATUS_CODE_SUCCESS;
    }

    m_clusterVector.assign(pClusterList->begin(), pClusterList->end());
    std::sort(m_clusterVector.begin(), m_clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const size_t nClusters(m_clusterVector.size());
    m_innerLayers.resize(nClusters);
    m_outerLayers.resize(nClusters);
    m_nHitsVec.resize(nClusters);
    m_alive.assign(nClusters, 1u);
    m_parentEntries.clear();
    if (m_parentEntries.capacity() < nClusters)
        m_parentEntries.reserve(nClusters);
    m_clusterToParentEntry.assign(nClusters, -1);

    const DaughterExamInfo emptyExam = {CartesianVector(0.f, 0.f, 0.f), 0.f, 0u, 0u, 0u};
    m_examInfos.assign(nClusters, emptyExam);
    m_examHx.clear();
    m_examHy.clear();
    m_examHz.clear();

    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(m_clusterVector[k]);
        const unsigned int nH(pClu->GetNCaloHits());
        m_nHitsVec[k] = nH;
        unsigned int inL(0u), outL(0u);
        if (nH > 0u)
        {
            inL = pClu->GetInnerPseudoLayer();
            outL = pClu->GetOuterPseudoLayer();
        }
        m_innerLayers[k] = inL;
        m_outerLayers[k] = outL;

        if (nH >= m_minCaloHitsPerParentCluster)
        {
            m_clusterToParentEntry[k] = static_cast<int32_t>(m_parentEntries.size());
            ParentEntry pe = {
                static_cast<uint32_t>(k),
                outL,
                CartesianVector(0.f, 0.f, 0.f),
                CartesianVector(0.f, 0.f, 0.f),
                0u
            };
            m_parentEntries.push_back(pe);
        }
    }

    if (m_parentEntries.empty())
    {
        // No parent candidate: the reference still calls CanMergeCluster for every daughter candidate, which fills the
        // Cluster photon-id cache.
        for (size_t k = 0; k < nClusters; ++k)
        {
            if (m_nHitsVec[k] >= m_minCaloHitsPerDaughterCluster)
                (void) ClusterHelper::CanMergeCluster(this->GetPandora(), m_clusterVector[k], m_canMergeMinMipFraction, m_canMergeMaxRms);
        }
        return STATUS_CODE_SUCCESS;
    }

    const size_t nParentCands(m_parentEntries.size());
    const float ratioCut(m_maxProjectionDistanceRatio);
    const float ratioSlack(ratioCut * 1.001f + 1.e-4f);
    const float ratioSlackSq(ratioSlack * ratioSlack);

    for (size_t i = 0; i < nClusters; ++i)
    {
        if ((0u == m_alive[i]) || (m_nHitsVec[i] < m_minCaloHitsPerDaughterCluster))
            continue;

        const Cluster *const pDaughterCluster(m_clusterVector[i]);

        if (!ClusterHelper::CanMergeCluster(this->GetPandora(), pDaughterCluster, m_canMergeMinMipFraction, m_canMergeMaxRms))
            continue;

        int bestParentIdx(-1);
        float bestParentClusterEnergy(0.f);
        float minProjectionDistance(m_maxProjectionDistance);
        float minProjSlack(minProjectionDistance * 1.0001f + 1.e-3f);
        float minProjSlackSq(minProjSlack * minProjSlack);

        const unsigned int daughterInnerLayer(m_innerLayers[i]);

        for (size_t pi = 0u; pi < nParentCands; ++pi)
        {
            ParentEntry &pe(m_parentEntries[pi]);
            const size_t j(static_cast<size_t>(pe.clusterIdx));
            if ((0u == m_alive[j]) || (i == j))
                continue;

            const unsigned int parentOuterLayer(pe.outerLayer);
            const unsigned int minDaughterInnerLayer((parentOuterLayer > m_maxLayerDifference) ? (parentOuterLayer - m_maxLayerDifference) : 0u);

            if (daughterInnerLayer < minDaughterInnerLayer)
                continue;

            this->EnsureDaughterExamHits(i);
            const DaughterExamInfo &dExam(m_examInfos[i]);
            if (0u == dExam.hitCount)
                continue;

            const Cluster *const pParentCluster(m_clusterVector[j]);
            if (0u == pe.projValid)
            {
                pe.innerCentroid = pParentCluster->GetCentroid(m_innerLayers[j]);
                pe.projDir = pParentCluster->GetInitialDirection();
                pe.projValid = 1u;
            }

            // Tight cylinder prune around examination-layer hits (examRadius << full cluster radius!)
            const CartesianVector vDiff(dExam.examCentre - pe.innerCentroid);
            const float perpCentreSq(vDiff.GetCrossProduct(pe.projDir).GetMagnitudeSquared());
            const float maxCylDist(minProjectionDistance + dExam.examRadius * 1.0001f + 1.e-2f);
            if (perpCentreSq > (maxCylDist * maxCylDist))
                continue;

            // Conservative ratio-cone prune using examination-layer bounding sphere
            const float rSlack(dExam.examRadius * 1.001f + 5.e-2f);
            const float perpCentre(std::sqrt(perpCentreSq));
            if (perpCentre > rSlack)
            {
                const float parCentre(std::fabs(pe.projDir.GetDotProduct(vDiff)));
                if ((perpCentre - rSlack) > ((parCentre + rSlack) * ratioSlack))
                    continue;
            }

            // Fast SoA examination-hit scan avoiding sqrt on rejected hits
            const float *const hx(m_examHx.data() + dExam.hitOffset);
            const float *const hy(m_examHy.data() + dExam.hitOffset);
            const float *const hz(m_examHz.data() + dExam.hitOffset);
            const uint32_t nExam(dExam.hitCount);
            float projectionDistance(std::numeric_limits<float>::max());

            for (uint32_t h = 0u; h < nExam; ++h)
            {
                const CartesianVector separation(CartesianVector(hx[h], hy[h], hz[h]) - pe.innerCentroid);
                const float parallelDistance(std::fabs(pe.projDir.GetDotProduct(separation)));
                if (0.f == parallelDistance)
                    continue;

                const CartesianVector directionCrossSeparation(pe.projDir.GetCrossProduct(separation));
                const float perpDistSq(directionCrossSeparation.GetMagnitudeSquared());
                if (perpDistSq > minProjSlackSq)
                    continue;
                if (perpDistSq > ((parallelDistance * parallelDistance) * ratioSlackSq))
                    continue;

                const float perpendicularDistance(std::sqrt(perpDistSq));
                if ((perpendicularDistance / parallelDistance) > ratioCut)
                    continue;

                if (perpendicularDistance < projectionDistance)
                    projectionDistance = perpendicularDistance;
            }

            if (projectionDistance > minProjectionDistance)
                continue;

            const float parentClusterEnergy(pParentCluster->GetHadronicEnergy());

            if ((projectionDistance < minProjectionDistance) ||
                ((projectionDistance == minProjectionDistance) && (parentClusterEnergy > bestParentClusterEnergy)))
            {
                minProjectionDistance = projectionDistance;
                minProjSlack = minProjectionDistance * 1.0001f + 1.e-3f;
                minProjSlackSq = minProjSlack * minProjSlack;
                bestParentIdx = static_cast<int>(j);
                bestParentClusterEnergy = parentClusterEnergy;
            }
        }

        if (bestParentIdx < 0)
            continue;

        const size_t bp(static_cast<size_t>(bestParentIdx));
        const Cluster *const pBestParentCluster(m_clusterVector[bp]);

        float centroidDistance(std::numeric_limits<float>::max());
        if (STATUS_CODE_SUCCESS != ClusterHelper::GetDistanceToClosestCentroid(pBestParentCluster, pDaughterCluster, centroidDistance))
            continue;

        if (centroidDistance < m_maxCentroidDistance)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            m_clusterVector[i] = NULL;
            m_alive[i] = 0u;
            m_examInfos[bp].valid = 0u;
            m_nHitsVec[bp] = pBestParentCluster->GetNCaloHits();
            m_innerLayers[bp] = pBestParentCluster->GetInnerPseudoLayer();
            m_outerLayers[bp] = pBestParentCluster->GetOuterPseudoLayer();

            const int32_t peIdx(m_clusterToParentEntry[bp]);
            if (peIdx >= 0)
            {
                m_parentEntries[static_cast<size_t>(peIdx)].outerLayer = m_outerLayers[bp];
                m_parentEntries[static_cast<size_t>(peIdx)].projValid = 0u;
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ShowerMipMerging4Algorithm::GetDistanceFromInitialProjection(const Cluster *const pClusterToProject, const Cluster *const pClusterToExamine) const
{
    const CartesianVector innerCentroidI(pClusterToProject->GetCentroid(pClusterToProject->GetInnerPseudoLayer()));
    const CartesianVector &projectedDirection(pClusterToProject->GetInitialDirection());

    float minDistance(std::numeric_limits<float>::max());
    const unsigned int lastLayer(pClusterToExamine->GetInnerPseudoLayer() + m_nProjectionExaminationLayers);
    const OrderedCaloHitList &orderedCaloHitList(pClusterToExamine->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        if (iter->first > lastLayer)
            break;

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector separation((*hitIter)->GetPositionVector() - innerCentroidI);
            const float parallelDistance(std::fabs(projectedDirection.GetDotProduct(separation)));
            if (0.f == parallelDistance)
                continue;

            const CartesianVector directionCrossSeparation(projectedDirection.GetCrossProduct(separation));
            const float perpendicularDistance(directionCrossSeparation.GetMagnitude());

            if ((perpendicularDistance / parallelDistance) > m_maxProjectionDistanceRatio)
                continue;

            if (perpendicularDistance < minDistance)
                minDistance = perpendicularDistance;
        }
    }

    return minDistance;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ShowerMipMerging4Algorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsPerDaughterCluster", m_minCaloHitsPerDaughterCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsPerParentCluster", m_minCaloHitsPerParentCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayerDifference", m_maxLayerDifference));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxProjectionDistance", m_maxProjectionDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxProjectionDistanceRatio", m_maxProjectionDistanceRatio));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NProjectionExaminationLayers", m_nProjectionExaminationLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxCentroidDistance", m_maxCentroidDistance));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
