/**
 *  @file   LCContent/src/LCTopologicalAssociation/SoftClusterMergingAlgorithm.cc
 * 
 *  @brief  Implementation of the soft cluster merging algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/SoftClusterMergingAlgorithm.h"

#include "LCUtility/KDTreeLinkerAlgoT.h"
#include "LCUtility/QuickUnion.h"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace pandora;

namespace lc_content
{

SoftClusterMergingAlgorithm::SoftClusterMergingAlgorithm() :
    m_shouldUseCurrentClusterList(true),
    m_updateCurrentTrackClusterAssociations(true),
    m_maxHitsInSoftCluster(5),
    m_maxLayersSpannedBySoftCluster(3),
    m_maxHadEnergyForSoftClusterNoTrack(2.f),
    m_minClusterHadEnergy(0.25f),
    m_minClusterEMEnergy(0.025f),
    m_minCosOpeningAngle(0.f),
    m_minHitsInCluster(5),
    m_closestDistanceCut0(50.f),
    m_closestDistanceCut1(100.f),
    m_innerLayerCut1(20),
    m_closestDistanceCut2(250.f),
    m_innerLayerCut2(40),
    m_maxClusterDistanceFine(100.f),
    m_maxClusterDistanceCoarse(250.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

SoftClusterMergingAlgorithm::~SoftClusterMergingAlgorithm()
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode SoftClusterMergingAlgorithm::Run()
{
    ClusterList clusterList;
    ClusterListToNameMap clusterListToNameMap;
    this->GetInputClusters(clusterList, clusterListToNameMap);

    ClusterVector clusterVector(clusterList.begin(), clusterList.end());
    std::sort(clusterVector.begin(), clusterVector.end(), lc_content::SortingHelper::SortClustersByInnerLayer);

    const unsigned int nClusters(static_cast<unsigned int>(clusterVector.size()));
    if (0 == nClusters)
        return STATUS_CODE_SUCCESS;

    QuickUnion quickUnion(nClusters);

    // Pre-size flat hit structures across all input clusters
    size_t totalHits(0);
    std::vector<uint8_t> canBeParent(nClusters, 0);
    for (unsigned int c = 0; c < nClusters; ++c)
    {
        const Cluster *const pCluster(clusterVector[c]);
        const unsigned int nHits(pCluster->GetNCaloHits());
        totalHits += nHits;
        canBeParent[c] = ((!(pCluster->GetHadronicEnergy() < m_minClusterHadEnergy)) && (nHits > m_maxHitsInSoftCluster)) ? 1 : 0;
    }

    if (0 == totalHits)
        return STATUS_CODE_SUCCESS;

    std::vector<const CaloHit *> allHits;
    allHits.reserve(totalHits);
    std::vector<uint32_t> hitToOrigCluster;
    hitToOrigCluster.reserve(totalHits);
    std::vector<std::vector<uint32_t> > clusterHitIndices(nClusters);
    std::vector<HitIndexKDNode3D> hitNodes;
    hitNodes.reserve(totalHits);

    std::array<float, 3> minpos{ {0.f, 0.f, 0.f} }, maxpos{ {0.f, 0.f, 0.f} };

    for (unsigned int c = 0; c < nClusters; ++c)
    {
        const Cluster *const pCluster(clusterVector[c]);
        std::vector<uint32_t> &cHits(clusterHitIndices[c]);
        cHits.reserve(pCluster->GetNCaloHits());

        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator lIter = ohl.begin(), lIterEnd = ohl.end(); lIter != lIterEnd; ++lIter)
        {
            for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
            {
                const CaloHit *const pCaloHit(*hIter);
                const uint32_t hitIdx(static_cast<uint32_t>(allHits.size()));
                allHits.push_back(pCaloHit);
                hitToOrigCluster.push_back(c);
                cHits.push_back(hitIdx);

                const CartesianVector &pos(pCaloHit->GetPositionVector());
                hitNodes.emplace_back(hitIdx, pos.GetX(), pos.GetY(), pos.GetZ());

                if (0 == hitIdx)
                {
                    minpos[0] = pos.GetX(); minpos[1] = pos.GetY(); minpos[2] = pos.GetZ();
                    maxpos[0] = pos.GetX(); maxpos[1] = pos.GetY(); maxpos[2] = pos.GetZ();
                }
                else
                {
                    minpos[0] = std::min(pos.GetX(), minpos[0]);
                    minpos[1] = std::min(pos.GetY(), minpos[1]);
                    minpos[2] = std::min(pos.GetZ(), minpos[2]);
                    maxpos[0] = std::max(pos.GetX(), maxpos[0]);
                    maxpos[1] = std::max(pos.GetY(), maxpos[1]);
                    maxpos[2] = std::max(pos.GetZ(), maxpos[2]);
                }
            }
        }
    }

    HitIndexKDTree3D hitsKdTree3D;
    const KDTreeCube hitsBoundingRegion3D(minpos[0], maxpos[0], minpos[1], maxpos[1], minpos[2], maxpos[2]);
    hitsKdTree3D.build(hitNodes, hitsBoundingRegion3D);
    std::vector<HitIndexKDNode3D>().swap(hitNodes);

    std::vector<float> firstSearchRadius(allHits.size(), -1.f);

    signed char isFineGranularity[16];
    for (unsigned int i = 0; i < 16u; ++i)
        isFineGranularity[i] = -1;
    const GeometryManager *const pGeometry(PandoraContentApi::GetGeometry(*this));

    for (unsigned int index = 0; index < nClusters; ++index)
    {
        const Cluster *const pDaughterCluster(clusterVector[index]);

        if (!this->IsSoftCluster(pDaughterCluster))
            continue;

        const HitType outerHitType(pDaughterCluster->GetOuterLayerHitType());
        const unsigned int htIdx(static_cast<unsigned int>(outerHitType));
        bool isOuterFine(false);
        if (htIdx < 16u)
        {
            if (isFineGranularity[htIdx] < 0)
                isFineGranularity[htIdx] = (pGeometry->GetHitTypeGranularity(outerHitType) <= FINE) ? 1 : 0;
            isOuterFine = (isFineGranularity[htIdx] != 0);
        }
        else
        {
            isOuterFine = (pGeometry->GetHitTypeGranularity(outerHitType) <= FINE);
        }

        const float searchDistance(isOuterFine ? m_maxClusterDistanceFine : m_maxClusterDistanceCoarse);
        const float maxAcceptDist(this->GetMaxAcceptableDistance(pDaughterCluster, searchDistance));
        const float maxAcceptDistWithSlack(maxAcceptDist * 1.0001f + 1e-2f);
        const float maxAcceptDistSq(maxAcceptDistWithSlack * maxAcceptDistWithSlack);

        int bestParentIndex(-1);
        float bestParentClusterEnergy(0.f);
        float minDistanceSquared(std::numeric_limits<float>::max());
        float currentMaxDist2Limit(maxAcceptDistSq);

        const std::vector<uint32_t> &daughterHitIndices(clusterHitIndices[index]);

        for (size_t di = 0, diEnd = daughterHitIndices.size(); di < diEnd; ++di)
        {
            const uint32_t hitIdxI(daughterHitIndices[di]);
            const CaloHit *const pCaloHitI(allHits[hitIdxI]);
            const CartesianVector &positionVectorI(pCaloHitI->GetPositionVector());

            float hitSearchDistance(firstSearchRadius[hitIdxI]);
            if (hitSearchDistance < 0.f)
            {
                hitSearchDistance = searchDistance;
                firstSearchRadius[hitIdxI] = searchDistance;
            }

            const KDTreeCube searchRegionHits(build_3d_kd_search_region(positionVectorI, hitSearchDistance, hitSearchDistance, hitSearchDistance));
            const float queryPt[3] = { positionVectorI.GetX(), positionVectorI.GetY(), positionVectorI.GetZ() };
            const CaloHit *bestHitForThisI(NULL);

            hitsKdTree3D.searchRadiusBox(searchRegionHits, queryPt, currentMaxDist2Limit, [&](const HitIndexKDNode3D &node)
            {
                const uint32_t hitIdxJ(node.data);
                const unsigned int parentIdx(quickUnion.Find(hitToOrigCluster[hitIdxJ]));

                if ((parentIdx == index) || !canBeParent[parentIdx])
                    return;

                const CaloHit *const pCaloHitJ(allHits[hitIdxJ]);
                const float distanceSquared((positionVectorI - pCaloHitJ->GetPositionVector()).GetMagnitudeSquared());

                if ((distanceSquared > maxAcceptDistSq) && (distanceSquared > minDistanceSquared))
                    return;

                const Cluster *const pClusterJ(clusterVector[parentIdx]);
                const float clusterEnergyJ(pClusterJ->GetHadronicEnergy());

                if ((distanceSquared < minDistanceSquared) ||
                    ((distanceSquared == minDistanceSquared) && (clusterEnergyJ > bestParentClusterEnergy)))
                {
                    minDistanceSquared = distanceSquared;
                    bestParentClusterEnergy = clusterEnergyJ;
                    bestParentIndex = static_cast<int>(parentIdx);
                    bestHitForThisI = pCaloHitJ;
                    if (distanceSquared < currentMaxDist2Limit)
                        currentMaxDist2Limit = distanceSquared;
                }
                else if ((distanceSquared == minDistanceSquared) &&
                         (clusterEnergyJ == bestParentClusterEnergy) &&
                         (NULL != bestHitForThisI) &&
                         (*pCaloHitJ < *bestHitForThisI))
                {
                    bestParentIndex = static_cast<int>(parentIdx);
                    bestHitForThisI = pCaloHitJ;
                }
            });
        }

        if (bestParentIndex >= 0)
        {
            const float closestDistance(std::sqrt(minDistanceSquared));
            if (this->CanMergeSoftCluster(pDaughterCluster, closestDistance))
            {
                const Cluster *const pParentCluster(clusterVector[bestParentIndex]);
                this->MergeClusters(pParentCluster, pDaughterCluster, clusterListToNameMap);
                quickUnion.Unite(index, static_cast<unsigned int>(bestParentIndex));

                canBeParent[bestParentIndex] = ((!(pParentCluster->GetHadronicEnergy() < m_minClusterHadEnergy)) &&
                    (pParentCluster->GetNCaloHits() > m_maxHitsInSoftCluster)) ? 1 : 0;

                std::vector<uint32_t> &parentHits(clusterHitIndices[bestParentIndex]);
                std::vector<uint32_t> &mergedHits(clusterHitIndices[index]);
                const size_t midOffset(parentHits.size());
                parentHits.insert(parentHits.end(), mergedHits.begin(), mergedHits.end());
                std::inplace_merge(parentHits.begin(), parentHits.begin() + midOffset, parentHits.end(),
                    [&](const uint32_t lhsIdx, const uint32_t rhsIdx) -> bool
                    {
                        return (allHits[lhsIdx]->GetPseudoLayer() < allHits[rhsIdx]->GetPseudoLayer());
                    });
                std::vector<uint32_t>().swap(mergedHits);
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void SoftClusterMergingAlgorithm::GetInputClusters(ClusterList &clusterList, ClusterListToNameMap &clusterListToNameMap) const
{
    if (m_shouldUseCurrentClusterList)
    {
        std::string clusterListName;
        const ClusterList *pClusterList = nullptr;
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList, clusterListName));

        clusterList.insert(clusterList.end(), pClusterList->begin(), pClusterList->end());
        clusterListToNameMap.insert(ClusterListToNameMap::value_type(pClusterList, clusterListName));

        if (m_updateCurrentTrackClusterAssociations)
        {
            PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RunDaughterAlgorithm(*this, m_trackClusterAssociationAlgName));
        }
    }

    for (const std::string &listName : m_additionalClusterListNames)
    {
        const ClusterList *pClusterList = nullptr;

        if (STATUS_CODE_SUCCESS == PandoraContentApi::GetList(*this, listName, pClusterList))
        {
            clusterList.insert(clusterList.end(), pClusterList->begin(), pClusterList->end());
            clusterListToNameMap.insert(ClusterListToNameMap::value_type(pClusterList, listName));
        }
        else
        {
            std::cout << "SoftClusterMergingAlgorithm: Failed to obtain cluster list " << listName << std::endl;
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool SoftClusterMergingAlgorithm::IsSoftCluster(const Cluster *const pDaughterCluster) const
{
    // Note the cuts applied here are order-dependent - use the order defined in original version of pandora
    const unsigned int nCaloHits(pDaughterCluster->GetNCaloHits());

    if (0 == nCaloHits)
        return false;

    // ATTN: Added this cut to prevent merging multiple track-seeded clusters
    if (!pDaughterCluster->GetAssociatedTrackList().empty())
        return false;

    bool isSoftCluster(false);

    if (nCaloHits <= m_maxHitsInSoftCluster)
    {
        isSoftCluster = true;
    }
    else if ((pDaughterCluster->GetOuterPseudoLayer() - pDaughterCluster->GetInnerPseudoLayer()) < m_maxLayersSpannedBySoftCluster)
    {
        isSoftCluster = true;
    }
    else if (pDaughterCluster->GetHadronicEnergy() < m_maxHadEnergyForSoftClusterNoTrack)
    {
        isSoftCluster = true;
    }

    if (pDaughterCluster->GetHadronicEnergy() < m_minClusterHadEnergy)
        isSoftCluster = true;

    if (pDaughterCluster->PassPhotonId(this->GetPandora()) && (pDaughterCluster->GetElectromagneticEnergy() > m_minClusterEMEnergy))
        isSoftCluster = false;

    return isSoftCluster;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float SoftClusterMergingAlgorithm::GetMaxAcceptableDistance(const Cluster *const pDaughterCluster, const float distanceCut) const
{
    float maxDist(m_closestDistanceCut0);
    const unsigned int daughterInnerLayer(pDaughterCluster->GetInnerPseudoLayer());

    if (daughterInnerLayer > m_innerLayerCut1)
        maxDist = std::max(maxDist, m_closestDistanceCut1);

    if (daughterInnerLayer > m_innerLayerCut2)
        maxDist = std::max(maxDist, m_closestDistanceCut2);

    if ((pDaughterCluster->GetHadronicEnergy() < m_minClusterHadEnergy) || (pDaughterCluster->GetNCaloHits() < m_minHitsInCluster))
        maxDist = std::max(maxDist, distanceCut);

    return maxDist;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool SoftClusterMergingAlgorithm::CanMergeSoftCluster(const Cluster *const pDaughterCluster, const float closestDistance) const
{
    if (closestDistance < m_closestDistanceCut0)
        return true;

    const unsigned int daughterInnerLayer(pDaughterCluster->GetInnerPseudoLayer());

    if ((closestDistance < m_closestDistanceCut1) && (daughterInnerLayer > m_innerLayerCut1))
        return true;

    if ((closestDistance < m_closestDistanceCut2) && (daughterInnerLayer > m_innerLayerCut2))
        return true;

    const float distanceCut((PandoraContentApi::GetGeometry(*this)->GetHitTypeGranularity(pDaughterCluster->GetOuterLayerHitType()) <= FINE) ?
        m_maxClusterDistanceFine : m_maxClusterDistanceCoarse);

    if (closestDistance > distanceCut)
        return false;

    return ((pDaughterCluster->GetHadronicEnergy() < m_minClusterHadEnergy) || (pDaughterCluster->GetNCaloHits() < m_minHitsInCluster));
}

//------------------------------------------------------------------------------------------------------------------------------------------

void SoftClusterMergingAlgorithm::MergeClusters(const Cluster *const pParentCluster, const Cluster *const pDaughterCluster,
    const ClusterListToNameMap &clusterListToNameMap) const
{
    if (clusterListToNameMap.size() > 1)
    {
        std::string parentListName, daughterListName;
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetClusterListName(pParentCluster, clusterListToNameMap, parentListName));
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetClusterListName(pDaughterCluster, clusterListToNameMap, daughterListName));
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, pDaughterCluster,
            parentListName, daughterListName));
    }
    else
    {
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, pDaughterCluster));
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode SoftClusterMergingAlgorithm::GetClusterListName(const Cluster *const pCluster, const ClusterListToNameMap &clusterListToNameMap,
    std::string &listName) const
{
    for (const auto &mapIter : clusterListToNameMap)
    {
        if (mapIter.first->end() != std::find(mapIter.first->begin(), mapIter.first->end(), pCluster))
        {
            listName = mapIter.second;
            return STATUS_CODE_SUCCESS;
        }
    }

    return STATUS_CODE_NOT_FOUND;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode SoftClusterMergingAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldUseCurrentClusterList", m_shouldUseCurrentClusterList));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "UpdateCurrentTrackClusterAssociations", m_updateCurrentTrackClusterAssociations));

    if (m_shouldUseCurrentClusterList && m_updateCurrentTrackClusterAssociations)
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ProcessFirstAlgorithm(*this, xmlHandle, 
            m_trackClusterAssociationAlgName));
    }

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadVectorOfValues(xmlHandle,
        "AdditionalClusterListNames", m_additionalClusterListNames));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxHitsInSoftCluster", m_maxHitsInSoftCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayersSpannedBySoftCluster", m_maxLayersSpannedBySoftCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxHadEnergyForSoftClusterNoTrack", m_maxHadEnergyForSoftClusterNoTrack));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinClusterHadEnergy", m_minClusterHadEnergy));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinClusterEMEnergy", m_minClusterEMEnergy));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCosOpeningAngle", m_minCosOpeningAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitsInCluster", m_minHitsInCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestDistanceCut0", m_closestDistanceCut0));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestDistanceCut1", m_closestDistanceCut1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "InnerLayerCut1", m_innerLayerCut1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestDistanceCut2", m_closestDistanceCut2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "InnerLayerCut2", m_innerLayerCut2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxClusterDistanceFine", m_maxClusterDistanceFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxClusterDistanceCoarse", m_maxClusterDistanceCoarse));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
