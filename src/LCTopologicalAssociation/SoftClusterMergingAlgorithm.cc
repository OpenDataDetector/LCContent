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

uint32_t SoftClusterMergingAlgorithm::FindRootCluster(uint32_t p)
{
    while (p != m_quickUnionId[p])
    {
        m_quickUnionId[p] = m_quickUnionId[m_quickUnionId[p]];
        p = m_quickUnionId[p];
    }
    return p;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void SoftClusterMergingAlgorithm::UniteClusters(const uint32_t p, const uint32_t q)
{
    const uint32_t rootP(this->FindRootCluster(p));
    const uint32_t rootQ(this->FindRootCluster(q));
    m_quickUnionId[p] = q;
    m_quickUnionId[rootP] = rootQ;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode SoftClusterMergingAlgorithm::Run()
{
    ClusterList clusterList;
    ClusterListToNameMap clusterListToNameMap;
    this->GetInputClusters(clusterList, clusterListToNameMap);

    if (clusterList.size() < 2u)
        return STATUS_CODE_SUCCESS;

    // Early-exit BEFORE sorting, extracting hits, or building hitsKdTree3D unless >=1 parent and >=1 distinct soft cluster exist
    unsigned int nParentCapable(0u);
    const Cluster *pSingleParent(nullptr);
    for (ClusterList::const_iterator iter = clusterList.begin(), iterEnd = clusterList.end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster(*iter);
        if ((!(pCluster->GetHadronicEnergy() < m_minClusterHadEnergy)) && (pCluster->GetNCaloHits() > m_maxHitsInSoftCluster))
        {
            ++nParentCapable;
            pSingleParent = pCluster;
        }
    }

    if (0u == nParentCapable)
        return STATUS_CODE_SUCCESS;

    bool hasValidSoftCluster(false);
    for (ClusterList::const_iterator iter = clusterList.begin(), iterEnd = clusterList.end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster(*iter);
        if ((1u == nParentCapable) && (pCluster == pSingleParent))
            continue;
        if (this->IsSoftCluster(pCluster))
        {
            hasValidSoftCluster = true;
            break;
        }
    }

    if (!hasValidSoftCluster)
        return STATUS_CODE_SUCCESS;

    m_clusterVector.assign(clusterList.begin(), clusterList.end());
    std::sort(m_clusterVector.begin(), m_clusterVector.end(), lc_content::SortingHelper::SortClustersByInnerLayer);

    const unsigned int nClusters(static_cast<unsigned int>(m_clusterVector.size()));

    m_quickUnionId.resize(nClusters);
    m_canBeParent.resize(nClusters);
    m_canNeverBeSoft.resize(nClusters);
    m_isSoftNonParent.assign(nClusters, 0u);
    m_clusterHadEnergy.resize(nClusters);

    if (m_clusterHitIndices.size() < nClusters)
        m_clusterHitIndices.resize(nClusters);

    size_t totalRelevantHits(0u);
    size_t totalTreeHits(0u);

    for (unsigned int c = 0; c < nClusters; ++c)
    {
        m_quickUnionId[c] = c;
        m_clusterHitIndices[c].clear();

        const Cluster *const pCluster(m_clusterVector[c]);
        const unsigned int nHits(pCluster->GetNCaloHits());
        const float hadEnergy(pCluster->GetHadronicEnergy());

        m_clusterHadEnergy[c] = hadEnergy;
        const uint8_t isParent(((!(hadEnergy < m_minClusterHadEnergy)) && (nHits > m_maxHitsInSoftCluster)) ? 1u : 0u);
        m_canBeParent[c] = isParent;
        const uint8_t neverSoft(this->CanNeverBeSoftInFuture(pCluster) ? 1u : 0u);
        m_canNeverBeSoft[c] = neverSoft;

        if (0u == isParent)
        {
            if ((0u == neverSoft) && this->IsSoftCluster(pCluster))
            {
                m_isSoftNonParent[c] = 1u;
                totalRelevantHits += nHits;
                totalTreeHits += nHits;
            }
        }
        else
        {
            totalRelevantHits += nHits;
            totalTreeHits += nHits;
        }
    }

    if (0u == totalTreeHits)
        return STATUS_CODE_SUCCESS;

    m_allHits.clear();
    m_allHits.reserve(totalRelevantHits);
    m_hitToOrigCluster.clear();
    m_hitToOrigCluster.reserve(totalRelevantHits);
    m_hitNodes.clear();
    m_hitNodes.reserve(totalTreeHits);
    m_hitsKdTree3D.clear();

    std::array<float, 3> minpos{ {0.f, 0.f, 0.f} }, maxpos{ {0.f, 0.f, 0.f} };
    uint32_t nInsertedTreeNodes(0u);

    for (unsigned int c = 0; c < nClusters; ++c)
    {
        const bool inTree((0u != m_canBeParent[c]) || (0u != m_isSoftNonParent[c]));
        if (!inTree)
            continue;

        const Cluster *const pCluster(m_clusterVector[c]);
        const bool needDaughterList(0u == m_canNeverBeSoft[c]);
        std::vector<uint32_t> *const pCHits(needDaughterList ? &m_clusterHitIndices[c] : nullptr);
        if (nullptr != pCHits)
            pCHits->reserve(pCluster->GetNCaloHits());

        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator lIter = ohl.begin(), lIterEnd = ohl.end(); lIter != lIterEnd; ++lIter)
        {
            for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
            {
                const CaloHit *const pCaloHit(*hIter);
                const uint32_t hitIdx(static_cast<uint32_t>(m_allHits.size()));
                m_allHits.push_back(pCaloHit);
                m_hitToOrigCluster.push_back(c);

                if (nullptr != pCHits)
                    pCHits->push_back(hitIdx);

                const CartesianVector &pos(pCaloHit->GetPositionVector());
                m_hitNodes.emplace_back(hitIdx, pos.GetX(), pos.GetY(), pos.GetZ());

                if (0u == nInsertedTreeNodes)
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
                ++nInsertedTreeNodes;
            }
        }
    }

    if (0u == nInsertedTreeNodes)
        return STATUS_CODE_SUCCESS;

    const KDTreeCube hitsBoundingRegion3D(minpos[0], maxpos[0], minpos[1], maxpos[1], minpos[2], maxpos[2]);
    m_hitsKdTree3D.build(m_hitNodes, hitsBoundingRegion3D);

    m_firstSearchRadius.assign(m_allHits.size(), -1.f);

    signed char isFineGranularity[16];
    for (unsigned int i = 0; i < 16u; ++i)
        isFineGranularity[i] = -1;
    const GeometryManager *const pGeometry(PandoraContentApi::GetGeometry(*this));

    for (unsigned int index = 0; index < nClusters; ++index)
    {
        if (0u != m_canNeverBeSoft[index])
            continue;

        const Cluster *const pDaughterCluster(m_clusterVector[index]);
        if ((0u == m_canBeParent[index]) ? (0u == m_isSoftNonParent[index]) : !this->IsSoftCluster(pDaughterCluster))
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

        const std::vector<uint32_t> &daughterHitIndices(m_clusterHitIndices[index]);

        for (size_t di = 0, diEnd = daughterHitIndices.size(); di < diEnd; ++di)
        {
            const uint32_t hitIdxI(daughterHitIndices[di]);
            const CaloHit *const pCaloHitI(m_allHits[hitIdxI]);
            const CartesianVector &positionVectorI(pCaloHitI->GetPositionVector());

            float hitSearchDistance(m_firstSearchRadius[hitIdxI]);
            if (hitSearchDistance < 0.f)
            {
                hitSearchDistance = searchDistance;
                m_firstSearchRadius[hitIdxI] = searchDistance;
            }

            const KDTreeCube searchRegionHits(build_3d_kd_search_region(positionVectorI, hitSearchDistance, hitSearchDistance, hitSearchDistance));
            const float queryPt[3] = { positionVectorI.GetX(), positionVectorI.GetY(), positionVectorI.GetZ() };
            int32_t bestHitIdxForThisI(-1);

            m_hitsKdTree3D.searchRadiusBox(searchRegionHits, queryPt, currentMaxDist2Limit, [&](const HitIndexKDNode3D &node)
            {
                const uint32_t hitIdxJ(node.data);
                const uint32_t parentIdx(this->FindRootCluster(m_hitToOrigCluster[hitIdxJ]));

                if ((parentIdx == index) || (0u == m_canBeParent[parentIdx]))
                    return;

                const float dx(queryPt[0] - node.dims[0]);
                const float dy(queryPt[1] - node.dims[1]);
                const float dz(queryPt[2] - node.dims[2]);
                const float distanceSquared(dx * dx + dy * dy + dz * dz);

                if ((distanceSquared > maxAcceptDistSq) && (distanceSquared > minDistanceSquared))
                    return;

                const float clusterEnergyJ(m_clusterHadEnergy[parentIdx]);

                if ((distanceSquared < minDistanceSquared) ||
                    ((distanceSquared == minDistanceSquared) && (clusterEnergyJ > bestParentClusterEnergy)))
                {
                    minDistanceSquared = distanceSquared;
                    bestParentClusterEnergy = clusterEnergyJ;
                    bestParentIndex = static_cast<int>(parentIdx);
                    bestHitIdxForThisI = static_cast<int32_t>(hitIdxJ);
                    if (distanceSquared < currentMaxDist2Limit)
                        currentMaxDist2Limit = distanceSquared;
                }
                else if ((distanceSquared == minDistanceSquared) &&
                         (clusterEnergyJ == bestParentClusterEnergy) &&
                         (bestHitIdxForThisI >= 0) &&
                         (*m_allHits[hitIdxJ] < *m_allHits[static_cast<size_t>(bestHitIdxForThisI)]))
                {
                    bestParentIndex = static_cast<int>(parentIdx);
                    bestHitIdxForThisI = static_cast<int32_t>(hitIdxJ);
                }
            });
        }

        if (bestParentIndex >= 0)
        {
            const float closestDistance(std::sqrt(minDistanceSquared));
            if (this->CanMergeSoftCluster(pDaughterCluster, closestDistance, isOuterFine))
            {
                const size_t parentSlot(static_cast<size_t>(bestParentIndex));
                const Cluster *const pParentCluster(m_clusterVector[parentSlot]);
                this->MergeClusters(pParentCluster, pDaughterCluster, clusterListToNameMap);
                this->UniteClusters(index, static_cast<uint32_t>(bestParentIndex));

                const float updatedHadEnergy(pParentCluster->GetHadronicEnergy());
                m_clusterHadEnergy[parentSlot] = updatedHadEnergy;
                m_canBeParent[parentSlot] = ((!(updatedHadEnergy < m_minClusterHadEnergy)) &&
                    (pParentCluster->GetNCaloHits() > m_maxHitsInSoftCluster)) ? 1u : 0u;
                if (this->CanNeverBeSoftInFuture(pParentCluster))
                    m_canNeverBeSoft[parentSlot] = 1u;

                std::vector<uint32_t> &mergedHits(m_clusterHitIndices[index]);
                if ((bestParentIndex > static_cast<int>(index)) && (0u == m_canNeverBeSoft[parentSlot]))
                {
                    std::vector<uint32_t> &parentHits(m_clusterHitIndices[parentSlot]);
                    const size_t midOffset(parentHits.size());
                    parentHits.insert(parentHits.end(), mergedHits.begin(), mergedHits.end());
                    std::inplace_merge(parentHits.begin(), parentHits.begin() + static_cast<std::ptrdiff_t>(midOffset), parentHits.end(),
                        [&](const uint32_t lhsIdx, const uint32_t rhsIdx) -> bool
                        {
                            return (m_allHits[lhsIdx]->GetPseudoLayer() < m_allHits[rhsIdx]->GetPseudoLayer());
                        });
                }
                mergedHits.clear();
            }
        }
    }

    m_hitsKdTree3D.clear();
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

bool SoftClusterMergingAlgorithm::CanNeverBeSoftInFuture(const Cluster *const pCluster) const
{
    const unsigned int nCaloHits(pCluster->GetNCaloHits());
    if (0u == nCaloHits)
        return false;

    if (!pCluster->GetAssociatedTrackList().empty())
        return true;

    if ((PHOTON == pCluster->GetParticleId()) && (pCluster->GetElectromagneticEnergy() > m_minClusterEMEnergy))
        return true;

    const float hadEnergy(pCluster->GetHadronicEnergy());
    if ((nCaloHits > m_maxHitsInSoftCluster) &&
        ((pCluster->GetOuterPseudoLayer() - pCluster->GetInnerPseudoLayer()) >= m_maxLayersSpannedBySoftCluster) &&
        !(hadEnergy < m_maxHadEnergyForSoftClusterNoTrack) &&
        !(hadEnergy < m_minClusterHadEnergy))
    {
        return true;
    }

    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool SoftClusterMergingAlgorithm::IsSoftCluster(const Cluster *const pDaughterCluster) const
{
    const unsigned int nCaloHits(pDaughterCluster->GetNCaloHits());

    if (0 == nCaloHits)
        return false;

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

    if (isSoftCluster && pDaughterCluster->PassPhotonId(this->GetPandora()) && (pDaughterCluster->GetElectromagneticEnergy() > m_minClusterEMEnergy))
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

bool SoftClusterMergingAlgorithm::CanMergeSoftCluster(const Cluster *const pDaughterCluster, const float closestDistance, const bool isOuterFine) const
{
    if (closestDistance < m_closestDistanceCut0)
        return true;

    const unsigned int daughterInnerLayer(pDaughterCluster->GetInnerPseudoLayer());

    if ((closestDistance < m_closestDistanceCut1) && (daughterInnerLayer > m_innerLayerCut1))
        return true;

    if ((closestDistance < m_closestDistanceCut2) && (daughterInnerLayer > m_innerLayerCut2))
        return true;

    const float distanceCut(isOuterFine ? m_maxClusterDistanceFine : m_maxClusterDistanceCoarse);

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
