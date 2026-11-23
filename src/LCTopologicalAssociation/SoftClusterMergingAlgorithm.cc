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
#include <array>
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
    const bool singleCurrentListOnly(m_shouldUseCurrentClusterList && m_additionalClusterListNames.empty());
    const ClusterList *pSingleClusterList(nullptr);

    m_inputEntries.clear();
    m_listNames.clear();

    if (singleCurrentListOnly)
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pSingleClusterList));
        if (m_updateCurrentTrackClusterAssociations)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RunDaughterAlgorithm(*this, m_trackClusterAssociationAlgName));
        }

        if (pSingleClusterList->size() < 2u)
            return STATUS_CODE_SUCCESS;

        unsigned int nParentCapable(0u);
        const Cluster *pSingleParent(nullptr);
        for (ClusterList::const_iterator iter = pSingleClusterList->begin(), iterEnd = pSingleClusterList->end(); iter != iterEnd; ++iter)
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
        for (ClusterList::const_iterator iter = pSingleClusterList->begin(), iterEnd = pSingleClusterList->end(); iter != iterEnd; ++iter)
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

        m_clusterVector.assign(pSingleClusterList->begin(), pSingleClusterList->end());
        std::sort(m_clusterVector.begin(), m_clusterVector.end(), lc_content::SortingHelper::SortClustersByInnerLayer);
    }
    else
    {
        this->CollectInputClusters(m_inputEntries, m_listNames);
        if (m_inputEntries.size() < 2u)
            return STATUS_CODE_SUCCESS;

        unsigned int nParentCapable(0u);
        const Cluster *pSingleParent(nullptr);
        for (size_t i = 0u, iEnd = m_inputEntries.size(); i < iEnd; ++i)
        {
            const Cluster *const pCluster(m_inputEntries[i].pCluster);
            if ((!(pCluster->GetHadronicEnergy() < m_minClusterHadEnergy)) && (pCluster->GetNCaloHits() > m_maxHitsInSoftCluster))
            {
                ++nParentCapable;
                pSingleParent = pCluster;
            }
        }

        if (0u == nParentCapable)
            return STATUS_CODE_SUCCESS;

        bool hasValidSoftCluster(false);
        for (size_t i = 0u, iEnd = m_inputEntries.size(); i < iEnd; ++i)
        {
            const Cluster *const pCluster(m_inputEntries[i].pCluster);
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

        std::sort(m_inputEntries.begin(), m_inputEntries.end(),
            [](const InputClusterEntry &lhs, const InputClusterEntry &rhs) -> bool
            {
                return lc_content::SortingHelper::SortClustersByInnerLayer(lhs.pCluster, rhs.pCluster);
            });

        const size_t nEnt(m_inputEntries.size());
        m_clusterVector.resize(nEnt);
        m_clusterListIdx.resize(nEnt);
        for (size_t i = 0u; i < nEnt; ++i)
        {
            m_clusterVector[i] = m_inputEntries[i].pCluster;
            m_clusterListIdx[i] = m_inputEntries[i].listIdx;
        }
    }

    const unsigned int nClusters(static_cast<unsigned int>(m_clusterVector.size()));
    const bool useNamedLists(!singleCurrentListOnly && (m_listNames.size() > 1u));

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
    m_hitPseudoLayer.clear();
    m_hitPseudoLayer.reserve(totalRelevantHits);
    m_hitNodes.clear();
    m_hitNodes.reserve(totalTreeHits);
    m_hitsKdTree3D.clear();

    std::array<float, 3> minpos{ {0.f, 0.f, 0.f} }, maxpos{ {0.f, 0.f, 0.f} };
    std::array<float, 3> parentMin{ {0.f, 0.f, 0.f} }, parentMax{ {0.f, 0.f, 0.f} };
    std::array<float, 3> softCandMin{ {0.f, 0.f, 0.f} }, softCandMax{ {0.f, 0.f, 0.f} };
    bool anyParentHit(false);
    bool anySoftCandHit(false);
    uint32_t nInsertedTreeNodes(0u);
    uint32_t nSoftCandHits(0u);

    // Pass 1: Collect all hits of potential daughter clusters (0u == m_canNeverBeSoft[c])
    for (unsigned int c = 0; c < nClusters; ++c)
    {
        if (0u != m_canNeverBeSoft[c])
            continue;

        const bool isParentC(0u != m_canBeParent[c]);
        const bool inTree(isParentC || (0u != m_isSoftNonParent[c]));
        if (!inTree)
            continue;

        const Cluster *const pCluster(m_clusterVector[c]);
        std::vector<uint32_t> &cHits(m_clusterHitIndices[c]);
        cHits.reserve(pCluster->GetNCaloHits());

        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator lIter = ohl.begin(), lIterEnd = ohl.end(); lIter != lIterEnd; ++lIter)
        {
            const uint32_t layerNum(lIter->first);
            for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
            {
                const CaloHit *const pCaloHit(*hIter);
                const uint32_t hitIdx(static_cast<uint32_t>(m_allHits.size()));
                m_allHits.push_back(pCaloHit);
                m_hitToOrigCluster.push_back(c);
                m_hitPseudoLayer.push_back(layerNum);
                cHits.push_back(hitIdx);

                const CartesianVector &pos(pCaloHit->GetPositionVector());
                const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());
                m_hitNodes.emplace_back(hitIdx, px, py, pz);

                if (0u == nInsertedTreeNodes)
                {
                    minpos[0] = px; minpos[1] = py; minpos[2] = pz;
                    maxpos[0] = px; maxpos[1] = py; maxpos[2] = pz;
                }
                else
                {
                    if (px < minpos[0]) minpos[0] = px;
                    if (py < minpos[1]) minpos[1] = py;
                    if (pz < minpos[2]) minpos[2] = pz;
                    if (px > maxpos[0]) maxpos[0] = px;
                    if (py > maxpos[1]) maxpos[1] = py;
                    if (pz > maxpos[2]) maxpos[2] = pz;
                }

                if (isParentC)
                {
                    if (!anyParentHit)
                    {
                        parentMin[0] = px; parentMin[1] = py; parentMin[2] = pz;
                        parentMax[0] = px; parentMax[1] = py; parentMax[2] = pz;
                        anyParentHit = true;
                    }
                    else
                    {
                        if (px < parentMin[0]) parentMin[0] = px;
                        if (py < parentMin[1]) parentMin[1] = py;
                        if (pz < parentMin[2]) parentMin[2] = pz;
                        if (px > parentMax[0]) parentMax[0] = px;
                        if (py > parentMax[1]) parentMax[1] = py;
                        if (pz > parentMax[2]) parentMax[2] = pz;
                    }
                }

                if (!anySoftCandHit)
                {
                    softCandMin[0] = px; softCandMin[1] = py; softCandMin[2] = pz;
                    softCandMax[0] = px; softCandMax[1] = py; softCandMax[2] = pz;
                    anySoftCandHit = true;
                }
                else
                {
                    if (px < softCandMin[0]) softCandMin[0] = px;
                    if (py < softCandMin[1]) softCandMin[1] = py;
                    if (pz < softCandMin[2]) softCandMin[2] = pz;
                    if (px > softCandMax[0]) softCandMax[0] = px;
                    if (py > softCandMax[1]) softCandMax[1] = py;
                    if (pz > softCandMax[2]) softCandMax[2] = pz;
                }

                ++nInsertedTreeNodes;
                ++nSoftCandHits;
            }
        }
    }

    if (!anySoftCandHit)
        return STATUS_CODE_SUCCESS;

    const float maxSearchReach(std::max(m_maxClusterDistanceFine, m_maxClusterDistanceCoarse) + 1e-2f);
    const float reachMinX(softCandMin[0] - maxSearchReach), reachMaxX(softCandMax[0] + maxSearchReach);
    const float reachMinY(softCandMin[1] - maxSearchReach), reachMaxY(softCandMax[1] + maxSearchReach);
    const float reachMinZ(softCandMin[2] - maxSearchReach), reachMaxZ(softCandMax[2] + maxSearchReach);

    const bool useSoftGrid(nClusters >= 64u);
    float gridOrigX(0.f), gridOrigY(0.f), gridOrigZ(0.f), invGridCell(1.f);
    int gridNx(0), gridNy(0), gridNz(0);

    if (useSoftGrid)
    {
        gridOrigX = reachMinX - 1.f;
        gridOrigY = reachMinY - 1.f;
        gridOrigZ = reachMinZ - 1.f;
        const float spanX((reachMaxX + 1.f) - gridOrigX);
        const float spanY((reachMaxY + 1.f) - gridOrigY);
        const float spanZ((reachMaxZ + 1.f) - gridOrigZ);
        const float maxSpan(std::max(spanX, std::max(spanY, spanZ)));
        const float cellSize(std::max(maxSearchReach + 1.f, (maxSpan / 60.f) + 1.f));
        invGridCell = 1.f / cellSize;

        gridNx = std::max(1, std::min(64, static_cast<int>(std::floor(spanX * invGridCell)) + 1));
        gridNy = std::max(1, std::min(64, static_cast<int>(std::floor(spanY * invGridCell)) + 1));
        gridNz = std::max(1, std::min(64, static_cast<int>(std::floor(spanZ * invGridCell)) + 1));

        const size_t nPlane(static_cast<size_t>(gridNy * gridNz));
        m_softGridRaw.assign(nPlane, 0ull);
        m_softGridTmp.assign(nPlane, 0ull);
        m_softGridDilated.assign(nPlane, 0ull);

        for (uint32_t hi = 0u; hi < nSoftCandHits; ++hi)
        {
            const HitIndexKDNode3D &nd(m_hitNodes[hi]);
            int ix(static_cast<int>((nd.dims[0] - gridOrigX) * invGridCell));
            int iy(static_cast<int>((nd.dims[1] - gridOrigY) * invGridCell));
            int iz(static_cast<int>((nd.dims[2] - gridOrigZ) * invGridCell));
            if (ix < 0) ix = 0; else if (ix >= gridNx) ix = gridNx - 1;
            if (iy < 0) iy = 0; else if (iy >= gridNy) iy = gridNy - 1;
            if (iz < 0) iz = 0; else if (iz >= gridNz) iz = gridNz - 1;
            m_softGridRaw[static_cast<size_t>(iz * gridNy + iy)] |= (1ull << ix);
        }

        const uint64_t xMask((gridNx >= 64) ? ~0ull : ((1ull << gridNx) - 1ull));
        for (size_t idx = 0; idx < nPlane; ++idx)
        {
            const uint64_t w(m_softGridRaw[idx]);
            m_softGridRaw[idx] = (w | (w << 1) | (w >> 1)) & xMask;
        }
        for (int iz = 0; iz < gridNz; ++iz)
        {
            const size_t rowBase(static_cast<size_t>(iz * gridNy));
            for (int iy = 0; iy < gridNy; ++iy)
            {
                uint64_t acc(m_softGridRaw[rowBase + static_cast<size_t>(iy)]);
                if (iy > 0) acc |= m_softGridRaw[rowBase + static_cast<size_t>(iy - 1)];
                if (iy + 1 < gridNy) acc |= m_softGridRaw[rowBase + static_cast<size_t>(iy + 1)];
                m_softGridTmp[rowBase + static_cast<size_t>(iy)] = acc;
            }
        }
        for (int iz = 0; iz < gridNz; ++iz)
        {
            for (int iy = 0; iy < gridNy; ++iy)
            {
                uint64_t acc(m_softGridTmp[static_cast<size_t>(iz * gridNy + iy)]);
                if (iz > 0) acc |= m_softGridTmp[static_cast<size_t>((iz - 1) * gridNy + iy)];
                if (iz + 1 < gridNz) acc |= m_softGridTmp[static_cast<size_t>((iz + 1) * gridNy + iy)];
                m_softGridDilated[static_cast<size_t>(iz * gridNy + iy)] = acc;
            }
        }
    }

    // Pass 2: Collect pure-parent cluster hits within reach of soft candidates
    for (unsigned int c = 0; c < nClusters; ++c)
    {
        if ((0u == m_canNeverBeSoft[c]) || (0u == m_canBeParent[c]))
            continue;

        const Cluster *const pCluster(m_clusterVector[c]);
        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator lIter = ohl.begin(), lIterEnd = ohl.end(); lIter != lIterEnd; ++lIter)
        {
            const uint32_t layerNum(lIter->first);
            for (CaloHitList::const_iterator hIter = lIter->second->begin(), hIterEnd = lIter->second->end(); hIter != hIterEnd; ++hIter)
            {
                const CaloHit *const pCaloHit(*hIter);
                const CartesianVector &pos(pCaloHit->GetPositionVector());
                const float px(pos.GetX()), py(pos.GetY()), pz(pos.GetZ());

                if ((px < reachMinX) || (px > reachMaxX) ||
                    (py < reachMinY) || (py > reachMaxY) ||
                    (pz < reachMinZ) || (pz > reachMaxZ))
                {
                    continue;
                }

                if (useSoftGrid)
                {
                    int ix(static_cast<int>((px - gridOrigX) * invGridCell));
                    int iy(static_cast<int>((py - gridOrigY) * invGridCell));
                    int iz(static_cast<int>((pz - gridOrigZ) * invGridCell));
                    if (ix < 0) ix = 0; else if (ix >= gridNx) ix = gridNx - 1;
                    if (iy < 0) iy = 0; else if (iy >= gridNy) iy = gridNy - 1;
                    if (iz < 0) iz = 0; else if (iz >= gridNz) iz = gridNz - 1;
                    if (0ull == (m_softGridDilated[static_cast<size_t>(iz * gridNy + iy)] & (1ull << ix)))
                        continue;
                }

                const uint32_t hitIdx(static_cast<uint32_t>(m_allHits.size()));
                m_allHits.push_back(pCaloHit);
                m_hitToOrigCluster.push_back(c);
                m_hitPseudoLayer.push_back(layerNum);
                m_hitNodes.emplace_back(hitIdx, px, py, pz);

                if (px < minpos[0]) minpos[0] = px;
                if (py < minpos[1]) minpos[1] = py;
                if (pz < minpos[2]) minpos[2] = pz;
                if (px > maxpos[0]) maxpos[0] = px;
                if (py > maxpos[1]) maxpos[1] = py;
                if (pz > maxpos[2]) maxpos[2] = pz;

                if (!anyParentHit)
                {
                    parentMin[0] = px; parentMin[1] = py; parentMin[2] = pz;
                    parentMax[0] = px; parentMax[1] = py; parentMax[2] = pz;
                    anyParentHit = true;
                }
                else
                {
                    if (px < parentMin[0]) parentMin[0] = px;
                    if (py < parentMin[1]) parentMin[1] = py;
                    if (pz < parentMin[2]) parentMin[2] = pz;
                    if (px > parentMax[0]) parentMax[0] = px;
                    if (py > parentMax[1]) parentMax[1] = py;
                    if (pz > parentMax[2]) parentMax[2] = pz;
                }

                ++nInsertedTreeNodes;
            }
        }
    }

    if ((0u == nInsertedTreeNodes) || !anyParentHit)
        return STATUS_CODE_SUCCESS;

    if (((softCandMax[0] + maxSearchReach) < parentMin[0]) || ((parentMax[0] + maxSearchReach) < softCandMin[0]) ||
        ((softCandMax[1] + maxSearchReach) < parentMin[1]) || ((parentMax[1] + maxSearchReach) < softCandMin[1]) ||
        ((softCandMax[2] + maxSearchReach) < parentMin[2]) || ((parentMax[2] + maxSearchReach) < softCandMin[2]))
    {
        return STATUS_CODE_SUCCESS;
    }

    // Note: m_hitsKdTree3D.build() permutes m_hitNodes in place
#ifdef PANDORA_STRICT_BYTE_IDENTICAL
    const bool useKdTree(nInsertedTreeNodes > 48u);
#else
    const bool useKdTree((nInsertedTreeNodes > 96u) && ((static_cast<size_t>(nSoftCandHits) * static_cast<size_t>(nInsertedTreeNodes)) > 2048u));
#endif
    if (useKdTree)
    {
        const KDTreeCube hitsBoundingRegion3D(minpos[0], maxpos[0], minpos[1], maxpos[1], minpos[2], maxpos[2]);
        m_hitsKdTree3D.build(m_hitNodes, hitsBoundingRegion3D);
    }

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

#ifdef PANDORA_STRICT_BYTE_IDENTICAL
            const float tightBoxHalf(hitSearchDistance);
#else
            const float tightBoxHalf(std::min(hitSearchDistance, std::sqrt(currentMaxDist2Limit) * 1.0002f + 1e-2f));
#endif
            const float queryPt[3] = { positionVectorI.GetX(), positionVectorI.GetY(), positionVectorI.GetZ() };
            int32_t bestHitIdxForThisI(-1);

            auto visitNode = [&](const HitIndexKDNode3D &node)
            {
                const float dx(queryPt[0] - node.dims[0]);
                const float dy(queryPt[1] - node.dims[1]);
                const float dz(queryPt[2] - node.dims[2]);
                const float distanceSquared(dx * dx + dy * dy + dz * dz);

                if ((distanceSquared > maxAcceptDistSq) && (distanceSquared > minDistanceSquared))
                    return;

                const uint32_t hitIdxJ(node.data);
                const uint32_t parentIdx(this->FindRootCluster(m_hitToOrigCluster[hitIdxJ]));

                if ((parentIdx == index) || (0u == m_canBeParent[parentIdx]))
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
            };

            if (useKdTree)
            {
                const KDTreeCube searchRegionHits(build_3d_kd_search_region(positionVectorI, tightBoxHalf, tightBoxHalf, tightBoxHalf));
                m_hitsKdTree3D.searchRadiusBox(searchRegionHits, queryPt, currentMaxDist2Limit, visitNode);
            }
            else
            {
                const float loX(queryPt[0] - tightBoxHalf), hiX(queryPt[0] + tightBoxHalf);
                const float loY(queryPt[1] - tightBoxHalf), hiY(queryPt[1] + tightBoxHalf);
                const float loZ(queryPt[2] - tightBoxHalf), hiZ(queryPt[2] + tightBoxHalf);
                const HitIndexKDNode3D *const nodes(m_hitNodes.data());
                for (uint32_t ni = 0u; ni < nInsertedTreeNodes; ++ni)
                {
                    const HitIndexKDNode3D &nd(nodes[ni]);
                    if ((nd.dims[0] >= loX) && (nd.dims[0] <= hiX) &&
                        (nd.dims[1] >= loY) && (nd.dims[1] <= hiY) &&
                        (nd.dims[2] >= loZ) && (nd.dims[2] <= hiZ))
                    {
                        visitNode(nd);
                    }
                }
            }
        }

        if (bestParentIndex >= 0)
        {
            const float closestDistance(std::sqrt(minDistanceSquared));
            if (this->CanMergeSoftCluster(pDaughterCluster, closestDistance, isOuterFine))
            {
                const size_t parentSlot(static_cast<size_t>(bestParentIndex));
                const Cluster *const pParentCluster(m_clusterVector[parentSlot]);

                if (useNamedLists)
                {
                    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this,
                        pParentCluster, pDaughterCluster,
                        m_listNames[m_clusterListIdx[parentSlot]], m_listNames[m_clusterListIdx[index]]));
                }
                else
                {
                    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this,
                        pParentCluster, pDaughterCluster));
                }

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
                    const uint32_t *const layersPtr(m_hitPseudoLayer.data());
                    std::inplace_merge(parentHits.begin(), parentHits.begin() + static_cast<std::ptrdiff_t>(midOffset), parentHits.end(),
                        [layersPtr](const uint32_t lhsIdx, const uint32_t rhsIdx) -> bool
                        {
                            return (layersPtr[lhsIdx] < layersPtr[rhsIdx]);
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

void SoftClusterMergingAlgorithm::CollectInputClusters(std::vector<InputClusterEntry> &entries, std::vector<std::string> &listNames) const
{
    if (m_shouldUseCurrentClusterList)
    {
        std::string clusterListName;
        const ClusterList *pClusterList = nullptr;
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList, clusterListName));

        const uint8_t lIdx(static_cast<uint8_t>(listNames.size()));
        listNames.push_back(clusterListName);
        for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
            entries.push_back(InputClusterEntry{*iter, lIdx});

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
            const uint8_t lIdx(static_cast<uint8_t>(listNames.size()));
            listNames.push_back(listName);
            for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
                entries.push_back(InputClusterEntry{*iter, lIdx});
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
