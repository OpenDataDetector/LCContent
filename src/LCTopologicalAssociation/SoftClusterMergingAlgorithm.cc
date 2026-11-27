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
#include <immintrin.h>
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

void SoftClusterMergingAlgorithm::BuildBVH(const uint32_t nNodes, const float rootMin[3], const float rootMax[3])
{
    enum { LEAF_SIZE = 16 };

    m_bvhNodes.clear();
    m_bvhUniformCluster.clear();
    m_bvhInternalOrder.clear();
    const uint32_t estLeaves((nNodes + static_cast<uint32_t>(LEAF_SIZE) - 1u) / static_cast<uint32_t>(LEAF_SIZE));
    m_bvhNodes.reserve(2u * estLeaves + 4u);
    m_bvhUniformCluster.reserve(2u * estLeaves + 4u);
    m_bvhInternalOrder.reserve(estLeaves + 2u);

    SoftBVHNode rootNode{rootMin[0], rootMin[1], rootMin[2], 0u, rootMax[0], rootMax[1], rootMax[2], 0u};
    m_bvhNodes.push_back(rootNode);
    m_bvhNodes.push_back(rootNode);
    m_bvhUniformCluster.push_back(-1);
    m_bvhUniformCluster.push_back(-1);

    struct BuildTask
    {
        uint32_t nodeIdx;
        uint32_t lo;
        uint32_t hi;
    };

    BuildTask stack[128];
    int sp(0);
    stack[sp++] = BuildTask{0u, 0u, nNodes};

    BuildHit *const bh(m_buildHits.data());
    const uint32_t *const origMap(m_hitToOrigCluster.data());
    const float posInf(std::numeric_limits<float>::max());

    while (sp > 0)
    {
        const BuildTask task(stack[--sp]);
        const uint32_t cnt(task.hi - task.lo);

        if (cnt <= static_cast<uint32_t>(LEAF_SIZE))
        {
            m_bvhNodes[task.nodeIdx].leftOrStart = task.lo;
            m_bvhNodes[task.nodeIdx].count = cnt;
            const uint32_t c0(origMap[bh[task.lo].hitIdx]);
            bool allSame(true);
            for (uint32_t k = task.lo + 1u; k < task.hi; ++k)
            {
                if (origMap[bh[k].hitIdx] != c0)
                {
                    allSame = false;
                    break;
                }
            }
            m_bvhUniformCluster[task.nodeIdx] = allSame ? static_cast<int32_t>(c0) : -1;
            continue;
        }

        m_bvhInternalOrder.push_back(task.nodeIdx);

        const SoftBVHNode curBox(m_bvhNodes[task.nodeIdx]);
        const float ex(curBox.maxX - curBox.minX);
        const float ey(curBox.maxY - curBox.minY);
        const float ez(curBox.maxZ - curBox.minZ);
        const int axis(((ex >= ey) && (ex >= ez)) ? 0 : ((ey >= ez) ? 1 : 2));
        const float minAxis((0 == axis) ? curBox.minX : ((1 == axis) ? curBox.minY : curBox.minZ));
        const float maxAxis((0 == axis) ? curBox.maxX : ((1 == axis) ? curBox.maxY : curBox.maxZ));
        const float splitVal(0.5f * (minAxis + maxAxis));

        __m128 vLMin(_mm_set1_ps(posInf));
        __m128 vLMax(_mm_set1_ps(-posInf));
        __m128 vRMin(_mm_set1_ps(posInf));
        __m128 vRMax(_mm_set1_ps(-posInf));

        uint32_t i(task.lo);
        uint32_t j(task.hi);
        while (i < j)
        {
            const float coord((&bh[i].x)[axis]);
            if (coord < splitVal)
            {
                const __m128 vi(_mm_load_ps(&bh[i].x));
                vLMin = _mm_min_ps(vLMin, vi);
                vLMax = _mm_max_ps(vLMax, vi);
                ++i;
            }
            else
            {
                --j;
                const __m128 vi(_mm_load_ps(&bh[i].x));
                const __m128 vj(_mm_load_ps(&bh[j].x));
                _mm_store_ps(&bh[j].x, vi);
                _mm_store_ps(&bh[i].x, vj);
                vRMin = _mm_min_ps(vRMin, vi);
                vRMax = _mm_max_ps(vRMax, vi);
            }
        }

        uint32_t mid(i);
        if ((mid == task.lo) || (mid == task.hi) || (sp >= 124))
        {
            mid = task.lo + (cnt >> 1u);
            if (sp < 124)
            {
                std::nth_element(bh + task.lo, bh + mid, bh + task.hi,
                    [axis](const BuildHit &a, const BuildHit &b) -> bool
                    {
                        return ((&a.x)[axis] < (&b.x)[axis]);
                    });
            }
            vLMin = _mm_set1_ps(posInf);
            vLMax = _mm_set1_ps(-posInf);
            for (uint32_t k = task.lo; k < mid; ++k)
            {
                const __m128 vk(_mm_load_ps(&bh[k].x));
                vLMin = _mm_min_ps(vLMin, vk);
                vLMax = _mm_max_ps(vLMax, vk);
            }
            vRMin = _mm_set1_ps(posInf);
            vRMax = _mm_set1_ps(-posInf);
            for (uint32_t k = mid; k < task.hi; ++k)
            {
                const __m128 vk(_mm_load_ps(&bh[k].x));
                vRMin = _mm_min_ps(vRMin, vk);
                vRMax = _mm_max_ps(vRMax, vk);
            }
        }

        alignas(16) float lMinArr[4], lMaxArr[4], rMinArr[4], rMaxArr[4];
        _mm_store_ps(lMinArr, vLMin);
        _mm_store_ps(lMaxArr, vLMax);
        _mm_store_ps(rMinArr, vRMin);
        _mm_store_ps(rMaxArr, vRMax);

        const uint32_t leftIdx(static_cast<uint32_t>(m_bvhNodes.size()));
        m_bvhNodes[task.nodeIdx].leftOrStart = leftIdx;
        m_bvhNodes[task.nodeIdx].count = 0u;

        SoftBVHNode leftNode{lMinArr[0], lMinArr[1], lMinArr[2], 0u, lMaxArr[0], lMaxArr[1], lMaxArr[2], 0u};
        SoftBVHNode rightNode{rMinArr[0], rMinArr[1], rMinArr[2], 0u, rMaxArr[0], rMaxArr[1], rMaxArr[2], 0u};
        m_bvhNodes.push_back(leftNode);
        m_bvhNodes.push_back(rightNode);
        m_bvhUniformCluster.push_back(-1);
        m_bvhUniformCluster.push_back(-1);

        if ((mid - task.lo) > (task.hi - mid))
        {
            stack[sp++] = BuildTask{leftIdx, task.lo, mid};
            stack[sp++] = BuildTask{leftIdx + 1u, mid, task.hi};
        }
        else
        {
            stack[sp++] = BuildTask{leftIdx + 1u, mid, task.hi};
            stack[sp++] = BuildTask{leftIdx, task.lo, mid};
        }
    }

    int32_t *const uClu(m_bvhUniformCluster.data());
    const SoftBVHNode *const nodes(m_bvhNodes.data());
    for (size_t idx = m_bvhInternalOrder.size(); idx > 0u; --idx)
    {
        const uint32_t nodeIdx(m_bvhInternalOrder[idx - 1u]);
        const uint32_t leftIdx(nodes[nodeIdx].leftOrStart);
        const int32_t cL(uClu[leftIdx]);
        const int32_t cR(uClu[leftIdx + 1u]);
        uClu[nodeIdx] = ((cL >= 0) && (cL == cR)) ? cL : -1;
    }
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

        // Reference behaviour: IsSoftCluster evaluates PassPhotonId for every cluster with hits and without tracks, and the
        // Cluster caches that result until its hits change (track association changes do not reset it).
        for (ClusterList::const_iterator iter = pSingleClusterList->begin(), iterEnd = pSingleClusterList->end(); iter != iterEnd; ++iter)
        {
            const Cluster *const pCluster(*iter);
            if ((pCluster->GetNCaloHits() > 0u) && pCluster->GetAssociatedTrackList().empty())
                (void) pCluster->PassPhotonId(this->GetPandora());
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
        for (size_t i = 0u, iEnd = m_inputEntries.size(); i < iEnd; ++i)
        {
            const Cluster *const pCluster(m_inputEntries[i].pCluster);
            if ((pCluster->GetNCaloHits() > 0u) && pCluster->GetAssociatedTrackList().empty())
                (void) pCluster->PassPhotonId(this->GetPandora());
        }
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
    m_buildHits.clear();
    m_buildHits.reserve(totalTreeHits);

    float minpos[3] = {0.f, 0.f, 0.f};
    float maxpos[3] = {0.f, 0.f, 0.f};
    float parentMin[3] = {0.f, 0.f, 0.f};
    float parentMax[3] = {0.f, 0.f, 0.f};
    float softCandMin[3] = {0.f, 0.f, 0.f};
    float softCandMax[3] = {0.f, 0.f, 0.f};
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
                m_buildHits.push_back(BuildHit{px, py, pz, hitIdx});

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

        const BuildHit *const bh(m_buildHits.data());
        for (uint32_t hi = 0u; hi < nSoftCandHits; ++hi)
        {
            const BuildHit &nd(bh[hi]);
            int ix(static_cast<int>((nd.x - gridOrigX) * invGridCell));
            int iy(static_cast<int>((nd.y - gridOrigY) * invGridCell));
            int iz(static_cast<int>((nd.z - gridOrigZ) * invGridCell));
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
                m_buildHits.push_back(BuildHit{px, py, pz, hitIdx});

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

    const bool useBvh((nInsertedTreeNodes > 160u) && ((static_cast<size_t>(nSoftCandHits) * static_cast<size_t>(nInsertedTreeNodes)) > 4096u));
    if (useBvh)
        this->BuildBVH(nInsertedTreeNodes, minpos, maxpos);

    const size_t paddedTreeSize(static_cast<size_t>(nInsertedTreeNodes) + 8u);
    m_bvhX.resize(paddedTreeSize);
    m_bvhY.resize(paddedTreeSize);
    m_bvhZ.resize(paddedTreeSize);
    m_bvhHitIdx.resize(paddedTreeSize);
    m_bvhOrigCluster.resize(paddedTreeSize);

    {
        const BuildHit *const bh(m_buildHits.data());
        const uint32_t *const origMap(m_hitToOrigCluster.data());
        float *const bx(m_bvhX.data());
        float *const by(m_bvhY.data());
        float *const bz(m_bvhZ.data());
        uint32_t *const bHit(m_bvhHitIdx.data());
        uint32_t *const bClu(m_bvhOrigCluster.data());

        for (uint32_t k = 0u; k < nInsertedTreeNodes; ++k)
        {
            const uint32_t hIdx(bh[k].hitIdx);
            bx[k] = bh[k].x;
            by[k] = bh[k].y;
            bz[k] = bh[k].z;
            bHit[k] = hIdx;
            bClu[k] = origMap[hIdx];
        }
        for (uint32_t k = nInsertedTreeNodes; k < nInsertedTreeNodes + 8u; ++k)
        {
            bx[k] = 1.e30f;
            by[k] = 1.e30f;
            bz[k] = 1.e30f;
            bHit[k] = 0u;
            bClu[k] = 0u;
        }
    }

    m_firstSearchRadius.assign(m_allHits.size(), -1.f);

    signed char isFineGranularity[16];
    for (unsigned int i = 0; i < 16u; ++i)
        isFineGranularity[i] = -1;
    const GeometryManager *const pGeometry(PandoraContentApi::GetGeometry(*this));

    const float *const bvhX(m_bvhX.data());
    const float *const bvhY(m_bvhY.data());
    const float *const bvhZ(m_bvhZ.data());
    const uint32_t *const bvhHitIdx(m_bvhHitIdx.data());
    const uint32_t *const bvhOrigCluster(m_bvhOrigCluster.data());
    const SoftBVHNode *const bvhNodes(useBvh ? m_bvhNodes.data() : nullptr);
    const int32_t *const bvhUniformCluster(useBvh ? m_bvhUniformCluster.data() : nullptr);

    struct QueryFrame
    {
        uint32_t    nodeIdx;
        uint32_t    fullInCube;
        int32_t     knownParent;
        float       distSq;
    };
    QueryFrame qStack[128];
    const __m128 vZero4(_mm_setzero_ps());
    const __m256i vAllOnes256(_mm256_set1_epi32(-1));

    std::vector<uint8_t> photonIdPending(nClusters, 0u);

    for (unsigned int index = 0; index < nClusters; ++index)
    {
        // A cluster enlarged by an earlier merge has an empty photon-id cache; the reference fills it at the cluster's own turn
        if (0u != photonIdPending[index])
        {
            const Cluster *const pPendingCluster(m_clusterVector[index]);
            if ((pPendingCluster->GetNCaloHits() > 0u) && pPendingCluster->GetAssociatedTrackList().empty())
                (void) pPendingCluster->PassPhotonId(this->GetPandora());
        }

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
        float curLimitRadiusSlack(maxAcceptDistWithSlack * 1.0002f + 1e-2f);
        bool limitShrank(false);

        const std::vector<uint32_t> &daughterHitIndices(m_clusterHitIndices[index]);
        const size_t diEnd(daughterHitIndices.size());
        if (0u == diEnd)
            continue;

        const __m256i vIndex(_mm256_set1_epi32(static_cast<int32_t>(index)));
        bool useGatheredLeaves(false);

        if (useBvh && (diEnd >= 2u))
        {
            int32_t rootKnownParent(-1);
            const int32_t rootU(bvhUniformCluster[0]);
            if (rootU >= 0)
            {
                const uint32_t uRoot(this->FindRootCluster(static_cast<uint32_t>(rootU)));
                if ((uRoot == index) || (0u == m_canBeParent[uRoot]))
                {
                    for (size_t di = 0u; di < diEnd; ++di)
                    {
                        const uint32_t hitIdxI(daughterHitIndices[di]);
                        if (m_firstSearchRadius[hitIdxI] < 0.f)
                            m_firstSearchRadius[hitIdxI] = searchDistance;
                    }
                    continue;
                }
                rootKnownParent = static_cast<int32_t>(uRoot);
            }

            float dMinX(std::numeric_limits<float>::max()), dMinY(dMinX), dMinZ(dMinX);
            float dMaxX(-dMinX), dMaxY(-dMinX), dMaxZ(-dMinX);
            float maxHitSearchDist(0.f);
            for (size_t di = 0u; di < diEnd; ++di)
            {
                const uint32_t hitIdxI(daughterHitIndices[di]);
                float hRad(m_firstSearchRadius[hitIdxI]);
                if (hRad < 0.f)
                {
                    hRad = searchDistance;
                    m_firstSearchRadius[hitIdxI] = searchDistance;
                }
                if (hRad > maxHitSearchDist)
                    maxHitSearchDist = hRad;

                const CartesianVector &posI(m_allHits[hitIdxI]->GetPositionVector());
                const float px(posI.GetX()), py(posI.GetY()), pz(posI.GetZ());
                if (px < dMinX) dMinX = px;
                if (px > dMaxX) dMaxX = px;
                if (py < dMinY) dMinY = py;
                if (py > dMaxY) dMaxY = py;
                if (pz < dMinZ) dMinZ = pz;
                if (pz > dMaxZ) dMaxZ = pz;
            }

            const float gatherHalf(std::min(maxHitSearchDist, curLimitRadiusSlack));
            const __m128 vDMin4(_mm_setr_ps(dMinX, dMinY, dMinZ, 0.f));
            const __m128 vDMax4(_mm_setr_ps(dMaxX, dMaxY, dMaxZ, 0.f));
            const __m128 vGLo4(_mm_setr_ps(dMinX - gatherHalf, dMinY - gatherHalf, dMinZ - gatherHalf, 0.f));
            const __m128 vGHi4(_mm_setr_ps(dMaxX + gatherHalf, dMaxY + gatherHalf, dMaxZ + gatherHalf, 0.f));
            const __m128 vDCen4(_mm_setr_ps(0.5f * (dMinX + dMaxX), 0.5f * (dMinY + dMaxY), 0.5f * (dMinZ + dMaxZ), 0.f));
            const __m128 vHalf4(_mm_set1_ps(0.5f));
            const float gatherDistSqLimit(maxAcceptDistSq * 1.0001f + 1.e-3f);

            const SoftBVHNode &root(bvhNodes[0]);
            const __m128 rMin4(_mm_loadu_ps(&root.minX));
            const __m128 rMax4(_mm_loadu_ps(&root.maxX));
            if (0x7 != (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(rMax4, vGLo4), _mm_cmple_ps(rMin4, vGHi4))) & 0x7))
                continue;

            const __m128 rSep(_mm_max_ps(vZero4, _mm_max_ps(_mm_sub_ps(rMin4, vDMax4), _mm_sub_ps(vDMin4, rMax4))));
            const __m128 rSep2(_mm_mul_ps(rSep, rSep));
            const float rootBoxDistSq((_mm_cvtss_f32(rSep2) + _mm_cvtss_f32(_mm_shuffle_ps(rSep2, rSep2, 1))) +
                                      _mm_cvtss_f32(_mm_movehl_ps(rSep2, rSep2)));
            if (rootBoxDistSq > gatherDistSqLimit)
                continue;

            m_candLeaves.clear();
            bool gatherOverflow(false);
            const uint32_t rootFG((0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(rMin4, vGLo4), _mm_cmple_ps(rMax4, vGHi4))) & 0x7)) ? 1u : 0u);
            int sp(0);
            qStack[sp++] = QueryFrame{0u, rootFG, rootKnownParent, rootBoxDistSq};

            while (sp > 0)
            {
                const QueryFrame cur(qStack[--sp]);
                const SoftBVHNode &nd(bvhNodes[cur.nodeIdx]);
                if (nd.count > 0u)
                {
                    if (m_candLeaves.size() >= 48u)
                    {
                        gatherOverflow = true;
                        break;
                    }
                    const __m128 lMin4(_mm_loadu_ps(&nd.minX));
                    const __m128 lMax4(_mm_loadu_ps(&nd.maxX));
                    const __m128 lCen(_mm_mul_ps(vHalf4, _mm_add_ps(lMin4, lMax4)));
                    const __m128 dc(_mm_sub_ps(lCen, vDCen4));
                    const __m128 dc2(_mm_mul_ps(dc, dc));
                    const float cDistSq((_mm_cvtss_f32(dc2) + _mm_cvtss_f32(_mm_shuffle_ps(dc2, dc2, 1))) +
                                        _mm_cvtss_f32(_mm_movehl_ps(dc2, dc2)));
                    m_candLeaves.push_back(CandLeaf{cur.nodeIdx, cur.knownParent, cDistSq});
                    continue;
                }

                const uint32_t leftIdx(nd.leftOrStart);
                const uint32_t rightIdx(leftIdx + 1u);

                int32_t kpL(cur.knownParent);
                bool passL(true);
                if (kpL < 0)
                {
                    const int32_t uL(bvhUniformCluster[leftIdx]);
                    if (uL >= 0)
                    {
                        const uint32_t uRootL(this->FindRootCluster(static_cast<uint32_t>(uL)));
                        if ((uRootL == index) || (0u == m_canBeParent[uRootL]))
                            passL = false;
                        else
                            kpL = static_cast<int32_t>(uRootL);
                    }
                }
                uint32_t fgL(cur.fullInCube);
                if (passL)
                {
                    const SoftBVHNode &ln(bvhNodes[leftIdx]);
                    const __m128 lMin4(_mm_loadu_ps(&ln.minX));
                    const __m128 lMax4(_mm_loadu_ps(&ln.maxX));
                    if (0u == fgL)
                    {
                        passL = (0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(lMax4, vGLo4), _mm_cmple_ps(lMin4, vGHi4))) & 0x7));
                        if (passL)
                            fgL = (0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(lMin4, vGLo4), _mm_cmple_ps(lMax4, vGHi4))) & 0x7)) ? 1u : 0u;
                    }
                    if (passL)
                    {
                        const __m128 dL(_mm_max_ps(vZero4, _mm_max_ps(_mm_sub_ps(lMin4, vDMax4), _mm_sub_ps(vDMin4, lMax4))));
                        const __m128 dL2(_mm_mul_ps(dL, dL));
                        const float dSqL((_mm_cvtss_f32(dL2) + _mm_cvtss_f32(_mm_shuffle_ps(dL2, dL2, 1))) + _mm_cvtss_f32(_mm_movehl_ps(dL2, dL2)));
                        passL = !(dSqL > gatherDistSqLimit);
                    }
                }

                int32_t kpR(cur.knownParent);
                bool passR(true);
                if (kpR < 0)
                {
                    const int32_t uR(bvhUniformCluster[rightIdx]);
                    if (uR >= 0)
                    {
                        const uint32_t uRootR(this->FindRootCluster(static_cast<uint32_t>(uR)));
                        if ((uRootR == index) || (0u == m_canBeParent[uRootR]))
                            passR = false;
                        else
                            kpR = static_cast<int32_t>(uRootR);
                    }
                }
                uint32_t fgR(cur.fullInCube);
                if (passR)
                {
                    const SoftBVHNode &rn(bvhNodes[rightIdx]);
                    const __m128 rMin4c(_mm_loadu_ps(&rn.minX));
                    const __m128 rMax4c(_mm_loadu_ps(&rn.maxX));
                    if (0u == fgR)
                    {
                        passR = (0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(rMax4c, vGLo4), _mm_cmple_ps(rMin4c, vGHi4))) & 0x7));
                        if (passR)
                            fgR = (0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(rMin4c, vGLo4), _mm_cmple_ps(rMax4c, vGHi4))) & 0x7)) ? 1u : 0u;
                    }
                    if (passR)
                    {
                        const __m128 dR(_mm_max_ps(vZero4, _mm_max_ps(_mm_sub_ps(rMin4c, vDMax4), _mm_sub_ps(vDMin4, rMax4c))));
                        const __m128 dR2(_mm_mul_ps(dR, dR));
                        const float dSqR((_mm_cvtss_f32(dR2) + _mm_cvtss_f32(_mm_shuffle_ps(dR2, dR2, 1))) + _mm_cvtss_f32(_mm_movehl_ps(dR2, dR2)));
                        passR = !(dSqR > gatherDistSqLimit);
                    }
                }

                if (passR)
                    qStack[sp++] = QueryFrame{rightIdx, fgR, kpR, 0.f};
                if (passL)
                    qStack[sp++] = QueryFrame{leftIdx, fgL, kpL, 0.f};
            }

            if (!gatherOverflow)
            {
                if (m_candLeaves.empty())
                    continue;

                useGatheredLeaves = true;
                if (m_candLeaves.size() > 1u)
                {
                    std::sort(m_candLeaves.begin(), m_candLeaves.end(),
                        [](const CandLeaf &a, const CandLeaf &b) -> bool
                        {
                            return (a.centerDistSq < b.centerDistSq);
                        });
                }
            }
        }

        for (size_t di = 0u; di < diEnd; ++di)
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

            if (limitShrank)
            {
                curLimitRadiusSlack = std::sqrt(currentMaxDist2Limit) * 1.0002f + 1e-2f;
                limitShrank = false;
            }

            const float tightBoxHalf(std::min(hitSearchDistance, curLimitRadiusSlack));
            const float qx(positionVectorI.GetX()), qy(positionVectorI.GetY()), qz(positionVectorI.GetZ());
            const float loX(qx - tightBoxHalf), hiX(qx + tightBoxHalf);
            const float loY(qy - tightBoxHalf), hiY(qy + tightBoxHalf);
            const float loZ(qz - tightBoxHalf), hiZ(qz + tightBoxHalf);
            int32_t bestHitIdxForThisI(-1);

            const __m256 vQx(_mm256_set1_ps(qx));
            const __m256 vQy(_mm256_set1_ps(qy));
            const __m256 vQz(_mm256_set1_ps(qz));
            const __m256 vLoX(_mm256_set1_ps(loX)), vHiX(_mm256_set1_ps(hiX));
            const __m256 vLoY(_mm256_set1_ps(loY)), vHiY(_mm256_set1_ps(hiY));
            const __m256 vLoZ(_mm256_set1_ps(loZ)), vHiZ(_mm256_set1_ps(hiZ));
            __m256 vLimit(_mm256_set1_ps(currentMaxDist2Limit));

            auto evalLeafRange = [&](const uint32_t start, const uint32_t count, const bool fullInCube, const int32_t knownParentIdx)
            {
                uint32_t base(start);
                uint32_t rem(count);
                while (rem > 0u)
                {
                    const uint32_t step((rem >= 8u) ? 8u : rem);
                    const uint32_t validMask((8u == step) ? 0xFFu : ((1u << step) - 1u));

                    const __m256 hx(_mm256_loadu_ps(bvhX + base));
                    const __m256 hy(_mm256_loadu_ps(bvhY + base));
                    const __m256 hz(_mm256_loadu_ps(bvhZ + base));

                    const __m256 dx(_mm256_sub_ps(vQx, hx));
                    const __m256 dy(_mm256_sub_ps(vQy, hy));
                    const __m256 dz(_mm256_sub_ps(vQz, hz));
                    const __m256 d2(_mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                        _mm256_mul_ps(dz, dz)));

                    __m256 cmp(_mm256_cmp_ps(d2, vLimit, _CMP_LE_OQ));
                    if (!fullInCube)
                    {
                        const __m256 inCube(_mm256_and_ps(
                            _mm256_and_ps(_mm256_cmp_ps(hx, vLoX, _CMP_GE_OQ), _mm256_cmp_ps(hx, vHiX, _CMP_LE_OQ)),
                            _mm256_and_ps(
                                _mm256_and_ps(_mm256_cmp_ps(hy, vLoY, _CMP_GE_OQ), _mm256_cmp_ps(hy, vHiY, _CMP_LE_OQ)),
                                _mm256_and_ps(_mm256_cmp_ps(hz, vLoZ, _CMP_GE_OQ), _mm256_cmp_ps(hz, vHiZ, _CMP_LE_OQ)))));
                        cmp = _mm256_and_ps(cmp, inCube);
                    }
                    if (knownParentIdx < 0)
                    {
                        const __m256i vOrig(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bvhOrigCluster + base)));
                        const __m256 notSelf(_mm256_castsi256_ps(_mm256_xor_si256(_mm256_cmpeq_epi32(vOrig, vIndex), vAllOnes256)));
                        cmp = _mm256_and_ps(cmp, notSelf);
                    }

                    unsigned int mask(static_cast<unsigned int>(_mm256_movemask_ps(cmp)) & validMask);
                    if (0u != mask)
                    {
                        alignas(32) float d2Arr[8];
                        _mm256_store_ps(d2Arr, d2);
                        do
                        {
                            const int lane(__builtin_ctz(mask));
                            mask &= (mask - 1u);

                            const float distanceSquared(d2Arr[lane]);
                            if ((distanceSquared > maxAcceptDistSq) && (distanceSquared > minDistanceSquared))
                                continue;

                            const uint32_t posIdx(base + static_cast<uint32_t>(lane));
                            uint32_t parentIdx;
                            if (knownParentIdx >= 0)
                            {
                                parentIdx = static_cast<uint32_t>(knownParentIdx);
                            }
                            else
                            {
                                parentIdx = this->FindRootCluster(bvhOrigCluster[posIdx]);
                                if ((parentIdx == index) || (0u == m_canBeParent[parentIdx]))
                                    continue;
                            }

                            const uint32_t hitIdxJ(bvhHitIdx[posIdx]);
                            const float clusterEnergyJ(m_clusterHadEnergy[parentIdx]);

                            if ((distanceSquared < minDistanceSquared) ||
                                ((distanceSquared == minDistanceSquared) && (clusterEnergyJ > bestParentClusterEnergy)))
                            {
                                minDistanceSquared = distanceSquared;
                                bestParentClusterEnergy = clusterEnergyJ;
                                bestParentIndex = static_cast<int>(parentIdx);
                                bestHitIdxForThisI = static_cast<int32_t>(hitIdxJ);
                                if (distanceSquared < currentMaxDist2Limit)
                                {
                                    currentMaxDist2Limit = distanceSquared;
                                    vLimit = _mm256_set1_ps(currentMaxDist2Limit);
                                    limitShrank = true;
                                }
                            }
                            else if ((distanceSquared == minDistanceSquared) &&
                                     (clusterEnergyJ == bestParentClusterEnergy) &&
                                     (bestHitIdxForThisI >= 0) &&
                                     (*m_allHits[hitIdxJ] < *m_allHits[static_cast<size_t>(bestHitIdxForThisI)]))
                            {
                                bestParentIndex = static_cast<int>(parentIdx);
                                bestHitIdxForThisI = static_cast<int32_t>(hitIdxJ);
                            }
                        }
                        while (0u != mask);
                    }

                    base += step;
                    rem -= step;
                }
            };

            if (useGatheredLeaves)
            {
                const __m128 vQ4(_mm_setr_ps(qx, qy, qz, 0.f));
                const __m128 vCubeLo4(_mm_setr_ps(loX, loY, loZ, 0.f));
                const __m128 vCubeHi4(_mm_setr_ps(hiX, hiY, hiZ, 0.f));
                const CandLeaf *const leavesPtr(m_candLeaves.data());
                const size_t nCandLeaves(m_candLeaves.size());

                for (size_t li = 0u; li < nCandLeaves; ++li)
                {
                    const CandLeaf &cl(leavesPtr[li]);
                    const SoftBVHNode &ln(bvhNodes[cl.nodeIdx]);
                    const __m128 lMin4(_mm_loadu_ps(&ln.minX));
                    const __m128 lMax4(_mm_loadu_ps(&ln.maxX));
                    if (0x7 != (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(lMax4, vCubeLo4), _mm_cmple_ps(lMin4, vCubeHi4))) & 0x7))
                        continue;

                    const __m128 dL(_mm_max_ps(vZero4, _mm_max_ps(_mm_sub_ps(lMin4, vQ4), _mm_sub_ps(vQ4, lMax4))));
                    const __m128 dL2(_mm_mul_ps(dL, dL));
                    const float dSqL((_mm_cvtss_f32(dL2) + _mm_cvtss_f32(_mm_shuffle_ps(dL2, dL2, 1))) + _mm_cvtss_f32(_mm_movehl_ps(dL2, dL2)));
                    if (dSqL > (currentMaxDist2Limit * 1.0001f + 1.e-3f))
                        continue;

                    const bool fc(0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(lMin4, vCubeLo4), _mm_cmple_ps(lMax4, vCubeHi4))) & 0x7));
                    evalLeafRange(ln.leftOrStart, ln.count, fc, cl.knownParent);
                }
            }
            else if (useBvh)
            {
                int32_t rootKnownParent(-1);
                const int32_t rootU(bvhUniformCluster[0]);
                if (rootU >= 0)
                {
                    const uint32_t uRoot(this->FindRootCluster(static_cast<uint32_t>(rootU)));
                    if ((uRoot == index) || (0u == m_canBeParent[uRoot]))
                        continue;
                    rootKnownParent = static_cast<int32_t>(uRoot);
                }

                const __m128 vQ4(_mm_setr_ps(qx, qy, qz, 0.f));
                const __m128 vCubeLo4(_mm_setr_ps(loX, loY, loZ, 0.f));
                const __m128 vCubeHi4(_mm_setr_ps(hiX, hiY, hiZ, 0.f));

                const SoftBVHNode &root(bvhNodes[0]);
                const __m128 rMin4(_mm_loadu_ps(&root.minX));
                const __m128 rMax4(_mm_loadu_ps(&root.maxX));
                const int rootInterMask(_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(rMax4, vCubeLo4), _mm_cmple_ps(rMin4, vCubeHi4))));
                if (0x7 == (rootInterMask & 0x7))
                {
                    const __m128 rd(_mm_max_ps(vZero4, _mm_max_ps(_mm_sub_ps(rMin4, vQ4), _mm_sub_ps(vQ4, rMax4))));
                    const __m128 rd2(_mm_mul_ps(rd, rd));
                    const float rootDistSq((_mm_cvtss_f32(rd2) + _mm_cvtss_f32(_mm_shuffle_ps(rd2, rd2, 1))) +
                                           _mm_cvtss_f32(_mm_movehl_ps(rd2, rd2)));

                    if (!(rootDistSq > (currentMaxDist2Limit * 1.0001f + 1e-3f)))
                    {
                        const uint32_t rootFC((0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(rMin4, vCubeLo4), _mm_cmple_ps(rMax4, vCubeHi4))) & 0x7)) ? 1u : 0u);
                        int sp(0);
                        qStack[sp++] = QueryFrame{0u, rootFC, rootKnownParent, rootDistSq};

                        while (sp > 0)
                        {
                            const QueryFrame cur(qStack[--sp]);
                            if (cur.distSq > (currentMaxDist2Limit * 1.0001f + 1e-3f))
                                continue;

                            const SoftBVHNode &nd(bvhNodes[cur.nodeIdx]);
                            if (nd.count > 0u)
                            {
                                evalLeafRange(nd.leftOrStart, nd.count, 0u != cur.fullInCube, cur.knownParent);
                                continue;
                            }

                            const float limitWithSlack(currentMaxDist2Limit * 1.0001f + 1e-3f);
                            const uint32_t leftIdx(nd.leftOrStart);
                            const uint32_t rightIdx(leftIdx + 1u);

                            int32_t kpL(cur.knownParent);
                            bool passL(true);
                            if (kpL < 0)
                            {
                                const int32_t uL(bvhUniformCluster[leftIdx]);
                                if (uL >= 0)
                                {
                                    const uint32_t uRootL(this->FindRootCluster(static_cast<uint32_t>(uL)));
                                    if ((uRootL == index) || (0u == m_canBeParent[uRootL]))
                                        passL = false;
                                    else
                                        kpL = static_cast<int32_t>(uRootL);
                                }
                            }

                            uint32_t fcL(cur.fullInCube);
                            float dSqL(0.f);
                            if (passL)
                            {
                                const SoftBVHNode &ln(bvhNodes[leftIdx]);
                                const __m128 lMin4(_mm_loadu_ps(&ln.minX));
                                const __m128 lMax4(_mm_loadu_ps(&ln.maxX));
                                if (0u == fcL)
                                {
                                    passL = (0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(lMax4, vCubeLo4), _mm_cmple_ps(lMin4, vCubeHi4))) & 0x7));
                                    if (passL)
                                        fcL = (0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(lMin4, vCubeLo4), _mm_cmple_ps(lMax4, vCubeHi4))) & 0x7)) ? 1u : 0u;
                                }
                                if (passL)
                                {
                                    const __m128 dL(_mm_max_ps(vZero4, _mm_max_ps(_mm_sub_ps(lMin4, vQ4), _mm_sub_ps(vQ4, lMax4))));
                                    const __m128 dL2(_mm_mul_ps(dL, dL));
                                    dSqL = (_mm_cvtss_f32(dL2) + _mm_cvtss_f32(_mm_shuffle_ps(dL2, dL2, 1))) + _mm_cvtss_f32(_mm_movehl_ps(dL2, dL2));
                                    passL = !(dSqL > limitWithSlack);
                                }
                            }

                            int32_t kpR(cur.knownParent);
                            bool passR(true);
                            if (kpR < 0)
                            {
                                const int32_t uR(bvhUniformCluster[rightIdx]);
                                if (uR >= 0)
                                {
                                    const uint32_t uRootR(this->FindRootCluster(static_cast<uint32_t>(uR)));
                                    if ((uRootR == index) || (0u == m_canBeParent[uRootR]))
                                        passR = false;
                                    else
                                        kpR = static_cast<int32_t>(uRootR);
                                }
                            }

                            uint32_t fcR(cur.fullInCube);
                            float dSqR(0.f);
                            if (passR)
                            {
                                const SoftBVHNode &rn(bvhNodes[rightIdx]);
                                const __m128 rMin4c(_mm_loadu_ps(&rn.minX));
                                const __m128 rMax4c(_mm_loadu_ps(&rn.maxX));
                                if (0u == fcR)
                                {
                                    passR = (0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(rMax4c, vCubeLo4), _mm_cmple_ps(rMin4c, vCubeHi4))) & 0x7));
                                    if (passR)
                                        fcR = (0x7 == (_mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(rMin4c, vCubeLo4), _mm_cmple_ps(rMax4c, vCubeHi4))) & 0x7)) ? 1u : 0u;
                                }
                                if (passR)
                                {
                                    const __m128 dR(_mm_max_ps(vZero4, _mm_max_ps(_mm_sub_ps(rMin4c, vQ4), _mm_sub_ps(vQ4, rMax4c))));
                                    const __m128 dR2(_mm_mul_ps(dR, dR));
                                    dSqR = (_mm_cvtss_f32(dR2) + _mm_cvtss_f32(_mm_shuffle_ps(dR2, dR2, 1))) + _mm_cvtss_f32(_mm_movehl_ps(dR2, dR2));
                                    passR = !(dSqR > limitWithSlack);
                                }
                            }

                            if (passL && passR)
                            {
                                if (dSqL < dSqR)
                                {
                                    qStack[sp++] = QueryFrame{rightIdx, fcR, kpR, dSqR};
                                    qStack[sp++] = QueryFrame{leftIdx, fcL, kpL, dSqL};
                                }
                                else
                                {
                                    qStack[sp++] = QueryFrame{leftIdx, fcL, kpL, dSqL};
                                    qStack[sp++] = QueryFrame{rightIdx, fcR, kpR, dSqR};
                                }
                            }
                            else if (passL)
                            {
                                qStack[sp++] = QueryFrame{leftIdx, fcL, kpL, dSqL};
                            }
                            else if (passR)
                            {
                                qStack[sp++] = QueryFrame{rightIdx, fcR, kpR, dSqR};
                            }
                        }
                    }
                }
            }
            else
            {
                evalLeafRange(0u, nInsertedTreeNodes, false, -1);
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
                if (bestParentIndex > static_cast<int>(index))
                    photonIdPending[static_cast<size_t>(bestParentIndex)] = 1u;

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
