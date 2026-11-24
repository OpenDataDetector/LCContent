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
    inline float PointToBoxDistSq(const float qx, const float qy, const float qz,
        const float minX, const float minY, const float minZ,
        const float maxX, const float maxY, const float maxZ)
    {
        const float dx((qx < minX) ? (minX - qx) : ((qx > maxX) ? (qx - maxX) : 0.f));
        const float dy((qy < minY) ? (minY - qy) : ((qy > maxY) ? (qy - maxY) : 0.f));
        const float dz((qz < minZ) ? (minZ - qz) : ((qz > maxZ) ? (qz - maxZ) : 0.f));
        return ((dx * dx) + (dy * dy)) + (dz * dz);
    }

    inline bool PassesCosCutFast(const CartesianVector &hitExpDir, const float hitExpDirMagSq,
        const CartesianVector &initialDir, const float initialDirMagSq, const float minCosOpeningAngle)
    {
        const float magnitudesSquared(hitExpDirMagSq * initialDirMagSq);
        if (magnitudesSquared < std::numeric_limits<float>::epsilon())
            throw StatusCodeException(STATUS_CODE_NOT_INITIALIZED);

        if (0.f == minCosOpeningAngle)
        {
            const float dot(hitExpDir.GetDotProduct(initialDir));
            if (dot < -1.e-30f)
                return false;
            if (dot > 1.e-30f)
                return true;
        }
        return !(hitExpDir.GetCosOpeningAngle(initialDir) < minCosOpeningAngle);
    }

    inline float EvaluateDistanceToHost(const CartesianVector *const centroids, const uint32_t centroidCount,
        const Cluster *const pCluster, const CartesianVector &initialDir, const float initialDirMagSq,
        const CartesianVector &hitPosition, const CartesianVector &hitExpDir, const float hitExpDirMagSq,
        const float minCosOpeningAngle, const float maxAllowedDistSqSlack)
    {
        if (0u == centroidCount)
        {
            (void) hitExpDir.GetCosOpeningAngle(pCluster->GetInitialDirection());
            return std::numeric_limits<float>::max();
        }

        if (!PassesCosCutFast(hitExpDir, hitExpDirMagSq, initialDir, initialDirMagSq, minCosOpeningAngle))
            return std::numeric_limits<float>::max();

        float minDistanceSquared(std::numeric_limits<float>::max());

        for (uint32_t i = 0u; i < centroidCount; ++i)
        {
            const float distanceSquared((centroids[i] - hitPosition).GetMagnitudeSquared());
            if (distanceSquared < minDistanceSquared)
                minDistanceSquared = distanceSquared;
        }

        if (minDistanceSquared > maxAllowedDistSqSlack)
            return std::numeric_limits<float>::max();

        return std::sqrt(minDistanceSquared);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void IsolatedHitMergingAlgorithm::EnsureHostCentroids(HostClusterRecord &hInfo)
{
    if (0u != hInfo.centroidsReady)
        return;

    hInfo.centroidsReady = 1u;
    const Cluster *const pCluster(hInfo.pCluster);
    const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
    if (ohl.empty())
        return;

    hInfo.initialDir = pCluster->GetInitialDirection();
    hInfo.initialDirMagSq = hInfo.initialDir.GetMagnitudeSquared();
    const uint32_t startOffset(static_cast<uint32_t>(m_centroidsPool.size()));
    hInfo.centroidOffset = startOffset;

    float minX(std::numeric_limits<float>::max());
    float minY(std::numeric_limits<float>::max());
    float minZ(std::numeric_limits<float>::max());
    float maxX(-std::numeric_limits<float>::max());
    float maxY(-std::numeric_limits<float>::max());
    float maxZ(-std::numeric_limits<float>::max());

    for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
    {
        const CartesianVector c(pCluster->GetCentroid(iter->first));
        m_centroidsPool.push_back(c);
        const float cx(c.GetX()), cy(c.GetY()), cz(c.GetZ());
        if (cx < minX) minX = cx;
        if (cy < minY) minY = cy;
        if (cz < minZ) minZ = cz;
        if (cx > maxX) maxX = cx;
        if (cy > maxY) maxY = cy;
        if (cz > maxZ) maxZ = cz;
    }

    hInfo.centroidCount = static_cast<uint32_t>(m_centroidsPool.size()) - startOffset;
    hInfo.minX = minX;
    hInfo.minY = minY;
    hInfo.minZ = minZ;
    hInfo.maxX = maxX;
    hInfo.maxY = maxY;
    hInfo.maxZ = maxZ;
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

    const bool singleCurrentListOnly(m_shouldUseCurrentClusterList && m_additionalClusterListNames.empty());
    bool hasSmallInputCluster(false);
    for (ClusterList::const_iterator iter = pInputClusterList->begin(), iterEnd = pInputClusterList->end(); iter != iterEnd; ++iter)
    {
        if ((*iter)->GetNCaloHits() <= m_minHitsInCluster)
        {
            hasSmallInputCluster = true;
            break;
        }
    }

    if (singleCurrentListOnly && !hasSmallInputCluster)
    {
        if (pInputClusterList->empty())
            return STATUS_CODE_SUCCESS;

        const CaloHitList *pCaloHitList = NULL;
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pCaloHitList));

        m_availableIsolatedHits.clear();
        for (CaloHitList::const_iterator hitIterI = pCaloHitList->begin(), hitIterIEnd = pCaloHitList->end(); hitIterI != hitIterIEnd; ++hitIterI)
        {
            const CaloHit *const pCaloHit(*hitIterI);
            if (pCaloHit->IsIsolated() && PandoraContentApi::IsAvailable(*this, pCaloHit))
                m_availableIsolatedHits.push_back(pCaloHit);
        }

        if (m_availableIsolatedHits.empty())
            return STATUS_CODE_SUCCESS;
    }

    m_clusterVector.clear();
    std::unordered_set<const Cluster *> inputClusterSet;

    if (singleCurrentListOnly)
    {
        m_clusterVector.assign(pInputClusterList->begin(), pInputClusterList->end());
    }
    else
    {
        inputClusterSet.insert(pInputClusterList->begin(), pInputClusterList->end());

        if (m_shouldUseCurrentClusterList)
            m_clusterVector.insert(m_clusterVector.end(), pInputClusterList->begin(), pInputClusterList->end());

        for (StringVector::const_iterator iter = m_additionalClusterListNames.begin(), iterEnd = m_additionalClusterListNames.end(); iter != iterEnd; ++iter)
        {
            const ClusterList *pClusterList = NULL;

            if (STATUS_CODE_SUCCESS == PandoraContentApi::GetList(*this, *iter, pClusterList))
            {
                m_clusterVector.insert(m_clusterVector.end(), pClusterList->begin(), pClusterList->end());
            }
            else
            {
                std::cout << "IsolatedHitMergingAlgorithm: Failed to obtain cluster list " << *iter << std::endl;
            }
        }
    }

    if (m_clusterVector.empty())
        return STATUS_CODE_SUCCESS;

    std::sort(m_clusterVector.begin(), m_clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const size_t nClusters(m_clusterVector.size());
    m_centroidsPool.clear();
    m_hostInfos.resize(nClusters);

    size_t nSmallRecombHits(0u);
    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(m_clusterVector[k]);
        const unsigned int nH(pClu->GetNCaloHits());
        const uint8_t inInp(singleCurrentListOnly ? 1u : ((inputClusterSet.find(pClu) != inputClusterSet.end()) ? 1u : 0u));
        if ((0u != inInp) && (nH <= m_minHitsInCluster))
            nSmallRecombHits += nH;

        HostClusterRecord rec;
        rec.pCluster = pClu;
        rec.nCaloHits = nH;
        rec.inInputList = inInp;
        m_hostInfos[k] = rec;
    }

    bool gridBuilt(false);
    bool gridEmpty(false);
    float gridOrigX(0.f), gridOrigY(0.f), gridOrigZ(0.f), invGridCell(1.f);
    int gridNx(0), gridNy(0), gridNz(0);

    auto ensureHostGrid = [&]()
    {
        if (gridBuilt)
            return;
        gridBuilt = true;

        float gMinX(std::numeric_limits<float>::max());
        float gMinY(std::numeric_limits<float>::max());
        float gMinZ(std::numeric_limits<float>::max());
        float gMaxX(-std::numeric_limits<float>::max());
        float gMaxY(-std::numeric_limits<float>::max());
        float gMaxZ(-std::numeric_limits<float>::max());
        bool anyWithCentroids(false);

        for (size_t k = 0; k < nClusters; ++k)
        {
            HostClusterRecord &h(m_hostInfos[k]);
            if (NULL == h.pCluster)
                continue;
            this->EnsureHostCentroids(h);
            if (h.centroidCount > 0u)
            {
                if (h.minX < gMinX) gMinX = h.minX;
                if (h.minY < gMinY) gMinY = h.minY;
                if (h.minZ < gMinZ) gMinZ = h.minZ;
                if (h.maxX > gMaxX) gMaxX = h.maxX;
                if (h.maxY > gMaxY) gMaxY = h.maxY;
                if (h.maxZ > gMaxZ) gMaxZ = h.maxZ;
                anyWithCentroids = true;
            }
        }

        if (!anyWithCentroids)
        {
            gridEmpty = true;
            return;
        }

        const float pad(m_maxRecombinationDistance * 1.0002f + 2e-2f);
        gridOrigX = gMinX - pad - 1.f;
        gridOrigY = gMinY - pad - 1.f;
        gridOrigZ = gMinZ - pad - 1.f;
        const float spanX((gMaxX + pad + 1.f) - gridOrigX);
        const float spanY((gMaxY + pad + 1.f) - gridOrigY);
        const float spanZ((gMaxZ + pad + 1.f) - gridOrigZ);
        const float maxSpan(std::max(spanX, std::max(spanY, spanZ)));
        const float cellSize(std::max(pad + 1.f, (maxSpan / 46.f) + 1.f));
        invGridCell = 1.f / cellSize;

        gridNx = std::max(1, std::min(48, static_cast<int>(std::floor(spanX * invGridCell)) + 1));
        gridNy = std::max(1, std::min(48, static_cast<int>(std::floor(spanY * invGridCell)) + 1));
        gridNz = std::max(1, std::min(48, static_cast<int>(std::floor(spanZ * invGridCell)) + 1));

        const size_t totalCells(static_cast<size_t>(gridNx * gridNy * gridNz));
        if (m_gridCells.size() < totalCells)
            m_gridCells.resize(totalCells);
        for (size_t ti = 0, tiEnd = m_touchedGridCells.size(); ti < tiEnd; ++ti)
            m_gridCells[m_touchedGridCells[ti]].clear();
        m_touchedGridCells.clear();

        // Populate cells in strictly ascending j order so every cell's candidate list is pre-sorted with zero duplicates
        for (uint32_t j = 0u; j < static_cast<uint32_t>(nClusters); ++j)
        {
            const HostClusterRecord &h(m_hostInfos[j]);
            if ((NULL == h.pCluster) || (0u == h.centroidCount))
                continue;

            int ix0(static_cast<int>((h.minX - pad - gridOrigX) * invGridCell));
            int iy0(static_cast<int>((h.minY - pad - gridOrigY) * invGridCell));
            int iz0(static_cast<int>((h.minZ - pad - gridOrigZ) * invGridCell));
            int ix1(static_cast<int>((h.maxX + pad - gridOrigX) * invGridCell));
            int iy1(static_cast<int>((h.maxY + pad - gridOrigY) * invGridCell));
            int iz1(static_cast<int>((h.maxZ + pad - gridOrigZ) * invGridCell));

            if (ix0 < 0) ix0 = 0; else if (ix0 >= gridNx) ix0 = gridNx - 1;
            if (iy0 < 0) iy0 = 0; else if (iy0 >= gridNy) iy0 = gridNy - 1;
            if (iz0 < 0) iz0 = 0; else if (iz0 >= gridNz) iz0 = gridNz - 1;
            if (ix1 < 0) ix1 = 0; else if (ix1 >= gridNx) ix1 = gridNx - 1;
            if (iy1 < 0) iy1 = 0; else if (iy1 >= gridNy) iy1 = gridNy - 1;
            if (iz1 < 0) iz1 = 0; else if (iz1 >= gridNz) iz1 = gridNz - 1;

            for (int iz = iz0; iz <= iz1; ++iz)
            {
                for (int iy = iy0; iy <= iy1; ++iy)
                {
                    const size_t rowBase(static_cast<size_t>((iz * gridNy + iy) * gridNx));
                    for (int ix = ix0; ix <= ix1; ++ix)
                    {
                        const uint32_t cid(static_cast<uint32_t>(rowBase + static_cast<size_t>(ix)));
                        std::vector<uint32_t> &cellVec(m_gridCells[cid]);
                        if (cellVec.empty())
                            m_touchedGridCells.push_back(cid);
                        cellVec.push_back(j);
                    }
                }
            }
        }
    };

    // FIRST PART - find "small" clusters, below threshold number of calo hits, delete them and associate hits with other clusters
    if (hasSmallInputCluster)
    {
        const bool useGridPart1((nClusters >= 64u) && (nSmallRecombHits >= 8u));
        if (useGridPart1)
            ensureHostGrid();

        CaloHitList caloHitList;
        for (size_t i = 0; i < nClusters; ++i)
        {
            HostClusterRecord &delInfo(m_hostInfos[i]);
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
                const CartesianVector &hitExpDir(pCaloHit->GetExpectedDirection());
                const float hitExpDirMagSq(hitExpDir.GetMagnitudeSquared());
                const float hx(hitPos.GetX()), hy(hitPos.GetY()), hz(hitPos.GetZ());

                const Cluster *pBestHostCluster(NULL);
                float bestHostClusterEnergy(0.f);
                float minDistance(m_maxRecombinationDistance);
                float boxSlack(minDistance * 1.0001f + 1e-2f);
                float boxSlackSq(boxSlack * boxSlack);
                float evalSlack(minDistance * 1.0001f + 1e-3f);
                float evalSlackSq(evalSlack * evalSlack);

                if (useGridPart1)
                {
                    if (!gridEmpty && (hx >= gridOrigX) && (hy >= gridOrigY) && (hz >= gridOrigZ))
                    {
                        const int ix(static_cast<int>((hx - gridOrigX) * invGridCell));
                        const int iy(static_cast<int>((hy - gridOrigY) * invGridCell));
                        const int iz(static_cast<int>((hz - gridOrigZ) * invGridCell));
                        if ((ix < gridNx) && (iy < gridNy) && (iz < gridNz))
                        {
                            const std::vector<uint32_t> &cands(m_gridCells[static_cast<size_t>((iz * gridNy + iy) * gridNx + ix)]);
                            const CartesianVector *const poolBase(m_centroidsPool.data());
                            for (size_t ci = 0, ciEnd = cands.size(); ci < ciEnd; ++ci)
                            {
                                const HostClusterRecord &hInfo(m_hostInfos[cands[ci]]);
                                const Cluster *const pNewHostCluster(hInfo.pCluster);
                                if ((NULL == pNewHostCluster) || (hInfo.nCaloHits < nCaloHits))
                                    continue;

                                if (PointToBoxDistSq(hx, hy, hz, hInfo.minX, hInfo.minY, hInfo.minZ, hInfo.maxX, hInfo.maxY, hInfo.maxZ) > boxSlackSq)
                                    continue;

                                const float distance(EvaluateDistanceToHost(poolBase + hInfo.centroidOffset, hInfo.centroidCount,
                                    pNewHostCluster, hInfo.initialDir, hInfo.initialDirMagSq, hitPos, hitExpDir, hitExpDirMagSq,
                                    m_minCosOpeningAngle, evalSlackSq));
                                if (distance > minDistance)
                                    continue;

                                const float hostClusterEnergy(pNewHostCluster->GetHadronicEnergy());
                                if ((distance < minDistance) || ((distance == minDistance) && (hostClusterEnergy > bestHostClusterEnergy)))
                                {
                                    minDistance = distance;
                                    boxSlack = minDistance * 1.0001f + 1e-2f;
                                    boxSlackSq = boxSlack * boxSlack;
                                    evalSlack = minDistance * 1.0001f + 1e-3f;
                                    evalSlackSq = evalSlack * evalSlack;
                                    pBestHostCluster = pNewHostCluster;
                                    bestHostClusterEnergy = hostClusterEnergy;
                                }
                            }
                        }
                    }
                }
                else
                {
                    for (size_t j = 0; j < nClusters; ++j)
                    {
                        HostClusterRecord &hInfo(m_hostInfos[j]);
                        const Cluster *const pNewHostCluster(hInfo.pCluster);

                        if ((NULL == pNewHostCluster) || (hInfo.nCaloHits < nCaloHits))
                            continue;

                        this->EnsureHostCentroids(hInfo);
                        if (0u == hInfo.centroidCount)
                            continue;

                        if (PointToBoxDistSq(hx, hy, hz, hInfo.minX, hInfo.minY, hInfo.minZ, hInfo.maxX, hInfo.maxY, hInfo.maxZ) > boxSlackSq)
                            continue;

                        const float distance(EvaluateDistanceToHost(m_centroidsPool.data() + hInfo.centroidOffset, hInfo.centroidCount,
                            pNewHostCluster, hInfo.initialDir, hInfo.initialDirMagSq, hitPos, hitExpDir, hitExpDirMagSq,
                            m_minCosOpeningAngle, evalSlackSq));
                        if (distance > minDistance)
                            continue;

                        const float hostClusterEnergy(pNewHostCluster->GetHadronicEnergy());

                        if ((distance < minDistance) || ((distance == minDistance) && (hostClusterEnergy > bestHostClusterEnergy)))
                        {
                            minDistance = distance;
                            boxSlack = minDistance * 1.0001f + 1e-2f;
                            boxSlackSq = boxSlack * boxSlack;
                            evalSlack = minDistance * 1.0001f + 1e-3f;
                            evalSlackSq = evalSlack * evalSlack;
                            pBestHostCluster = pNewHostCluster;
                            bestHostClusterEnergy = hostClusterEnergy;
                        }
                    }
                }

                if (NULL != pBestHostCluster)
                {
                    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddIsolatedToCluster(*this, pBestHostCluster, pCaloHit));
                }
            }
        }
    }

    bool anyLiveHost(false);
    for (size_t k = 0; k < nClusters; ++k)
    {
        if (NULL != m_hostInfos[k].pCluster)
        {
            anyLiveHost = true;
            break;
        }
    }

    if (!anyLiveHost)
        return STATUS_CODE_SUCCESS;

    // SECOND PART - check available isolated hits BEFORE computing EnsureHostCentroids() on remaining host clusters
    if (!singleCurrentListOnly || hasSmallInputCluster)
    {
        const CaloHitList *pCaloHitList = NULL;
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pCaloHitList));

        m_availableIsolatedHits.clear();
        for (CaloHitList::const_iterator hitIterI = pCaloHitList->begin(), hitIterIEnd = pCaloHitList->end(); hitIterI != hitIterIEnd; ++hitIterI)
        {
            const CaloHit *const pCaloHit(*hitIterI);
            if (pCaloHit->IsIsolated() && PandoraContentApi::IsAvailable(*this, pCaloHit))
                m_availableIsolatedHits.push_back(pCaloHit);
        }
    }

    if (m_availableIsolatedHits.empty())
        return STATUS_CODE_SUCCESS;

    const bool useGridPart2(gridBuilt || ((nClusters >= 64u) && (m_availableIsolatedHits.size() >= 8u)));
    if (useGridPart2)
    {
        ensureHostGrid();
    }
    else
    {
        for (size_t k = 0; k < nClusters; ++k)
        {
            if (NULL != m_hostInfos[k].pCluster)
                this->EnsureHostCentroids(m_hostInfos[k]);
        }
    }

    const CartesianVector *const poolBase(m_centroidsPool.data());

    for (size_t hi = 0, hiEnd = m_availableIsolatedHits.size(); hi < hiEnd; ++hi)
    {
        const CaloHit *const pCaloHit(m_availableIsolatedHits[hi]);
        const CartesianVector &hitPos(pCaloHit->GetPositionVector());
        const CartesianVector &hitExpDir(pCaloHit->GetExpectedDirection());
        const float hitExpDirMagSq(hitExpDir.GetMagnitudeSquared());
        const float hx(hitPos.GetX()), hy(hitPos.GetY()), hz(hitPos.GetZ());

        const Cluster *pBestHostCluster(NULL);
        float bestHostClusterEnergy(0.f);
        float minDistance(m_maxRecombinationDistance);
        float boxSlack(minDistance * 1.0001f + 1e-2f);
        float boxSlackSq(boxSlack * boxSlack);
        float evalSlack(minDistance * 1.0001f + 1e-3f);
        float evalSlackSq(evalSlack * evalSlack);

        if (useGridPart2)
        {
            if (!gridEmpty && (hx >= gridOrigX) && (hy >= gridOrigY) && (hz >= gridOrigZ))
            {
                const int ix(static_cast<int>((hx - gridOrigX) * invGridCell));
                const int iy(static_cast<int>((hy - gridOrigY) * invGridCell));
                const int iz(static_cast<int>((hz - gridOrigZ) * invGridCell));
                if ((ix < gridNx) && (iy < gridNy) && (iz < gridNz))
                {
                    const std::vector<uint32_t> &cands(m_gridCells[static_cast<size_t>((iz * gridNy + iy) * gridNx + ix)]);
                    for (size_t ci = 0, ciEnd = cands.size(); ci < ciEnd; ++ci)
                    {
                        const HostClusterRecord &hInfo(m_hostInfos[cands[ci]]);
                        const Cluster *const pCluster(hInfo.pCluster);
                        if (NULL == pCluster)
                            continue;

                        if (PointToBoxDistSq(hx, hy, hz, hInfo.minX, hInfo.minY, hInfo.minZ, hInfo.maxX, hInfo.maxY, hInfo.maxZ) > boxSlackSq)
                            continue;

                        const float distance(EvaluateDistanceToHost(poolBase + hInfo.centroidOffset, hInfo.centroidCount,
                            pCluster, hInfo.initialDir, hInfo.initialDirMagSq, hitPos, hitExpDir, hitExpDirMagSq,
                            m_minCosOpeningAngle, evalSlackSq));
                        if (distance > minDistance)
                            continue;

                        const float hostClusterEnergy(pCluster->GetHadronicEnergy());
                        if ((distance < minDistance) || ((distance == minDistance) && (hostClusterEnergy > bestHostClusterEnergy)))
                        {
                            minDistance = distance;
                            boxSlack = minDistance * 1.0001f + 1e-2f;
                            boxSlackSq = boxSlack * boxSlack;
                            evalSlack = minDistance * 1.0001f + 1e-3f;
                            evalSlackSq = evalSlack * evalSlack;
                            pBestHostCluster = pCluster;
                            bestHostClusterEnergy = hostClusterEnergy;
                        }
                    }
                }
            }
        }
        else
        {
            for (size_t j = 0; j < nClusters; ++j)
            {
                const HostClusterRecord &hInfo(m_hostInfos[j]);
                const Cluster *const pCluster(hInfo.pCluster);
                if ((NULL == pCluster) || (0u == hInfo.centroidCount))
                    continue;

                if (PointToBoxDistSq(hx, hy, hz, hInfo.minX, hInfo.minY, hInfo.minZ, hInfo.maxX, hInfo.maxY, hInfo.maxZ) > boxSlackSq)
                    continue;

                const float distance(EvaluateDistanceToHost(poolBase + hInfo.centroidOffset, hInfo.centroidCount,
                    pCluster, hInfo.initialDir, hInfo.initialDirMagSq, hitPos, hitExpDir, hitExpDirMagSq,
                    m_minCosOpeningAngle, evalSlackSq));
                if (distance > minDistance)
                    continue;

                const float hostClusterEnergy(pCluster->GetHadronicEnergy());

                if ((distance < minDistance) || ((distance == minDistance) && (hostClusterEnergy > bestHostClusterEnergy)))
                {
                    minDistance = distance;
                    boxSlack = minDistance * 1.0001f + 1e-2f;
                    boxSlackSq = boxSlack * boxSlack;
                    evalSlack = minDistance * 1.0001f + 1e-3f;
                    evalSlackSq = evalSlack * evalSlack;
                    pBestHostCluster = pCluster;
                    bestHostClusterEnergy = hostClusterEnergy;
                }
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
