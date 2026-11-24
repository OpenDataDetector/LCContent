/**
 *  @file   LCContent/src/LCTopologicalAssociation/BackscatteredTracksAlgorithm.cc
 * 
 *  @brief  Implementation of the backscattered tracks algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/FastClusterGeom.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTopologicalAssociation/BackscatteredTracksAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
    inline float GetFitDistanceToClosestHitFast(const CartesianVector &fitIntercept, const CartesianVector &fitDirection,
        const FastClusterGeom &pGeom, const unsigned int startLayer, const unsigned int endLayer)
    {
        if (startLayer > endLayer)
            throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

        const std::size_t nL(pGeom.m_layers.size());
        if (0U == nL)
            return std::numeric_limits<float>::max();

        const FastLayerSpan *const layers(&pGeom.m_layers[0]);
        std::size_t lo(0U), hi(nL);
        while (lo < hi)
        {
            const std::size_t mid(lo + ((hi - lo) >> 1U));
            if (layers[mid].m_pseudoLayer < startLayer)
                lo = mid + 1U;
            else
                hi = mid;
        }

        if ((lo >= nL) || (layers[lo].m_pseudoLayer > endLayer))
            return std::numeric_limits<float>::max();

        const float *const lx(&pGeom.m_lx[0]);
        const float *const ly(&pGeom.m_ly[0]);
        const float *const lz(&pGeom.m_lz[0]);

        bool distanceFound(false);
        float minDistanceSquared(std::numeric_limits<float>::max());

        for (std::size_t idx = lo; (idx < nL) && (layers[idx].m_pseudoLayer <= endLayer); ++idx)
        {
            const unsigned int endHit(layers[idx].m_start + layers[idx].m_count);
            for (unsigned int h = layers[idx].m_start; h < endHit; ++h)
            {
                const CartesianVector interceptDifference(CartesianVector(lx[h], ly[h], lz[h]) - fitIntercept);
                const float distanceSquared(interceptDifference.GetCrossProduct(fitDirection).GetMagnitudeSquared());

                if (distanceSquared < minDistanceSquared)
                {
                    minDistanceSquared = distanceSquared;
                    distanceFound = true;
                }
            }
        }

        return distanceFound ? std::sqrt(minDistanceSquared) : std::numeric_limits<float>::max();
    }
} // anonymous namespace

BackscatteredTracksAlgorithm::BackscatteredTracksAlgorithm() :
    m_canMergeMinMipFraction(0.7f),
    m_canMergeMaxRms(5.f),
    m_minCaloHitsPerCluster(6),
    m_fitToAllHitsRmsCut(10.f),
    m_nOuterFitExclusionLayers(2),
    m_nFitProjectionLayers(2),
    m_maxFitDistanceToClosestHit(30.f),
    m_maxCentroidDistance(100.f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode BackscatteredTracksAlgorithm::Run()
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
        if (ClusterHelper::CanMergeCluster(this->GetPandora(), *iter, m_canMergeMinMipFraction, m_canMergeMaxRms))
            m_clusterVector.push_back(*iter);
    }

    const size_t nClusters(m_clusterVector.size());
    if (nClusters < 2u)
        return STATUS_CODE_SUCCESS;

    std::sort(m_clusterVector.begin(), m_clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    if (m_geoms.size() < nClusters)
        m_geoms.resize(nClusters);
    m_hasGeom.assign(nClusters, 0u);
    if (m_spheres.size() < nClusters)
        m_spheres.resize(nClusters, std::make_pair(CartesianVector(0.f, 0.f, 0.f), 0.f));
    m_hasSphere.assign(nClusters, 0u);
    m_wasMerged.assign(nClusters, 0u);
    m_pStates.resize(nClusters);

    unsigned int maxOuterLayer(0u);
    for (size_t k = 0; k < nClusters; ++k)
    {
        const Cluster *const pClu(m_clusterVector[k]);
        const unsigned int inL(pClu->GetInnerPseudoLayer());
        const unsigned int outL(pClu->GetOuterPseudoLayer());
        m_pStates[k] = ParentState{inL, outL, 1u};
        if (outL > maxOuterLayer)
            maxOuterLayer = outL;
    }

    const bool useLayerIndex(nClusters >= 48u);
    if (useLayerIndex)
    {
        if (m_layerParents.size() <= maxOuterLayer)
            m_layerParents.resize(maxOuterLayer + 1u);
        for (unsigned int l = 0u; l <= maxOuterLayer; ++l)
            m_layerParents[l].clear();

        for (uint32_t j = 0u; j < static_cast<uint32_t>(nClusters); ++j)
        {
            const unsigned int inL(m_pStates[j].inner);
            const unsigned int outL(m_pStates[j].outer);
            if (outL <= (inL + 1u))
                continue;

            const OrderedCaloHitList &ohl(m_clusterVector[j]->GetOrderedCaloHitList());
            m_tmpLayerBoxes.clear();
            for (OrderedCaloHitList::const_iterator lit = ohl.begin(), litEnd = ohl.end(); lit != litEnd; ++lit)
            {
                if (lit->second->empty())
                    continue;
                LayerBox lb;
                lb.layer = lit->first;
                lb.minX = lb.minY = lb.minZ = std::numeric_limits<float>::max();
                lb.maxX = lb.maxY = lb.maxZ = -std::numeric_limits<float>::max();
                for (CaloHitList::const_iterator hit = lit->second->begin(), hitEnd = lit->second->end(); hit != hitEnd; ++hit)
                {
                    const CartesianVector &p((*hit)->GetPositionVector());
                    const float x(p.GetX()), y(p.GetY()), z(p.GetZ());
                    if (x < lb.minX) lb.minX = x;
                    if (y < lb.minY) lb.minY = y;
                    if (z < lb.minZ) lb.minZ = z;
                    if (x > lb.maxX) lb.maxX = x;
                    if (y > lb.maxY) lb.maxY = y;
                    if (z > lb.maxZ) lb.maxZ = z;
                }
                m_tmpLayerBoxes.push_back(lb);
            }

            const size_t nLB(m_tmpLayerBoxes.size());
            size_t bLo(0u);
            for (unsigned int l = inL + 1u; l < outL; ++l)
            {
                const unsigned int winLo((l > m_nFitProjectionLayers) ? (l - m_nFitProjectionLayers) : 0u);
                const unsigned int winHi(l + m_nFitProjectionLayers);
                while ((bLo < nLB) && (m_tmpLayerBoxes[bLo].layer < winLo))
                    ++bLo;

                if ((bLo >= nLB) || (m_tmpLayerBoxes[bLo].layer > winHi))
                    continue;

                float sMinX(m_tmpLayerBoxes[bLo].minX), sMinY(m_tmpLayerBoxes[bLo].minY), sMinZ(m_tmpLayerBoxes[bLo].minZ);
                float sMaxX(m_tmpLayerBoxes[bLo].maxX), sMaxY(m_tmpLayerBoxes[bLo].maxY), sMaxZ(m_tmpLayerBoxes[bLo].maxZ);
                for (size_t bi = bLo + 1u; (bi < nLB) && (m_tmpLayerBoxes[bi].layer <= winHi); ++bi)
                {
                    const LayerBox &lb(m_tmpLayerBoxes[bi]);
                    if (lb.minX < sMinX) sMinX = lb.minX;
                    if (lb.minY < sMinY) sMinY = lb.minY;
                    if (lb.minZ < sMinZ) sMinZ = lb.minZ;
                    if (lb.maxX > sMaxX) sMaxX = lb.maxX;
                    if (lb.maxY > sMaxY) sMaxY = lb.maxY;
                    if (lb.maxZ > sMaxZ) sMaxZ = lb.maxZ;
                }

                const float dx(sMaxX - sMinX), dy(sMaxY - sMinY), dz(sMaxZ - sMinZ);
                const SlabParentEntry entry = {
                    j,
                    0.5f * (sMinX + sMaxX),
                    0.5f * (sMinY + sMaxY),
                    0.5f * (sMinZ + sMaxZ),
                    0.5f * std::sqrt(dx * dx + dy * dy + dz * dz) * 1.0005f + 5.e-2f
                };
                m_layerParents[l].push_back(entry);
            }
        }
    }

    auto ensureSphere = [&](const size_t idx) -> const std::pair<CartesianVector, float> &
    {
        if (!m_hasSphere[idx])
        {
            float radius(0.f);
            const CartesianVector centre(ClusterHelper::GetClusterBoundingSphere(m_clusterVector[idx], radius));
            m_spheres[idx] = std::make_pair(centre, radius);
            m_hasSphere[idx] = 1u;
        }
        return m_spheres[idx];
    };

    auto ensureGeom = [&](const size_t idx) -> const FastClusterGeom &
    {
        if (m_hasGeom[idx] < 3u)
        {
            m_geoms[idx].Build(m_clusterVector[idx], false);
            m_hasGeom[idx] = 3u;
            m_spheres[idx] = std::make_pair(m_geoms[idx].m_sphereCentre, m_geoms[idx].m_sphereRadius);
            m_hasSphere[idx] = 1u;
        }
        return m_geoms[idx];
    };

    for (size_t i = 0; i < nClusters; ++i)
    {
        if (0u == m_pStates[i].active)
            continue;

        const Cluster *const pDaughterCluster(m_clusterVector[i]);

        if (pDaughterCluster->GetNCaloHits() < m_minCaloHitsPerCluster)
            continue;

        if (!pDaughterCluster->GetFitToAllHitsResult().IsFitSuccessful() || (pDaughterCluster->GetFitToAllHitsResult().GetRms() > m_fitToAllHitsRmsCut))
            continue;

        const unsigned int daughterInnerLayer(m_pStates[i].inner);
        const unsigned int daughterOuterLayer(m_pStates[i].outer);
        const unsigned int daughterOuterFitLayer((daughterOuterLayer > m_nOuterFitExclusionLayers) ? daughterOuterLayer - m_nOuterFitExclusionLayers : 0u);

        ClusterFitResult daughterClusterFitResult;
        if (STATUS_CODE_SUCCESS != ClusterFitHelper::FitLayers(pDaughterCluster, daughterInnerLayer, daughterOuterFitLayer, daughterClusterFitResult))
            continue;

        const CartesianVector &fitIntercept(daughterClusterFitResult.GetIntercept());
        const CartesianVector &fitDirection(daughterClusterFitResult.GetDirection());
        const float fix(fitIntercept.GetX()), fiy(fitIntercept.GetY()), fiz(fitIntercept.GetZ());
        const float fdx(fitDirection.GetX()), fdy(fitDirection.GetY()), fdz(fitDirection.GetZ());
        const std::pair<CartesianVector, float> &daughterSphere(ensureSphere(i));

        int bestParentIdx(-1);
        float bestParentClusterEnergy(0.f);
        float minFitDistanceToClosestHit(m_maxFitDistanceToClosestHit);

        const unsigned int fitProjectionInnerLayer((daughterOuterLayer > m_nFitProjectionLayers) ? daughterOuterLayer - m_nFitProjectionLayers : 0u);
        const unsigned int fitProjectionOuterLayer(daughterOuterLayer + m_nFitProjectionLayers);

        auto evalParentAfterCyl = [&](const size_t j)
        {
            const std::pair<CartesianVector, float> &parentSphere(ensureSphere(j));

            // 3D sphere-to-sphere prune BEFORE hit/centroid scans
            const float maxCentDist(m_maxCentroidDistance + daughterSphere.second + parentSphere.second + 1e-2f);
            if (daughterSphere.first.GetDistanceSquared(parentSphere.first) > (maxCentDist * maxCentDist))
                return;

            float fitDistanceToClosestHit(std::numeric_limits<float>::max());
            if (m_hasGeom[j] >= 2u)
            {
                const FastClusterGeom &parentGeom(ensureGeom(j));
                fitDistanceToClosestHit = GetFitDistanceToClosestHitFast(fitIntercept, fitDirection, parentGeom,
                    fitProjectionInnerLayer, fitProjectionOuterLayer);
            }
            else
            {
                ++m_hasGeom[j];
                fitDistanceToClosestHit = ClusterHelper::GetDistanceToClosestHit(daughterClusterFitResult, m_clusterVector[j],
                    fitProjectionInnerLayer, fitProjectionOuterLayer);
            }

            if (fitDistanceToClosestHit > minFitDistanceToClosestHit)
                return;

            const Cluster *const pParentCluster(m_clusterVector[j]);
            const float parentClusterEnergy(pParentCluster->GetHadronicEnergy());
            if ((fitDistanceToClosestHit == minFitDistanceToClosestHit) && !(parentClusterEnergy > bestParentClusterEnergy))
                return;

            float centroidDistance(std::numeric_limits<float>::max());
            if (STATUS_CODE_SUCCESS != ClusterHelper::GetDistanceToClosestCentroid(pParentCluster, pDaughterCluster, centroidDistance))
                return;

            if (centroidDistance > m_maxCentroidDistance)
                return;

            minFitDistanceToClosestHit = fitDistanceToClosestHit;
            bestParentIdx = static_cast<int>(j);
            bestParentClusterEnergy = parentClusterEnergy;
        };

        if (useLayerIndex)
        {
            if (daughterOuterLayer <= maxOuterLayer)
            {
                const std::vector<SlabParentEntry> &cands(m_layerParents[daughterOuterLayer]);
                for (size_t ci = 0, ciEnd = cands.size(); ci < ciEnd; ++ci)
                {
                    const SlabParentEntry &sp(cands[ci]);
                    const size_t j(static_cast<size_t>(sp.j));
                    const ParentState &ps(m_pStates[j]);
                    if ((0u == ps.active) || (i == j) || (ps.outer <= daughterOuterLayer) || (ps.inner >= daughterOuterLayer))
                        continue;

                    if (0u == m_wasMerged[j])
                    {
                        const float vx(sp.cx - fix), vy(sp.cy - fiy), vz(sp.cz - fiz);
                        const float cxp(vy * fdz - vz * fdy);
                        const float cyp(vz * fdx - vx * fdz);
                        const float czp(vx * fdy - vy * fdx);
                        const float maxCyl(minFitDistanceToClosestHit + sp.rad);
                        if ((cxp * cxp + cyp * cyp + czp * czp) > (maxCyl * maxCyl))
                            continue;
                    }
                    else
                    {
                        const std::pair<CartesianVector, float> &parentSphere(ensureSphere(j));
                        const float maxCylDist(minFitDistanceToClosestHit + parentSphere.second * 1.0001f + 1e-2f);
                        if ((parentSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                            continue;
                    }

                    evalParentAfterCyl(j);
                }
            }
        }
        else
        {
            for (size_t j = 0; j < nClusters; ++j)
            {
                const ParentState &ps(m_pStates[j]);
                if ((0u == ps.active) || (i == j) || (ps.outer <= daughterOuterLayer) || (ps.inner >= daughterOuterLayer))
                    continue;

                const std::pair<CartesianVector, float> &parentSphere(ensureSphere(j));
                const float maxCylDist(minFitDistanceToClosestHit + parentSphere.second * 1.0001f + 1e-2f);
                if ((parentSphere.first - fitIntercept).GetCrossProduct(fitDirection).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                    continue;

                evalParentAfterCyl(j);
            }
        }

        if (bestParentIdx >= 0)
        {
            const size_t bp(static_cast<size_t>(bestParentIdx));
            const Cluster *const pBestParentCluster(m_clusterVector[bp]);
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            m_clusterVector[i] = NULL;
            m_pStates[i].active = 0u;

            m_hasGeom[bp] = 0u;
            m_hasSphere[bp] = 0u;
            m_wasMerged[bp] = 1u;
            const uint8_t canStillMerge(ClusterHelper::CanMergeCluster(this->GetPandora(), pBestParentCluster,
                m_canMergeMinMipFraction, m_canMergeMaxRms) ? 1u : 0u);
            const unsigned int newInner(pBestParentCluster->GetInnerPseudoLayer());
            const unsigned int newOuter(pBestParentCluster->GetOuterPseudoLayer());
            m_pStates[bp] = ParentState{newInner, newOuter, canStillMerge};

            if (useLayerIndex && (0u != canStillMerge) && (newOuter > (newInner + 1u)))
            {
                if (newOuter > maxOuterLayer)
                {
                    if (m_layerParents.size() <= newOuter)
                        m_layerParents.resize(newOuter + 1u);
                    for (unsigned int l = maxOuterLayer + 1u; l <= newOuter; ++l)
                        m_layerParents[l].clear();
                    maxOuterLayer = newOuter;
                }

                const uint32_t bp32(static_cast<uint32_t>(bp));
                const SlabParentEntry mergedEntry = {bp32, 0.f, 0.f, 0.f, 0.f};
                for (unsigned int l = newInner + 1u; l < newOuter; ++l)
                {
                    std::vector<SlabParentEntry> &vec(m_layerParents[l]);
                    std::vector<SlabParentEntry>::iterator it(std::lower_bound(vec.begin(), vec.end(), bp32,
                        [](const SlabParentEntry &e, const uint32_t val) { return e.j < val; }));
                    if ((it == vec.end()) || (it->j != bp32))
                        vec.insert(it, mergedEntry);
                }
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode BackscatteredTracksAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMinMipFraction", m_canMergeMinMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CanMergeMaxRms", m_canMergeMaxRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCaloHitsPerCluster", m_minCaloHitsPerCluster));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitToAllHitsRmsCut", m_fitToAllHitsRmsCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NOuterFitExclusionLayers", m_nOuterFitExclusionLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NFitProjectionLayers", m_nFitProjectionLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxFitDistanceToClosestHit", m_maxFitDistanceToClosestHit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxCentroidDistance", m_maxCentroidDistance));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
