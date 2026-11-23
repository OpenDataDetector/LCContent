/**
 *  @file   LCContent/include/LCHelpers/FastClusterGeom.h
 *
 *  @brief  Header file for cached cluster geometry, flat BVH, and exact contact helpers.
 *
 *  $Log: $
 */
#ifndef LC_FAST_CLUSTER_GEOM_H
#define LC_FAST_CLUSTER_GEOM_H 1

#include "Objects/CaloHit.h"
#include "Objects/CartesianVector.h"
#include "Objects/Cluster.h"
#include "Objects/Helix.h"
#include "Objects/OrderedCaloHitList.h"
#include "Objects/Track.h"

#include "Pandora/Pandora.h"
#include "Pandora/PandoraInternal.h"
#include "Pandora/StatusCodes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace lc_content
{

/**
 *  @brief  Per-layer contiguous slice metadata and tight AABB for a cluster
 */
struct FastLayerSpan
{
    unsigned int    m_pseudoLayer;          ///< Pseudo layer index
    unsigned int    m_start;                ///< Start offset in layer-ordered SoA arrays
    unsigned int    m_count;                ///< Number of hits in this pseudo layer
    float           m_minX;                 ///< Layer tight min X
    float           m_minY;                 ///< Layer tight min Y
    float           m_minZ;                 ///< Layer tight min Z
    float           m_maxX;                 ///< Layer tight max X
    float           m_maxY;                 ///< Layer tight max Y
    float           m_maxZ;                 ///< Layer tight max Z
    float           m_maxCellLengthScale;   ///< Maximum cell length scale among hits in this layer
};

/**
 *  @brief  Compact 32-byte flat BVH node (leaf when m_count > 0, interior when m_count == 0)
 */
struct FastBVHNode
{
    float           m_minX;                 ///< Node tight min X
    float           m_minY;                 ///< Node tight min Y
    float           m_minZ;                 ///< Node tight min Z
    int             m_leftOrStart;          ///< Interior: left child index (right is +1); Leaf: start index in m_bx/y/z
    float           m_maxX;                 ///< Node tight max X
    float           m_maxY;                 ///< Node tight max Y
    float           m_maxZ;                 ///< Node tight max Z
    int             m_count;                ///< >0 for leaf hit count, 0 for interior node
};

/**
 *  @brief  Cached cluster geometry, SoA hit coordinates, layer spans, and flat BVH
 */
class FastClusterGeom
{
public:
    enum { LEAF_SIZE = 16, MIN_HITS_FOR_BVH = 32 };

    FastClusterGeom() :
        m_pCluster(nullptr),
        m_nHits(0U),
        m_actualHits(0U),
        m_innerLayer(0U),
        m_outerLayer(0U),
        m_minX(0.f),
        m_minY(0.f),
        m_minZ(0.f),
        m_maxX(0.f),
        m_maxY(0.f),
        m_maxZ(0.f),
        m_maxCellLengthScale(0.f),
        m_sphereCentre(0.f, 0.f, 0.f),
        m_sphereRadius(0.f),
        m_initialDir(0.f, 0.f, 0.f),
        m_initialDirMagSq(0.f),
        m_hasInitialDir(false),
        m_coneApex(0.f, 0.f, 0.f),
        m_coneDirection(0.f, 0.f, 0.f),
        m_hasConeAxis(false),
        m_bvhReady(false)
    {
    }

    /**
     *  @brief  Populate cached geometry in a single pass over GetOrderedCaloHitList()
     */
    void Build(const pandora::Cluster *const pCluster, const bool buildBvh = false)
    {
        m_pCluster = pCluster;
        m_nHits = pCluster->GetNCaloHits();
        m_initialDirMagSq = 0.f;
        m_hasInitialDir = false;
        m_hasConeAxis = false;
        m_bvhReady = false;

        m_lx.clear();
        m_ly.clear();
        m_lz.clear();
        m_lCellScale.clear();
        m_layers.clear();
        m_bx.clear();
        m_by.clear();
        m_bz.clear();
        m_bvhNodes.clear();
        m_leafNodes.clear();

        const pandora::OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        m_lx.reserve(m_nHits);
        m_ly.reserve(m_nHits);
        m_lz.reserve(m_nHits);
        m_lCellScale.reserve(m_nHits);
        m_layers.reserve(ohl.size());

        float cMinX(std::numeric_limits<float>::max());
        float cMinY(std::numeric_limits<float>::max());
        float cMinZ(std::numeric_limits<float>::max());
        float cMaxX(-std::numeric_limits<float>::max());
        float cMaxY(-std::numeric_limits<float>::max());
        float cMaxZ(-std::numeric_limits<float>::max());
        float cMaxScale(0.f);

        float sumX(0.f), sumY(0.f), sumZ(0.f);
        unsigned int actualHits(0U);

        for (pandora::OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
        {
            const pandora::CaloHitList *const pCaloHitList(iter->second);
            if ((nullptr == pCaloHitList) || pCaloHitList->empty())
                continue;

            const unsigned int layerStart(actualHits);
            float lMinX(std::numeric_limits<float>::max());
            float lMinY(std::numeric_limits<float>::max());
            float lMinZ(std::numeric_limits<float>::max());
            float lMaxX(-std::numeric_limits<float>::max());
            float lMaxY(-std::numeric_limits<float>::max());
            float lMaxZ(-std::numeric_limits<float>::max());
            float lMaxScale(0.f);

            for (pandora::CaloHitList::const_iterator hitIter = pCaloHitList->begin(), hitIterEnd = pCaloHitList->end();
                hitIter != hitIterEnd; ++hitIter)
            {
                const pandora::CaloHit *const pCaloHit(*hitIter);
                const pandora::CartesianVector &pos(pCaloHit->GetPositionVector());
                const float hx(pos.GetX());
                const float hy(pos.GetY());
                const float hz(pos.GetZ());
                const float cScale(pCaloHit->GetCellLengthScale());

                m_lx.push_back(hx);
                m_ly.push_back(hy);
                m_lz.push_back(hz);
                m_lCellScale.push_back(cScale);

                if (hx < lMinX) lMinX = hx;
                if (hy < lMinY) lMinY = hy;
                if (hz < lMinZ) lMinZ = hz;
                if (hx > lMaxX) lMaxX = hx;
                if (hy > lMaxY) lMaxY = hy;
                if (hz > lMaxZ) lMaxZ = hz;
                if (cScale > lMaxScale) lMaxScale = cScale;

                sumX += hx;
                sumY += hy;
                sumZ += hz;
                ++actualHits;
            }

            if (lMinX < cMinX) cMinX = lMinX;
            if (lMinY < cMinY) cMinY = lMinY;
            if (lMinZ < cMinZ) cMinZ = lMinZ;
            if (lMaxX > cMaxX) cMaxX = lMaxX;
            if (lMaxY > cMaxY) cMaxY = lMaxY;
            if (lMaxZ > cMaxZ) cMaxZ = lMaxZ;
            if (lMaxScale > cMaxScale) cMaxScale = lMaxScale;

            FastLayerSpan span;
            span.m_pseudoLayer = iter->first;
            span.m_start = layerStart;
            span.m_count = actualHits - layerStart;
            span.m_minX = lMinX;
            span.m_minY = lMinY;
            span.m_minZ = lMinZ;
            span.m_maxX = lMaxX;
            span.m_maxY = lMaxY;
            span.m_maxZ = lMaxZ;
            span.m_maxCellLengthScale = lMaxScale;
            m_layers.push_back(span);
        }

        m_actualHits = actualHits;
        m_maxCellLengthScale = cMaxScale;

        if (0U == actualHits)
        {
            m_innerLayer = (m_nHits > 0U) ? pCluster->GetInnerPseudoLayer() : 0U;
            m_outerLayer = (m_nHits > 0U) ? pCluster->GetOuterPseudoLayer() : 0U;
            m_minX = 0.f;
            m_minY = 0.f;
            m_minZ = 0.f;
            m_maxX = 0.f;
            m_maxY = 0.f;
            m_maxZ = 0.f;
            m_sphereRadius = 0.f;
            m_sphereCentre = (m_nHits > 0U) ? pCluster->GetCentroid(m_innerLayer) : pandora::CartesianVector(0.f, 0.f, 0.f);
            m_bvhReady = true;
            return;
        }

        m_innerLayer = pCluster->GetInnerPseudoLayer();
        m_outerLayer = pCluster->GetOuterPseudoLayer();
        m_minX = cMinX;
        m_minY = cMinY;
        m_minZ = cMinZ;
        m_maxX = cMaxX;
        m_maxY = cMaxY;
        m_maxZ = cMaxZ;

        // Exact bounding sphere matching GetClusterBoundingSphere bit-for-bit
        const float cx(sumX / actualHits);
        const float cy(sumY / actualHits);
        const float cz(sumZ / actualHits);
        m_sphereCentre.SetValues(cx, cy, cz);

        float maxDistanceSquared(0.f);
        const float *const lxPtr(&m_lx[0]);
        const float *const lyPtr(&m_ly[0]);
        const float *const lzPtr(&m_lz[0]);

        for (unsigned int i = 0U; i < actualHits; ++i)
        {
            const float dx(cx - lxPtr[i]);
            const float dy(cy - lyPtr[i]);
            const float dz(cz - lzPtr[i]);
            const float distSq(((dx * dx) + (dy * dy)) + (dz * dz));
            if (distSq > maxDistanceSquared)
                maxDistanceSquared = distSq;
        }
        m_sphereRadius = std::sqrt(maxDistanceSquared);

        if (actualHits <= static_cast<unsigned int>(MIN_HITS_FOR_BVH))
        {
            m_bvhReady = true;
        }
        else if (buildBvh)
        {
            this->BuildBVH(actualHits);
            m_bvhReady = true;
        }
    }

    /**
     *  @brief  Lazily construct flat BVH on first hit-distance query
     */
    inline void EnsureBVH() const
    {
        if (!m_bvhReady)
        {
            if (m_actualHits > static_cast<unsigned int>(MIN_HITS_FOR_BVH))
                this->BuildBVH(m_actualHits);
            m_bvhReady = true;
        }
    }

    /**
     *  @brief  Lazily cached cluster initial direction
     */
    const pandora::CartesianVector &GetInitialDirection() const
    {
        if (!m_hasInitialDir)
        {
            m_initialDir = m_pCluster->GetInitialDirection();
            m_initialDirMagSq = m_initialDir.GetMagnitudeSquared();
            m_hasInitialDir = true;
        }
        return m_initialDir;
    }

    /**
     *  @brief  Exact inline opening-angle cosine gate matching CartesianVector::GetCosOpeningAngle(rhs) < minCos bit-for-bit
     */
    static inline bool PassesCosOpeningAngleCut(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom, const float minCos)
    {
        const pandora::CartesianVector &dDir(dGeom.GetInitialDirection());
        const pandora::CartesianVector &pDir(pGeom.GetInitialDirection());
        const float magnitudesSquared(dGeom.m_initialDirMagSq * pGeom.m_initialDirMagSq);

        if (magnitudesSquared < std::numeric_limits<float>::epsilon())
            throw pandora::StatusCodeException(pandora::STATUS_CODE_NOT_INITIALIZED);

        if (minCos > 1.f)
            return false;
        if (minCos <= -1.f)
            return true;

        const float dot(dDir.GetDotProduct(pDir));
        if (minCos > 0.f)
        {
            if (dot <= 0.f)
                return false;
            const float lhs(dot * dot);
            const float rhs((minCos * minCos) * magnitudesSquared);
            if (lhs < (rhs * 0.9999f))
                return false;
            if (lhs > (rhs * 1.0001f))
                return true;
        }

        float cosTheta(dot / std::sqrt(magnitudesSquared));
        if (cosTheta > 1.f)
            cosTheta = 1.f;
        else if (cosTheta < -1.f)
            cosTheta = -1.f;

        return !(cosTheta < minCos);
    }

    /**
     *  @brief  Lazily cache parent cone apex and direction matching FragmentRemovalHelper::GetFractionOfHitsInCone bit-for-bit
     */
    void EnsureParentConeAxis(const pandora::Pandora &pandora) const
    {
        if (m_hasConeAxis)
            return;

        const pandora::TrackList &associatedTrackList(m_pCluster->GetAssociatedTrackList());

        if (associatedTrackList.empty())
        {
            const pandora::OrderedCaloHitList &orderedCaloHitList(m_pCluster->GetOrderedCaloHitList());
            const unsigned int showerStartLayer(m_pCluster->GetShowerStartLayer(pandora));

            pandora::OrderedCaloHitList::const_iterator iter = orderedCaloHitList.find(showerStartLayer);

            if (orderedCaloHitList.end() == iter)
                throw pandora::StatusCodeException(pandora::STATUS_CODE_FAILURE);

            pandora::CartesianVector hitDirection(0.f, 0.f, 0.f);

            for (pandora::CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end();
                hitIter != hitIterEnd; ++hitIter)
            {
                hitDirection += (*hitIter)->GetExpectedDirection();
            }

            m_coneDirection = hitDirection.GetUnitVector();
            m_coneApex = m_pCluster->GetCentroid(showerStartLayer);
        }
        else
        {
            const pandora::Track *const pTrack(*(associatedTrackList.begin()));

            m_coneApex = pTrack->GetTrackStateAtCalorimeter().GetPosition();
            m_coneDirection = pTrack->GetTrackStateAtCalorimeter().GetMomentum().GetUnitVector();
        }

        m_hasConeAxis = true;
    }

    /**
     *  @brief  Squared distance lower bound between two 3D AABBs
     */
    static inline float BoxBoxDistSq(
        const float aMinX, const float aMinY, const float aMinZ, const float aMaxX, const float aMaxY, const float aMaxZ,
        const float bMinX, const float bMinY, const float bMinZ, const float bMaxX, const float bMaxY, const float bMaxZ)
    {
        const float dx = (aMinX > bMaxX) ? (aMinX - bMaxX) : ((bMinX > aMaxX) ? (bMinX - aMaxX) : 0.f);
        const float dy = (aMinY > bMaxY) ? (aMinY - bMaxY) : ((bMinY > aMaxY) ? (bMinY - aMaxY) : 0.f);
        const float dz = (aMinZ > bMaxZ) ? (aMinZ - bMaxZ) : ((bMinZ > aMaxZ) ? (bMinZ - aMaxZ) : 0.f);
        return ((dx * dx) + (dy * dy)) + (dz * dz);
    }

    /**
     *  @brief  Squared distance lower bound from query point to BVH node AABB
     */
    static inline float NodePointDistSq(const FastBVHNode &node, const float qx, const float qy, const float qz)
    {
        const float dx = (qx < node.m_minX) ? (node.m_minX - qx) : ((qx > node.m_maxX) ? (qx - node.m_maxX) : 0.f);
        const float dy = (qy < node.m_minY) ? (node.m_minY - qy) : ((qy > node.m_maxY) ? (qy - node.m_maxY) : 0.f);
        const float dz = (qz < node.m_minZ) ? (node.m_minZ - qz) : ((qz > node.m_maxZ) ? (qz - node.m_maxZ) : 0.f);
        return ((dx * dx) + (dy * dy)) + (dz * dz);
    }

    /**
     *  @brief  Exact bounded nearest-hit squared distance: returns min squared distance if < best, else best
     */
    inline float NearestSquaredBounded(const float qx, const float qy, const float qz, float best) const
    {
        if (0U == m_actualHits)
            return best;

        this->EnsureBVH();

        if (m_bvhNodes.empty())
        {
            const float *const px(&m_lx[0]);
            const float *const py(&m_ly[0]);
            const float *const pz(&m_lz[0]);
            const unsigned int n(m_actualHits);

            for (unsigned int i = 0U; i < n; ++i)
            {
                const float dx(qx - px[i]);
                const float dy(qy - py[i]);
                const float dz(qz - pz[i]);
                const float d2(((dx * dx) + (dy * dy)) + (dz * dz));
                if (d2 < best)
                    best = d2;
            }
            return best;
        }

        const FastBVHNode *const nodes(&m_bvhNodes[0]);
        if (NodePointDistSq(nodes[0], qx, qy, qz) >= best)
            return best;

        struct QueryItem
        {
            int     m_nodeIdx;
            float   m_distSq;
        };

        QueryItem stack[64];
        int sp(0);
        stack[sp].m_nodeIdx = 0;
        stack[sp].m_distSq = 0.f;
        ++sp;

        const float *const bx(&m_bx[0]);
        const float *const by(&m_by[0]);
        const float *const bz(&m_bz[0]);

        while (sp > 0)
        {
            --sp;
            const int nodeIdx(stack[sp].m_nodeIdx);
            if (stack[sp].m_distSq >= best)
                continue;

            const FastBVHNode &node(nodes[nodeIdx]);
            if (node.m_count > 0)
            {
                const int start(node.m_leftOrStart);
                const int end(start + node.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float dx(qx - bx[i]);
                    const float dy(qy - by[i]);
                    const float dz(qz - bz[i]);
                    const float d2(((dx * dx) + (dy * dy)) + (dz * dz));
                    if (d2 < best)
                        best = d2;
                }
            }
            else
            {
                const int leftIdx(node.m_leftOrStart);
                const int rightIdx(leftIdx + 1);
                const float dL(NodePointDistSq(nodes[leftIdx], qx, qy, qz));
                const float dR(NodePointDistSq(nodes[rightIdx], qx, qy, qz));

                if (dL < dR)
                {
                    if (dR < best)
                    {
                        stack[sp].m_nodeIdx = rightIdx;
                        stack[sp].m_distSq = dR;
                        ++sp;
                    }
                    if (dL < best)
                    {
                        stack[sp].m_nodeIdx = leftIdx;
                        stack[sp].m_distSq = dL;
                        ++sp;
                    }
                }
                else
                {
                    if (dL < best)
                    {
                        stack[sp].m_nodeIdx = leftIdx;
                        stack[sp].m_distSq = dL;
                        ++sp;
                    }
                    if (dR < best)
                    {
                        stack[sp].m_nodeIdx = rightIdx;
                        stack[sp].m_distSq = dR;
                        ++sp;
                    }
                }
            }
        }

        return best;
    }

    /**
     *  @brief  Bounded HitDistanceComparison with daughter leaf-AABB group skipping.
     *          Returns true iff distanceToClosestHit <= maxCut (and populates exact closeHitFraction1/2).
     */
    static inline bool ComputeHitDistanceBounded(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float close1Sq, const float close2Sq, const float maxCut,
        float &distanceToClosestHit, float &closeHitFraction1, float &closeHitFraction2)
    {
        if (0U == dGeom.m_nHits)
            throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);

        if (0U == pGeom.m_actualHits)
        {
            distanceToClosestHit = std::numeric_limits<float>::max();
            closeHitFraction1 = 0.f;
            closeHitFraction2 = 0.f;
            return !(distanceToClosestHit > maxCut);
        }

        const float closeMaxSq = (close1Sq > close2Sq) ? close1Sq : close2Sq;
        const float cutoffSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 1.0001f + 1.e-3f) : std::numeric_limits<float>::max();

        unsigned int nCloseHits1(0U), nCloseHits2(0U);
        float minDistanceSquared(std::numeric_limits<float>::max());

        dGeom.EnsureBVH();
        pGeom.EnsureBVH();

        if (!dGeom.m_leafNodes.empty())
        {
            const FastBVHNode *const leaves(&dGeom.m_leafNodes[0]);
            const std::size_t nLeaves(dGeom.m_leafNodes.size());
            const float *const dbx(&dGeom.m_bx[0]);
            const float *const dby(&dGeom.m_by[0]);
            const float *const dbz(&dGeom.m_bz[0]);

            for (std::size_t leafIdx = 0U; leafIdx < nLeaves; ++leafIdx)
            {
                const FastBVHNode &leaf(leaves[leafIdx]);
                const float curCap = (minDistanceSquared < cutoffSq) ? minDistanceSquared : cutoffSq;
                const float leafBound = (curCap > closeMaxSq) ? curCap : closeMaxSq;

                const float boxDistSq = BoxBoxDistSq(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);

                if (boxDistSq >= leafBound)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float hitCap = (minDistanceSquared < cutoffSq) ? minDistanceSquared : cutoffSq;
                    const float boundSq = (hitCap > closeMaxSq) ? hitCap : closeMaxSq;
                    const float d2 = pGeom.NearestSquaredBounded(dbx[i], dby[i], dbz[i], boundSq);

                    if (d2 < minDistanceSquared)
                        minDistanceSquared = d2;
                    if (d2 < close1Sq)
                        ++nCloseHits1;
                    if (d2 < close2Sq)
                        ++nCloseHits2;
                }
            }
        }
        else
        {
            const float *const dlx(&dGeom.m_lx[0]);
            const float *const dly(&dGeom.m_ly[0]);
            const float *const dlz(&dGeom.m_lz[0]);
            const unsigned int nD(dGeom.m_actualHits);

            for (unsigned int i = 0U; i < nD; ++i)
            {
                const float hitCap = (minDistanceSquared < cutoffSq) ? minDistanceSquared : cutoffSq;
                const float boundSq = (hitCap > closeMaxSq) ? hitCap : closeMaxSq;
                const float d2 = pGeom.NearestSquaredBounded(dlx[i], dly[i], dlz[i], boundSq);

                if (d2 < minDistanceSquared)
                    minDistanceSquared = d2;
                if (d2 < close1Sq)
                    ++nCloseHits1;
                if (d2 < close2Sq)
                    ++nCloseHits2;
            }
        }

        distanceToClosestHit = std::sqrt(minDistanceSquared);
        if (distanceToClosestHit > maxCut)
            return false;

        closeHitFraction1 = static_cast<float>(nCloseHits1) / static_cast<float>(dGeom.m_nHits);
        closeHitFraction2 = static_cast<float>(nCloseHits2) / static_cast<float>(dGeom.m_nHits);
        return true;
    }

    /**
     *  @brief  Exact boolean check for whether distanceToClosestHit <= maxCut, stopping at first witness hit pair
     */
    static inline bool HasHitPairWithinMaxCut(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float centreSep, const float maxCut)
    {
        if (0U == dGeom.m_nHits)
            throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);

        if ((0U == pGeom.m_actualHits) || (0U == dGeom.m_actualHits))
            return !(std::numeric_limits<float>::max() > maxCut);

        if (!(maxCut < 1.e18f))
            return true;

        if (((centreSep + dGeom.m_sphereRadius) + pGeom.m_sphereRadius) <= (maxCut * 0.9999f))
            return true;

        const float dx0(dGeom.m_lx[0] - pGeom.m_lx[0]);
        const float dy0(dGeom.m_ly[0] - pGeom.m_ly[0]);
        const float dz0(dGeom.m_lz[0] - pGeom.m_lz[0]);
        const float d2First(((dx0 * dx0) + (dy0 * dy0)) + (dz0 * dz0));
        if (!(std::sqrt(d2First) > maxCut))
            return true;

        const float cutoffSq(((maxCut * maxCut) * 1.0001f) + 1.e-3f);

        dGeom.EnsureBVH();
        pGeom.EnsureBVH();

        if (!dGeom.m_leafNodes.empty())
        {
            const FastBVHNode *const leaves(&dGeom.m_leafNodes[0]);
            const std::size_t nLeaves(dGeom.m_leafNodes.size());
            const float *const dbx(&dGeom.m_bx[0]);
            const float *const dby(&dGeom.m_by[0]);
            const float *const dbz(&dGeom.m_bz[0]);

            for (std::size_t leafIdx = 0U; leafIdx < nLeaves; ++leafIdx)
            {
                const FastBVHNode &leaf(leaves[leafIdx]);
                const float boxDistSq = BoxBoxDistSq(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);

                if (boxDistSq >= cutoffSq)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float d2 = pGeom.NearestSquaredBounded(dbx[i], dby[i], dbz[i], cutoffSq);
                    if ((d2 < cutoffSq) && !(std::sqrt(d2) > maxCut))
                        return true;
                }
            }
        }
        else
        {
            const float *const dlx(&dGeom.m_lx[0]);
            const float *const dly(&dGeom.m_ly[0]);
            const float *const dlz(&dGeom.m_lz[0]);
            const unsigned int nD(dGeom.m_actualHits);

            for (unsigned int i = 0U; i < nD; ++i)
            {
                const float d2 = pGeom.NearestSquaredBounded(dlx[i], dly[i], dlz[i], cutoffSq);
                if ((d2 < cutoffSq) && !(std::sqrt(d2) > maxCut))
                    return true;
            }
        }

        return false;
    }

    /**
     *  @brief  Exact boolean check for whether (distanceToClosestHit < strictCut) && !(distanceToClosestHit > maxCut),
     *          stopping at the first witness hit pair and writing an upper-bound witness distance.
     */
    static inline bool HasHitPairStrictlyWithinCut(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float centreSep, const float strictCut, const float maxCut, float &witnessDist)
    {
        if (0U == dGeom.m_nHits)
            throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);

        if ((0U == pGeom.m_actualHits) || (0U == dGeom.m_actualHits) || !(strictCut > 0.f))
            return false;

        if (!(strictCut < 1.e18f))
        {
            if (HasHitPairWithinMaxCut(dGeom, pGeom, centreSep, maxCut))
            {
                witnessDist = maxCut;
                return true;
            }
            return false;
        }

        const float sphereUpper((centreSep + dGeom.m_sphereRadius) + pGeom.m_sphereRadius);
        if ((sphereUpper < (strictCut * 0.9999f)) && !(sphereUpper > (maxCut * 0.9999f)))
        {
            witnessDist = sphereUpper;
            return true;
        }

        const float dx0(dGeom.m_lx[0] - pGeom.m_lx[0]);
        const float dy0(dGeom.m_ly[0] - pGeom.m_ly[0]);
        const float dz0(dGeom.m_lz[0] - pGeom.m_lz[0]);
        const float d0(std::sqrt(((dx0 * dx0) + (dy0 * dy0)) + (dz0 * dz0)));
        if ((d0 < strictCut) && !(d0 > maxCut))
        {
            witnessDist = d0;
            return true;
        }

        const float effCut(std::min(strictCut, maxCut));
        const float cutoffSq(((effCut * effCut) * 1.0001f) + 1.e-3f);

        dGeom.EnsureBVH();
        pGeom.EnsureBVH();

        if (!dGeom.m_leafNodes.empty())
        {
            const FastBVHNode *const leaves(&dGeom.m_leafNodes[0]);
            const std::size_t nLeaves(dGeom.m_leafNodes.size());
            const float *const dbx(&dGeom.m_bx[0]);
            const float *const dby(&dGeom.m_by[0]);
            const float *const dbz(&dGeom.m_bz[0]);

            for (std::size_t leafIdx = 0U; leafIdx < nLeaves; ++leafIdx)
            {
                const FastBVHNode &leaf(leaves[leafIdx]);
                const float boxDistSq = BoxBoxDistSq(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);

                if (boxDistSq >= cutoffSq)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float d2 = pGeom.NearestSquaredBounded(dbx[i], dby[i], dbz[i], cutoffSq);
                    if (d2 < cutoffSq)
                    {
                        const float dist(std::sqrt(d2));
                        if ((dist < strictCut) && !(dist > maxCut))
                        {
                            witnessDist = dist;
                            return true;
                        }
                    }
                }
            }
        }
        else
        {
            const float *const dlx(&dGeom.m_lx[0]);
            const float *const dly(&dGeom.m_ly[0]);
            const float *const dlz(&dGeom.m_lz[0]);
            const unsigned int nD(dGeom.m_actualHits);

            for (unsigned int i = 0U; i < nD; ++i)
            {
                const float d2 = pGeom.NearestSquaredBounded(dlx[i], dly[i], dlz[i], cutoffSq);
                if (d2 < cutoffSq)
                {
                    const float dist(std::sqrt(d2));
                    if ((dist < strictCut) && !(dist > maxCut))
                    {
                        witnessDist = dist;
                        return true;
                    }
                }
            }
        }

        return false;
    }

    /**
     *  @brief  Exact close-hit query capped at cutDist (e.g. 100 mm): returns true iff distanceToClosestHit <= cutDist,
     *          populating exact distanceToClosestHit, closeHitFraction1, and closeHitFraction2.
     */
    static inline bool ComputeCloseHitsWithinCut(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float close1Sq, const float close2Sq, const float cutDist,
        float &distanceToClosestHit, float &closeHitFraction1, float &closeHitFraction2)
    {
        if (0U == dGeom.m_nHits)
            throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);

        if ((0U == pGeom.m_actualHits) || (0U == dGeom.m_actualHits))
        {
            distanceToClosestHit = std::numeric_limits<float>::max();
            closeHitFraction1 = 0.f;
            closeHitFraction2 = 0.f;
            return !(distanceToClosestHit > cutDist);
        }

        const float closeMaxSq = (close1Sq > close2Sq) ? close1Sq : close2Sq;
        const float closeBoundSq = (closeMaxSq > 0.f) ? ((closeMaxSq * 1.0001f) + 1.e-3f) : 0.f;
        const float cutCapSq = (cutDist < 1.e18f) ?
            std::max(closeBoundSq, ((cutDist * cutDist) * 1.0001f) + 1.e-3f) : std::numeric_limits<float>::max();

        unsigned int nCloseHits1(0U), nCloseHits2(0U);
        float minDistanceSquared(std::numeric_limits<float>::max());

        dGeom.EnsureBVH();
        pGeom.EnsureBVH();

        if (!dGeom.m_leafNodes.empty())
        {
            const FastBVHNode *const leaves(&dGeom.m_leafNodes[0]);
            const std::size_t nLeaves(dGeom.m_leafNodes.size());
            const float *const dbx(&dGeom.m_bx[0]);
            const float *const dby(&dGeom.m_by[0]);
            const float *const dbz(&dGeom.m_bz[0]);

            for (std::size_t leafIdx = 0U; leafIdx < nLeaves; ++leafIdx)
            {
                const FastBVHNode &leaf(leaves[leafIdx]);
                const float curCap = (minDistanceSquared < cutCapSq) ? minDistanceSquared : cutCapSq;
                const float leafBound = (curCap > closeBoundSq) ? curCap : closeBoundSq;

                const float boxDistSq = BoxBoxDistSq(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);

                if (boxDistSq >= leafBound)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float hitCap = (minDistanceSquared < cutCapSq) ? minDistanceSquared : cutCapSq;
                    const float boundSq = (hitCap > closeBoundSq) ? hitCap : closeBoundSq;
                    const float d2 = pGeom.NearestSquaredBounded(dbx[i], dby[i], dbz[i], boundSq);

                    if (d2 < boundSq)
                    {
                        if (d2 < minDistanceSquared)
                            minDistanceSquared = d2;
                        if (d2 < close1Sq)
                            ++nCloseHits1;
                        if (d2 < close2Sq)
                            ++nCloseHits2;
                    }
                }
            }
        }
        else
        {
            const float *const dlx(&dGeom.m_lx[0]);
            const float *const dly(&dGeom.m_ly[0]);
            const float *const dlz(&dGeom.m_lz[0]);
            const unsigned int nD(dGeom.m_actualHits);

            for (unsigned int i = 0U; i < nD; ++i)
            {
                const float hitCap = (minDistanceSquared < cutCapSq) ? minDistanceSquared : cutCapSq;
                const float boundSq = (hitCap > closeBoundSq) ? hitCap : closeBoundSq;
                const float d2 = pGeom.NearestSquaredBounded(dlx[i], dly[i], dlz[i], boundSq);

                if (d2 < boundSq)
                {
                    if (d2 < minDistanceSquared)
                        minDistanceSquared = d2;
                    if (d2 < close1Sq)
                        ++nCloseHits1;
                    if (d2 < close2Sq)
                        ++nCloseHits2;
                }
            }
        }

        distanceToClosestHit = std::sqrt(minDistanceSquared);
        if (distanceToClosestHit > cutDist)
        {
            closeHitFraction1 = 0.f;
            closeHitFraction2 = 0.f;
            return false;
        }

        closeHitFraction1 = static_cast<float>(nCloseHits1) / static_cast<float>(dGeom.m_nHits);
        closeHitFraction2 = static_cast<float>(nCloseHits2) / static_cast<float>(dGeom.m_nHits);
        return true;
    }

    /**
     *  @brief  Two-stage tightened HitDistanceComparison: once a hit proves <= maxCut / < boolHitCut,
     *          tightens BVH query ball to exactDistCut^2 while preserving exact distanceToClosestHit whenever < exactDistCut.
     */
    static inline bool ComputeHitDistanceBoundedTwoStage(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float close1Sq, const float close2Sq, const float exactDistCut, const float boolHitCut, const float maxCut,
        float &distanceToClosestHit, float &closeHitFraction1, float &closeHitFraction2)
    {
        if (0U == dGeom.m_nHits)
            throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);

        if ((0U == pGeom.m_actualHits) || (0U == dGeom.m_actualHits))
        {
            distanceToClosestHit = std::numeric_limits<float>::max();
            closeHitFraction1 = 0.f;
            closeHitFraction2 = 0.f;
            return !(distanceToClosestHit > maxCut);
        }

        const float closeMaxSq = (close1Sq > close2Sq) ? close1Sq : close2Sq;
        const float closeBoundSq = (closeMaxSq > 0.f) ? ((closeMaxSq * 1.0001f) + 1.e-3f) : 0.f;
        const float effBoolCut = std::min(maxCut, std::max(exactDistCut, boolHitCut));
        const float effExactCut = std::min(effBoolCut, exactDistCut);

        const float exactCapSq = std::max(closeBoundSq, ((effExactCut * effExactCut) * 1.0001f) + 1.e-3f);
        const float boolCapSq = std::max(exactCapSq, ((effBoolCut * effBoolCut) * 1.0001f) + 1.e-3f);
        const float maxCapSq = (maxCut < 1.e18f) ? std::max(boolCapSq, ((maxCut * maxCut) * 1.0001f) + 1.e-3f) : std::numeric_limits<float>::max();

        const float boolProveSq = (effBoolCut * effBoolCut) * 0.9999f;
        const float maxProveSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 0.9999f) : std::numeric_limits<float>::max();
        const bool boolEqExact = !(effBoolCut > effExactCut);

        const float dx0(dGeom.m_lx[0] - pGeom.m_lx[0]);
        const float dy0(dGeom.m_ly[0] - pGeom.m_ly[0]);
        const float dz0(dGeom.m_lz[0] - pGeom.m_lz[0]);
        float minDistanceSquared(((dx0 * dx0) + (dy0 * dy0)) + (dz0 * dz0));

        unsigned int nCloseHits1(0U), nCloseHits2(0U);

        auto getBoundSq = [&](const float curMinSq) -> float
        {
            if (curMinSq <= exactCapSq)
                return (curMinSq > closeBoundSq) ? curMinSq : closeBoundSq;
            if ((curMinSq <= boolProveSq) || (boolEqExact && (curMinSq <= maxProveSq)))
                return exactCapSq;
            if (curMinSq <= maxProveSq)
                return boolCapSq;
            return (curMinSq < maxCapSq) ? curMinSq : maxCapSq;
        };

        dGeom.EnsureBVH();
        pGeom.EnsureBVH();

        if (!dGeom.m_leafNodes.empty())
        {
            const FastBVHNode *const leaves(&dGeom.m_leafNodes[0]);
            const std::size_t nLeaves(dGeom.m_leafNodes.size());
            const float *const dbx(&dGeom.m_bx[0]);
            const float *const dby(&dGeom.m_by[0]);
            const float *const dbz(&dGeom.m_bz[0]);

            for (std::size_t leafIdx = 0U; leafIdx < nLeaves; ++leafIdx)
            {
                const FastBVHNode &leaf(leaves[leafIdx]);
                const float leafBound = getBoundSq(minDistanceSquared);

                const float boxDistSq = BoxBoxDistSq(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);

                if (boxDistSq >= leafBound)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float boundSq = getBoundSq(minDistanceSquared);
                    const float d2 = pGeom.NearestSquaredBounded(dbx[i], dby[i], dbz[i], boundSq);

                    if (d2 < boundSq)
                    {
                        if (d2 < minDistanceSquared)
                            minDistanceSquared = d2;
                        if (d2 < close1Sq)
                            ++nCloseHits1;
                        if (d2 < close2Sq)
                            ++nCloseHits2;
                    }
                }
            }
        }
        else
        {
            const float *const dlx(&dGeom.m_lx[0]);
            const float *const dly(&dGeom.m_ly[0]);
            const float *const dlz(&dGeom.m_lz[0]);
            const unsigned int nD(dGeom.m_actualHits);

            for (unsigned int i = 0U; i < nD; ++i)
            {
                const float boundSq = getBoundSq(minDistanceSquared);
                const float d2 = pGeom.NearestSquaredBounded(dlx[i], dly[i], dlz[i], boundSq);

                if (d2 < boundSq)
                {
                    if (d2 < minDistanceSquared)
                        minDistanceSquared = d2;
                    if (d2 < close1Sq)
                        ++nCloseHits1;
                    if (d2 < close2Sq)
                        ++nCloseHits2;
                }
            }
        }

        distanceToClosestHit = std::sqrt(minDistanceSquared);
        if (distanceToClosestHit > maxCut)
            return false;

        closeHitFraction1 = static_cast<float>(nCloseHits1) / static_cast<float>(dGeom.m_nHits);
        closeHitFraction2 = static_cast<float>(nCloseHits2) / static_cast<float>(dGeom.m_nHits);
        return true;
    }

    /**
     *  @brief  Exact O(1) conservative test for whether any hit inside sphere (cx, cy, cz, radius) can lie inside
     *          the forward half-cone (apex, unitDir, cosHalfAngle > 0). Returns false only when 0 hits are guaranteed.
     */
    static inline bool DoesConePossiblyIntersectSphere(
        const float apexX, const float apexY, const float apexZ,
        const float dirX, const float dirY, const float dirZ,
        const float cosHalfAngle,
        const float cx, const float cy, const float cz, const float radius)
    {
        if (!(cosHalfAngle > 0.f) || (cosHalfAngle >= 1.f))
            return true;

        const float vx(cx - apexX);
        const float vy(cy - apexY);
        const float vz(cz - apexZ);
        const float d2(((vx * vx) + (vy * vy)) + (vz * vz));
        const float d(std::sqrt(d2));
        const float rSafe((radius * 1.0005f) + (1.e-2f + (1.e-5f * d)));

        if (d <= rSafe)
            return true;

        const float zPar(((vx * dirX) + (vy * dirY)) + (vz * dirZ));
        if ((zPar + rSafe) < 0.f)
            return false;

        const float rPerpSq(d2 - (zPar * zPar));
        const float rPerp((rPerpSq > 0.f) ? std::sqrt(rPerpSq) : 0.f);
        const float sinSq(1.f - (cosHalfAngle * cosHalfAngle));
        const float sinHalfAngle((sinSq > 0.f) ? std::sqrt(sinSq) : 0.f);

        if ((zPar <= 0.f) && (((cosHalfAngle * zPar) + (sinHalfAngle * rPerp)) <= 0.f))
            return false;

        if (((cosHalfAngle * rPerp) - (sinHalfAngle * zPar)) > rSafe)
            return false;

        return true;
    }

    /**
     *  @brief  Exact O(L_d + L_p) two-pointer contact layer details with per-layer AABB pruning
     */
    static inline void ComputeContactDetailsFast(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float distanceThreshold, unsigned int &nContactLayers, float &contactFraction)
    {
        nContactLayers = 0U;
        contactFraction = 0.f;

        const std::size_t nLD(dGeom.m_layers.size());
        const std::size_t nLP(pGeom.m_layers.size());
        if ((0U == nLD) || (0U == nLP))
            return;

        if ((dGeom.m_innerLayer > pGeom.m_outerLayer) || (pGeom.m_innerLayer > dGeom.m_outerLayer))
            return;

        if (distanceThreshold > 0.f)
        {
            const float maxClusterSepCut((((1.5f * dGeom.m_maxCellLengthScale) * distanceThreshold) * 1.001f) + 1.e-2f);
            const float clusterBoxDistSq = BoxBoxDistSq(
                dGeom.m_minX, dGeom.m_minY, dGeom.m_minZ, dGeom.m_maxX, dGeom.m_maxY, dGeom.m_maxZ,
                pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);
            if (clusterBoxDistSq >= (maxClusterSepCut * maxClusterSepCut))
                return;
        }

        const FastLayerSpan *const layersD(&dGeom.m_layers[0]);
        const FastLayerSpan *const layersP(&pGeom.m_layers[0]);
        const float *const dlx(&dGeom.m_lx[0]);
        const float *const dly(&dGeom.m_ly[0]);
        const float *const dlz(&dGeom.m_lz[0]);
        const float *const dScale(&dGeom.m_lCellScale[0]);
        const float *const plx(&pGeom.m_lx[0]);
        const float *const ply(&pGeom.m_ly[0]);
        const float *const plz(&pGeom.m_lz[0]);

        std::size_t idxD(0U), idxP(0U);
        unsigned int nLayersCompared(0U), nLayersInContact(0U);

        while ((idxD < nLD) && (idxP < nLP))
        {
            const unsigned int layerD(layersD[idxD].m_pseudoLayer);
            const unsigned int layerP(layersP[idxP].m_pseudoLayer);

            if (layerD < layerP)
            {
                ++idxD;
                continue;
            }
            if (layerP < layerD)
            {
                ++idxP;
                continue;
            }

            const FastLayerSpan &sI(layersD[idxD]);
            const FastLayerSpan &sJ(layersP[idxP]);
            ++idxD;
            ++idxP;

            ++nLayersCompared;

            if (distanceThreshold == 0.f)
                continue;

            if (distanceThreshold > 0.f)
            {
                const float maxSepCut((1.5f * sI.m_maxCellLengthScale) * distanceThreshold);
                const float maxSepCutSq(maxSepCut * maxSepCut);
                const float layerBoxDistSq = BoxBoxDistSq(
                    sI.m_minX, sI.m_minY, sI.m_minZ, sI.m_maxX, sI.m_maxY, sI.m_maxZ,
                    sJ.m_minX, sJ.m_minY, sJ.m_minZ, sJ.m_maxX, sJ.m_maxY, sJ.m_maxZ);

                if (layerBoxDistSq >= maxSepCutSq)
                    continue;
            }

            const unsigned int endI(sI.m_start + sI.m_count);
            const unsigned int endJ(sJ.m_start + sJ.m_count);
            bool isLayerDone(false);

            for (unsigned int a = sI.m_start; a < endI; ++a)
            {
                const float ix(dlx[a]);
                const float iy(dly[a]);
                const float iz(dlz[a]);
                const float sepCut((1.5f * dScale[a]) * distanceThreshold);
                const float sepCutSq(sepCut * sepCut);

                for (unsigned int b = sJ.m_start; b < endJ; ++b)
                {
                    const float dx(ix - plx[b]);
                    const float dy(iy - ply[b]);
                    const float dz(iz - plz[b]);
                    const float sepSq(((dx * dx) + (dy * dy)) + (dz * dz));

                    if (sepSq < sepCutSq)
                    {
                        ++nLayersInContact;
                        isLayerDone = true;
                        break;
                    }
                }

                if (isLayerDone)
                    break;
            }
        }

        if (nLayersCompared > 0U)
        {
            contactFraction = static_cast<float>(nLayersInContact) / static_cast<float>(nLayersCompared);
            nContactLayers = nLayersInContact;
        }
    }

    /**
     *  @brief  Single-pass exact evaluation of 3 cone fractions matching FragmentRemovalHelper::GetFractionOfHitsInCone bit-for-bit
     */
    static inline void ComputeThreeConesFast(const pandora::Pandora &pandora, const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float cosHalfAngle1, const float cosHalfAngle2, const float cosHalfAngle3,
        float &coneFraction1, float &coneFraction2, float &coneFraction3)
    {
        pGeom.EnsureParentConeAxis(pandora);

        if (0U == dGeom.m_nHits)
        {
            coneFraction1 = 0.f;
            coneFraction2 = 0.f;
            coneFraction3 = 0.f;
            return;
        }

        const float apexX(pGeom.m_coneApex.GetX());
        const float apexY(pGeom.m_coneApex.GetY());
        const float apexZ(pGeom.m_coneApex.GetZ());
        const float dirX(pGeom.m_coneDirection.GetX());
        const float dirY(pGeom.m_coneDirection.GetY());
        const float dirZ(pGeom.m_coneDirection.GetZ());
        const float minCos(std::min(cosHalfAngle1, std::min(cosHalfAngle2, cosHalfAngle3)));

        if ((0U == dGeom.m_actualHits) || !DoesConePossiblyIntersectSphere(apexX, apexY, apexZ, dirX, dirY, dirZ, minCos,
                dGeom.m_sphereCentre.GetX(), dGeom.m_sphereCentre.GetY(), dGeom.m_sphereCentre.GetZ(), dGeom.m_sphereRadius))
        {
            coneFraction1 = 0.f;
            coneFraction2 = 0.f;
            coneFraction3 = 0.f;
            return;
        }

        const float eps(std::numeric_limits<float>::epsilon());

        const float *const dlx(&dGeom.m_lx[0]);
        const float *const dly(&dGeom.m_ly[0]);
        const float *const dlz(&dGeom.m_lz[0]);
        const unsigned int nD(dGeom.m_actualHits);

        unsigned int n1(0U), n2(0U), n3(0U);

        for (unsigned int i = 0U; i < nD; ++i)
        {
            const float dx(dlx[i] - apexX);
            const float dy(dly[i] - apexY);
            const float dz(dlz[i] - apexZ);
            const float mag(std::sqrt(((dx * dx) + (dy * dy)) + (dz * dz)));

            if (std::fabs(mag) >= eps)
            {
                const float ux(dx / mag);
                const float uy(dy / mag);
                const float uz(dz / mag);
                const float cosTheta(((dirX * ux) + (dirY * uy)) + (dirZ * uz));

                if (cosTheta > cosHalfAngle1) ++n1;
                if (cosTheta > cosHalfAngle2) ++n2;
                if (cosTheta > cosHalfAngle3) ++n3;
            }
            else
            {
                if ((std::fabs(dx) < eps) && (std::fabs(dy) < eps) && (std::fabs(dz) < eps))
                {
                    ++n1;
                    ++n2;
                    ++n3;
                }
            }
        }

        const float denom(static_cast<float>(dGeom.m_nHits));
        coneFraction1 = static_cast<float>(n1) / denom;
        coneFraction2 = static_cast<float>(n2) / denom;
        coneFraction3 = static_cast<float>(n3) / denom;
    }

    /**
     *  @brief  Single-pass exact evaluation of 1 cone fraction (for PhotonFragmentRemovalAlgorithm)
     */
    static inline float ComputeOneConeFast(const pandora::Pandora &pandora, const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float cosHalfAngle1)
    {
        pGeom.EnsureParentConeAxis(pandora);

        if (0U == dGeom.m_nHits)
            return 0.f;

        const float apexX(pGeom.m_coneApex.GetX());
        const float apexY(pGeom.m_coneApex.GetY());
        const float apexZ(pGeom.m_coneApex.GetZ());
        const float dirX(pGeom.m_coneDirection.GetX());
        const float dirY(pGeom.m_coneDirection.GetY());
        const float dirZ(pGeom.m_coneDirection.GetZ());

        if ((0U == dGeom.m_actualHits) || !DoesConePossiblyIntersectSphere(apexX, apexY, apexZ, dirX, dirY, dirZ, cosHalfAngle1,
                dGeom.m_sphereCentre.GetX(), dGeom.m_sphereCentre.GetY(), dGeom.m_sphereCentre.GetZ(), dGeom.m_sphereRadius))
        {
            return 0.f;
        }

        const float eps(std::numeric_limits<float>::epsilon());

        const float *const dlx(&dGeom.m_lx[0]);
        const float *const dly(&dGeom.m_ly[0]);
        const float *const dlz(&dGeom.m_lz[0]);
        const unsigned int nD(dGeom.m_actualHits);

        unsigned int n1(0U);

        for (unsigned int i = 0U; i < nD; ++i)
        {
            const float dx(dlx[i] - apexX);
            const float dy(dly[i] - apexY);
            const float dz(dlz[i] - apexZ);
            const float mag(std::sqrt(((dx * dx) + (dy * dy)) + (dz * dz)));

            if (std::fabs(mag) >= eps)
            {
                const float ux(dx / mag);
                const float uy(dy / mag);
                const float uz(dz / mag);
                const float cosTheta(((dirX * ux) + (dirY * uy)) + (dirZ * uz));

                if (cosTheta > cosHalfAngle1)
                    ++n1;
            }
            else
            {
                if ((std::fabs(dx) < eps) && (std::fabs(dy) < eps) && (std::fabs(dz) < eps))
                    ++n1;
            }
        }

        return static_cast<float>(n1) / static_cast<float>(dGeom.m_nHits);
    }

    /**
     *  @brief  Exact SoA cluster-to-helix distance matching FragmentRemovalHelper::GetClusterHelixDistance + Helix::GetDistanceToPoint
     */
    static inline pandora::StatusCode ComputeClusterHelixDistanceFast(const FastClusterGeom &dGeom, const pandora::Helix &helix,
        const float phi0Ref, const unsigned int startLayer, const unsigned int endLayer, const unsigned int maxOccupiedLayers,
        float &closestDistanceToHit, float &meanDistanceToHits)
    {
        if (startLayer > endLayer)
            return pandora::STATUS_CODE_INVALID_PARAMETER;

        const std::size_t nLD(dGeom.m_layers.size());
        if (0U == nLD)
            return pandora::STATUS_CODE_NOT_FOUND;

        const float xCentre(helix.GetXCentre());
        const float yCentre(helix.GetYCentre());
        const float radius(helix.GetRadius());
        const float tanLambda(helix.GetTanLambda());
        const float charge(helix.GetCharge());
        const float refZ(helix.GetReferencePoint().GetZ());
        const float twoPi(static_cast<float>(2. * std::acos(-1.0)));
        const float tanLambdaRadius(tanLambda * radius);
        const bool hasTanLambdaRadius(std::fabs(tanLambdaRadius) > 1.e-20);
        const float chargeRadiusTanLambda((charge * radius) * tanLambda);
        const float eps(std::numeric_limits<float>::epsilon());

        const FastLayerSpan *const layersD(&dGeom.m_layers[0]);
        const float *const dlx(&dGeom.m_lx[0]);
        const float *const dly(&dGeom.m_ly[0]);
        const float *const dlz(&dGeom.m_lz[0]);

        unsigned int nHits(0U), nOccupiedLayers(0U);
        float sumDistanceToHits(0.f), minDistanceToHit(std::numeric_limits<float>::max());

        for (std::size_t idxL = 0U; idxL < nLD; ++idxL)
        {
            const FastLayerSpan &span(layersD[idxL]);
            if (span.m_pseudoLayer < startLayer)
                continue;
            if (span.m_pseudoLayer > endLayer)
                break;

            if (++nOccupiedLayers > maxOccupiedLayers)
                break;

            const unsigned int endHit(span.m_start + span.m_count);
            for (unsigned int h = span.m_start; h < endHit; ++h)
            {
                const float px(dlx[h]);
                const float py(dly[h]);
                const float pz(dlz[h]);

                const float phi(std::atan2(py - yCentre, px - xCentre));

                int nCircles(0);
                if (hasTanLambdaRadius)
                {
                    const float xCircles(((phi0Ref - phi) - ((charge * (pz - refZ)) / tanLambdaRadius)) / twoPi);

                    int n1(0), n2(0);
                    if (xCircles >= eps)
                    {
                        n1 = static_cast<int>(xCircles);
                        n2 = n1 + 1;
                    }
                    else
                    {
                        n1 = static_cast<int>(xCircles) - 1;
                        n2 = n1 + 1;
                    }

                    nCircles = ((std::fabs(n1 - xCircles) < std::fabs(n2 - xCircles)) ? n1 : n2);
                }

                const float dPhi(((twoPi * static_cast<float>(nCircles)) + phi) - phi0Ref);
                const float zOnHelix(refZ - (chargeRadiusTanLambda * dPhi));

                const float distX(std::fabs(xCentre - px));
                const float distY(std::fabs(yCentre - py));
                const float distZ(std::fabs(zOnHelix - pz));

                float distXY(std::sqrt((distX * distX) + (distY * distY)));
                distXY = std::fabs(distXY - radius);

                const float hitDist(std::sqrt((distXY * distXY) + (distZ * distZ)));

                if (hitDist < minDistanceToHit)
                    minDistanceToHit = hitDist;

                sumDistanceToHits += hitDist;
                ++nHits;
            }
        }

        if (0U != nHits)
        {
            meanDistanceToHits = sumDistanceToHits / static_cast<float>(nHits);
            closestDistanceToHit = minDistanceToHit;
            return pandora::STATUS_CODE_SUCCESS;
        }

        return pandora::STATUS_CODE_NOT_FOUND;
    }

    const pandora::Cluster             *m_pCluster;         ///< Associated cluster pointer
    unsigned int                        m_nHits;            ///< pCluster->GetNCaloHits()
    unsigned int                        m_actualHits;       ///< Number of hits in SoA arrays
    unsigned int                        m_innerLayer;       ///< Inner pseudo layer
    unsigned int                        m_outerLayer;       ///< Outer pseudo layer
    float                               m_minX;             ///< Cluster tight min X
    float                               m_minY;             ///< Cluster tight min Y
    float                               m_minZ;             ///< Cluster tight min Z
    float                               m_maxX;             ///< Cluster tight max X
    float                               m_maxY;             ///< Cluster tight max Y
    float                               m_maxZ;             ///< Cluster tight max Z
    float                               m_maxCellLengthScale; ///< Maximum cell length scale across all cluster hits
    pandora::CartesianVector            m_sphereCentre;     ///< Exact bounding sphere centre
    float                               m_sphereRadius;     ///< Exact bounding sphere radius

    mutable pandora::CartesianVector    m_initialDir;       ///< Lazily cached GetInitialDirection()
    mutable float                       m_initialDirMagSq;  ///< Magnitude squared of m_initialDir
    mutable bool                        m_hasInitialDir;    ///< Whether m_initialDir is populated
    mutable pandora::CartesianVector    m_coneApex;         ///< Lazily cached parent cone apex
    mutable pandora::CartesianVector    m_coneDirection;    ///< Lazily cached parent cone unit direction
    mutable bool                        m_hasConeAxis;      ///< Whether m_coneApex / m_coneDirection are populated
    mutable bool                        m_bvhReady;         ///< Whether BVH has been built (or skipped for small clusters)

    std::vector<float>                  m_lx;               ///< Layer-ordered hit X
    std::vector<float>                  m_ly;               ///< Layer-ordered hit Y
    std::vector<float>                  m_lz;               ///< Layer-ordered hit Z
    std::vector<float>                  m_lCellScale;       ///< Layer-ordered hit cell length scale
    std::vector<FastLayerSpan>          m_layers;           ///< Sorted occupied pseudo layers

    mutable std::vector<float>          m_bx;               ///< BVH-permuted hit X
    mutable std::vector<float>          m_by;               ///< BVH-permuted hit Y
    mutable std::vector<float>          m_bz;               ///< BVH-permuted hit Z
    mutable std::vector<FastBVHNode>    m_bvhNodes;         ///< Flat BVH nodes (root at 0)
    mutable std::vector<FastBVHNode>    m_leafNodes;        ///< Leaf BVH nodes for daughter group-skipping

private:
    void BuildBVH(const unsigned int actualHits) const
    {
        std::vector<unsigned int> perm(actualHits);
        for (unsigned int i = 0U; i < actualHits; ++i)
            perm[i] = i;

        const unsigned int estLeaves((actualHits + static_cast<unsigned int>(LEAF_SIZE) - 1U) / static_cast<unsigned int>(LEAF_SIZE));
        m_bvhNodes.reserve(2U * estLeaves + 2U);
        m_leafNodes.reserve(estLeaves + 1U);

        m_bvhNodes.push_back(FastBVHNode());

        struct BuildTask
        {
            int m_nodeIdx;
            int m_lo;
            int m_hi;
        };

        BuildTask stack[64];
        int sp(0);
        stack[sp].m_nodeIdx = 0;
        stack[sp].m_lo = 0;
        stack[sp].m_hi = static_cast<int>(actualHits);
        ++sp;

        const float *const lxPtr(&m_lx[0]);
        const float *const lyPtr(&m_ly[0]);
        const float *const lzPtr(&m_lz[0]);

        while (sp > 0)
        {
            --sp;
            const BuildTask task(stack[sp]);

            float nMinX(std::numeric_limits<float>::max());
            float nMinY(std::numeric_limits<float>::max());
            float nMinZ(std::numeric_limits<float>::max());
            float nMaxX(-std::numeric_limits<float>::max());
            float nMaxY(-std::numeric_limits<float>::max());
            float nMaxZ(-std::numeric_limits<float>::max());

            for (int k = task.m_lo; k < task.m_hi; ++k)
            {
                const unsigned int src(perm[k]);
                const float hx(lxPtr[src]);
                const float hy(lyPtr[src]);
                const float hz(lzPtr[src]);
                if (hx < nMinX) nMinX = hx;
                if (hy < nMinY) nMinY = hy;
                if (hz < nMinZ) nMinZ = hz;
                if (hx > nMaxX) nMaxX = hx;
                if (hy > nMaxY) nMaxY = hy;
                if (hz > nMaxZ) nMaxZ = hz;
            }

            const int cnt(task.m_hi - task.m_lo);
            m_bvhNodes[task.m_nodeIdx].m_minX = nMinX;
            m_bvhNodes[task.m_nodeIdx].m_minY = nMinY;
            m_bvhNodes[task.m_nodeIdx].m_minZ = nMinZ;
            m_bvhNodes[task.m_nodeIdx].m_maxX = nMaxX;
            m_bvhNodes[task.m_nodeIdx].m_maxY = nMaxY;
            m_bvhNodes[task.m_nodeIdx].m_maxZ = nMaxZ;

            if (cnt <= static_cast<int>(LEAF_SIZE))
            {
                m_bvhNodes[task.m_nodeIdx].m_leftOrStart = task.m_lo;
                m_bvhNodes[task.m_nodeIdx].m_count = cnt;
                m_leafNodes.push_back(m_bvhNodes[task.m_nodeIdx]);
            }
            else
            {
                const float ex(nMaxX - nMinX);
                const float ey(nMaxY - nMinY);
                const float ez(nMaxZ - nMinZ);
                const int axis = ((ex >= ey) && (ex >= ez)) ? 0 : ((ey >= ez) ? 1 : 2);
                const float *const coordArr = (0 == axis) ? lxPtr : ((1 == axis) ? lyPtr : lzPtr);
                const int mid(task.m_lo + (cnt / 2));

                std::nth_element(perm.begin() + task.m_lo, perm.begin() + mid, perm.begin() + task.m_hi,
                    [coordArr](const unsigned int a, const unsigned int b) { return coordArr[a] < coordArr[b]; });

                const int leftIdx(static_cast<int>(m_bvhNodes.size()));
                m_bvhNodes[task.m_nodeIdx].m_leftOrStart = leftIdx;
                m_bvhNodes[task.m_nodeIdx].m_count = 0;

                m_bvhNodes.push_back(FastBVHNode());
                m_bvhNodes.push_back(FastBVHNode());

                stack[sp].m_nodeIdx = leftIdx + 1;
                stack[sp].m_lo = mid;
                stack[sp].m_hi = task.m_hi;
                ++sp;

                stack[sp].m_nodeIdx = leftIdx;
                stack[sp].m_lo = task.m_lo;
                stack[sp].m_hi = mid;
                ++sp;
            }
        }

        m_bx.resize(actualHits);
        m_by.resize(actualHits);
        m_bz.resize(actualHits);
        float *const bxPtr(&m_bx[0]);
        float *const byPtr(&m_by[0]);
        float *const bzPtr(&m_bz[0]);

        for (unsigned int k = 0U; k < actualHits; ++k)
        {
            const unsigned int src(perm[k]);
            bxPtr[k] = lxPtr[src];
            byPtr[k] = lyPtr[src];
            bzPtr[k] = lzPtr[src];
        }
    }
};

} // namespace lc_content

#endif // #ifndef LC_FAST_CLUSTER_GEOM_H
