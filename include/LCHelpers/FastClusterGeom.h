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

#if defined(__AVX2__)
#include <immintrin.h>
#endif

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
 *  @brief  4-wide SIMD interior BVH node (16-byte aligned 4-child SoA AABBs)
 */
struct alignas(16) FastQBVHNode
{
    float           m_minX[4];              ///< 4-child min X (+inf for empty slots)
    float           m_maxX[4];              ///< 4-child max X (-inf for empty slots)
    float           m_minY[4];              ///< 4-child min Y
    float           m_maxY[4];              ///< 4-child max Y
    float           m_minZ[4];              ///< 4-child min Z
    float           m_maxZ[4];              ///< 4-child max Z
    int             m_child[4];             ///< Interior: QBVH node index; Leaf: start index in m_bx/y/z
    int             m_count[4];             ///< >0 for leaf hit count, 0 for interior QBVH node, -1 for empty slot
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
        m_qbvhNodes.clear();

        const pandora::OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        m_lx.reserve(m_nHits + 8U);
        m_ly.reserve(m_nHits + 8U);
        m_lz.reserve(m_nHits + 8U);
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

        unsigned int i(0U);
#if defined(__AVX2__)
        if (actualHits >= 8U)
        {
            const __m256 vcx = _mm256_set1_ps(cx);
            const __m256 vcy = _mm256_set1_ps(cy);
            const __m256 vcz = _mm256_set1_ps(cz);
            __m256 vMax = _mm256_setzero_ps();
            for (; i + 8U <= actualHits; i += 8U)
            {
                const __m256 dx = _mm256_sub_ps(vcx, _mm256_loadu_ps(lxPtr + i));
                const __m256 dy = _mm256_sub_ps(vcy, _mm256_loadu_ps(lyPtr + i));
                const __m256 dz = _mm256_sub_ps(vcz, _mm256_loadu_ps(lzPtr + i));
                const __m256 distSq = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
                vMax = _mm256_max_ps(vMax, distSq);
            }
            const __m128 lo = _mm256_castps256_ps128(vMax);
            const __m128 hi = _mm256_extractf128_ps(vMax, 1);
            __m128 m4 = _mm_max_ps(lo, hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            maxDistanceSquared = _mm_cvtss_f32(m4);
        }
#endif
        for (; i < actualHits; ++i)
        {
            const float dx(cx - lxPtr[i]);
            const float dy(cy - lyPtr[i]);
            const float dz(cz - lzPtr[i]);
            const float distSq(((dx * dx) + (dy * dy)) + (dz * dz));
            if (distSq > maxDistanceSquared)
                maxDistanceSquared = distSq;
        }
        m_sphereRadius = std::sqrt(maxDistanceSquared);

        const unsigned int paddedHits((actualHits + 7U) & ~7U);
        const float posInf(std::numeric_limits<float>::infinity());
        for (unsigned int p = actualHits; p < paddedHits; ++p)
        {
            m_lx.push_back(posInf);
            m_ly.push_back(posInf);
            m_lz.push_back(posInf);
        }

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
     *  @brief  Squared distance lower bound from query point to 3D AABB
     */
    static inline float BoxPointDistSq(
        const float minX, const float minY, const float minZ,
        const float maxX, const float maxY, const float maxZ,
        const float qx, const float qy, const float qz)
    {
        const float dx = std::max(std::max(minX - qx, qx - maxX), 0.f);
        const float dy = std::max(std::max(minY - qy, qy - maxY), 0.f);
        const float dz = std::max(std::max(minZ - qz, qz - maxZ), 0.f);
        return ((dx * dx) + (dy * dy)) + (dz * dz);
    }

    /**
     *  @brief  Squared distance lower bound from query point to BVH node AABB
     */
    static inline float NodePointDistSq(const FastBVHNode &node, const float qx, const float qy, const float qz)
    {
        const float dx = std::max(std::max(node.m_minX - qx, qx - node.m_maxX), 0.f);
        const float dy = std::max(std::max(node.m_minY - qy, qy - node.m_maxY), 0.f);
        const float dz = std::max(std::max(node.m_minZ - qz, qz - node.m_maxZ), 0.f);
        return ((dx * dx) + (dy * dy)) + (dz * dz);
    }

#if defined(__AVX2__)
    /**
     *  @brief  8-wide AVX2 exact IEEE-754 leaf squared-distance reduction (m_bx/y/z padded to multiple of 8 with +inf)
     */
    static inline float LeafNearestSqAVX2(const float *const bx, const float *const by, const float *const bz,
        const int start, const int count, const __m256 vqx, const __m256 vqy, const __m256 vqz, const float best)
    {
        const __m256 dx0 = _mm256_sub_ps(vqx, _mm256_loadu_ps(bx + start));
        const __m256 dy0 = _mm256_sub_ps(vqy, _mm256_loadu_ps(by + start));
        const __m256 dz0 = _mm256_sub_ps(vqz, _mm256_loadu_ps(bz + start));
        __m256 minVec = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx0, dx0), _mm256_mul_ps(dy0, dy0)), _mm256_mul_ps(dz0, dz0));

        if (count > 8)
        {
            const int s2(start + 8);
            const __m256 dx1 = _mm256_sub_ps(vqx, _mm256_loadu_ps(bx + s2));
            const __m256 dy1 = _mm256_sub_ps(vqy, _mm256_loadu_ps(by + s2));
            const __m256 dz1 = _mm256_sub_ps(vqz, _mm256_loadu_ps(bz + s2));
            const __m256 d2_1 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx1, dx1), _mm256_mul_ps(dy1, dy1)), _mm256_mul_ps(dz1, dz1));
            minVec = _mm256_min_ps(minVec, d2_1);
        }

        const __m128 lo = _mm256_castps256_ps128(minVec);
        const __m128 hi = _mm256_extractf128_ps(minVec, 1);
        __m128 m4 = _mm_min_ps(lo, hi);
        m4 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_min_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float leafMin(_mm_cvtss_f32(m4));
        return (leafMin < best) ? leafMin : best;
    }
#endif

    enum { MAX_SHORTLIST_LEAVES = 32 };

    struct alignas(32) FastShortlistSoA
    {
        float   m_minX[MAX_SHORTLIST_LEAVES];
        float   m_maxX[MAX_SHORTLIST_LEAVES];
        float   m_minY[MAX_SHORTLIST_LEAVES];
        float   m_maxY[MAX_SHORTLIST_LEAVES];
        float   m_minZ[MAX_SHORTLIST_LEAVES];
        float   m_maxZ[MAX_SHORTLIST_LEAVES];
        int     m_start[MAX_SHORTLIST_LEAVES];
        int     m_count[MAX_SHORTLIST_LEAVES];
        int     m_nLeaves;
        int     m_padded8;
    };

    /**
     *  @brief  Collect up to MAX_SHORTLIST_LEAVES (32) parent QBVH leaves whose AABB is strictly within boundSq of query box
     *          into 8-lane padded SoA arrays. Returns 0..MAX_SHORTLIST_LEAVES on exact shortlist, or -1 if >32 leaves or non-QBVH.
     */
    inline int BuildShortlistBounded(
        const float qMinX, const float qMinY, const float qMinZ,
        const float qMaxX, const float qMaxY, const float qMaxZ,
        const float boundSq, const int prevWitStart, FastShortlistSoA &out, int &outWitSlot) const
    {
        if (BoxBoxDistSq(qMinX, qMinY, qMinZ, qMaxX, qMaxY, qMaxZ,
                m_minX, m_minY, m_minZ, m_maxX, m_maxY, m_maxZ) >= boundSq)
        {
            out.m_nLeaves = 0;
            out.m_padded8 = 0;
            outWitSlot = 0;
            return 0;
        }

#if defined(__AVX2__)
        if (m_qbvhNodes.empty())
            return -1;

        const FastQBVHNode *const qnodes(&m_qbvhNodes[0]);
        const __m128 vqMinX = _mm_set1_ps(qMinX);
        const __m128 vqMaxX = _mm_set1_ps(qMaxX);
        const __m128 vqMinY = _mm_set1_ps(qMinY);
        const __m128 vqMaxY = _mm_set1_ps(qMaxY);
        const __m128 vqMinZ = _mm_set1_ps(qMinZ);
        const __m128 vqMaxZ = _mm_set1_ps(qMaxZ);
        const __m128 vZero = _mm_setzero_ps();
        const __m128 vBound = _mm_set1_ps(boundSq);

        int stack[64];
        int sp(0);
        stack[sp++] = 0;
        int nOut(0);
        int witSlot(0);

        while (sp > 0)
        {
            const FastQBVHNode &qn(qnodes[stack[--sp]]);
            const __m128 dx = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minX), vqMaxX),
                                                    _mm_sub_ps(vqMinX, _mm_load_ps(qn.m_maxX))), vZero);
            const __m128 dy = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minY), vqMaxY),
                                                    _mm_sub_ps(vqMinY, _mm_load_ps(qn.m_maxY))), vZero);
            const __m128 dz = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minZ), vqMaxZ),
                                                    _mm_sub_ps(vqMinZ, _mm_load_ps(qn.m_maxZ))), vZero);
            const __m128 distSq = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)), _mm_mul_ps(dz, dz));
            int mask(_mm_movemask_ps(_mm_cmp_ps(distSq, vBound, _CMP_LT_OQ)));

            while (0 != mask)
            {
                const int c(__builtin_ctz(static_cast<unsigned int>(mask)));
                mask &= (mask - 1);
                const int cnt(qn.m_count[c]);
                if (cnt > 0)
                {
                    if (nOut >= static_cast<int>(MAX_SHORTLIST_LEAVES))
                        return -1;
                    const int childStart(qn.m_child[c]);
                    if (childStart == prevWitStart)
                        witSlot = nOut;
                    out.m_minX[nOut] = qn.m_minX[c];
                    out.m_maxX[nOut] = qn.m_maxX[c];
                    out.m_minY[nOut] = qn.m_minY[c];
                    out.m_maxY[nOut] = qn.m_maxY[c];
                    out.m_minZ[nOut] = qn.m_minZ[c];
                    out.m_maxZ[nOut] = qn.m_maxZ[c];
                    out.m_start[nOut] = childStart;
                    out.m_count[nOut] = cnt;
                    ++nOut;
                }
                else if (0 == cnt)
                {
                    stack[sp++] = qn.m_child[c];
                }
            }
        }

        out.m_nLeaves = nOut;
        outWitSlot = witSlot;
        if (0 == nOut)
        {
            out.m_padded8 = 0;
            return 0;
        }

        const int padded8((nOut + 7) & ~7);
        out.m_padded8 = padded8;
        const float posInf(std::numeric_limits<float>::infinity());
        const float negInf(-std::numeric_limits<float>::infinity());
        for (int p = nOut; p < padded8; ++p)
        {
            out.m_minX[p] = posInf;
            out.m_maxX[p] = negInf;
            out.m_minY[p] = 0.f;
            out.m_maxY[p] = 0.f;
            out.m_minZ[p] = 0.f;
            out.m_maxZ[p] = 0.f;
            out.m_start[p] = 0;
            out.m_count[p] = 0;
        }
        return nOut;
#else
        (void) prevWitStart;
        (void) out;
        (void) outWitSlot;
        return -1;
#endif
    }

#if defined(__AVX2__)
    /**
     *  @brief  8-wide AVX2 leaf-box + witness-snap query against a pre-filtered FastShortlistSoA (nLeaves >= 1)
     */
    inline float QueryShortlistSnapAVX2(const FastShortlistSoA &sl, const float qx, const float qy, const float qz,
        const float loEff, const float hiEff, const float mGoal, int &witSlot) const
    {
        const float *const bx(&m_bx[0]);
        const float *const by(&m_by[0]);
        const float *const bz(&m_bz[0]);
        const __m256 vqx8 = _mm256_set1_ps(qx);
        const __m256 vqy8 = _mm256_set1_ps(qy);
        const __m256 vqz8 = _mm256_set1_ps(qz);

        const int evaledWitSlot(witSlot);
        float bestSq(LeafNearestSqAVX2(bx, by, bz, sl.m_start[evaledWitSlot], sl.m_count[evaledWitSlot],
            vqx8, vqy8, vqz8, std::numeric_limits<float>::max()));

        if (1 == sl.m_nLeaves)
            return bestSq;

        auto calcCap = [&](const float curBest) -> float
        {
            const float effM = (curBest < mGoal) ? curBest : mGoal;
            if (!(curBest >= loEff))
                return effM;
            if (!(curBest >= hiEff))
                return (effM > loEff) ? effM : loEff;
            return (effM > hiEff) ? effM : hiEff;
        };

        float searchCap(calcCap(bestSq));
        const __m256 vZero8 = _mm256_setzero_ps();
        const int padded8(sl.m_padded8);

        for (int g = 0; g < padded8; g += 8)
        {
            const __m256 dx = _mm256_max_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(sl.m_minX + g), vqx8),
                                                          _mm256_sub_ps(vqx8, _mm256_loadu_ps(sl.m_maxX + g))), vZero8);
            const __m256 dy = _mm256_max_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(sl.m_minY + g), vqy8),
                                                          _mm256_sub_ps(vqy8, _mm256_loadu_ps(sl.m_maxY + g))), vZero8);
            const __m256 dz = _mm256_max_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(sl.m_minZ + g), vqz8),
                                                          _mm256_sub_ps(vqz8, _mm256_loadu_ps(sl.m_maxZ + g))), vZero8);
            const __m256 distSq = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
            int mask(_mm256_movemask_ps(_mm256_cmp_ps(distSq, _mm256_set1_ps(searchCap), _CMP_LT_OQ)));

            if ((evaledWitSlot >= g) && (evaledWitSlot < (g + 8)))
                mask &= ~(1 << (evaledWitSlot - g));

            while (0 != mask)
            {
                const int bit(__builtin_ctz(static_cast<unsigned int>(mask)));
                mask &= (mask - 1);
                const int slot(g + bit);
                const int cnt(sl.m_count[slot]);
                if (cnt > 0)
                {
                    const float dLeaf = LeafNearestSqAVX2(bx, by, bz, sl.m_start[slot], cnt, vqx8, vqy8, vqz8, bestSq);
                    if (dLeaf < bestSq)
                    {
                        bestSq = dLeaf;
                        witSlot = slot;
                        searchCap = calcCap(bestSq);
                    }
                }
            }
        }

        return bestSq;
    }
#endif

    /**
     *  @brief  Exact check for whether any parent leaf AABB is strictly within boundSq of query box,
     *          stopping at the very first matching leaf and outputting its (start, count) as an initial witness.
     */
    inline bool HasAnyLeafWithinBoxBounded(
        const float qMinX, const float qMinY, const float qMinZ,
        const float qMaxX, const float qMaxY, const float qMaxZ,
        const float boundSq, int &outLeafStart, int &outLeafCnt) const
    {
        if (BoxBoxDistSq(qMinX, qMinY, qMinZ, qMaxX, qMaxY, qMaxZ,
                m_minX, m_minY, m_minZ, m_maxX, m_maxY, m_maxZ) >= boundSq)
        {
            return false;
        }

#if defined(__AVX2__)
        if (m_qbvhNodes.empty())
        {
            outLeafStart = 0;
            outLeafCnt = 0;
            return true;
        }

        const FastQBVHNode *const qnodes(&m_qbvhNodes[0]);
        const __m128 vqMinX = _mm_set1_ps(qMinX);
        const __m128 vqMaxX = _mm_set1_ps(qMaxX);
        const __m128 vqMinY = _mm_set1_ps(qMinY);
        const __m128 vqMaxY = _mm_set1_ps(qMaxY);
        const __m128 vqMinZ = _mm_set1_ps(qMinZ);
        const __m128 vqMaxZ = _mm_set1_ps(qMaxZ);
        const __m128 vZero = _mm_setzero_ps();
        const __m128 vBound = _mm_set1_ps(boundSq);

        int stack[64];
        int sp(0);
        stack[sp++] = 0;

        while (sp > 0)
        {
            const FastQBVHNode &qn(qnodes[stack[--sp]]);
            const __m128 dx = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minX), vqMaxX),
                                                    _mm_sub_ps(vqMinX, _mm_load_ps(qn.m_maxX))), vZero);
            const __m128 dy = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minY), vqMaxY),
                                                    _mm_sub_ps(vqMinY, _mm_load_ps(qn.m_maxY))), vZero);
            const __m128 dz = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minZ), vqMaxZ),
                                                    _mm_sub_ps(vqMinZ, _mm_load_ps(qn.m_maxZ))), vZero);
            const __m128 distSq = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)), _mm_mul_ps(dz, dz));
            int mask(_mm_movemask_ps(_mm_cmp_ps(distSq, vBound, _CMP_LT_OQ)));

            while (0 != mask)
            {
                const int c(__builtin_ctz(static_cast<unsigned int>(mask)));
                mask &= (mask - 1);
                const int cnt(qn.m_count[c]);
                if (cnt > 0)
                {
                    outLeafStart = qn.m_child[c];
                    outLeafCnt = cnt;
                    return true;
                }
                if (0 == cnt)
                    stack[sp++] = qn.m_child[c];
            }
        }

        return false;
#else
        outLeafStart = 0;
        outLeafCnt = 0;
        return true;
#endif
    }

    /**
     *  @brief  Coherent witness-leaf + dynamic radius-collapse query:
     *          Given 0 <= loEff <= hiEff and mGoal >= 0, returns an actual parent hit squared distance d2
     *          (or +FLT_MAX) guaranteed to equal the exact minimum D_i whenever D_i < mGoal, while
     *          preserving exact booleans (D_i < loEff) and (D_i < hiEff).
     */
    inline float QueryCloseHitSnap(const float qx, const float qy, const float qz,
        const float loEff, const float hiEff, const float mGoal, int &witStart, int &witCnt) const
    {
        if (0U == m_actualHits)
            return std::numeric_limits<float>::max();

        this->EnsureBVH();

#if defined(__AVX2__)
        if (m_qbvhNodes.empty())
        {
            const float initCap = (mGoal > hiEff) ? mGoal : hiEff;
            if (BoxPointDistSq(m_minX, m_minY, m_minZ, m_maxX, m_maxY, m_maxZ, qx, qy, qz) >= initCap)
                return std::numeric_limits<float>::max();

            const float *const px(&m_lx[0]);
            const float *const py(&m_ly[0]);
            const float *const pz(&m_lz[0]);
            const unsigned int n(m_actualHits);
            const __m256 vqx = _mm256_set1_ps(qx);
            const __m256 vqy = _mm256_set1_ps(qy);
            const __m256 vqz = _mm256_set1_ps(qz);

            const __m256 dx0 = _mm256_sub_ps(vqx, _mm256_loadu_ps(px));
            const __m256 dy0 = _mm256_sub_ps(vqy, _mm256_loadu_ps(py));
            const __m256 dz0 = _mm256_sub_ps(vqz, _mm256_loadu_ps(pz));
            __m256 minVec = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx0, dx0), _mm256_mul_ps(dy0, dy0)), _mm256_mul_ps(dz0, dz0));

            for (unsigned int i = 8U; i < n; i += 8U)
            {
                const __m256 dx = _mm256_sub_ps(vqx, _mm256_loadu_ps(px + i));
                const __m256 dy = _mm256_sub_ps(vqy, _mm256_loadu_ps(py + i));
                const __m256 dz = _mm256_sub_ps(vqz, _mm256_loadu_ps(pz + i));
                const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
                minVec = _mm256_min_ps(minVec, d2);
            }

            const __m128 lo = _mm256_castps256_ps128(minVec);
            const __m128 hi = _mm256_extractf128_ps(minVec, 1);
            __m128 m4 = _mm_min_ps(lo, hi);
            m4 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_min_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            return _mm_cvtss_f32(m4);
        }

        const float *const bx(&m_bx[0]);
        const float *const by(&m_by[0]);
        const float *const bz(&m_bz[0]);
        const __m256 vqx8 = _mm256_set1_ps(qx);
        const __m256 vqy8 = _mm256_set1_ps(qy);
        const __m256 vqz8 = _mm256_set1_ps(qz);

        float bestSq(std::numeric_limits<float>::max());
        int evaledWitStart(-1);
        if (witCnt > 0)
        {
            evaledWitStart = witStart;
            bestSq = LeafNearestSqAVX2(bx, by, bz, witStart, witCnt, vqx8, vqy8, vqz8, bestSq);
        }

        auto calcCap = [&](const float curBest) -> float
        {
            const float effM = (curBest < mGoal) ? curBest : mGoal;
            if (!(curBest >= loEff))
                return effM;
            if (!(curBest >= hiEff))
                return (effM > loEff) ? effM : loEff;
            return (effM > hiEff) ? effM : hiEff;
        };

        float searchCap(calcCap(bestSq));
        if (BoxPointDistSq(m_minX, m_minY, m_minZ, m_maxX, m_maxY, m_maxZ, qx, qy, qz) >= searchCap)
            return bestSq;

        struct QueryItem
        {
            int     m_nodeIdx;
            float   m_distSq;
        };

        const FastQBVHNode *const qnodes(&m_qbvhNodes[0]);
        const __m128 vqx4 = _mm_set1_ps(qx);
        const __m128 vqy4 = _mm_set1_ps(qy);
        const __m128 vqz4 = _mm_set1_ps(qz);
        const __m128 vZero4 = _mm_setzero_ps();

        QueryItem stack[64];
        int sp(0);
        stack[sp].m_nodeIdx = 0;
        stack[sp].m_distSq = 0.f;
        ++sp;

        alignas(16) float dArr[4];
        QueryItem localInt[4];

        while (sp > 0)
        {
            --sp;
            if (stack[sp].m_distSq >= searchCap)
                continue;

            const FastQBVHNode &qn(qnodes[stack[sp].m_nodeIdx]);
            const __m128 dx = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minX), vqx4),
                                                    _mm_sub_ps(vqx4, _mm_load_ps(qn.m_maxX))), vZero4);
            const __m128 dy = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minY), vqy4),
                                                    _mm_sub_ps(vqy4, _mm_load_ps(qn.m_maxY))), vZero4);
            const __m128 dz = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minZ), vqz4),
                                                    _mm_sub_ps(vqz4, _mm_load_ps(qn.m_maxZ))), vZero4);
            const __m128 distSq = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)), _mm_mul_ps(dz, dz));
            const int mask(_mm_movemask_ps(_mm_cmp_ps(distSq, _mm_set1_ps(searchCap), _CMP_LT_OQ)));
            if (0 == mask)
                continue;

            _mm_store_ps(dArr, distSq);

            int mLeaf(mask);
            while (0 != mLeaf)
            {
                const int c(__builtin_ctz(static_cast<unsigned int>(mLeaf)));
                mLeaf &= (mLeaf - 1);
                const int cnt(qn.m_count[c]);
                const int childStart(qn.m_child[c]);
                if ((cnt > 0) && (childStart != evaledWitStart) && (dArr[c] < searchCap))
                {
                    const float dLeaf = LeafNearestSqAVX2(bx, by, bz, childStart, cnt, vqx8, vqy8, vqz8, bestSq);
                    if (dLeaf < bestSq)
                    {
                        bestSq = dLeaf;
                        witStart = childStart;
                        witCnt = cnt;
                        searchCap = calcCap(bestSq);
                    }
                }
            }

            int nInt(0);
            int mInt(mask);
            while (0 != mInt)
            {
                const int c(__builtin_ctz(static_cast<unsigned int>(mInt)));
                mInt &= (mInt - 1);
                if ((0 == qn.m_count[c]) && (dArr[c] < searchCap))
                {
                    localInt[nInt].m_nodeIdx = qn.m_child[c];
                    localInt[nInt].m_distSq = dArr[c];
                    ++nInt;
                }
            }

            if (1 == nInt)
            {
                stack[sp++] = localInt[0];
            }
            else if (nInt >= 2)
            {
                for (int i = 1; i < nInt; ++i)
                {
                    const QueryItem key(localInt[i]);
                    int j(i - 1);
                    while ((j >= 0) && (localInt[j].m_distSq < key.m_distSq))
                    {
                        localInt[j + 1] = localInt[j];
                        --j;
                    }
                    localInt[j + 1] = key;
                }
                for (int i = 0; i < nInt; ++i)
                    stack[sp++] = localInt[i];
            }
        }

        return bestSq;
#else
        (void) witStart;
        (void) witCnt;
        const float initCap = (mGoal > hiEff) ? mGoal : hiEff;
        const float dFallback = this->NearestSquaredBounded(qx, qy, qz, initCap);
        return (dFallback < initCap) ? dFallback : std::numeric_limits<float>::max();
#endif
    }

    /**
     *  @brief  Exact bounded nearest-hit squared distance: returns min squared distance if < best, else best
     */
    inline float NearestSquaredBounded(const float qx, const float qy, const float qz, float best) const
    {
        if (0U == m_actualHits)
            return best;

        if (BoxPointDistSq(m_minX, m_minY, m_minZ, m_maxX, m_maxY, m_maxZ, qx, qy, qz) >= best)
            return best;

        this->EnsureBVH();

#if defined(__AVX2__)
        if (m_qbvhNodes.empty())
        {
            const float *const px(&m_lx[0]);
            const float *const py(&m_ly[0]);
            const float *const pz(&m_lz[0]);
            const unsigned int n(m_actualHits);
            const __m256 vqx = _mm256_set1_ps(qx);
            const __m256 vqy = _mm256_set1_ps(qy);
            const __m256 vqz = _mm256_set1_ps(qz);

            const __m256 dx0 = _mm256_sub_ps(vqx, _mm256_loadu_ps(px));
            const __m256 dy0 = _mm256_sub_ps(vqy, _mm256_loadu_ps(py));
            const __m256 dz0 = _mm256_sub_ps(vqz, _mm256_loadu_ps(pz));
            __m256 minVec = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx0, dx0), _mm256_mul_ps(dy0, dy0)), _mm256_mul_ps(dz0, dz0));

            for (unsigned int i = 8U; i < n; i += 8U)
            {
                const __m256 dx = _mm256_sub_ps(vqx, _mm256_loadu_ps(px + i));
                const __m256 dy = _mm256_sub_ps(vqy, _mm256_loadu_ps(py + i));
                const __m256 dz = _mm256_sub_ps(vqz, _mm256_loadu_ps(pz + i));
                const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
                minVec = _mm256_min_ps(minVec, d2);
            }

            const __m128 lo = _mm256_castps256_ps128(minVec);
            const __m128 hi = _mm256_extractf128_ps(minVec, 1);
            __m128 m4 = _mm_min_ps(lo, hi);
            m4 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_min_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            const float cMin(_mm_cvtss_f32(m4));
            return (cMin < best) ? cMin : best;
        }

        struct QueryItem
        {
            int     m_nodeIdx;
            float   m_distSq;
        };

        const FastQBVHNode *const qnodes(&m_qbvhNodes[0]);
        const float *const bx(&m_bx[0]);
        const float *const by(&m_by[0]);
        const float *const bz(&m_bz[0]);

        const __m128 vqx4 = _mm_set1_ps(qx);
        const __m128 vqy4 = _mm_set1_ps(qy);
        const __m128 vqz4 = _mm_set1_ps(qz);
        const __m128 vZero4 = _mm_setzero_ps();
        const __m256 vqx8 = _mm256_set1_ps(qx);
        const __m256 vqy8 = _mm256_set1_ps(qy);
        const __m256 vqz8 = _mm256_set1_ps(qz);

        QueryItem stack[64];
        int sp(0);
        stack[sp].m_nodeIdx = 0;
        stack[sp].m_distSq = 0.f;
        ++sp;

        alignas(16) float dArr[4];
        QueryItem localInt[4];

        while (sp > 0)
        {
            --sp;
            if (stack[sp].m_distSq >= best)
                continue;

            const FastQBVHNode &qn(qnodes[stack[sp].m_nodeIdx]);
            const __m128 dx = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minX), vqx4),
                                                    _mm_sub_ps(vqx4, _mm_load_ps(qn.m_maxX))), vZero4);
            const __m128 dy = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minY), vqy4),
                                                    _mm_sub_ps(vqy4, _mm_load_ps(qn.m_maxY))), vZero4);
            const __m128 dz = _mm_max_ps(_mm_max_ps(_mm_sub_ps(_mm_load_ps(qn.m_minZ), vqz4),
                                                    _mm_sub_ps(vqz4, _mm_load_ps(qn.m_maxZ))), vZero4);
            const __m128 distSq = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)), _mm_mul_ps(dz, dz));
            const int mask(_mm_movemask_ps(_mm_cmp_ps(distSq, _mm_set1_ps(best), _CMP_LT_OQ)));
            if (0 == mask)
                continue;

            _mm_store_ps(dArr, distSq);

            int mLeaf(mask);
            while (0 != mLeaf)
            {
                const int c(__builtin_ctz(static_cast<unsigned int>(mLeaf)));
                mLeaf &= (mLeaf - 1);
                const int cnt(qn.m_count[c]);
                if ((cnt > 0) && (dArr[c] < best))
                    best = LeafNearestSqAVX2(bx, by, bz, qn.m_child[c], cnt, vqx8, vqy8, vqz8, best);
            }

            int nInt(0);
            int mInt(mask);
            while (0 != mInt)
            {
                const int c(__builtin_ctz(static_cast<unsigned int>(mInt)));
                mInt &= (mInt - 1);
                if ((0 == qn.m_count[c]) && (dArr[c] < best))
                {
                    localInt[nInt].m_nodeIdx = qn.m_child[c];
                    localInt[nInt].m_distSq = dArr[c];
                    ++nInt;
                }
            }

            if (1 == nInt)
            {
                stack[sp++] = localInt[0];
            }
            else if (nInt >= 2)
            {
                for (int i = 1; i < nInt; ++i)
                {
                    const QueryItem key(localInt[i]);
                    int j(i - 1);
                    while ((j >= 0) && (localInt[j].m_distSq < key.m_distSq))
                    {
                        localInt[j + 1] = localInt[j];
                        --j;
                    }
                    localInt[j + 1] = key;
                }
                for (int i = 0; i < nInt; ++i)
                    stack[sp++] = localInt[i];
            }
        }

        return best;
#else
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
                    if (dR < best) { stack[sp].m_nodeIdx = rightIdx; stack[sp].m_distSq = dR; ++sp; }
                    if (dL < best) { stack[sp].m_nodeIdx = leftIdx; stack[sp].m_distSq = dL; ++sp; }
                }
                else
                {
                    if (dL < best) { stack[sp].m_nodeIdx = leftIdx; stack[sp].m_distSq = dL; ++sp; }
                    if (dR < best) { stack[sp].m_nodeIdx = rightIdx; stack[sp].m_distSq = dR; ++sp; }
                }
            }
        }

        return best;
#endif
    }

    /**
     *  @brief  Bounded HitDistanceComparison with daughter leaf-AABB group skipping, 32-leaf AVX2 shortlist, and witness-snap collapse.
     *          Returns true iff distanceToClosestHit <= maxCut (and populates exact closeHitFraction1/2).
     */
    static inline bool ComputeHitDistanceBounded(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float close1Sq, const float close2Sq, const float maxCut,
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

        const float loRaw = (close1Sq < close2Sq) ? close1Sq : close2Sq;
        const float hiRaw = (close1Sq > close2Sq) ? close1Sq : close2Sq;
        const float loEff = (loRaw > 0.f) ? loRaw : 0.f;
        const float hiEff = (hiRaw > 0.f) ? hiRaw : 0.f;
        const float cutoffSq = (maxCut < 1.e18f) ? (((maxCut * maxCut) * 1.0001f) + 1.e-3f) : std::numeric_limits<float>::max();

        unsigned int nCloseHits1(0U), nCloseHits2(0U);
        float minDistanceSquared(std::numeric_limits<float>::max());

        dGeom.EnsureBVH();
        pGeom.EnsureBVH();

        FastShortlistSoA sl;
        int witStart(-1), witCnt(0), witSlot(0);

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
                const float leafBound = (curCap > hiEff) ? curCap : hiEff;

                const int nShort = pGeom.BuildShortlistBounded(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    leafBound, witStart, sl, witSlot);
                if (0 == nShort)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
#if defined(__AVX2__)
                if (nShort > 0)
                {
                    for (int i = start; i < end; ++i)
                    {
                        const float mGoal = (minDistanceSquared < cutoffSq) ? minDistanceSquared : cutoffSq;
                        const float d2 = pGeom.QueryShortlistSnapAVX2(sl, dbx[i], dby[i], dbz[i], loEff, hiEff, mGoal, witSlot);

                        if ((d2 < mGoal) && (d2 < minDistanceSquared))
                            minDistanceSquared = d2;
                        if (d2 < close1Sq)
                            ++nCloseHits1;
                        if (d2 < close2Sq)
                            ++nCloseHits2;
                    }
                    witStart = sl.m_start[witSlot];
                    witCnt = sl.m_count[witSlot];
                    continue;
                }
#endif
                for (int i = start; i < end; ++i)
                {
                    const float mGoal = (minDistanceSquared < cutoffSq) ? minDistanceSquared : cutoffSq;
                    const float d2 = pGeom.QueryCloseHitSnap(dbx[i], dby[i], dbz[i], loEff, hiEff, mGoal, witStart, witCnt);

                    if ((d2 < mGoal) && (d2 < minDistanceSquared))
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
            const float initBound = (cutoffSq > hiEff) ? cutoffSq : hiEff;
            const int nShort = pGeom.BuildShortlistBounded(
                dGeom.m_minX, dGeom.m_minY, dGeom.m_minZ, dGeom.m_maxX, dGeom.m_maxY, dGeom.m_maxZ,
                initBound, witStart, sl, witSlot);
            if (0 != nShort)
            {
                const float *const dlx(&dGeom.m_lx[0]);
                const float *const dly(&dGeom.m_ly[0]);
                const float *const dlz(&dGeom.m_lz[0]);
                const unsigned int nD(dGeom.m_actualHits);

#if defined(__AVX2__)
                if (nShort > 0)
                {
                    for (unsigned int i = 0U; i < nD; ++i)
                    {
                        const float mGoal = (minDistanceSquared < cutoffSq) ? minDistanceSquared : cutoffSq;
                        const float d2 = pGeom.QueryShortlistSnapAVX2(sl, dlx[i], dly[i], dlz[i], loEff, hiEff, mGoal, witSlot);

                        if ((d2 < mGoal) && (d2 < minDistanceSquared))
                            minDistanceSquared = d2;
                        if (d2 < close1Sq)
                            ++nCloseHits1;
                        if (d2 < close2Sq)
                            ++nCloseHits2;
                    }
                }
                else
#endif
                {
                    for (unsigned int i = 0U; i < nD; ++i)
                    {
                        const float mGoal = (minDistanceSquared < cutoffSq) ? minDistanceSquared : cutoffSq;
                        const float d2 = pGeom.QueryCloseHitSnap(dlx[i], dly[i], dlz[i], loEff, hiEff, mGoal, witStart, witCnt);

                        if ((d2 < mGoal) && (d2 < minDistanceSquared))
                            minDistanceSquared = d2;
                        if (d2 < close1Sq)
                            ++nCloseHits1;
                        if (d2 < close2Sq)
                            ++nCloseHits2;
                    }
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

        int witStart(0), witCnt(0);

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
                int firstStart(0), firstCnt(0);
                if (!pGeom.HasAnyLeafWithinBoxBounded(
                        leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                        cutoffSq, firstStart, firstCnt))
                {
                    continue;
                }
                if (0 == witCnt)
                {
                    witStart = firstStart;
                    witCnt = firstCnt;
                }

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float d2 = pGeom.QueryCloseHitSnap(dbx[i], dby[i], dbz[i], 0.f, 0.f, cutoffSq, witStart, witCnt);
                    if ((d2 < cutoffSq) && !(std::sqrt(d2) > maxCut))
                        return true;
                }
            }
        }
        else
        {
            if (!pGeom.HasAnyLeafWithinBoxBounded(
                    dGeom.m_minX, dGeom.m_minY, dGeom.m_minZ, dGeom.m_maxX, dGeom.m_maxY, dGeom.m_maxZ,
                    cutoffSq, witStart, witCnt))
            {
                return false;
            }

            const float *const dlx(&dGeom.m_lx[0]);
            const float *const dly(&dGeom.m_ly[0]);
            const float *const dlz(&dGeom.m_lz[0]);
            const unsigned int nD(dGeom.m_actualHits);

            for (unsigned int i = 0U; i < nD; ++i)
            {
                const float d2 = pGeom.QueryCloseHitSnap(dlx[i], dly[i], dlz[i], 0.f, 0.f, cutoffSq, witStart, witCnt);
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

        int witStart(0), witCnt(0);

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
                int firstStart(0), firstCnt(0);
                if (!pGeom.HasAnyLeafWithinBoxBounded(
                        leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                        cutoffSq, firstStart, firstCnt))
                {
                    continue;
                }
                if (0 == witCnt)
                {
                    witStart = firstStart;
                    witCnt = firstCnt;
                }

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float d2 = pGeom.QueryCloseHitSnap(dbx[i], dby[i], dbz[i], 0.f, 0.f, cutoffSq, witStart, witCnt);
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
            if (!pGeom.HasAnyLeafWithinBoxBounded(
                    dGeom.m_minX, dGeom.m_minY, dGeom.m_minZ, dGeom.m_maxX, dGeom.m_maxY, dGeom.m_maxZ,
                    cutoffSq, witStart, witCnt))
            {
                return false;
            }

            const float *const dlx(&dGeom.m_lx[0]);
            const float *const dly(&dGeom.m_ly[0]);
            const float *const dlz(&dGeom.m_lz[0]);
            const unsigned int nD(dGeom.m_actualHits);

            for (unsigned int i = 0U; i < nD; ++i)
            {
                const float d2 = pGeom.QueryCloseHitSnap(dlx[i], dly[i], dlz[i], 0.f, 0.f, cutoffSq, witStart, witCnt);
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

        const float loRaw = (close1Sq < close2Sq) ? close1Sq : close2Sq;
        const float hiRaw = (close1Sq > close2Sq) ? close1Sq : close2Sq;
        const float loEff = (loRaw > 0.f) ? loRaw : 0.f;
        const float hiEff = (hiRaw > 0.f) ? hiRaw : 0.f;
        const float cutCapSq = (cutDist < 1.e18f) ?
            (((cutDist * cutDist) * 1.0001f) + 1.e-3f) : std::numeric_limits<float>::max();

        unsigned int nCloseHits1(0U), nCloseHits2(0U);
        float minDistanceSquared(std::numeric_limits<float>::max());

        dGeom.EnsureBVH();
        pGeom.EnsureBVH();

        FastShortlistSoA sl;
        int witStart(-1), witCnt(0), witSlot(0);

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
                const float leafBound = (curCap > hiEff) ? curCap : hiEff;

                const int nShort = pGeom.BuildShortlistBounded(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    leafBound, witStart, sl, witSlot);
                if (0 == nShort)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
#if defined(__AVX2__)
                if (nShort > 0)
                {
                    for (int i = start; i < end; ++i)
                    {
                        const float mGoal = (minDistanceSquared < cutCapSq) ? minDistanceSquared : cutCapSq;
                        const float d2 = pGeom.QueryShortlistSnapAVX2(sl, dbx[i], dby[i], dbz[i], loEff, hiEff, mGoal, witSlot);

                        if ((d2 < mGoal) && (d2 < minDistanceSquared))
                            minDistanceSquared = d2;
                        if (d2 < close1Sq)
                            ++nCloseHits1;
                        if (d2 < close2Sq)
                            ++nCloseHits2;
                    }
                    witStart = sl.m_start[witSlot];
                    witCnt = sl.m_count[witSlot];
                    continue;
                }
#endif
                for (int i = start; i < end; ++i)
                {
                    const float mGoal = (minDistanceSquared < cutCapSq) ? minDistanceSquared : cutCapSq;
                    const float d2 = pGeom.QueryCloseHitSnap(dbx[i], dby[i], dbz[i], loEff, hiEff, mGoal, witStart, witCnt);

                    if ((d2 < mGoal) && (d2 < minDistanceSquared))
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
            const float initBound = (cutCapSq > hiEff) ? cutCapSq : hiEff;
            const int nShort = pGeom.BuildShortlistBounded(
                dGeom.m_minX, dGeom.m_minY, dGeom.m_minZ, dGeom.m_maxX, dGeom.m_maxY, dGeom.m_maxZ,
                initBound, witStart, sl, witSlot);
            if (0 == nShort)
            {
                distanceToClosestHit = std::numeric_limits<float>::max();
                closeHitFraction1 = 0.f;
                closeHitFraction2 = 0.f;
                return false;
            }

            const float *const dlx(&dGeom.m_lx[0]);
            const float *const dly(&dGeom.m_ly[0]);
            const float *const dlz(&dGeom.m_lz[0]);
            const unsigned int nD(dGeom.m_actualHits);

#if defined(__AVX2__)
            if (nShort > 0)
            {
                for (unsigned int i = 0U; i < nD; ++i)
                {
                    const float mGoal = (minDistanceSquared < cutCapSq) ? minDistanceSquared : cutCapSq;
                    const float d2 = pGeom.QueryShortlistSnapAVX2(sl, dlx[i], dly[i], dlz[i], loEff, hiEff, mGoal, witSlot);

                    if ((d2 < mGoal) && (d2 < minDistanceSquared))
                        minDistanceSquared = d2;
                    if (d2 < close1Sq)
                        ++nCloseHits1;
                    if (d2 < close2Sq)
                        ++nCloseHits2;
                }
            }
            else
#endif
            {
                for (unsigned int i = 0U; i < nD; ++i)
                {
                    const float mGoal = (minDistanceSquared < cutCapSq) ? minDistanceSquared : cutCapSq;
                    const float d2 = pGeom.QueryCloseHitSnap(dlx[i], dly[i], dlz[i], loEff, hiEff, mGoal, witStart, witCnt);

                    if ((d2 < mGoal) && (d2 < minDistanceSquared))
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
     *  @brief  Two-stage tightened HitDistanceComparison with 32-leaf AVX2 shortlist and witness-snap collapse.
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

        const float loRaw = (close1Sq < close2Sq) ? close1Sq : close2Sq;
        const float hiRaw = (close1Sq > close2Sq) ? close1Sq : close2Sq;
        const float loEff = (loRaw > 0.f) ? loRaw : 0.f;
        const float hiEff = (hiRaw > 0.f) ? hiRaw : 0.f;
        const float effBoolCut = std::min(maxCut, std::max(exactDistCut, boolHitCut));
        const float effExactCut = std::min(effBoolCut, exactDistCut);

        const float exactCapSq = ((effExactCut * effExactCut) * 1.0001f) + 1.e-3f;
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

        auto getMGoal = [&](const float curMinSq) -> float
        {
            if (curMinSq <= exactCapSq)
                return curMinSq;
            if ((curMinSq <= boolProveSq) || (boolEqExact && (curMinSq <= maxProveSq)))
                return exactCapSq;
            if (curMinSq <= maxProveSq)
                return boolCapSq;
            return (curMinSq < maxCapSq) ? curMinSq : maxCapSq;
        };

        dGeom.EnsureBVH();
        pGeom.EnsureBVH();

        FastShortlistSoA sl;
        int witStart(-1), witCnt(0), witSlot(0);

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
                const float mGoalLeaf = getMGoal(minDistanceSquared);
                const float leafBound = (mGoalLeaf > hiEff) ? mGoalLeaf : hiEff;

                const int nShort = pGeom.BuildShortlistBounded(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    leafBound, witStart, sl, witSlot);
                if (0 == nShort)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
#if defined(__AVX2__)
                if (nShort > 0)
                {
                    for (int i = start; i < end; ++i)
                    {
                        const float mGoal = getMGoal(minDistanceSquared);
                        const float d2 = pGeom.QueryShortlistSnapAVX2(sl, dbx[i], dby[i], dbz[i], loEff, hiEff, mGoal, witSlot);

                        if ((d2 < mGoal) && (d2 < minDistanceSquared))
                            minDistanceSquared = d2;
                        if (d2 < close1Sq)
                            ++nCloseHits1;
                        if (d2 < close2Sq)
                            ++nCloseHits2;
                    }
                    witStart = sl.m_start[witSlot];
                    witCnt = sl.m_count[witSlot];
                    continue;
                }
#endif
                for (int i = start; i < end; ++i)
                {
                    const float mGoal = getMGoal(minDistanceSquared);
                    const float d2 = pGeom.QueryCloseHitSnap(dbx[i], dby[i], dbz[i], loEff, hiEff, mGoal, witStart, witCnt);

                    if ((d2 < mGoal) && (d2 < minDistanceSquared))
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
            const float mGoalInit = getMGoal(minDistanceSquared);
            const float initBound = (mGoalInit > hiEff) ? mGoalInit : hiEff;
            const int nShort = pGeom.BuildShortlistBounded(
                dGeom.m_minX, dGeom.m_minY, dGeom.m_minZ, dGeom.m_maxX, dGeom.m_maxY, dGeom.m_maxZ,
                initBound, witStart, sl, witSlot);
            if (0 != nShort)
            {
                const float *const dlx(&dGeom.m_lx[0]);
                const float *const dly(&dGeom.m_ly[0]);
                const float *const dlz(&dGeom.m_lz[0]);
                const unsigned int nD(dGeom.m_actualHits);

#if defined(__AVX2__)
                if (nShort > 0)
                {
                    for (unsigned int i = 0U; i < nD; ++i)
                    {
                        const float mGoal = getMGoal(minDistanceSquared);
                        const float d2 = pGeom.QueryShortlistSnapAVX2(sl, dlx[i], dly[i], dlz[i], loEff, hiEff, mGoal, witSlot);

                        if ((d2 < mGoal) && (d2 < minDistanceSquared))
                            minDistanceSquared = d2;
                        if (d2 < close1Sq)
                            ++nCloseHits1;
                        if (d2 < close2Sq)
                            ++nCloseHits2;
                    }
                }
                else
#endif
                {
                    for (unsigned int i = 0U; i < nD; ++i)
                    {
                        const float mGoal = getMGoal(minDistanceSquared);
                        const float d2 = pGeom.QueryCloseHitSnap(dlx[i], dly[i], dlz[i], loEff, hiEff, mGoal, witStart, witCnt);

                        if ((d2 < mGoal) && (d2 < minDistanceSquared))
                            minDistanceSquared = d2;
                        if (d2 < close1Sq)
                            ++nCloseHits1;
                        if (d2 < close2Sq)
                            ++nCloseHits2;
                    }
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
     *  @brief  Exact O(L_d + L_p) two-pointer contact layer details with per-layer AABB pruning and 8-wide AVX2 inner loop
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

                if ((distanceThreshold > 0.f) && (BoxPointDistSq(
                        sJ.m_minX, sJ.m_minY, sJ.m_minZ, sJ.m_maxX, sJ.m_maxY, sJ.m_maxZ,
                        ix, iy, iz) >= sepCutSq))
                {
                    continue;
                }

                unsigned int b(sJ.m_start);
#if defined(__AVX2__)
                if ((b + 8U) <= endJ)
                {
                    const __m256 vix = _mm256_set1_ps(ix);
                    const __m256 viy = _mm256_set1_ps(iy);
                    const __m256 viz = _mm256_set1_ps(iz);
                    const __m256 vCutSq = _mm256_set1_ps(sepCutSq);
                    for (; (b + 8U) <= endJ; b += 8U)
                    {
                        const __m256 dx = _mm256_sub_ps(vix, _mm256_loadu_ps(plx + b));
                        const __m256 dy = _mm256_sub_ps(viy, _mm256_loadu_ps(ply + b));
                        const __m256 dz = _mm256_sub_ps(viz, _mm256_loadu_ps(plz + b));
                        const __m256 sepSq = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
                        if (0 != _mm256_movemask_ps(_mm256_cmp_ps(sepSq, vCutSq, _CMP_LT_OQ)))
                        {
                            ++nLayersInContact;
                            isLayerDone = true;
                            break;
                        }
                    }
                    if (isLayerDone)
                        break;
                }
#endif
                for (; b < endJ; ++b)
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
        unsigned int i(0U);

        auto evalHitExact = [&](const unsigned int idx)
        {
            const float dx(dlx[idx] - apexX);
            const float dy(dly[idx] - apexY);
            const float dz(dlz[idx] - apexZ);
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
        };

        if ((cosHalfAngle1 > 1.e-3f) && (cosHalfAngle1 <= cosHalfAngle2) && (cosHalfAngle2 <= cosHalfAngle3) && (cosHalfAngle3 < 0.9998f))
        {
            const float c1Lo(cosHalfAngle1 - 1.e-4f), c1Hi(cosHalfAngle1 + 1.e-4f);
            const float c2Lo(cosHalfAngle2 - 1.e-4f), c2Hi(cosHalfAngle2 + 1.e-4f);
            const float c3Lo(cosHalfAngle3 - 1.e-4f), c3Hi(cosHalfAngle3 + 1.e-4f);
            const float c1SqLo((c1Lo * c1Lo) * 0.9998f), c1SqHi((c1Hi * c1Hi) * 1.0002f);
            const float c2SqLo((c2Lo * c2Lo) * 0.9998f), c2SqHi((c2Hi * c2Hi) * 1.0002f);
            const float c3SqLo((c3Lo * c3Lo) * 0.9998f), c3SqHi((c3Hi * c3Hi) * 1.0002f);

#if defined(__AVX2__)
            if (nD >= 8U)
            {
                const __m256 vApexX = _mm256_set1_ps(apexX);
                const __m256 vApexY = _mm256_set1_ps(apexY);
                const __m256 vApexZ = _mm256_set1_ps(apexZ);
                const __m256 vDirX = _mm256_set1_ps(dirX);
                const __m256 vDirY = _mm256_set1_ps(dirY);
                const __m256 vDirZ = _mm256_set1_ps(dirZ);
                const __m256 vZero = _mm256_setzero_ps();
                const __m256 vMinD2 = _mm256_set1_ps(1.e-10f);
                const __m256 vMaxD2 = _mm256_set1_ps(1.e30f);
                const __m256 vC1SqLo = _mm256_set1_ps(c1SqLo);
                const __m256 vC1SqHi = _mm256_set1_ps(c1SqHi);
                const __m256 vC2SqLo = _mm256_set1_ps(c2SqLo);
                const __m256 vC2SqHi = _mm256_set1_ps(c2SqHi);
                const __m256 vC3SqLo = _mm256_set1_ps(c3SqLo);
                const __m256 vC3SqHi = _mm256_set1_ps(c3SqHi);

                for (; (i + 8U) <= nD; i += 8U)
                {
                    const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(dlx + i), vApexX);
                    const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(dly + i), vApexY);
                    const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(dlz + i), vApexZ);
                    const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
                    const int mValid(_mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(d2, vMinD2, _CMP_GT_OQ), _mm256_cmp_ps(d2, vMaxD2, _CMP_LT_OQ))));

                    if (0xFF == mValid)
                    {
                        const __m256 dot = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vDirX, dx), _mm256_mul_ps(vDirY, dy)), _mm256_mul_ps(vDirZ, dz));
                        const __m256 posDot = _mm256_cmp_ps(dot, vZero, _CMP_GT_OQ);
                        const __m256 dot2 = _mm256_mul_ps(dot, dot);
                        const int mCand1(_mm256_movemask_ps(_mm256_and_ps(posDot, _mm256_cmp_ps(dot2, _mm256_mul_ps(vC1SqLo, d2), _CMP_GE_OQ))));
                        if (0 == mCand1)
                            continue;

                        const int mPass1(_mm256_movemask_ps(_mm256_and_ps(posDot, _mm256_cmp_ps(dot2, _mm256_mul_ps(vC1SqHi, d2), _CMP_GT_OQ))));
                        const int mCand2(_mm256_movemask_ps(_mm256_and_ps(posDot, _mm256_cmp_ps(dot2, _mm256_mul_ps(vC2SqLo, d2), _CMP_GE_OQ))));
                        const int mPass2(_mm256_movemask_ps(_mm256_and_ps(posDot, _mm256_cmp_ps(dot2, _mm256_mul_ps(vC2SqHi, d2), _CMP_GT_OQ))));
                        const int mCand3(_mm256_movemask_ps(_mm256_and_ps(posDot, _mm256_cmp_ps(dot2, _mm256_mul_ps(vC3SqLo, d2), _CMP_GE_OQ))));
                        const int mPass3(_mm256_movemask_ps(_mm256_and_ps(posDot, _mm256_cmp_ps(dot2, _mm256_mul_ps(vC3SqHi, d2), _CMP_GT_OQ))));

                        if (0 == (((mCand1 & ~mPass1) | (mCand2 & ~mPass2)) | (mCand3 & ~mPass3)))
                        {
                            n1 += static_cast<unsigned int>(__builtin_popcount(static_cast<unsigned int>(mPass1)));
                            n2 += static_cast<unsigned int>(__builtin_popcount(static_cast<unsigned int>(mPass2)));
                            n3 += static_cast<unsigned int>(__builtin_popcount(static_cast<unsigned int>(mPass3)));
                            continue;
                        }
                    }

                    for (unsigned int k = i; k < (i + 8U); ++k)
                        evalHitExact(k);
                }
            }
#endif
            for (; i < nD; ++i)
            {
                const float dx(dlx[i] - apexX);
                const float dy(dly[i] - apexY);
                const float dz(dlz[i] - apexZ);
                const float d2(((dx * dx) + (dy * dy)) + (dz * dz));
                if ((d2 > 1.e-10f) && (d2 < 1.e30f))
                {
                    const float dot(((dirX * dx) + (dirY * dy)) + (dirZ * dz));
                    if (dot <= 0.f)
                        continue;
                    const float dot2(dot * dot);
                    if (dot2 < (c1SqLo * d2))
                        continue;
                    if (dot2 > (c3SqHi * d2))
                    {
                        ++n1;
                        ++n2;
                        ++n3;
                        continue;
                    }
                    if ((dot2 > (c1SqHi * d2)) && (dot2 < (c2SqLo * d2)))
                    {
                        ++n1;
                        continue;
                    }
                    if ((dot2 > (c2SqHi * d2)) && (dot2 < (c3SqLo * d2)))
                    {
                        ++n1;
                        ++n2;
                        continue;
                    }
                }
                evalHitExact(i);
            }
        }
        else
        {
            for (; i < nD; ++i)
                evalHitExact(i);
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
        unsigned int i(0U);

        auto evalHitExact = [&](const unsigned int idx)
        {
            const float dx(dlx[idx] - apexX);
            const float dy(dly[idx] - apexY);
            const float dz(dlz[idx] - apexZ);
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
        };

        if ((cosHalfAngle1 > 1.e-3f) && (cosHalfAngle1 < 0.9998f))
        {
            const float c1Lo(cosHalfAngle1 - 1.e-4f), c1Hi(cosHalfAngle1 + 1.e-4f);
            const float c1SqLo((c1Lo * c1Lo) * 0.9998f), c1SqHi((c1Hi * c1Hi) * 1.0002f);

#if defined(__AVX2__)
            if (nD >= 8U)
            {
                const __m256 vApexX = _mm256_set1_ps(apexX);
                const __m256 vApexY = _mm256_set1_ps(apexY);
                const __m256 vApexZ = _mm256_set1_ps(apexZ);
                const __m256 vDirX = _mm256_set1_ps(dirX);
                const __m256 vDirY = _mm256_set1_ps(dirY);
                const __m256 vDirZ = _mm256_set1_ps(dirZ);
                const __m256 vZero = _mm256_setzero_ps();
                const __m256 vMinD2 = _mm256_set1_ps(1.e-10f);
                const __m256 vMaxD2 = _mm256_set1_ps(1.e30f);
                const __m256 vC1SqLo = _mm256_set1_ps(c1SqLo);
                const __m256 vC1SqHi = _mm256_set1_ps(c1SqHi);

                for (; (i + 8U) <= nD; i += 8U)
                {
                    const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(dlx + i), vApexX);
                    const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(dly + i), vApexY);
                    const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(dlz + i), vApexZ);
                    const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
                    const int mValid(_mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(d2, vMinD2, _CMP_GT_OQ), _mm256_cmp_ps(d2, vMaxD2, _CMP_LT_OQ))));

                    if (0xFF == mValid)
                    {
                        const __m256 dot = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vDirX, dx), _mm256_mul_ps(vDirY, dy)), _mm256_mul_ps(vDirZ, dz));
                        const __m256 posDot = _mm256_cmp_ps(dot, vZero, _CMP_GT_OQ);
                        const __m256 dot2 = _mm256_mul_ps(dot, dot);
                        const int mCand1(_mm256_movemask_ps(_mm256_and_ps(posDot, _mm256_cmp_ps(dot2, _mm256_mul_ps(vC1SqLo, d2), _CMP_GE_OQ))));
                        if (0 == mCand1)
                            continue;

                        const int mPass1(_mm256_movemask_ps(_mm256_and_ps(posDot, _mm256_cmp_ps(dot2, _mm256_mul_ps(vC1SqHi, d2), _CMP_GT_OQ))));
                        if (0 == (mCand1 & ~mPass1))
                        {
                            n1 += static_cast<unsigned int>(__builtin_popcount(static_cast<unsigned int>(mPass1)));
                            continue;
                        }
                    }

                    for (unsigned int k = i; k < (i + 8U); ++k)
                        evalHitExact(k);
                }
            }
#endif
            for (; i < nD; ++i)
            {
                const float dx(dlx[i] - apexX);
                const float dy(dly[i] - apexY);
                const float dz(dlz[i] - apexZ);
                const float d2(((dx * dx) + (dy * dy)) + (dz * dz));
                if ((d2 > 1.e-10f) && (d2 < 1.e30f))
                {
                    const float dot(((dirX * dx) + (dirY * dy)) + (dirZ * dz));
                    if (dot <= 0.f)
                        continue;
                    const float dot2(dot * dot);
                    if (dot2 < (c1SqLo * d2))
                        continue;
                    if (dot2 > (c1SqHi * d2))
                    {
                        ++n1;
                        continue;
                    }
                }
                evalHitExact(i);
            }
        }
        else
        {
            for (; i < nD; ++i)
                evalHitExact(i);
        }

        return static_cast<float>(n1) / static_cast<float>(dGeom.m_nHits);
    }

    /**
     *  @brief  Precomputed daughter active-layer slice and tight 3D box for repeated helix comparisons
     */
    struct HelixLayerWindow
    {
        unsigned int    m_hitBegin;
        unsigned int    m_hitEnd;
        float           m_bMinX;
        float           m_bMinY;
        float           m_bMinZ;
        float           m_bMaxX;
        float           m_bMaxY;
        float           m_bMaxZ;
        float           m_cxBox;
        float           m_cyBox;
        float           m_pzBox;
        float           m_hz;
        float           m_hDiag;
        bool            m_coversAllLayers;

        void Build(const FastClusterGeom &dGeom, const unsigned int startOffset, const unsigned int maxOccupiedLayers)
        {
            const std::size_t nLD(dGeom.m_layers.size());
            if ((0U == nLD) || (0U == maxOccupiedLayers))
            {
                m_hitBegin = 0U;
                m_hitEnd = 0U;
                m_bMinX = 0.f; m_bMinY = 0.f; m_bMinZ = 0.f;
                m_bMaxX = 0.f; m_bMaxY = 0.f; m_bMaxZ = 0.f;
                m_cxBox = 0.f; m_cyBox = 0.f; m_pzBox = 0.f;
                m_hz = 0.f; m_hDiag = 0.f;
                m_coversAllLayers = (0U == nLD);
                return;
            }

            const unsigned int startLayer(dGeom.m_innerLayer);
            const unsigned int endLayer(startLayer + startOffset);
            const FastLayerSpan *const layersD(&dGeom.m_layers[0]);
            std::size_t firstIdx(nLD), endIdx(0U);
            unsigned int nActiveLayers(0U), activeHitCount(0U);
            float bMinX(std::numeric_limits<float>::max());
            float bMinY(std::numeric_limits<float>::max());
            float bMinZ(std::numeric_limits<float>::max());
            float bMaxX(-std::numeric_limits<float>::max());
            float bMaxY(-std::numeric_limits<float>::max());
            float bMaxZ(-std::numeric_limits<float>::max());

            for (std::size_t idxL = 0U; idxL < nLD; ++idxL)
            {
                const FastLayerSpan &span(layersD[idxL]);
                if (span.m_pseudoLayer < startLayer)
                    continue;
                if (span.m_pseudoLayer > endLayer)
                    break;
                if (++nActiveLayers > maxOccupiedLayers)
                    break;

                if (firstIdx == nLD)
                    firstIdx = idxL;
                endIdx = idxL + 1U;
                activeHitCount += span.m_count;
                if (span.m_minX < bMinX) bMinX = span.m_minX;
                if (span.m_minY < bMinY) bMinY = span.m_minY;
                if (span.m_minZ < bMinZ) bMinZ = span.m_minZ;
                if (span.m_maxX > bMaxX) bMaxX = span.m_maxX;
                if (span.m_maxY > bMaxY) bMaxY = span.m_maxY;
                if (span.m_maxZ > bMaxZ) bMaxZ = span.m_maxZ;
            }

            if (0U == activeHitCount)
            {
                m_hitBegin = 0U;
                m_hitEnd = 0U;
                m_bMinX = 0.f; m_bMinY = 0.f; m_bMinZ = 0.f;
                m_bMaxX = 0.f; m_bMaxY = 0.f; m_bMaxZ = 0.f;
                m_cxBox = 0.f; m_cyBox = 0.f; m_pzBox = 0.f;
                m_hz = 0.f; m_hDiag = 0.f;
                m_coversAllLayers = false;
                return;
            }

            m_hitBegin = layersD[firstIdx].m_start;
            m_hitEnd = m_hitBegin + activeHitCount;
            m_bMinX = bMinX; m_bMinY = bMinY; m_bMinZ = bMinZ;
            m_bMaxX = bMaxX; m_bMaxY = bMaxY; m_bMaxZ = bMaxZ;
            m_cxBox = 0.5f * (bMinX + bMaxX);
            m_cyBox = 0.5f * (bMinY + bMaxY);
            m_pzBox = 0.5f * (bMinZ + bMaxZ);
            const float hx(0.5f * (bMaxX - bMinX));
            const float hy(0.5f * (bMaxY - bMinY));
            m_hz = 0.5f * (bMaxZ - bMinZ);
            m_hDiag = std::sqrt((hx * hx) + (hy * hy));
            m_coversAllLayers = (0U == firstIdx) && (endIdx == nLD);
        }
    };

    /**
     *  @brief  Precomputed track helix constants for repeated cluster-helix distance evaluations
     */
    struct HelixTrackConsts
    {
        float   m_xCentre;
        float   m_yCentre;
        float   m_radius;
        float   m_charge;
        float   m_refZ;
        float   m_phi0Ref;
        float   m_tanLambdaRadius;
        float   m_chargeRadiusTanLambda;
        float   m_absTLR;
        float   m_absCRT;
        float   m_zPitch;
        bool    m_hasTanLambdaRadius;
        bool    m_canPruneZ;

        void Init(const pandora::Helix &helix, const float phi0Ref)
        {
            const float twoPi(static_cast<float>(2. * std::acos(-1.0)));
            m_xCentre = helix.GetXCentre();
            m_yCentre = helix.GetYCentre();
            m_radius = helix.GetRadius();
            const float tanLambda(helix.GetTanLambda());
            m_charge = helix.GetCharge();
            m_refZ = helix.GetReferencePoint().GetZ();
            m_phi0Ref = phi0Ref;
            m_tanLambdaRadius = tanLambda * m_radius;
            m_hasTanLambdaRadius = (std::fabs(m_tanLambdaRadius) > 1.e-20);
            m_chargeRadiusTanLambda = (m_charge * m_radius) * tanLambda;
            m_absTLR = std::fabs(m_tanLambdaRadius);
            m_absCRT = std::fabs(m_chargeRadiusTanLambda);
            m_zPitch = twoPi * m_absCRT;
            m_canPruneZ = (std::fabs(std::fabs(m_charge) - 1.f) < 1.e-3f) && (m_absTLR > 1.f) && (m_radius > 10.f);
        }
    };

    /**
     *  @brief  Exact cluster-to-helix distance over a precomputed HelixLayerWindow and HelixTrackConsts,
     *          using 3D XY+Z box pruning and witness-gated atan2 evaluation.
     */
    static inline pandora::StatusCode ComputeClusterHelixDistanceWindowFast(const FastClusterGeom &dGeom,
        const HelixLayerWindow &win, const HelixTrackConsts &tc,
        const float maxClosestDistCut, float &closestDistanceToHit, float &meanDistanceToHits)
    {
        const unsigned int hitBegin(win.m_hitBegin);
        const unsigned int hitEnd(win.m_hitEnd);
        if (hitBegin >= hitEnd)
            return pandora::STATUS_CODE_NOT_FOUND;

        const float xCentre(tc.m_xCentre);
        const float yCentre(tc.m_yCentre);
        const float radius(tc.m_radius);
        const float charge(tc.m_charge);
        const float refZ(tc.m_refZ);
        const float phi0Ref(tc.m_phi0Ref);
        const float twoPi(static_cast<float>(2. * std::acos(-1.0)));
        const float tanLambdaRadius(tc.m_tanLambdaRadius);
        const bool hasTanLambdaRadius(tc.m_hasTanLambdaRadius);
        const float chargeRadiusTanLambda(tc.m_chargeRadiusTanLambda);
        const float eps(std::numeric_limits<float>::epsilon());
        const bool hasCut((maxClosestDistCut > 0.f) && (maxClosestDistCut < 1.e18f));

        if (hasCut)
        {
            const float cutSafe((maxClosestDistCut * 1.001f) + 1.f);
            const float dxMin(std::max(std::max(win.m_bMinX - xCentre, xCentre - win.m_bMaxX), 0.f));
            const float dyMin(std::max(std::max(win.m_bMinY - yCentre, yCentre - win.m_bMaxY), 0.f));
            const float rMinSq((dxMin * dxMin) + (dyMin * dyMin));
            const float outerR(radius + cutSafe);
            if (rMinSq > (outerR * outerR))
            {
                closestDistanceToHit = std::numeric_limits<float>::max();
                meanDistanceToHits = std::numeric_limits<float>::max();
                return pandora::STATUS_CODE_SUCCESS;
            }

            float distXYLower(0.f);
            const float rMin(std::sqrt(rMinSq));
            if (rMin > radius)
            {
                distXYLower = rMin - radius;
            }
            else
            {
                const float dxMax(std::max(std::fabs(xCentre - win.m_bMinX), std::fabs(xCentre - win.m_bMaxX)));
                const float dyMax(std::max(std::fabs(yCentre - win.m_bMinY), std::fabs(yCentre - win.m_bMaxY)));
                const float rMaxSq((dxMax * dxMax) + (dyMax * dyMax));
                if (radius > cutSafe)
                {
                    const float innerR(radius - cutSafe);
                    if (rMaxSq < (innerR * innerR))
                    {
                        closestDistanceToHit = std::numeric_limits<float>::max();
                        meanDistanceToHits = std::numeric_limits<float>::max();
                        return pandora::STATUS_CODE_SUCCESS;
                    }
                }
                const float rMax(std::sqrt(rMaxSq));
                if (rMax < radius)
                    distXYLower = radius - rMax;
            }

            if (tc.m_canPruneZ)
            {
                const float vx(win.m_cxBox - xCentre);
                const float vy(win.m_cyBox - yCentre);
                const float hDiag(win.m_hDiag);
                const float hz(win.m_hz);
                const float vDist(std::sqrt((vx * vx) + (vy * vy)));

                if ((vDist > 1.f) && (hDiag < (0.7f * vDist)))
                {
                    const float u(hDiag / vDist);
                    const float deltaPhiMax((u * (1.f + ((0.5f * u) * u))) + 1.e-3f);
                    const float xCirclesSpan((deltaPhiMax + (hz / tc.m_absTLR)) / twoPi);

                    if (xCirclesSpan < 0.4f)
                    {
                        const float pzBox(win.m_pzBox);
                        const float phiBox(std::atan2(vy, vx));
                        const float xBox0(((phi0Ref - phiBox) - ((charge * (pzBox - refZ)) / tanLambdaRadius)) / twoPi);
                        const int n0(static_cast<int>(std::floor(xBox0 + 0.5f)));
                        const float z0(refZ - (chargeRadiusTanLambda * (((twoPi * static_cast<float>(n0)) + phiBox) - phi0Ref)));
                        const float zPitch(tc.m_zPitch);
                        const float dzBest(std::min(std::fabs(z0 - pzBox),
                            std::min(std::fabs((z0 - zPitch) - pzBox), std::fabs((z0 + zPitch) - pzBox))));
                        const float zSpread((((tc.m_absCRT * deltaPhiMax) + hz) * 1.002f) + 0.5f);

                        if (dzBest > zSpread)
                        {
                            const float distZLower(dzBest - zSpread);
                            if (((distXYLower * distXYLower) + (distZLower * distZLower)) > (cutSafe * cutSafe))
                            {
                                closestDistanceToHit = std::numeric_limits<float>::max();
                                meanDistanceToHits = std::numeric_limits<float>::max();
                                return pandora::STATUS_CODE_SUCCESS;
                            }
                        }
                    }
                }
            }
        }

        const float *const dlx(&dGeom.m_lx[0]);
        const float *const dly(&dGeom.m_ly[0]);
        const float *const dlz(&dGeom.m_lz[0]);

        auto evalHitExact = [&](const unsigned int h) -> float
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

            return std::sqrt((distXY * distXY) + (distZ * distZ));
        };

        float sumDistanceToHits(0.f), minDistanceToHit(std::numeric_limits<float>::max());

        if (hasCut)
        {
            const float cutWitness((maxClosestDistCut * 1.0001f) + 1.e-3f);
            unsigned int witH(hitEnd);
            float witDist(0.f);

            for (unsigned int h = hitBegin; h < hitEnd; ++h)
            {
                const float distX(std::fabs(xCentre - dlx[h]));
                const float distY(std::fabs(yCentre - dly[h]));
                const float distXY(std::fabs(std::sqrt((distX * distX) + (distY * distY)) - radius));
                if (distXY > cutWitness)
                    continue;

                const float hd(evalHitExact(h));
                if (hd <= cutWitness)
                {
                    witH = h;
                    witDist = hd;
                    break;
                }
            }

            if (witH >= hitEnd)
            {
                closestDistanceToHit = std::numeric_limits<float>::max();
                meanDistanceToHits = std::numeric_limits<float>::max();
                return pandora::STATUS_CODE_SUCCESS;
            }

            for (unsigned int h = hitBegin; h < witH; ++h)
            {
                const float hd(evalHitExact(h));
                if (hd < minDistanceToHit)
                    minDistanceToHit = hd;
                sumDistanceToHits += hd;
            }

            if (witDist < minDistanceToHit)
                minDistanceToHit = witDist;
            sumDistanceToHits += witDist;

            for (unsigned int h = witH + 1U; h < hitEnd; ++h)
            {
                const float hd(evalHitExact(h));
                if (hd < minDistanceToHit)
                    minDistanceToHit = hd;
                sumDistanceToHits += hd;
            }
        }
        else
        {
            for (unsigned int h = hitBegin; h < hitEnd; ++h)
            {
                const float hd(evalHitExact(h));
                if (hd < minDistanceToHit)
                    minDistanceToHit = hd;
                sumDistanceToHits += hd;
            }
        }

        meanDistanceToHits = sumDistanceToHits / static_cast<float>(hitEnd - hitBegin);
        closestDistanceToHit = minDistanceToHit;
        return pandora::STATUS_CODE_SUCCESS;
    }

    /**
     *  @brief  Exact SoA cluster-to-helix distance with precomputed HelixTrackConsts and conservative 3D XY+Z box pruning.
     */
    static inline pandora::StatusCode ComputeClusterHelixDistanceFastBounded(const FastClusterGeom &dGeom, const HelixTrackConsts &tc,
        const unsigned int startLayer, const unsigned int endLayer, const unsigned int maxOccupiedLayers,
        const float maxClosestDistCut, float &closestDistanceToHit, float &meanDistanceToHits)
    {
        if (startLayer > endLayer)
            return pandora::STATUS_CODE_INVALID_PARAMETER;

        const std::size_t nLD(dGeom.m_layers.size());
        if ((0U == nLD) || (0U == maxOccupiedLayers))
            return pandora::STATUS_CODE_NOT_FOUND;

        const FastLayerSpan *const layersD(&dGeom.m_layers[0]);
        std::size_t firstIdx(nLD);
        unsigned int nActiveLayers(0U), activeHitCount(0U);
        float bMinX(std::numeric_limits<float>::max());
        float bMinY(std::numeric_limits<float>::max());
        float bMinZ(std::numeric_limits<float>::max());
        float bMaxX(-std::numeric_limits<float>::max());
        float bMaxY(-std::numeric_limits<float>::max());
        float bMaxZ(-std::numeric_limits<float>::max());

        for (std::size_t idxL = 0U; idxL < nLD; ++idxL)
        {
            const FastLayerSpan &span(layersD[idxL]);
            if (span.m_pseudoLayer < startLayer)
                continue;
            if (span.m_pseudoLayer > endLayer)
                break;

            if (++nActiveLayers > maxOccupiedLayers)
                break;

            if (firstIdx == nLD)
                firstIdx = idxL;
            activeHitCount += span.m_count;
            if (span.m_minX < bMinX) bMinX = span.m_minX;
            if (span.m_minY < bMinY) bMinY = span.m_minY;
            if (span.m_minZ < bMinZ) bMinZ = span.m_minZ;
            if (span.m_maxX > bMaxX) bMaxX = span.m_maxX;
            if (span.m_maxY > bMaxY) bMaxY = span.m_maxY;
            if (span.m_maxZ > bMaxZ) bMaxZ = span.m_maxZ;
        }

        if (0U == activeHitCount)
            return pandora::STATUS_CODE_NOT_FOUND;

        HelixLayerWindow win;
        win.m_hitBegin = layersD[firstIdx].m_start;
        win.m_hitEnd = win.m_hitBegin + activeHitCount;
        win.m_bMinX = bMinX; win.m_bMinY = bMinY; win.m_bMinZ = bMinZ;
        win.m_bMaxX = bMaxX; win.m_bMaxY = bMaxY; win.m_bMaxZ = bMaxZ;
        win.m_cxBox = 0.5f * (bMinX + bMaxX);
        win.m_cyBox = 0.5f * (bMinY + bMaxY);
        win.m_pzBox = 0.5f * (bMinZ + bMaxZ);
        const float hx(0.5f * (bMaxX - bMinX));
        const float hy(0.5f * (bMaxY - bMinY));
        win.m_hz = 0.5f * (bMaxZ - bMinZ);
        win.m_hDiag = std::sqrt((hx * hx) + (hy * hy));
        win.m_coversAllLayers = false;

        return ComputeClusterHelixDistanceWindowFast(dGeom, win, tc, maxClosestDistCut, closestDistanceToHit, meanDistanceToHits);
    }

    /**
     *  @brief  Exact SoA cluster-to-helix distance with conservative 3D active-layer XY+Z box pruning when maxClosestDistCut < 1e18f.
     *          If minDistanceToHit is proven > maxClosestDistCut (and nHits > 0), returns STATUS_CODE_SUCCESS with FLT_MAX distances.
     */
    static inline pandora::StatusCode ComputeClusterHelixDistanceFastBounded(const FastClusterGeom &dGeom, const pandora::Helix &helix,
        const float phi0Ref, const unsigned int startLayer, const unsigned int endLayer, const unsigned int maxOccupiedLayers,
        const float maxClosestDistCut, float &closestDistanceToHit, float &meanDistanceToHits)
    {
        HelixTrackConsts tc;
        tc.Init(helix, phi0Ref);
        return ComputeClusterHelixDistanceFastBounded(dGeom, tc, startLayer, endLayer, maxOccupiedLayers, maxClosestDistCut,
            closestDistanceToHit, meanDistanceToHits);
    }

    /**
     *  @brief  Exact SoA cluster-to-helix distance matching FragmentRemovalHelper::GetClusterHelixDistance + Helix::GetDistanceToPoint
     */
    static inline pandora::StatusCode ComputeClusterHelixDistanceFast(const FastClusterGeom &dGeom, const pandora::Helix &helix,
        const float phi0Ref, const unsigned int startLayer, const unsigned int endLayer, const unsigned int maxOccupiedLayers,
        float &closestDistanceToHit, float &meanDistanceToHits)
    {
        return ComputeClusterHelixDistanceFastBounded(dGeom, helix, phi0Ref, startLayer, endLayer, maxOccupiedLayers,
            std::numeric_limits<float>::max(), closestDistanceToHit, meanDistanceToHits);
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

    mutable std::vector<float>          m_bx;               ///< BVH-permuted hit X (8-lane +inf padded per leaf)
    mutable std::vector<float>          m_by;               ///< BVH-permuted hit Y (8-lane +inf padded per leaf)
    mutable std::vector<float>          m_bz;               ///< BVH-permuted hit Z (8-lane +inf padded per leaf)
    mutable std::vector<FastBVHNode>    m_bvhNodes;         ///< Flat binary BVH nodes (root at 0)
    mutable std::vector<FastBVHNode>    m_leafNodes;        ///< Leaf BVH nodes for daughter group-skipping
    mutable std::vector<FastQBVHNode>   m_qbvhNodes;        ///< 4-wide SIMD interior BVH nodes (root at 0)

private:
    void BuildBVH(const unsigned int actualHits) const
    {
        unsigned int stackPerm[512];
        std::vector<unsigned int> heapPerm;
        unsigned int *perm(stackPerm);
        if (actualHits > 512U)
        {
            heapPerm.resize(actualHits);
            perm = &heapPerm[0];
        }
        for (unsigned int i = 0U; i < actualHits; ++i)
            perm[i] = i;

        const unsigned int estLeaves((actualHits + static_cast<unsigned int>(LEAF_SIZE) - 1U) / static_cast<unsigned int>(LEAF_SIZE));
        m_bvhNodes.reserve(2U * estLeaves + 2U);
        m_leafNodes.reserve(estLeaves + 1U);
        m_bx.reserve(actualHits + (8U * (estLeaves + 2U)));
        m_by.reserve(actualHits + (8U * (estLeaves + 2U)));
        m_bz.reserve(actualHits + (8U * (estLeaves + 2U)));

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
        const float posInf(std::numeric_limits<float>::infinity());
        const float negInf(-std::numeric_limits<float>::infinity());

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
                const int bvhStart(static_cast<int>(m_bx.size()));
                const int paddedCnt((cnt + 7) & ~7);
                for (int k = task.m_lo; k < task.m_hi; ++k)
                {
                    const unsigned int src(perm[k]);
                    m_bx.push_back(lxPtr[src]);
                    m_by.push_back(lyPtr[src]);
                    m_bz.push_back(lzPtr[src]);
                }
                for (int p = cnt; p < paddedCnt; ++p)
                {
                    m_bx.push_back(posInf);
                    m_by.push_back(posInf);
                    m_bz.push_back(posInf);
                }

                m_bvhNodes[task.m_nodeIdx].m_leftOrStart = bvhStart;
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

                std::nth_element(perm + task.m_lo, perm + mid, perm + task.m_hi,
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

        if (!m_bvhNodes.empty() && (0 == m_bvhNodes[0].m_count))
        {
            m_qbvhNodes.reserve((estLeaves + 2U) / 2U + 1U);
            m_qbvhNodes.push_back(FastQBVHNode());

            struct QTask
            {
                int m_qIdx;
                int m_bIdx;
            };

            QTask qStack[64];
            int qsp(0);
            qStack[qsp].m_qIdx = 0;
            qStack[qsp].m_bIdx = 0;
            ++qsp;

            const FastBVHNode *const bNodes(&m_bvhNodes[0]);

            while (qsp > 0)
            {
                --qsp;
                const int qIdx(qStack[qsp].m_qIdx);
                const int bIdx(qStack[qsp].m_bIdx);

                int bChildren[4];
                int nCh(0);
                const int leftB(bNodes[bIdx].m_leftOrStart);
                const int rightB(leftB + 1);

                if (0 == bNodes[leftB].m_count)
                {
                    bChildren[nCh++] = bNodes[leftB].m_leftOrStart;
                    bChildren[nCh++] = bNodes[leftB].m_leftOrStart + 1;
                }
                else
                {
                    bChildren[nCh++] = leftB;
                }

                if (0 == bNodes[rightB].m_count)
                {
                    bChildren[nCh++] = bNodes[rightB].m_leftOrStart;
                    bChildren[nCh++] = bNodes[rightB].m_leftOrStart + 1;
                }
                else
                {
                    bChildren[nCh++] = rightB;
                }

                int childQIndices[4] = {-1, -1, -1, -1};
                for (int c = 0; c < nCh; ++c)
                {
                    if (0 == bNodes[bChildren[c]].m_count)
                    {
                        const int newQ(static_cast<int>(m_qbvhNodes.size()));
                        m_qbvhNodes.push_back(FastQBVHNode());
                        childQIndices[c] = newQ;
                        qStack[qsp].m_qIdx = newQ;
                        qStack[qsp].m_bIdx = bChildren[c];
                        ++qsp;
                    }
                }

                FastQBVHNode &qn(m_qbvhNodes[qIdx]);
                for (int c = 0; c < nCh; ++c)
                {
                    const FastBVHNode &bn(bNodes[bChildren[c]]);
                    qn.m_minX[c] = bn.m_minX;
                    qn.m_maxX[c] = bn.m_maxX;
                    qn.m_minY[c] = bn.m_minY;
                    qn.m_maxY[c] = bn.m_maxY;
                    qn.m_minZ[c] = bn.m_minZ;
                    qn.m_maxZ[c] = bn.m_maxZ;
                    if (bn.m_count > 0)
                    {
                        qn.m_child[c] = bn.m_leftOrStart;
                        qn.m_count[c] = bn.m_count;
                    }
                    else
                    {
                        qn.m_child[c] = childQIndices[c];
                        qn.m_count[c] = 0;
                    }
                }
                for (int c = nCh; c < 4; ++c)
                {
                    qn.m_minX[c] = posInf;
                    qn.m_maxX[c] = negInf;
                    qn.m_minY[c] = 0.f;
                    qn.m_maxY[c] = 0.f;
                    qn.m_minZ[c] = 0.f;
                    qn.m_maxZ[c] = 0.f;
                    qn.m_child[c] = -1;
                    qn.m_count[c] = -1;
                }
            }
        }
    }
};

} // namespace lc_content

#endif // #ifndef LC_FAST_CLUSTER_GEOM_H
