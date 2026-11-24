/**
 *  @file   LCContent/src/LCClustering/ConeClusteringAlgorithm.cc
 * 
 *  @brief  Implementation of the clustering algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCClustering/ConeClusteringAlgorithm.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace pandora;

namespace lc_content
{

namespace
{
    constexpr uint16_t SPAN_DIR_FLAGS_MASK = static_cast<uint16_t>(4u | 8u | 16u | 32u);
    constexpr uint16_t SPAN_KEEP_FLAGS_MASK = static_cast<uint16_t>(64u | 128u | 256u);

    inline float PointBoxDistSq6(const float qx, const float qy, const float qz,
        const float minX, const float minY, const float minZ,
        const float maxX, const float maxY, const float maxZ)
    {
        const float dx((qx < minX) ? (minX - qx) : ((qx > maxX) ? (qx - maxX) : 0.f));
        const float dy((qy < minY) ? (minY - qy) : ((qy > maxY) ? (qy - maxY) : 0.f));
        const float dz((qz < minZ) ? (minZ - qz) : ((qz > maxZ) ? (qz - maxZ) : 0.f));
        return (dx * dx + dy * dy + dz * dz);
    }

    inline CartesianVector ExactUnitVector(const CartesianVector &v)
    {
        const float magnitude(v.GetMagnitude());
        if (std::fabs(magnitude) < std::numeric_limits<float>::epsilon())
            throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);
        return CartesianVector(v.GetX() / magnitude, v.GetY() / magnitude, v.GetZ() / magnitude);
    }

    inline float ExactCosOpeningAngle(const CartesianVector &lhs, const CartesianVector &rhs)
    {
        const float magnitudesSquared(lhs.GetMagnitudeSquared() * rhs.GetMagnitudeSquared());
        if (magnitudesSquared < std::numeric_limits<float>::epsilon())
            throw StatusCodeException(STATUS_CODE_NOT_INITIALIZED);

        float cosTheta(lhs.GetDotProduct(rhs) / std::sqrt(magnitudesSquared));
        if (cosTheta > 1.f)
            cosTheta = 1.f;
        else if (cosTheta < -1.f)
            cosTheta = -1.f;

        return cosTheta;
    }

    inline bool FailsCosOpeningAngleCut(const CartesianVector &lhs, const CartesianVector &rhs, const float minCos)
    {
        const float magnitudesSquared(lhs.GetMagnitudeSquared() * rhs.GetMagnitudeSquared());
        if (magnitudesSquared < std::numeric_limits<float>::epsilon())
            throw StatusCodeException(STATUS_CODE_NOT_INITIALIZED);

        const float dot(lhs.GetDotProduct(rhs));
        if (0.f == minCos)
            return (dot < 0.f);
        if ((minCos > 0.f) && (dot <= 0.f))
            return true;

        float cosTheta(dot / std::sqrt(magnitudesSquared));
        if (cosTheta > 1.f)
            cosTheta = 1.f;
        else if (cosTheta < -1.f)
            cosTheta = -1.f;

        return (cosTheta < minCos);
    }

    inline bool FailsCosOpeningAngleCutXYZ(const CartesianVector &lhs, const float rx, const float ry, const float rz, const float minCos)
    {
        const float rMagSq((rx * rx) + (ry * ry) + (rz * rz));
        const float magnitudesSquared(lhs.GetMagnitudeSquared() * rMagSq);
        if (magnitudesSquared < std::numeric_limits<float>::epsilon())
            throw StatusCodeException(STATUS_CODE_NOT_INITIALIZED);

        const float dot((lhs.GetX() * rx) + (lhs.GetY() * ry) + (lhs.GetZ() * rz));
        if (0.f == minCos)
            return (dot < 0.f);
        if ((minCos > 0.f) && (dot <= 0.f))
            return true;

        float cosTheta(dot / std::sqrt(magnitudesSquared));
        if (cosTheta > 1.f)
            cosTheta = 1.f;
        else if (cosTheta < -1.f)
            cosTheta = -1.f;

        return (cosTheta < minCos);
    }

    inline bool FitPointLess(const ClusterFitPoint &lhs, const ClusterFitPoint &rhs)
    {
        const CartesianVector deltaPosition(rhs.GetPosition() - lhs.GetPosition());

        if (std::fabs(deltaPosition.GetZ()) > std::numeric_limits<float>::epsilon())
            return (deltaPosition.GetZ() > std::numeric_limits<float>::epsilon());

        if (std::fabs(deltaPosition.GetX()) > std::numeric_limits<float>::epsilon())
            return (deltaPosition.GetX() > std::numeric_limits<float>::epsilon());

        if (std::fabs(deltaPosition.GetY()) > std::numeric_limits<float>::epsilon())
            return (deltaPosition.GetY() > std::numeric_limits<float>::epsilon());

        return (lhs.GetEnergy() > rhs.GetEnergy());
    }

    inline void FitCachedPointsExact(const ClusterFitPoint *const cachedPts, uint32_t *const fpIdx,
        const unsigned int nFitPoints, ClusterFitResult &clusterFitResult)
    {
        std::sort(fpIdx, fpIdx + nFitPoints,
            [cachedPts](const uint32_t a, const uint32_t b) -> bool
            {
                return FitPointLess(cachedPts[a], cachedPts[b]);
            });

        if (nFitPoints < 2u)
            return;

        try
        {
            clusterFitResult.Reset();
            CartesianVector positionSum(0.f, 0.f, 0.f);
            CartesianVector normalVectorSum(0.f, 0.f, 0.f);

            for (unsigned int i = 0u; i < nFitPoints; ++i)
            {
                const ClusterFitPoint &pt(cachedPts[fpIdx[i]]);
                positionSum += pt.GetPosition();
                normalVectorSum += pt.GetCellNormalVector();
            }

            const CartesianVector centralPosition(positionSum * (1.f / static_cast<float>(nFitPoints)));
            const CartesianVector centralDirection(ExactUnitVector(normalVectorSum));

            const CartesianVector chosenAxis(0.f, 0.f, 1.f);
            const double cosTheta(ExactCosOpeningAngle(centralDirection, chosenAxis));
            const double sinTheta(std::sin(std::acos(cosTheta)));

            const CartesianVector rotationAxis((std::fabs(cosTheta) > 0.99) ? CartesianVector(1.f, 0.f, 0.f) :
                ExactUnitVector(centralDirection.GetCrossProduct(chosenAxis)));

            const float rx(rotationAxis.GetX()), ry(rotationAxis.GetY()), rz(rotationAxis.GetZ());
            const double omc(1. - cosTheta);
            const double m00(cosTheta + rx * rx * omc);
            const double m01(rx * ry * omc - rz * sinTheta);
            const double m02(rx * rz * omc + ry * sinTheta);
            const double m10(ry * rx * omc + rz * sinTheta);
            const double m11(cosTheta + ry * ry * omc);
            const double m12(ry * rz * omc - rx * sinTheta);
            const double m20(rz * rx * omc - ry * sinTheta);
            const double m21(rz * ry * omc + rx * sinTheta);
            const double m22(cosTheta + rz * rz * omc);

            double sumP(0.), sumQ(0.), sumR(0.), sumWeights(0.);
            double sumPR(0.), sumQR(0.), sumRR(0.);
            double pCache[64], qCache[64], rCache[64];

            for (unsigned int i = 0u; i < nFitPoints; ++i)
            {
                const CartesianVector position(cachedPts[fpIdx[i]].GetPosition() - centralPosition);
                const double p(m00 * position.GetX() + m01 * position.GetY() + m02 * position.GetZ());
                const double q(m10 * position.GetX() + m11 * position.GetY() + m12 * position.GetZ());
                const double r(m20 * position.GetX() + m21 * position.GetY() + m22 * position.GetZ());

                pCache[i] = p;
                qCache[i] = q;
                rCache[i] = r;

                sumP += p;
                sumQ += q;
                sumR += r;
                sumPR += p * r;
                sumQR += q * r;
                sumRR += r * r;
                sumWeights += 1.;
            }

            const double denominatorR(sumR * sumR - sumWeights * sumRR);
            if (std::fabs(denominatorR) < std::numeric_limits<double>::epsilon())
                return;

            const double aP((sumR * sumP - sumWeights * sumPR) / denominatorR);
            const double bP((sumP - aP * sumR) / sumWeights);
            const double aQ((sumR * sumQ - sumWeights * sumQR) / denominatorR);
            const double bQ((sumQ - aQ * sumR) / sumWeights);

            const double magnitude(std::sqrt(1. + aP * aP + aQ * aQ));
            const double dirP(aP / magnitude), dirQ(aQ / magnitude), dirR(1. / magnitude);

            CartesianVector direction(
                static_cast<float>(m00 * dirP + m10 * dirQ + m20 * dirR),
                static_cast<float>(m01 * dirP + m11 * dirQ + m21 * dirR),
                static_cast<float>(m02 * dirP + m12 * dirQ + m22 * dirR));

            const CartesianVector intercept(centralPosition + CartesianVector(
                static_cast<float>(m00 * bP + m10 * bQ),
                static_cast<float>(m01 * bP + m11 * bQ),
                static_cast<float>(m02 * bP + m12 * bQ)));

            float dirCosR(direction.GetDotProduct(intercept) / intercept.GetMagnitude());
            if (0.f > dirCosR)
            {
                dirCosR = -dirCosR;
                direction = direction * -1.f;
            }

            double chi2_P(0.), chi2_Q(0.), rms(0.);
            double sumA(0.), sumL(0.), sumAL(0.), sumLL(0.);

            for (unsigned int i = 0u; i < nFitPoints; ++i)
            {
                const ClusterFitPoint &pt(cachedPts[fpIdx[i]]);
                const double p(pCache[i]);
                const double q(qCache[i]);
                const double r(rCache[i]);

                const double error(pt.GetCellSize() / 3.46);
                const double chiP((p - aP * r - bP) / error);
                const double chiQ((q - aQ * r - bQ) / error);

                chi2_P += chiP * chiP;
                chi2_Q += chiQ * chiQ;

                const CartesianVector difference(pt.GetPosition() - intercept);
                rms += (direction.GetCrossProduct(difference)).GetMagnitudeSquared();

                const float a(direction.GetDotProduct(difference));
                const float l(static_cast<float>(pt.GetPseudoLayer()));
                sumA += a;
                sumL += l;
                sumAL += a * l;
                sumLL += l * l;
            }

            const double nPoints(static_cast<double>(nFitPoints));
            const double denominatorL(sumL * sumL - nPoints * sumLL);
            if (std::fabs(denominatorL) > std::numeric_limits<double>::epsilon())
            {
                if (0. > ((sumL * sumA - nPoints * sumAL) / denominatorL))
                    direction = direction * -1.f;
            }

            clusterFitResult.SetDirection(direction);
            clusterFitResult.SetIntercept(intercept);
            clusterFitResult.SetChi2(static_cast<float>((chi2_P + chi2_Q) / nPoints));
            clusterFitResult.SetRms(static_cast<float>(std::sqrt(rms / nPoints)));
            clusterFitResult.SetRadialDirectionCosine(dirCosR);
            clusterFitResult.SetSuccessFlag(true);
        }
        catch (StatusCodeException &)
        {
            clusterFitResult.SetSuccessFlag(false);
        }
    }

    inline void ExpandDirAndUpBounds(const float minX, const float minY, const float minZ,
        const float maxX, const float maxY, const float maxZ,
        const float ux, const float uy, const float uz,
        float &uMinX, float &uMinY, float &uMinZ,
        float &uMaxX, float &uMaxY, float &uMaxZ,
        float &upMin, float &upMax)
    {
        if (ux < uMinX) uMinX = ux;
        if (ux > uMaxX) uMaxX = ux;
        if (uy < uMinY) uMinY = uy;
        if (uy > uMaxY) uMaxY = uy;
        if (uz < uMinZ) uMinZ = uz;
        if (uz > uMaxZ) uMaxZ = uz;

        const float pLo((ux >= 0.f ? ux * minX : ux * maxX) + (uy >= 0.f ? uy * minY : uy * maxY) + (uz >= 0.f ? uz * minZ : uz * maxZ));
        const float pHi((ux >= 0.f ? ux * maxX : ux * minX) + (uy >= 0.f ? uy * maxY : uy * minY) + (uz >= 0.f ? uz * maxZ : uz * minZ));
        if (pLo < upMin) upMin = pLo;
        if (pHi > upMax) upMax = pHi;
    }

    template <unsigned D, typename NodeT>
    void RecBuildExact4DRanksPacked(NodeT *const leaves, const int low, const int high)
    {
        const int nbrElts(high - low);
        if (nbrElts <= 1)
            return;

        if (nbrElts <= 128)
        {
            uint64_t seenL0(0ULL), seenL1(0ULL);
            bool anySameLayerPair(false);
            for (int k = low; k < high; ++k)
            {
                const uint32_t pk(leaves[k].packed);
                if (0u == (pk & 0x003FFFFFu))
                    continue;

                const uint32_t lay(pk >> 22);
                if (lay < 64u)
                {
                    const uint64_t bit(uint64_t(1) << lay);
                    if (0ULL != (seenL0 & bit))
                    {
                        anySameLayerPair = true;
                        break;
                    }
                    seenL0 |= bit;
                }
                else if (lay < 128u)
                {
                    const uint64_t bit(uint64_t(1) << (lay - 64u));
                    if (0ULL != (seenL1 & bit))
                    {
                        anySameLayerPair = true;
                        break;
                    }
                    seenL1 |= bit;
                }
                else
                {
                    anySameLayerPair = true;
                    break;
                }
            }
            if (!anySameLayerPair)
                return;
        }

        const int median((nbrElts / 2) - (1 - (nbrElts & 1)) + low);
        int l(low);
        int m(high - 1);

        if constexpr (D < 3u)
        {
            while (l < m)
            {
                const float pivot(leaves[median].coords[D]);
                int i(l);
                int j(m);

                do
                {
                    while (leaves[i].coords[D] < pivot) ++i;
                    while (leaves[j].coords[D] > pivot) --j;

                    if (i <= j)
                    {
                        std::swap(leaves[i], leaves[j]);
                        ++i;
                        --j;
                    }
                }
                while (i <= j);

                if (j < median) l = i;
                if (i > median) m = j;
            }
        }
        else
        {
            while (l < m)
            {
                const uint32_t pivotTop(leaves[median].packed & 0xFFC00000u);
                int i(l);
                int j(m);

                do
                {
                    while ((leaves[i].packed & 0xFFC00000u) < pivotTop) ++i;
                    while ((leaves[j].packed & 0xFFC00000u) > pivotTop) --j;

                    if (i <= j)
                    {
                        std::swap(leaves[i], leaves[j]);
                        ++i;
                        --j;
                    }
                }
                while (i <= j);

                if (j < median) l = i;
                if (i > median) m = j;
            }
        }

        const int mid(median + 1);
        constexpr unsigned nextD((D + 1u) & 3u);
        RecBuildExact4DRanksPacked<nextD>(leaves, low, mid);
        RecBuildExact4DRanksPacked<nextD>(leaves, mid, high);
    }

    template <unsigned D, typename Node4D>
    void RecBuildExact4DRanksFallback(Node4D *const leaves, const int low, const int high)
    {
        const int nbrElts(high - low);
        if (nbrElts <= 1)
            return;

        if (nbrElts <= 64)
        {
            int nSel(0);
            for (int k = low; k < high; ++k)
            {
                if (leaves[k].selId >= 0)
                {
                    if (++nSel >= 2)
                        break;
                }
            }
            if (nSel <= 1)
                return;
        }

        const int median((nbrElts / 2) - (1 - (nbrElts & 1)) + low);
        int l(low);
        int m(high - 1);

        while (l < m)
        {
            const float pivot(leaves[median].dims[D]);
            int i(l);
            int j(m);

            do
            {
                while (leaves[i].dims[D] < pivot) ++i;
                while (leaves[j].dims[D] > pivot) --j;

                if (i <= j)
                {
                    std::swap(leaves[i], leaves[j]);
                    ++i;
                    --j;
                }
            }
            while (i <= j);

            if (j < median) l = i;
            if (i > median) m = j;
        }

        const int mid(median + 1);
        constexpr unsigned nextD((D + 1u) & 3u);
        RecBuildExact4DRanksFallback<nextD>(leaves, low, mid);
        RecBuildExact4DRanksFallback<nextD>(leaves, mid, high);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::LayerSpanIndex::PropagateNodeDirections()
{
    if (blocks.empty())
    {
        rootFlags = 0u;
        return;
    }

    if (nodes.empty())
    {
        rootFlags = blocks[0].blockFlags;
        return;
    }

    const SpanLeafBlock8 *const blkArr(blocks.data());
    SpanBVHNode8 *const nodeArr(nodes.data());

    for (int ni = static_cast<int>(nodes.size()) - 1; ni >= 0; --ni)
    {
        SpanBVHNode8 &nd(nodeArr[ni]);
        const uint8_t nCh(nd.childCount);
        uint16_t uFlags(0u);

        for (uint8_t s = 0u; s < nCh; ++s)
        {
            const int32_t ch(nd.childIdx[s]);
            if (ch < 0)
            {
                const SpanLeafBlock8 &blk(blkArr[~ch]);
                nd.uMinX[s] = blk.bUMinX; nd.uMinY[s] = blk.bUMinY; nd.uMinZ[s] = blk.bUMinZ;
                nd.uMaxX[s] = blk.bUMaxX; nd.uMaxY[s] = blk.bUMaxY; nd.uMaxZ[s] = blk.bUMaxZ;
                nd.upMin[s] = blk.bUpMin;
                nd.upMax[s] = blk.bUpMax;
                nd.flags[s] = blk.blockFlags;
                uFlags |= blk.blockFlags;
            }
            else
            {
                const SpanBVHNode8 &cNode(nodeArr[ch]);
                const uint8_t cCnt(cNode.childCount);
                float uMinX(1e30f), uMinY(1e30f), uMinZ(1e30f);
                float uMaxX(-1e30f), uMaxY(-1e30f), uMaxZ(-1e30f);
                float upMin(1e30f), upMax(-1e30f);
                bool anyDir(false);

                for (uint8_t k = 0u; k < cCnt; ++k)
                {
                    if (0u != (cNode.flags[k] & SPAN_DIR_FLAGS_MASK))
                    {
                        anyDir = true;
                        if (cNode.uMinX[k] < uMinX) uMinX = cNode.uMinX[k];
                        if (cNode.uMaxX[k] > uMaxX) uMaxX = cNode.uMaxX[k];
                        if (cNode.uMinY[k] < uMinY) uMinY = cNode.uMinY[k];
                        if (cNode.uMaxY[k] > uMaxY) uMaxY = cNode.uMaxY[k];
                        if (cNode.uMinZ[k] < uMinZ) uMinZ = cNode.uMinZ[k];
                        if (cNode.uMaxZ[k] > uMaxZ) uMaxZ = cNode.uMaxZ[k];
                        if (cNode.upMin[k] < upMin) upMin = cNode.upMin[k];
                        if (cNode.upMax[k] > upMax) upMax = cNode.upMax[k];
                    }
                }

                if (!anyDir)
                {
                    uMinX = 0.f; uMinY = 0.f; uMinZ = 0.f;
                    uMaxX = 0.f; uMaxY = 0.f; uMaxZ = 0.f;
                    upMin = 0.f; upMax = 0.f;
                }

                nd.uMinX[s] = uMinX; nd.uMinY[s] = uMinY; nd.uMinZ[s] = uMinZ;
                nd.uMaxX[s] = uMaxX; nd.uMaxY[s] = uMaxY; nd.uMaxZ[s] = uMaxZ;
                nd.upMin[s] = upMin;
                nd.upMax[s] = upMax;
                nd.flags[s] = cNode.unionFlags;
                uFlags |= cNode.unionFlags;
            }
        }

        nd.unionFlags = uFlags;
    }

    rootFlags = nodeArr[0].unionFlags;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::LayerSpanIndex::Build(std::vector<RawSpanItem> &items, const unsigned int fitEpoch,
    std::vector<int32_t> &cidToLoc)
{
    blocks.clear();
    nodes.clear();
    lastRefreshedEpoch = fitEpoch;
    rootFlags = 0u;

    const int32_t nSpans(static_cast<int32_t>(items.size()));
    if (nSpans <= 0)
        return;

    RawSpanItem *const itemArr(items.data());
    float gMinX(itemArr[0].minX), gMaxX(itemArr[0].maxX);
    float gMinY(itemArr[0].minY), gMaxY(itemArr[0].maxY);
    float gMinZ(itemArr[0].minZ), gMaxZ(itemArr[0].maxZ);
    for (int32_t i = 1; i < nSpans; ++i)
    {
        const RawSpanItem &it(itemArr[i]);
        if (it.minX < gMinX) gMinX = it.minX;
        if (it.maxX > gMaxX) gMaxX = it.maxX;
        if (it.minY < gMinY) gMinY = it.minY;
        if (it.maxY > gMaxY) gMaxY = it.maxY;
        if (it.minZ < gMinZ) gMinZ = it.minZ;
        if (it.maxZ > gMaxZ) gMaxZ = it.maxZ;
    }
    rMinX = gMinX; rMaxX = gMaxX;
    rMinY = gMinY; rMaxY = gMaxY;
    rMinZ = gMinZ; rMaxZ = gMaxZ;

    int32_t *const locArr(cidToLoc.data());

    auto packBlock = [&](const RawSpanItem *const src, const int32_t cnt) -> int32_t
    {
        const int32_t blkIdx(static_cast<int32_t>(blocks.size()));
        blocks.emplace_back();
        SpanLeafBlock8 &blk(blocks.back());
        blk.count = static_cast<uint8_t>(cnt);
        blk.pad0 = 0u;
        blk.pad1 = 0u;

        float uMinX(1e30f), uMinY(1e30f), uMinZ(1e30f);
        float uMaxX(-1e30f), uMaxY(-1e30f), uMaxZ(-1e30f);
        float upMin(1e30f), upMax(-1e30f);
        uint16_t bFlags(0u);

        for (int32_t k = 0; k < cnt; ++k)
        {
            const RawSpanItem &it(src[k]);
            blk.minX[k] = it.minX; blk.minY[k] = it.minY; blk.minZ[k] = it.minZ;
            blk.maxX[k] = it.maxX; blk.maxY[k] = it.maxY; blk.maxZ[k] = it.maxZ;
            blk.u1x[k] = it.u1x; blk.u1y[k] = it.u1y; blk.u1z[k] = it.u1z;
            blk.u2x[k] = it.u2x; blk.u2y[k] = it.u2y; blk.u2z[k] = it.u2z;
            blk.cid[k] = it.cid;
            blk.flags[k] = it.flags;
            blk.spanCount[k] = it.spanCount;
            blk.spanOffset[k] = it.spanOffset;
            locArr[it.cid] = (blkIdx << 3) | k;
            bFlags |= it.flags;

            if (0u == (it.flags & 1u))
            {
                ExpandDirAndUpBounds(it.minX, it.minY, it.minZ, it.maxX, it.maxY, it.maxZ,
                    it.u1x, it.u1y, it.u1z, uMinX, uMinY, uMinZ, uMaxX, uMaxY, uMaxZ, upMin, upMax);
                if (0u != (it.flags & 2u))
                {
                    ExpandDirAndUpBounds(it.minX, it.minY, it.minZ, it.maxX, it.maxY, it.maxZ,
                        it.u2x, it.u2y, it.u2z, uMinX, uMinY, uMinZ, uMaxX, uMaxY, uMaxZ, upMin, upMax);
                }
            }
        }
        for (int32_t k = cnt; k < 8; ++k)
        {
            blk.minX[k] = 1e30f; blk.minY[k] = 1e30f; blk.minZ[k] = 1e30f;
            blk.maxX[k] = 1e30f; blk.maxY[k] = 1e30f; blk.maxZ[k] = 1e30f;
            blk.u1x[k] = 0.f; blk.u1y[k] = 0.f; blk.u1z[k] = 0.f;
            blk.u2x[k] = 0.f; blk.u2y[k] = 0.f; blk.u2z[k] = 0.f;
            blk.cid[k] = 0u;
            blk.flags[k] = 0u;
            blk.spanCount[k] = 0u;
            blk.spanOffset[k] = 0u;
        }

        if (0u == (bFlags & SPAN_DIR_FLAGS_MASK))
        {
            uMinX = 0.f; uMinY = 0.f; uMinZ = 0.f;
            uMaxX = 0.f; uMaxY = 0.f; uMaxZ = 0.f;
            upMin = 0.f; upMax = 0.f;
        }

        blk.bUMinX = uMinX; blk.bUMinY = uMinY; blk.bUMinZ = uMinZ;
        blk.bUMaxX = uMaxX; blk.bUMaxY = uMaxY; blk.bUMaxZ = uMaxZ;
        blk.bUpMin = upMin;
        blk.bUpMax = upMax;
        blk.blockFlags = bFlags;
        return blkIdx;
    };

    if (nSpans <= static_cast<int32_t>(LEAF_CAP))
    {
        blocks.reserve(1u);
        (void) packBlock(itemArr, nSpans);
        rootFlags = blocks[0].blockFlags;
        return;
    }

    auto splitOnce = [&](const int32_t lo, const int32_t hi) -> int32_t
    {
        const RawSpanItem &it0(itemArr[lo]);
        float cMinX(it0.minX + it0.maxX), cMaxX(cMinX);
        float cMinY(it0.minY + it0.maxY), cMaxY(cMinY);
        float cMinZ(it0.minZ + it0.maxZ), cMaxZ(cMinZ);
        float dMinX(it0.u1x), dMaxX(it0.u1x);
        float dMinY(it0.u1y), dMaxY(it0.u1y);
        float dMinZ(it0.u1z), dMaxZ(it0.u1z);

        for (int32_t k = lo + 1; k < hi; ++k)
        {
            const RawSpanItem &it(itemArr[k]);
            const float cx2(it.minX + it.maxX);
            const float cy2(it.minY + it.maxY);
            const float cz2(it.minZ + it.maxZ);
            if (cx2 < cMinX) cMinX = cx2;
            if (cx2 > cMaxX) cMaxX = cx2;
            if (cy2 < cMinY) cMinY = cy2;
            if (cy2 > cMaxY) cMaxY = cy2;
            if (cz2 < cMinZ) cMinZ = cz2;
            if (cz2 > cMaxZ) cMaxZ = cz2;
            if (it.u1x < dMinX) dMinX = it.u1x;
            if (it.u1x > dMaxX) dMaxX = it.u1x;
            if (it.u1y < dMinY) dMinY = it.u1y;
            if (it.u1y > dMaxY) dMaxY = it.u1y;
            if (it.u1z < dMinZ) dMinZ = it.u1z;
            if (it.u1z > dMaxZ) dMaxZ = it.u1z;
        }

        const float ext[6] = {
            cMaxX - cMinX,
            cMaxY - cMinY,
            cMaxZ - cMinZ,
            (dMaxX - dMinX) * 300.f,
            (dMaxY - dMinY) * 300.f,
            (dMaxZ - dMinZ) * 300.f
        };
        int axis(0);
        float bestExt(ext[0]);
        for (int a = 1; a < 6; ++a)
        {
            if (ext[a] > bestExt)
            {
                bestExt = ext[a];
                axis = a;
            }
        }

        const int32_t mid(lo + ((hi - lo) >> 1));
        std::nth_element(itemArr + lo, itemArr + mid, itemArr + hi,
            [axis](const RawSpanItem &a, const RawSpanItem &b) -> bool
            {
                switch (axis)
                {
                    case 0: return ((a.minX + a.maxX) < (b.minX + b.maxX));
                    case 1: return ((a.minY + a.maxY) < (b.minY + b.maxY));
                    case 2: return ((a.minZ + a.maxZ) < (b.minZ + b.maxZ));
                    case 3: return (a.u1x < b.u1x);
                    case 4: return (a.u1y < b.u1y);
                    default: return (a.u1z < b.u1z);
                }
            });
        return mid;
    };

    const size_t maxLeaves((items.size() / 4u) + 8u);
    blocks.reserve(maxLeaves);
    nodes.reserve((maxLeaves / 3u) + 4u);
    nodes.emplace_back();

    struct BuildTask
    {
        int32_t nodeIdx;
        int32_t lo;
        int32_t hi;
    };

    struct SubRange
    {
        int32_t lo;
        int32_t hi;
    };

    BuildTask stack[128];
    int sp(0);
    stack[sp++] = { 0, 0, nSpans };

    while (sp > 0)
    {
        const BuildTask task(stack[--sp]);
        SubRange subs[8];
        int nSubs(1);
        subs[0] = { task.lo, task.hi };

        for (int level = 0; level < 3; ++level)
        {
            SubRange nextSubs[8];
            int nextN(0);
            bool anySplit(false);
            for (int s = 0; s < nSubs; ++s)
            {
                const int32_t sLo(subs[s].lo), sHi(subs[s].hi);
                if ((sHi - sLo) > static_cast<int32_t>(LEAF_CAP))
                {
                    const int32_t mid(splitOnce(sLo, sHi));
                    nextSubs[nextN++] = { sLo, mid };
                    nextSubs[nextN++] = { mid, sHi };
                    anySplit = true;
                }
                else
                {
                    nextSubs[nextN++] = { sLo, sHi };
                }
            }
            for (int s = 0; s < nextN; ++s)
                subs[s] = nextSubs[s];
            nSubs = nextN;
            if (!anySplit)
                break;
        }

        SpanBVHNode8 localNode{};
        localNode.childCount = static_cast<uint8_t>(nSubs);
        localNode.unionFlags = 0u;

        for (int s = 0; s < nSubs; ++s)
        {
            const int32_t sLo(subs[s].lo), sHi(subs[s].hi);
            float bMinX(itemArr[sLo].minX), bMaxX(itemArr[sLo].maxX);
            float bMinY(itemArr[sLo].minY), bMaxY(itemArr[sLo].maxY);
            float bMinZ(itemArr[sLo].minZ), bMaxZ(itemArr[sLo].maxZ);
            for (int32_t k = sLo + 1; k < sHi; ++k)
            {
                const RawSpanItem &it(itemArr[k]);
                if (it.minX < bMinX) bMinX = it.minX;
                if (it.maxX > bMaxX) bMaxX = it.maxX;
                if (it.minY < bMinY) bMinY = it.minY;
                if (it.maxY > bMaxY) bMaxY = it.maxY;
                if (it.minZ < bMinZ) bMinZ = it.minZ;
                if (it.maxZ > bMaxZ) bMaxZ = it.maxZ;
            }
            localNode.minX[s] = bMinX; localNode.minY[s] = bMinY; localNode.minZ[s] = bMinZ;
            localNode.maxX[s] = bMaxX; localNode.maxY[s] = bMaxY; localNode.maxZ[s] = bMaxZ;

            if ((sHi - sLo) <= static_cast<int32_t>(LEAF_CAP))
            {
                const int32_t blkIdx(packBlock(itemArr + sLo, sHi - sLo));
                localNode.childIdx[s] = ~blkIdx;
            }
            else
            {
                const int32_t cNodeIdx(static_cast<int32_t>(nodes.size()));
                nodes.emplace_back();
                localNode.childIdx[s] = cNodeIdx;
                stack[sp++] = { cNodeIdx, sLo, sHi };
            }
        }

        for (int s = nSubs; s < 8; ++s)
        {
            localNode.minX[s] = 1e30f; localNode.minY[s] = 1e30f; localNode.minZ[s] = 1e30f;
            localNode.maxX[s] = 1e30f; localNode.maxY[s] = 1e30f; localNode.maxZ[s] = 1e30f;
            localNode.childIdx[s] = -1;
            localNode.flags[s] = 0u;
        }

        nodes[static_cast<size_t>(task.nodeIdx)] = localNode;
    }

    this->PropagateNodeDirections();
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::LayerTrackSeedIndex::Build(std::vector<RawTrackSeedItem> &items)
{
    blocks.clear();
    nodes.clear();

    const int32_t nPts(static_cast<int32_t>(items.size()));
    if (nPts <= 0)
        return;

    RawTrackSeedItem *const arr(items.data());
    float minX(arr[0].tx), maxX(arr[0].tx);
    float minY(arr[0].ty), maxY(arr[0].ty);
    float minZ(arr[0].tz), maxZ(arr[0].tz);
    for (int32_t i = 1; i < nPts; ++i)
    {
        if (arr[i].tx < minX) minX = arr[i].tx;
        if (arr[i].tx > maxX) maxX = arr[i].tx;
        if (arr[i].ty < minY) minY = arr[i].ty;
        if (arr[i].ty > maxY) maxY = arr[i].ty;
        if (arr[i].tz < minZ) minZ = arr[i].tz;
        if (arr[i].tz > maxZ) maxZ = arr[i].tz;
    }
    bMinX = minX; bMaxX = maxX;
    bMinY = minY; bMaxY = maxY;
    bMinZ = minZ; bMaxZ = maxZ;

    auto packBlock = [&](const RawTrackSeedItem *const src, const int32_t cnt) -> int32_t
    {
        const int32_t blkIdx(static_cast<int32_t>(blocks.size()));
        blocks.emplace_back();
        TrackSeedBlock8 &blk(blocks.back());
        blk.count = static_cast<uint8_t>(cnt);
        for (int32_t k = 0; k < cnt; ++k)
        {
            blk.tx[k] = src[k].tx;
            blk.ty[k] = src[k].ty;
            blk.tz[k] = src[k].tz;
            blk.ix[k] = src[k].ix;
            blk.iy[k] = src[k].iy;
            blk.iz[k] = src[k].iz;
            blk.cid[k] = src[k].cid;
            blk.packedLoc[k] = src[k].packedLoc;
        }
        for (int32_t k = cnt; k < 8; ++k)
        {
            blk.tx[k] = 1e30f;
            blk.ty[k] = 1e30f;
            blk.tz[k] = 1e30f;
            blk.ix[k] = 0.f;
            blk.iy[k] = 0.f;
            blk.iz[k] = 0.f;
            blk.cid[k] = 0u;
            blk.packedLoc[k] = -1;
        }
        return blkIdx;
    };

    if (nPts <= 16)
    {
        blocks.reserve(2u);
        if (nPts <= 8)
        {
            (void) packBlock(arr, nPts);
        }
        else
        {
            (void) packBlock(arr, 8);
            (void) packBlock(arr + 8, nPts - 8);
        }
        return;
    }

    const size_t maxLeaves((items.size() / 4u) + 4u);
    blocks.reserve(maxLeaves);
    nodes.reserve(2u * maxLeaves + 4u);
    nodes.push_back(TrackSeedBVHNode{});

    struct BuildTask
    {
        int32_t nodeIdx;
        int32_t lo;
        int32_t hi;
    };

    BuildTask stack[64];
    int sp(0);
    stack[sp++] = { 0, 0, nPts };

    while (sp > 0)
    {
        const BuildTask task(stack[--sp]);
        float nMinX(arr[task.lo].tx), nMaxX(nMinX);
        float nMinY(arr[task.lo].ty), nMaxY(nMinY);
        float nMinZ(arr[task.lo].tz), nMaxZ(nMinZ);
        for (int32_t k = task.lo + 1; k < task.hi; ++k)
        {
            const RawTrackSeedItem &it(arr[k]);
            if (it.tx < nMinX) nMinX = it.tx;
            if (it.tx > nMaxX) nMaxX = it.tx;
            if (it.ty < nMinY) nMinY = it.ty;
            if (it.ty > nMaxY) nMaxY = it.ty;
            if (it.tz < nMinZ) nMinZ = it.tz;
            if (it.tz > nMaxZ) nMaxZ = it.tz;
        }

        const int32_t cnt(task.hi - task.lo);
        TrackSeedBVHNode &nd(nodes[static_cast<size_t>(task.nodeIdx)]);
        nd.minX = nMinX; nd.minY = nMinY; nd.minZ = nMinZ;
        nd.maxX = nMaxX; nd.maxY = nMaxY; nd.maxZ = nMaxZ;

        if (cnt <= static_cast<int32_t>(LEAF_CAP))
        {
            nd.leftOrBlock = packBlock(arr + task.lo, cnt);
            nd.count = cnt;
        }
        else
        {
            const float ex(nMaxX - nMinX), ey(nMaxY - nMinY), ez(nMaxZ - nMinZ);
            const int axis = ((ex >= ey) && (ex >= ez)) ? 0 : ((ey >= ez) ? 1 : 2);
            const int32_t mid(task.lo + (cnt >> 1));

            std::nth_element(arr + task.lo, arr + mid, arr + task.hi,
                [axis](const RawTrackSeedItem &a, const RawTrackSeedItem &b) -> bool
                {
                    if (0 == axis) return (a.tx < b.tx);
                    if (1 == axis) return (a.ty < b.ty);
                    return (a.tz < b.tz);
                });

            const int32_t leftIdx(static_cast<int32_t>(nodes.size()));
            nd.leftOrBlock = leftIdx;
            nd.count = 0;

            nodes.push_back(TrackSeedBVHNode{});
            nodes.push_back(TrackSeedBVHNode{});

            stack[sp++] = { leftIdx + 1, mid, task.hi };
            stack[sp++] = { leftIdx, task.lo, mid };
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

CartesianVector ConeClusteringAlgorithm::LayerSpan::GetCentroid() const
{
    const float invDenom(static_cast<float>(count));
    return CartesianVector(
        static_cast<float>(sumPosX / invDenom),
        static_cast<float>(sumPosY / invDenom),
        static_cast<float>(sumPosZ / invDenom));
}

//------------------------------------------------------------------------------------------------------------------------------------------

ConeClusteringAlgorithm::ClusterState::ClusterState() :
    pTrackSeed(nullptr),
    pFirstHit(nullptr),
    fitResult(),
    nCaloHits(0u),
    nPossibleMipHits(0u),
    fittedNHits(0u),
    fitUpdatedEpoch(0u),
    hadronicEnergy(0.),
    trackSeedEnergy(0.f),
    isTrackSeeded(false),
    fitDirty(false),
    initialDirDirty(false),
    initialDirection(0.f, 0.f, 0.f),
    innerExpectedDirSum(0.f, 0.f, 0.f),
    trackSeedPos(0.f, 0.f, 0.f),
    trackDirection(0.f, 0.f, 0.f)
{
    trackLikeBits[0] = 0ULL;
    trackLikeBits[1] = 0ULL;
    trackLikeBits[2] = 0ULL;
    trackLikeBits[3] = 0ULL;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::ClusterState::Reset()
{
    pTrackSeed = nullptr;
    pFirstHit = nullptr;
    fitResult.Reset();
    nCaloHits = 0u;
    nPossibleMipHits = 0u;
    fittedNHits = 0u;
    fitUpdatedEpoch = 0u;
    hadronicEnergy = 0.;
    trackSeedEnergy = 0.f;
    isTrackSeeded = false;
    fitDirty = false;
    initialDirDirty = false;
    initialDirection.SetValues(0.f, 0.f, 0.f);
    innerExpectedDirSum.SetValues(0.f, 0.f, 0.f);
    trackSeedPos.SetValues(0.f, 0.f, 0.f);
    trackDirection.SetValues(0.f, 0.f, 0.f);
    trackLikeBits[0] = 0ULL;
    trackLikeBits[1] = 0ULL;
    trackLikeBits[2] = 0ULL;
    trackLikeBits[3] = 0ULL;
    trackLikeExtra.clear();
    hitCaloHits.clear();
    hitPosX.clear();
    hitPosY.clear();
    hitPosZ.clear();
    layerSpans.clear();
    cachedFitPoints.clear();
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::ClusterState::RecordHit(const HitEvalContext &ctx, const HitRecordData &rec)
{
    const CaloHit *const pHit(rec.pCaloHit);
    const unsigned int layer(ctx.pseudoLayer);
    const CartesianVector &pos(ctx.hitPosition);

    if (nullptr == pFirstHit)
        pFirstHit = pHit;

    ++nCaloHits;
    if (0u != rec.isPossibleMip)
        ++nPossibleMipHits;

    hadronicEnergy += rec.hadronicEnergy;

    hitCaloHits.push_back(pHit);
    const uint32_t posIdx(static_cast<uint32_t>(hitPosX.size()));
    const float px(pos.GetX());
    const float py(pos.GetY());
    const float pz(pos.GetZ());
    hitPosX.push_back(px);
    hitPosY.push_back(py);
    hitPosZ.push_back(pz);

    if (!layerSpans.empty() && (layerSpans.back().layer == layer))
    {
        LayerSpan &ls(layerSpans.back());
        ++ls.count;
        if (px < ls.minX) ls.minX = px;
        if (px > ls.maxX) ls.maxX = px;
        if (py < ls.minY) ls.minY = py;
        if (py > ls.maxY) ls.maxY = py;
        if (pz < ls.minZ) ls.minZ = pz;
        if (pz > ls.maxZ) ls.maxZ = pz;
        ls.sumPosX += px;
        ls.sumPosY += py;
        ls.sumPosZ += pz;
        ls.sumNormal += rec.cellNormalVector;
        ls.sumCellLengthScale += ctx.cellLengthScale;
        ls.sumInputEnergy += rec.inputEnergy;

        if (1u == layerSpans.size())
        {
            innerExpectedDirSum += ctx.expectedDirection;
            initialDirDirty = true;
        }
    }
    else
    {
        const bool isFirstLayer(layerSpans.empty());
        LayerSpan ls;
        ls.layer = layer;
        ls.offset = posIdx;
        ls.count = 1u;
        ls.minX = px;
        ls.minY = py;
        ls.minZ = pz;
        ls.maxX = px;
        ls.maxY = py;
        ls.maxZ = pz;
        ls.sumPosX = px;
        ls.sumPosY = py;
        ls.sumPosZ = pz;
        ls.sumNormal = CartesianVector(0.f, 0.f, 0.f);
        ls.sumNormal += rec.cellNormalVector;
        ls.sumCellLengthScale = 0.f + ctx.cellLengthScale;
        ls.sumInputEnergy = 0.f + rec.inputEnergy;
        ls.fitPointState = 0u;
        ls.fitPointIndex = 0u;
        layerSpans.push_back(ls);

        if (isFirstLayer)
        {
            innerExpectedDirSum = CartesianVector(0.f, 0.f, 0.f);
            innerExpectedDirSum += ctx.expectedDirection;
            initialDirDirty = true;
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

const CartesianVector &ConeClusteringAlgorithm::ClusterState::GetInitialDirection() const
{
    if ((0u == nCaloHits) && !isTrackSeeded)
        throw StatusCodeException(STATUS_CODE_NOT_INITIALIZED);

    if (initialDirDirty)
    {
        initialDirection = ExactUnitVector(innerExpectedDirSum);
        initialDirDirty = false;
    }

    return initialDirection;
}

//------------------------------------------------------------------------------------------------------------------------------------------

const ConeClusteringAlgorithm::LayerSpan *ConeClusteringAlgorithm::ClusterState::FindLayerSpan(const unsigned int searchLayer) const
{
    for (int idx = static_cast<int>(layerSpans.size()) - 1; idx >= 0; --idx)
    {
        const unsigned int l(layerSpans[idx].layer);
        if (l == searchLayer)
            return &layerSpans[idx];
        if (l < searchLayer)
            return nullptr;
    }

    return nullptr;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::ClusterState::HasLayer(const unsigned int searchLayer) const
{
    return (nullptr != this->FindLayerSpan(searchLayer));
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::ClusterState::SetTrackLikeHitInLayer(const unsigned int layer)
{
    if (layer < 256u)
    {
        trackLikeBits[layer >> 6] |= (uint64_t(1) << (layer & 63u));
    }
    else
    {
        const size_t extraIdx(layer - 256u);
        if (trackLikeExtra.size() <= extraIdx)
            trackLikeExtra.resize(extraIdx + 1u, 0u);
        trackLikeExtra[extraIdx] = 1u;
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::ClusterState::HasTrackLikeHitInLayer(const unsigned int layer) const
{
    if (layer < 256u)
        return (0ULL != ((trackLikeBits[layer >> 6] >> (layer & 63u)) & uint64_t(1)));

    const size_t extraIdx(layer - 256u);
    return ((extraIdx < trackLikeExtra.size()) && (0u != trackLikeExtra[extraIdx]));
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::ClusterState::HasTrackLikeHitInRange(const int startLayer, const int endLayerExclusive) const
{
    for (int iLayer = startLayer; iLayer < endLayerExclusive; ++iLayer)
    {
        if (this->HasTrackLikeHitInLayer(static_cast<unsigned int>(iLayer)))
            return true;
    }

    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------------------------------------

ConeClusteringAlgorithm::ConeClusteringAlgorithm() :
    m_pGeometry(nullptr),
    m_clusterSeedStrategy(2),
    m_shouldUseOnlyECalHits(false),
    m_shouldUseIsolatedHits(false),
    m_layersToStepBackFine(3),
    m_layersToStepBackCoarse(3),
    m_clusterFormationStrategy(0),
    m_genericDistanceCut(1.f),
    m_minHitTrackCosAngle(0.f),
    m_minHitClusterCosAngle(0.f),
    m_shouldUseTrackSeed(true),
    m_trackSeedCutOffLayer(0),
    m_shouldFollowInitialDirection(false),
    m_sameLayerPadWidthsFine(2.8f),
    m_sameLayerPadWidthsCoarse(1.8f),
    m_coneApproachMaxSeparation2(1000.f * 1000.f),
    m_tanConeAngleFine(0.3f),
    m_tanConeAngleCoarse(0.5f),
    m_additionalPadWidthsFine(2.5f),
    m_additionalPadWidthsCoarse(2.5f),
    m_maxClusterDirProjection(200.f),
    m_minClusterDirProjection(-10.f),
    m_trackPathWidth(2.f),
    m_maxTrackSeedSeparation2(250.f * 250.f),
    m_maxLayersToTrackSeed(3),
    m_maxLayersToTrackLikeHit(3),
    m_nLayersSpannedForFit(6),
    m_nLayersSpannedForApproxFit(10),
    m_nLayersToFit(8),
    m_nLayersToFitLowMipCut(0.5f),
    m_nLayersToFitLowMipMultiplier(2),
    m_fitSuccessDotProductCut1(0.75f),
    m_fitSuccessChi2Cut1(5.0f),
    m_fitSuccessDotProductCut2(0.50f),
    m_fitSuccessChi2Cut2(2.5f),
    m_mipTrackChi2Cut(2.5f),
    m_firstLayer(1)
{
    for (unsigned int i = 0; i < 16u; ++i)
        m_isFineGranularity[i] = -1;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void ConeClusteringAlgorithm::RecordHitForCluster(const uint32_t cid, const uint32_t selId, const HitEvalContext &ctx)
{
    ClusterState &st(m_workspace.clusterStates[cid]);
    st.RecordHit(ctx, m_workspace.hitRecords[selId]);
    ClusterSortKey &sk(m_workspace.clusterSortKeys[cid]);
    sk.nCaloHits = st.nCaloHits;
    sk.sortEnergy = static_cast<float>(st.hadronicEnergy);
    if (!st.fitDirty)
    {
        if (st.fitResult.IsFitSuccessful() ||
            ((st.nCaloHits > 1u) && ((st.layerSpans.back().layer - st.layerSpans.front().layer) > m_workspace.minSpanForAnyFit)))
        {
            st.fitDirty = true;
            m_workspace.dirtyFitClusterIds.push_back(cid);
        }
        else
        {
            st.fittedNHits = st.nCaloHits;
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::BuildExact4DKDRanks()
{
    if (m_workspace.kdRanksBuilt)
        return;

    m_workspace.kdRanksBuilt = true;
    const size_t nSel(m_workspace.hitContexts.size());
    m_workspace.kdRank.assign(nSel, 0);

    if (m_workspace.nodes4DPopulated && m_workspace.nodes4DFastPacked)
    {
        std::vector<Node4DRank> &nodes4D(m_workspace.nodes4D);
        const int nAvail(static_cast<int>(nodes4D.size()));
        if (nAvail <= 0)
            return;

        Node4DRank *const leaves(nodes4D.data());
        if (nAvail >= 2)
            RecBuildExact4DRanksPacked<0>(leaves, 0, nAvail);

        int32_t *const rankArr(m_workspace.kdRank.data());
        for (int idx = 0; idx < nAvail; ++idx)
        {
            const uint32_t selPlus1(leaves[idx].packed & 0x003FFFFFu);
            if (0u != selPlus1)
                rankArr[selPlus1 - 1u] = idx;
        }
        return;
    }

    const CaloHitList *const pList(m_workspace.pCurrentCaloHitList);
    if ((nullptr == pList) || pList->empty())
        return;

    const size_t nInput(pList->size());
    const CaloHit *const *const inArr(pList->data());
    const HitRecordData *const recArr(m_workspace.hitRecords.data());

    if (nSel < 4194300u)
    {
        std::vector<Node4DRank> &nodes4D(m_workspace.nodes4D);
        nodes4D.clear();
        nodes4D.reserve(nInput);

        size_t nextSel(0u);
        bool fastOk(true);
        for (size_t i = 0u; i < nInput; ++i)
        {
            if (i + 8u < nInput)
                _mm_prefetch(reinterpret_cast<const char *>(inArr[i + 8u]), _MM_HINT_T0);

            const CaloHit *const pCaloHit(inArr[i]);
            if (!PandoraContentApi::IsAvailable(*this, pCaloHit))
                continue;

            int32_t selId(-1);
            if ((nextSel < nSel) && (recArr[nextSel].pCaloHit == pCaloHit))
                selId = static_cast<int32_t>(nextSel++);

            const unsigned int pLayer(pCaloHit->GetPseudoLayer());
            if (pLayer >= 1024u)
            {
                fastOk = false;
                break;
            }

            const CartesianVector &pos(pCaloHit->GetPositionVector());
            nodes4D.push_back(Node4DRank{
                { pos.GetX(), pos.GetY(), pos.GetZ() },
                (pLayer << 22) | static_cast<uint32_t>(selId + 1)
            });
        }

        if (fastOk)
        {
            const int nAvail(static_cast<int>(nodes4D.size()));
            if (nAvail <= 0)
                return;

            Node4DRank *const leaves(nodes4D.data());
            if (nAvail >= 2)
                RecBuildExact4DRanksPacked<0>(leaves, 0, nAvail);

            int32_t *const rankArr(m_workspace.kdRank.data());
            for (int idx = 0; idx < nAvail; ++idx)
            {
                const uint32_t selPlus1(leaves[idx].packed & 0x003FFFFFu);
                if (0u != selPlus1)
                    rankArr[selPlus1 - 1u] = idx;
            }
            return;
        }
    }

    std::vector<Node4DFloat> &fb(m_workspace.nodes4DFallback);
    fb.clear();
    fb.reserve(nInput);
    size_t nextSel(0u);
    for (size_t i = 0u; i < nInput; ++i)
    {
        const CaloHit *const pCaloHit(inArr[i]);
        if (!PandoraContentApi::IsAvailable(*this, pCaloHit))
            continue;

        int32_t selId(-1);
        if ((nextSel < nSel) && (recArr[nextSel].pCaloHit == pCaloHit))
            selId = static_cast<int32_t>(nextSel++);

        const CartesianVector &pos(pCaloHit->GetPositionVector());
        fb.push_back(Node4DFloat{ { pos.GetX(), pos.GetY(), pos.GetZ(), static_cast<float>(pCaloHit->GetPseudoLayer()) }, selId });
    }

    const int nAvail(static_cast<int>(fb.size()));
    if (nAvail <= 0)
        return;

    Node4DFloat *const leaves(fb.data());
    if (nAvail >= 2)
        RecBuildExact4DRanksFallback<0>(leaves, 0, nAvail);

    int32_t *const rankArr(m_workspace.kdRank.data());
    for (int idx = 0; idx < nAvail; ++idx)
    {
        const int32_t selId(leaves[idx].selId);
        if (selId >= 0)
            rankArr[selId] = idx;
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::SortClusterStatesByNHits(const ClusterState &lhs, const ClusterState &rhs)
{
    if (lhs.nCaloHits != rhs.nCaloHits)
        return (lhs.nCaloHits > rhs.nCaloHits);

    if ((0u == lhs.nCaloHits) && (0u == rhs.nCaloHits))
    {
        if (std::fabs(lhs.trackSeedEnergy - rhs.trackSeedEnergy) > std::numeric_limits<float>::epsilon())
            return (lhs.trackSeedEnergy > rhs.trackSeedEnergy);
    }

    const float energyLhs(static_cast<float>(lhs.hadronicEnergy));
    const float energyRhs(static_cast<float>(rhs.hadronicEnergy));

    if (std::fabs(energyLhs - energyRhs) > std::numeric_limits<float>::epsilon())
        return (energyLhs > energyRhs);

    if ((lhs.nCaloHits > 0u) && (rhs.nCaloHits > 0u))
        return (*(lhs.pFirstHit) < *(rhs.pFirstHit));

    throw StatusCodeException(STATUS_CODE_NOT_FOUND);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float ConeClusteringAlgorithm::PointToSpanBoxDistSq(const float hx, const float hy, const float hz, const LayerSpan &span)
{
    const float dx((hx < span.minX) ? (span.minX - hx) : ((hx > span.maxX) ? (hx - span.maxX) : 0.f));
    const float dy((hy < span.minY) ? (span.minY - hy) : ((hy > span.maxY) ? (hy - span.maxY) : 0.f));
    const float dz((hz < span.minZ) ? (span.minZ - hz) : ((hz > span.maxZ) ? (hz - span.maxZ) : 0.f));
    return (dx * dx + dy * dy + dz * dz);
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool ConeClusteringAlgorithm::IsFineGranularity(const HitType hitType) const
{
    const unsigned int htIdx(static_cast<unsigned int>(hitType));
    if (htIdx < 16u)
    {
        if (m_isFineGranularity[htIdx] < 0)
            m_isFineGranularity[htIdx] = (m_pGeometry->GetHitTypeGranularity(hitType) <= FINE) ? 1 : 0;
        return (m_isFineGranularity[htIdx] != 0);
    }

    return (m_pGeometry->GetHitTypeGranularity(hitType) <= FINE);
}

//------------------------------------------------------------------------------------------------------------------------------------------

ConeClusteringAlgorithm::HitEvalContext ConeClusteringAlgorithm::MakeHitEvalContext(const CaloHit *const pCaloHit) const
{
    const bool isFine(this->IsFineGranularity(pCaloHit->GetHitType()));
    const float cellScale(pCaloHit->GetCellLengthScale());
    const float sameLayerDCut((isFine ? m_sameLayerPadWidthsFine : m_sameLayerPadWidthsCoarse) * cellScale);
    const float invSameLayerCutSq((sameLayerDCut >= std::numeric_limits<float>::epsilon()) ? (1.f / (sameLayerDCut * sameLayerDCut)) : 0.f);

    const HitEvalContext ctx = {
        pCaloHit->GetPositionVector(),
        pCaloHit->GetExpectedDirection(),
        pCaloHit->GetPseudoLayer(),
        isFine,
        cellScale,
        sameLayerDCut,
        invSameLayerCutSq,
        isFine ? m_tanConeAngleFine : m_tanConeAngleCoarse,
        (isFine ? m_additionalPadWidthsFine : m_additionalPadWidthsCoarse) * cellScale
    };
    return ctx;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::Run()
{
    m_firstLayer = PandoraContentApi::GetPlugins(*this)->GetPseudoLayerPlugin()->GetPseudoLayerAtIp();
    const GeometryManager *const pGeom(PandoraContentApi::GetGeometry(*this));
    if (pGeom != m_pGeometry)
    {
        m_pGeometry = pGeom;
        for (unsigned int i = 0; i < 16u; ++i)
            m_isFineGranularity[i] = -1;
    }

    const CaloHitList *pCaloHitList = nullptr;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pCaloHitList));

    if (pCaloHitList->empty())
        return STATUS_CODE_SUCCESS;

    const TrackList *pTrackList = nullptr;
    if (0 != m_clusterSeedStrategy)
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pTrackList));

    std::vector<HitEvalContext> &hitContexts(m_workspace.hitContexts);
    std::vector<HitRecordData> &hitRecords(m_workspace.hitRecords);
    ClusterStatePool &clusterStates(m_workspace.clusterStates);

    m_workspace.pCurrentCaloHitList = pCaloHitList;
    hitContexts.clear();
    hitRecords.clear();
    m_workspace.nodes4DPopulated = false;
    m_workspace.nodes4DFastPacked = false;
    m_workspace.kdRanksBuilt = false;
    m_workspace.fitEpoch = 1u;
    m_workspace.minSpanForAnyFit = std::min(m_nLayersSpannedForFit, m_nLayersSpannedForApproxFit);
    clusterStates.clear();
    m_workspace.clusterSortKeys.clear();
    m_workspace.dirtyFitClusterIds.clear();
    m_tracksKdTree.clear();

    const size_t nInputHits(pCaloHitList->size());
    hitContexts.reserve(nInputHits);
    hitRecords.reserve(nInputHits);

    const bool eager4D((nInputHits > 2048u) && (nInputHits < 4194300u));
    std::vector<Node4DRank> &nodes4D(m_workspace.nodes4D);
    bool fastPack4DOk(eager4D);
    if (eager4D)
    {
        nodes4D.clear();
        nodes4D.reserve(nInputHits);
    }

    unsigned int minPseudoLayer(std::numeric_limits<unsigned int>::max());
    unsigned int maxPseudoLayer(0u);
    const CaloHit *const *const inArr(pCaloHitList->data());

    for (size_t idx = 0u; idx < nInputHits; ++idx)
    {
        if (idx + 8u < nInputHits)
            _mm_prefetch(reinterpret_cast<const char *>(inArr[idx + 8u]), _MM_HINT_T0);

        const CaloHit *const pCaloHit(inArr[idx]);
        if (!PandoraContentApi::IsAvailable(*this, pCaloHit))
            continue;

        const unsigned int pseudoLayer(pCaloHit->GetPseudoLayer());
        int32_t selId(-1);

        if ((m_shouldUseIsolatedHits || !pCaloHit->IsIsolated()) &&
            (!m_shouldUseOnlyECalHits || (ECAL == pCaloHit->GetHitType())))
        {
            selId = static_cast<int32_t>(hitContexts.size());
            hitContexts.push_back(this->MakeHitEvalContext(pCaloHit));
            hitRecords.push_back(HitRecordData{
                pCaloHit,
                pCaloHit->GetCellNormalVector(),
                pCaloHit->GetHadronicEnergy(),
                pCaloHit->GetInputEnergy(),
                static_cast<uint8_t>(pCaloHit->IsPossibleMip() ? 1u : 0u)
            });
            if (pseudoLayer < minPseudoLayer) minPseudoLayer = pseudoLayer;
            if (pseudoLayer > maxPseudoLayer) maxPseudoLayer = pseudoLayer;
        }

        if (fastPack4DOk)
        {
            if (pseudoLayer < 1024u)
            {
                const CartesianVector &pos(pCaloHit->GetPositionVector());
                nodes4D.push_back(Node4DRank{
                    { pos.GetX(), pos.GetY(), pos.GetZ() },
                    (pseudoLayer << 22) | static_cast<uint32_t>(selId + 1)
                });
            }
            else
            {
                fastPack4DOk = false;
                nodes4D.clear();
            }
        }
    }

    if (fastPack4DOk)
    {
        m_workspace.nodes4DPopulated = true;
        m_workspace.nodes4DFastPacked = true;
    }

    if (hitContexts.empty())
    {
        if ((0 != m_clusterSeedStrategy) && (nullptr == pTrackList))
            return STATUS_CODE_FAILURE;
        return STATUS_CODE_SUCCESS;
    }

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->SeedClustersAndBuildTrackKDTree(pTrackList, clusterStates));

    const unsigned int layerSpan(maxPseudoLayer - minPseudoLayer + 1u);
    const uint32_t nSel(static_cast<uint32_t>(hitContexts.size()));

    std::vector<uint32_t> &layerSelOffsets(m_workspace.layerSelOffsets);
    std::vector<uint32_t> &layerSelCursor(m_workspace.layerSelCursor);
    std::vector<uint32_t> &layerSelFlat(m_workspace.layerSelFlat);
    layerSelOffsets.assign(layerSpan + 1u, 0u);
    layerSelFlat.resize(nSel);

    const HitEvalContext *const ctxArr(hitContexts.data());
    uint32_t *const offArr(layerSelOffsets.data());
    for (uint32_t selId = 0u; selId < nSel; ++selId)
        ++offArr[ctxArr[selId].pseudoLayer - minPseudoLayer + 1u];

    for (unsigned int offset = 0u; offset < layerSpan; ++offset)
        offArr[offset + 1u] += offArr[offset];

    layerSelCursor.assign(offArr, offArr + layerSpan);
    uint32_t *const curArr(layerSelCursor.data());
    uint32_t *const flatArr(layerSelFlat.data());
    for (uint32_t selId = 0u; selId < nSel; ++selId)
        flatArr[curArr[ctxArr[selId].pseudoLayer - minPseudoLayer]++] = selId;

    std::vector<int32_t> &selHitClusterId(m_workspace.selHitClusterId);
    selHitClusterId.assign(nSel, -1);

    std::vector<int32_t> &selHitLocalIdx(m_workspace.selHitLocalIdx);
    if (selHitLocalIdx.size() < nSel)
        selHitLocalIdx.resize(nSel, -1);

    std::vector<LayerSpanIndex> &layerSpanIndices(m_workspace.layerSpanIndices);
    if (layerSpanIndices.size() < layerSpan)
        layerSpanIndices.resize(layerSpan);
    for (unsigned int offset = 0u; offset < layerSpan; ++offset)
        layerSpanIndices[offset].clear();

    std::vector<LayerTrackSeedIndex> &layerTrackSeedIndices(m_workspace.layerTrackSeedIndices);
    if (layerTrackSeedIndices.size() < layerSpan)
        layerTrackSeedIndices.resize(layerSpan);
    for (unsigned int offset = 0u; offset < layerSpan; ++offset)
        layerTrackSeedIndices[offset].clear();

    std::vector<uint32_t> &seenStamp(m_workspace.seenStamp);
    seenStamp.assign(clusterStates.size(), 0u);
    uint32_t curStamp(0u);

    const bool trackHistoryActive(m_shouldUseTrackSeed && !m_shouldFollowInitialDirection && (m_maxLayersToTrackLikeHit > 0u));
    int maxTrackLikeLayer(-1);

    std::vector<RawSpanItem> &rawSpanItems(m_workspace.rawSpanItems);
    std::vector<RawTrackSeedItem> &rawTrackSeedItems(m_workspace.rawTrackSeedItems);
    std::vector<int32_t> &cidToPackedLoc(m_workspace.cidToPackedLoc);

    for (unsigned int offset = 0u; offset < layerSpan; ++offset)
    {
        const uint32_t sliceBeg(offArr[offset]);
        const uint32_t sliceLen(offArr[offset + 1u] - sliceBeg);
        if (0u == sliceLen)
            continue;

        const uint32_t *const layerSelIds(flatArr + sliceBeg);
        const unsigned int pseudoLayer(minPseudoLayer + offset);

        const StatusCode statusPrev(this->FindHitsInPreviousLayers(pseudoLayer, minPseudoLayer, maxTrackLikeLayer, layerSelIds, sliceLen, curStamp));
        if (STATUS_CODE_SUCCESS != statusPrev)
        {
            m_tracksKdTree.clear();
            return statusPrev;
        }

        const StatusCode statusSame(this->FindHitsInSameLayer(pseudoLayer, layerSelIds, sliceLen, curStamp));
        if (STATUS_CODE_SUCCESS != statusSame)
        {
            m_tracksKdTree.clear();
            return statusSame;
        }

        if (pseudoLayer < maxPseudoLayer)
        {
            this->UpdateClusterFitResults(clusterStates);

            if (seenStamp.size() < clusterStates.size())
                seenStamp.resize(clusterStates.size(), 0u);
            if (++curStamp == 0u)
            {
                std::fill(seenStamp.begin(), seenStamp.end(), 0u);
                curStamp = 1u;
            }

            rawSpanItems.clear();
            rawTrackSeedItems.clear();

            const bool checkLayerTkSeeds(m_shouldUseTrackSeed &&
                (!m_shouldFollowInitialDirection || (pseudoLayer <= m_trackSeedCutOffLayer)));
            const bool strictTkEligibleByLayer(pseudoLayer < m_maxLayersToTrackSeed);
            const int tkHistStart(std::max(0, static_cast<int>(pseudoLayer) - static_cast<int>(m_maxLayersToTrackLikeHit)));
            const bool afterTrackCutOff(pseudoLayer > m_trackSeedCutOffLayer);

            for (uint32_t li = 0u; li < sliceLen; ++li)
            {
                const uint32_t selId(layerSelIds[li]);
                const int32_t cid(selHitClusterId[selId]);
                if (cid < 0)
                    continue;

                const uint32_t ucid(static_cast<uint32_t>(cid));
                ClusterState &st(clusterStates[ucid]);

                if (seenStamp[ucid] != curStamp)
                {
                    seenStamp[ucid] = curStamp;
                    const LayerSpan &ls(st.layerSpans.back());

                    RawSpanItem rsi;
                    rsi.cid = ucid;
                    rsi.spanCount = ls.count;
                    rsi.spanOffset = ls.offset;
                    rsi.pad = 0u;
                    rsi.minX = ls.minX; rsi.minY = ls.minY; rsi.minZ = ls.minZ;
                    rsi.maxX = ls.maxX; rsi.maxY = ls.maxY; rsi.maxZ = ls.maxZ;

                    const bool isTk(st.isTrackSeeded);
                    const bool useTrackSeed(m_shouldUseTrackSeed && isTk);
                    const bool fitOk(st.fitResult.IsFitSuccessful());
                    const CartesianVector &initialDir(st.GetInitialDirection());
                    const bool followInit(m_shouldFollowInitialDirection && isTk && afterTrackCutOff);

                    bool evalTkSeed(false);
                    if (checkLayerTkSeeds && isTk)
                    {
                        const bool hasRecentTkHit((m_maxLayersToTrackLikeHit > 0u) &&
                            st.HasTrackLikeHitInRange(tkHistStart, static_cast<int>(pseudoLayer)));
                        evalTkSeed = (strictTkEligibleByLayer || hasRecentTkHit);
                    }

                    const uint16_t extraBits(static_cast<uint16_t>(
                        (evalTkSeed ? 64u : 0u) |
                        (isTk ? 128u : 0u) |
                        ((ls.count >= 2u) ? 256u : 0u)));

                    if (useTrackSeed && !afterTrackCutOff)
                    {
                        const CartesianVector &cDir(fitOk ? st.fitResult.GetDirection() : initialDir);
                        rsi.u1x = cDir.GetX(); rsi.u1y = cDir.GetY(); rsi.u1z = cDir.GetZ();
                        rsi.u2x = 0.f; rsi.u2y = 0.f; rsi.u2z = 0.f;
                        rsi.flags = static_cast<uint16_t>(1u | extraBits);
                    }
                    else if (!fitOk)
                    {
                        rsi.u1x = initialDir.GetX();
                        rsi.u1y = initialDir.GetY();
                        rsi.u1z = initialDir.GetZ();
                        rsi.u2x = 0.f; rsi.u2y = 0.f; rsi.u2z = 0.f;
                        rsi.flags = static_cast<uint16_t>((followInit ? 8u : 32u) | extraBits);
                    }
                    else
                    {
                        const CartesianVector &fitDir(st.fitResult.GetDirection());
                        const bool mipScale5(isTk && (st.fitResult.GetChi2() < m_mipTrackChi2Cut));
                        rsi.u1x = fitDir.GetX();
                        rsi.u1y = fitDir.GetY();
                        rsi.u1z = fitDir.GetZ();
                        rsi.u2x = initialDir.GetX();
                        rsi.u2y = initialDir.GetY();
                        rsi.u2z = initialDir.GetZ();
                        rsi.flags = static_cast<uint16_t>(2u | (mipScale5 ? 4u : 32u) | (followInit ? 16u : 32u) | extraBits);
                    }
                    rawSpanItems.push_back(rsi);

                    if (evalTkSeed)
                    {
                        rawTrackSeedItems.push_back(RawTrackSeedItem{
                            ucid, -1,
                            st.trackSeedPos.GetX(), st.trackSeedPos.GetY(), st.trackSeedPos.GetZ(),
                            initialDir.GetX(), initialDir.GetY(), initialDir.GetZ()
                        });
                    }
                }

                if (trackHistoryActive && st.isTrackSeeded && !st.HasTrackLikeHitInLayer(pseudoLayer))
                {
                    const HitEvalContext &ctx(ctxArr[selId]);
                    float tempDistance(std::numeric_limits<float>::max());
                    const StatusCode tkSc(this->GetDistanceToTrackSeed(st, ctx.hitPosition, ctx.isFine, ctx.cellLengthScale, tempDistance));
                    if ((STATUS_CODE_SUCCESS != tkSc) && (STATUS_CODE_UNCHANGED != tkSc))
                    {
                        m_tracksKdTree.clear();
                        return tkSc;
                    }
                    if ((STATUS_CODE_SUCCESS == tkSc) && (tempDistance < m_genericDistanceCut))
                    {
                        st.SetTrackLikeHitInLayer(pseudoLayer);
                        if (static_cast<int>(pseudoLayer) > maxTrackLikeLayer)
                            maxTrackLikeLayer = static_cast<int>(pseudoLayer);
                    }
                }
            }

            if (cidToPackedLoc.size() < clusterStates.size())
                cidToPackedLoc.resize(clusterStates.size(), -1);

            layerSpanIndices[offset].Build(rawSpanItems, m_workspace.fitEpoch, cidToPackedLoc);

            for (size_t ti = 0, tiEnd = rawTrackSeedItems.size(); ti < tiEnd; ++ti)
                rawTrackSeedItems[ti].packedLoc = cidToPackedLoc[rawTrackSeedItems[ti].cid];

            layerTrackSeedIndices[offset].Build(rawTrackSeedItems);
        }
    }

    m_tracksKdTree.clear();

    return this->MaterializeClusters(clusterStates);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::SeedClustersAndBuildTrackKDTree(const TrackList *const pTrackList,
    ClusterStatePool &clusterStates)
{
    m_tracksKdTree.clear();

    if (0 == m_clusterSeedStrategy)
        return STATUS_CODE_SUCCESS;

    if (nullptr == pTrackList)
        return STATUS_CODE_FAILURE;

    std::vector<TrackKDNode3D> &trackNodes(m_workspace.trackNodes);
    std::vector<ClusterSortKey> &sortKeys(m_workspace.clusterSortKeys);
    trackNodes.clear();
    const size_t nTracks(pTrackList->size());
    trackNodes.reserve(nTracks);
    clusterStates.reserve(nTracks);
    sortKeys.reserve(nTracks);

    std::array<float, 3> tmin{ {0.f, 0.f, 0.f} }, tmax{ {0.f, 0.f, 0.f} };
    unsigned int nFormTracks(0u);
    int32_t nextSeedCid(0);

    for (TrackList::const_iterator iter = pTrackList->begin(), iterEnd = pTrackList->end(); iter != iterEnd; ++iter)
    {
        const Track *const pTrack(*iter);
        if (!pTrack->CanFormPfo())
            continue;

        bool useTrack(false);
        if (2 == m_clusterSeedStrategy)
        {
            useTrack = true;
        }
        else if ((1 == m_clusterSeedStrategy) && pTrack->IsProjectedToEndCap())
        {
            useTrack = true;
        }

        if (!useTrack)
            continue;

        const int32_t clusterId(nextSeedCid++);
        const TrackState &trackState(pTrack->GetTrackStateAtCalorimeter());
        ClusterState &st(clusterStates.alloc());
        st.pTrackSeed = pTrack;
        st.isTrackSeeded = true;
        st.trackSeedEnergy = pTrack->GetEnergyAtDca();
        st.trackSeedPos = trackState.GetPosition();
        st.trackDirection = ExactUnitVector(trackState.GetMomentum());
        st.initialDirection = st.trackDirection;
        st.initialDirDirty = false;

        sortKeys.push_back(ClusterSortKey{ 0u, st.trackSeedEnergy });

        const CartesianVector &pos(st.trackSeedPos);
        trackNodes.emplace_back(clusterId, pos.GetX(), pos.GetY(), pos.GetZ());

        if (0u == nFormTracks)
        {
            tmin[0] = pos.GetX(); tmin[1] = pos.GetY(); tmin[2] = pos.GetZ();
            tmax[0] = pos.GetX(); tmax[1] = pos.GetY(); tmax[2] = pos.GetZ();
        }
        else
        {
            tmin[0] = std::min(pos.GetX(), tmin[0]);
            tmin[1] = std::min(pos.GetY(), tmin[1]);
            tmin[2] = std::min(pos.GetZ(), tmin[2]);
            tmax[0] = std::max(pos.GetX(), tmax[0]);
            tmax[1] = std::max(pos.GetY(), tmax[1]);
            tmax[2] = std::max(pos.GetZ(), tmax[2]);
        }

        ++nFormTracks;
    }

    if (nFormTracks > 0u)
    {
        m_workspace.tkBoundsMin = tmin;
        m_workspace.tkBoundsMax = tmax;
        const KDTreeCube tracksBoundingRegion(tmin[0], tmax[0], tmin[1], tmax[1], tmin[2], tmax[2]);
        m_tracksKdTree.build(trackNodes, tracksBoundingRegion);
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::UpdateClusterFitResults(ClusterStatePool &clusterStates)
{
    std::vector<uint32_t> &dirtyIds(m_workspace.dirtyFitClusterIds);
    if (dirtyIds.empty())
        return;

    const unsigned int epoch(++m_workspace.fitEpoch);
    ClusterFitPointList &fitPoints(m_workspace.fitPoints);
    uint32_t fpIdxBuf[64];

    for (size_t di = 0, diEnd = dirtyIds.size(); di < diEnd; ++di)
    {
        ClusterState &st(clusterStates[dirtyIds[di]]);
        st.fitDirty = false;
        const unsigned int nHits(st.nCaloHits);

        if (nHits == st.fittedNHits)
            continue;

        const bool prevFitOk(st.fitResult.IsFitSuccessful());
        st.fitResult.Reset();

        if ((nHits > 1u) && !st.layerSpans.empty())
        {
            const unsigned int innerLayer(st.layerSpans.front().layer);
            const unsigned int outerLayer(st.layerSpans.back().layer);
            const unsigned int nLayersSpanned(outerLayer - innerLayer);

            if (nLayersSpanned > m_nLayersSpannedForFit)
            {
                unsigned int nLayersToFit(m_nLayersToFit);
                const float mipFraction(static_cast<float>(st.nPossibleMipHits) / static_cast<float>(nHits));

                if ((mipFraction - m_nLayersToFitLowMipCut) < std::numeric_limits<float>::epsilon())
                    nLayersToFit *= m_nLayersToFitLowMipMultiplier;

                const unsigned int startLayer((nLayersSpanned > nLayersToFit) ? (outerLayer - nLayersToFit) : innerLayer);
                const size_t nOccupiedLayers(st.layerSpans.size());

                if ((startLayer < outerLayer) && (nOccupiedLayers >= 2u))
                {
                    int firstIdx(static_cast<int>(nOccupiedLayers) - 1);
                    while ((firstIdx > 0) && (st.layerSpans[static_cast<size_t>(firstIdx - 1)].layer >= startLayer))
                        --firstIdx;

                    unsigned int nCollected(0u);
                    const bool useFastIdx((nOccupiedLayers - static_cast<size_t>(firstIdx)) <= 64u);
                    if (!useFastIdx)
                    {
                        fitPoints.clear();
                        fitPoints.reserve(std::min(nOccupiedLayers, static_cast<size_t>(outerLayer - startLayer + 1u)));
                    }

                    bool buildFailed(false);
                    for (size_t si = static_cast<size_t>(firstIdx); si < nOccupiedLayers; ++si)
                    {
                        LayerSpan &ls(st.layerSpans[si]);
                        if (ls.layer < startLayer)
                            continue;
                        if (ls.layer > outerLayer)
                            break;

                        if (0u == ls.fitPointState)
                        {
                            try
                            {
                                const float invCount(static_cast<float>(ls.count));
                                const uint32_t fpIdx(static_cast<uint32_t>(st.cachedFitPoints.size()));
                                st.cachedFitPoints.push_back(ClusterFitPoint(ls.GetCentroid(), ExactUnitVector(ls.sumNormal),
                                    ls.sumCellLengthScale / invCount, ls.sumInputEnergy / invCount, ls.layer));
                                ls.fitPointIndex = fpIdx;
                                ls.fitPointState = 1u;
                            }
                            catch (StatusCodeException &)
                            {
                                ls.fitPointState = 2u;
                                st.fitResult.SetSuccessFlag(false);
                                buildFailed = true;
                                break;
                            }
                        }
                        else if (2u == ls.fitPointState)
                        {
                            st.fitResult.SetSuccessFlag(false);
                            buildFailed = true;
                            break;
                        }

                        if (useFastIdx)
                            fpIdxBuf[nCollected++] = ls.fitPointIndex;
                        else
                            fitPoints.push_back(st.cachedFitPoints[ls.fitPointIndex]);
                    }

                    if (!buildFailed)
                    {
                        if (useFastIdx)
                            FitCachedPointsExact(st.cachedFitPoints.data(), fpIdxBuf, nCollected, st.fitResult);
                        else
                            (void) ClusterFitHelper::FitPoints(fitPoints, st.fitResult);

                        if (st.fitResult.IsFitSuccessful())
                        {
                            const float dotProduct(st.fitResult.GetDirection().GetDotProduct(st.GetInitialDirection()));
                            const float chi2(st.fitResult.GetChi2());

                            if (((dotProduct < m_fitSuccessDotProductCut1) && (chi2 > m_fitSuccessChi2Cut1)) ||
                                ((dotProduct < m_fitSuccessDotProductCut2) && (chi2 > m_fitSuccessChi2Cut2)))
                            {
                                st.fitResult.SetSuccessFlag(false);
                            }
                        }
                    }
                }
            }
            else if (nLayersSpanned > m_nLayersSpannedForApproxFit)
            {
                const CartesianVector centroidChange(st.layerSpans.back().GetCentroid() - st.layerSpans.front().GetCentroid());
                st.fitResult.Reset();
                st.fitResult.SetDirection(ExactUnitVector(centroidChange));
                st.fitResult.SetSuccessFlag(true);
            }
        }

        if (prevFitOk || st.fitResult.IsFitSuccessful())
            st.fitUpdatedEpoch = epoch;

        st.fittedNHits = nHits;
    }

    dirtyIds.clear();
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ConeClusteringAlgorithm::RefreshSpanIndexDirections(LayerSpanIndex &spanIdx, const ClusterStatePool &clusterStates,
    const unsigned int searchLayer, const unsigned int curFitEpoch) const
{
    if (spanIdx.lastRefreshedEpoch == curFitEpoch)
        return;

    const unsigned int prevEpoch(spanIdx.lastRefreshedEpoch);
    SpanLeafBlock8 *const blkArr(spanIdx.blocks.data());
    const size_t nBlocks(spanIdx.blocks.size());
    bool anyBlockChanged(false);

    for (size_t bi = 0; bi < nBlocks; ++bi)
    {
        SpanLeafBlock8 &blk(blkArr[bi]);
        const uint8_t cnt(blk.count);

        bool blockDirty(false);
        for (uint8_t k = 0u; k < cnt; ++k)
        {
            if (clusterStates[blk.cid[k]].fitUpdatedEpoch > prevEpoch)
            {
                blockDirty = true;
                break;
            }
        }
        if (!blockDirty)
            continue;

        anyBlockChanged = true;
        float uMinX(1e30f), uMinY(1e30f), uMinZ(1e30f);
        float uMaxX(-1e30f), uMaxY(-1e30f), uMaxZ(-1e30f);
        float upMin(1e30f), upMax(-1e30f);
        uint16_t bFlags(0u);

        for (uint8_t k = 0u; k < cnt; ++k)
        {
            const ClusterState &st(clusterStates[blk.cid[k]]);
            const uint16_t keepBits(static_cast<uint16_t>(blk.flags[k] & SPAN_KEEP_FLAGS_MASK));
            const bool fitOk(st.fitResult.IsFitSuccessful());
            const CartesianVector &initialDir(st.GetInitialDirection());
            const bool useTrackSeed(m_shouldUseTrackSeed && st.isTrackSeeded);

            if (useTrackSeed && (searchLayer <= m_trackSeedCutOffLayer))
            {
                const CartesianVector &cDir(fitOk ? st.fitResult.GetDirection() : initialDir);
                blk.u1x[k] = cDir.GetX();
                blk.u1y[k] = cDir.GetY();
                blk.u1z[k] = cDir.GetZ();
                const uint16_t fl(static_cast<uint16_t>(1u | keepBits));
                blk.flags[k] = fl;
                bFlags |= fl;
                continue;
            }

            const bool followInit(m_shouldFollowInitialDirection && st.isTrackSeeded && (searchLayer > m_trackSeedCutOffLayer));

            if (!fitOk)
            {
                const float ux(initialDir.GetX()), uy(initialDir.GetY()), uz(initialDir.GetZ());
                blk.u1x[k] = ux;
                blk.u1y[k] = uy;
                blk.u1z[k] = uz;
                const uint16_t fl(static_cast<uint16_t>((followInit ? 8u : 32u) | keepBits));
                blk.flags[k] = fl;
                bFlags |= fl;

                ExpandDirAndUpBounds(blk.minX[k], blk.minY[k], blk.minZ[k], blk.maxX[k], blk.maxY[k], blk.maxZ[k],
                    ux, uy, uz, uMinX, uMinY, uMinZ, uMaxX, uMaxY, uMaxZ, upMin, upMax);
            }
            else
            {
                const CartesianVector &fitDir(st.fitResult.GetDirection());
                const bool mipScale5(st.isTrackSeeded && (st.fitResult.GetChi2() < m_mipTrackChi2Cut));
                const float u1x(fitDir.GetX()), u1y(fitDir.GetY()), u1z(fitDir.GetZ());
                const float u2x(initialDir.GetX()), u2y(initialDir.GetY()), u2z(initialDir.GetZ());
                blk.u1x[k] = u1x; blk.u1y[k] = u1y; blk.u1z[k] = u1z;
                blk.u2x[k] = u2x; blk.u2y[k] = u2y; blk.u2z[k] = u2z;
                const uint16_t fl(static_cast<uint16_t>(2u | (mipScale5 ? 4u : 32u) | (followInit ? 16u : 32u) | keepBits));
                blk.flags[k] = fl;
                bFlags |= fl;

                ExpandDirAndUpBounds(blk.minX[k], blk.minY[k], blk.minZ[k], blk.maxX[k], blk.maxY[k], blk.maxZ[k],
                    u1x, u1y, u1z, uMinX, uMinY, uMinZ, uMaxX, uMaxY, uMaxZ, upMin, upMax);
                ExpandDirAndUpBounds(blk.minX[k], blk.minY[k], blk.minZ[k], blk.maxX[k], blk.maxY[k], blk.maxZ[k],
                    u2x, u2y, u2z, uMinX, uMinY, uMinZ, uMaxX, uMaxY, uMaxZ, upMin, upMax);
            }
        }

        if (0u == (bFlags & SPAN_DIR_FLAGS_MASK))
        {
            uMinX = 0.f; uMinY = 0.f; uMinZ = 0.f;
            uMaxX = 0.f; uMaxY = 0.f; uMaxZ = 0.f;
            upMin = 0.f; upMax = 0.f;
        }

        blk.bUMinX = uMinX; blk.bUMinY = uMinY; blk.bUMinZ = uMinZ;
        blk.bUMaxX = uMaxX; blk.bUMaxY = uMaxY; blk.bUMaxZ = uMaxZ;
        blk.bUpMin = upMin;
        blk.bUpMax = upMax;
        blk.blockFlags = bFlags;
    }

    if (anyBlockChanged)
        spanIdx.PropagateNodeDirections();

    spanIdx.lastRefreshedEpoch = curFitEpoch;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::FindHitsInPreviousLayers(const unsigned int pseudoLayer, const unsigned int minPseudoLayer,
    const int /*maxTrackLikeLayer*/, const uint32_t *const layerSelIds, const uint32_t nLayerHits, uint32_t &curStamp)
{
    if (0u == pseudoLayer)
        return STATUS_CODE_SUCCESS;

    const HitEvalContext *const ctxArr(m_workspace.hitContexts.data());
    std::vector<LayerSpanIndex> &layerSpanIndices(m_workspace.layerSpanIndices);
    const std::vector<LayerTrackSeedIndex> &layerTrackSeedIndices(m_workspace.layerTrackSeedIndices);
    int32_t *const selHitClusterId(m_workspace.selHitClusterId.data());
    ClusterStatePool &clusterStates(m_workspace.clusterStates);
    const std::vector<ClusterSortKey> &sortKeys(m_workspace.clusterSortKeys);
    std::vector<uint32_t> &seenStamp(m_workspace.seenStamp);
    std::vector<TrackKDNode3D> &foundTracks(m_workspace.foundTracks);
    std::vector<uint32_t> &nearbyTrackClusterIds(m_workspace.nearbyTrackClusterIds);
    std::vector<uint32_t> &nearbyClusterIds(m_workspace.nearbyClusterIds);
    std::vector<CandRef> &nearbyCandRefs(m_workspace.nearbyCandRefs);

    const unsigned int curFitEpoch(m_workspace.fitEpoch);
    const unsigned int maxStepBack(std::max(m_layersToStepBackFine, m_layersToStepBackCoarse));
    for (unsigned int sb = 1u; (sb <= maxStepBack) && (sb <= pseudoLayer); ++sb)
    {
        const unsigned int sLayer(pseudoLayer - sb);
        if (sLayer >= minPseudoLayer)
        {
            LayerSpanIndex &spanIdx(layerSpanIndices[sLayer - minPseudoLayer]);
            if (!spanIdx.empty() && (spanIdx.lastRefreshedEpoch != curFitEpoch))
                this->RefreshSpanIndexDirections(spanIdx, clusterStates, sLayer, curFitEpoch);
        }
    }

    const float maxTrackSeedSeparation(std::sqrt(m_maxTrackSeedSeparation2) * 1.0001f + 1e-3f);
    const float maxTrackSeedSepSq((maxTrackSeedSeparation * maxTrackSeedSeparation) + 1.f);
    const float invMaxTrackSeedSep2((m_maxTrackSeedSeparation2 > std::numeric_limits<float>::epsilon()) ? (1.f / m_maxTrackSeedSeparation2) : 0.f);
    const float maxConeSep(std::sqrt(m_coneApproachMaxSeparation2));
    const float maxConeSepBound(maxConeSep * 1.0001f + 1e-3f);
    const float maxAbsClusterDirProj(std::max(std::fabs(m_maxClusterDirProjection), std::fabs(m_minClusterDirProjection)));
    const float maxProj(std::min(maxAbsClusterDirProj, maxConeSep));
    const bool hasTracksTree(!m_tracksKdTree.empty());
    const bool zeroCosAngleCut(0.f == m_minHitClusterCosAngle);
    const bool zeroTkCosAngleCut(0.f == m_minHitTrackCosAngle);
    const float minDirProj(m_minClusterDirProjection);
    const float maxDirProj(m_maxClusterDirProjection);

    if (seenStamp.size() < clusterStates.size())
        seenStamp.resize(clusterStates.size(), 0u);

    const ClusterSortKey *const skArr(sortKeys.data());

    auto compareClusterIds = [&](const uint32_t lhs, const uint32_t rhs) -> bool
    {
        if (lhs == rhs)
            return false;
        const ClusterSortKey kl(skArr[lhs]);
        const ClusterSortKey kr(skArr[rhs]);
        if (kl.nCaloHits != kr.nCaloHits)
            return (kl.nCaloHits > kr.nCaloHits);
        if (std::fabs(kl.sortEnergy - kr.sortEnergy) > std::numeric_limits<float>::epsilon())
            return (kl.sortEnergy > kr.sortEnergy);
        if (kl.nCaloHits > 0u)
            return (*(clusterStates[lhs].pFirstHit) < *(clusterStates[rhs].pFirstHit));
        throw StatusCodeException(STATUS_CODE_NOT_FOUND);
    };

    auto compareCandRefs = [&](const CandRef &lhs, const CandRef &rhs) -> bool
    {
        return compareClusterIds(lhs.cid, rhs.cid);
    };

    int32_t leafBuf[512];

    for (uint32_t li = 0u; li < nLayerHits; ++li)
    {
        const uint32_t selId(layerSelIds[li]);
        if (selHitClusterId[selId] >= 0)
            continue;

        const HitEvalContext &ctx(ctxArr[selId]);
        const unsigned int layersToStepBack(ctx.isFine ? m_layersToStepBackFine : m_layersToStepBackCoarse);

        if (0u == layersToStepBack)
            continue;

        const float qx(ctx.hitPosition.GetX());
        const float qy(ctx.hitPosition.GetY());
        const float qz(ctx.hitPosition.GetZ());
        const float ex(ctx.expectedDirection.GetX());
        const float ey(ctx.expectedDirection.GetY());
        const float ez(ctx.expectedDirection.GetZ());
        const bool canFilterCone((ctx.tanConeAngle >= 0.f) && (ctx.conePadTerm >= 1e-4f));
        const bool canFilterTkPerp((ctx.conePadTerm >= 1e-4f) && (m_trackPathWidth >= 0.f) && (invMaxTrackSeedSep2 > 0.f));

        const bool qxGe0(qx >= 0.f), qyGe0(qy >= 0.f), qzGe0(qz >= 0.f);
        const bool exGe0(ex >= 0.f), eyGe0(ey >= 0.f), ezGe0(ez >= 0.f);

        bool earlyTracksQueried(false);
        int32_t bestClusterId(-1);
        float bestClusterEnergy(0.f);
        float smallestGenericDistance(m_genericDistanceCut);

        for (unsigned int stepBackLayer = 1u; (stepBackLayer <= layersToStepBack) && (stepBackLayer <= pseudoLayer); ++stepBackLayer)
        {
            const unsigned int searchLayer(pseudoLayer - stepBackLayer);
            const bool isSeedSearchLayer((0u == searchLayer) || (searchLayer < m_firstLayer));
            bool needDedup(false);

            if (isSeedSearchLayer)
            {
                nearbyClusterIds.clear();
                if (hasTracksTree)
                {
                    if (!earlyTracksQueried)
                    {
                        earlyTracksQueried = true;
                        nearbyTrackClusterIds.clear();

                        const float seedMaxRaw(smallestGenericDistance * 1.0002f + 1e-4f);
                        const float seedPerp(seedMaxRaw * (maxProj * ctx.tanConeAngle + ctx.conePadTerm));
                        const float tkSearchWidth(std::min(maxConeSepBound,
                            std::sqrt(maxProj * maxProj + seedPerp * seedPerp) * 1.001f + 1e-3f));

                        const std::array<float, 3> &tkMin(m_workspace.tkBoundsMin);
                        const std::array<float, 3> &tkMax(m_workspace.tkBoundsMax);
                        if (((qx + tkSearchWidth) >= tkMin[0]) && ((qx - tkSearchWidth) <= tkMax[0]) &&
                            ((qy + tkSearchWidth) >= tkMin[1]) && ((qy - tkSearchWidth) <= tkMax[1]) &&
                            ((qz + tkSearchWidth) >= tkMin[2]) && ((qz - tkSearchWidth) <= tkMax[2]))
                        {
                            const KDTreeCube searchRegionTks(build_3d_kd_search_region(ctx.hitPosition, tkSearchWidth, tkSearchWidth, tkSearchWidth));
                            foundTracks.clear();
                            m_tracksKdTree.search(searchRegionTks, foundTracks);

                            const float tkSearchWidthSq((tkSearchWidth * tkSearchWidth) + 1.f);
                            for (size_t ti = 0, tiEnd = foundTracks.size(); ti < tiEnd; ++ti)
                            {
                                const int32_t cid(foundTracks[ti].data);
                                if (cid < 0)
                                    continue;

                                const ClusterState &st(clusterStates[static_cast<uint32_t>(cid)]);
                                const float dx(qx - st.trackSeedPos.GetX());
                                const float dy(qy - st.trackSeedPos.GetY());
                                const float dz(qz - st.trackSeedPos.GetZ());
                                if ((dx * dx + dy * dy + dz * dz) > tkSearchWidthSq)
                                    continue;

                                if (canFilterCone)
                                {
                                    const float ux(st.trackDirection.GetX());
                                    const float uy(st.trackDirection.GetY());
                                    const float uz(st.trackDirection.GetZ());
                                    if (zeroTkCosAngleCut && ((ex * ux + ey * uy + ez * uz) < -1e-4f))
                                        continue;

                                    const float dAlong(ux * dx + uy * dy + uz * dz);
                                    if ((dAlong <= (minDirProj - 0.1f)) || (dAlong >= (maxDirProj + 0.1f)))
                                        continue;

                                    const float dCut((std::fabs(dAlong) * ctx.tanConeAngle) + ctx.conePadTerm);
                                    const float cx(uy * dz - uz * dy), cy(uz * dx - ux * dz), cz(ux * dy - uy * dx);
                                    const float maxP(seedMaxRaw * dCut);
                                    if ((cx * cx + cy * cy + cz * cz) > (maxP * maxP * 1.002f + 1e-3f))
                                        continue;
                                }

                                nearbyTrackClusterIds.push_back(static_cast<uint32_t>(cid));
                            }
                        }
                    }

                    if (!nearbyTrackClusterIds.empty())
                    {
                        if (++curStamp == 0u)
                        {
                            std::fill(seenStamp.begin(), seenStamp.end(), 0u);
                            curStamp = 1u;
                        }
                        needDedup = true;
                        for (size_t ti = 0, tiEnd = nearbyTrackClusterIds.size(); ti < tiEnd; ++ti)
                        {
                            const uint32_t cid(nearbyTrackClusterIds[ti]);
                            if (seenStamp[cid] != curStamp)
                            {
                                seenStamp[cid] = curStamp;
                                nearbyClusterIds.push_back(cid);
                            }
                        }
                    }
                }
            }
            else
            {
                if (searchLayer < minPseudoLayer)
                    continue;

                nearbyCandRefs.clear();
                if (hasTracksTree)
                {
                    const LayerTrackSeedIndex &tkIdx(layerTrackSeedIndices[searchLayer - minPseudoLayer]);
                    if (!tkIdx.empty() &&
                        ((qx + maxTrackSeedSeparation) >= tkIdx.bMinX) && ((qx - maxTrackSeedSeparation) <= tkIdx.bMaxX) &&
                        ((qy + maxTrackSeedSeparation) >= tkIdx.bMinY) && ((qy - maxTrackSeedSeparation) <= tkIdx.bMaxY) &&
                        ((qz + maxTrackSeedSeparation) >= tkIdx.bMinZ) && ((qz - maxTrackSeedSeparation) <= tkIdx.bMaxZ))
                    {
                        const __m256 vQx(_mm256_set1_ps(qx));
                        const __m256 vQy(_mm256_set1_ps(qy));
                        const __m256 vQz(_mm256_set1_ps(qz));
                        const __m256 vTkMaxSq(_mm256_set1_ps(maxTrackSeedSepSq));
                        const float rawTkBound(std::min(m_genericDistanceCut, smallestGenericDistance * 5.001f) * 1.001f + 1e-3f);
                        const __m256 vPadRaw(_mm256_set1_ps(ctx.conePadTerm * rawTkBound));
                        const __m256 vInvMaxSep2(_mm256_set1_ps(invMaxTrackSeedSep2));
                        const __m256 vTkPathW(_mm256_set1_ps(m_trackPathWidth));

                        auto evalTkBlock = [&](const TrackSeedBlock8 &blk)
                        {
                            const uint32_t validM((1u << blk.count) - 1u);
                            const __m256 dx(_mm256_sub_ps(vQx, _mm256_loadu_ps(blk.tx)));
                            const __m256 dy(_mm256_sub_ps(vQy, _mm256_loadu_ps(blk.ty)));
                            const __m256 dz(_mm256_sub_ps(vQz, _mm256_loadu_ps(blk.tz)));
                            const __m256 d2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz)));
                            uint32_t m(static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d2, vTkMaxSq, _CMP_LE_OQ))) & validM);
                            if (0u == m)
                                return;

                            if (canFilterTkPerp)
                            {
                                const __m256 ix(_mm256_loadu_ps(blk.ix));
                                const __m256 iy(_mm256_loadu_ps(blk.iy));
                                const __m256 iz(_mm256_loadu_ps(blk.iz));
                                const __m256 cx(_mm256_sub_ps(_mm256_mul_ps(iy, dz), _mm256_mul_ps(iz, dy)));
                                const __m256 cy(_mm256_sub_ps(_mm256_mul_ps(iz, dx), _mm256_mul_ps(ix, dz)));
                                const __m256 cz(_mm256_sub_ps(_mm256_mul_ps(ix, dy), _mm256_mul_ps(iy, dx)));
                                const __m256 dPerp2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(cx, cx), _mm256_mul_ps(cy, cy)), _mm256_mul_ps(cz, cz)));

                                const __m256 flex(_mm256_add_ps(_mm256_set1_ps(1.f),
                                    _mm256_mul_ps(vTkPathW, _mm256_sqrt_ps(_mm256_mul_ps(d2, vInvMaxSep2)))));
                                const __m256 maxPerp(_mm256_mul_ps(flex, vPadRaw));
                                const __m256 allowedP2(_mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(maxPerp, maxPerp), _mm256_set1_ps(1.002f)), _mm256_set1_ps(1e-3f)));
                                m &= static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(dPerp2, allowedP2, _CMP_LE_OQ)));
                                if (0u == m)
                                    return;
                            }

                            if (!needDedup)
                            {
                                if (++curStamp == 0u)
                                {
                                    std::fill(seenStamp.begin(), seenStamp.end(), 0u);
                                    curStamp = 1u;
                                }
                                needDedup = true;
                            }
                            while (m != 0u)
                            {
                                const int lane(__builtin_ctz(m));
                                m &= (m - 1u);
                                const uint32_t cid(blk.cid[lane]);
                                seenStamp[cid] = curStamp;
                                nearbyCandRefs.push_back(CandRef{ cid, blk.packedLoc[lane] });
                            }
                        };

                        if (tkIdx.nodes.empty())
                        {
                            for (size_t bi = 0, biEnd = tkIdx.blocks.size(); bi < biEnd; ++bi)
                                evalTkBlock(tkIdx.blocks[bi]);
                        }
                        else
                        {
                            const TrackSeedBVHNode *const tNodes(tkIdx.nodes.data());
                            const TrackSeedBlock8 *const tBlocks(tkIdx.blocks.data());
                            int32_t tStack[64];
                            int tSp(0);
                            tStack[tSp++] = 0;
                            while (tSp > 0)
                            {
                                const TrackSeedBVHNode &nd(tNodes[tStack[--tSp]]);
                                if (nd.count > 0)
                                {
                                    evalTkBlock(tBlocks[nd.leftOrBlock]);
                                }
                                else
                                {
                                    const int32_t lIdx(nd.leftOrBlock);
                                    const TrackSeedBVHNode &ln(tNodes[lIdx]);
                                    const TrackSeedBVHNode &rn(tNodes[lIdx + 1]);
                                    if (PointBoxDistSq6(qx, qy, qz, rn.minX, rn.minY, rn.minZ, rn.maxX, rn.maxY, rn.maxZ) <= maxTrackSeedSepSq)
                                        tStack[tSp++] = lIdx + 1;
                                    if (PointBoxDistSq6(qx, qy, qz, ln.minX, ln.minY, ln.minZ, ln.maxX, ln.maxY, ln.maxZ) <= maxTrackSeedSepSq)
                                        tStack[tSp++] = lIdx;
                                }
                            }
                        }
                    }
                }
            }

            if (searchLayer >= minPseudoLayer)
            {
                const LayerSpanIndex &spanIdx(layerSpanIndices[searchLayer - minPseudoLayer]);
                if (!spanIdx.empty())
                {
                    const float rawUnscaled(smallestGenericDistance * 1.0002f + 1e-4f);
                    const float rawInit5(smallestGenericDistance * 5.001f + 1e-3f);
                    const float rawMip5(std::min(m_genericDistanceCut * 1.0002f + 1e-4f, rawInit5));
                    const float maxMipUnscaled(std::max(rawUnscaled, rawMip5));
                    const float maxAllRaw(std::max(maxMipUnscaled, rawInit5));

                    const uint16_t rFlags(spanIdx.rootFlags);
                    float maxPossibleRaw(rawUnscaled);
                    if (0u != (rFlags & 1u))
                    {
                        if (m_shouldFollowInitialDirection)
                            maxPossibleRaw = rawInit5;
                        else if (m_shouldUseTrackSeed || (0u != m_clusterSeedStrategy))
                            maxPossibleRaw = maxMipUnscaled;
                    }
                    else if (0u != (rFlags & (8u | 16u)))
                    {
                        maxPossibleRaw = maxAllRaw;
                    }
                    else if (0u != (rFlags & 4u))
                    {
                        maxPossibleRaw = maxMipUnscaled;
                    }

                    const float maxPerp(maxPossibleRaw * (maxProj * ctx.tanConeAngle + ctx.conePadTerm));
                    const float coneSearchRadius(std::min(maxConeSepBound,
                        std::sqrt(maxProj * maxProj + maxPerp * maxPerp) * 1.001f + 1e-3f));
                    const float coneSearchRadiusSq(coneSearchRadius * coneSearchRadius);

                    if (PointBoxDistSq6(qx, qy, qz, spanIdx.rMinX, spanIdx.rMinY, spanIdx.rMinZ,
                            spanIdx.rMaxX, spanIdx.rMaxY, spanIdx.rMaxZ) <= coneSearchRadiusSq)
                    {
                        const SpanLeafBlock8 *const blkArr(spanIdx.blocks.data());
                        int nLeafBlk(0);

                        auto flushLeafBlocks = [&]()
                        {
                            const __m256 vZero(_mm256_setzero_ps());
                            const __m256 vQx(_mm256_set1_ps(qx));
                            const __m256 vQy(_mm256_set1_ps(qy));
                            const __m256 vQz(_mm256_set1_ps(qz));
                            const __m256 vMaxDistSq(_mm256_set1_ps(coneSearchRadiusSq));

                            for (int lbi = 0; lbi < nLeafBlk; ++lbi)
                            {
                                const int32_t blkIdx(leafBuf[lbi]);
                                const SpanLeafBlock8 &blk(blkArr[blkIdx]);
                                const uint32_t validMask((1u << blk.count) - 1u);
                                const __m256 dxLo(_mm256_sub_ps(vQx, _mm256_loadu_ps(blk.maxX)));
                                const __m256 dxHi(_mm256_sub_ps(vQx, _mm256_loadu_ps(blk.minX)));
                                const __m256 dyLo(_mm256_sub_ps(vQy, _mm256_loadu_ps(blk.maxY)));
                                const __m256 dyHi(_mm256_sub_ps(vQy, _mm256_loadu_ps(blk.minY)));
                                const __m256 dzLo(_mm256_sub_ps(vQz, _mm256_loadu_ps(blk.maxZ)));
                                const __m256 dzHi(_mm256_sub_ps(vQz, _mm256_loadu_ps(blk.minZ)));

                                const __m256 bx(_mm256_max_ps(vZero, _mm256_max_ps(dxLo, _mm256_sub_ps(vZero, dxHi))));
                                const __m256 by(_mm256_max_ps(vZero, _mm256_max_ps(dyLo, _mm256_sub_ps(vZero, dyHi))));
                                const __m256 bz(_mm256_max_ps(vZero, _mm256_max_ps(dzLo, _mm256_sub_ps(vZero, dzHi))));
                                const __m256 boxDistSq(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(bx, bx), _mm256_mul_ps(by, by)), _mm256_mul_ps(bz, bz)));

                                const uint32_t boxMask(static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(boxDistSq, vMaxDistSq, _CMP_LE_OQ))) & validMask);
                                if (0u == boxMask)
                                    continue;

                                uint32_t passMask(boxMask);
                                if (canFilterCone)
                                {
                                    const uint16_t bFlags(blk.blockFlags);
                                    const __m256i fl32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk.flags))));

                                    uint32_t bypassMask(0u);
                                    if (0u != (bFlags & 1u))
                                    {
                                        bypassMask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(
                                            _mm256_cmpeq_epi32(_mm256_and_si256(fl32, _mm256_set1_epi32(1)), _mm256_set1_epi32(1)))));
                                    }

                                    uint32_t activeMask(boxMask & ~bypassMask);
                                    if (0u != activeMask)
                                    {
                                        const __m256 u1x(_mm256_loadu_ps(blk.u1x));
                                        const __m256 u1y(_mm256_loadu_ps(blk.u1y));
                                        const __m256 u1z(_mm256_loadu_ps(blk.u1z));

                                        if (zeroCosAngleCut)
                                        {
                                            const __m256 dot(_mm256_add_ps(_mm256_add_ps(
                                                _mm256_mul_ps(_mm256_set1_ps(ex), u1x),
                                                _mm256_mul_ps(_mm256_set1_ps(ey), u1y)),
                                                _mm256_mul_ps(_mm256_set1_ps(ez), u1z)));
                                            activeMask &= static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(dot, _mm256_set1_ps(-1e-4f), _CMP_GE_OQ)));
                                        }

                                        uint32_t dirPassMask(0u);
                                        if (0u != activeMask)
                                        {
                                            const bool hasMultiHit(0u != (bFlags & 256u));

                                            auto testDir8 = [&](const __m256 ux, const __m256 uy, const __m256 uz, const __m256 rawB) -> uint32_t
                                            {
                                                const __m256 mxGe0(_mm256_cmp_ps(ux, vZero, _CMP_GE_OQ));
                                                const __m256 myGe0(_mm256_cmp_ps(uy, vZero, _CMP_GE_OQ));
                                                const __m256 mzGe0(_mm256_cmp_ps(uz, vZero, _CMP_GE_OQ));

                                                const __m256 dLo(_mm256_add_ps(_mm256_add_ps(
                                                    _mm256_mul_ps(ux, _mm256_blendv_ps(dxHi, dxLo, mxGe0)),
                                                    _mm256_mul_ps(uy, _mm256_blendv_ps(dyHi, dyLo, myGe0))),
                                                    _mm256_mul_ps(uz, _mm256_blendv_ps(dzHi, dzLo, mzGe0))));

                                                const __m256 dHi(_mm256_add_ps(_mm256_add_ps(
                                                    _mm256_mul_ps(ux, _mm256_blendv_ps(dxLo, dxHi, mxGe0)),
                                                    _mm256_mul_ps(uy, _mm256_blendv_ps(dyLo, dyHi, myGe0))),
                                                    _mm256_mul_ps(uz, _mm256_blendv_ps(dzLo, dzHi, mzGe0))));

                                                const __m256 dHiPlus(_mm256_add_ps(dHi, _mm256_set1_ps(0.1f)));
                                                const __m256 dLoMinus(_mm256_sub_ps(dLo, _mm256_set1_ps(0.1f)));
                                                const __m256 vMinP(_mm256_set1_ps(minDirProj));
                                                const __m256 vMaxP(_mm256_set1_ps(maxDirProj));

                                                const __m256 inProj(_mm256_and_ps(
                                                    _mm256_cmp_ps(dHiPlus, vMinP, _CMP_GT_OQ),
                                                    _mm256_cmp_ps(dLoMinus, vMaxP, _CMP_LT_OQ)));

                                                const __m256 clampedLo(_mm256_max_ps(vMinP, dLoMinus));
                                                const __m256 clampedHi(_mm256_min_ps(vMaxP, dHiPlus));
                                                const __m256 vSign(_mm256_set1_ps(-0.0f));
                                                const __m256 maxAbsAlong(_mm256_max_ps(
                                                    _mm256_andnot_ps(vSign, clampedLo),
                                                    _mm256_andnot_ps(vSign, clampedHi)));

                                                const __m256 spanMaxPerp(_mm256_mul_ps(rawB,
                                                    _mm256_add_ps(_mm256_mul_ps(maxAbsAlong, _mm256_set1_ps(ctx.tanConeAngle)), _mm256_set1_ps(ctx.conePadTerm))));
                                                const __m256 spanMaxPerp2(_mm256_mul_ps(spanMaxPerp, spanMaxPerp));
                                                const __m256 perpTerm(_mm256_mul_ps(spanMaxPerp2, _mm256_set1_ps(1.0002f)));
                                                const __m256 sumSq(_mm256_add_ps(_mm256_mul_ps(maxAbsAlong, maxAbsAlong), perpTerm));
                                                const __m256 allowedSq(_mm256_add_ps(_mm256_mul_ps(sumSq, _mm256_set1_ps(1.002f)), _mm256_set1_ps(0.5f)));

                                                __m256 ok(_mm256_and_ps(inProj, _mm256_cmp_ps(boxDistSq, allowedSq, _CMP_LE_OQ)));
                                                uint32_t mRes(static_cast<uint32_t>(_mm256_movemask_ps(ok)));
                                                if ((0u == mRes) || !hasMultiHit)
                                                    return mRes;

                                                const __m256 uyDzLo(_mm256_mul_ps(uy, _mm256_blendv_ps(dzHi, dzLo, myGe0)));
                                                const __m256 uyDzHi(_mm256_mul_ps(uy, _mm256_blendv_ps(dzLo, dzHi, myGe0)));
                                                const __m256 uzDyLo(_mm256_mul_ps(uz, _mm256_blendv_ps(dyHi, dyLo, mzGe0)));
                                                const __m256 uzDyHi(_mm256_mul_ps(uz, _mm256_blendv_ps(dyLo, dyHi, mzGe0)));
                                                const __m256 cxLo(_mm256_sub_ps(uyDzLo, uzDyHi));
                                                const __m256 cxHi(_mm256_sub_ps(uyDzHi, uzDyLo));
                                                const __m256 vSlack(_mm256_set1_ps(1e-2f));
                                                const __m256 cxAbs(_mm256_max_ps(vZero, _mm256_sub_ps(_mm256_max_ps(cxLo, _mm256_sub_ps(vZero, cxHi)), vSlack)));

                                                const __m256 uzDxLo(_mm256_mul_ps(uz, _mm256_blendv_ps(dxHi, dxLo, mzGe0)));
                                                const __m256 uzDxHi(_mm256_mul_ps(uz, _mm256_blendv_ps(dxLo, dxHi, mzGe0)));
                                                const __m256 uxDzLo(_mm256_mul_ps(ux, _mm256_blendv_ps(dzHi, dzLo, mxGe0)));
                                                const __m256 uxDzHi(_mm256_mul_ps(ux, _mm256_blendv_ps(dzLo, dzHi, mxGe0)));
                                                const __m256 cyLo(_mm256_sub_ps(uzDxLo, uxDzHi));
                                                const __m256 cyHi(_mm256_sub_ps(uzDxHi, uxDzLo));
                                                const __m256 cyAbs(_mm256_max_ps(vZero, _mm256_sub_ps(_mm256_max_ps(cyLo, _mm256_sub_ps(vZero, cyHi)), vSlack)));

                                                const __m256 uxDyLo(_mm256_mul_ps(ux, _mm256_blendv_ps(dyHi, dyLo, mxGe0)));
                                                const __m256 uxDyHi(_mm256_mul_ps(ux, _mm256_blendv_ps(dyLo, dyHi, mxGe0)));
                                                const __m256 uyDxLo(_mm256_mul_ps(uy, _mm256_blendv_ps(dxHi, dxLo, myGe0)));
                                                const __m256 uyDxHi(_mm256_mul_ps(uy, _mm256_blendv_ps(dxLo, dxHi, myGe0)));
                                                const __m256 czLo(_mm256_sub_ps(uxDyLo, uyDxHi));
                                                const __m256 czHi(_mm256_sub_ps(uxDyHi, uyDxLo));
                                                const __m256 czAbs(_mm256_max_ps(vZero, _mm256_sub_ps(_mm256_max_ps(czLo, _mm256_sub_ps(vZero, czHi)), vSlack)));

                                                const __m256 perpMinSq(_mm256_add_ps(_mm256_add_ps(
                                                    _mm256_mul_ps(cxAbs, cxAbs), _mm256_mul_ps(cyAbs, cyAbs)), _mm256_mul_ps(czAbs, czAbs)));
                                                const __m256 maxP2(_mm256_add_ps(_mm256_mul_ps(spanMaxPerp2, _mm256_set1_ps(1.002f)), _mm256_set1_ps(0.05f)));
                                                return (mRes & static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(perpMinSq, maxP2, _CMP_LE_OQ))));
                                            };

                                            __m256 vR1(_mm256_set1_ps(rawUnscaled));
                                            if (0u != (bFlags & 4u))
                                            {
                                                const __m256 mMip(_mm256_castsi256_ps(
                                                    _mm256_cmpeq_epi32(_mm256_and_si256(fl32, _mm256_set1_epi32(4)), _mm256_set1_epi32(4))));
                                                vR1 = _mm256_blendv_ps(vR1, _mm256_set1_ps(rawMip5), mMip);
                                            }
                                            if (0u != (bFlags & 8u))
                                            {
                                                const __m256 mInit(_mm256_castsi256_ps(
                                                    _mm256_cmpeq_epi32(_mm256_and_si256(fl32, _mm256_set1_epi32(8)), _mm256_set1_epi32(8))));
                                                vR1 = _mm256_blendv_ps(vR1, _mm256_set1_ps(rawInit5), mInit);
                                            }

                                            dirPassMask = testDir8(u1x, u1y, u1z, vR1);

                                            if (0u != (bFlags & 2u))
                                            {
                                                const uint32_t hasDir2Mask(static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(
                                                    _mm256_cmpeq_epi32(_mm256_and_si256(fl32, _mm256_set1_epi32(2)), _mm256_set1_epi32(2))))));
                                                const uint32_t need2(activeMask & ~dirPassMask & hasDir2Mask);
                                                if (0u != need2)
                                                {
                                                    __m256 vR2(_mm256_set1_ps(rawUnscaled));
                                                    if (0u != (bFlags & 16u))
                                                    {
                                                        const __m256 mInit2(_mm256_castsi256_ps(
                                                            _mm256_cmpeq_epi32(_mm256_and_si256(fl32, _mm256_set1_epi32(16)), _mm256_set1_epi32(16))));
                                                        vR2 = _mm256_blendv_ps(vR2, _mm256_set1_ps(rawInit5), mInit2);
                                                    }
                                                    const uint32_t pass2(testDir8(
                                                        _mm256_loadu_ps(blk.u2x),
                                                        _mm256_loadu_ps(blk.u2y),
                                                        _mm256_loadu_ps(blk.u2z),
                                                        vR2));
                                                    dirPassMask |= (pass2 & hasDir2Mask);
                                                }
                                            }
                                        }
                                        passMask = (boxMask & bypassMask) | (activeMask & dirPassMask);
                                    }
                                    else
                                    {
                                        passMask = (boxMask & bypassMask);
                                    }
                                }

                                if (isSeedSearchLayer)
                                {
                                    if (needDedup)
                                    {
                                        while (passMask != 0u)
                                        {
                                            const int lane(__builtin_ctz(passMask));
                                            passMask &= (passMask - 1u);
                                            const uint32_t cid(blk.cid[lane]);
                                            if (seenStamp[cid] != curStamp)
                                                nearbyClusterIds.push_back(cid);
                                        }
                                    }
                                    else
                                    {
                                        while (passMask != 0u)
                                        {
                                            const int lane(__builtin_ctz(passMask));
                                            passMask &= (passMask - 1u);
                                            nearbyClusterIds.push_back(blk.cid[lane]);
                                        }
                                    }
                                }
                                else
                                {
                                    const int32_t baseLoc(blkIdx << 3);
                                    if (needDedup)
                                    {
                                        while (passMask != 0u)
                                        {
                                            const int lane(__builtin_ctz(passMask));
                                            passMask &= (passMask - 1u);
                                            const uint32_t cid(blk.cid[lane]);
                                            if (seenStamp[cid] != curStamp)
                                                nearbyCandRefs.push_back(CandRef{ cid, baseLoc | lane });
                                        }
                                    }
                                    else
                                    {
                                        while (passMask != 0u)
                                        {
                                            const int lane(__builtin_ctz(passMask));
                                            passMask &= (passMask - 1u);
                                            nearbyCandRefs.push_back(CandRef{ blk.cid[lane], baseLoc | lane });
                                        }
                                    }
                                }
                            }
                            nLeafBlk = 0;
                        };

                        if (spanIdx.nodes.empty())
                        {
                            leafBuf[0] = 0;
                            nLeafBlk = 1;
                            flushLeafBlocks();
                        }
                        else
                        {
                            const SpanBVHNode8 *const nodeArr(spanIdx.nodes.data());
                            const __m256 vZero(_mm256_setzero_ps());
                            const __m256 vQx(_mm256_set1_ps(qx));
                            const __m256 vQy(_mm256_set1_ps(qy));
                            const __m256 vQz(_mm256_set1_ps(qz));
                            const __m256 vMaxDistSq(_mm256_set1_ps(coneSearchRadiusSq));

                            int32_t bvhStack[128];
                            int bvhSp(0);
                            bvhStack[bvhSp++] = 0;

                            while (bvhSp > 0)
                            {
                                const SpanBVHNode8 &nd8(nodeArr[bvhStack[--bvhSp]]);
                                const uint32_t validCh((1u << nd8.childCount) - 1u);

                                const __m256 dxLo(_mm256_sub_ps(vQx, _mm256_loadu_ps(nd8.maxX)));
                                const __m256 dxHi(_mm256_sub_ps(vQx, _mm256_loadu_ps(nd8.minX)));
                                const __m256 dyLo(_mm256_sub_ps(vQy, _mm256_loadu_ps(nd8.maxY)));
                                const __m256 dyHi(_mm256_sub_ps(vQy, _mm256_loadu_ps(nd8.minY)));
                                const __m256 dzLo(_mm256_sub_ps(vQz, _mm256_loadu_ps(nd8.maxZ)));
                                const __m256 dzHi(_mm256_sub_ps(vQz, _mm256_loadu_ps(nd8.minZ)));

                                const __m256 bx(_mm256_max_ps(vZero, _mm256_max_ps(dxLo, _mm256_sub_ps(vZero, dxHi))));
                                const __m256 by(_mm256_max_ps(vZero, _mm256_max_ps(dyLo, _mm256_sub_ps(vZero, dyHi))));
                                const __m256 bz(_mm256_max_ps(vZero, _mm256_max_ps(dzLo, _mm256_sub_ps(vZero, dzHi))));
                                const __m256 dSq(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(bx, bx), _mm256_mul_ps(by, by)), _mm256_mul_ps(bz, bz)));

                                uint32_t survMask(static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(dSq, vMaxDistSq, _CMP_LE_OQ))) & validCh);
                                if (0u == survMask)
                                    continue;

                                if (canFilterCone)
                                {
                                    const uint16_t uFlags(nd8.unionFlags);
                                    const __m256i fl32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(nd8.flags))));

                                    uint32_t bypassM(0u);
                                    if (0u != (uFlags & 1u))
                                    {
                                        bypassM = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(
                                            _mm256_cmpeq_epi32(_mm256_and_si256(fl32, _mm256_set1_epi32(1)), _mm256_set1_epi32(1)))));
                                    }

                                    uint32_t coneM(survMask & ~bypassM);
                                    if (0u != coneM)
                                    {
                                        const __m256 uMinX(_mm256_loadu_ps(nd8.uMinX));
                                        const __m256 uMinY(_mm256_loadu_ps(nd8.uMinY));
                                        const __m256 uMinZ(_mm256_loadu_ps(nd8.uMinZ));
                                        const __m256 uMaxX(_mm256_loadu_ps(nd8.uMaxX));
                                        const __m256 uMaxY(_mm256_loadu_ps(nd8.uMaxY));
                                        const __m256 uMaxZ(_mm256_loadu_ps(nd8.uMaxZ));

                                        if (zeroCosAngleCut)
                                        {
                                            const __m256 cMax(_mm256_add_ps(_mm256_add_ps(
                                                _mm256_mul_ps(_mm256_set1_ps(ex), exGe0 ? uMaxX : uMinX),
                                                _mm256_mul_ps(_mm256_set1_ps(ey), eyGe0 ? uMaxY : uMinY)),
                                                _mm256_mul_ps(_mm256_set1_ps(ez), ezGe0 ? uMaxZ : uMinZ)));
                                            coneM &= static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(cMax, _mm256_set1_ps(-2e-4f), _CMP_GE_OQ)));
                                        }

                                        if (0u != coneM)
                                        {
                                            const __m256 px1(_mm256_mul_ps(uMinX, dxLo)), px2(_mm256_mul_ps(uMinX, dxHi));
                                            const __m256 px3(_mm256_mul_ps(uMaxX, dxLo)), px4(_mm256_mul_ps(uMaxX, dxHi));
                                            const __m256 ixLo(_mm256_min_ps(_mm256_min_ps(px1, px2), _mm256_min_ps(px3, px4)));
                                            const __m256 ixHi(_mm256_max_ps(_mm256_max_ps(px1, px2), _mm256_max_ps(px3, px4)));

                                            const __m256 py1(_mm256_mul_ps(uMinY, dyLo)), py2(_mm256_mul_ps(uMinY, dyHi));
                                            const __m256 py3(_mm256_mul_ps(uMaxY, dyLo)), py4(_mm256_mul_ps(uMaxY, dyHi));
                                            const __m256 iyLo(_mm256_min_ps(_mm256_min_ps(py1, py2), _mm256_min_ps(py3, py4)));
                                            const __m256 iyHi(_mm256_max_ps(_mm256_max_ps(py1, py2), _mm256_max_ps(py3, py4)));

                                            const __m256 pz1(_mm256_mul_ps(uMinZ, dzLo)), pz2(_mm256_mul_ps(uMinZ, dzHi));
                                            const __m256 pz3(_mm256_mul_ps(uMaxZ, dzLo)), pz4(_mm256_mul_ps(uMaxZ, dzHi));
                                            const __m256 izLo(_mm256_min_ps(_mm256_min_ps(pz1, pz2), _mm256_min_ps(pz3, pz4)));
                                            const __m256 izHi(_mm256_max_ps(_mm256_max_ps(pz1, pz2), _mm256_max_ps(pz3, pz4)));

                                            const __m256 boxLo(_mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(ixLo, iyLo), izLo), _mm256_set1_ps(0.2f)));
                                            const __m256 boxHi(_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(ixHi, iyHi), izHi), _mm256_set1_ps(0.2f)));

                                            const __m256 uqLo(_mm256_add_ps(_mm256_add_ps(
                                                _mm256_mul_ps(vQx, qxGe0 ? uMinX : uMaxX),
                                                _mm256_mul_ps(vQy, qyGe0 ? uMinY : uMaxY)),
                                                _mm256_mul_ps(vQz, qzGe0 ? uMinZ : uMaxZ)));
                                            const __m256 uqHi(_mm256_add_ps(_mm256_add_ps(
                                                _mm256_mul_ps(vQx, qxGe0 ? uMaxX : uMinX),
                                                _mm256_mul_ps(vQy, qyGe0 ? uMaxY : uMinY)),
                                                _mm256_mul_ps(vQz, qzGe0 ? uMaxZ : uMinZ)));

                                            const __m256 radLo(_mm256_sub_ps(_mm256_sub_ps(uqLo, _mm256_loadu_ps(nd8.upMax)), _mm256_set1_ps(0.5f)));
                                            const __m256 radHi(_mm256_add_ps(_mm256_sub_ps(uqHi, _mm256_loadu_ps(nd8.upMin)), _mm256_set1_ps(0.5f)));

                                            const __m256 aLo(_mm256_max_ps(boxLo, radLo));
                                            const __m256 aHi(_mm256_min_ps(boxHi, radHi));
                                            const __m256 vMinP(_mm256_set1_ps(minDirProj));
                                            const __m256 vMaxP(_mm256_set1_ps(maxDirProj));

                                            const __m256 inProj(_mm256_and_ps(
                                                _mm256_cmp_ps(aLo, aHi, _CMP_LE_OQ),
                                                _mm256_and_ps(
                                                    _mm256_cmp_ps(aHi, vMinP, _CMP_GT_OQ),
                                                    _mm256_cmp_ps(aLo, vMaxP, _CMP_LT_OQ))));

                                            const __m256 cLo(_mm256_max_ps(vMinP, aLo));
                                            const __m256 cHi(_mm256_min_ps(vMaxP, aHi));
                                            const __m256 vSign(_mm256_set1_ps(-0.0f));
                                            const __m256 maxAbs(_mm256_max_ps(
                                                _mm256_andnot_ps(vSign, cLo),
                                                _mm256_andnot_ps(vSign, cHi)));

                                            __m256 vNRaw(_mm256_set1_ps(rawUnscaled));
                                            if (0u != (uFlags & 4u))
                                            {
                                                const __m256 mMip(_mm256_castsi256_ps(
                                                    _mm256_cmpeq_epi32(_mm256_and_si256(fl32, _mm256_set1_epi32(4)), _mm256_set1_epi32(4))));
                                                vNRaw = _mm256_blendv_ps(vNRaw, _mm256_set1_ps(maxMipUnscaled), mMip);
                                            }
                                            if (0u != (uFlags & (8u | 16u)))
                                            {
                                                const __m256 mInit(_mm256_castsi256_ps(
                                                    _mm256_cmpgt_epi32(_mm256_and_si256(fl32, _mm256_set1_epi32(8 | 16)), _mm256_setzero_si256())));
                                                vNRaw = _mm256_blendv_ps(vNRaw, _mm256_set1_ps(maxAllRaw), mInit);
                                            }

                                            const __m256 nPerp(_mm256_mul_ps(vNRaw,
                                                _mm256_add_ps(_mm256_mul_ps(maxAbs, _mm256_set1_ps(ctx.tanConeAngle)), _mm256_set1_ps(ctx.conePadTerm))));
                                            const __m256 perpTerm(_mm256_mul_ps(_mm256_mul_ps(nPerp, nPerp), _mm256_set1_ps(1.0005f)));
                                            const __m256 sumSq(_mm256_add_ps(_mm256_mul_ps(maxAbs, maxAbs), perpTerm));
                                            const __m256 allowedSq(_mm256_add_ps(_mm256_mul_ps(sumSq, _mm256_set1_ps(1.004f)), _mm256_set1_ps(0.6f)));

                                            coneM &= static_cast<uint32_t>(_mm256_movemask_ps(_mm256_and_ps(inProj, _mm256_cmp_ps(dSq, allowedSq, _CMP_LE_OQ))));
                                        }
                                    }
                                    survMask = (survMask & bypassM) | coneM;
                                }

                                while (survMask != 0u)
                                {
                                    const int lane(__builtin_ctz(survMask));
                                    survMask &= (survMask - 1u);
                                    const int32_t ch(nd8.childIdx[lane]);
                                    if (ch < 0)
                                    {
                                        leafBuf[nLeafBlk++] = ~ch;
                                        if (512 == nLeafBlk)
                                            flushLeafBlocks();
                                    }
                                    else
                                    {
                                        bvhStack[bvhSp++] = ch;
                                    }
                                }
                            }

                            if (nLeafBlk > 0)
                                flushLeafBlocks();
                        }
                    }
                }
            }

            if (isSeedSearchLayer)
            {
                const size_t nCands(nearbyClusterIds.size());
                if (0u == nCands)
                    continue;

                if (2u == nCands)
                {
                    if (compareClusterIds(nearbyClusterIds[1], nearbyClusterIds[0]))
                        std::swap(nearbyClusterIds[0], nearbyClusterIds[1]);
                }
                else if (3u == nCands)
                {
                    if (compareClusterIds(nearbyClusterIds[1], nearbyClusterIds[0]))
                        std::swap(nearbyClusterIds[0], nearbyClusterIds[1]);
                    if (compareClusterIds(nearbyClusterIds[2], nearbyClusterIds[1]))
                    {
                        std::swap(nearbyClusterIds[1], nearbyClusterIds[2]);
                        if (compareClusterIds(nearbyClusterIds[1], nearbyClusterIds[0]))
                            std::swap(nearbyClusterIds[0], nearbyClusterIds[1]);
                    }
                }
                else if (nCands >= 4u)
                {
                    std::sort(nearbyClusterIds.begin(), nearbyClusterIds.end(), compareClusterIds);
                }

                for (size_t ci = 0; ci < nCands; ++ci)
                {
                    const uint32_t cid(nearbyClusterIds[ci]);
                    const ClusterState &st(clusterStates[cid]);
                    float genericDistance(std::numeric_limits<float>::max());
                    const float clusterEnergy((skArr[cid].nCaloHits > 0u) ? skArr[cid].sortEnergy : 0.f);

                    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_UNCHANGED, !=,
                        this->GetGenericDistanceToHit(st, ctx, searchLayer, smallestGenericDistance, genericDistance));

                    if ((genericDistance < smallestGenericDistance) ||
                        ((genericDistance == smallestGenericDistance) && (clusterEnergy > bestClusterEnergy)))
                    {
                        bestClusterId = static_cast<int32_t>(cid);
                        bestClusterEnergy = clusterEnergy;
                        smallestGenericDistance = genericDistance;
                    }
                }
            }
            else
            {
                const size_t nCands(nearbyCandRefs.size());
                if (0u == nCands)
                    continue;

                if (2u == nCands)
                {
                    if (compareCandRefs(nearbyCandRefs[1], nearbyCandRefs[0]))
                        std::swap(nearbyCandRefs[0], nearbyCandRefs[1]);
                }
                else if (3u == nCands)
                {
                    if (compareCandRefs(nearbyCandRefs[1], nearbyCandRefs[0]))
                        std::swap(nearbyCandRefs[0], nearbyCandRefs[1]);
                    if (compareCandRefs(nearbyCandRefs[2], nearbyCandRefs[1]))
                    {
                        std::swap(nearbyCandRefs[1], nearbyCandRefs[2]);
                        if (compareCandRefs(nearbyCandRefs[1], nearbyCandRefs[0]))
                            std::swap(nearbyCandRefs[0], nearbyCandRefs[1]);
                    }
                }
                else if (nCands >= 4u)
                {
                    std::sort(nearbyCandRefs.begin(), nearbyCandRefs.end(), compareCandRefs);
                }

                const SpanLeafBlock8 *const blkArr(layerSpanIndices[searchLayer - minPseudoLayer].blocks.data());
                const CandRef *const refArr(nearbyCandRefs.data());

                for (size_t ci = 0; ci < nCands; ++ci)
                {
                    const uint32_t cid(refArr[ci].cid);
                    const int32_t loc(refArr[ci].packedLoc);
                    float genericDistance(std::numeric_limits<float>::max());
                    const float clusterEnergy(skArr[cid].sortEnergy);

                    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_UNCHANGED, !=,
                        this->GetGenericDistanceFromSpanBlock(blkArr[loc >> 3], loc & 7, cid, ctx,
                            smallestGenericDistance, genericDistance));

                    if ((genericDistance < smallestGenericDistance) ||
                        ((genericDistance == smallestGenericDistance) && (clusterEnergy > bestClusterEnergy)))
                    {
                        bestClusterId = static_cast<int32_t>(cid);
                        bestClusterEnergy = clusterEnergy;
                        smallestGenericDistance = genericDistance;
                    }
                }
            }

            if ((0u == m_clusterFormationStrategy) && (bestClusterId >= 0))
            {
                selHitClusterId[selId] = bestClusterId;
                this->RecordHitForCluster(static_cast<uint32_t>(bestClusterId), selId, ctx);
                break;
            }
        }

        if ((1u == m_clusterFormationStrategy) && (bestClusterId >= 0))
        {
            selHitClusterId[selId] = bestClusterId;
            this->RecordHitForCluster(static_cast<uint32_t>(bestClusterId), selId, ctx);
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::FindHitsInSameLayer(const unsigned int pseudoLayer, const uint32_t *const layerSelIds,
    const uint32_t nLayerHits, uint32_t &curStamp)
{
    if (0u == nLayerHits)
        return STATUS_CODE_SUCCESS;

    int32_t *const selHitClusterId(m_workspace.selHitClusterId.data());
    unsigned int nUnclustered(0u);
    for (unsigned int i = 0; i < nLayerHits; ++i)
    {
        if (selHitClusterId[layerSelIds[i]] < 0)
            ++nUnclustered;
    }

    if (0u == nUnclustered)
        return STATUS_CODE_SUCCESS;

    const HitEvalContext *const ctxArr(m_workspace.hitContexts.data());
    int32_t *const selHitLocalIdx(m_workspace.selHitLocalIdx.data());
    ClusterStatePool &clusterStates(m_workspace.clusterStates);
    std::vector<ClusterSortKey> &sortKeys(m_workspace.clusterSortKeys);
    std::vector<uint32_t> &seenStamp(m_workspace.seenStamp);
    std::vector<TrackKDNode3D> &foundTracks(m_workspace.foundTracks);
    std::vector<uint32_t> &trackCachePool(m_workspace.trackCachePool);
    std::vector<uint32_t> &hitCachePool(m_workspace.hitCachePool);
    std::vector<uint32_t> &nearbyClusterIds(m_workspace.nearbyClusterIds);
    std::vector<uint32_t> &pushBuf(m_workspace.pushBuf);

    const float maxTrackSeedSeparation(std::sqrt(m_maxTrackSeedSeparation2));
    const bool needTrackSearch(!m_tracksKdTree.empty() &&
        ((0u == pseudoLayer) || (pseudoLayer < m_firstLayer) || (m_shouldUseTrackSeed && (pseudoLayer <= m_trackSeedCutOffLayer))));

    std::vector<float> &lx(m_workspace.layerPosX);
    std::vector<float> &ly(m_workspace.layerPosY);
    std::vector<float> &lz(m_workspace.layerPosZ);
    lx.resize(nLayerHits);
    ly.resize(nLayerHits);
    lz.resize(nLayerHits);

    std::vector<uint8_t> &available(m_workspace.available);
    std::vector<uint8_t> &inWorklist(m_workspace.inWorklist);
    std::vector<uint32_t> &workRing(m_workspace.workRing);
    available.assign(nLayerHits, 0u);
    inWorklist.assign(nLayerHits, 0u);

    uint32_t ringCap(16u);
    while (ringCap <= nLayerHits)
        ringCap <<= 1u;
    if (workRing.size() < ringCap)
        workRing.resize(ringCap);
    const uint32_t ringMask(ringCap - 1u);
    uint32_t ringHead(0u), ringTail(0u);

    float lMinX(0.f), lMaxX(0.f), lMinY(0.f), lMaxY(0.f), lMinZ(0.f), lMaxZ(0.f);
    float maxUnclusteredDCut(0.f);

    for (unsigned int i = 0; i < nLayerHits; ++i)
    {
        const uint32_t selId(layerSelIds[i]);
        const HitEvalContext &ic(ctxArr[selId]);
        const float px(ic.hitPosition.GetX());
        const float py(ic.hitPosition.GetY());
        const float pz(ic.hitPosition.GetZ());
        lx[i] = px;
        ly[i] = py;
        lz[i] = pz;

        if (0u == i)
        {
            lMinX = px; lMaxX = px;
            lMinY = py; lMaxY = py;
            lMinZ = pz; lMaxZ = pz;
        }
        else
        {
            if (px < lMinX) lMinX = px;
            if (px > lMaxX) lMaxX = px;
            if (py < lMinY) lMinY = py;
            if (py > lMaxY) lMaxY = py;
            if (pz < lMinZ) lMinZ = pz;
            if (pz > lMaxZ) lMaxZ = pz;
        }

        selHitLocalIdx[selId] = static_cast<int32_t>(i);
        if (selHitClusterId[selId] < 0)
        {
            available[i] = 1u;
            inWorklist[i] = 1u;
            workRing[ringTail] = i;
            ringTail = (ringTail + 1u) & ringMask;
            if (ic.sameLayerDCut > maxUnclusteredDCut)
                maxUnclusteredDCut = ic.sameLayerDCut;
        }
    }

    const bool useSpatialGrid((nLayerHits > 32u) && (maxUnclusteredDCut > 1e-4f));
    float invCell(0.f);
    uint32_t curGridStamp(0u);
    int32_t *const gridHead(m_workspace.gridHead.data());
    uint32_t *const gridBucketStamp(m_workspace.gridBucketStamp.data());
    std::vector<int32_t> &gridNext(m_workspace.gridNext);

    if (useSpatialGrid)
    {
        const float maxSpan(std::max(lMaxX - lMinX, std::max(lMaxY - lMinY, lMaxZ - lMinZ)));
        const float cellSize(std::max(maxUnclusteredDCut * 1.0625f + 1e-2f, std::max(1.f, maxSpan * 1e-4f)));
        invCell = 1.f / cellSize;

        if (gridNext.size() < nLayerHits)
            gridNext.resize(nLayerHits);

        if (++m_workspace.gridStamp == 0u)
        {
            m_workspace.gridBucketStamp.fill(0u);
            m_workspace.gridStamp = 1u;
        }
        curGridStamp = m_workspace.gridStamp;

        const float *const pxArr(lx.data());
        const float *const pyArr(ly.data());
        const float *const pzArr(lz.data());
        int32_t *const nextArr(gridNext.data());

        for (int i = static_cast<int>(nLayerHits) - 1; i >= 0; --i)
        {
            const uint32_t ux(static_cast<uint32_t>(static_cast<int32_t>(std::floor((pxArr[i] - lMinX) * invCell)) + 8));
            const uint32_t uy(static_cast<uint32_t>(static_cast<int32_t>(std::floor((pyArr[i] - lMinY) * invCell)) + 8));
            const uint32_t uz(static_cast<uint32_t>(static_cast<int32_t>(std::floor((pzArr[i] - lMinZ) * invCell)) + 8));
            const uint32_t b((ux + uy * 67u + uz * 4493u) & static_cast<uint32_t>(ScratchWorkspace::SAME_LAYER_HASH_MASK));

            if (gridBucketStamp[b] != curGridStamp)
            {
                gridBucketStamp[b] = curGridStamp;
                nextArr[i] = -1;
                gridHead[b] = i;
            }
            else
            {
                nextArr[i] = gridHead[b];
                gridHead[b] = i;
            }
        }
    }

    CacheSlice zeroSlice;
    zeroSlice.offset = 0u;
    zeroSlice.length = 0u;

    std::vector<uint8_t> &tracksCached(m_workspace.tracksCached);
    std::vector<uint8_t> &hitsCached(m_workspace.hitsCached);
    std::vector<CacheSlice> &trackSlices(m_workspace.trackSlices);
    std::vector<CacheSlice> &hitSlices(m_workspace.hitSlices);

    if (needTrackSearch)
    {
        tracksCached.assign(nLayerHits, 0u);
        if (trackSlices.size() < nLayerHits)
            trackSlices.resize(nLayerHits, zeroSlice);
        trackCachePool.clear();
    }
    hitsCached.assign(nLayerHits, 0u);
    if (hitSlices.size() < nLayerHits)
        hitSlices.resize(nLayerHits, zeroSlice);
    hitCachePool.clear();

    auto compareClusterIds = [&](const uint32_t lhs, const uint32_t rhs) -> bool
    {
        if (lhs == rhs)
            return false;
        const ClusterSortKey kl(sortKeys[lhs]);
        const ClusterSortKey kr(sortKeys[rhs]);
        if (kl.nCaloHits != kr.nCaloHits)
            return (kl.nCaloHits > kr.nCaloHits);
        if (std::fabs(kl.sortEnergy - kr.sortEnergy) > std::numeric_limits<float>::epsilon())
            return (kl.sortEnergy > kr.sortEnergy);
        if (kl.nCaloHits > 0u)
            return (*(clusterStates[lhs].pFirstHit) < *(clusterStates[rhs].pFirstHit));
        throw StatusCodeException(STATUS_CODE_NOT_FOUND);
    };

    auto enqueueNeighborsExactOrder = [&](const CacheSlice hs)
    {
        pushBuf.clear();
        for (uint32_t k = 0; k < hs.length; ++k)
        {
            const int32_t nbLocal(selHitLocalIdx[hitCachePool[hs.offset + k]]);
            if ((nbLocal >= 0) && (0u != available[nbLocal]) && (0u == inWorklist[nbLocal]))
            {
                inWorklist[nbLocal] = 1u;
                pushBuf.push_back(static_cast<uint32_t>(nbLocal));
            }
        }

        const size_t nPush(pushBuf.size());
        if (0u == nPush)
            return;

        if (nPush >= 2u)
        {
            this->BuildExact4DKDRanks();
            const int32_t *const kdRankArr(m_workspace.kdRank.data());

            if (nPush <= 16u)
            {
                for (size_t a = 1u; a < nPush; ++a)
                {
                    const uint32_t key(pushBuf[a]);
                    const int32_t keyRank(kdRankArr[layerSelIds[key]]);
                    size_t b(a);
                    while ((b > 0u) && (kdRankArr[layerSelIds[pushBuf[b - 1u]]] < keyRank))
                    {
                        pushBuf[b] = pushBuf[b - 1u];
                        --b;
                    }
                    pushBuf[b] = key;
                }
            }
            else
            {
                std::sort(pushBuf.begin(), pushBuf.end(),
                    [kdRankArr, layerSelIds](const uint32_t a, const uint32_t b) -> bool
                    {
                        return (kdRankArr[layerSelIds[a]] > kdRankArr[layerSelIds[b]]);
                    });
            }
        }

        for (size_t a = 0u; a < nPush; ++a)
        {
            workRing[ringTail] = pushBuf[a];
            ringTail = (ringTail + 1u) & ringMask;
        }
    };

    const float *const pxArr(lx.data());
    const float *const pyArr(ly.data());
    const float *const pzArr(lz.data());
    const int32_t *const nextArr(gridNext.data());

    unsigned int seedCursor(0u);

    while (true)
    {
        while (ringHead != ringTail)
        {
            const unsigned int hitIndex(workRing[ringHead]);
            ringHead = (ringHead + 1u) & ringMask;
            inWorklist[hitIndex] = 0u;

            if (0u == available[hitIndex])
                continue;

            const uint32_t selId(layerSelIds[hitIndex]);
            const HitEvalContext &ctx(ctxArr[selId]);
            const float hitSearchWidth(ctx.sameLayerDCut);

            if (seenStamp.size() < clusterStates.size())
                seenStamp.resize(clusterStates.size(), 0u);
            if (++curStamp == 0u)
            {
                std::fill(seenStamp.begin(), seenStamp.end(), 0u);
                curStamp = 1u;
            }
            nearbyClusterIds.clear();

            if (needTrackSearch)
            {
                if (0u != tracksCached[hitIndex])
                {
                    const CacheSlice ts(trackSlices[hitIndex]);
                    for (uint32_t k = 0; k < ts.length; ++k)
                    {
                        const uint32_t cid(trackCachePool[ts.offset + k]);
                        if (seenStamp[cid] != curStamp)
                        {
                            seenStamp[cid] = curStamp;
                            nearbyClusterIds.push_back(cid);
                        }
                    }
                }
                else
                {
                    tracksCached[hitIndex] = 1u;
                    const uint32_t startOff(static_cast<uint32_t>(trackCachePool.size()));
                    const KDTreeCube searchRegionTks(build_3d_kd_search_region(ctx.hitPosition, maxTrackSeedSeparation,
                        maxTrackSeedSeparation, maxTrackSeedSeparation));
                    foundTracks.clear();
                    m_tracksKdTree.search(searchRegionTks, foundTracks);
                    for (int k = static_cast<int>(foundTracks.size()) - 1; k >= 0; --k)
                    {
                        const int32_t cid(foundTracks[k].data);
                        if (cid >= 0)
                        {
                            const uint32_t ucid(static_cast<uint32_t>(cid));
                            trackCachePool.push_back(ucid);
                            if (seenStamp[ucid] != curStamp)
                            {
                                seenStamp[ucid] = curStamp;
                                nearbyClusterIds.push_back(ucid);
                            }
                        }
                    }
                    CacheSlice ts;
                    ts.offset = startOff;
                    ts.length = static_cast<uint32_t>(trackCachePool.size()) - startOff;
                    trackSlices[hitIndex] = ts;
                }
            }

            if (0u != hitsCached[hitIndex])
            {
                const CacheSlice hs(hitSlices[hitIndex]);
                for (uint32_t k = 0; k < hs.length; ++k)
                {
                    const uint32_t nbSelId(hitCachePool[hs.offset + k]);
                    const int32_t cid(selHitClusterId[nbSelId]);
                    if ((cid >= 0) && (seenStamp[cid] != curStamp))
                    {
                        seenStamp[cid] = curStamp;
                        nearbyClusterIds.push_back(static_cast<uint32_t>(cid));
                    }
                }
            }
            else
            {
                hitsCached[hitIndex] = 1u;
                const uint32_t startOff(static_cast<uint32_t>(hitCachePool.size()));
                const float qx(pxArr[hitIndex]), qy(pyArr[hitIndex]), qz(pzArr[hitIndex]);
                const std::pair<float, float> xSide(minmax(qx + hitSearchWidth, qx - hitSearchWidth));
                const std::pair<float, float> ySide(minmax(qy + hitSearchWidth, qy - hitSearchWidth));
                const std::pair<float, float> zSide(minmax(qz + hitSearchWidth, qz - hitSearchWidth));

                if (!useSpatialGrid)
                {
                    for (unsigned int j = 0; j < nLayerHits; ++j)
                    {
                        const float px(pxArr[j]), py(pyArr[j]), pz(pzArr[j]);
                        if ((px >= xSide.first) && (px <= xSide.second) &&
                            (py >= ySide.first) && (py <= ySide.second) &&
                            (pz >= zSide.first) && (pz <= zSide.second))
                        {
                            const uint32_t nbSelId(layerSelIds[j]);
                            hitCachePool.push_back(nbSelId);
                            const int32_t cid(selHitClusterId[nbSelId]);
                            if ((cid >= 0) && (seenStamp[cid] != curStamp))
                            {
                                seenStamp[cid] = curStamp;
                                nearbyClusterIds.push_back(static_cast<uint32_t>(cid));
                            }
                        }
                    }
                }
                else if ((xSide.second >= lMinX) && (xSide.first <= lMaxX) &&
                         (ySide.second >= lMinY) && (ySide.first <= lMaxY) &&
                         (zSide.second >= lMinZ) && (zSide.first <= lMaxZ))
                {
                    const float qxLo(std::max(lMinX, xSide.first)), qxHi(std::min(lMaxX, xSide.second));
                    const float qyLo(std::max(lMinY, ySide.first)), qyHi(std::min(lMaxY, ySide.second));
                    const float qzLo(std::max(lMinZ, zSide.first)), qzHi(std::min(lMaxZ, zSide.second));

                    const int32_t ixLo(std::max(0, static_cast<int32_t>(std::floor((qxLo - lMinX) * invCell - 1e-4f)) + 8));
                    const int32_t ixHi(static_cast<int32_t>(std::floor((qxHi - lMinX) * invCell + 1e-4f)) + 8);
                    const int32_t iyLo(std::max(0, static_cast<int32_t>(std::floor((qyLo - lMinY) * invCell - 1e-4f)) + 8));
                    const int32_t iyHi(static_cast<int32_t>(std::floor((qyHi - lMinY) * invCell + 1e-4f)) + 8);
                    const int32_t izLo(std::max(0, static_cast<int32_t>(std::floor((qzLo - lMinZ) * invCell - 1e-4f)) + 8));
                    const int32_t izHi(static_cast<int32_t>(std::floor((qzHi - lMinZ) * invCell + 1e-4f)) + 8);

                    for (int32_t iz = izLo; iz <= izHi; ++iz)
                    {
                        const uint32_t zBase(static_cast<uint32_t>(iz) * 4493u);
                        for (int32_t iy = iyLo; iy <= iyHi; ++iy)
                        {
                            const uint32_t yzBase(zBase + static_cast<uint32_t>(iy) * 67u);
                            for (int32_t ix = ixLo; ix <= ixHi; ++ix)
                            {
                                const uint32_t b((yzBase + static_cast<uint32_t>(ix)) &
                                    static_cast<uint32_t>(ScratchWorkspace::SAME_LAYER_HASH_MASK));
                                if (gridBucketStamp[b] != curGridStamp)
                                    continue;

                                for (int32_t j = gridHead[b]; j >= 0; j = nextArr[j])
                                {
                                    const float px(pxArr[j]), py(pyArr[j]), pz(pzArr[j]);
                                    if ((px >= xSide.first) && (px <= xSide.second) &&
                                        (py >= ySide.first) && (py <= ySide.second) &&
                                        (pz >= zSide.first) && (pz <= zSide.second))
                                    {
                                        const uint32_t nbSelId(layerSelIds[static_cast<size_t>(j)]);
                                        hitCachePool.push_back(nbSelId);
                                        const int32_t cid(selHitClusterId[nbSelId]);
                                        if ((cid >= 0) && (seenStamp[cid] != curStamp))
                                        {
                                            seenStamp[cid] = curStamp;
                                            nearbyClusterIds.push_back(static_cast<uint32_t>(cid));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                CacheSlice hs;
                hs.offset = startOff;
                hs.length = static_cast<uint32_t>(hitCachePool.size()) - startOff;
                hitSlices[hitIndex] = hs;
            }

            const size_t nCands(nearbyClusterIds.size());
            if (2u == nCands)
            {
                if (compareClusterIds(nearbyClusterIds[1], nearbyClusterIds[0]))
                    std::swap(nearbyClusterIds[0], nearbyClusterIds[1]);
            }
            else if (3u == nCands)
            {
                if (compareClusterIds(nearbyClusterIds[1], nearbyClusterIds[0]))
                    std::swap(nearbyClusterIds[0], nearbyClusterIds[1]);
                if (compareClusterIds(nearbyClusterIds[2], nearbyClusterIds[1]))
                {
                    std::swap(nearbyClusterIds[1], nearbyClusterIds[2]);
                    if (compareClusterIds(nearbyClusterIds[1], nearbyClusterIds[0]))
                        std::swap(nearbyClusterIds[0], nearbyClusterIds[1]);
                }
            }
            else if (nCands >= 4u)
            {
                std::sort(nearbyClusterIds.begin(), nearbyClusterIds.end(), compareClusterIds);
            }

            int32_t bestClusterId(-1);
            float bestClusterEnergy(0.f);
            float smallestGenericDistance(m_genericDistanceCut);

            for (size_t ci = 0; ci < nCands; ++ci)
            {
                const uint32_t cid(nearbyClusterIds[ci]);
                const ClusterState &st(clusterStates[cid]);
                float genericDistance(std::numeric_limits<float>::max());
                const float clusterEnergy((sortKeys[cid].nCaloHits > 0u) ? sortKeys[cid].sortEnergy : 0.f);

                const StatusCode gdSc(this->GetGenericDistanceToHit(st, ctx, pseudoLayer, smallestGenericDistance, genericDistance));
                if ((STATUS_CODE_SUCCESS != gdSc) && (STATUS_CODE_UNCHANGED != gdSc))
                {
                    for (unsigned int i = 0; i < nLayerHits; ++i)
                        selHitLocalIdx[layerSelIds[i]] = -1;
                    return gdSc;
                }

                if ((genericDistance < smallestGenericDistance) ||
                    ((genericDistance == smallestGenericDistance) && (clusterEnergy > bestClusterEnergy)))
                {
                    bestClusterId = static_cast<int32_t>(cid);
                    bestClusterEnergy = clusterEnergy;
                    smallestGenericDistance = genericDistance;
                }
            }

            if (bestClusterId >= 0)
            {
                selHitClusterId[selId] = bestClusterId;
                this->RecordHitForCluster(static_cast<uint32_t>(bestClusterId), selId, ctx);
                available[hitIndex] = 0u;
                enqueueNeighborsExactOrder(hitSlices[hitIndex]);
            }
        }

        while ((seedCursor < nLayerHits) && (0u == available[seedCursor]))
            ++seedCursor;

        if (seedCursor >= nLayerHits)
            break;

        available[seedCursor] = 0u;
        const uint32_t seedSelId(layerSelIds[seedCursor]);
        const HitEvalContext &seedCtx(ctxArr[seedSelId]);

        const uint32_t newClusterId(static_cast<uint32_t>(clusterStates.size()));
        (void) clusterStates.alloc();
        sortKeys.push_back(ClusterSortKey{ 0u, 0.f });
        this->RecordHitForCluster(newClusterId, seedSelId, seedCtx);
        selHitClusterId[seedSelId] = static_cast<int32_t>(newClusterId);

        if (0u != hitsCached[seedCursor])
            enqueueNeighborsExactOrder(hitSlices[seedCursor]);
    }

    for (unsigned int i = 0; i < nLayerHits; ++i)
        selHitLocalIdx[layerSelIds[i]] = -1;

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetGenericDistanceFromSpanBlock(const SpanLeafBlock8 &blk, const int lane, const uint32_t cid,
    const HitEvalContext &ctx, const float cutoff, float &genericDistance) const
{
    const float u1x(blk.u1x[lane]), u1y(blk.u1y[lane]), u1z(blk.u1z[lane]);
    if (FailsCosOpeningAngleCutXYZ(ctx.expectedDirection, u1x, u1y, u1z, m_minHitClusterCosAngle))
        return STATUS_CODE_UNCHANGED;

    float initialDirectionDistance(std::numeric_limits<float>::max());
    float currentDirectionDistance(std::numeric_limits<float>::max());
    float trackSeedDistance(std::numeric_limits<float>::max());

    const uint16_t fl(blk.flags[lane]);
    if (0u == (fl & 1u))
    {
        const uint32_t nPos(blk.spanCount[lane]);
        const uint32_t off(blk.spanOffset[lane]);
        const float minX(blk.minX[lane]), minY(blk.minY[lane]), minZ(blk.minZ[lane]);
        const float maxX(blk.maxX[lane]), maxY(blk.maxY[lane]), maxZ(blk.maxZ[lane]);

        if (0u == (fl & 2u))
        {
            const bool followInit(0u != (fl & 8u));
            const float initMaxRaw(followInit ? (cutoff * 5.001f + 1e-3f) : (cutoff * 1.0001f + 1e-4f));
            const StatusCode initialStatusCode(this->GetConeApproachDistanceFromRawSpan(ctx, cid, nPos, off,
                minX, minY, minZ, maxX, maxY, maxZ, u1x, u1y, u1z, initMaxRaw, initialDirectionDistance));

            if (STATUS_CODE_SUCCESS == initialStatusCode)
            {
                if (followInit)
                    initialDirectionDistance /= 5.;
            }
            else if (STATUS_CODE_UNCHANGED != initialStatusCode)
            {
                return initialStatusCode;
            }
        }
        else
        {
            const float u2x(blk.u2x[lane]), u2y(blk.u2y[lane]), u2z(blk.u2z[lane]);
            const bool mipTrackScale(0u != (fl & 4u));
            const bool followInit(0u != (fl & 16u));

            if (mipTrackScale && !followInit)
            {
                const float curMaxRaw(std::min(m_genericDistanceCut, cutoff * 5.001f) * 1.0001f + 1e-4f);
                const StatusCode currentStatusCode(this->GetConeApproachDistanceFromRawSpan(ctx, cid, nPos, off,
                    minX, minY, minZ, maxX, maxY, maxZ, u1x, u1y, u1z, curMaxRaw, currentDirectionDistance));

                if (STATUS_CODE_SUCCESS == currentStatusCode)
                {
                    if (currentDirectionDistance < m_genericDistanceCut)
                        currentDirectionDistance /= 5.;
                }
                else if (STATUS_CODE_UNCHANGED != currentStatusCode)
                {
                    return currentStatusCode;
                }

                const float target(std::min(cutoff, currentDirectionDistance));
                const StatusCode initialStatusCode(this->GetConeApproachDistanceFromRawSpan(ctx, cid, nPos, off,
                    minX, minY, minZ, maxX, maxY, maxZ, u2x, u2y, u2z, target * 1.0001f + 1e-4f, initialDirectionDistance));

                if ((STATUS_CODE_SUCCESS != initialStatusCode) && (STATUS_CODE_UNCHANGED != initialStatusCode))
                    return initialStatusCode;
            }
            else
            {
                const float initMaxRaw(followInit ? (cutoff * 5.001f + 1e-3f) : (cutoff * 1.0001f + 1e-4f));
                const StatusCode initialStatusCode(this->GetConeApproachDistanceFromRawSpan(ctx, cid, nPos, off,
                    minX, minY, minZ, maxX, maxY, maxZ, u2x, u2y, u2z, initMaxRaw, initialDirectionDistance));

                if (STATUS_CODE_SUCCESS == initialStatusCode)
                {
                    if (followInit)
                        initialDirectionDistance /= 5.;
                }
                else if (STATUS_CODE_UNCHANGED != initialStatusCode)
                {
                    return initialStatusCode;
                }

                const float target(std::min(cutoff, initialDirectionDistance));
                const bool isTk(0u != (fl & 128u));
                const float curMaxRaw((isTk ? std::min(m_genericDistanceCut, target * 5.001f) : target) * 1.0001f + 1e-4f);
                const StatusCode currentStatusCode(this->GetConeApproachDistanceFromRawSpan(ctx, cid, nPos, off,
                    minX, minY, minZ, maxX, maxY, maxZ, u1x, u1y, u1z, curMaxRaw, currentDirectionDistance));

                if (STATUS_CODE_SUCCESS == currentStatusCode)
                {
                    if (mipTrackScale && (currentDirectionDistance < m_genericDistanceCut))
                        currentDirectionDistance /= 5.;
                }
                else if (STATUS_CODE_UNCHANGED != currentStatusCode)
                {
                    return currentStatusCode;
                }
            }
        }
    }

    if (0u != (fl & 64u))
    {
        const StatusCode trackStatusCode(this->GetDistanceToTrackSeed(m_workspace.clusterStates[cid],
            ctx.hitPosition, ctx.isFine, ctx.cellLengthScale, trackSeedDistance));

        if (STATUS_CODE_SUCCESS == trackStatusCode)
        {
            if (trackSeedDistance < m_genericDistanceCut)
                trackSeedDistance /= 5.;
        }
        else if (STATUS_CODE_UNCHANGED != trackStatusCode)
        {
            return trackStatusCode;
        }
    }

    const float smallestDistance(std::min(trackSeedDistance, std::min(initialDirectionDistance, currentDirectionDistance)));
    if (smallestDistance < genericDistance)
    {
        genericDistance = smallestDistance;

        if (std::numeric_limits<float>::max() != genericDistance)
            return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_UNCHANGED;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetGenericDistanceToHit(const ClusterState &state, const HitEvalContext &ctx,
    const unsigned int searchLayer, const float cutoff, float &genericDistance) const
{
    if (((0u == searchLayer) || (searchLayer < m_firstLayer)) && state.isTrackSeeded)
    {
        if (FailsCosOpeningAngleCut(ctx.expectedDirection, state.trackDirection, m_minHitTrackCosAngle))
            return STATUS_CODE_UNCHANGED;

        return this->GetConeApproachDistanceToHit(ctx, state.trackSeedPos, state.trackDirection,
            cutoff * 1.0001f + 1e-4f, genericDistance);
    }

    const LayerSpan *const pSpan(state.FindLayerSpan(searchLayer));
    if (nullptr == pSpan)
        return STATUS_CODE_UNCHANGED;

    const bool fitOk(state.fitResult.IsFitSuccessful());
    const CartesianVector &initialDir(state.GetInitialDirection());
    const CartesianVector &clusterDirection(fitOk ? state.fitResult.GetDirection() : initialDir);

    if (FailsCosOpeningAngleCut(ctx.expectedDirection, clusterDirection, m_minHitClusterCosAngle))
        return STATUS_CODE_UNCHANGED;

    float initialDirectionDistance(std::numeric_limits<float>::max());
    float currentDirectionDistance(std::numeric_limits<float>::max());
    float trackSeedDistance(std::numeric_limits<float>::max());

    const bool useTrackSeed(m_shouldUseTrackSeed && state.isTrackSeeded);
    const bool followInitialDirection(m_shouldFollowInitialDirection && state.isTrackSeeded && (searchLayer > m_trackSeedCutOffLayer));

    if (!useTrackSeed || (searchLayer > m_trackSeedCutOffLayer))
    {
        if (searchLayer == ctx.pseudoLayer)
        {
            return this->GetDistanceToHitInSameLayer(ctx, state, *pSpan, cutoff, genericDistance);
        }

        if (!fitOk)
        {
            const float initMaxRaw(followInitialDirection ? (cutoff * 5.001f + 1e-3f) : (cutoff * 1.0001f + 1e-4f));
            const StatusCode initialStatusCode(this->GetConeApproachDistanceToHit(ctx, state, *pSpan,
                initialDir, initMaxRaw, initialDirectionDistance));

            if (STATUS_CODE_SUCCESS == initialStatusCode)
            {
                if (followInitialDirection)
                    initialDirectionDistance /= 5.;
            }
            else if (STATUS_CODE_UNCHANGED != initialStatusCode)
            {
                return initialStatusCode;
            }
        }
        else
        {
            const CartesianVector &fitDir(state.fitResult.GetDirection());
            const bool mipTrackScale(state.isTrackSeeded && (state.fitResult.GetChi2() < m_mipTrackChi2Cut));

            if (mipTrackScale && !followInitialDirection)
            {
                const float curMaxRaw(std::min(m_genericDistanceCut, cutoff * 5.001f) * 1.0001f + 1e-4f);
                const StatusCode currentStatusCode(this->GetConeApproachDistanceToHit(ctx, state, *pSpan,
                    fitDir, curMaxRaw, currentDirectionDistance));

                if (STATUS_CODE_SUCCESS == currentStatusCode)
                {
                    if (currentDirectionDistance < m_genericDistanceCut)
                        currentDirectionDistance /= 5.;
                }
                else if (STATUS_CODE_UNCHANGED != currentStatusCode)
                {
                    return currentStatusCode;
                }

                const float target(std::min(cutoff, currentDirectionDistance));
                const StatusCode initialStatusCode(this->GetConeApproachDistanceToHit(ctx, state, *pSpan,
                    initialDir, target * 1.0001f + 1e-4f, initialDirectionDistance));

                if ((STATUS_CODE_SUCCESS != initialStatusCode) && (STATUS_CODE_UNCHANGED != initialStatusCode))
                    return initialStatusCode;
            }
            else
            {
                const float initMaxRaw(followInitialDirection ? (cutoff * 5.001f + 1e-3f) : (cutoff * 1.0001f + 1e-4f));
                const StatusCode initialStatusCode(this->GetConeApproachDistanceToHit(ctx, state, *pSpan,
                    initialDir, initMaxRaw, initialDirectionDistance));

                if (STATUS_CODE_SUCCESS == initialStatusCode)
                {
                    if (followInitialDirection)
                        initialDirectionDistance /= 5.;
                }
                else if (STATUS_CODE_UNCHANGED != initialStatusCode)
                {
                    return initialStatusCode;
                }

                const float target(std::min(cutoff, initialDirectionDistance));
                const float curMaxRaw((state.isTrackSeeded ? std::min(m_genericDistanceCut, target * 5.001f) : target) * 1.0001f + 1e-4f);
                const StatusCode currentStatusCode(this->GetConeApproachDistanceToHit(ctx, state, *pSpan,
                    fitDir, curMaxRaw, currentDirectionDistance));

                if (STATUS_CODE_SUCCESS == currentStatusCode)
                {
                    if (mipTrackScale && (currentDirectionDistance < m_genericDistanceCut))
                        currentDirectionDistance /= 5.;
                }
                else if (STATUS_CODE_UNCHANGED != currentStatusCode)
                {
                    return currentStatusCode;
                }
            }
        }
    }

    if (useTrackSeed && !followInitialDirection)
    {
        const StatusCode trackStatusCode(this->GetDistanceToTrackSeed(state, ctx, searchLayer, trackSeedDistance));

        if (STATUS_CODE_SUCCESS == trackStatusCode)
        {
            if (trackSeedDistance < m_genericDistanceCut)
                trackSeedDistance /= 5.;
        }
        else if (STATUS_CODE_UNCHANGED != trackStatusCode)
        {
            return trackStatusCode;
        }
    }

    const float smallestDistance(std::min(trackSeedDistance, std::min(initialDirectionDistance, currentDirectionDistance)));
    if (smallestDistance < genericDistance)
    {
        genericDistance = smallestDistance;

        if (std::numeric_limits<float>::max() != genericDistance)
            return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_UNCHANGED;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetDistanceToHitInSameLayer(const HitEvalContext &ctx, const ClusterState &state,
    const LayerSpan &span, const float cutoff, float &distance) const
{
    const float dCut(ctx.sameLayerDCut);

    if (dCut < std::numeric_limits<float>::epsilon())
        return STATUS_CODE_FAILURE;

    const uint32_t nPositions(span.count);
    const float rDCutSquared(ctx.invSameLayerCutSq);
    const float hx(ctx.hitPosition.GetX());
    const float hy(ctx.hitPosition.GetY());
    const float hz(ctx.hitPosition.GetZ());

    if (1u == nPositions)
    {
        const float dx(hx - span.minX), dy(hy - span.minY), dz(hz - span.minZ);
        const float hd2(((dx * dx + dy * dy) + dz * dz) * rDCutSquared);
        if (hd2 < std::numeric_limits<float>::max())
        {
            distance = std::sqrt(hd2);
            return STATUS_CODE_SUCCESS;
        }
        return STATUS_CODE_UNCHANGED;
    }

    if (nPositions >= 3u)
    {
        const float boxDistSq(ConeClusteringAlgorithm::PointToSpanBoxDistSq(hx, hy, hz, span));
        const float cutoffBound(cutoff * 1.0001f + 1e-4f);
        if ((boxDistSq * rDCutSquared) >= (cutoffBound * cutoffBound))
            return STATUS_CODE_UNCHANGED;
    }

    const uint32_t off(span.offset);
    const float *const lpX(state.hitPosX.data() + off);
    const float *const lpY(state.hitPosY.data() + off);
    const float *const lpZ(state.hitPosZ.data() + off);

    bool hitFound(false);
    float smallestDistanceSquared(std::numeric_limits<float>::max());

    uint32_t k(0u);
    if (nPositions >= 8u)
    {
        const __m256 vHx(_mm256_set1_ps(hx));
        const __m256 vHy(_mm256_set1_ps(hy));
        const __m256 vHz(_mm256_set1_ps(hz));
        const __m256 vInvCutSq(_mm256_set1_ps(rDCutSquared));
        __m256 vMinD2(_mm256_set1_ps(std::numeric_limits<float>::max()));

        for (; k + 8u <= nPositions; k += 8u)
        {
            const __m256 dx(_mm256_sub_ps(vHx, _mm256_loadu_ps(lpX + k)));
            const __m256 dy(_mm256_sub_ps(vHy, _mm256_loadu_ps(lpY + k)));
            const __m256 dz(_mm256_sub_ps(vHz, _mm256_loadu_ps(lpZ + k)));
            const __m256 sep2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz)));
            const __m256 hd2(_mm256_mul_ps(sep2, vInvCutSq));
            vMinD2 = _mm256_min_ps(vMinD2, hd2);
        }

        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vMinD2);
        for (int lane = 0; lane < 8; ++lane)
        {
            if (tmp[lane] < smallestDistanceSquared)
            {
                smallestDistanceSquared = tmp[lane];
                hitFound = true;
            }
        }
    }

    for (; k < nPositions; ++k)
    {
        const float dx(hx - lpX[k]), dy(hy - lpY[k]), dz(hz - lpZ[k]);
        const float separationSquared((dx * dx + dy * dy) + dz * dz);
        const float hitDistanceSquared(separationSquared * rDCutSquared);

        if (hitDistanceSquared < smallestDistanceSquared)
        {
            smallestDistanceSquared = hitDistanceSquared;
            hitFound = true;
        }
    }

    if (!hitFound)
        return STATUS_CODE_UNCHANGED;

    distance = std::sqrt(smallestDistanceSquared);
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetConeApproachDistanceFromRawSpan(const HitEvalContext &ctx, const uint32_t cid,
    const uint32_t nPositions, const uint32_t offset,
    const float minX, const float minY, const float minZ,
    const float maxX, const float maxY, const float maxZ,
    const float ux, const float uy, const float uz,
    const float maxRawDistance, float &distance) const
{
    const float hx(ctx.hitPosition.GetX());
    const float hy(ctx.hitPosition.GetY());
    const float hz(ctx.hitPosition.GetZ());
    const float finiteLimit(std::numeric_limits<float>::max() * 0.1f);

    if (1u == nPositions)
    {
        const float dx(hx - minX), dy(hy - minY), dz(hz - minZ);
        if ((dx * dx + dy * dy + dz * dz) > m_coneApproachMaxSeparation2)
            return STATUS_CODE_UNCHANGED;

        const float dAlong(ux * dx + uy * dy + uz * dz);
        if ((dAlong < m_maxClusterDirProjection) && (dAlong > m_minClusterDirProjection))
        {
            const float dCut((std::fabs(dAlong) * ctx.tanConeAngle) + ctx.conePadTerm);
            if (dCut < std::numeric_limits<float>::epsilon())
                return STATUS_CODE_FAILURE;

            const float cx(uy * dz - uz * dy), cy(uz * dx - ux * dz), cz(ux * dy - uy * dx);
            const float dPerp2(cx * cx + cy * cy + cz * cz);

            if (maxRawDistance < finiteLimit)
            {
                const float maxPerp(maxRawDistance * dCut);
                if (dPerp2 > (maxPerp * maxPerp * 1.0001f + 1e-6f))
                    return STATUS_CODE_UNCHANGED;
            }

            const float hitDistance(std::sqrt(dPerp2) / dCut);
            if (hitDistance < std::numeric_limits<float>::max())
            {
                distance = hitDistance;
                return STATUS_CODE_SUCCESS;
            }
        }
        return STATUS_CODE_UNCHANGED;
    }

    if ((nPositions >= 2u) && (ctx.conePadTerm >= 1e-4f) && (ctx.tanConeAngle >= 0.f))
    {
        const float boxDistSq(PointBoxDistSq6(hx, hy, hz, minX, minY, minZ, maxX, maxY, maxZ));

        if (boxDistSq > m_coneApproachMaxSeparation2)
            return STATUS_CODE_UNCHANGED;

        const float dxLo(hx - maxX), dxHi(hx - minX);
        const float dyLo(hy - maxY), dyHi(hy - minY);
        const float dzLo(hz - maxZ), dzHi(hz - minZ);

        const float dAlongLo((ux >= 0.f ? ux * dxLo : ux * dxHi) + (uy >= 0.f ? uy * dyLo : uy * dyHi) + (uz >= 0.f ? uz * dzLo : uz * dzHi));
        const float dAlongHi((ux >= 0.f ? ux * dxHi : ux * dxLo) + (uy >= 0.f ? uy * dyHi : uy * dyLo) + (uz >= 0.f ? uz * dzHi : uz * dzLo));

        if (((dAlongHi + 0.1f) <= m_minClusterDirProjection) || ((dAlongLo - 0.1f) >= m_maxClusterDirProjection))
            return STATUS_CODE_UNCHANGED;

        if (maxRawDistance < finiteLimit)
        {
            const float clampedLo(std::max(m_minClusterDirProjection, dAlongLo - 0.1f));
            const float clampedHi(std::min(m_maxClusterDirProjection, dAlongHi + 0.1f));
            const float maxAbsAlong(std::max(std::fabs(clampedLo), std::fabs(clampedHi)));
            const float spanMaxPerp(maxRawDistance * (maxAbsAlong * ctx.tanConeAngle + ctx.conePadTerm));
            const float spanMaxPerp2(spanMaxPerp * spanMaxPerp);
            if (boxDistSq > ((maxAbsAlong * maxAbsAlong + spanMaxPerp2 * 1.0002f) * 1.002f + 0.5f))
                return STATUS_CODE_UNCHANGED;

            const float cxLo((uy >= 0.f ? uy * dzLo : uy * dzHi) - (uz >= 0.f ? uz * dyHi : uz * dyLo));
            const float cxHi((uy >= 0.f ? uy * dzHi : uy * dzLo) - (uz >= 0.f ? uz * dyLo : uz * dyHi));
            const float cxAbs(std::max(0.f, std::max(cxLo, -cxHi) - 1e-2f));

            const float cyLo((uz >= 0.f ? uz * dxLo : uz * dxHi) - (ux >= 0.f ? ux * dzHi : ux * dzLo));
            const float cyHi((uz >= 0.f ? uz * dxHi : uz * dxLo) - (ux >= 0.f ? ux * dzLo : ux * dzHi));
            const float cyAbs(std::max(0.f, std::max(cyLo, -cyHi) - 1e-2f));

            const float czLo((ux >= 0.f ? ux * dyLo : ux * dyHi) - (uy >= 0.f ? uy * dxHi : uy * dxLo));
            const float czHi((ux >= 0.f ? ux * dyHi : ux * dyLo) - (uy >= 0.f ? uy * dxLo : uy * dxHi));
            const float czAbs(std::max(0.f, std::max(czLo, -czHi) - 1e-2f));

            if ((cxAbs * cxAbs + cyAbs * cyAbs + czAbs * czAbs) > (spanMaxPerp2 * 1.002f + 0.05f))
                return STATUS_CODE_UNCHANGED;
        }
    }

    const ClusterState &state(m_workspace.clusterStates[cid]);
    const float *const lpX(state.hitPosX.data() + offset);
    const float *const lpY(state.hitPosY.data() + offset);
    const float *const lpZ(state.hitPosZ.data() + offset);

    bool hitFound(false);
    float smallestDistance(std::numeric_limits<float>::max());
    float currentBound(maxRawDistance);

    uint32_t k(0u);
    if (nPositions >= 8u)
    {
        const __m256 vHx(_mm256_set1_ps(hx));
        const __m256 vHy(_mm256_set1_ps(hy));
        const __m256 vHz(_mm256_set1_ps(hz));
        const __m256 vUx(_mm256_set1_ps(ux));
        const __m256 vUy(_mm256_set1_ps(uy));
        const __m256 vUz(_mm256_set1_ps(uz));
        const __m256 vMaxSep2(_mm256_set1_ps(m_coneApproachMaxSeparation2));
        const __m256 vMaxProj(_mm256_set1_ps(m_maxClusterDirProjection));
        const __m256 vMinProj(_mm256_set1_ps(m_minClusterDirProjection));
        const __m256 vTan(_mm256_set1_ps(ctx.tanConeAngle));
        const __m256 vPad(_mm256_set1_ps(ctx.conePadTerm));
        const __m256 vSignBit(_mm256_set1_ps(-0.0f));
        const __m256 vEps(_mm256_set1_ps(std::numeric_limits<float>::epsilon()));
        const __m256 v10001(_mm256_set1_ps(1.0001f));
        const __m256 v1e6(_mm256_set1_ps(1e-6f));

        for (; k + 8u <= nPositions; k += 8u)
        {
            const __m256 dx(_mm256_sub_ps(vHx, _mm256_loadu_ps(lpX + k)));
            const __m256 dy(_mm256_sub_ps(vHy, _mm256_loadu_ps(lpY + k)));
            const __m256 dz(_mm256_sub_ps(vHz, _mm256_loadu_ps(lpZ + k)));

            const __m256 sep2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz)));
            const __m256 mSep(_mm256_cmp_ps(sep2, vMaxSep2, _CMP_LE_OQ));

            const __m256 dAlong(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vUx, dx), _mm256_mul_ps(vUy, dy)), _mm256_mul_ps(vUz, dz)));
            const __m256 mProj(_mm256_and_ps(
                _mm256_cmp_ps(dAlong, vMaxProj, _CMP_LT_OQ),
                _mm256_cmp_ps(dAlong, vMinProj, _CMP_GT_OQ)));

            __m256 mValid(_mm256_and_ps(mSep, mProj));
            if (0 == _mm256_movemask_ps(mValid))
                continue;

            const __m256 dCut(_mm256_add_ps(_mm256_mul_ps(_mm256_andnot_ps(vSignBit, dAlong), vTan), vPad));
            if (0 != _mm256_movemask_ps(_mm256_and_ps(mValid, _mm256_cmp_ps(dCut, vEps, _CMP_LT_OQ))))
                return STATUS_CODE_FAILURE;

            const __m256 cx(_mm256_sub_ps(_mm256_mul_ps(vUy, dz), _mm256_mul_ps(vUz, dy)));
            const __m256 cy(_mm256_sub_ps(_mm256_mul_ps(vUz, dx), _mm256_mul_ps(vUx, dz)));
            const __m256 cz(_mm256_sub_ps(_mm256_mul_ps(vUx, dy), _mm256_mul_ps(vUy, dx)));
            const __m256 dPerp2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(cx, cx), _mm256_mul_ps(cy, cy)), _mm256_mul_ps(cz, cz)));

            if (currentBound < finiteLimit)
            {
                const __m256 maxPerp(_mm256_mul_ps(_mm256_set1_ps(currentBound), dCut));
                const __m256 maxPerp2(_mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(maxPerp, maxPerp), v10001), v1e6));
                mValid = _mm256_and_ps(mValid, _mm256_cmp_ps(dPerp2, maxPerp2, _CMP_LE_OQ));
            }

            uint32_t candMask(static_cast<uint32_t>(_mm256_movemask_ps(mValid)));
            if (0u == candMask)
                continue;

            if (0u == (candMask & (candMask - 1u)))
            {
                const int lane(__builtin_ctz(candMask));
                alignas(32) float dp2Arr[8], dcArr[8];
                _mm256_store_ps(dp2Arr, dPerp2);
                _mm256_store_ps(dcArr, dCut);
                const float hitDistance(std::sqrt(dp2Arr[lane]) / dcArr[lane]);
                if (hitDistance < smallestDistance)
                {
                    smallestDistance = hitDistance;
                    hitFound = true;
                    if (hitDistance < currentBound)
                        currentBound = hitDistance * 1.0001f + 1e-4f;
                }
            }
            else
            {
                const __m256 vDist(_mm256_div_ps(_mm256_sqrt_ps(dPerp2), dCut));
                alignas(32) float distArr[8];
                _mm256_store_ps(distArr, vDist);
                while (candMask != 0u)
                {
                    const int lane(__builtin_ctz(candMask));
                    candMask &= (candMask - 1u);
                    const float hitDistance(distArr[lane]);
                    if (hitDistance < smallestDistance)
                    {
                        smallestDistance = hitDistance;
                        hitFound = true;
                        if (hitDistance < currentBound)
                            currentBound = hitDistance * 1.0001f + 1e-4f;
                    }
                }
            }
        }
    }

    for (; k < nPositions; ++k)
    {
        const float dx(hx - lpX[k]), dy(hy - lpY[k]), dz(hz - lpZ[k]);

        if ((dx * dx + dy * dy + dz * dz) > m_coneApproachMaxSeparation2)
            continue;

        const float dAlong(ux * dx + uy * dy + uz * dz);

        if ((dAlong < m_maxClusterDirProjection) && (dAlong > m_minClusterDirProjection))
        {
            const float dCut((std::fabs(dAlong) * ctx.tanConeAngle) + ctx.conePadTerm);

            if (dCut < std::numeric_limits<float>::epsilon())
                return STATUS_CODE_FAILURE;

            const float cx(uy * dz - uz * dy), cy(uz * dx - ux * dz), cz(ux * dy - uy * dx);
            const float dPerp2(cx * cx + cy * cy + cz * cz);

            if (currentBound < finiteLimit)
            {
                const float maxPerp(currentBound * dCut);
                if (dPerp2 > (maxPerp * maxPerp * 1.0001f + 1e-6f))
                    continue;
            }

            const float hitDistance(std::sqrt(dPerp2) / dCut);

            if (hitDistance < smallestDistance)
            {
                smallestDistance = hitDistance;
                hitFound = true;
                if (hitDistance < currentBound)
                    currentBound = hitDistance * 1.0001f + 1e-4f;
            }
        }
    }

    if (!hitFound)
        return STATUS_CODE_UNCHANGED;

    distance = smallestDistance;
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetConeApproachDistanceToHit(const HitEvalContext &ctx, const ClusterState &state,
    const LayerSpan &span, const CartesianVector &clusterDirection,
    const float maxRawDistance, float &distance) const
{
    const uint32_t cid(static_cast<uint32_t>(&state - &m_workspace.clusterStates[0]));
    return this->GetConeApproachDistanceFromRawSpan(ctx, cid, span.count, span.offset,
        span.minX, span.minY, span.minZ, span.maxX, span.maxY, span.maxZ,
        clusterDirection.GetX(), clusterDirection.GetY(), clusterDirection.GetZ(),
        maxRawDistance, distance);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetConeApproachDistanceToHit(const HitEvalContext &ctx, const CartesianVector &clusterPosition,
    const CartesianVector &clusterDirection, const float maxRawDistance, float &distance) const
{
    const CartesianVector positionDifference(ctx.hitPosition - clusterPosition);

    if (positionDifference.GetMagnitudeSquared() > m_coneApproachMaxSeparation2)
        return STATUS_CODE_UNCHANGED;

    const float dAlong(clusterDirection.GetDotProduct(positionDifference));

    if ((dAlong < m_maxClusterDirProjection) && (dAlong > m_minClusterDirProjection))
    {
        const float dCut((std::fabs(dAlong) * ctx.tanConeAngle) + ctx.conePadTerm);

        if (dCut < std::numeric_limits<float>::epsilon())
            return STATUS_CODE_FAILURE;

        const CartesianVector crossProd(clusterDirection.GetCrossProduct(positionDifference));
        const float dPerp2(crossProd.GetMagnitudeSquared());

        if (maxRawDistance < (std::numeric_limits<float>::max() * 0.1f))
        {
            const float maxPerp(maxRawDistance * dCut);
            if (dPerp2 > (maxPerp * maxPerp * 1.0001f + 1e-6f))
                return STATUS_CODE_UNCHANGED;
        }

        distance = std::sqrt(dPerp2) / dCut;
        return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_UNCHANGED;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetDistanceToTrackSeed(const ClusterState &state, const HitEvalContext &ctx,
    const unsigned int searchLayer, float &distance) const
{
    if (searchLayer < m_maxLayersToTrackSeed)
        return this->GetDistanceToTrackSeed(state, ctx.hitPosition, ctx.isFine, ctx.cellLengthScale, distance);

    const int searchLayerInt(static_cast<int>(searchLayer));
    const int startLayer(std::max(0, searchLayerInt - static_cast<int>(m_maxLayersToTrackLikeHit)));

    if (state.HasTrackLikeHitInRange(startLayer, searchLayerInt))
        return this->GetDistanceToTrackSeed(state, ctx.hitPosition, ctx.isFine, ctx.cellLengthScale, distance);

    return STATUS_CODE_UNCHANGED;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::GetDistanceToTrackSeed(const ClusterState &state, const CartesianVector &hitPosition,
    const bool isFine, const float cellLengthScale, float &distance) const
{
    const CartesianVector positionDifference(hitPosition - state.trackSeedPos);
    const float separationSquared(positionDifference.GetMagnitudeSquared());

    if (separationSquared < m_maxTrackSeedSeparation2)
    {
        const float flexibility(1.f + (m_trackPathWidth * std::sqrt(separationSquared / m_maxTrackSeedSeparation2)));

        const float dCut(isFine ?
            flexibility * (m_additionalPadWidthsFine * cellLengthScale) :
            flexibility * (m_additionalPadWidthsCoarse * cellLengthScale));

        if (dCut < std::numeric_limits<float>::epsilon())
            return STATUS_CODE_FAILURE;

        const float dPerp((state.GetInitialDirection().GetCrossProduct(positionDifference)).GetMagnitude());

        distance = dPerp / dCut;
        return STATUS_CODE_SUCCESS;
    }

    return STATUS_CODE_UNCHANGED;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::MaterializeClusters(const ClusterStatePool &clusterStates) const
{
    const bool singleHitTypeMode(PandoraContentApi::GetSettings(*this)->SingleHitTypeClusteringMode());
    PandoraContentApi::Cluster::Parameters &parameters(m_workspace.clusterParams);
    parameters.m_isolatedCaloHitList.clear();

    if (!singleHitTypeMode)
    {
        for (size_t i = 0, iEnd = clusterStates.size(); i < iEnd; ++i)
        {
            const ClusterState &st(clusterStates[i]);
            if (0u == st.nCaloHits)
                continue;

            const Cluster *pCluster = nullptr;
            if (st.isTrackSeeded)
                parameters.m_pTrack = st.pTrackSeed;
            else
                parameters.m_pTrack.Reset();

            parameters.m_caloHitList.assign(st.hitCaloHits.begin(), st.hitCaloHits.end());
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Cluster::Create(*this, parameters, pCluster));
        }
    }
    else
    {
        for (size_t i = 0, iEnd = clusterStates.size(); i < iEnd; ++i)
        {
            const ClusterState &st(clusterStates[i]);
            if (0u == st.nCaloHits)
                continue;

            const Cluster *pCluster = nullptr;
            parameters.m_caloHitList.clear();
            size_t startHit(0u);
            if (st.isTrackSeeded)
            {
                parameters.m_pTrack = st.pTrackSeed;
            }
            else
            {
                parameters.m_pTrack.Reset();
                parameters.m_caloHitList.push_back(st.hitCaloHits[0]);
                startHit = 1u;
            }
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Cluster::Create(*this, parameters, pCluster));
            for (size_t h = startHit, hEnd = st.hitCaloHits.size(); h < hEnd; ++h)
                PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddToCluster(*this, pCluster, st.hitCaloHits[h]));
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode ConeClusteringAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    // Track seeding parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClusterSeedStrategy", m_clusterSeedStrategy));

    // High level clustering parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldUseOnlyECalHits", m_shouldUseOnlyECalHits));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldUseIsolatedHits", m_shouldUseIsolatedHits));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayersToStepBackFine", m_layersToStepBackFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayersToStepBackCoarse", m_layersToStepBackCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClusterFormationStrategy", m_clusterFormationStrategy));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "GenericDistanceCut", m_genericDistanceCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitTrackCosAngle", m_minHitTrackCosAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinHitClusterCosAngle", m_minHitClusterCosAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldUseTrackSeed", m_shouldUseTrackSeed));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TrackSeedCutOffLayer", m_trackSeedCutOffLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldFollowInitialDirection", m_shouldFollowInitialDirection));

    // Same layer distance parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "SameLayerPadWidthsFine", m_sameLayerPadWidthsFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "SameLayerPadWidthsCoarse", m_sameLayerPadWidthsCoarse));

    // Cone approach distance parameters
    float coneApproachMaxSeparation = std::sqrt(m_coneApproachMaxSeparation2);
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeApproachMaxSeparation", coneApproachMaxSeparation));
    m_coneApproachMaxSeparation2 = coneApproachMaxSeparation * coneApproachMaxSeparation;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TanConeAngleFine", m_tanConeAngleFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TanConeAngleCoarse", m_tanConeAngleCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "AdditionalPadWidthsFine", m_additionalPadWidthsFine));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "AdditionalPadWidthsCoarse", m_additionalPadWidthsCoarse));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxClusterDirProjection", m_maxClusterDirProjection));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinClusterDirProjection", m_minClusterDirProjection));

    // Track seed distance parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TrackPathWidth", m_trackPathWidth));

    float maxTrackSeedSeparation = std::sqrt(m_maxTrackSeedSeparation2);
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackSeedSeparation", maxTrackSeedSeparation));
    m_maxTrackSeedSeparation2 = maxTrackSeedSeparation * maxTrackSeedSeparation;

    if (m_shouldUseTrackSeed && (m_maxTrackSeedSeparation2 < std::numeric_limits<float>::epsilon()))
        return STATUS_CODE_INVALID_PARAMETER;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayersToTrackSeed", m_maxLayersToTrackSeed));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayersToTrackLikeHit", m_maxLayersToTrackLikeHit));

    // Cluster current direction and mip track parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersSpannedForFit", m_nLayersSpannedForFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersSpannedForApproxFit", m_nLayersSpannedForApproxFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersToFit", m_nLayersToFit));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersToFitLowMipCut", m_nLayersToFitLowMipCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NLayersToFitLowMipMultiplier", m_nLayersToFitLowMipMultiplier));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitSuccessDotProductCut1", m_fitSuccessDotProductCut1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitSuccessChi2Cut1", m_fitSuccessChi2Cut1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitSuccessDotProductCut2", m_fitSuccessDotProductCut2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "FitSuccessChi2Cut2", m_fitSuccessChi2Cut2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MipTrackChi2Cut", m_mipTrackChi2Cut));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
