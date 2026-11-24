/**
 *  @file   LCContent/src/LCTrackClusterAssociation/TrackClusterAssociationAlgorithm.cc
 * 
 *  @brief  Implementation of the track-cluster association algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCTrackClusterAssociation/TrackClusterAssociationAlgorithm.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <vector>

using namespace pandora;

namespace lc_content
{

namespace
{
    enum { TCA_GRID_DIM = 32, TCA_GRID_CELLS = 32 * 32 * 32 };

    alignas(32) constexpr int32_t kLaneIdx8[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };

    inline float HorizontalMin256Tca(const __m256 v)
    {
        const __m128 lo(_mm256_castps256_ps128(v));
        const __m128 hi(_mm256_extractf128_ps(v, 1));
        __m128 m(_mm_min_ps(lo, hi));
        m = _mm_min_ps(m, _mm_movehl_ps(m, m));
        m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
        return _mm_cvtss_f32(m);
    }
} // namespace

//------------------------------------------------------------------------------------------------------------------------------------------

TrackClusterAssociationAlgorithm::TrackClusterAssociationAlgorithm() :
    m_gridEpoch(0u),
    m_seenEpoch(0u),
    m_lowEnergyCut(0.2f),
    m_maxTrackClusterDistance(10.f),
    m_maxSearchLayer(9),
    m_parallelDistanceCut(100.f),
    m_minTrackClusterCosAngle(0.f)
{
    m_singleStateVec.reserve(1u);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackClusterAssociationAlgorithm::Run()
{
    if (PandoraContentApi::IsTrackClusterAssociationValid(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
            m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle))
    {
        return STATUS_CODE_SUCCESS;
    }

    const TrackList *pTrackList = nullptr;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pTrackList));

    const ClusterList *pClusterList = nullptr;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    // Clear any existing track - cluster associations
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RemoveCurrentTrackClusterAssociations(*this));

    if (pTrackList->empty() || pClusterList->empty())
    {
        PandoraContentApi::RecordTrackClusterAssociation(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
            m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle);
        return STATUS_CODE_SUCCESS;
    }

    // Build trackVector FIRST and return immediately if empty before scanning any cluster hits
    m_trackVector.clear();
    m_trackVector.reserve(pTrackList->size());
    for (const Track *const pTrack : *pTrackList)
    {
        if (pTrack->CanFormPfo() && pTrack->GetDaughterList().empty())
            m_trackVector.push_back(pTrack);
    }

    if (m_trackVector.empty())
    {
        PandoraContentApi::RecordTrackClusterAssociation(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
            m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle);
        return STATUS_CODE_SUCCESS;
    }

    std::sort(m_trackVector.begin(), m_trackVector.end(), PointerLessThan<Track>());

    // Precompute track states and global query union AABB up-front so distant clusters are skipped
    const float perpSafe((m_maxTrackClusterDistance * 1.001f) + 0.5f);
    const float parSafe((m_parallelDistanceCut * 1.0005f) + 0.5f);
    const float posInf(std::numeric_limits<float>::max());

    m_trackEntries.clear();
    m_trackEntries.reserve(m_trackVector.size());
    m_cachedStates.clear();
    m_cachedStates.reserve(m_trackVector.size() * 2u);

    float uMinX(posInf), uMinY(posInf), uMinZ(posInf);
    float uMaxX(-posInf), uMaxY(-posInf), uMaxZ(-posInf);

    for (const Track *const pTrack : m_trackVector)
    {
        const LCTrack *const lcTrack = dynamic_cast<const LCTrack *>(pTrack);
        const LCTrackStates *pTrackStates = nullptr;
        if (nullptr != lcTrack)
        {
            pTrackStates = &(lcTrack->GetTrackStates());
        }
        else
        {
            m_singleStateVec.clear();
            m_singleStateVec.push_back(pTrack->GetTrackStateAtCalorimeter());
            pTrackStates = &m_singleStateVec;
        }

        const uint32_t stStart(static_cast<uint32_t>(m_cachedStates.size()));
        const size_t nSt(pTrackStates->size());
        for (size_t si = 0; si < nSt; ++si)
        {
            const TrackState &ts((*pTrackStates)[si]);
            const CartesianVector &tPos(ts.GetPosition());
            const CartesianVector tDir(ts.GetMomentum().GetUnitVector());
            const float tx(tPos.GetX()), ty(tPos.GetY()), tz(tPos.GetZ());
            const float ux(tDir.GetX()), uy(tDir.GetY()), uz(tDir.GetZ());
            const float parAbsUx(parSafe * std::fabs(ux));
            const float parAbsUy(parSafe * std::fabs(uy));
            const float parAbsUz(parSafe * std::fabs(uz));
            const float halfX(parAbsUx + perpSafe);
            const float halfY(parAbsUy + perpSafe);
            const float halfZ(parAbsUz + perpSafe);
            const float qMinX(tx - halfX), qMaxX(tx + halfX);
            const float qMinY(ty - halfY), qMaxY(ty + halfY);
            const float qMinZ(tz - halfZ), qMaxZ(tz + halfZ);

            if (qMinX < uMinX) uMinX = qMinX;
            if (qMaxX > uMaxX) uMaxX = qMaxX;
            if (qMinY < uMinY) uMinY = qMinY;
            if (qMaxY > uMaxY) uMaxY = qMaxY;
            if (qMinZ < uMinZ) uMinZ = qMinZ;
            if (qMaxZ > uMaxZ) uMaxZ = qMaxZ;

            m_cachedStates.push_back(CachedTrackState{tPos, tDir, parAbsUx, parAbsUy, parAbsUz, qMinX, qMaxX, qMinY, qMaxY, qMinZ, qMaxZ});
        }

        m_trackEntries.push_back(TrackEntry{pTrack, stStart, static_cast<uint32_t>(nSt)});
    }

    if (m_cachedStates.empty())
    {
        PandoraContentApi::RecordTrackClusterAssociation(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
            m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle);
        return STATUS_CODE_SUCCESS;
    }

    m_candClusters.clear();
    m_candClusters.reserve(pClusterList->size());
    m_cMinX.clear(); m_cMinY.clear(); m_cMinZ.clear();
    m_cMaxX.clear(); m_cMaxY.clear(); m_cMaxZ.clear();
    const size_t cReserve(pClusterList->size() + 8u);
    m_cMinX.reserve(cReserve); m_cMinY.reserve(cReserve); m_cMinZ.reserve(cReserve);
    m_cMaxX.reserve(cReserve); m_cMaxY.reserve(cReserve); m_cMaxZ.reserve(cReserve);
    m_hitX.clear();
    m_hitY.clear();
    m_hitZ.clear();

    float globalMinX(posInf), globalMinY(posInf), globalMinZ(posInf);
    float globalMaxX(-posInf), globalMaxY(-posInf), globalMaxZ(-posInf);

    for (const Cluster *const pCluster : *pClusterList)
    {
        if ((0u == pCluster->GetNCaloHits()) || (pCluster->GetInnerPseudoLayer() > m_maxSearchLayer))
            continue;

        const uint32_t hitOffset(static_cast<uint32_t>(m_hitX.size()));
        float cMinX(posInf), cMinY(posInf), cMinZ(posInf);
        float cMaxX(-posInf), cMaxY(-posInf), cMaxZ(-posInf);

        const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
        for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
        {
            if (iter->first > m_maxSearchLayer)
                break;

            for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
            {
                const CartesianVector &pos((*hitIter)->GetPositionVector());
                const float hx(pos.GetX()), hy(pos.GetY()), hz(pos.GetZ());
                m_hitX.push_back(hx);
                m_hitY.push_back(hy);
                m_hitZ.push_back(hz);

                if (hx < cMinX) cMinX = hx;
                if (hy < cMinY) cMinY = hy;
                if (hz < cMinZ) cMinZ = hz;
                if (hx > cMaxX) cMaxX = hx;
                if (hy > cMaxY) cMaxY = hy;
                if (hz > cMaxZ) cMaxZ = hz;
            }
        }

        const uint32_t hitCount(static_cast<uint32_t>(m_hitX.size()) - hitOffset);
        if (0u == hitCount)
            continue;

        if ((cMaxX < uMinX) || (cMinX > uMaxX) ||
            (cMaxY < uMinY) || (cMinY > uMaxY) ||
            (cMaxZ < uMinZ) || (cMinZ > uMaxZ))
        {
            m_hitX.resize(hitOffset);
            m_hitY.resize(hitOffset);
            m_hitZ.resize(hitOffset);
            continue;
        }

        if (cMinX < globalMinX) globalMinX = cMinX;
        if (cMinY < globalMinY) globalMinY = cMinY;
        if (cMinZ < globalMinZ) globalMinZ = cMinZ;
        if (cMaxX > globalMaxX) globalMaxX = cMaxX;
        if (cMaxY > globalMaxY) globalMaxY = cMaxY;
        if (cMaxZ > globalMaxZ) globalMaxZ = cMaxZ;

        CandClusterInfo cInfo;
        cInfo.pCluster = pCluster;
        cInfo.initialDir.SetValues(0.f, 0.f, 0.f);
        cInfo.hadEnergy = pCluster->GetHadronicEnergy();
        cInfo.minX = cMinX;
        cInfo.minY = cMinY;
        cInfo.minZ = cMinZ;
        cInfo.maxX = cMaxX;
        cInfo.maxY = cMaxY;
        cInfo.maxZ = cMaxZ;
        cInfo.hitOffset = hitOffset;
        cInfo.hitCount = hitCount;
        cInfo.initialDirValid = 0u;
        m_candClusters.push_back(cInfo);

        m_cMinX.push_back(cMinX); m_cMinY.push_back(cMinY); m_cMinZ.push_back(cMinZ);
        m_cMaxX.push_back(cMaxX); m_cMaxY.push_back(cMaxY); m_cMaxZ.push_back(cMaxZ);
    }

    if (m_candClusters.empty())
    {
        PandoraContentApi::RecordTrackClusterAssociation(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
            m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle);
        return STATUS_CODE_SUCCESS;
    }

    for (unsigned int pad = 0u; pad < 8u; ++pad)
    {
        m_cMinX.push_back(1.e30f);  m_cMinY.push_back(1.e30f);  m_cMinZ.push_back(1.e30f);
        m_cMaxX.push_back(-1.e30f); m_cMaxY.push_back(-1.e30f); m_cMaxZ.push_back(-1.e30f);
        m_hitX.push_back(0.f);      m_hitY.push_back(0.f);      m_hitZ.push_back(0.f);
    }

    const uint32_t nCandClusters(static_cast<uint32_t>(m_candClusters.size()));
    const bool useClusterGrid((nCandClusters > 64u) && (m_cachedStates.size() > 6u));

    float gridOrigX(0.f), gridOrigY(0.f), gridOrigZ(0.f);
    float invCellX(1.f), invCellY(1.f), invCellZ(1.f);
    int gridNx(1), gridNy(1), gridNz(1);
    uint32_t curGridEpoch(0u);

    if (useClusterGrid)
    {
        if (m_gridCellEpoch.size() < static_cast<size_t>(TCA_GRID_CELLS))
        {
            m_gridCellEpoch.assign(static_cast<size_t>(TCA_GRID_CELLS), 0u);
            m_gridCellHead.assign(static_cast<size_t>(TCA_GRID_CELLS), -1);
        }
        if (++m_gridEpoch == 0u)
        {
            std::fill(m_gridCellEpoch.begin(), m_gridCellEpoch.end(), 0u);
            m_gridEpoch = 1u;
        }
        curGridEpoch = m_gridEpoch;

        gridOrigX = globalMinX - 1.f;
        gridOrigY = globalMinY - 1.f;
        gridOrigZ = globalMinZ - 1.f;
        const float spanX((globalMaxX + 1.f) - gridOrigX);
        const float spanY((globalMaxY + 1.f) - gridOrigY);
        const float spanZ((globalMaxZ + 1.f) - gridOrigZ);
        const float cellX(std::max(220.f, (spanX / 31.f) + 1.f));
        const float cellY(std::max(220.f, (spanY / 31.f) + 1.f));
        const float cellZ(std::max(220.f, (spanZ / 31.f) + 1.f));
        invCellX = 1.f / cellX;
        invCellY = 1.f / cellY;
        invCellZ = 1.f / cellZ;

        gridNx = std::max(1, std::min(static_cast<int>(TCA_GRID_DIM), static_cast<int>(std::floor(spanX * invCellX)) + 1));
        gridNy = std::max(1, std::min(static_cast<int>(TCA_GRID_DIM), static_cast<int>(std::floor(spanY * invCellY)) + 1));
        gridNz = std::max(1, std::min(static_cast<int>(TCA_GRID_DIM), static_cast<int>(std::floor(spanZ * invCellZ)) + 1));

        m_gridNext.clear();
        m_gridCid.clear();
        m_gridNext.reserve(static_cast<size_t>(nCandClusters) * 2u);
        m_gridCid.reserve(static_cast<size_t>(nCandClusters) * 2u);

        uint32_t *const cellEpoch(m_gridCellEpoch.data());
        int32_t *const cellHead(m_gridCellHead.data());

        for (uint32_t cid = 0u; cid < nCandClusters; ++cid)
        {
            const CandClusterInfo &ci(m_candClusters[cid]);
            int ix0(static_cast<int>(std::floor(((ci.minX - 0.1f) - gridOrigX) * invCellX)));
            int ix1(static_cast<int>(std::floor(((ci.maxX + 0.1f) - gridOrigX) * invCellX)));
            int iy0(static_cast<int>(std::floor(((ci.minY - 0.1f) - gridOrigY) * invCellY)));
            int iy1(static_cast<int>(std::floor(((ci.maxY + 0.1f) - gridOrigY) * invCellY)));
            int iz0(static_cast<int>(std::floor(((ci.minZ - 0.1f) - gridOrigZ) * invCellZ)));
            int iz1(static_cast<int>(std::floor(((ci.maxZ + 0.1f) - gridOrigZ) * invCellZ)));

            if (ix0 < 0) ix0 = 0; else if (ix0 >= gridNx) ix0 = gridNx - 1;
            if (ix1 < 0) ix1 = 0; else if (ix1 >= gridNx) ix1 = gridNx - 1;
            if (iy0 < 0) iy0 = 0; else if (iy0 >= gridNy) iy0 = gridNy - 1;
            if (iy1 < 0) iy1 = 0; else if (iy1 >= gridNy) iy1 = gridNy - 1;
            if (iz0 < 0) iz0 = 0; else if (iz0 >= gridNz) iz0 = gridNz - 1;
            if (iz1 < 0) iz1 = 0; else if (iz1 >= gridNz) iz1 = gridNz - 1;

            for (int iz = iz0; iz <= iz1; ++iz)
            {
                const int zBase(iz * gridNy);
                for (int iy = iy0; iy <= iy1; ++iy)
                {
                    const int yzBase((zBase + iy) * gridNx);
                    for (int ix = ix0; ix <= ix1; ++ix)
                    {
                        const int cellIdx(yzBase + ix);
                        const int32_t prevHead((cellEpoch[cellIdx] == curGridEpoch) ? cellHead[cellIdx] : -1);
                        cellEpoch[cellIdx] = curGridEpoch;
                        const int32_t nodeIdx(static_cast<int32_t>(m_gridCid.size()));
                        m_gridCid.push_back(cid);
                        m_gridNext.push_back(prevHead);
                        cellHead[cellIdx] = nodeIdx;
                    }
                }
            }
        }

        if (m_seenStamp.size() < nCandClusters)
            m_seenStamp.resize(nCandClusters, 0u);
    }

    const float *const cMinXPtr(m_cMinX.data());
    const float *const cMinYPtr(m_cMinY.data());
    const float *const cMinZPtr(m_cMinZ.data());
    const float *const cMaxXPtr(m_cMaxX.data());
    const float *const cMaxYPtr(m_cMaxY.data());
    const float *const cMaxZPtr(m_cMaxZ.data());
    const float *const allHitX(m_hitX.data());
    const float *const allHitY(m_hitY.data());
    const float *const allHitZ(m_hitZ.data());
    const CachedTrackState *const statesPtr(m_cachedStates.data());

    const __m256 vSignMask(_mm256_set1_ps(-0.f));
    const __m256 vParCut(_mm256_set1_ps(m_parallelDistanceCut));
    const __m256 vFltMax(_mm256_set1_ps(posInf));
    const __m256i vLaneIdx(_mm256_load_si256(reinterpret_cast<const __m256i *>(kLaneIdx8)));

    for (size_t ti = 0, tiEnd = m_trackEntries.size(); ti < tiEnd; ++ti)
    {
        const TrackEntry &tEnt(m_trackEntries[ti]);
        const Track *const pTrack(tEnt.pTrack);

        const Cluster *pBestCluster = nullptr;
        const Cluster *pBestLowEnergyCluster = nullptr;

        float minDistance(m_maxTrackClusterDistance);
        float minLowEnergyDistance(m_maxTrackClusterDistance);

        float minEnergyDifference(posInf);
        float minLowEnergyDifference(posInf);

        const float trackEnergyAtDca(pTrack->GetEnergyAtDca());

        for (uint32_t si = 0u; si < tEnt.stateCount; ++si)
        {
            const CachedTrackState &st(statesPtr[tEnt.stateOffset + si]);
            const CartesianVector &trackDirection(st.dir);
            const float tx(st.pos.GetX()), ty(st.pos.GetY()), tz(st.pos.GetZ());
            const float ux(trackDirection.GetX()), uy(trackDirection.GetY()), uz(trackDirection.GetZ());
            const float parAbsUx(st.parAbsUx), parAbsUy(st.parAbsUy), parAbsUz(st.parAbsUz);
            const float qMinX(st.qMinX), qMaxX(st.qMaxX);
            const float qMinY(st.qMinY), qMaxY(st.qMaxY);
            const float qMinZ(st.qMinZ), qMaxZ(st.qMaxZ);

            m_nearbyClusterIds.clear();

            if (useClusterGrid)
            {
                if (++m_seenEpoch == 0u)
                {
                    std::fill(m_seenStamp.begin(), m_seenStamp.end(), 0u);
                    m_seenEpoch = 1u;
                }
                const uint32_t curStamp(m_seenEpoch);
                uint32_t *const seenPtr(m_seenStamp.data());
                const uint32_t *const cellEpoch(m_gridCellEpoch.data());
                const int32_t *const cellHead(m_gridCellHead.data());
                const uint32_t *const gridCid(m_gridCid.data());
                const int32_t *const gridNext(m_gridNext.data());

                int qx0(static_cast<int>(std::floor(((qMinX - 0.1f) - gridOrigX) * invCellX)));
                int qx1(static_cast<int>(std::floor(((qMaxX + 0.1f) - gridOrigX) * invCellX)));
                int qy0(static_cast<int>(std::floor(((qMinY - 0.1f) - gridOrigY) * invCellY)));
                int qy1(static_cast<int>(std::floor(((qMaxY + 0.1f) - gridOrigY) * invCellY)));
                int qz0(static_cast<int>(std::floor(((qMinZ - 0.1f) - gridOrigZ) * invCellZ)));
                int qz1(static_cast<int>(std::floor(((qMaxZ + 0.1f) - gridOrigZ) * invCellZ)));

                if ((qx1 >= 0) && (qx0 < gridNx) &&
                    (qy1 >= 0) && (qy0 < gridNy) &&
                    (qz1 >= 0) && (qz0 < gridNz))
                {
                    if (qx0 < 0) qx0 = 0;
                    if (qx1 >= gridNx) qx1 = gridNx - 1;
                    if (qy0 < 0) qy0 = 0;
                    if (qy1 >= gridNy) qy1 = gridNy - 1;
                    if (qz0 < 0) qz0 = 0;
                    if (qz1 >= gridNz) qz1 = gridNz - 1;

                    for (int iz = qz0; iz <= qz1; ++iz)
                    {
                        const int zBase(iz * gridNy);
                        for (int iy = qy0; iy <= qy1; ++iy)
                        {
                            const int yzBase((zBase + iy) * gridNx);
                            for (int ix = qx0; ix <= qx1; ++ix)
                            {
                                const int cellIdx(yzBase + ix);
                                if (cellEpoch[cellIdx] != curGridEpoch)
                                    continue;

                                for (int32_t node = cellHead[cellIdx]; node >= 0; node = gridNext[node])
                                {
                                    const uint32_t cid(gridCid[node]);
                                    if (seenPtr[cid] != curStamp)
                                    {
                                        seenPtr[cid] = curStamp;
                                        const CandClusterInfo &ci(m_candClusters[cid]);
                                        if ((ci.maxX >= qMinX) && (ci.minX <= qMaxX) &&
                                            (ci.maxY >= qMinY) && (ci.minY <= qMaxY) &&
                                            (ci.maxZ >= qMinZ) && (ci.minZ <= qMaxZ))
                                        {
                                            m_nearbyClusterIds.push_back(cid);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                const __m256 vQMinX(_mm256_set1_ps(qMinX)), vQMaxX(_mm256_set1_ps(qMaxX));
                const __m256 vQMinY(_mm256_set1_ps(qMinY)), vQMaxY(_mm256_set1_ps(qMaxY));
                const __m256 vQMinZ(_mm256_set1_ps(qMinZ)), vQMaxZ(_mm256_set1_ps(qMaxZ));

                for (uint32_t base = 0u; base < nCandClusters; base += 8u)
                {
                    const __m256 cMaxX(_mm256_loadu_ps(cMaxXPtr + base));
                    const __m256 cMinX(_mm256_loadu_ps(cMinXPtr + base));
                    const __m256 cMaxY(_mm256_loadu_ps(cMaxYPtr + base));
                    const __m256 cMinY(_mm256_loadu_ps(cMinYPtr + base));
                    const __m256 cMaxZ(_mm256_loadu_ps(cMaxZPtr + base));
                    const __m256 cMinZ(_mm256_loadu_ps(cMinZPtr + base));

                    const __m256 mBox(_mm256_and_ps(
                        _mm256_and_ps(_mm256_cmp_ps(cMaxX, vQMinX, _CMP_GE_OQ), _mm256_cmp_ps(cMinX, vQMaxX, _CMP_LE_OQ)),
                        _mm256_and_ps(
                            _mm256_and_ps(_mm256_cmp_ps(cMaxY, vQMinY, _CMP_GE_OQ), _mm256_cmp_ps(cMinY, vQMaxY, _CMP_LE_OQ)),
                            _mm256_and_ps(_mm256_cmp_ps(cMaxZ, vQMinZ, _CMP_GE_OQ), _mm256_cmp_ps(cMinZ, vQMaxZ, _CMP_LE_OQ)))));

                    unsigned int mask(static_cast<unsigned int>(_mm256_movemask_ps(mBox)));
                    while (0u != mask)
                    {
                        const int bit(__builtin_ctz(mask));
                        mask &= (mask - 1u);
                        m_nearbyClusterIds.push_back(base + static_cast<uint32_t>(bit));
                    }
                }
            }

            if (m_nearbyClusterIds.empty())
                continue;

            if (m_nearbyClusterIds.size() > 1u)
            {
                std::sort(m_nearbyClusterIds.begin(), m_nearbyClusterIds.end(),
                    [&](const uint32_t lhs, const uint32_t rhs) -> bool
                    {
                        if (lhs == rhs)
                            return false;
                        return SortingHelper::SortClustersByNHits(m_candClusters[lhs].pCluster, m_candClusters[rhs].pCluster);
                    });
            }

            const __m256 vTx(_mm256_set1_ps(tx));
            const __m256 vTy(_mm256_set1_ps(ty));
            const __m256 vTz(_mm256_set1_ps(tz));
            const __m256 vUx(_mm256_set1_ps(ux));
            const __m256 vUy(_mm256_set1_ps(uy));
            const __m256 vUz(_mm256_set1_ps(uz));

            for (size_t ci = 0, ciEnd = m_nearbyClusterIds.size(); ci < ciEnd; ++ci)
            {
                CandClusterInfo &cInfo(m_candClusters[m_nearbyClusterIds[ci]]);
                const float cluHadEnergy(cInfo.hadEnergy);

                if ((cluHadEnergy <= m_lowEnergyCut) && (nullptr != pBestCluster))
                    continue;

                const float activeCutoff((cluHadEnergy > m_lowEnergyCut) ? minDistance : minLowEnergyDistance);
                if (activeCutoff < m_maxTrackClusterDistance)
                {
                    const float curPerpSafe((activeCutoff * 1.001f) + 0.2f);
                    const float cHalfX(parAbsUx + curPerpSafe);
                    const float cHalfY(parAbsUy + curPerpSafe);
                    const float cHalfZ(parAbsUz + curPerpSafe);
                    if ((cInfo.maxX < (tx - cHalfX)) || (cInfo.minX > (tx + cHalfX)) ||
                        (cInfo.maxY < (ty - cHalfY)) || (cInfo.minY > (ty + cHalfY)) ||
                        (cInfo.maxZ < (tz - cHalfZ)) || (cInfo.minZ > (tz + cHalfZ)))
                    {
                        continue;
                    }
                }

                if (0u == cInfo.initialDirValid)
                {
                    cInfo.initialDir = cInfo.pCluster->GetInitialDirection();
                    cInfo.initialDirValid = 1u;
                }

                if (trackDirection.GetCosOpeningAngle(cInfo.initialDir) < m_minTrackClusterCosAngle)
                    continue;

                const float *const cluHitX(allHitX + cInfo.hitOffset);
                const float *const cluHitY(allHitY + cInfo.hitOffset);
                const float *const cluHitZ(allHitZ + cInfo.hitOffset);
                const uint32_t nCluHits(cInfo.hitCount);

                __m256 vMinDistSq(vFltMax);
                uint32_t hi(0u);
                while (hi + 8u <= nCluHits)
                {
                    const __m256 hx(_mm256_loadu_ps(cluHitX + hi));
                    const __m256 hy(_mm256_loadu_ps(cluHitY + hi));
                    const __m256 hz(_mm256_loadu_ps(cluHitZ + hi));

                    const __m256 dx(_mm256_sub_ps(hx, vTx));
                    const __m256 dy(_mm256_sub_ps(hy, vTy));
                    const __m256 dz(_mm256_sub_ps(hz, vTz));

                    const __m256 dot(_mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(vUx, dx), _mm256_mul_ps(vUy, dy)),
                        _mm256_mul_ps(vUz, dz)));
                    const __m256 absDot(_mm256_andnot_ps(vSignMask, dot));
                    const __m256 mPar(_mm256_cmp_ps(absDot, vParCut, _CMP_LE_OQ));

                    const __m256 cx(_mm256_sub_ps(_mm256_mul_ps(vUy, dz), _mm256_mul_ps(dy, vUz)));
                    const __m256 cy(_mm256_sub_ps(_mm256_mul_ps(vUz, dx), _mm256_mul_ps(dz, vUx)));
                    const __m256 cz(_mm256_sub_ps(_mm256_mul_ps(vUx, dy), _mm256_mul_ps(dx, vUy)));
                    const __m256 perpSq(_mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(cx, cx), _mm256_mul_ps(cy, cy)),
                        _mm256_mul_ps(cz, cz)));

                    vMinDistSq = _mm256_min_ps(vMinDistSq, _mm256_blendv_ps(vFltMax, perpSq, mPar));
                    hi += 8u;
                }

                if (hi < nCluHits)
                {
                    const int32_t rem(static_cast<int32_t>(nCluHits - hi));
                    const __m256 mRem(_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(rem), vLaneIdx)));

                    const __m256 hx(_mm256_loadu_ps(cluHitX + hi));
                    const __m256 hy(_mm256_loadu_ps(cluHitY + hi));
                    const __m256 hz(_mm256_loadu_ps(cluHitZ + hi));

                    const __m256 dx(_mm256_sub_ps(hx, vTx));
                    const __m256 dy(_mm256_sub_ps(hy, vTy));
                    const __m256 dz(_mm256_sub_ps(hz, vTz));

                    const __m256 dot(_mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(vUx, dx), _mm256_mul_ps(vUy, dy)),
                        _mm256_mul_ps(vUz, dz)));
                    const __m256 absDot(_mm256_andnot_ps(vSignMask, dot));
                    const __m256 mPar(_mm256_and_ps(mRem, _mm256_cmp_ps(absDot, vParCut, _CMP_LE_OQ)));

                    const __m256 cx(_mm256_sub_ps(_mm256_mul_ps(vUy, dz), _mm256_mul_ps(dy, vUz)));
                    const __m256 cy(_mm256_sub_ps(_mm256_mul_ps(vUz, dx), _mm256_mul_ps(dz, vUx)));
                    const __m256 cz(_mm256_sub_ps(_mm256_mul_ps(vUx, dy), _mm256_mul_ps(dx, vUy)));
                    const __m256 perpSq(_mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(cx, cx), _mm256_mul_ps(cy, cy)),
                        _mm256_mul_ps(cz, cz)));

                    vMinDistSq = _mm256_min_ps(vMinDistSq, _mm256_blendv_ps(vFltMax, perpSq, mPar));
                }

                const float minDistanceSquared(HorizontalMin256Tca(vMinDistSq));
                if (!(minDistanceSquared < posInf))
                    continue;

                const float maxAllowBound((activeCutoff * 1.0002f) + 1e-3f);
                if (minDistanceSquared > (maxAllowBound * maxAllowBound))
                    continue;

                const float trackClusterDistance(std::sqrt(minDistanceSquared));
                const float energyDifference(std::fabs(cluHadEnergy - trackEnergyAtDca));

                if (cluHadEnergy > m_lowEnergyCut)
                {
                    if ((trackClusterDistance < minDistance) ||
                        ((trackClusterDistance == minDistance) && (energyDifference < minEnergyDifference)))
                    {
                        minDistance = trackClusterDistance;
                        pBestCluster = cInfo.pCluster;
                        minEnergyDifference = energyDifference;
                    }
                }
                else
                {
                    if ((trackClusterDistance < minLowEnergyDistance) ||
                        ((trackClusterDistance == minLowEnergyDistance) && (energyDifference < minLowEnergyDifference)))
                    {
                        minLowEnergyDistance = trackClusterDistance;
                        pBestLowEnergyCluster = cInfo.pCluster;
                        minLowEnergyDifference = energyDifference;
                    }
                }
            }
        }

        const Cluster *pMatchedCluster = nullptr;
        if (nullptr != pBestCluster)
        {
            pMatchedCluster = pBestCluster;
        }
        else if (nullptr != pBestLowEnergyCluster)
        {
            pMatchedCluster = pBestLowEnergyCluster;
        }

        if (nullptr != pMatchedCluster)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::AddTrackClusterAssociation(*this, pTrack, pMatchedCluster));
        }
    }

    PandoraContentApi::RecordTrackClusterAssociation(*this, m_lowEnergyCut, m_maxTrackClusterDistance,
        m_maxSearchLayer, m_parallelDistanceCut, m_minTrackClusterCosAngle);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackClusterAssociationAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyCut", m_lowEnergyCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterDistance", m_maxTrackClusterDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxSearchLayer", m_maxSearchLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ParallelDistanceCut", m_parallelDistanceCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinTrackClusterCosAngle", m_minTrackClusterCosAngle));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
