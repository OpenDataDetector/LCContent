/**
 *  @file   LCContent/src/LCFragmentRemoval/PhotonFragmentRemovalAlgorithm.cc
 * 
 *  @brief  Implementation of the photon fragment removal algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCFragmentRemoval/PhotonFragmentRemovalAlgorithm.h"

#include "LCHelpers/FastClusterGeom.h"
#include "LCHelpers/SortingHelper.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

using namespace pandora;

namespace lc_content
{

namespace
{
    struct FastPhotonContact
    {
        int     m_parentCid;
        float   m_evidence;
    };

    struct PfrParentSoATable
    {
        enum { N_SLABS = 64 };

        int                         m_nInit;
        std::size_t                 m_nWords;
        bool                        m_useGrid;
        float                       m_pad;
        std::vector<uint64_t>       m_validBits;
        std::vector<unsigned int>   m_innerLayer;
        std::vector<float>          m_minX;
        std::vector<float>          m_maxX;
        std::vector<float>          m_minY;
        std::vector<float>          m_maxY;
        std::vector<float>          m_minZ;
        std::vector<float>          m_maxZ;
        std::vector<float>          m_cx;
        std::vector<float>          m_cy;
        std::vector<float>          m_cz;
        std::vector<float>          m_rad;
        std::vector<float>          m_dirX;
        std::vector<float>          m_dirY;
        std::vector<float>          m_dirZ;
        std::vector<uint8_t>        m_dirUnit;
        std::vector<uint64_t>       m_xSlabs;
        std::vector<uint64_t>       m_ySlabs;
        std::vector<uint64_t>       m_zSlabs;

        PfrParentSoATable() :
            m_nInit(0),
            m_nWords(0U),
            m_useGrid(false),
            m_pad(0.f)
        {
        }

        static inline int SlabXY(const float v)
        {
            const int s(static_cast<int>(std::floor((v + 3200.f) * 0.01f)));
            return (s < 0) ? 0 : ((s >= static_cast<int>(N_SLABS)) ? (static_cast<int>(N_SLABS) - 1) : s);
        }

        static inline int SlabZ(const float z)
        {
            const int s(static_cast<int>(std::floor((z + 4800.f) * (1.f / 150.f))));
            return (s < 0) ? 0 : ((s >= static_cast<int>(N_SLABS)) ? (static_cast<int>(N_SLABS) - 1) : s);
        }

        inline void SetEntryInternal(const int q, const FastClusterGeom &g)
        {
            const std::size_t uq(static_cast<std::size_t>(q));
            m_innerLayer[uq] = g.m_innerLayer;
            m_minX[uq] = g.m_minX;
            m_maxX[uq] = g.m_maxX;
            m_minY[uq] = g.m_minY;
            m_maxY[uq] = g.m_maxY;
            m_minZ[uq] = g.m_minZ;
            m_maxZ[uq] = g.m_maxZ;
            m_cx[uq] = g.m_sphereCentre.GetX();
            m_cy[uq] = g.m_sphereCentre.GetY();
            m_cz[uq] = g.m_sphereCentre.GetZ();
            m_rad[uq] = g.m_sphereRadius;
            if (g.m_nHits > 0U)
            {
                const CartesianVector &pDir(g.GetInitialDirection());
                const float magSq(g.m_initialDirMagSq);
                m_dirX[uq] = pDir.GetX();
                m_dirY[uq] = pDir.GetY();
                m_dirZ[uq] = pDir.GetZ();
                m_dirUnit[uq] = ((magSq > 0.9998f) && (magSq < 1.0002f)) ? 1U : 0U;
            }
            else
            {
                m_dirX[uq] = 0.f;
                m_dirY[uq] = 0.f;
                m_dirZ[uq] = 0.f;
                m_dirUnit[uq] = 0U;
            }

            const std::size_t w(uq >> 6U);
            const uint64_t bit(1ULL << (uq & 63U));
            m_validBits[w] |= bit;

            if (m_useGrid)
            {
                const int xLo(SlabXY(m_minX[uq] - m_pad)), xHi(SlabXY(m_maxX[uq] + m_pad));
                const int yLo(SlabXY(m_minY[uq] - m_pad)), yHi(SlabXY(m_maxY[uq] + m_pad));
                const int zLo(SlabZ(m_minZ[uq] - m_pad)), zHi(SlabZ(m_maxZ[uq] + m_pad));

                for (int s = xLo; s <= xHi; ++s)
                    m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
                for (int s = yLo; s <= yHi; ++s)
                    m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
                for (int s = zLo; s <= zHi; ++s)
                    m_zSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
            }
        }

        inline void ClearEntry(const int q)
        {
            const std::size_t uq(static_cast<std::size_t>(q));
            const std::size_t w(uq >> 6U);
            const uint64_t bit(1ULL << (uq & 63U));
            if (0ULL == (m_validBits[w] & bit))
                return;

            const uint64_t clr(~bit);
            m_validBits[w] &= clr;

            if (m_useGrid)
            {
                const int xLo(SlabXY(m_minX[uq] - m_pad)), xHi(SlabXY(m_maxX[uq] + m_pad));
                const int yLo(SlabXY(m_minY[uq] - m_pad)), yHi(SlabXY(m_maxY[uq] + m_pad));
                const int zLo(SlabZ(m_minZ[uq] - m_pad)), zHi(SlabZ(m_maxZ[uq] + m_pad));

                for (int s = xLo; s <= xHi; ++s)
                    m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] &= clr;
                for (int s = yLo; s <= yHi; ++s)
                    m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] &= clr;
                for (int s = zLo; s <= zHi; ++s)
                    m_zSlabs[static_cast<std::size_t>(s) * m_nWords + w] &= clr;
            }
        }

        inline void UpdateEntry(const int q, const bool validP, const FastClusterGeom &g)
        {
            this->ClearEntry(q);
            if (validP)
                this->SetEntryInternal(q, g);
        }

        void Init(const int nInit, const std::vector<uint8_t> &alive, const std::vector<uint8_t> &isValidParent,
            const std::vector<FastClusterGeom> &geoms, const float singleAxisCut)
        {
            m_nInit = nInit;
            const std::size_t un(static_cast<std::size_t>(nInit));
            m_nWords = (un + 63U) >> 6U;
            m_useGrid = (singleAxisCut < 1.e5f);
            m_pad = m_useGrid ? (singleAxisCut + 1.f) : 0.f;

            m_validBits.assign(m_nWords, 0ULL);
            m_innerLayer.resize(un);
            m_minX.resize(un);
            m_maxX.resize(un);
            m_minY.resize(un);
            m_maxY.resize(un);
            m_minZ.resize(un);
            m_maxZ.resize(un);
            m_cx.resize(un);
            m_cy.resize(un);
            m_cz.resize(un);
            m_rad.resize(un);
            m_dirX.resize(un);
            m_dirY.resize(un);
            m_dirZ.resize(un);
            m_dirUnit.resize(un);

            if (m_useGrid)
            {
                m_xSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
                m_ySlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
                m_zSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
            }

            for (int q = 0; q < nInit; ++q)
            {
                if (alive[q] && isValidParent[q])
                    this->SetEntryInternal(q, geoms[q]);
            }
        }
    };

    inline bool EvaluatePhotonGates3To5(const Pandora &pandora, const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float algMinCosOpeningAngle, const ClusterContact::Parameters &params,
        const float close1Sq, const float close2Sq, const float maxCut, const float cutoffSq, const float centreSep,
        ClusterContact &outContact)
    {
        if (!FastClusterGeom::PassesCosOpeningAngleCut(dGeom, pGeom, algMinCosOpeningAngle))
            return false;

        const bool passContactCos = (params.m_minCosOpeningAngle <= algMinCosOpeningAngle) ?
            true : FastClusterGeom::PassesCosOpeningAngleCut(dGeom, pGeom, params.m_minCosOpeningAngle);

        if ((maxCut < 1.e18f) && !passContactCos)
            return false;

        float distanceToClosestHit(std::numeric_limits<float>::max());
        float closeHitFraction1(0.f), closeHitFraction2(0.f);
        if (passContactCos)
        {
            if ((maxCut < 1.e18f) && ((close1Sq > cutoffSq) || (close2Sq > cutoffSq)) &&
                !FastClusterGeom::HasHitPairWithinMaxCut(dGeom, pGeom, centreSep, maxCut))
            {
                return false;
            }

            if (!FastClusterGeom::ComputeHitDistanceBounded(dGeom, pGeom, close1Sq, close2Sq, maxCut,
                    distanceToClosestHit, closeHitFraction1, closeHitFraction2))
            {
                return false;
            }
        }
        else if (distanceToClosestHit > maxCut)
        {
            return false;
        }

        unsigned int nContactLayers(0U);
        float contactFraction(0.f);
        FastClusterGeom::ComputeContactDetailsFast(dGeom, pGeom, params.m_distanceThreshold, nContactLayers, contactFraction);

        const float coneFraction1(FastClusterGeom::ComputeOneConeFast(pandora, dGeom, pGeom, params.m_coneCosineHalfAngle1));

        outContact = ClusterContact(dGeom.m_pCluster, pGeom.m_pCluster,
            nContactLayers, contactFraction, coneFraction1,
            closeHitFraction1, closeHitFraction2, distanceToClosestHit);
        return true;
    }
} // anonymous namespace

PhotonFragmentRemovalAlgorithm::PhotonFragmentRemovalAlgorithm() :
    m_nMaxPasses(200),
    m_minDaughterCaloHits(5),
    m_minDaughterHadronicEnergy(0.025f),
    m_innerLayerTolerance(5),
    m_minCosOpeningAngle(0.95f),
    m_useOnlyPhotonLikeDaughters(true),
    m_photonLikeMaxInnerLayer(10),
    m_photonLikeMinDCosR(0.5f),
    m_photonLikeMaxShowerStart(5.f),
    m_photonLikeMaxProfileDiscrepancy(0.75f),
    m_contactCutMaxDistance(20.f),
    m_contactCutNLayers(2),
    m_contactCutConeFraction1(0.5f),
    m_contactCutCloseHitFraction1(0.5f),
    m_contactCutCloseHitFraction2(0.2f),
    m_contactEvidenceNLayers(2),
    m_contactEvidenceFraction(0.5f),
    m_coneEvidenceFraction1(0.5f),
    m_distanceEvidence1(100.f),
    m_distanceEvidence1d(100.f),
    m_distanceEvidenceCloseFraction1Multiplier(1.f),
    m_distanceEvidenceCloseFraction2Multiplier(2.f),
    m_contactWeight(1.f),
    m_coneWeight(1.f),
    m_distanceWeight(1.f),
    m_minEvidence(2.f)
{
    m_contactParameters.m_coneCosineHalfAngle1 = 0.95f;
    m_contactParameters.m_closeHitDistance1 = 40.f;
    m_contactParameters.m_closeHitDistance2 = 20.f;
    m_contactParameters.m_minCosOpeningAngle = 0.95f;
    m_contactParameters.m_distanceThreshold = 2.f;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentRemovalAlgorithm::Run()
{
    if (0U == m_nMaxPasses)
        return STATUS_CODE_SUCCESS;

    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    if (pClusterList->empty())
        return STATUS_CODE_SUCCESS;

    const Pandora &pandora(this->GetPandora());
    const int nInit(static_cast<int>(pClusterList->size()));

    std::vector<const Cluster *> clusters(nInit, nullptr);

    std::vector<uint8_t> alive(nInit, 1U);
    std::vector<uint8_t> isValidParent(nInit, 0U);
    std::vector<uint8_t> isValidDaughter(nInit, 0U);
    std::vector<FastClusterGeom> geoms(nInit);
    std::vector<int> lastModifiedPass(nInit, 0);
    std::vector<int> lastEvalPass(nInit, 0);
    std::vector<std::vector<FastPhotonContact> > contactsByDaughter(nInit);
    std::vector<std::vector<int> > daughtersByParent(nInit);

    std::vector<uint8_t> dHasBest(nInit, 0U);
    std::vector<float> dBestEvidence(nInit, 0.f);
    std::vector<float> dBestParentEnergy(nInit, 0.f);
    std::vector<int> dBestParentCid(nInit, -1);

    std::vector<int> sortedDaughterCids;
    sortedDaughterCids.reserve(static_cast<std::size_t>(nInit));
    std::vector<int> modifiedCids;
    modifiedCids.reserve(256U);

    int initCid(0);
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter, ++initCid)
    {
        const Cluster *const pCluster(*iter);
        clusters[initCid] = pCluster;

        const bool hasTracks(!pCluster->GetAssociatedTrackList().empty());
        const bool validP(!hasTracks && pCluster->PassPhotonId(pandora));
        const bool validD(!hasTracks &&
            (pCluster->GetNCaloHits() >= m_minDaughterCaloHits) &&
            (pCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy) &&
            (!m_useOnlyPhotonLikeDaughters || this->IsPhotonLike(pCluster)));

        isValidParent[initCid] = validP ? 1U : 0U;
        isValidDaughter[initCid] = validD ? 1U : 0U;
        if (validP || validD)
            geoms[initCid].Build(pCluster);
        if (validD)
            sortedDaughterCids.push_back(initCid);
    }

    auto daughterOrderLess = [&](const int a, const int b) -> bool
    {
        if (SortingHelper::SortClustersByNHits(clusters[a], clusters[b]))
            return true;
        if (SortingHelper::SortClustersByNHits(clusters[b], clusters[a]))
            return false;
        return (clusters[a] < clusters[b]);
    };

    std::sort(sortedDaughterCids.begin(), sortedDaughterCids.end(),
        [&](const int a, const int b) { return clusters[a] < clusters[b]; });
    std::stable_sort(sortedDaughterCids.begin(), sortedDaughterCids.end(),
        [&](const int a, const int b) { return SortingHelper::SortClustersByNHits(clusters[a], clusters[b]); });

    const float maxCut(m_contactCutMaxDistance);
    const float singleAxisCut = (maxCut < 1.e18f) ? (maxCut * 1.00001f + 1.e-3f) : std::numeric_limits<float>::max();
    const float sphereSafeCut = (maxCut < 1.e18f) ? (maxCut * 1.0001f + 1.e-3f) : std::numeric_limits<float>::max();
    const float cutoffSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 1.0001f + 1.e-3f) : std::numeric_limits<float>::max();
    const float lowerMaxCutSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 0.99999f) : std::numeric_limits<float>::max();
    const float close1Sq(m_contactParameters.m_closeHitDistance1 * m_contactParameters.m_closeHitDistance1);
    const float close2Sq(m_contactParameters.m_closeHitDistance2 * m_contactParameters.m_closeHitDistance2);

    PfrParentSoATable parentTable;
    parentTable.Init(nInit, alive, isValidParent, geoms, singleAxisCut);

    const float effMinCosAngle((maxCut < 1.e18f) ? std::max(m_minCosOpeningAngle, m_contactParameters.m_minCosOpeningAngle) : m_minCosOpeningAngle);
    const float minCosSafe((effMinCosAngle * 0.9995f) - 1.e-4f);

    auto evalDaughterFull = [&](const int d, std::vector<FastPhotonContact> &outContacts)
    {
        outContacts.clear();

        const std::size_t nWords(parentTable.m_nWords);
        if (0U == nWords)
            return;

        const FastClusterGeom &dGeom(geoms[d]);
        const unsigned int maxParentInnerLayer(dGeom.m_innerLayer + m_innerLayerTolerance);
        const float dMinX(dGeom.m_minX), dMaxX(dGeom.m_maxX);
        const float dMinY(dGeom.m_minY), dMaxY(dGeom.m_maxY);
        const float dMinZ(dGeom.m_minZ), dMaxZ(dGeom.m_maxZ);
        const float dCx(dGeom.m_sphereCentre.GetX());
        const float dCy(dGeom.m_sphereCentre.GetY());
        const float dCz(dGeom.m_sphereCentre.GetZ());
        const float dRad(dGeom.m_sphereRadius);

        const uint64_t *const validBits(&parentTable.m_validBits[0]);
        const unsigned int *const pInner(&parentTable.m_innerLayer[0]);
        const float *const pMinX(&parentTable.m_minX[0]);
        const float *const pMaxX(&parentTable.m_maxX[0]);
        const float *const pMinY(&parentTable.m_minY[0]);
        const float *const pMaxY(&parentTable.m_maxY[0]);
        const float *const pMinZ(&parentTable.m_minZ[0]);
        const float *const pMaxZ(&parentTable.m_maxZ[0]);
        const float *const pCx(&parentTable.m_cx[0]);
        const float *const pCy(&parentTable.m_cy[0]);
        const float *const pCz(&parentTable.m_cz[0]);
        const float *const pRad(&parentTable.m_rad[0]);
        const float *const pDirX(&parentTable.m_dirX[0]);
        const float *const pDirY(&parentTable.m_dirY[0]);
        const float *const pDirZ(&parentTable.m_dirZ[0]);
        const uint8_t *const pDirUnit(&parentTable.m_dirUnit[0]);

        float dDirX(0.f), dDirY(0.f), dDirZ(0.f);
        bool dDirUnit(false);
        if ((dGeom.m_nHits > 0U) && (effMinCosAngle > -0.999f) && (effMinCosAngle <= 1.f))
        {
            const CartesianVector &dd(dGeom.GetInitialDirection());
            const float dMagSq(dGeom.m_initialDirMagSq);
            if ((dMagSq > 0.9998f) && (dMagSq < 1.0002f))
            {
                dDirX = dd.GetX();
                dDirY = dd.GetY();
                dDirZ = dd.GetZ();
                dDirUnit = true;
            }
        }

        const bool useGrid(parentTable.m_useGrid);
        const int xLo(useGrid ? PfrParentSoATable::SlabXY(dMinX) : 0);
        const int xHi(useGrid ? PfrParentSoATable::SlabXY(dMaxX) : 0);
        const int yLo(useGrid ? PfrParentSoATable::SlabXY(dMinY) : 0);
        const int yHi(useGrid ? PfrParentSoATable::SlabXY(dMaxY) : 0);
        const int zLo(useGrid ? PfrParentSoATable::SlabZ(dMinZ) : 0);
        const int zHi(useGrid ? PfrParentSoATable::SlabZ(dMaxZ) : 0);
        const uint64_t *const xSlabs(useGrid ? &parentTable.m_xSlabs[0] : nullptr);
        const uint64_t *const ySlabs(useGrid ? &parentTable.m_ySlabs[0] : nullptr);
        const uint64_t *const zSlabs(useGrid ? &parentTable.m_zSlabs[0] : nullptr);

        ClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f);

        for (std::size_t w = 0U; w < nWords; ++w)
        {
            uint64_t mask(0ULL);
            if (useGrid)
            {
                if (0ULL == validBits[w])
                    continue;

                uint64_t mx(xSlabs[static_cast<std::size_t>(xLo) * nWords + w]);
                for (int s = xLo + 1; s <= xHi; ++s)
                    mx |= xSlabs[static_cast<std::size_t>(s) * nWords + w];
                if (0ULL == mx)
                    continue;

                uint64_t my(ySlabs[static_cast<std::size_t>(yLo) * nWords + w]);
                for (int s = yLo + 1; s <= yHi; ++s)
                    my |= ySlabs[static_cast<std::size_t>(s) * nWords + w];
                mx &= my;
                if (0ULL == mx)
                    continue;

                uint64_t mz(zSlabs[static_cast<std::size_t>(zLo) * nWords + w]);
                for (int s = zLo + 1; s <= zHi; ++s)
                    mz |= zSlabs[static_cast<std::size_t>(s) * nWords + w];

                mask = mx & mz;
            }
            else
            {
                mask = validBits[w];
            }

            while (0ULL != mask)
            {
                const int bit(__builtin_ctzll(mask));
                mask &= (mask - 1ULL);
                const std::size_t k((w << 6U) + static_cast<std::size_t>(bit));
                const int q(static_cast<int>(k));
                if (q == d)
                    continue;

                if (pInner[k] > maxParentInnerLayer)
                    continue;

                const float az = (dMinZ > pMaxZ[k]) ? (dMinZ - pMaxZ[k]) : ((pMinZ[k] > dMaxZ) ? (pMinZ[k] - dMaxZ) : 0.f);
                if (az > singleAxisCut)
                    continue;

                const float ax = (dMinX > pMaxX[k]) ? (dMinX - pMaxX[k]) : ((pMinX[k] > dMaxX) ? (pMinX[k] - dMaxX) : 0.f);
                if (ax > singleAxisCut)
                    continue;

                const float ay = (dMinY > pMaxY[k]) ? (dMinY - pMaxY[k]) : ((pMinY[k] > dMaxY) ? (pMinY[k] - dMaxY) : 0.f);
                if (ay > singleAxisCut)
                    continue;

                const float aabbDistSq(((ax * ax) + (ay * ay)) + (az * az));
                if (aabbDistSq > cutoffSq)
                    continue;
                if ((aabbDistSq > lowerMaxCutSq) && (std::sqrt(aabbDistSq) > maxCut))
                    continue;

                if (dDirUnit && (0U != pDirUnit[k]) &&
                    ((((dDirX * pDirX[k]) + (dDirY * pDirY[k])) + (dDirZ * pDirZ[k])) < minCosSafe))
                {
                    continue;
                }

                const float sdx(dCx - pCx[k]);
                const float sdy(dCy - pCy[k]);
                const float sdz(dCz - pCz[k]);
                const float centreDistSq(((sdx * sdx) + (sdy * sdy)) + (sdz * sdz));
                const float maxSphereSep((sphereSafeCut + dRad) + pRad[k]);
                if ((sphereSafeCut < 1.e18f) && (centreDistSq > (((maxSphereSep * maxSphereSep) * 1.0001f) + 1.e-2f)))
                    continue;

                const float centreSep(std::sqrt(centreDistSq));
                if ((centreSep - dRad - pRad[k]) > maxCut)
                    continue;

                if (!EvaluatePhotonGates3To5(pandora, dGeom, geoms[q], m_minCosOpeningAngle, m_contactParameters,
                        close1Sq, close2Sq, maxCut, cutoffSq, centreSep, candidate))
                {
                    continue;
                }

                if (this->PassesClusterContactCuts(candidate))
                {
                    outContacts.push_back(FastPhotonContact{q, this->GetEvidenceForMerge(candidate)});
                    daughtersByParent[q].push_back(d);
                }
            }
        }
    };

    auto scoreDaughter = [&](const int d)
    {
        const std::vector<FastPhotonContact> &cVec(contactsByDaughter[d]);
        const std::size_t nC(cVec.size());
        if ((0U == nC) || !alive[d] || !isValidDaughter[d])
        {
            dHasBest[d] = 0U;
            return;
        }

        float bestEv(m_minEvidence);
        float bestParentE(0.f);
        int bestParentCid(-1);
        uint8_t found(0U);

        const FastPhotonContact *const cPtr(&cVec[0]);
        for (std::size_t k = 0U; k < nC; ++k)
        {
            const float ev(cPtr[k].m_evidence);
            const int pCid(cPtr[k].m_parentCid);
            const float parentE(clusters[pCid]->GetHadronicEnergy());

            if ((ev > bestEv) || ((ev == bestEv) && (parentE > bestParentE)))
            {
                bestEv = ev;
                bestParentE = parentE;
                bestParentCid = pCid;
                found = 1U;
            }
        }

        dHasBest[d] = found;
        if (found)
        {
            dBestEvidence[d] = bestEv;
            dBestParentEnergy[d] = bestParentE;
            dBestParentCid[d] = bestParentCid;
        }
    };

    unsigned int nPasses(0U);
    int passIdx(0);
    bool isFirstPass(true), shouldRecalculate(true);

    std::vector<FastPhotonContact> scratchContacts;
    std::vector<FastPhotonContact> newContacts;
    std::vector<int> affectedCids;
    affectedCids.reserve(256U);
    std::vector<int> affectedStamp(nInit, 0);

    while ((nPasses++ < m_nMaxPasses) && shouldRecalculate)
    {
        ++passIdx;
        shouldRecalculate = false;

        if (isFirstPass)
        {
            for (int d = 0; d < nInit; ++d)
            {
                if (!isValidDaughter[d])
                    continue;

                evalDaughterFull(d, scratchContacts);
                if (!scratchContacts.empty())
                {
                    contactsByDaughter[d].swap(scratchContacts);
                    scoreDaughter(d);
                }
                lastEvalPass[d] = passIdx;
            }
            isFirstPass = false;
        }
        else
        {
            ClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f);

            for (std::size_t idxA = 0U, nA = affectedCids.size(); idxA < nA; ++idxA)
            {
                const int d(affectedCids[idxA]);
                if (!alive[d])
                    continue;

                if (!isValidDaughter[d])
                {
                    contactsByDaughter[d].clear();
                    dHasBest[d] = 0U;
                    lastEvalPass[d] = 0;
                    continue;
                }

                const int last(lastEvalPass[d]);
                if (0 == last)
                {
                    evalDaughterFull(d, scratchContacts);
                    contactsByDaughter[d].swap(scratchContacts);
                    scoreDaughter(d);
                    lastEvalPass[d] = passIdx;
                    continue;
                }

                // Incremental evaluation against dirty parents modified at pass >= last
                newContacts.clear();
                const FastClusterGeom &dGeom(geoms[d]);
                const unsigned int maxParentInnerLayer(dGeom.m_innerLayer + m_innerLayerTolerance);

                for (std::size_t mIdx = 0U, nMod = modifiedCids.size(); mIdx < nMod; ++mIdx)
                {
                    const int q(modifiedCids[mIdx]);
                    if ((q == d) || !alive[q] || !isValidParent[q] || (lastModifiedPass[q] < last))
                        continue;

                    const FastClusterGeom &pGeom(geoms[q]);
                    if (pGeom.m_innerLayer > maxParentInnerLayer)
                        continue;

                    const float aabbDistSq = FastClusterGeom::BoxBoxDistSq(
                        dGeom.m_minX, dGeom.m_minY, dGeom.m_minZ, dGeom.m_maxX, dGeom.m_maxY, dGeom.m_maxZ,
                        pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);
                    if (aabbDistSq > cutoffSq)
                        continue;
                    if ((aabbDistSq > lowerMaxCutSq) && (std::sqrt(aabbDistSq) > maxCut))
                        continue;

                    const float centreDistSq(dGeom.m_sphereCentre.GetDistanceSquared(pGeom.m_sphereCentre));
                    const float maxSphereSep((sphereSafeCut + dGeom.m_sphereRadius) + pGeom.m_sphereRadius);
                    if ((sphereSafeCut < 1.e18f) && (centreDistSq > (((maxSphereSep * maxSphereSep) * 1.0001f) + 1.e-2f)))
                        continue;

                    const float centreSep(std::sqrt(centreDistSq));
                    if ((centreSep - dGeom.m_sphereRadius - pGeom.m_sphereRadius) > maxCut)
                        continue;

                    if (!EvaluatePhotonGates3To5(pandora, dGeom, pGeom, m_minCosOpeningAngle, m_contactParameters,
                            close1Sq, close2Sq, maxCut, cutoffSq, centreSep, candidate))
                    {
                        continue;
                    }

                    if (this->PassesClusterContactCuts(candidate))
                    {
                        newContacts.push_back(FastPhotonContact{q, this->GetEvidenceForMerge(candidate)});
                        daughtersByParent[q].push_back(d);
                    }
                }

                // Merge kept old contacts (alive && lastModifiedPass < last) with newContacts in ascending cid order
                std::vector<FastPhotonContact> &oldContacts(contactsByDaughter[d]);
                if (!oldContacts.empty())
                {
                    scratchContacts.clear();
                    const std::size_t nOld(oldContacts.size());
                    const std::size_t nNew(newContacts.size());
                    scratchContacts.reserve(nOld + nNew);

                    std::size_t iOld(0U), iNew(0U);
                    while ((iOld < nOld) || (iNew < nNew))
                    {
                        while (iOld < nOld)
                        {
                            const int oldQ(oldContacts[iOld].m_parentCid);
                            if (alive[oldQ] && (lastModifiedPass[oldQ] < last))
                                break;
                            ++iOld;
                        }

                        if ((iOld < nOld) && (iNew < nNew))
                        {
                            if (oldContacts[iOld].m_parentCid < newContacts[iNew].m_parentCid)
                            {
                                scratchContacts.push_back(oldContacts[iOld]);
                                ++iOld;
                            }
                            else
                            {
                                scratchContacts.push_back(newContacts[iNew]);
                                ++iNew;
                            }
                        }
                        else if (iOld < nOld)
                        {
                            scratchContacts.push_back(oldContacts[iOld]);
                            ++iOld;
                        }
                        else if (iNew < nNew)
                        {
                            scratchContacts.push_back(newContacts[iNew]);
                            ++iNew;
                        }
                    }

                    oldContacts.swap(scratchContacts);
                }
                else if (!newContacts.empty())
                {
                    oldContacts.swap(newContacts);
                }

                scoreDaughter(d);
                lastEvalPass[d] = passIdx;
            }
        }

        // Tournament across sortedDaughterCids in exact NHits + pointer tie-break order
        float highestEvidence(m_minEvidence);
        float highestEvidenceParentEnergy(0.f);
        int bestParentCid(-1);
        int bestDaughterCid(-1);

        for (std::size_t sIdx = 0U, nSD = sortedDaughterCids.size(); sIdx < nSD; ++sIdx)
        {
            const int d(sortedDaughterCids[sIdx]);
            if (!dHasBest[d])
                continue;

            const float ev(dBestEvidence[d]);
            const float parentE(dBestParentEnergy[d]);
            if ((ev > highestEvidence) || ((ev == highestEvidence) && (parentE > highestEvidenceParentEnergy)))
            {
                highestEvidence = ev;
                highestEvidenceParentEnergy = parentE;
                bestDaughterCid = d;
                bestParentCid = dBestParentCid[d];
            }
        }

        if ((bestParentCid >= 0) && (bestDaughterCid >= 0))
        {
            affectedCids.clear();
            const std::vector<FastPhotonContact> &delContacts(contactsByDaughter[bestDaughterCid]);
            for (std::size_t k = 0U, nK = delContacts.size(); k < nK; ++k)
            {
                const int pCid(delContacts[k].m_parentCid);
                if (affectedStamp[pCid] != passIdx)
                {
                    affectedStamp[pCid] = passIdx;
                    affectedCids.push_back(pCid);
                }
            }

            auto collectReverseDaughters = [&](const int targetParentCid)
            {
                std::vector<int> &rev(daughtersByParent[targetParentCid]);
                std::size_t writePos(0U);
                for (std::size_t r = 0U, nR = rev.size(); r < nR; ++r)
                {
                    const int d(rev[r]);
                    if (!alive[d])
                        continue;

                    const std::vector<FastPhotonContact> &cVec(contactsByDaughter[d]);
                    bool stillHasTarget(false);
                    for (std::size_t k = 0U, nC = cVec.size(); k < nC; ++k)
                    {
                        if (cVec[k].m_parentCid >= targetParentCid)
                        {
                            stillHasTarget = (cVec[k].m_parentCid == targetParentCid);
                            break;
                        }
                    }

                    if (!stillHasTarget)
                        continue;

                    if ((writePos == 0U) || (rev[writePos - 1U] != d))
                        rev[writePos++] = d;

                    if ((d != bestDaughterCid) && isValidDaughter[d] && (affectedStamp[d] != passIdx))
                    {
                        affectedStamp[d] = passIdx;
                        affectedCids.push_back(d);
                    }
                }
                rev.resize(writePos);
            };

            collectReverseDaughters(bestParentCid);
            collectReverseDaughters(bestDaughterCid);
            daughtersByParent[bestDaughterCid].clear();
            std::sort(affectedCids.begin(), affectedCids.end());

            contactsByDaughter[bestDaughterCid].clear();
            dHasBest[bestDaughterCid] = 0U;
            alive[bestDaughterCid] = 0U;
            parentTable.ClearEntry(bestDaughterCid);
            shouldRecalculate = true;

            const Cluster *const pBestParentCluster(clusters[bestParentCid]);
            const Cluster *const pBestDaughterCluster(clusters[bestDaughterCid]);

            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster,
                pBestDaughterCluster));

            PandoraContentApi::Cluster::Metadata metadata;
            metadata.m_particleId = PHOTON;
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Cluster::AlterMetadata(*this, pBestParentCluster, metadata));

            const bool wasValidD(0U != isValidDaughter[bestParentCid]);
            const bool hasTracks(!pBestParentCluster->GetAssociatedTrackList().empty());
            const bool validP(!hasTracks && pBestParentCluster->PassPhotonId(pandora));
            const bool validD(!hasTracks &&
                (pBestParentCluster->GetNCaloHits() >= m_minDaughterCaloHits) &&
                (pBestParentCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy) &&
                (!m_useOnlyPhotonLikeDaughters || this->IsPhotonLike(pBestParentCluster)));

            isValidParent[bestParentCid] = validP ? 1U : 0U;
            isValidDaughter[bestParentCid] = validD ? 1U : 0U;

            if (wasValidD)
            {
                std::vector<int>::iterator it = std::find(sortedDaughterCids.begin(), sortedDaughterCids.end(), bestParentCid);
                if (sortedDaughterCids.end() != it)
                    sortedDaughterCids.erase(it);
            }
            if (validD)
            {
                std::vector<int>::iterator pos = std::lower_bound(sortedDaughterCids.begin(), sortedDaughterCids.end(), bestParentCid, daughterOrderLess);
                sortedDaughterCids.insert(pos, bestParentCid);
            }
            else
            {
                contactsByDaughter[bestParentCid].clear();
                dHasBest[bestParentCid] = 0U;
            }

            if (validP || validD)
                geoms[bestParentCid].Build(pBestParentCluster);

            parentTable.UpdateEntry(bestParentCid, validP, geoms[bestParentCid]);
            lastModifiedPass[bestParentCid] = passIdx;
            lastEvalPass[bestParentCid] = 0;

            std::vector<int>::iterator modPos = std::lower_bound(modifiedCids.begin(), modifiedCids.end(), bestParentCid);
            if ((modifiedCids.end() == modPos) || (*modPos != bestParentCid))
                modifiedCids.insert(modPos, bestParentCid);
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentRemovalAlgorithm::GetClusterContactMap(bool &isFirstPass, const ClusterSet &affectedClusters,
    ClusterContactMap &clusterContactMap) const
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    for (ClusterList::const_iterator iterI = pClusterList->begin(), iterIEnd = pClusterList->end(); iterI != iterIEnd; ++iterI)
    {
        const Cluster *const pDaughterCluster = *iterI;

        if (!isFirstPass)
        {
            if (affectedClusters.end() == affectedClusters.find(pDaughterCluster))
                continue;

            ClusterContactMap::iterator pastEntryIter = clusterContactMap.find(pDaughterCluster);
            if (clusterContactMap.end() != pastEntryIter)
                clusterContactMap.erase(pastEntryIter);
        }

        if (!pDaughterCluster->GetAssociatedTrackList().empty())
            continue;

        if ((pDaughterCluster->GetNCaloHits() < m_minDaughterCaloHits) || (pDaughterCluster->GetHadronicEnergy() < m_minDaughterHadronicEnergy))
            continue;

        if (m_useOnlyPhotonLikeDaughters && !this->IsPhotonLike(pDaughterCluster))
            continue;

        const unsigned int daughterInnerLayer(pDaughterCluster->GetInnerPseudoLayer());

        for (ClusterList::const_iterator iterJ = pClusterList->begin(), iterJEnd = pClusterList->end(); iterJ != iterJEnd; ++iterJ)
        {
            const Cluster *const pParentCluster = *iterJ;

            if (pDaughterCluster == pParentCluster)
                continue;

            if (!pParentCluster->GetAssociatedTrackList().empty())
                continue;

            if (pParentCluster->GetInnerPseudoLayer() > daughterInnerLayer + m_innerLayerTolerance)
                continue;

            if (pDaughterCluster->GetInitialDirection().GetCosOpeningAngle(pParentCluster->GetInitialDirection()) < m_minCosOpeningAngle)
                continue;

            if (!pParentCluster->PassPhotonId(this->GetPandora()))
                continue;

            const ClusterContact clusterContact(this->GetPandora(), pDaughterCluster, pParentCluster, m_contactParameters);

            if (this->PassesClusterContactCuts(clusterContact))
                clusterContactMap[pDaughterCluster].push_back(clusterContact);
        }
    }
    isFirstPass = false;

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool PhotonFragmentRemovalAlgorithm::IsPhotonLike(const Cluster *const pDaughterCluster) const
{
    if (pDaughterCluster->PassPhotonId(this->GetPandora()))
        return true;

    if ((PandoraContentApi::GetGeometry(*this)->GetHitTypeGranularity(pDaughterCluster->GetInnerLayerHitType()) > FINE) ||
        (pDaughterCluster->GetInnerPseudoLayer() >= m_photonLikeMaxInnerLayer))
    {
        return false;
    }

    const ClusterFitResult &clusterFitResult(pDaughterCluster->GetFitToAllHitsResult());

    if ((clusterFitResult.IsFitSuccessful()) && (clusterFitResult.GetRadialDirectionCosine() > m_photonLikeMinDCosR) &&
        (pDaughterCluster->GetShowerProfileStart(this->GetPandora()) < m_photonLikeMaxShowerStart) &&
        (pDaughterCluster->GetShowerProfileDiscrepancy(this->GetPandora()) < m_photonLikeMaxProfileDiscrepancy))
    {
        return true;
    }

    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool PhotonFragmentRemovalAlgorithm::PassesClusterContactCuts(const ClusterContact &clusterContact) const
{
    if (clusterContact.GetDistanceToClosestHit() > m_contactCutMaxDistance)
        return false;

    if ((clusterContact.GetNContactLayers() > m_contactCutNLayers) ||
        (clusterContact.GetConeFraction1() > m_contactCutConeFraction1) ||
        (clusterContact.GetCloseHitFraction1() > m_contactCutCloseHitFraction1) ||
        (clusterContact.GetCloseHitFraction2() > m_contactCutCloseHitFraction2))
    {
        return true;
    }

    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentRemovalAlgorithm::GetClusterMergingCandidates(const ClusterContactMap &clusterContactMap, const Cluster *&pBestParentCluster,
    const Cluster *&pBestDaughterCluster) const
{
    float highestEvidence(m_minEvidence);
    float highestEvidenceParentEnergy(0.);

    ClusterList clusterList;
    for (const auto &mapEntry : clusterContactMap) clusterList.push_back(mapEntry.first);
    clusterList.sort(SortingHelper::SortClustersByNHits);

    for (const Cluster *const pDaughterCluster : clusterList)
    {
        const ClusterContactVector &contactVector(clusterContactMap.at(pDaughterCluster));

        for (const ClusterContact &clusterContact : contactVector)
        {
            if (pDaughterCluster != clusterContact.GetDaughterCluster())
                throw StatusCodeException(STATUS_CODE_FAILURE);

            const float evidence(this->GetEvidenceForMerge(clusterContact));
            const float parentEnergy(clusterContact.GetParentCluster()->GetHadronicEnergy());

            if ((evidence > highestEvidence) || ((evidence == highestEvidence) && (parentEnergy > highestEvidenceParentEnergy)))
            {
                highestEvidence = evidence;
                pBestDaughterCluster = pDaughterCluster;
                pBestParentCluster = clusterContact.GetParentCluster();
                highestEvidenceParentEnergy = parentEnergy;
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float PhotonFragmentRemovalAlgorithm::GetEvidenceForMerge(const ClusterContact &clusterContact) const
{
    // Calculate a measure of the evidence that the daughter candidate cluster is a fragment of the parent candidate cluster:

    // 1. Layers in contact
    float contactEvidence(0.f);
    if ((clusterContact.GetNContactLayers() > m_contactEvidenceNLayers) && (clusterContact.GetContactFraction() > m_contactEvidenceFraction))
    {
        contactEvidence = clusterContact.GetContactFraction();
    }

    // 2. Cone extrapolation
    float coneEvidence(0.f);
    if (clusterContact.GetConeFraction1() > m_coneEvidenceFraction1)
    {
        coneEvidence = clusterContact.GetConeFraction1();
    }

    // 3. Distance of closest approach
    float distanceEvidence(0.f);
    if (clusterContact.GetDistanceToClosestHit() < m_distanceEvidence1)
    {
        distanceEvidence = (m_distanceEvidence1 - clusterContact.GetDistanceToClosestHit()) / m_distanceEvidence1d;
        distanceEvidence += m_distanceEvidenceCloseFraction1Multiplier * clusterContact.GetCloseHitFraction1();
        distanceEvidence += m_distanceEvidenceCloseFraction2Multiplier * clusterContact.GetCloseHitFraction2();
    }

    return ((m_contactWeight * contactEvidence) + (m_coneWeight * coneEvidence) + (m_distanceWeight * distanceEvidence));
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentRemovalAlgorithm::GetAffectedClusters(const ClusterContactMap &clusterContactMap, const Cluster *const pBestParentCluster,
    const Cluster *const pBestDaughterCluster, ClusterSet &affectedClusters) const
{
    if (clusterContactMap.end() == clusterContactMap.find(pBestDaughterCluster))
        return STATUS_CODE_FAILURE;

    affectedClusters.clear();
    for (ClusterContactMap::const_iterator iterI = clusterContactMap.begin(), iterIEnd = clusterContactMap.end(); iterI != iterIEnd; ++iterI)
    {
        // Store addresses of all clusters that were in contact with the newly deleted daughter cluster
        if (iterI->first == pBestDaughterCluster)
        {
            for (ClusterContactVector::const_iterator iterJ = iterI->second.begin(), iterJEnd = iterI->second.end(); iterJ != iterJEnd; ++iterJ)
            {
                affectedClusters.insert(iterJ->GetParentCluster());
            }
            continue;
        }

        // Also store addresses of all clusters that contained either the parent or daughter clusters in their own ClusterContactVectors
        for (ClusterContactVector::const_iterator iterJ = iterI->second.begin(), iterJEnd = iterI->second.end(); iterJ != iterJEnd; ++iterJ)
        {
            if ((iterJ->GetParentCluster() == pBestParentCluster) || (iterJ->GetParentCluster() == pBestDaughterCluster))
            {
                affectedClusters.insert(iterI->first);
                break;
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentRemovalAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    // Cluster contact parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeCosineHalfAngle1", m_contactParameters.m_coneCosineHalfAngle1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CloseHitDistance1", m_contactParameters.m_closeHitDistance1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CloseHitDistance2", m_contactParameters.m_closeHitDistance2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCosOpeningAngle", m_contactParameters.m_minCosOpeningAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "DistanceThreshold", m_contactParameters.m_distanceThreshold));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NMaxPasses", m_nMaxPasses));

    // Initial cluster candidate selection
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDaughterCaloHits", m_minDaughterCaloHits));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDaughterHadronicEnergy", m_minDaughterHadronicEnergy));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "InnerLayerTolerance", m_innerLayerTolerance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinCosOpeningAngle", m_minCosOpeningAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "UseOnlyPhotonLikeDaughters", m_useOnlyPhotonLikeDaughters));

    // Photon-like cuts
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonLikeMaxInnerLayer", m_photonLikeMaxInnerLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonLikeMinDCosR", m_photonLikeMinDCosR));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonLikeMaxShowerStart", m_photonLikeMaxShowerStart));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonLikeMaxProfileDiscrepancy", m_photonLikeMaxProfileDiscrepancy));

    // Cluster contact cuts
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutMaxDistance", m_contactCutMaxDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutNLayers", m_contactCutNLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutConeFraction1", m_contactCutConeFraction1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutCloseHitFraction1", m_contactCutCloseHitFraction1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutCloseHitFraction2", m_contactCutCloseHitFraction2));

    // Total evidence: Contact evidence
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactEvidenceNLayers", m_contactEvidenceNLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactEvidenceFraction", m_contactEvidenceFraction));

    // Cone evidence
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeEvidenceFraction1", m_coneEvidenceFraction1));

    // Distance of closest approach evidence
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "DistanceEvidence1", m_distanceEvidence1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "DistanceEvidence1d", m_distanceEvidence1d));

    if (m_distanceEvidence1d < std::numeric_limits<float>::epsilon())
        return STATUS_CODE_INVALID_PARAMETER;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "DistanceEvidenceCloseFraction1Multiplier", m_distanceEvidenceCloseFraction1Multiplier));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "DistanceEvidenceCloseFraction2Multiplier", m_distanceEvidenceCloseFraction2Multiplier));

    // Evidence weightings
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactWeight", m_contactWeight));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeWeight", m_coneWeight));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "DistanceWeight", m_distanceWeight));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinEvidence", m_minEvidence));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
