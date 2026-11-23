/**
 *  @file   LCContent/src/LCFragmentRemoval/NeutralFragmentRemovalAlgorithm.cc
 * 
 *  @brief  Implementation of the neutral fragment removal algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCFragmentRemoval/NeutralFragmentRemovalAlgorithm.h"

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
    struct FastNeutralContact
    {
        int     m_parentCid;
        float   m_evidence;
    };

    struct ParentSoATable
    {
        enum { N_SLABS = 64 };

        std::vector<int>        m_cid;
        std::vector<float>      m_minX;
        std::vector<float>      m_maxX;
        std::vector<float>      m_minY;
        std::vector<float>      m_maxY;
        std::vector<float>      m_minZ;
        std::vector<float>      m_maxZ;
        std::vector<float>      m_cx;
        std::vector<float>      m_cy;
        std::vector<float>      m_cz;
        std::vector<float>      m_rad;
        std::vector<float>      m_dirX;
        std::vector<float>      m_dirY;
        std::vector<float>      m_dirZ;
        std::vector<uint8_t>    m_dirUnit;
        std::size_t             m_nWords;
        bool                    m_useGrid;
        std::vector<uint64_t>   m_xSlabs;
        std::vector<uint64_t>   m_ySlabs;
        std::vector<uint64_t>   m_zSlabs;

        ParentSoATable() :
            m_nWords(0U),
            m_useGrid(false)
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

        void Rebuild(const int nInit, const std::vector<uint8_t> &alive, const std::vector<uint8_t> &isValidParent,
            const std::vector<FastClusterGeom> &geoms, const float singleAxisCut)
        {
            m_cid.clear();
            m_minX.clear();
            m_maxX.clear();
            m_minY.clear();
            m_maxY.clear();
            m_minZ.clear();
            m_maxZ.clear();
            m_cx.clear();
            m_cy.clear();
            m_cz.clear();
            m_rad.clear();
            m_dirX.clear();
            m_dirY.clear();
            m_dirZ.clear();
            m_dirUnit.clear();

            for (int q = 0; q < nInit; ++q)
            {
                if (!alive[q] || !isValidParent[q])
                    continue;

                const FastClusterGeom &g(geoms[q]);
                m_cid.push_back(q);
                m_minX.push_back(g.m_minX);
                m_maxX.push_back(g.m_maxX);
                m_minY.push_back(g.m_minY);
                m_maxY.push_back(g.m_maxY);
                m_minZ.push_back(g.m_minZ);
                m_maxZ.push_back(g.m_maxZ);
                m_cx.push_back(g.m_sphereCentre.GetX());
                m_cy.push_back(g.m_sphereCentre.GetY());
                m_cz.push_back(g.m_sphereCentre.GetZ());
                m_rad.push_back(g.m_sphereRadius);
                if (g.m_nHits > 0U)
                {
                    const CartesianVector &pDir(g.GetInitialDirection());
                    const float magSq(g.m_initialDirMagSq);
                    m_dirX.push_back(pDir.GetX());
                    m_dirY.push_back(pDir.GetY());
                    m_dirZ.push_back(pDir.GetZ());
                    m_dirUnit.push_back(((magSq > 0.9998f) && (magSq < 1.0002f)) ? 1U : 0U);
                }
                else
                {
                    m_dirX.push_back(0.f);
                    m_dirY.push_back(0.f);
                    m_dirZ.push_back(0.f);
                    m_dirUnit.push_back(0U);
                }
            }

            const std::size_t nP(m_cid.size());
            m_nWords = (nP + 63U) >> 6U;
            m_useGrid = (singleAxisCut < 1.e5f);

            if ((0U == nP) || !m_useGrid)
                return;

            m_xSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
            m_ySlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);
            m_zSlabs.assign(static_cast<std::size_t>(N_SLABS) * m_nWords, 0ULL);

            const float pad(singleAxisCut + 1.f);
            for (std::size_t k = 0U; k < nP; ++k)
            {
                const std::size_t w(k >> 6U);
                const uint64_t bit(1ULL << (k & 63U));
                const int xLo(SlabXY(m_minX[k] - pad)), xHi(SlabXY(m_maxX[k] + pad));
                const int yLo(SlabXY(m_minY[k] - pad)), yHi(SlabXY(m_maxY[k] + pad));
                const int zLo(SlabZ(m_minZ[k] - pad)), zHi(SlabZ(m_maxZ[k] + pad));

                for (int s = xLo; s <= xHi; ++s)
                    m_xSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
                for (int s = yLo; s <= yHi; ++s)
                    m_ySlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
                for (int s = zLo; s <= zHi; ++s)
                    m_zSlabs[static_cast<std::size_t>(s) * m_nWords + w] |= bit;
            }
        }
    };

    struct NeutralGateCuts
    {
        float           m_exactDistCut;
        float           m_boolHitCut;
        unsigned int    m_cutNLayers;
        float           m_cutConeFraction1;
        bool            m_canSkipFarHits;
    };

    inline bool EvaluateNeutralGates3To5(const Pandora &pandora, const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const NeutralClusterContact::Parameters &params, const float close1Sq, const float close2Sq, const float maxCut,
        const float aabbDistSq, const float centreSep, const NeutralGateCuts &gateCuts,
        NeutralClusterContact &outContact, bool &alreadyPassedContactCuts)
    {
        if (!FastClusterGeom::PassesCosOpeningAngleCut(dGeom, pGeom, params.m_minCosOpeningAngle))
            return false;

        const float boolHitCut(gateCuts.m_boolHitCut);

        if (gateCuts.m_canSkipFarHits && (boolHitCut < maxCut))
        {
            const float boolSafeSq = ((boolHitCut * boolHitCut) * 1.0002f) + 1.e-2f;
            float distanceToClosestHit(std::numeric_limits<float>::max());
            float closeHitFraction1(0.f), closeHitFraction2(0.f);

            if (aabbDistSq <= boolSafeSq)
            {
                if (FastClusterGeom::ComputeCloseHitsWithinCut(dGeom, pGeom, close1Sq, close2Sq, boolHitCut,
                        distanceToClosestHit, closeHitFraction1, closeHitFraction2))
                {
                    unsigned int nContactLayers(0U);
                    float contactFraction(0.f);
                    FastClusterGeom::ComputeContactDetailsFast(dGeom, pGeom, params.m_distanceThreshold, nContactLayers, contactFraction);

                    float coneFraction1(0.f), coneFraction2(0.f), coneFraction3(0.f);
                    FastClusterGeom::ComputeThreeConesFast(pandora, dGeom, pGeom,
                        params.m_coneCosineHalfAngle1, params.m_coneCosineHalfAngle2, params.m_coneCosineHalfAngle3,
                        coneFraction1, coneFraction2, coneFraction3);

                    outContact = NeutralClusterContact(dGeom.m_pCluster, pGeom.m_pCluster,
                        nContactLayers, contactFraction, coneFraction1, coneFraction2, coneFraction3,
                        closeHitFraction1, closeHitFraction2, distanceToClosestHit);
                    alreadyPassedContactCuts = false;
                    return true;
                }
            }
            else if (0U == dGeom.m_nHits)
            {
                throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);
            }

            // Proven: distanceToClosestHit > boolHitCut, closeHitFraction1 == 0, closeHitFraction2 == 0
            unsigned int nContactLayers(0U);
            float contactFraction(0.f);
            FastClusterGeom::ComputeContactDetailsFast(dGeom, pGeom, params.m_distanceThreshold, nContactLayers, contactFraction);

            float coneFraction1(0.f), coneFraction2(0.f), coneFraction3(0.f);
            FastClusterGeom::ComputeThreeConesFast(pandora, dGeom, pGeom,
                params.m_coneCosineHalfAngle1, params.m_coneCosineHalfAngle2, params.m_coneCosineHalfAngle3,
                coneFraction1, coneFraction2, coneFraction3);

            if (!((nContactLayers > gateCuts.m_cutNLayers) || (coneFraction1 > gateCuts.m_cutConeFraction1)))
                return false;

            if (!FastClusterGeom::HasHitPairWithinMaxCut(dGeom, pGeom, centreSep, maxCut))
                return false;

            outContact = NeutralClusterContact(dGeom.m_pCluster, pGeom.m_pCluster,
                nContactLayers, contactFraction, coneFraction1, coneFraction2, coneFraction3,
                0.f, 0.f, maxCut);
            alreadyPassedContactCuts = true;
            return true;
        }

        float distanceToClosestHit(std::numeric_limits<float>::max());
        float closeHitFraction1(0.f), closeHitFraction2(0.f);
        if (!FastClusterGeom::ComputeHitDistanceBoundedTwoStage(dGeom, pGeom, close1Sq, close2Sq,
                gateCuts.m_exactDistCut, boolHitCut, maxCut,
                distanceToClosestHit, closeHitFraction1, closeHitFraction2))
        {
            return false;
        }

        unsigned int nContactLayers(0U);
        float contactFraction(0.f);
        FastClusterGeom::ComputeContactDetailsFast(dGeom, pGeom, params.m_distanceThreshold, nContactLayers, contactFraction);

        float coneFraction1(0.f), coneFraction2(0.f), coneFraction3(0.f);
        FastClusterGeom::ComputeThreeConesFast(pandora, dGeom, pGeom,
            params.m_coneCosineHalfAngle1, params.m_coneCosineHalfAngle2, params.m_coneCosineHalfAngle3,
            coneFraction1, coneFraction2, coneFraction3);

        outContact = NeutralClusterContact(dGeom.m_pCluster, pGeom.m_pCluster,
            nContactLayers, contactFraction, coneFraction1, coneFraction2, coneFraction3,
            closeHitFraction1, closeHitFraction2, distanceToClosestHit);
        alreadyPassedContactCuts = false;
        return true;
    }
} // anonymous namespace

NeutralFragmentRemovalAlgorithm::NeutralFragmentRemovalAlgorithm() :
    m_nMaxPasses(200),
    m_minDaughterCaloHits(5),
    m_minDaughterHadronicEnergy(0.025f),
    m_photonLikeMaxInnerLayer(10),
    m_photonLikeMinDCosR(0.5f),
    m_photonLikeMaxShowerStart(5.f),
    m_photonLikeMaxProfileDiscrepancy(0.75f),
    m_contactCutMaxDistance(500.f),
    m_contactCutNLayers(2),
    m_contactCutConeFraction1(0.5f),
    m_contactCutCloseHitFraction1(0.5f),
    m_contactCutCloseHitFraction2(0.5f),
    m_contactCutNearbyDistance(100.f),
    m_contactCutNearbyCloseHitFraction2(0.25f),
    m_contactEvidenceNLayers1(10),
    m_contactEvidenceNLayers2(4),
    m_contactEvidenceNLayers3(1),
    m_contactEvidence1(2.f),
    m_contactEvidence2(1.f),
    m_contactEvidence3(0.5f),
    m_coneEvidenceFraction1(0.5f),
    m_coneEvidenceFineGranularityMultiplier(0.5f),
    m_distanceEvidence1(100.f),
    m_distanceEvidence1d(100.f),
    m_distanceEvidenceCloseFraction1Multiplier(1.f),
    m_distanceEvidenceCloseFraction2Multiplier(2.f),
    m_contactWeight(1.f),
    m_coneWeight(1.f),
    m_distanceWeight(1.f),
    m_minEvidence(2.f)
{
    m_contactParameters.m_coneCosineHalfAngle1 = 0.9f;
    m_contactParameters.m_coneCosineHalfAngle2 = 0.95f;
    m_contactParameters.m_coneCosineHalfAngle3 = 0.985f;
    m_contactParameters.m_closeHitDistance1 = 100.f;
    m_contactParameters.m_closeHitDistance2 = 50.f;
    m_contactParameters.m_minCosOpeningAngle = 0.5f;
    m_contactParameters.m_distanceThreshold = 2.f;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode NeutralFragmentRemovalAlgorithm::Run()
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
    std::vector<std::vector<FastNeutralContact> > contactsByDaughter(nInit);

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
        const bool validP(!hasTracks && !pCluster->PassPhotonId(pandora));
        const unsigned int nHits(pCluster->GetNCaloHits());
        const bool validD(!hasTracks &&
            ((0U == nHits) ?
                (!this->IsPhotonLike(pCluster) && (0U >= m_minDaughterCaloHits) && (pCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy)) :
                ((nHits >= m_minDaughterCaloHits) && (pCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy) && !this->IsPhotonLike(pCluster))));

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
    const float cutoffSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 1.0001f + 1.e-3f) : std::numeric_limits<float>::max();
    const float lowerMaxCutSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 0.99999f) : std::numeric_limits<float>::max();
    const float close1Sq(m_contactParameters.m_closeHitDistance1 * m_contactParameters.m_closeHitDistance1);
    const float close2Sq(m_contactParameters.m_closeHitDistance2 * m_contactParameters.m_closeHitDistance2);

    NeutralGateCuts gateCuts;
    gateCuts.m_exactDistCut = std::max(m_distanceEvidence1,
        std::max(m_contactParameters.m_closeHitDistance1, m_contactParameters.m_closeHitDistance2));
    gateCuts.m_boolHitCut = (m_contactCutNearbyCloseHitFraction2 < 0.f) ?
        std::max(gateCuts.m_exactDistCut, m_contactCutNearbyDistance) : gateCuts.m_exactDistCut;
    gateCuts.m_cutNLayers = m_contactCutNLayers;
    gateCuts.m_cutConeFraction1 = m_contactCutConeFraction1;
    gateCuts.m_canSkipFarHits = (m_contactCutCloseHitFraction1 >= 0.f) && (m_contactCutCloseHitFraction2 >= 0.f);

    ParentSoATable parentTable;
    parentTable.Rebuild(nInit, alive, isValidParent, geoms, singleAxisCut);
    bool parentTableDirty(false);

    auto evalDaughterFull = [&](const int d, std::vector<FastNeutralContact> &outContacts)
    {
        outContacts.clear();

        const std::size_t nP(parentTable.m_cid.size());
        if (0U == nP)
            return;

        const FastClusterGeom &dGeom(geoms[d]);
        const float dMinX(dGeom.m_minX), dMaxX(dGeom.m_maxX);
        const float dMinY(dGeom.m_minY), dMaxY(dGeom.m_maxY);
        const float dMinZ(dGeom.m_minZ), dMaxZ(dGeom.m_maxZ);
        const float dCx(dGeom.m_sphereCentre.GetX());
        const float dCy(dGeom.m_sphereCentre.GetY());
        const float dCz(dGeom.m_sphereCentre.GetZ());
        const float dRad(dGeom.m_sphereRadius);

        const int *const pCid(&parentTable.m_cid[0]);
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
        const float minCosSafe((m_contactParameters.m_minCosOpeningAngle * 0.9995f) - 1.e-4f);
        if ((dGeom.m_nHits > 0U) && (m_contactParameters.m_minCosOpeningAngle > -0.999f) && (m_contactParameters.m_minCosOpeningAngle <= 1.f))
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

        const std::size_t nWords(parentTable.m_nWords);
        const bool useGrid(parentTable.m_useGrid);
        const int xLo(useGrid ? ParentSoATable::SlabXY(dMinX) : 0);
        const int xHi(useGrid ? ParentSoATable::SlabXY(dMaxX) : 0);
        const int yLo(useGrid ? ParentSoATable::SlabXY(dMinY) : 0);
        const int yHi(useGrid ? ParentSoATable::SlabXY(dMaxY) : 0);
        const int zLo(useGrid ? ParentSoATable::SlabZ(dMinZ) : 0);
        const int zHi(useGrid ? ParentSoATable::SlabZ(dMaxZ) : 0);
        const uint64_t *const xSlabs(useGrid ? &parentTable.m_xSlabs[0] : nullptr);
        const uint64_t *const ySlabs(useGrid ? &parentTable.m_ySlabs[0] : nullptr);
        const uint64_t *const zSlabs(useGrid ? &parentTable.m_zSlabs[0] : nullptr);

        NeutralClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);

        for (std::size_t w = 0U; w < nWords; ++w)
        {
            uint64_t mask(0ULL);
            if (useGrid)
            {
                uint64_t mx(xSlabs[static_cast<std::size_t>(xLo) * nWords + w]);
                for (int s = xLo + 1; s <= xHi; ++s)
                    mx |= xSlabs[static_cast<std::size_t>(s) * nWords + w];

                uint64_t my(ySlabs[static_cast<std::size_t>(yLo) * nWords + w]);
                for (int s = yLo + 1; s <= yHi; ++s)
                    my |= ySlabs[static_cast<std::size_t>(s) * nWords + w];

                uint64_t mz(zSlabs[static_cast<std::size_t>(zLo) * nWords + w]);
                for (int s = zLo + 1; s <= zHi; ++s)
                    mz |= zSlabs[static_cast<std::size_t>(s) * nWords + w];

                mask = mx & my & mz;
            }
            else
            {
                const std::size_t rem(nP - (w << 6U));
                mask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
            }

            while (0ULL != mask)
            {
                const int bit(__builtin_ctzll(mask));
                mask &= (mask - 1ULL);
                const std::size_t k((w << 6U) + static_cast<std::size_t>(bit));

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

                const int q(pCid[k]);
                if (q == d)
                    continue;

                if (dDirUnit && (0U != pDirUnit[k]) &&
                    ((((dDirX * pDirX[k]) + (dDirY * pDirY[k])) + (dDirZ * pDirZ[k])) < minCosSafe))
                {
                    continue;
                }

                const float sdx(dCx - pCx[k]);
                const float sdy(dCy - pCy[k]);
                const float sdz(dCz - pCz[k]);
                const float centreSep(std::sqrt(((sdx * sdx) + (sdy * sdy)) + (sdz * sdz)));
                if ((centreSep - dRad - pRad[k]) > maxCut)
                    continue;

                bool alreadyPassedCuts(false);
                if (!EvaluateNeutralGates3To5(pandora, dGeom, geoms[q], m_contactParameters, close1Sq, close2Sq, maxCut,
                        aabbDistSq, centreSep, gateCuts, candidate, alreadyPassedCuts))
                {
                    continue;
                }

                if (alreadyPassedCuts || this->PassesClusterContactCuts(candidate))
                {
                    outContacts.push_back(FastNeutralContact{q, this->GetEvidenceForMerge(candidate)});
                }
            }
        }
    };

    auto scoreDaughter = [&](const int d)
    {
        const std::vector<FastNeutralContact> &cVec(contactsByDaughter[d]);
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

        const FastNeutralContact *const cPtr(&cVec[0]);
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

    std::vector<FastNeutralContact> scratchContacts;
    std::vector<FastNeutralContact> newContacts;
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
            NeutralClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);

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
                    if (parentTableDirty)
                    {
                        parentTable.Rebuild(nInit, alive, isValidParent, geoms, singleAxisCut);
                        parentTableDirty = false;
                    }

                    evalDaughterFull(d, scratchContacts);
                    contactsByDaughter[d].swap(scratchContacts);
                    scoreDaughter(d);
                    lastEvalPass[d] = passIdx;
                    continue;
                }

                // Incremental evaluation against dirty parents modified at pass >= last
                newContacts.clear();
                const FastClusterGeom &dGeom(geoms[d]);

                for (std::size_t mIdx = 0U, nMod = modifiedCids.size(); mIdx < nMod; ++mIdx)
                {
                    const int q(modifiedCids[mIdx]);
                    if ((q == d) || !alive[q] || !isValidParent[q] || (lastModifiedPass[q] < last))
                        continue;

                    const FastClusterGeom &pGeom(geoms[q]);
                    const float aabbDistSq = FastClusterGeom::BoxBoxDistSq(
                        dGeom.m_minX, dGeom.m_minY, dGeom.m_minZ, dGeom.m_maxX, dGeom.m_maxY, dGeom.m_maxZ,
                        pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);
                    if (aabbDistSq > cutoffSq)
                        continue;
                    if ((aabbDistSq > lowerMaxCutSq) && (std::sqrt(aabbDistSq) > maxCut))
                        continue;

                    const float centreSep(std::sqrt(dGeom.m_sphereCentre.GetDistanceSquared(pGeom.m_sphereCentre)));
                    if ((centreSep - dGeom.m_sphereRadius - pGeom.m_sphereRadius) > maxCut)
                        continue;

                    bool alreadyPassedCuts(false);
                    if (!EvaluateNeutralGates3To5(pandora, dGeom, pGeom, m_contactParameters, close1Sq, close2Sq, maxCut,
                            aabbDistSq, centreSep, gateCuts, candidate, alreadyPassedCuts))
                    {
                        continue;
                    }

                    if (alreadyPassedCuts || this->PassesClusterContactCuts(candidate))
                    {
                        newContacts.push_back(FastNeutralContact{q, this->GetEvidenceForMerge(candidate)});
                    }
                }

                // Merge kept old contacts (alive && lastModifiedPass < last) with newContacts in ascending cid order
                std::vector<FastNeutralContact> &oldContacts(contactsByDaughter[d]);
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

        // Tournament across sortedDaughterCids in exact NHits order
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
            const std::vector<FastNeutralContact> &delContacts(contactsByDaughter[bestDaughterCid]);
            for (std::size_t k = 0U, nK = delContacts.size(); k < nK; ++k)
            {
                const int pCid(delContacts[k].m_parentCid);
                if (affectedStamp[pCid] != passIdx)
                {
                    affectedStamp[pCid] = passIdx;
                    affectedCids.push_back(pCid);
                }
            }

            for (std::size_t sIdx = 0U, nSD = sortedDaughterCids.size(); sIdx < nSD; ++sIdx)
            {
                const int d(sortedDaughterCids[sIdx]);
                if ((d == bestDaughterCid) || !alive[d])
                    continue;

                const std::vector<FastNeutralContact> &cVec(contactsByDaughter[d]);
                if (cVec.empty())
                    continue;

                const FastNeutralContact *const cPtr(&cVec[0]);
                const std::size_t nC(cVec.size());
                for (std::size_t k = 0U; k < nC; ++k)
                {
                    const int pCid(cPtr[k].m_parentCid);
                    if ((pCid == bestParentCid) || (pCid == bestDaughterCid))
                    {
                        if (affectedStamp[d] != passIdx)
                        {
                            affectedStamp[d] = passIdx;
                            affectedCids.push_back(d);
                        }
                        break;
                    }
                }
            }
            std::sort(affectedCids.begin(), affectedCids.end());

            contactsByDaughter[bestDaughterCid].clear();
            dHasBest[bestDaughterCid] = 0U;
            alive[bestDaughterCid] = 0U;
            shouldRecalculate = true;

            const Cluster *const pBestParentCluster(clusters[bestParentCid]);
            const Cluster *const pBestDaughterCluster(clusters[bestDaughterCid]);

            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster,
                pBestDaughterCluster));

            const bool wasValidD(0U != isValidDaughter[bestParentCid]);
            const bool hasTracks(!pBestParentCluster->GetAssociatedTrackList().empty());
            const bool validP(!hasTracks && !pBestParentCluster->PassPhotonId(pandora));
            const unsigned int nHitsP(pBestParentCluster->GetNCaloHits());
            const bool validD(!hasTracks &&
                ((0U == nHitsP) ?
                    (!this->IsPhotonLike(pBestParentCluster) && (0U >= m_minDaughterCaloHits) && (pBestParentCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy)) :
                    ((nHitsP >= m_minDaughterCaloHits) && (pBestParentCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy) && !this->IsPhotonLike(pBestParentCluster))));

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

            lastModifiedPass[bestParentCid] = passIdx;
            lastEvalPass[bestParentCid] = 0;
            parentTableDirty = true;

            std::vector<int>::iterator modPos = std::lower_bound(modifiedCids.begin(), modifiedCids.end(), bestParentCid);
            if ((modifiedCids.end() == modPos) || (*modPos != bestParentCid))
                modifiedCids.insert(modPos, bestParentCid);
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode NeutralFragmentRemovalAlgorithm::GetNeutralClusterContactMap(bool &isFirstPass, const ClusterSet &affectedClusters,
    NeutralClusterContactMap &neutralClusterContactMap) const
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

            NeutralClusterContactMap::iterator pastEntryIter = neutralClusterContactMap.find(pDaughterCluster);

            if (neutralClusterContactMap.end() != pastEntryIter)
                neutralClusterContactMap.erase(pastEntryIter);
        }

        if (!pDaughterCluster->GetAssociatedTrackList().empty() || this->IsPhotonLike(pDaughterCluster))
            continue;

        if ((pDaughterCluster->GetNCaloHits() < m_minDaughterCaloHits) || (pDaughterCluster->GetHadronicEnergy() < m_minDaughterHadronicEnergy))
            continue;

        for (ClusterList::const_iterator iterJ = pClusterList->begin(), iterJEnd = pClusterList->end(); iterJ != iterJEnd; ++iterJ)
        {
            const Cluster *const pParentCluster = *iterJ;

            if (pDaughterCluster == pParentCluster)
                continue;

            if (!pParentCluster->GetAssociatedTrackList().empty() || pParentCluster->PassPhotonId(this->GetPandora()))
                continue;

            const NeutralClusterContact neutralClusterContact(this->GetPandora(), pDaughterCluster, pParentCluster, m_contactParameters);

            if (this->PassesClusterContactCuts(neutralClusterContact))
                neutralClusterContactMap[pDaughterCluster].push_back(neutralClusterContact);
        }
    }
    isFirstPass = false;

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool NeutralFragmentRemovalAlgorithm::IsPhotonLike(const Cluster *const pDaughterCluster) const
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

bool NeutralFragmentRemovalAlgorithm::PassesClusterContactCuts(const NeutralClusterContact &neutralClusterContact) const
{
    if (neutralClusterContact.GetDistanceToClosestHit() > m_contactCutMaxDistance)
        return false;

    if ((neutralClusterContact.GetNContactLayers() > m_contactCutNLayers) ||
        (neutralClusterContact.GetConeFraction1() > m_contactCutConeFraction1) ||
        (neutralClusterContact.GetCloseHitFraction1() > m_contactCutCloseHitFraction1) ||
        (neutralClusterContact.GetCloseHitFraction2() > m_contactCutCloseHitFraction2))
    {
        return true;
    }

    return ((neutralClusterContact.GetDistanceToClosestHit() < m_contactCutNearbyDistance) &&
        (neutralClusterContact.GetCloseHitFraction2() > m_contactCutNearbyCloseHitFraction2));
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode NeutralFragmentRemovalAlgorithm::GetClusterMergingCandidates(const NeutralClusterContactMap &neutralClusterContactMap, const Cluster *&pBestParentCluster,
    const Cluster *&pBestDaughterCluster) const
{
    float highestEvidence(m_minEvidence);
    float highestEvidenceParentEnergy(0.);

    ClusterList clusterList;
    for (const auto &mapEntry : neutralClusterContactMap) clusterList.push_back(mapEntry.first);
    clusterList.sort(SortingHelper::SortClustersByNHits);

    for (const Cluster *const pDaughterCluster : clusterList)
    {
        const NeutralClusterContactVector &contactVector(neutralClusterContactMap.at(pDaughterCluster));

        for (const NeutralClusterContact &neutralClusterContact : contactVector)
        {
            if (pDaughterCluster != neutralClusterContact.GetDaughterCluster())
                throw StatusCodeException(STATUS_CODE_FAILURE);

            const float evidence(this->GetEvidenceForMerge(neutralClusterContact));

            const float parentEnergy(neutralClusterContact.GetParentCluster()->GetHadronicEnergy());

            if ((evidence > highestEvidence) || ((evidence == highestEvidence) && (parentEnergy > highestEvidenceParentEnergy)))
            {
                highestEvidence = evidence;
                pBestDaughterCluster = pDaughterCluster;
                pBestParentCluster = neutralClusterContact.GetParentCluster();
                highestEvidenceParentEnergy = parentEnergy;
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float NeutralFragmentRemovalAlgorithm::GetEvidenceForMerge(const NeutralClusterContact &neutralClusterContact) const
{
    // Calculate a measure of the evidence that the daughter candidate cluster is a fragment of the parent candidate cluster:

    // 1. Layers in contact
    float contactEvidence(0.f);
    if (neutralClusterContact.GetNContactLayers() > m_contactEvidenceNLayers1)
    {
        contactEvidence = m_contactEvidence1;
    }
    else if (neutralClusterContact.GetNContactLayers() > m_contactEvidenceNLayers2)
    {
        contactEvidence = m_contactEvidence2;
    }
    else if (neutralClusterContact.GetNContactLayers() > m_contactEvidenceNLayers3)
    {
        contactEvidence = m_contactEvidence3;
    }
    contactEvidence *= (1.f + neutralClusterContact.GetContactFraction());

    // 2. Cone extrapolation
    float coneEvidence(0.f);
    if (neutralClusterContact.GetConeFraction1() > m_coneEvidenceFraction1)
    {
        coneEvidence = neutralClusterContact.GetConeFraction1() + neutralClusterContact.GetConeFraction2() + neutralClusterContact.GetConeFraction3();

        if (PandoraContentApi::GetGeometry(*this)->GetHitTypeGranularity(neutralClusterContact.GetDaughterCluster()->GetInnerLayerHitType()) <= FINE)
            coneEvidence *= m_coneEvidenceFineGranularityMultiplier;
    }

    // 3. Distance of closest approach
    float distanceEvidence(0.f);
    if (neutralClusterContact.GetDistanceToClosestHit() < m_distanceEvidence1)
    {
        distanceEvidence = (m_distanceEvidence1 - neutralClusterContact.GetDistanceToClosestHit()) / m_distanceEvidence1d;
        distanceEvidence += m_distanceEvidenceCloseFraction1Multiplier * neutralClusterContact.GetCloseHitFraction1();
        distanceEvidence += m_distanceEvidenceCloseFraction2Multiplier * neutralClusterContact.GetCloseHitFraction2();
    }

    return ((m_contactWeight * contactEvidence) + (m_coneWeight * coneEvidence) + (m_distanceWeight * distanceEvidence));
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode NeutralFragmentRemovalAlgorithm::GetAffectedClusters(const NeutralClusterContactMap &neutralClusterContactMap, const Cluster *const pBestParentCluster,
    const Cluster *const pBestDaughterCluster, ClusterSet &affectedClusters) const
{
    if (neutralClusterContactMap.end() == neutralClusterContactMap.find(pBestDaughterCluster))
        return STATUS_CODE_FAILURE;

    affectedClusters.clear();
    for (NeutralClusterContactMap::const_iterator iterI = neutralClusterContactMap.begin(), iterIEnd = neutralClusterContactMap.end(); iterI != iterIEnd; ++iterI)
    {
        // Store addresses of all clusters that were in contact with the newly deleted daughter cluster
        if (iterI->first == pBestDaughterCluster)
        {
            for (NeutralClusterContactVector::const_iterator iterJ = iterI->second.begin(), iterJEnd = iterI->second.end(); iterJ != iterJEnd; ++iterJ)
            {
                affectedClusters.insert(iterJ->GetParentCluster());
            }
            continue;
        }

        // Also store addresses of all clusters that contained either the parent or daughter clusters in their own NeutralClusterContactVectors
        for (NeutralClusterContactVector::const_iterator iterJ = iterI->second.begin(), iterJEnd = iterI->second.end(); iterJ != iterJEnd; ++iterJ)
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
//------------------------------------------------------------------------------------------------------------------------------------------

NeutralClusterContact::NeutralClusterContact(const Pandora &pandora, const Cluster *const pDaughterCluster, const Cluster *const pParentCluster,
        const Parameters &parameters) :
    ClusterContact(pandora, pDaughterCluster, pParentCluster, parameters),
    m_coneFraction2(FragmentRemovalHelper::GetFractionOfHitsInCone(pandora, pDaughterCluster, pParentCluster, parameters.m_coneCosineHalfAngle2)),
    m_coneFraction3(FragmentRemovalHelper::GetFractionOfHitsInCone(pandora, pDaughterCluster, pParentCluster, parameters.m_coneCosineHalfAngle3))
{
}

//------------------------------------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode NeutralFragmentRemovalAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    // Cluster contact parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeCosineHalfAngle1", m_contactParameters.m_coneCosineHalfAngle1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeCosineHalfAngle2", m_contactParameters.m_coneCosineHalfAngle2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeCosineHalfAngle3", m_contactParameters.m_coneCosineHalfAngle3));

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

    // Initial daughter cluster selection
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDaughterCaloHits", m_minDaughterCaloHits));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDaughterHadronicEnergy", m_minDaughterHadronicEnergy));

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

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutNearbyDistance", m_contactCutNearbyDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutNearbyCloseHitFraction2", m_contactCutNearbyCloseHitFraction2));

    // Total evidence: Contact evidence
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactEvidenceNLayers1", m_contactEvidenceNLayers1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactEvidenceNLayers2", m_contactEvidenceNLayers2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactEvidenceNLayers3", m_contactEvidenceNLayers3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactEvidence1", m_contactEvidence1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactEvidence2", m_contactEvidence2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactEvidence3", m_contactEvidence3));

    // Cone evidence
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeEvidenceFraction1", m_coneEvidenceFraction1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeEvidenceFineGranularityMultiplier", m_coneEvidenceFineGranularityMultiplier));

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
