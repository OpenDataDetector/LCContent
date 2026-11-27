/**
 *  @file   LCContent/src/LCFragmentRemoval/MainFragmentRemovalAlgorithm.cc
 * 
 *  @brief  Implementation of the main fragment removal algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCFragmentRemoval/MainFragmentRemovalAlgorithm.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/FastClusterGeom.h"
#include "LCHelpers/ReclusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
    struct CachedTrackHelix
    {
        FastClusterGeom::HelixTrackConsts   m_tc;
        float                               m_calZ;
        float                               m_momZ;
        float                               m_pxy;
        bool                                m_zeroMomZ;

        CachedTrackHelix() :
            m_calZ(0.f),
            m_momZ(1.f),
            m_pxy(0.f),
            m_zeroMomZ(false)
        {
        }

        CachedTrackHelix(const Helix &helix, const float calZ, const float phi0Ref, const float momZ, const float pxy, const bool zeroMomZ) :
            m_calZ(calZ),
            m_momZ(momZ),
            m_pxy(pxy),
            m_zeroMomZ(zeroMomZ)
        {
            m_tc.Init(helix, phi0Ref);
        }
    };

    struct CachedParentTracks
    {
        bool                            m_ready;
        bool                            m_mipReady;
        unsigned int                    m_nTracks;
        float                           m_trackEnergySum;
        float                           m_mipFraction;
        CachedTrackHelix                m_firstTrack;
        std::vector<CachedTrackHelix>   m_extraTracks;

        CachedParentTracks() :
            m_ready(false),
            m_mipReady(false),
            m_nTracks(0U),
            m_trackEnergySum(0.f),
            m_mipFraction(0.f)
        {
        }
    };

    struct DaughterHelixState
    {
        uint8_t                             m_ready;
        float                               m_innerZ;
        FastClusterGeom::HelixLayerWindow   m_win;

        DaughterHelixState() :
            m_ready(0U),
            m_innerZ(0.f)
        {
        }
    };

    struct FastChargedContact
    {
        int     m_parentCid;
        float   m_parentTrackEnergy;
        float   m_totalEvidence;
    };

    struct CachedDaughterScoreProps
    {
        float   m_layerCorrection;
        float   m_angularCorrection;
        float   m_energyCorrection;
        float   m_photonCorrection;
        float   m_lowEnergyCorrection;
    };

    struct MfrParentSoATable
    {
        enum { N_SLABS = 64 };

        int                     m_nInit;
        std::size_t             m_nWords;
        bool                    m_useGrid;
        float                   m_pad;
        std::vector<uint64_t>   m_validBits;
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
        std::vector<uint64_t>   m_xSlabs;
        std::vector<uint64_t>   m_ySlabs;
        std::vector<uint64_t>   m_zSlabs;

        MfrParentSoATable() :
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

    inline void EnsureParentTracksBuilt(const Cluster *const pParentCluster, const float bField, CachedParentTracks &pTracks)
    {
        if (pTracks.m_ready)
            return;

        float trackEnergySum(0.f);
        const TrackList &parentTrackList(pParentCluster->GetAssociatedTrackList());
        pTracks.m_extraTracks.clear();
        const std::size_t nList(parentTrackList.size());
        if (nList > 1U)
            pTracks.m_extraTracks.reserve(nList - 1U);

        unsigned int idx(0U);
        for (TrackList::const_iterator iter = parentTrackList.begin(), iterEnd = parentTrackList.end(); iter != iterEnd; ++iter, ++idx)
        {
            const Track *const pTrack(*iter);
            trackEnergySum += pTrack->GetEnergyAtDca();
            const CartesianVector &calPos(pTrack->GetTrackStateAtCalorimeter().GetPosition());
            const Helix helix(calPos, pTrack->GetTrackStateAtCalorimeter().GetMomentum(), pTrack->GetCharge(), bField);
            const CartesianVector &refPt(helix.GetReferencePoint());
            const float phi0Ref(std::atan2(refPt.GetY() - helix.GetYCentre(), refPt.GetX() - helix.GetXCentre()));
            const float momZ(helix.GetMomentum().GetZ());
            CachedTrackHelix item(
                helix,
                calPos.GetZ(),
                phi0Ref,
                momZ,
                helix.GetPxy(),
                (std::fabs(momZ) < std::numeric_limits<float>::epsilon()));

            if (0U == idx)
                pTracks.m_firstTrack = item;
            else
                pTracks.m_extraTracks.push_back(item);
        }

        pTracks.m_nTracks = idx;
        pTracks.m_trackEnergySum = trackEnergySum;
        pTracks.m_ready = true;
    }

    inline unsigned int GetNLayersCrossedFast(const PseudoLayerPlugin *const pPseudoLayerPlugin,
        const CachedTrackHelix &trk, const float zEnd, const unsigned int maxLayersCrossed)
    {
        const float zStart(trk.m_calZ);
        const float deltaZ((zEnd - zStart) / 100.f);

        if (std::fabs(deltaZ) < 0.001f)
            return 0U;

        if (trk.m_zeroMomZ)
            throw StatusCodeException(STATUS_CODE_NOT_FOUND);

        const float refZ(trk.m_tc.m_refZ);
        const float momZ(trk.m_momZ);
        const float phi0Ref(trk.m_tc.m_phi0Ref);
        const float chargePxy(trk.m_tc.m_charge * trk.m_pxy);
        const float radius(trk.m_tc.m_radius);
        const float xCentre(trk.m_tc.m_xCentre);
        const float yCentre(trk.m_tc.m_yCentre);

        const float genericTimeStart((zStart - refZ) / momZ);
        const float phiStart(phi0Ref - ((chargePxy * genericTimeStart) / radius));
        CartesianVector intersectionPoint(xCentre + (radius * std::cos(phiStart)), yCentre + (radius * std::sin(phiStart)), zStart);

        const unsigned int MAX_LAYER(std::numeric_limits<unsigned int>::max());
        unsigned int startLayer(MAX_LAYER);

        try
        {
            startLayer = pPseudoLayerPlugin->GetPseudoLayer(intersectionPoint);
        }
        catch (StatusCodeException &)
        {
            return MAX_LAYER;
        }

        unsigned int currentLayer(startLayer), layerCount(0U);
        const double zLimit(std::fabs(static_cast<double>(zEnd) + (0.5 * static_cast<double>(deltaZ))));

        if (static_cast<double>(std::fabs(zStart)) < zLimit)
        {
            for (float z = zStart + deltaZ; static_cast<double>(std::fabs(z)) < zLimit; z += deltaZ)
            {
                const float genericTime((z - refZ) / momZ);
                const float phi(phi0Ref - ((chargePxy * genericTime) / radius));
                intersectionPoint.SetValues(xCentre + (radius * std::cos(phi)), yCentre + (radius * std::sin(phi)), z);

                try
                {
                    const unsigned int iLayer(pPseudoLayerPlugin->GetPseudoLayer(intersectionPoint));
                    if (iLayer != currentLayer)
                    {
                        layerCount += ((iLayer > currentLayer) ? (iLayer - currentLayer) : (currentLayer - iLayer));
                        if (layerCount > maxLayersCrossed)
                            return layerCount;
                        currentLayer = iLayer;
                    }
                }
                catch (StatusCodeException &)
                {
                    continue;
                }
            }
        }

        return layerCount;
    }

    inline void EnsureDaughterHelixReady(const FastClusterGeom &dGeom,
        const ChargedClusterContact::Parameters &params, DaughterHelixState &dState)
    {
        if (!dState.m_ready)
        {
            dState.m_innerZ = dGeom.m_pCluster->GetCentroid(dGeom.m_innerLayer).GetZ();
            dState.m_win.Build(dGeom, params.m_helixComparisonStartOffset, params.m_nHelixComparisonLayers);
            dState.m_ready = 1U;
        }
    }

    inline void ClusterHelixComparisonFast(const PseudoLayerPlugin *const pPseudoLayerPlugin,
        const FastClusterGeom &dGeom, DaughterHelixState &dState,
        const FastClusterGeom &pGeom, CachedParentTracks &pTracks, const float bField,
        const ChargedClusterContact::Parameters &params, const float helixActiveCut,
        float &parentTrackEnergy, float &meanDistanceOut, float &closestDistanceOut)
    {
        EnsureDaughterHelixReady(dGeom, params, dState);
        const Cluster *const pParentCluster(pGeom.m_pCluster);
        EnsureParentTracksBuilt(pParentCluster, bField, pTracks);

        float bestMeanDist(std::numeric_limits<float>::max());
        float bestClosestDist(std::numeric_limits<float>::max());

        const float clusterZPosition(dState.m_innerZ);
        const float maxAbsTrkZ(std::fabs(clusterZPosition) + params.m_maxTrackClusterDeltaZ);
        const FastClusterGeom::HelixLayerWindow &dWin(dState.m_win);

        bool windowModeReady(dWin.m_coversAllLayers);
        bool useDefaultWin(dWin.m_coversAllLayers);
        unsigned int mipEndLayer(0U);

        const unsigned int nT(pTracks.m_nTracks);
        for (unsigned int tIdx = 0U; tIdx < nT; ++tIdx)
        {
            const CachedTrackHelix &trk((0U == tIdx) ? pTracks.m_firstTrack : pTracks.m_extraTracks[tIdx - 1U]);
            const float trackCalorimeterZPosition(trk.m_calZ);

            if ((std::fabs(trackCalorimeterZPosition) > maxAbsTrkZ) ||
                ((trackCalorimeterZPosition * clusterZPosition) < 0.f))
            {
                continue;
            }

            if (trk.m_zeroMomZ && (std::fabs((clusterZPosition - trackCalorimeterZPosition) / 100.f) >= 0.001f))
                throw StatusCodeException(STATUS_CODE_NOT_FOUND);

            if (!windowModeReady)
            {
                if (!pTracks.m_mipReady)
                {
                    pTracks.m_mipFraction = pParentCluster->GetMipFraction();
                    pTracks.m_mipReady = true;
                }
                const bool passMipFractionCut((pTracks.m_mipFraction - params.m_helixComparisonMipFractionCut) > std::numeric_limits<float>::epsilon());
                if (!passMipFractionCut)
                {
                    useDefaultWin = true;
                }
                else
                {
                    mipEndLayer = std::max(dGeom.m_innerLayer + params.m_helixComparisonStartOffset,
                        pGeom.m_outerLayer + params.m_helixComparisonStartOffsetMip);
                    useDefaultWin = (dGeom.m_outerLayer <= mipEndLayer) && dWin.m_coversAllLayers;
                }
                windowModeReady = true;
            }

            const float curCut = (bestClosestDist < helixActiveCut) ? bestClosestDist : helixActiveCut;
            float meanDistanceToHelix(std::numeric_limits<float>::max());
            float closestDistanceToHelix(std::numeric_limits<float>::max());

            const StatusCode distStatus = useDefaultWin ?
                FastClusterGeom::ComputeClusterHelixDistanceWindowFast(dGeom, dWin, trk.m_tc, curCut,
                    closestDistanceToHelix, meanDistanceToHelix) :
                FastClusterGeom::ComputeClusterHelixDistanceFastBounded(dGeom, trk.m_tc,
                    dGeom.m_innerLayer, mipEndLayer, std::numeric_limits<unsigned int>::max(), curCut,
                    closestDistanceToHelix, meanDistanceToHelix);

            if (STATUS_CODE_SUCCESS != distStatus)
            {
                const unsigned int nLayersCrossed(GetNLayersCrossedFast(pPseudoLayerPlugin, trk, clusterZPosition, params.m_maxLayersCrossedByHelix));
                if (nLayersCrossed > params.m_maxLayersCrossedByHelix)
                    continue;
                throw StatusCodeException(distStatus);
            }

            if ((closestDistanceToHelix >= bestClosestDist) || (closestDistanceToHelix > helixActiveCut))
                continue;

            const unsigned int nLayersCrossed(GetNLayersCrossedFast(pPseudoLayerPlugin, trk, clusterZPosition, params.m_maxLayersCrossedByHelix));
            if (nLayersCrossed > params.m_maxLayersCrossedByHelix)
                continue;

            bestMeanDist = meanDistanceToHelix;
            bestClosestDist = closestDistanceToHelix;
        }

        parentTrackEnergy = pTracks.m_trackEnergySum;
        meanDistanceOut = bestMeanDist;
        closestDistanceOut = bestClosestDist;
    }

    struct ChargedGateCuts
    {
        float           m_exactDistCut;
        float           m_maxHitDistance;
        unsigned int    m_minDaughterInnerLayer;
        unsigned int    m_cutNLayers;
        float           m_cutConeFraction1;
        float           m_cutMeanDistHelix;
        float           m_cutClosestDistHelix;
        float           m_helixActiveCut;
        bool            m_canSkipFarHits;
    };

    inline bool EvaluateChargedGates3To5(const Pandora &pandora, const PseudoLayerPlugin *const pPseudoLayerPlugin,
        const FastClusterGeom &dGeom, DaughterHelixState &dState,
        const FastClusterGeom &pGeom, CachedParentTracks &pTracks,
        const float bField, const ChargedClusterContact::Parameters &params,
        const float close1Sq, const float close2Sq, const float maxCut,
        const float aabbDistSq, const float centreSep, const ChargedGateCuts &gateCuts,
        ChargedClusterContact &outContact, bool &alreadyPassedContactCuts)
    {
        if (!FastClusterGeom::PassesCosOpeningAngleCut(dGeom, pGeom, params.m_minCosOpeningAngle))
            return false;

        if (gateCuts.m_canSkipFarHits && (gateCuts.m_exactDistCut < maxCut))
        {
            const float exactSafeSq = ((gateCuts.m_exactDistCut * gateCuts.m_exactDistCut) * 1.0002f) + 1.e-2f;
            float distanceToClosestHit(std::numeric_limits<float>::max());
            float closeHitFraction1(0.f), closeHitFraction2(0.f);

            if (aabbDistSq <= exactSafeSq)
            {
                if (FastClusterGeom::ComputeCloseHitsWithinCut(dGeom, pGeom, close1Sq, close2Sq, gateCuts.m_exactDistCut,
                        distanceToClosestHit, closeHitFraction1, closeHitFraction2))
                {
                    unsigned int nContactLayers(0U);
                    float contactFraction(0.f);
                    FastClusterGeom::ComputeContactDetailsFast(dGeom, pGeom, params.m_distanceThreshold, nContactLayers, contactFraction);

                    float coneFraction1(0.f), coneFraction2(0.f), coneFraction3(0.f);
                    FastClusterGeom::ComputeThreeConesFast(pandora, dGeom, pGeom,
                        params.m_coneCosineHalfAngle1, params.m_coneCosineHalfAngle2, params.m_coneCosineHalfAngle3,
                        coneFraction1, coneFraction2, coneFraction3);

                    float parentTrackEnergy(0.f);
                    float meanDistanceToHelix(std::numeric_limits<float>::max());
                    float closestDistanceToHelix(std::numeric_limits<float>::max());
                    ClusterHelixComparisonFast(pPseudoLayerPlugin, dGeom, dState, pGeom, pTracks, bField, params, gateCuts.m_helixActiveCut,
                        parentTrackEnergy, meanDistanceToHelix, closestDistanceToHelix);

                    outContact = ChargedClusterContact(dGeom.m_pCluster, pGeom.m_pCluster,
                        nContactLayers, contactFraction, coneFraction1, coneFraction2, coneFraction3,
                        closeHitFraction1, closeHitFraction2, distanceToClosestHit,
                        parentTrackEnergy, meanDistanceToHelix, closestDistanceToHelix);
                    alreadyPassedContactCuts = false;
                    return true;
                }
            }
            else if (0U == dGeom.m_nHits)
            {
                throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);
            }

            // Proven: distanceToClosestHit > exactDistCut, closeHitFraction1 == 0, closeHitFraction2 == 0
            const bool guaranteedWithinMaxCut((centreSep + dGeom.m_sphereRadius + pGeom.m_sphereRadius) < (maxCut * 0.9999f));
            bool checkedWithinMaxCut(guaranteedWithinMaxCut);

            unsigned int nContactLayers(0U);
            float contactFraction(0.f);
            if ((params.m_distanceThreshold > 0.f) &&
                (((1.5f * dGeom.m_maxCellLengthScale) * params.m_distanceThreshold) >= (gateCuts.m_exactDistCut * 0.9999f)))
            {
                FastClusterGeom::ComputeContactDetailsFast(dGeom, pGeom, params.m_distanceThreshold, nContactLayers, contactFraction);
            }

            float coneFraction1(0.f), coneFraction2(0.f), coneFraction3(0.f);
            FastClusterGeom::ComputeThreeConesFast(pandora, dGeom, pGeom,
                params.m_coneCosineHalfAngle1, params.m_coneCosineHalfAngle2, params.m_coneCosineHalfAngle3,
                coneFraction1, coneFraction2, coneFraction3);

            const bool passesContactOrCone((nContactLayers > gateCuts.m_cutNLayers) || (coneFraction1 > gateCuts.m_cutConeFraction1));
            if (passesContactOrCone && !checkedWithinMaxCut)
            {
                if (!FastClusterGeom::HasHitPairWithinMaxCut(dGeom, pGeom, centreSep, maxCut))
                    return false;
                checkedWithinMaxCut = true;
            }

            float parentTrackEnergy(0.f);
            float meanDistanceToHelix(std::numeric_limits<float>::max());
            float closestDistanceToHelix(std::numeric_limits<float>::max());
            ClusterHelixComparisonFast(pPseudoLayerPlugin, dGeom, dState, pGeom, pTracks, bField, params, gateCuts.m_helixActiveCut,
                parentTrackEnergy, meanDistanceToHelix, closestDistanceToHelix);

            const bool passesNonDistCuts =
                passesContactOrCone ||
                (meanDistanceToHelix < gateCuts.m_cutMeanDistHelix) ||
                (closestDistanceToHelix < gateCuts.m_cutClosestDistHelix);

            float sentinelDist(maxCut);
            if (passesNonDistCuts)
            {
                if (!checkedWithinMaxCut && !FastClusterGeom::HasHitPairWithinMaxCut(dGeom, pGeom, centreSep, maxCut))
                    return false;
            }
            else if ((dGeom.m_innerLayer > gateCuts.m_minDaughterInnerLayer) && (gateCuts.m_maxHitDistance > gateCuts.m_exactDistCut))
            {
                const float maxHitSafeSq = ((gateCuts.m_maxHitDistance * gateCuts.m_maxHitDistance) * 1.0002f) + 1.e-2f;
                if (aabbDistSq >= maxHitSafeSq)
                    return false;

                if (!FastClusterGeom::HasHitPairStrictlyWithinCut(dGeom, pGeom, centreSep, gateCuts.m_maxHitDistance, maxCut, sentinelDist))
                    return false;
            }
            else
            {
                return false;
            }

            outContact = ChargedClusterContact(dGeom.m_pCluster, pGeom.m_pCluster,
                nContactLayers, contactFraction, coneFraction1, coneFraction2, coneFraction3,
                0.f, 0.f, sentinelDist,
                parentTrackEnergy, meanDistanceToHelix, closestDistanceToHelix);
            alreadyPassedContactCuts = true;
            return true;
        }

        const float boolHitCut = (dGeom.m_innerLayer > gateCuts.m_minDaughterInnerLayer) ?
            std::max(gateCuts.m_exactDistCut, gateCuts.m_maxHitDistance) : gateCuts.m_exactDistCut;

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

        float parentTrackEnergy(0.f);
        float meanDistanceToHelix(std::numeric_limits<float>::max());
        float closestDistanceToHelix(std::numeric_limits<float>::max());
        ClusterHelixComparisonFast(pPseudoLayerPlugin, dGeom, dState, pGeom, pTracks, bField, params, gateCuts.m_helixActiveCut,
            parentTrackEnergy, meanDistanceToHelix, closestDistanceToHelix);

        outContact = ChargedClusterContact(dGeom.m_pCluster, pGeom.m_pCluster,
            nContactLayers, contactFraction, coneFraction1, coneFraction2, coneFraction3,
            closeHitFraction1, closeHitFraction2, distanceToClosestHit,
            parentTrackEnergy, meanDistanceToHelix, closestDistanceToHelix);
        alreadyPassedContactCuts = false;
        return true;
    }
} // anonymous namespace

MainFragmentRemovalAlgorithm::MainFragmentRemovalAlgorithm() :
    m_minDaughterCaloHits(5),
    m_minDaughterHadronicEnergy(0.025f),
    m_contactCutMaxDistance(750.f),
    m_contactCutNLayers(0),
    m_contactCutConeFraction1(0.25f),
    m_contactCutCloseHitFraction1(0.25f),
    m_contactCutCloseHitFraction2(0.15f),
    m_contactCutMeanDistanceToHelix(250.f),
    m_contactCutClosestDistanceToHelix(150.f),
    m_contactCutMaxHitDistance(250.f),
    m_contactCutMinDaughterInnerLayer(19),
    m_maxChi2(16.f),
    m_maxGlobalChi2(9.f),
    m_chi2Base(5.f),
    m_globalChi2Penalty(5.f),
    m_correctionLayerNHitLayers(3),
    m_correctionLayerEnergyFraction(0.25f),
    m_contactEvidenceNLayers1(10),
    m_contactEvidenceNLayers2(4),
    m_contactEvidenceNLayers3(1),
    m_contactEvidence1(2.f),
    m_contactEvidence2(1.f),
    m_contactEvidence3(0.5f),
    m_coneEvidenceFraction1(0.5f),
    m_coneEvidenceFineGranularityMultiplier(0.5f),
    m_closestTrackEvidence1(200.f),
    m_closestTrackEvidence1d(100.f),
    m_closestTrackEvidence2(50.f),
    m_closestTrackEvidence2d(20.f),
    m_meanTrackEvidence1(200.f),
    m_meanTrackEvidence1d(100.f),
    m_meanTrackEvidence2(50.f),
    m_meanTrackEvidence2d(50.f),
    m_distanceEvidence1(100.f),
    m_distanceEvidence1d(100.f),
    m_distanceEvidenceCloseFraction1Multiplier(1.f),
    m_distanceEvidenceCloseFraction2Multiplier(2.f),
    m_contactWeight(1.f),
    m_coneWeight(1.f),
    m_distanceWeight(1.f),
    m_trackExtrapolationWeight(1.f),
    m_layerCorrectionLayerValue1(15),
    m_layerCorrectionLayerValue2(30),
    m_layerCorrectionLayerValue3(50),
    m_layerCorrection1(2.f),
    m_layerCorrection2(0.f),
    m_layerCorrection3(-1.f),
    m_layerCorrection4(-2.f),
    m_layerCorrectionLayerSpan(4),
    m_layerCorrectionMinInnerLayer(5),
    m_layerCorrection5(-2.f),
    m_leavingCorrection(5.f),
    m_energyCorrectionThreshold(3.f),
    m_lowEnergyCorrectionThreshold(1.5f),
    m_lowEnergyCorrectionNHitLayers1(6),
    m_lowEnergyCorrectionNHitLayers2(4),
    m_lowEnergyCorrectionNHitLayers3(29),
    m_lowEnergyCorrection1(-1.f),
    m_lowEnergyCorrection2(-1.f),
    m_lowEnergyCorrection3(-1.f),
    m_angularCorrectionOffset(0.75f),
    m_angularCorrectionConstant(-0.5f),
    m_angularCorrectionGradient(2.f),
    m_photonCorrectionEnergy1(2.f),
    m_photonCorrectionEnergy2(0.5f),
    m_photonCorrectionEnergy3(1.f),
    m_photonCorrectionShowerStart1(5.f),
    m_photonCorrectionShowerStart2(2.5f),
    m_photonCorrectionShowerDiscrepancy1(0.8f),
    m_photonCorrectionShowerDiscrepancy2(1.f),
    m_photonCorrection1(10.f),
    m_photonCorrection2(100.f),
    m_photonCorrection3(5.f),
    m_photonCorrection4(10.f),
    m_photonCorrection5(2.f),
    m_photonCorrection6(2.f),
    m_photonCorrection7(0.f),
    m_minRequiredEvidence(0.5f)
{
    m_contactParameters.m_coneCosineHalfAngle1 = 0.9f;
    m_contactParameters.m_coneCosineHalfAngle2 = 0.95f;
    m_contactParameters.m_coneCosineHalfAngle3 = 0.985f;
    m_contactParameters.m_closeHitDistance1 = 100.f;
    m_contactParameters.m_closeHitDistance2 = 50.f;
    m_contactParameters.m_minCosOpeningAngle = 0.5f;
    m_contactParameters.m_distanceThreshold = 2.f;
    m_contactParameters.m_helixComparisonMipFractionCut = 0.8f;
    m_contactParameters.m_helixComparisonStartOffset = 20;
    m_contactParameters.m_helixComparisonStartOffsetMip = 20;
    m_contactParameters.m_nHelixComparisonLayers = 9;
    m_contactParameters.m_maxLayersCrossedByHelix = 100;
    m_contactParameters.m_maxTrackClusterDeltaZ = 250.f;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode MainFragmentRemovalAlgorithm::Run()
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    if (pClusterList->empty())
        return STATUS_CODE_SUCCESS;

    const Pandora &pandora(this->GetPandora());
    const ParticleId *const pParticleId(PandoraContentApi::GetPlugins(*this)->GetParticleId());
    const PseudoLayerPlugin *const pPseudoLayerPlugin(pandora.GetPlugins()->GetPseudoLayerPlugin());
    const float bField(pandora.GetPlugins()->GetBFieldPlugin()->GetBField(CartesianVector(0.f, 0.f, 0.f)));

    const int nInit(static_cast<int>(pClusterList->size()));
    std::vector<const Cluster *> clusters(nInit, nullptr);

    m_cachedIsLeaving.assign(nInit, -1);

    std::vector<uint8_t> alive(nInit, 1U);
    std::vector<uint8_t> isValidParent(nInit, 0U);
    std::vector<uint8_t> isValidDaughter(nInit, 0U);
    std::vector<DaughterHelixState> dHelixStates(nInit);
    std::vector<uint8_t> hasTrackCompE(nInit, 0U);
    std::vector<float> trackCompE(nInit, 0.f);
    std::vector<uint8_t> hasDaughterProps(nInit, 0U);
    std::vector<CachedDaughterScoreProps> daughterProps(nInit);
    std::vector<FastClusterGeom> geoms(nInit);
    std::vector<CachedParentTracks> parentTracks(nInit);
    std::vector<int> lastModifiedPass(nInit, 0);
    std::vector<int> lastEvalPass(nInit, 0);
    std::vector<std::vector<FastChargedContact> > contactsByDaughter(nInit);

    std::vector<uint8_t> dHasBest(nInit, 0U);
    std::vector<float> dBestExcess(nInit, 0.f);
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

        const bool isNonLepton(!pParticleId->IsMuon(pCluster) && !pParticleId->IsElectron(pCluster));
        if (!isNonLepton)
            continue;

        const bool hasTracks(!pCluster->GetAssociatedTrackList().empty());
        const bool validP(hasTracks);
        const bool validD(!hasTracks &&
            (pCluster->GetNCaloHits() >= m_minDaughterCaloHits) &&
            (pCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy));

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

    ChargedGateCuts gateCuts;
    gateCuts.m_exactDistCut = std::max(m_distanceEvidence1,
        std::max(m_contactParameters.m_closeHitDistance1, m_contactParameters.m_closeHitDistance2));
    gateCuts.m_maxHitDistance = m_contactCutMaxHitDistance;
    gateCuts.m_minDaughterInnerLayer = m_contactCutMinDaughterInnerLayer;
    gateCuts.m_cutNLayers = m_contactCutNLayers;
    gateCuts.m_cutConeFraction1 = m_contactCutConeFraction1;
    gateCuts.m_cutMeanDistHelix = m_contactCutMeanDistanceToHelix;
    gateCuts.m_cutClosestDistHelix = m_contactCutClosestDistanceToHelix;
    gateCuts.m_helixActiveCut = (std::max(m_contactCutMeanDistanceToHelix,
        std::max(m_contactCutClosestDistanceToHelix, m_closestTrackEvidence1)) * 1.0001f) + 1.e-2f;
    gateCuts.m_canSkipFarHits = (m_contactCutCloseHitFraction1 >= 0.f) && (m_contactCutCloseHitFraction2 >= 0.f);

    MfrParentSoATable parentTable;
    parentTable.Init(nInit, alive, isValidParent, geoms, singleAxisCut);

    std::vector<std::vector<int> > daughtersByParent(nInit);

    auto evalDaughterFull = [&](const int d, std::vector<FastChargedContact> &outContacts)
    {
        outContacts.clear();

        const std::size_t nWords(parentTable.m_nWords);
        if (0U == nWords)
            return;

        const FastClusterGeom &dGeom(geoms[d]);
        const float dMinX(dGeom.m_minX), dMaxX(dGeom.m_maxX);
        const float dMinY(dGeom.m_minY), dMaxY(dGeom.m_maxY);
        const float dMinZ(dGeom.m_minZ), dMaxZ(dGeom.m_maxZ);
        const float dCx(dGeom.m_sphereCentre.GetX());
        const float dCy(dGeom.m_sphereCentre.GetY());
        const float dCz(dGeom.m_sphereCentre.GetZ());
        const float dRad(dGeom.m_sphereRadius);

        const uint64_t *const validBits(&parentTable.m_validBits[0]);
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

        const bool useGrid(parentTable.m_useGrid);
        const int xLo(useGrid ? MfrParentSoATable::SlabXY(dMinX) : 0);
        const int xHi(useGrid ? MfrParentSoATable::SlabXY(dMaxX) : 0);
        const int yLo(useGrid ? MfrParentSoATable::SlabXY(dMinY) : 0);
        const int yHi(useGrid ? MfrParentSoATable::SlabXY(dMaxY) : 0);
        const int zLo(useGrid ? MfrParentSoATable::SlabZ(dMinZ) : 0);
        const int zHi(useGrid ? MfrParentSoATable::SlabZ(dMaxZ) : 0);
        const uint64_t *const xSlabs(useGrid ? &parentTable.m_xSlabs[0] : nullptr);
        const uint64_t *const ySlabs(useGrid ? &parentTable.m_ySlabs[0] : nullptr);
        const uint64_t *const zSlabs(useGrid ? &parentTable.m_zSlabs[0] : nullptr);

        ChargedClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);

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
                const float maxSphereSep((maxCut + dRad) + pRad[k]);
                if ((maxCut < 1.e18f) && (centreDistSq > (((maxSphereSep * maxSphereSep) * 1.0001f) + 1.e-2f)))
                    continue;

                const float centreSep(std::sqrt(centreDistSq));
                if ((centreSep - dRad - pRad[k]) > maxCut)
                    continue;

                bool alreadyPassedCuts(false);
                if (!EvaluateChargedGates3To5(pandora, pPseudoLayerPlugin, dGeom, dHelixStates[d],
                        geoms[q], parentTracks[q], bField, m_contactParameters,
                        close1Sq, close2Sq, maxCut, aabbDistSq, centreSep, gateCuts, candidate, alreadyPassedCuts))
                {
                    continue;
                }

                if (alreadyPassedCuts || this->PassesClusterContactCuts(candidate))
                {
                    outContacts.push_back(FastChargedContact{
                        q,
                        candidate.GetParentTrackEnergy(),
                        this->GetTotalEvidenceForMerge(candidate)
                    });
                    daughtersByParent[q].push_back(d);
                }
            }
        }
    };

    auto getTrackCompEnergy = [&](const int cid) -> float
    {
        if (!hasTrackCompE[cid])
        {
            trackCompE[cid] = clusters[cid]->GetTrackComparisonEnergy(pandora);
            hasTrackCompE[cid] = 1U;
        }
        return trackCompE[cid];
    };

    auto ensureDaughterProps = [&](const int d) -> const CachedDaughterScoreProps &
    {
        if (!hasDaughterProps[d])
        {
            const Cluster *const pDaughterCluster(clusters[d]);
            const unsigned int correctionLayer(this->GetClusterCorrectionLayer(pDaughterCluster));

            float layerCorrection(0.f);
            if (correctionLayer < m_layerCorrectionLayerValue1)
            {
                layerCorrection = m_layerCorrection1;
            }
            else if (correctionLayer < m_layerCorrectionLayerValue2)
            {
                layerCorrection = m_layerCorrection2;
            }
            else if (correctionLayer < m_layerCorrectionLayerValue3)
            {
                layerCorrection = m_layerCorrection3;
            }
            else
            {
                layerCorrection = m_layerCorrection4;
            }

            const unsigned int innerLayer(pDaughterCluster->GetInnerPseudoLayer());
            const unsigned int outerLayer(pDaughterCluster->GetOuterPseudoLayer());
            if ((outerLayer - innerLayer < m_layerCorrectionLayerSpan) && (innerLayer > m_layerCorrectionMinInnerLayer))
                layerCorrection = m_layerCorrection5;

            float energyCorrection(0.f);
            const float daughterClusterEnergy(pDaughterCluster->GetHadronicEnergy());
            if (daughterClusterEnergy < m_energyCorrectionThreshold)
                energyCorrection = daughterClusterEnergy - m_energyCorrectionThreshold;

            float lowEnergyCorrection(0.f);
            if (daughterClusterEnergy < m_lowEnergyCorrectionThreshold)
            {
                const unsigned int nHitLayers(pDaughterCluster->GetOrderedCaloHitList().size());
                if (nHitLayers < m_lowEnergyCorrectionNHitLayers1)
                    lowEnergyCorrection += m_lowEnergyCorrection1;
                if (nHitLayers < m_lowEnergyCorrectionNHitLayers2)
                    lowEnergyCorrection += m_lowEnergyCorrection2;
                if (correctionLayer > m_lowEnergyCorrectionNHitLayers3)
                    lowEnergyCorrection += m_lowEnergyCorrection3;
            }

            float angularCorrection(0.f);
            const float radialDirectionCosine(pDaughterCluster->GetFitToAllHitsResult().IsFitSuccessful() ?
                pDaughterCluster->GetFitToAllHitsResult().GetRadialDirectionCosine() : 0.f);
            if (radialDirectionCosine < m_angularCorrectionOffset)
                angularCorrection = m_angularCorrectionConstant + (radialDirectionCosine - m_angularCorrectionOffset) * m_angularCorrectionGradient;

            float photonCorrection(0.f);
            if (pDaughterCluster->PassPhotonId(pandora))
            {
                const float showerStart(pDaughterCluster->GetShowerProfileStart(pandora));
                const float showerDiscrepancy(pDaughterCluster->GetShowerProfileDiscrepancy(pandora));

                if (daughterClusterEnergy > m_photonCorrectionEnergy1 && showerStart < m_photonCorrectionShowerStart1)
                    photonCorrection = m_photonCorrection1;

                if (daughterClusterEnergy > m_photonCorrectionEnergy1 && showerStart < m_photonCorrectionShowerStart2)
                    photonCorrection = m_photonCorrection2;

                if (daughterClusterEnergy < m_photonCorrectionEnergy1 && showerStart < m_photonCorrectionShowerStart2)
                    photonCorrection = m_photonCorrection3;

                if (daughterClusterEnergy < m_photonCorrectionEnergy1 && showerStart < m_photonCorrectionShowerStart2 && showerDiscrepancy < m_photonCorrectionShowerDiscrepancy1)
                    photonCorrection = m_photonCorrection4;

                if (daughterClusterEnergy < m_photonCorrectionEnergy1 && showerStart > m_photonCorrectionShowerStart2)
                    photonCorrection = m_photonCorrection5;

                if (daughterClusterEnergy < m_photonCorrectionEnergy2 && (showerStart > m_photonCorrectionShowerStart2 || showerDiscrepancy > m_photonCorrectionShowerDiscrepancy2))
                    photonCorrection = m_photonCorrection6;

                if (daughterClusterEnergy < m_photonCorrectionEnergy3 && showerStart > m_photonCorrectionShowerStart2)
                    photonCorrection = m_photonCorrection7;
            }

            CachedDaughterScoreProps &props(daughterProps[d]);
            props.m_layerCorrection = layerCorrection;
            props.m_angularCorrection = angularCorrection;
            props.m_energyCorrection = energyCorrection;
            props.m_photonCorrection = photonCorrection;
            props.m_lowEnergyCorrection = lowEnergyCorrection;
            hasDaughterProps[d] = 1U;
        }
        return daughterProps[d];
    };

    std::vector<float> scratchOldChi2;
    std::vector<float> scratchNewChi2;
    scratchOldChi2.reserve(32U);
    scratchNewChi2.reserve(32U);

    auto scoreDaughter = [&](const int d)
    {
        const std::vector<FastChargedContact> &cVec(contactsByDaughter[d]);
        const std::size_t nC(cVec.size());
        if ((0U == nC) || !alive[d] || !isValidDaughter[d])
        {
            dHasBest[d] = 0U;
            return;
        }

        scratchOldChi2.resize(nC);
        scratchNewChi2.resize(nC);

        bool passesPreselection(false);
        float totalTrackEnergy(0.f), totalClusterEnergy(0.f);
        const float daughterClusterEnergy(getTrackCompEnergy(d));
        const FastChargedContact *const cPtr(&cVec[0]);

        for (std::size_t k = 0U; k < nC; ++k)
        {
            const float parentTrackEnergy(cPtr[k].m_parentTrackEnergy);
            const float parentClusterEnergy(getTrackCompEnergy(cPtr[k].m_parentCid));

            const float oldChi(ReclusterHelper::GetTrackClusterCompatibility(pandora, parentClusterEnergy, parentTrackEnergy));
            const float newChi(ReclusterHelper::GetTrackClusterCompatibility(pandora, daughterClusterEnergy + parentClusterEnergy, parentTrackEnergy));

            const float oldChi2(oldChi * oldChi);
            const float newChi2(newChi * newChi);
            scratchOldChi2[k] = oldChi2;
            scratchNewChi2[k] = newChi2;

            if ((newChi2 < m_maxChi2) || (newChi2 < oldChi2))
                passesPreselection = true;

            totalTrackEnergy += parentTrackEnergy;
            totalClusterEnergy += parentClusterEnergy;
        }

        const float oldChiTotal(ReclusterHelper::GetTrackClusterCompatibility(pandora, totalClusterEnergy, totalTrackEnergy));
        const float newChiTotal(ReclusterHelper::GetTrackClusterCompatibility(pandora, daughterClusterEnergy + totalClusterEnergy, totalTrackEnergy));

        const float oldChi2Total(oldChiTotal * oldChiTotal);
        const float newChi2Total(newChiTotal * newChiTotal);
        const float globalDeltaChi2(oldChi2Total - newChi2Total);

        if ((newChi2Total < m_maxGlobalChi2) || (newChi2Total < oldChi2Total))
            passesPreselection = true;

        if (!passesPreselection)
        {
            dHasBest[d] = 0U;
            return;
        }

        const CachedDaughterScoreProps &dProps(ensureDaughterProps(d));
        const float globalChi2Evidence(m_chi2Base + m_globalChi2Penalty - globalDeltaChi2);

        float bestExcess(0.f);
        float bestParentEnergy(0.f);
        int bestParentCid(-1);
        uint8_t found(0U);

        for (std::size_t k = 0U; k < nC; ++k)
        {
            const float oldChi2(scratchOldChi2[k]);
            const float newChi2(scratchNewChi2[k]);
            const float chi2Evidence(m_chi2Base - (oldChi2 - newChi2));
            const bool usingGlobalChi2(((newChi2 > oldChi2) && (newChi2 > m_maxGlobalChi2)) || (globalChi2Evidence < chi2Evidence));

            const int pCid(cPtr[k].m_parentCid);
            if (m_cachedIsLeaving[pCid] < 0)
                m_cachedIsLeaving[pCid] = ClusterHelper::IsClusterLeavingDetector(clusters[pCid]) ? 1 : 0;
            const float leavingCorrection((0 != m_cachedIsLeaving[pCid]) ? m_leavingCorrection : 0.f);

            const float requiredEvidenceRaw(usingGlobalChi2 ?
                globalChi2Evidence + dProps.m_layerCorrection + dProps.m_angularCorrection + dProps.m_energyCorrection + leavingCorrection + dProps.m_photonCorrection :
                chi2Evidence + dProps.m_layerCorrection + dProps.m_angularCorrection + dProps.m_energyCorrection + leavingCorrection + dProps.m_photonCorrection + dProps.m_lowEnergyCorrection);
            const float requiredEvidence(std::max(m_minRequiredEvidence, requiredEvidenceRaw));
            const float excessEvidence(cPtr[k].m_totalEvidence - requiredEvidence);
            const float parentEnergy(clusters[pCid]->GetHadronicEnergy());

            if ((excessEvidence > bestExcess) || ((excessEvidence == bestExcess) && (parentEnergy > bestParentEnergy)))
            {
                bestExcess = excessEvidence;
                bestParentEnergy = parentEnergy;
                bestParentCid = pCid;
                found = 1U;
            }
        }

        dHasBest[d] = found;
        if (found)
        {
            dBestExcess[d] = bestExcess;
            dBestParentEnergy[d] = bestParentEnergy;
            dBestParentCid[d] = bestParentCid;
        }
    };

    int passIdx(0);
    bool isFirstPass(true), shouldRecalculate(true);

    std::vector<FastChargedContact> scratchContacts;
    std::vector<FastChargedContact> newContacts;
    std::vector<int> affectedCids;
    affectedCids.reserve(256U);
    std::vector<int> affectedStamp(nInit, 0);

    StatusCode finalStatus(STATUS_CODE_SUCCESS);

    while (shouldRecalculate)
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
            ChargedClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);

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
                    if (!EvaluateChargedGates3To5(pandora, pPseudoLayerPlugin, dGeom, dHelixStates[d],
                            pGeom, parentTracks[q], bField, m_contactParameters,
                            close1Sq, close2Sq, maxCut, aabbDistSq, centreSep, gateCuts, candidate, alreadyPassedCuts))
                    {
                        continue;
                    }

                    if (alreadyPassedCuts || this->PassesClusterContactCuts(candidate))
                    {
                        newContacts.push_back(FastChargedContact{
                            q,
                            candidate.GetParentTrackEnergy(),
                            this->GetTotalEvidenceForMerge(candidate)
                        });
                        daughtersByParent[q].push_back(d);
                    }
                }

                // Merge kept old contacts (alive && lastModifiedPass < last) with newContacts in ascending cid order
                std::vector<FastChargedContact> &oldContacts(contactsByDaughter[d]);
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
        float highestExcessEvidence(0.f);
        float highestEvidenceParentEnergy(0.f);
        int bestParentCid(-1);
        int bestDaughterCid(-1);

        for (std::size_t sIdx = 0U, nSD = sortedDaughterCids.size(); sIdx < nSD; ++sIdx)
        {
            const int d(sortedDaughterCids[sIdx]);
            if (!dHasBest[d])
                continue;

            const float excess(dBestExcess[d]);
            const float parentE(dBestParentEnergy[d]);
            if ((excess > highestExcessEvidence) || ((excess == highestExcessEvidence) && (parentE > highestEvidenceParentEnergy)))
            {
                highestExcessEvidence = excess;
                highestEvidenceParentEnergy = parentE;
                bestDaughterCid = d;
                bestParentCid = dBestParentCid[d];
            }
        }

        if ((bestParentCid >= 0) && (bestDaughterCid >= 0))
        {
            // Build affectedCids matching GetAffectedClusters bit-for-bit
            affectedCids.clear();
            const std::vector<FastChargedContact> &delContacts(contactsByDaughter[bestDaughterCid]);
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

                    const std::vector<FastChargedContact> &cVec(contactsByDaughter[d]);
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

            finalStatus = PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pBestDaughterCluster);
            if (STATUS_CODE_SUCCESS != finalStatus)
                break;

            const bool wasValidD(0U != isValidDaughter[bestParentCid]);
            const bool isNonLepton(!pParticleId->IsMuon(pBestParentCluster) && !pParticleId->IsElectron(pBestParentCluster));
            const bool hasTracks(!pBestParentCluster->GetAssociatedTrackList().empty());
            const bool validP(isNonLepton && hasTracks);
            const bool validD(isNonLepton && !hasTracks &&
                (pBestParentCluster->GetNCaloHits() >= m_minDaughterCaloHits) &&
                (pBestParentCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy));

            isValidParent[bestParentCid] = validP ? 1U : 0U;
            isValidDaughter[bestParentCid] = validD ? 1U : 0U;
            dHelixStates[bestParentCid].m_ready = 0U;
            hasTrackCompE[bestParentCid] = 0U;
            hasDaughterProps[bestParentCid] = 0U;
            parentTracks[bestParentCid].m_mipReady = false;
            m_cachedIsLeaving[bestParentCid] = -1;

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

    m_cachedIsLeaving.clear();

    return finalStatus;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode MainFragmentRemovalAlgorithm::GetChargedClusterContactMap(bool &isFirstPass, const ClusterSet &affectedClusters,
    ChargedClusterContactMap &chargedClusterContactMap) const
{
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    ClusterList clusterList;
    const ParticleId *const pParticleId(PandoraContentApi::GetPlugins(*this)->GetParticleId());

    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;
        if (!pParticleId->IsMuon(pCluster) && !pParticleId->IsElectron(pCluster))
            clusterList.push_back(pCluster);
    }

    for (ClusterList::const_iterator iterI = clusterList.begin(), iterIEnd = clusterList.end(); iterI != iterIEnd; ++iterI)
    {
        const Cluster *const pDaughterCluster = *iterI;

        if (!isFirstPass)
        {
            if (affectedClusters.end() == affectedClusters.find(pDaughterCluster))
                continue;

            ChargedClusterContactMap::iterator pastEntryIter = chargedClusterContactMap.find(pDaughterCluster);
            if (chargedClusterContactMap.end() != pastEntryIter)
                chargedClusterContactMap.erase(pastEntryIter);
        }

        if (!pDaughterCluster->GetAssociatedTrackList().empty())
            continue;

        if ((pDaughterCluster->GetNCaloHits() < m_minDaughterCaloHits) || (pDaughterCluster->GetHadronicEnergy() < m_minDaughterHadronicEnergy))
            continue;

        for (ClusterList::const_iterator iterJ = clusterList.begin(), iterJEnd = clusterList.end(); iterJ != iterJEnd; ++iterJ)
        {
            const Cluster *const pParentCluster = *iterJ;
            if ((pDaughterCluster == pParentCluster) || pParentCluster->GetAssociatedTrackList().empty())
                continue;

            const ChargedClusterContact chargedClusterContact(this->GetPandora(), pDaughterCluster, pParentCluster, m_contactParameters);
            if (this->PassesClusterContactCuts(chargedClusterContact))
                chargedClusterContactMap[pDaughterCluster].push_back(chargedClusterContact);
        }
    }
    isFirstPass = false;

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool MainFragmentRemovalAlgorithm::PassesClusterContactCuts(const ChargedClusterContact &chargedClusterContact) const
{
    if (chargedClusterContact.GetDistanceToClosestHit() > m_contactCutMaxDistance)
        return false;

    if ((chargedClusterContact.GetNContactLayers() > m_contactCutNLayers) ||
        (chargedClusterContact.GetConeFraction1() > m_contactCutConeFraction1) ||
        (chargedClusterContact.GetCloseHitFraction1() > m_contactCutCloseHitFraction1) ||
        (chargedClusterContact.GetCloseHitFraction2() > m_contactCutCloseHitFraction2) ||
        (chargedClusterContact.GetMeanDistanceToHelix() < m_contactCutMeanDistanceToHelix) ||
        (chargedClusterContact.GetClosestDistanceToHelix() < m_contactCutClosestDistanceToHelix))
    {
        return true;
    }

    return ((chargedClusterContact.GetDistanceToClosestHit() < m_contactCutMaxHitDistance) &&
        (chargedClusterContact.GetDaughterCluster()->GetInnerPseudoLayer() > m_contactCutMinDaughterInnerLayer));
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode MainFragmentRemovalAlgorithm::GetClusterMergingCandidates(const ChargedClusterContactMap &chargedClusterContactMap, const Cluster *&pBestParentCluster,
    const Cluster *&pBestDaughterCluster)
{
    float highestExcessEvidence(0.f);
    float highestEvidenceParentEnergy(0.);

    ClusterList clusterList;
    for (const auto &mapEntry : chargedClusterContactMap) clusterList.push_back(mapEntry.first);
    clusterList.sort(SortingHelper::SortClustersByNHits);

    for (const Cluster *const pDaughterCluster : clusterList)
    {
        const ChargedClusterContactVector &contactVector(chargedClusterContactMap.at(pDaughterCluster));
        float globalDeltaChi2(0.f);

        // Check to see if merging parent and daughter clusters would improve track-cluster compatibility
        if (!this->PassesPreselection(pDaughterCluster, contactVector, globalDeltaChi2))
            continue;

        unsigned int daughterCorrectionLayer(0U);
        std::unordered_map<const Cluster *, int>::const_iterator cidIt = m_ptrToCid.find(pDaughterCluster);
        if (m_ptrToCid.end() != cidIt)
        {
            const int dCid(cidIt->second);
            if (m_cachedCorrectionLayer[dCid] < 0)
                m_cachedCorrectionLayer[dCid] = static_cast<int>(this->GetClusterCorrectionLayer(pDaughterCluster));
            daughterCorrectionLayer = static_cast<unsigned int>(m_cachedCorrectionLayer[dCid]);
        }
        else
        {
            daughterCorrectionLayer = this->GetClusterCorrectionLayer(pDaughterCluster);
        }

        for (const ChargedClusterContact &chargedClusterContact : contactVector)
        {
            if (pDaughterCluster != chargedClusterContact.GetDaughterCluster())
                throw StatusCodeException(STATUS_CODE_FAILURE);

            const float totalEvidence(this->GetTotalEvidenceForMerge(chargedClusterContact));
            const float requiredEvidence(this->GetRequiredEvidenceForMerge(pDaughterCluster, chargedClusterContact, daughterCorrectionLayer,
                globalDeltaChi2));
            const float excessEvidence(totalEvidence - requiredEvidence);

            const float parentEnergy(chargedClusterContact.GetParentCluster()->GetHadronicEnergy());

            if ((excessEvidence > highestExcessEvidence) || ((excessEvidence == highestExcessEvidence) && (parentEnergy > highestEvidenceParentEnergy)))
            {
                highestExcessEvidence = excessEvidence;
                pBestDaughterCluster = pDaughterCluster;
                pBestParentCluster = chargedClusterContact.GetParentCluster();
                highestEvidenceParentEnergy = parentEnergy;
            }
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool MainFragmentRemovalAlgorithm::PassesPreselection(const Cluster *const pDaughterCluster, const ChargedClusterContactVector &chargedClusterContactVector,
    float &globalDeltaChi2) const
{
    bool passesPreselection(false);
    float totalTrackEnergy(0.f), totalClusterEnergy(0.f);
    const float daughterClusterEnergy(pDaughterCluster->GetTrackComparisonEnergy(this->GetPandora()));

    // Check to see if merging parent and daughter clusters would improve track-cluster compatibility
    for (ChargedClusterContactVector::const_iterator iter = chargedClusterContactVector.begin(), iterEnd = chargedClusterContactVector.end(); iter != iterEnd;
        ++iter)
    {
        ChargedClusterContact chargedClusterContact = *iter;
        const float parentTrackEnergy(chargedClusterContact.GetParentTrackEnergy());
        const float parentClusterEnergy(chargedClusterContact.GetParentCluster()->GetTrackComparisonEnergy(this->GetPandora()));

        const float oldChi(ReclusterHelper::GetTrackClusterCompatibility(this->GetPandora(), parentClusterEnergy, parentTrackEnergy));
        const float newChi(ReclusterHelper::GetTrackClusterCompatibility(this->GetPandora(), daughterClusterEnergy + parentClusterEnergy, parentTrackEnergy));

        const float oldChi2(oldChi * oldChi);
        const float newChi2(newChi * newChi);

        if ((newChi2 < m_maxChi2) || (newChi2 < oldChi2))
            passesPreselection = true;

        totalTrackEnergy += parentTrackEnergy;
        totalClusterEnergy += parentClusterEnergy;
    }

    // Check again using total energies of all contact clusters and their associated tracks
    const float oldChiTotal(ReclusterHelper::GetTrackClusterCompatibility(this->GetPandora(), totalClusterEnergy, totalTrackEnergy));
    const float newChiTotal(ReclusterHelper::GetTrackClusterCompatibility(this->GetPandora(), daughterClusterEnergy + totalClusterEnergy, totalTrackEnergy));

    const float oldChi2Total(oldChiTotal * oldChiTotal);
    const float newChi2Total(newChiTotal * newChiTotal);

    globalDeltaChi2 = oldChi2Total - newChi2Total;

    if ((newChi2Total < m_maxGlobalChi2) || (newChi2Total < oldChi2Total))
        passesPreselection = true;

    return passesPreselection;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float MainFragmentRemovalAlgorithm::GetTotalEvidenceForMerge(const ChargedClusterContact &chargedClusterContact) const
{
    // Calculate a measure of the evidence that the daughter candidate cluster is a fragment of the parent candidate cluster:

    // 1. Layers in contact
    float contactEvidence(0.f);
    if (chargedClusterContact.GetNContactLayers() > m_contactEvidenceNLayers1)
    {
        contactEvidence = m_contactEvidence1;
    }
    else if (chargedClusterContact.GetNContactLayers() > m_contactEvidenceNLayers2)
    {
        contactEvidence = m_contactEvidence2;
    }
    else if (chargedClusterContact.GetNContactLayers() > m_contactEvidenceNLayers3)
    {
        contactEvidence = m_contactEvidence3;
    }
    contactEvidence *= (1.f + chargedClusterContact.GetContactFraction());

    // 2. Cone extrapolation
    float coneEvidence(0.f);
    if (chargedClusterContact.GetConeFraction1() > m_coneEvidenceFraction1)
    {
        coneEvidence = chargedClusterContact.GetConeFraction1() + chargedClusterContact.GetConeFraction2() + chargedClusterContact.GetConeFraction3();

        if (PandoraContentApi::GetGeometry(*this)->GetHitTypeGranularity(chargedClusterContact.GetDaughterCluster()->GetInnerLayerHitType()) <= FINE)
            coneEvidence *= m_coneEvidenceFineGranularityMultiplier;
    }

    // 3. Track extrapolation
    float trackExtrapolationEvidence(0.f);
    if (chargedClusterContact.GetClosestDistanceToHelix() < m_closestTrackEvidence1)
    {
        trackExtrapolationEvidence = (m_closestTrackEvidence1 - chargedClusterContact.GetClosestDistanceToHelix()) / m_closestTrackEvidence1d;

        if (chargedClusterContact.GetClosestDistanceToHelix() < m_closestTrackEvidence2)
            trackExtrapolationEvidence += (m_closestTrackEvidence2 - chargedClusterContact.GetClosestDistanceToHelix()) / m_closestTrackEvidence2d;

        trackExtrapolationEvidence += (m_meanTrackEvidence1 - chargedClusterContact.GetMeanDistanceToHelix()) / m_meanTrackEvidence1d;

        if (chargedClusterContact.GetMeanDistanceToHelix() < m_meanTrackEvidence2)
            trackExtrapolationEvidence += (m_meanTrackEvidence2 - chargedClusterContact.GetMeanDistanceToHelix()) / m_meanTrackEvidence2d;
    }

    // 4. Distance of closest approach
    float distanceEvidence(0.f);
    if (chargedClusterContact.GetDistanceToClosestHit() < m_distanceEvidence1)
    {
        distanceEvidence = (m_distanceEvidence1 - chargedClusterContact.GetDistanceToClosestHit()) / m_distanceEvidence1d;
        distanceEvidence += m_distanceEvidenceCloseFraction1Multiplier * chargedClusterContact.GetCloseHitFraction1();
        distanceEvidence += m_distanceEvidenceCloseFraction2Multiplier * chargedClusterContact.GetCloseHitFraction2();
    }

    return ((m_contactWeight * contactEvidence) + (m_coneWeight * coneEvidence) + (m_distanceWeight * distanceEvidence) +
        (m_trackExtrapolationWeight * trackExtrapolationEvidence));
}

//------------------------------------------------------------------------------------------------------------------------------------------

float MainFragmentRemovalAlgorithm::GetRequiredEvidenceForMerge(const Cluster *const pDaughterCluster, const ChargedClusterContact &chargedClusterContact,
    const unsigned int correctionLayer, const float globalDeltaChi2)
{
    // Primary evidence requirement is obtained from change in chi2.
    const float daughterCorrectedClusterEnergy(pDaughterCluster->GetTrackComparisonEnergy(this->GetPandora()));
    const Cluster *const pParentCluster(chargedClusterContact.GetParentCluster());
    const float parentCorrectedClusterEnergy(pParentCluster->GetTrackComparisonEnergy(this->GetPandora()));
    const float parentTrackEnergy(chargedClusterContact.GetParentTrackEnergy());

    const float oldChi(ReclusterHelper::GetTrackClusterCompatibility(this->GetPandora(), parentCorrectedClusterEnergy, parentTrackEnergy));
    const float newChi(ReclusterHelper::GetTrackClusterCompatibility(this->GetPandora(), daughterCorrectedClusterEnergy + parentCorrectedClusterEnergy, parentTrackEnergy));

    const float oldChi2(oldChi * oldChi);
    const float newChi2(newChi * newChi);

    const float chi2Evidence(m_chi2Base - (oldChi2 - newChi2));
    const float globalChi2Evidence(m_chi2Base + m_globalChi2Penalty - globalDeltaChi2);
    const bool usingGlobalChi2(((newChi2 > oldChi2) && (newChi2 > m_maxGlobalChi2)) || (globalChi2Evidence < chi2Evidence));

    // Final evidence requirement is corrected to account for following factors:
    // 1. Layer corrections
    float layerCorrection(0.f);

    if (correctionLayer < m_layerCorrectionLayerValue1)
    {
        layerCorrection = m_layerCorrection1;
    }
    else if (correctionLayer < m_layerCorrectionLayerValue2)
    {
        layerCorrection = m_layerCorrection2;
    }
    else if (correctionLayer < m_layerCorrectionLayerValue3)
    {
        layerCorrection = m_layerCorrection3;
    }
    else
    {
        layerCorrection = m_layerCorrection4;
    }

    const unsigned int innerLayer(pDaughterCluster->GetInnerPseudoLayer());
    const unsigned int outerLayer(pDaughterCluster->GetOuterPseudoLayer());

    if ((outerLayer - innerLayer < m_layerCorrectionLayerSpan) && (innerLayer > m_layerCorrectionMinInnerLayer))
        layerCorrection = m_layerCorrection5;

    // 2. Leaving cluster corrections
    float leavingCorrection(0.f);
    bool isLeaving(false);
    std::unordered_map<const Cluster *, int>::const_iterator pCidIt = m_ptrToCid.find(pParentCluster);
    if (m_ptrToCid.end() != pCidIt)
    {
        const int pCid(pCidIt->second);
        if (m_cachedIsLeaving[pCid] < 0)
            m_cachedIsLeaving[pCid] = ClusterHelper::IsClusterLeavingDetector(pParentCluster) ? 1 : 0;
        isLeaving = (0 != m_cachedIsLeaving[pCid]);
    }
    else
    {
        isLeaving = ClusterHelper::IsClusterLeavingDetector(pParentCluster);
    }

    if (isLeaving)
        leavingCorrection = m_leavingCorrection;

    // 3. Energy correction
    float energyCorrection(0.f);
    const float daughterClusterEnergy(pDaughterCluster->GetHadronicEnergy());

    if (daughterClusterEnergy < m_energyCorrectionThreshold)
        energyCorrection = daughterClusterEnergy - m_energyCorrectionThreshold;

    // 4. Low energy fragment corrections
    float lowEnergyCorrection(0.f);

    if (daughterClusterEnergy < m_lowEnergyCorrectionThreshold)
    {
        const unsigned int nHitLayers(pDaughterCluster->GetOrderedCaloHitList().size());

        if (nHitLayers < m_lowEnergyCorrectionNHitLayers1)
            lowEnergyCorrection += m_lowEnergyCorrection1;

        if (nHitLayers < m_lowEnergyCorrectionNHitLayers2)
            lowEnergyCorrection += m_lowEnergyCorrection2;

        if (correctionLayer > m_lowEnergyCorrectionNHitLayers3)
            lowEnergyCorrection += m_lowEnergyCorrection3;
    }

    // 5. Angular corrections
    float angularCorrection(0.f);
    const float radialDirectionCosine(pDaughterCluster->GetFitToAllHitsResult().IsFitSuccessful() ?
        pDaughterCluster->GetFitToAllHitsResult().GetRadialDirectionCosine() : 0.f);

    if (radialDirectionCosine < m_angularCorrectionOffset)
        angularCorrection = m_angularCorrectionConstant + (radialDirectionCosine - m_angularCorrectionOffset) * m_angularCorrectionGradient;

    // 6. Photon cluster corrections
    float photonCorrection(0.f);

    if (pDaughterCluster->PassPhotonId(this->GetPandora()))
    {
        const float showerStart(pDaughterCluster->GetShowerProfileStart(this->GetPandora()));
        const float showerDiscrepancy(pDaughterCluster->GetShowerProfileDiscrepancy(this->GetPandora()));

        if (daughterClusterEnergy > m_photonCorrectionEnergy1 && showerStart < m_photonCorrectionShowerStart1)
            photonCorrection = m_photonCorrection1;

        if (daughterClusterEnergy > m_photonCorrectionEnergy1 && showerStart < m_photonCorrectionShowerStart2)
            photonCorrection = m_photonCorrection2;

        if (daughterClusterEnergy < m_photonCorrectionEnergy1 && showerStart < m_photonCorrectionShowerStart2)
            photonCorrection = m_photonCorrection3;

        if (daughterClusterEnergy < m_photonCorrectionEnergy1 && showerStart < m_photonCorrectionShowerStart2 && showerDiscrepancy < m_photonCorrectionShowerDiscrepancy1)
            photonCorrection = m_photonCorrection4;

        if (daughterClusterEnergy < m_photonCorrectionEnergy1 && showerStart > m_photonCorrectionShowerStart2)
            photonCorrection = m_photonCorrection5;

        if (daughterClusterEnergy < m_photonCorrectionEnergy2 && (showerStart > m_photonCorrectionShowerStart2 || showerDiscrepancy > m_photonCorrectionShowerDiscrepancy2))
            photonCorrection = m_photonCorrection6;

        if (daughterClusterEnergy < m_photonCorrectionEnergy3 && showerStart > m_photonCorrectionShowerStart2)
            photonCorrection = m_photonCorrection7;
    }

    const float requiredEvidence(usingGlobalChi2 ?
        globalChi2Evidence + layerCorrection + angularCorrection + energyCorrection + leavingCorrection + photonCorrection :
        chi2Evidence + layerCorrection + angularCorrection + energyCorrection + leavingCorrection + photonCorrection + lowEnergyCorrection);

    return std::max(m_minRequiredEvidence, requiredEvidence);
}

//------------------------------------------------------------------------------------------------------------------------------------------

unsigned int MainFragmentRemovalAlgorithm::GetClusterCorrectionLayer(const Cluster *const pDaughterCluster) const
{
    float energySum(0.f);
    unsigned int layerCounter(0);

    const float totalClusterEnergy(pDaughterCluster->GetHadronicEnergy());
    const OrderedCaloHitList &orderedCaloHitList(pDaughterCluster->GetOrderedCaloHitList());

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            energySum += (*hitIter)->GetHadronicEnergy();
        }

        if ((++layerCounter >= m_correctionLayerNHitLayers) || (energySum > m_correctionLayerEnergyFraction * totalClusterEnergy))
        {
            return iter->first;
        }
    }

    return pDaughterCluster->GetInnerPseudoLayer();
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode MainFragmentRemovalAlgorithm::GetAffectedClusters(const ChargedClusterContactMap &chargedClusterContactMap, const Cluster *const pBestParentCluster,
    const Cluster *const pBestDaughterCluster, ClusterSet &affectedClusters) const
{
    if (chargedClusterContactMap.end() == chargedClusterContactMap.find(pBestDaughterCluster))
        return STATUS_CODE_FAILURE;

    affectedClusters.clear();
    for (ChargedClusterContactMap::const_iterator iterI = chargedClusterContactMap.begin(), iterIEnd = chargedClusterContactMap.end(); iterI != iterIEnd; ++iterI)
    {
        // Store addresses of all clusters that were in contact with the newly deleted daughter cluster
        if (iterI->first == pBestDaughterCluster)
        {
            for (ChargedClusterContactVector::const_iterator iterJ = iterI->second.begin(), iterJEnd = iterI->second.end(); iterJ != iterJEnd; ++iterJ)
            {
                affectedClusters.insert(iterJ->GetParentCluster());
            }
            continue;
        }

        // Also store addresses of all clusters that contained either the parent or daughter clusters in their own ChargedClusterContactVectors
        for (ChargedClusterContactVector::const_iterator iterJ = iterI->second.begin(), iterJEnd = iterI->second.end(); iterJ != iterJEnd; ++iterJ)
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

ChargedClusterContact::ChargedClusterContact(const Pandora &pandora, const Cluster *const pDaughterCluster, const Cluster *const pParentCluster,
        const Parameters &parameters) :
    ClusterContact(pandora, pDaughterCluster, pParentCluster, parameters),
    m_coneFraction2(FragmentRemovalHelper::GetFractionOfHitsInCone(pandora, pDaughterCluster, pParentCluster, parameters.m_coneCosineHalfAngle2)),
    m_coneFraction3(FragmentRemovalHelper::GetFractionOfHitsInCone(pandora, pDaughterCluster, pParentCluster, parameters.m_coneCosineHalfAngle3)),
    m_meanDistanceToHelix(std::numeric_limits<float>::max()),
    m_closestDistanceToHelix(std::numeric_limits<float>::max())
{
    this->ClusterHelixComparison(pandora, pDaughterCluster, pParentCluster, parameters);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void ChargedClusterContact::ClusterHelixComparison(const Pandora &pandora, const Cluster *const pDaughterCluster, const Cluster *const pParentCluster,
    const Parameters &parameters)
{
    // Configure range of layers in which daughter cluster will be compared to helix fits
    const bool passMipFractionCut(pParentCluster->GetMipFraction() - parameters.m_helixComparisonMipFractionCut > std::numeric_limits<float>::epsilon());

    const unsigned int startLayer(pDaughterCluster->GetInnerPseudoLayer());
    const unsigned int endLayer(passMipFractionCut ?
        std::max(startLayer + parameters.m_helixComparisonStartOffset, pParentCluster->GetOuterPseudoLayer() + parameters.m_helixComparisonStartOffsetMip) :
        startLayer + parameters.m_helixComparisonStartOffset);

    const float clusterZPosition(pDaughterCluster->GetCentroid(startLayer).GetZ());
    const unsigned int maxOccupiedLayers(passMipFractionCut ? std::numeric_limits<unsigned int>::max() : parameters.m_nHelixComparisonLayers);

    // Calculate closest distance between daughter cluster and helix fits to parent associated tracks
    float trackEnergySum(0.);
    const TrackList &parentTrackList(pParentCluster->GetAssociatedTrackList());
    const float bField(pandora.GetPlugins()->GetBFieldPlugin()->GetBField(CartesianVector(0.f, 0.f, 0.f)));

    for (TrackList::const_iterator iter = parentTrackList.begin(), iterEnd = parentTrackList.end(); iter != iterEnd; ++iter)
    {
        const Track *const pTrack(*iter);

        // Extract track information
        trackEnergySum += pTrack->GetEnergyAtDca();
        const Helix helix(pTrack->GetTrackStateAtCalorimeter().GetPosition(), pTrack->GetTrackStateAtCalorimeter().GetMomentum(), pTrack->GetCharge(), bField);
        const float trackCalorimeterZPosition((*iter)->GetTrackStateAtCalorimeter().GetPosition().GetZ());

        // Check proximity of track projection and cluster
        if ((std::fabs(trackCalorimeterZPosition) > (std::fabs(clusterZPosition) + parameters.m_maxTrackClusterDeltaZ)) ||
            (trackCalorimeterZPosition * clusterZPosition < 0.f))
        {
            continue;
        }

        // Check number of layers crossed by helix
        const unsigned int nLayersCrossed(FragmentRemovalHelper::GetNLayersCrossed(pandora, helix, trackCalorimeterZPosition, clusterZPosition));

        if (nLayersCrossed > parameters.m_maxLayersCrossedByHelix)
            continue;

        // Calculate distance to helix
        float meanDistanceToHelix(std::numeric_limits<float>::max()), closestDistanceToHelix(std::numeric_limits<float>::max());

        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, FragmentRemovalHelper::GetClusterHelixDistance(pDaughterCluster, helix,
            startLayer, endLayer, maxOccupiedLayers, closestDistanceToHelix, meanDistanceToHelix));

        if (closestDistanceToHelix < m_closestDistanceToHelix)
        {
            m_meanDistanceToHelix = meanDistanceToHelix;
            m_closestDistanceToHelix = closestDistanceToHelix;
        }
    }

    m_parentTrackEnergy = trackEnergySum;
}

//------------------------------------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode MainFragmentRemovalAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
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
        "HelixComparisonMipFractionCut", m_contactParameters.m_helixComparisonMipFractionCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "HelixComparisonStartOffset", m_contactParameters.m_helixComparisonStartOffset));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "HelixComparisonStartOffsetMip", m_contactParameters.m_helixComparisonStartOffsetMip));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NHelixComparisonLayers", m_contactParameters.m_nHelixComparisonLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayersCrossedByHelix", m_contactParameters.m_maxLayersCrossedByHelix));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackClusterDeltaZ", m_contactParameters.m_maxTrackClusterDeltaZ));

    // Initial daughter cluster selection
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDaughterCaloHits", m_minDaughterCaloHits));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDaughterHadronicEnergy", m_minDaughterHadronicEnergy));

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
        "ContactCutMeanDistanceToHelix", m_contactCutMeanDistanceToHelix));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutClosestDistanceToHelix", m_contactCutClosestDistanceToHelix));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutMaxHitDistance", m_contactCutMaxHitDistance));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ContactCutMinDaughterInnerLayer", m_contactCutMinDaughterInnerLayer));

    // Track-cluster consistency Chi2 values
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxChi2", m_maxChi2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxGlobalChi2", m_maxGlobalChi2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "Chi2Base", m_chi2Base));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "GlobalChi2Penalty", m_globalChi2Penalty));

    // Correction layer parameters
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CorrectionLayerNHitLayers", m_correctionLayerNHitLayers));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CorrectionLayerEnergyFraction", m_correctionLayerEnergyFraction));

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

    // Track extrapolation evidence
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestTrackEvidence1", m_closestTrackEvidence1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestTrackEvidence1d", m_closestTrackEvidence1d));

    if (m_closestTrackEvidence1d < std::numeric_limits<float>::epsilon())
        return STATUS_CODE_INVALID_PARAMETER;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestTrackEvidence2", m_closestTrackEvidence2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestTrackEvidence2d", m_closestTrackEvidence2d));

    if (m_closestTrackEvidence2d < std::numeric_limits<float>::epsilon())
        return STATUS_CODE_INVALID_PARAMETER;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MeanTrackEvidence1", m_meanTrackEvidence1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MeanTrackEvidence1d", m_meanTrackEvidence1d));

    if (m_meanTrackEvidence1d < std::numeric_limits<float>::epsilon())
        return STATUS_CODE_INVALID_PARAMETER;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MeanTrackEvidence2", m_meanTrackEvidence2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MeanTrackEvidence2d", m_meanTrackEvidence2d));

    if (m_meanTrackEvidence2d < std::numeric_limits<float>::epsilon())
        return STATUS_CODE_INVALID_PARAMETER;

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
        "TrackExtrapolationWeight", m_trackExtrapolationWeight));

    // Required evidence: Layer correction
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrectionLayerValue1", m_layerCorrectionLayerValue1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrectionLayerValue2", m_layerCorrectionLayerValue2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrectionLayerValue3", m_layerCorrectionLayerValue3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrection1", m_layerCorrection1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrection2", m_layerCorrection2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrection3", m_layerCorrection3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrection4", m_layerCorrection4));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrectionLayerSpan", m_layerCorrectionLayerSpan));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrectionMinInnerLayer", m_layerCorrectionMinInnerLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LayerCorrection5", m_layerCorrection5));

    // Leaving correction
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LeavingCorrection", m_leavingCorrection));

    // Energy correction
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyCorrectionThreshold", m_energyCorrectionThreshold));

    // Low energy correction
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyCorrectionThreshold", m_lowEnergyCorrectionThreshold));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyCorrectionNHitLayers1", m_lowEnergyCorrectionNHitLayers1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyCorrectionNHitLayers2", m_lowEnergyCorrectionNHitLayers2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyCorrectionNHitLayers3", m_lowEnergyCorrectionNHitLayers3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyCorrection1", m_lowEnergyCorrection1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyCorrection2", m_lowEnergyCorrection2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyCorrection3", m_lowEnergyCorrection3));

    // Angular correction
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "AngularCorrectionOffset", m_angularCorrectionOffset));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "AngularCorrectionConstant", m_angularCorrectionConstant));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "AngularCorrectionGradient", m_angularCorrectionGradient));

    // Photon correction
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrectionEnergy1", m_photonCorrectionEnergy1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrectionEnergy2", m_photonCorrectionEnergy2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrectionEnergy3", m_photonCorrectionEnergy3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrectionShowerStart1", m_photonCorrectionShowerStart1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrectionShowerStart2", m_photonCorrectionShowerStart2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrectionShowerDiscrepancy1", m_photonCorrectionShowerDiscrepancy1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrectionShowerDiscrepancy2", m_photonCorrectionShowerDiscrepancy2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrection1", m_photonCorrection1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrection2", m_photonCorrection2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrection3", m_photonCorrection3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrection4", m_photonCorrection4));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrection5", m_photonCorrection5));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrection6", m_photonCorrection6));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PhotonCorrection7", m_photonCorrection7));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinRequiredEvidence", m_minRequiredEvidence));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
