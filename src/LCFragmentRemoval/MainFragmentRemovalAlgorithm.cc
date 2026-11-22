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
        Helix   m_helix;
        float   m_calZ;
        float   m_phi0Ref;
    };

    struct CachedParentTracks
    {
        bool                            m_ready;
        float                           m_trackEnergySum;
        std::vector<CachedTrackHelix>   m_tracks;

        CachedParentTracks() :
            m_ready(false),
            m_trackEnergySum(0.f)
        {
        }
    };

    struct MfrParentSoATable
    {
        std::vector<int>    m_cid;
        std::vector<float>  m_minX;
        std::vector<float>  m_maxX;
        std::vector<float>  m_minY;
        std::vector<float>  m_maxY;
        std::vector<float>  m_minZ;
        std::vector<float>  m_maxZ;
        std::vector<float>  m_cx;
        std::vector<float>  m_cy;
        std::vector<float>  m_cz;
        std::vector<float>  m_rad;

        void Rebuild(const int nInit, const std::vector<uint8_t> &alive, const std::vector<uint8_t> &isValidParent,
            const std::vector<FastClusterGeom> &geoms)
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
            }
        }
    };

    inline void EnsureParentTracksBuilt(const Cluster *const pParentCluster, const float bField, CachedParentTracks &pTracks)
    {
        if (pTracks.m_ready)
            return;

        float trackEnergySum(0.f);
        const TrackList &parentTrackList(pParentCluster->GetAssociatedTrackList());
        pTracks.m_tracks.clear();
        pTracks.m_tracks.reserve(parentTrackList.size());

        for (TrackList::const_iterator iter = parentTrackList.begin(), iterEnd = parentTrackList.end(); iter != iterEnd; ++iter)
        {
            const Track *const pTrack(*iter);
            trackEnergySum += pTrack->GetEnergyAtDca();
            const CartesianVector &calPos(pTrack->GetTrackStateAtCalorimeter().GetPosition());
            const Helix helix(calPos, pTrack->GetTrackStateAtCalorimeter().GetMomentum(), pTrack->GetCharge(), bField);
            const CartesianVector &refPt(helix.GetReferencePoint());
            const float phi0Ref(std::atan2(refPt.GetY() - helix.GetYCentre(), refPt.GetX() - helix.GetXCentre()));
            pTracks.m_tracks.push_back(CachedTrackHelix{helix, calPos.GetZ(), phi0Ref});
        }

        pTracks.m_trackEnergySum = trackEnergySum;
        pTracks.m_ready = true;
    }

    inline void ClusterHelixComparisonFast(const Pandora &pandora, const FastClusterGeom &dGeom, const float daughterInnerZ,
        const FastClusterGeom &pGeom, CachedParentTracks &pTracks, const float bField,
        const ChargedClusterContact::Parameters &params,
        float &parentTrackEnergy, float &meanDistanceOut, float &closestDistanceOut)
    {
        const Cluster *const pParentCluster(pGeom.m_pCluster);
        const bool passMipFractionCut((pParentCluster->GetMipFraction() - params.m_helixComparisonMipFractionCut) > std::numeric_limits<float>::epsilon());

        const unsigned int startLayer(dGeom.m_innerLayer);
        const unsigned int endLayer(passMipFractionCut ?
            std::max(startLayer + params.m_helixComparisonStartOffset, pGeom.m_outerLayer + params.m_helixComparisonStartOffsetMip) :
            startLayer + params.m_helixComparisonStartOffset);

        const float clusterZPosition(daughterInnerZ);
        const unsigned int maxOccupiedLayers(passMipFractionCut ? std::numeric_limits<unsigned int>::max() : params.m_nHelixComparisonLayers);

        EnsureParentTracksBuilt(pParentCluster, bField, pTracks);

        float bestMeanDist(std::numeric_limits<float>::max());
        float bestClosestDist(std::numeric_limits<float>::max());

        for (std::size_t tIdx = 0U, nT = pTracks.m_tracks.size(); tIdx < nT; ++tIdx)
        {
            const CachedTrackHelix &trk(pTracks.m_tracks[tIdx]);
            const float trackCalorimeterZPosition(trk.m_calZ);

            if ((std::fabs(trackCalorimeterZPosition) > (std::fabs(clusterZPosition) + params.m_maxTrackClusterDeltaZ)) ||
                ((trackCalorimeterZPosition * clusterZPosition) < 0.f))
            {
                continue;
            }

            const unsigned int nLayersCrossed(FragmentRemovalHelper::GetNLayersCrossed(pandora, trk.m_helix, trackCalorimeterZPosition, clusterZPosition));
            if (nLayersCrossed > params.m_maxLayersCrossedByHelix)
                continue;

            float meanDistanceToHelix(std::numeric_limits<float>::max());
            float closestDistanceToHelix(std::numeric_limits<float>::max());

            PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, FastClusterGeom::ComputeClusterHelixDistanceFast(dGeom, trk.m_helix,
                trk.m_phi0Ref, startLayer, endLayer, maxOccupiedLayers, closestDistanceToHelix, meanDistanceToHelix));

            if (closestDistanceToHelix < bestClosestDist)
            {
                bestMeanDist = meanDistanceToHelix;
                bestClosestDist = closestDistanceToHelix;
            }
        }

        parentTrackEnergy = pTracks.m_trackEnergySum;
        meanDistanceOut = bestMeanDist;
        closestDistanceOut = bestClosestDist;
    }

    inline bool EvaluateChargedGates3To5(const Pandora &pandora, const FastClusterGeom &dGeom,
        uint8_t &hasDaughterZ, float &daughterZ, const FastClusterGeom &pGeom, CachedParentTracks &pTracks,
        const float bField, const ChargedClusterContact::Parameters &params,
        const float close1Sq, const float close2Sq, const float maxCut, ChargedClusterContact &outContact)
    {
        if (dGeom.GetInitialDirection().GetCosOpeningAngle(pGeom.GetInitialDirection()) < params.m_minCosOpeningAngle)
            return false;

        float distanceToClosestHit(std::numeric_limits<float>::max());
        float closeHitFraction1(0.f), closeHitFraction2(0.f);
        if (!FastClusterGeom::ComputeHitDistanceBounded(dGeom, pGeom, close1Sq, close2Sq, maxCut,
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

        if (!hasDaughterZ)
        {
            daughterZ = dGeom.m_pCluster->GetCentroid(dGeom.m_innerLayer).GetZ();
            hasDaughterZ = 1U;
        }

        float parentTrackEnergy(0.f);
        float meanDistanceToHelix(std::numeric_limits<float>::max());
        float closestDistanceToHelix(std::numeric_limits<float>::max());
        ClusterHelixComparisonFast(pandora, dGeom, daughterZ, pGeom, pTracks, bField, params,
            parentTrackEnergy, meanDistanceToHelix, closestDistanceToHelix);

        outContact = ChargedClusterContact(dGeom.m_pCluster, pGeom.m_pCluster,
            nContactLayers, contactFraction, coneFraction1, coneFraction2, coneFraction3,
            closeHitFraction1, closeHitFraction2, distanceToClosestHit,
            parentTrackEnergy, meanDistanceToHelix, closestDistanceToHelix);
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
    const float bField(pandora.GetPlugins()->GetBFieldPlugin()->GetBField(CartesianVector(0.f, 0.f, 0.f)));

    const int nInit(static_cast<int>(pClusterList->size()));
    std::vector<const Cluster *> clusters(nInit, nullptr);

    m_ptrToCid.clear();
    m_ptrToCid.reserve(static_cast<std::size_t>(nInit) * 2U);
    m_cachedCorrectionLayer.assign(nInit, -1);
    m_cachedIsLeaving.assign(nInit, -1);

    std::vector<uint8_t> alive(nInit, 1U);
    std::vector<uint8_t> isValidParent(nInit, 0U);
    std::vector<uint8_t> isValidDaughter(nInit, 0U);
    std::vector<uint8_t> hasDaughterZ(nInit, 0U);
    std::vector<float> daughterZ(nInit, 0.f);
    std::vector<FastClusterGeom> geoms(nInit);
    std::vector<CachedParentTracks> parentTracks(nInit);
    std::vector<int> lastModifiedPass(nInit, 0);
    std::vector<int> lastEvalPass(nInit, 0);
    std::vector<std::vector<int> > daughterParentCids(nInit);
    std::vector<int> modifiedCids;
    modifiedCids.reserve(256U);

    int initCid(0);
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter, ++initCid)
    {
        const Cluster *const pCluster(*iter);
        clusters[initCid] = pCluster;
        m_ptrToCid.emplace(pCluster, initCid);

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
    }

    const float maxCut(m_contactCutMaxDistance);
    const float singleAxisCut = (maxCut < 1.e18f) ? (maxCut * 1.00001f + 1.e-3f) : std::numeric_limits<float>::max();
    const float cutoffSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 1.0001f + 1.e-3f) : std::numeric_limits<float>::max();
    const float lowerMaxCutSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 0.99999f) : std::numeric_limits<float>::max();
    const float close1Sq(m_contactParameters.m_closeHitDistance1 * m_contactParameters.m_closeHitDistance1);
    const float close2Sq(m_contactParameters.m_closeHitDistance2 * m_contactParameters.m_closeHitDistance2);

    MfrParentSoATable parentTable;
    parentTable.Rebuild(nInit, alive, isValidParent, geoms);
    bool parentTableDirty(false);

    auto evalDaughterFull = [&](const int d, ChargedClusterContactVector &outContacts, std::vector<int> &outCids)
    {
        outContacts.clear();
        outCids.clear();

        const FastClusterGeom &dGeom(geoms[d]);
        const float dMinX(dGeom.m_minX), dMaxX(dGeom.m_maxX);
        const float dMinY(dGeom.m_minY), dMaxY(dGeom.m_maxY);
        const float dMinZ(dGeom.m_minZ), dMaxZ(dGeom.m_maxZ);
        const float dCx(dGeom.m_sphereCentre.GetX());
        const float dCy(dGeom.m_sphereCentre.GetY());
        const float dCz(dGeom.m_sphereCentre.GetZ());
        const float dRad(dGeom.m_sphereRadius);

        const std::size_t nP(parentTable.m_cid.size());
        if (0U == nP)
            return;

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

        ChargedClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);

        for (std::size_t k = 0U; k < nP; ++k)
        {
            const float ax = (dMinX > pMaxX[k]) ? (dMinX - pMaxX[k]) : ((pMinX[k] > dMaxX) ? (pMinX[k] - dMaxX) : 0.f);
            if (ax > singleAxisCut)
                continue;

            const float ay = (dMinY > pMaxY[k]) ? (dMinY - pMaxY[k]) : ((pMinY[k] > dMaxY) ? (pMinY[k] - dMaxY) : 0.f);
            if (ay > singleAxisCut)
                continue;

            const float az = (dMinZ > pMaxZ[k]) ? (dMinZ - pMaxZ[k]) : ((pMinZ[k] > dMaxZ) ? (pMinZ[k] - dMaxZ) : 0.f);
            if (az > singleAxisCut)
                continue;

            const float aabbDistSq(((ax * ax) + (ay * ay)) + (az * az));
            if (aabbDistSq > cutoffSq)
                continue;
            if ((aabbDistSq > lowerMaxCutSq) && (std::sqrt(aabbDistSq) > maxCut))
                continue;

            const int q(pCid[k]);
            if (q == d)
                continue;

            const float sdx(dCx - pCx[k]);
            const float sdy(dCy - pCy[k]);
            const float sdz(dCz - pCz[k]);
            const float centreSep(std::sqrt(((sdx * sdx) + (sdy * sdy)) + (sdz * sdz)));
            if ((centreSep - dRad - pRad[k]) > maxCut)
                continue;

            if (!EvaluateChargedGates3To5(pandora, dGeom, hasDaughterZ[d], daughterZ[d], geoms[q], parentTracks[q],
                    bField, m_contactParameters, close1Sq, close2Sq, maxCut, candidate))
            {
                continue;
            }

            if (this->PassesClusterContactCuts(candidate))
            {
                outContacts.push_back(candidate);
                outCids.push_back(q);
            }
        }
    };

    int passIdx(0);
    bool isFirstPass(true), shouldRecalculate(true);

    ClusterSet affectedClusters;
    ChargedClusterContactMap chargedClusterContactMap;

    ChargedClusterContactVector scratchContacts;
    std::vector<int> scratchCids;
    ChargedClusterContactVector newContacts;
    std::vector<int> newCids;
    std::vector<int> affectedCids;

    StatusCode finalStatus(STATUS_CODE_SUCCESS);

    while (shouldRecalculate)
    {
        ++passIdx;
        shouldRecalculate = false;
        const Cluster *pBestParentCluster(NULL), *pBestDaughterCluster(NULL);

        if (isFirstPass)
        {
            for (int d = 0; d < nInit; ++d)
            {
                if (!isValidDaughter[d])
                    continue;

                evalDaughterFull(d, scratchContacts, scratchCids);
                if (!scratchContacts.empty())
                {
                    chargedClusterContactMap[clusters[d]].swap(scratchContacts);
                    daughterParentCids[d].swap(scratchCids);
                }
                lastEvalPass[d] = passIdx;
            }
            isFirstPass = false;
        }
        else
        {
            affectedCids.clear();
            affectedCids.reserve(affectedClusters.size());
            for (ClusterSet::const_iterator iter = affectedClusters.begin(), iterEnd = affectedClusters.end(); iter != iterEnd; ++iter)
            {
                std::unordered_map<const Cluster *, int>::const_iterator mapIt = m_ptrToCid.find(*iter);
                if (m_ptrToCid.end() != mapIt)
                    affectedCids.push_back(mapIt->second);
            }
            std::sort(affectedCids.begin(), affectedCids.end());

            ChargedClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);

            for (std::size_t idxA = 0U, nA = affectedCids.size(); idxA < nA; ++idxA)
            {
                const int d(affectedCids[idxA]);
                if (!alive[d])
                    continue;

                const Cluster *const pDaughter(clusters[d]);
                ChargedClusterContactMap::iterator existingIt = chargedClusterContactMap.find(pDaughter);

                if (!isValidDaughter[d])
                {
                    if (chargedClusterContactMap.end() != existingIt)
                        chargedClusterContactMap.erase(existingIt);
                    daughterParentCids[d].clear();
                    lastEvalPass[d] = 0;
                    continue;
                }

                const int last(lastEvalPass[d]);
                if (0 == last)
                {
                    if (parentTableDirty)
                    {
                        parentTable.Rebuild(nInit, alive, isValidParent, geoms);
                        parentTableDirty = false;
                    }

                    evalDaughterFull(d, scratchContacts, scratchCids);
                    if (scratchContacts.empty())
                    {
                        if (chargedClusterContactMap.end() != existingIt)
                            chargedClusterContactMap.erase(existingIt);
                        daughterParentCids[d].clear();
                    }
                    else
                    {
                        chargedClusterContactMap[pDaughter].swap(scratchContacts);
                        daughterParentCids[d].swap(scratchCids);
                    }
                    lastEvalPass[d] = passIdx;
                    continue;
                }

                // Incremental evaluation against dirty parents modified at pass >= last
                newContacts.clear();
                newCids.clear();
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

                    if (!EvaluateChargedGates3To5(pandora, dGeom, hasDaughterZ[d], daughterZ[d], pGeom, parentTracks[q],
                            bField, m_contactParameters, close1Sq, close2Sq, maxCut, candidate))
                    {
                        continue;
                    }

                    if (this->PassesClusterContactCuts(candidate))
                    {
                        newContacts.push_back(candidate);
                        newCids.push_back(q);
                    }
                }

                // Merge kept old contacts (alive && lastModifiedPass < last) with newContacts in ascending cid order
                scratchContacts.clear();
                scratchCids.clear();

                if (chargedClusterContactMap.end() != existingIt)
                {
                    const ChargedClusterContactVector &oldContacts(existingIt->second);
                    const std::vector<int> &oldCids(daughterParentCids[d]);
                    const std::size_t nOld(oldCids.size());
                    const std::size_t nNew(newCids.size());
                    scratchContacts.reserve(nOld + nNew);
                    scratchCids.reserve(nOld + nNew);

                    std::size_t iOld(0U), iNew(0U);
                    while ((iOld < nOld) || (iNew < nNew))
                    {
                        while (iOld < nOld)
                        {
                            const int oldQ(oldCids[iOld]);
                            if (alive[oldQ] && (lastModifiedPass[oldQ] < last))
                                break;
                            ++iOld;
                        }

                        if ((iOld < nOld) && (iNew < nNew))
                        {
                            if (oldCids[iOld] < newCids[iNew])
                            {
                                scratchContacts.push_back(oldContacts[iOld]);
                                scratchCids.push_back(oldCids[iOld]);
                                ++iOld;
                            }
                            else
                            {
                                scratchContacts.push_back(newContacts[iNew]);
                                scratchCids.push_back(newCids[iNew]);
                                ++iNew;
                            }
                        }
                        else if (iOld < nOld)
                        {
                            scratchContacts.push_back(oldContacts[iOld]);
                            scratchCids.push_back(oldCids[iOld]);
                            ++iOld;
                        }
                        else if (iNew < nNew)
                        {
                            scratchContacts.push_back(newContacts[iNew]);
                            scratchCids.push_back(newCids[iNew]);
                            ++iNew;
                        }
                    }

                    if (scratchContacts.empty())
                    {
                        chargedClusterContactMap.erase(existingIt);
                        daughterParentCids[d].clear();
                    }
                    else
                    {
                        existingIt->second.swap(scratchContacts);
                        daughterParentCids[d].swap(scratchCids);
                    }
                }
                else if (!newContacts.empty())
                {
                    chargedClusterContactMap[pDaughter].swap(newContacts);
                    daughterParentCids[d].swap(newCids);
                }

                lastEvalPass[d] = passIdx;
            }
        }

        finalStatus = this->GetClusterMergingCandidates(chargedClusterContactMap, pBestParentCluster, pBestDaughterCluster);
        if (STATUS_CODE_SUCCESS != finalStatus)
            break;

        if ((NULL != pBestParentCluster) && (NULL != pBestDaughterCluster))
        {
            finalStatus = this->GetAffectedClusters(chargedClusterContactMap, pBestParentCluster, pBestDaughterCluster, affectedClusters);
            if (STATUS_CODE_SUCCESS != finalStatus)
                break;

            chargedClusterContactMap.erase(chargedClusterContactMap.find(pBestDaughterCluster));
            shouldRecalculate = true;

            const int bestParentCid(m_ptrToCid.at(pBestParentCluster));
            const int bestDaughterCid(m_ptrToCid.at(pBestDaughterCluster));
            daughterParentCids[bestDaughterCid].clear();
            alive[bestDaughterCid] = 0U;

            finalStatus = PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pBestDaughterCluster);
            if (STATUS_CODE_SUCCESS != finalStatus)
                break;

            const bool isNonLepton(!pParticleId->IsMuon(pBestParentCluster) && !pParticleId->IsElectron(pBestParentCluster));
            const bool hasTracks(!pBestParentCluster->GetAssociatedTrackList().empty());
            const bool validP(isNonLepton && hasTracks);
            const bool validD(isNonLepton && !hasTracks &&
                (pBestParentCluster->GetNCaloHits() >= m_minDaughterCaloHits) &&
                (pBestParentCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy));

            isValidParent[bestParentCid] = validP ? 1U : 0U;
            isValidDaughter[bestParentCid] = validD ? 1U : 0U;
            hasDaughterZ[bestParentCid] = 0U;
            m_cachedCorrectionLayer[bestParentCid] = -1;
            m_cachedIsLeaving[bestParentCid] = -1;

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

    m_ptrToCid.clear();
    m_cachedCorrectionLayer.clear();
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
