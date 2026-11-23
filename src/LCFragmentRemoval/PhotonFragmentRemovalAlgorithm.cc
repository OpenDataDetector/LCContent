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
    struct PfrParentSoATable
    {
        std::vector<int>            m_cid;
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

        void Rebuild(const int nInit, const std::vector<uint8_t> &alive, const std::vector<uint8_t> &isValidParent,
            const std::vector<FastClusterGeom> &geoms)
        {
            m_cid.clear();
            m_innerLayer.clear();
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
                m_innerLayer.push_back(g.m_innerLayer);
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

    inline bool EvaluatePhotonGates3To5(const Pandora &pandora, const FastClusterGeom &dGeom, const FastClusterGeom &pGeom,
        const float algMinCosOpeningAngle, const ClusterContact::Parameters &params,
        const float close1Sq, const float close2Sq, const float maxCut, ClusterContact &outContact)
    {
        const float cosOpeningAngle(dGeom.GetInitialDirection().GetCosOpeningAngle(pGeom.GetInitialDirection()));
        if (cosOpeningAngle < algMinCosOpeningAngle)
            return false;

        if ((maxCut < 1.e18f) && (cosOpeningAngle < params.m_minCosOpeningAngle))
            return false;

        float distanceToClosestHit(std::numeric_limits<float>::max());
        float closeHitFraction1(0.f), closeHitFraction2(0.f);
        if (cosOpeningAngle >= params.m_minCosOpeningAngle)
        {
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
    std::unordered_map<const Cluster *, int> ptrToCid;
    ptrToCid.reserve(static_cast<std::size_t>(nInit) * 2U);

    std::vector<uint8_t> alive(nInit, 1U);
    std::vector<uint8_t> isValidParent(nInit, 0U);
    std::vector<uint8_t> isValidDaughter(nInit, 0U);
    std::vector<FastClusterGeom> geoms(nInit);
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
        ptrToCid.emplace(pCluster, initCid);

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
    }

    const float maxCut(m_contactCutMaxDistance);
    const float singleAxisCut = (maxCut < 1.e18f) ? (maxCut * 1.00001f + 1.e-3f) : std::numeric_limits<float>::max();
    const float sphereSafeCut = (maxCut < 1.e18f) ? (maxCut * 1.0001f + 1.e-3f) : std::numeric_limits<float>::max();
    const float cutoffSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 1.0001f + 1.e-3f) : std::numeric_limits<float>::max();
    const float lowerMaxCutSq = (maxCut < 1.e18f) ? ((maxCut * maxCut) * 0.99999f) : std::numeric_limits<float>::max();
    const float close1Sq(m_contactParameters.m_closeHitDistance1 * m_contactParameters.m_closeHitDistance1);
    const float close2Sq(m_contactParameters.m_closeHitDistance2 * m_contactParameters.m_closeHitDistance2);

    PfrParentSoATable parentTable;
    parentTable.Rebuild(nInit, alive, isValidParent, geoms);
    bool parentTableDirty(false);

    auto evalDaughterFull = [&](const int d, ClusterContactVector &outContacts, std::vector<int> &outCids)
    {
        outContacts.clear();
        outCids.clear();

        const FastClusterGeom &dGeom(geoms[d]);
        const unsigned int maxParentInnerLayer(dGeom.m_innerLayer + m_innerLayerTolerance);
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

        ClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f);

        for (std::size_t k = 0U; k < nP; ++k)
        {
            if (pInner[k] > maxParentInnerLayer)
                continue;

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
            if ((centreSep - dRad - pRad[k]) > sphereSafeCut)
                continue;

            if (!EvaluatePhotonGates3To5(pandora, dGeom, geoms[q], m_minCosOpeningAngle, m_contactParameters,
                    close1Sq, close2Sq, maxCut, candidate))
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

    unsigned int nPasses(0U);
    int passIdx(0);
    bool isFirstPass(true), shouldRecalculate(true);

    ClusterSet affectedClusters;
    ClusterContactMap clusterContactMap;

    ClusterContactVector scratchContacts;
    std::vector<int> scratchCids;
    ClusterContactVector newContacts;
    std::vector<int> newCids;
    std::vector<int> affectedCids;

    while ((nPasses++ < m_nMaxPasses) && shouldRecalculate)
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
                    clusterContactMap[clusters[d]].swap(scratchContacts);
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
                std::unordered_map<const Cluster *, int>::const_iterator mapIt = ptrToCid.find(*iter);
                if (ptrToCid.end() != mapIt)
                    affectedCids.push_back(mapIt->second);
            }
            std::sort(affectedCids.begin(), affectedCids.end());

            ClusterContact candidate(nullptr, nullptr, 0U, 0.f, 0.f, 0.f, 0.f, 0.f);

            for (std::size_t idxA = 0U, nA = affectedCids.size(); idxA < nA; ++idxA)
            {
                const int d(affectedCids[idxA]);
                if (!alive[d])
                    continue;

                const Cluster *const pDaughter(clusters[d]);
                ClusterContactMap::iterator existingIt = clusterContactMap.find(pDaughter);

                if (!isValidDaughter[d])
                {
                    if (clusterContactMap.end() != existingIt)
                        clusterContactMap.erase(existingIt);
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
                        if (clusterContactMap.end() != existingIt)
                            clusterContactMap.erase(existingIt);
                        daughterParentCids[d].clear();
                    }
                    else
                    {
                        clusterContactMap[pDaughter].swap(scratchContacts);
                        daughterParentCids[d].swap(scratchCids);
                    }
                    lastEvalPass[d] = passIdx;
                    continue;
                }

                // Incremental evaluation against dirty parents modified at pass >= last
                newContacts.clear();
                newCids.clear();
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

                    const float centreSep(std::sqrt(dGeom.m_sphereCentre.GetDistanceSquared(pGeom.m_sphereCentre)));
                    if ((centreSep - dGeom.m_sphereRadius - pGeom.m_sphereRadius) > sphereSafeCut)
                        continue;

                    if (!EvaluatePhotonGates3To5(pandora, dGeom, pGeom, m_minCosOpeningAngle, m_contactParameters,
                            close1Sq, close2Sq, maxCut, candidate))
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

                if (clusterContactMap.end() != existingIt)
                {
                    const ClusterContactVector &oldContacts(existingIt->second);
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
                        clusterContactMap.erase(existingIt);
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
                    clusterContactMap[pDaughter].swap(newContacts);
                    daughterParentCids[d].swap(newCids);
                }

                lastEvalPass[d] = passIdx;
            }
        }

        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetClusterMergingCandidates(clusterContactMap, pBestParentCluster,
            pBestDaughterCluster));

        if ((NULL != pBestParentCluster) && (NULL != pBestDaughterCluster))
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetAffectedClusters(clusterContactMap, pBestParentCluster,
                pBestDaughterCluster, affectedClusters));

            clusterContactMap.erase(clusterContactMap.find(pBestDaughterCluster));
            shouldRecalculate = true;

            const int bestParentCid(ptrToCid.at(pBestParentCluster));
            const int bestDaughterCid(ptrToCid.at(pBestDaughterCluster));
            daughterParentCids[bestDaughterCid].clear();
            alive[bestDaughterCid] = 0U;

            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster,
                pBestDaughterCluster));

            PandoraContentApi::Cluster::Metadata metadata;
            metadata.m_particleId = PHOTON;
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Cluster::AlterMetadata(*this, pBestParentCluster, metadata));

            const bool hasTracks(!pBestParentCluster->GetAssociatedTrackList().empty());
            const bool validP(!hasTracks && pBestParentCluster->PassPhotonId(pandora));
            const bool validD(!hasTracks &&
                (pBestParentCluster->GetNCaloHits() >= m_minDaughterCaloHits) &&
                (pBestParentCluster->GetHadronicEnergy() >= m_minDaughterHadronicEnergy) &&
                (!m_useOnlyPhotonLikeDaughters || this->IsPhotonLike(pBestParentCluster)));

            isValidParent[bestParentCid] = validP ? 1U : 0U;
            isValidDaughter[bestParentCid] = validD ? 1U : 0U;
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
