/**
 *  @file   LCContent/src/LCFragmentRemoval/PhotonFragmentMergingBaseAlgorithm.cc
 *
 *  @brief  Implementation of the photon fragment merging algorithm base class.
 *
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "Helpers/ClusterFitHelper.h"

#include "LCFragmentRemoval/PhotonFragmentMergingBaseAlgorithm.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/FastClusterGeom.h"
#include "LCHelpers/FragmentRemovalHelper.h"
#include "LCHelpers/SortingHelper.h"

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
    struct PfmClusterCache
    {
        FastClusterGeom             m_geom;
        std::vector<float>          m_lEmEnergy;
        mutable CartesianVector     m_emWeightedPos;
        mutable int8_t              m_emPosState;       // 0 = uncomputed, 1 = valid, -1 = throws NOT_FOUND
        mutable int8_t              m_crossedGapState;  // -1 = uncomputed, 0 = false, 1 = true

        PfmClusterCache() :
            m_emWeightedPos(0.f, 0.f, 0.f),
            m_emPosState(0),
            m_crossedGapState(-1)
        {
        }

        void Build(const Cluster *const pCluster)
        {
            m_geom.Build(pCluster);
            m_lEmEnergy.clear();
            m_emPosState = 0;
            m_crossedGapState = -1;

            if (0U == m_geom.m_actualHits)
                return;

            m_lEmEnergy.reserve(m_geom.m_actualHits);
            const OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
            for (OrderedCaloHitList::const_iterator iter = ohl.begin(), iterEnd = ohl.end(); iter != iterEnd; ++iter)
            {
                const CaloHitList *const pCaloHitList(iter->second);
                if ((nullptr == pCaloHitList) || pCaloHitList->empty())
                    continue;

                for (CaloHitList::const_iterator hIter = pCaloHitList->begin(), hIterEnd = pCaloHitList->end(); hIter != hIterEnd; ++hIter)
                    m_lEmEnergy.push_back((*hIter)->GetElectromagneticEnergy());
            }
        }

        const CartesianVector &GetEMWeightedPosition() const
        {
            if (0 == m_emPosState)
            {
                try
                {
                    m_emWeightedPos = FragmentRemovalHelper::GetEMEnergyWeightedPosition(m_geom.m_pCluster);
                    m_emPosState = 1;
                }
                catch (StatusCodeException &)
                {
                    m_emPosState = -1;
                    throw;
                }
            }
            else if (m_emPosState < 0)
            {
                throw StatusCodeException(STATUS_CODE_NOT_FOUND);
            }
            return m_emWeightedPos;
        }

        bool DoesClusterCrossGap(const Pandora &pandora, const int maxLayer) const
        {
            if (m_crossedGapState < 0)
            {
                const bool crossed(ClusterHelper::DoesClusterCrossGapRegion(pandora, m_geom.m_pCluster, 0, maxLayer));
                m_crossedGapState = crossed ? 1 : 0;
            }
            return (0 != m_crossedGapState);
        }
    };

    struct PfmParentSoA
    {
        std::vector<unsigned int>   m_actualHits;
        std::vector<unsigned int>   m_innerLayer;
        std::vector<unsigned int>   m_outerLayer;
        std::vector<float>          m_minX;
        std::vector<float>          m_maxX;
        std::vector<float>          m_minY;
        std::vector<float>          m_maxY;
        std::vector<float>          m_minZ;
        std::vector<float>          m_maxZ;

        void Init(const std::vector<PfmClusterCache> &caches)
        {
            const std::size_t n(caches.size());
            m_actualHits.resize(n);
            m_innerLayer.resize(n);
            m_outerLayer.resize(n);
            m_minX.resize(n);
            m_maxX.resize(n);
            m_minY.resize(n);
            m_maxY.resize(n);
            m_minZ.resize(n);
            m_maxZ.resize(n);
            for (std::size_t i = 0U; i < n; ++i)
                this->UpdateEntry(i, caches[i]);
        }

        inline void UpdateEntry(const std::size_t idx, const PfmClusterCache &c)
        {
            m_actualHits[idx] = c.m_geom.m_actualHits;
            m_innerLayer[idx] = c.m_geom.m_innerLayer;
            m_outerLayer[idx] = c.m_geom.m_outerLayer;
            m_minX[idx] = c.m_geom.m_minX;
            m_maxX[idx] = c.m_geom.m_maxX;
            m_minY[idx] = c.m_geom.m_minY;
            m_maxY[idx] = c.m_geom.m_maxY;
            m_minZ[idx] = c.m_geom.m_minZ;
            m_maxZ[idx] = c.m_geom.m_maxZ;
        }
    };

    /**
     *  @brief  Non-throwing O(L_P + L_D) exact SoA equivalent of
     *          FragmentRemovalHelper::GetEMEnergyWeightedLayerSeparation(pParentCluster, pDaughterCluster)
     */
    inline bool ComputeEMWeightedLayerSepFast(const PfmClusterCache &parentCache, const PfmClusterCache &daughterCache,
        float &weightedLayerSeparation)
    {
        const FastClusterGeom &geomI(parentCache.m_geom);
        const FastClusterGeom &geomJ(daughterCache.m_geom);

        const std::size_t nLI(geomI.m_layers.size());
        const std::size_t nLJ(geomJ.m_layers.size());
        if ((0U == nLI) || (0U == nLJ))
            return false;

        const FastLayerSpan *const layersI(&geomI.m_layers[0]);
        const FastLayerSpan *const layersJ(&geomJ.m_layers[0]);
        const float *const lxI(&geomI.m_lx[0]);
        const float *const lyI(&geomI.m_ly[0]);
        const float *const lzI(&geomI.m_lz[0]);
        const float *const lxJ(&geomJ.m_lx[0]);
        const float *const lyJ(&geomJ.m_ly[0]);
        const float *const lzJ(&geomJ.m_lz[0]);
        const float *const emJ(&daughterCache.m_lEmEnergy[0]);

        std::size_t idxI(0U), idxJ(0U);
        float energySum(0.f), weightedDistance(0.f);

        while ((idxI < nLI) && (idxJ < nLJ))
        {
            const unsigned int layerI(layersI[idxI].m_pseudoLayer);
            const unsigned int layerJ(layersJ[idxJ].m_pseudoLayer);

            if (layerI < layerJ)
            {
                ++idxI;
                continue;
            }
            if (layerJ < layerI)
            {
                ++idxJ;
                continue;
            }

            const FastLayerSpan &sI(layersI[idxI]);
            const FastLayerSpan &sJ(layersJ[idxJ]);
            ++idxI;
            ++idxJ;

            bool isDistanceFound(false);
            float clusterJLayerEnergy(0.f);
            float closestDistanceSquared(std::numeric_limits<float>::max());

            const unsigned int endI(sI.m_start + sI.m_count);
            const unsigned int endJ(sJ.m_start + sJ.m_count);

            for (unsigned int b = sJ.m_start; b < endJ; ++b)
            {
                const float jx(lxJ[b]);
                const float jy(lyJ[b]);
                const float jz(lzJ[b]);

                for (unsigned int a = sI.m_start; a < endI; ++a)
                {
                    const float dx(lxI[a] - jx);
                    const float dy(lyI[a] - jy);
                    const float dz(lzI[a] - jz);
                    const float distanceSquared(((dx * dx) + (dy * dy)) + (dz * dz));

                    if (distanceSquared < closestDistanceSquared)
                    {
                        isDistanceFound = true;
                        closestDistanceSquared = distanceSquared;
                    }
                }

                clusterJLayerEnergy += emJ[b];
            }

            if (!isDistanceFound)
                continue;

            energySum += clusterJLayerEnergy;
            weightedDistance += std::sqrt(closestDistanceSquared) * clusterJLayerEnergy;
        }

        if (energySum < std::numeric_limits<float>::epsilon())
            return false;

        weightedLayerSeparation = (weightedDistance / energySum);
        return true;
    }

    /**
     *  @brief  Exact closest hit-to-hit distance matching ClusterHelper::GetDistanceToClosestHit(pDaughter, pParent)
     */
    inline float ComputeExactClosestHitDistance(const FastClusterGeom &dGeom, const FastClusterGeom &pGeom)
    {
        if ((0U == dGeom.m_actualHits) || (0U == pGeom.m_actualHits))
            return std::numeric_limits<float>::max();

        float minDistanceSquared(std::numeric_limits<float>::max());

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
                const float boxDistSq = FastClusterGeom::BoxBoxDistSq(
                    leaf.m_minX, leaf.m_minY, leaf.m_minZ, leaf.m_maxX, leaf.m_maxY, leaf.m_maxZ,
                    pGeom.m_minX, pGeom.m_minY, pGeom.m_minZ, pGeom.m_maxX, pGeom.m_maxY, pGeom.m_maxZ);

                if (boxDistSq >= minDistanceSquared)
                    continue;

                const int start(leaf.m_leftOrStart);
                const int end(start + leaf.m_count);
                for (int i = start; i < end; ++i)
                {
                    const float d2(pGeom.NearestSquaredBounded(dbx[i], dby[i], dbz[i], minDistanceSquared));
                    if (d2 < minDistanceSquared)
                        minDistanceSquared = d2;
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
                const float d2(pGeom.NearestSquaredBounded(dlx[i], dly[i], dlz[i], minDistanceSquared));
                if (d2 < minDistanceSquared)
                    minDistanceSquared = d2;
            }
        }

        return std::sqrt(minDistanceSquared);
    }
} // anonymous namespace

PhotonFragmentMergingBaseAlgorithm::PhotonFragmentMergingBaseAlgorithm() :
    m_transProfileEcalOnly(true),
    m_transProfileMaxLayer(0),
    m_minWeightedLayerSeparation(0.f),
    m_maxWeightedLayerSeparation(80.f),
    m_lowEnergyOfCandidateClusterThreshold(1.f),
    m_minRatioTotalShowerPeakEnergyToTotalEnergyThreshold(0.9f),
    m_weightedLayerSeparationPhotonNeutralThresholdLow1(20.f),
    m_weightedLayerSeparationPhotonNeutralThresholdLow2(50.f),
    m_hitSeparationPhotonNeutralThresholdLow2(50.f),
    m_nCaloHitsCandidatePhotonNeutralThresholdLow2(10),
    m_hitSeparationPhotonNeutralThresholdLow3(15.f),
    m_energyRatioCandidateToMainNeutralThresholdLow3(0.01f),
    m_weightedLayerSeparationPhotonNeutralThresholdLow3(40.f),
    m_weightedLayerSeparationPhotonNeutralThresholdHigh1(12.f),
    m_energyRatioCandidatePeakToClusterNeutralThresholdHigh1(0.4f),
    m_energyRatioMainPeakToClusterNeutralThresholdHigh1(0.9f),
    m_triangularEnergyRatioMainPeakToClusterNeutralThresholdHigh1(0.5f),
    m_triangularSumEnergyRatioMainPeakToClusterNeutralThresholdHigh1(0.85f),
    m_squareEnergyRatioCandidatePeakToClusterNeutralThresholdHigh1(0.1f),
    m_squareEnergyRatioMainPeakToClusterNeutralThresholdHigh1(1.5f),
    m_energyRatioCandidateToMainNeutralThresholdHigh1(0.1f),
    m_hitSeparationPhotonNeutralThresholdHigh2(20.f),
    m_energyRatioCandidateToMainNeutralThresholdHigh2(0.02f),
    m_weightedLayerSeparationPhotonNeutralThresholdHigh2(40.f),
    m_weightedLayerSeparationPhotonPhotonThresholdLow1(20.f),
    m_energyRatioCandidatePeakToClusterPhotonThresholdLow1(0.7f),
    m_weightedLayerSeparationPhotonPhotonThresholdLow2(20.f),
    m_energyOfCandidateClusterPhotonPhotonThresholdLow2(0.2f),
    m_weightedLayerSeparationPhotonPhotonThresholdLow3(30.f),
    m_nCaloHitsCandidatePhotonPhotonThresholdLow3(20),
    m_centroidSeparationPhotonPhotonThresholdLow4(30.f),
    m_nCaloHitsCandidatePhotonPhotonThresholdLow4(10),
    m_weightedLayerSeparationPhotonPhotonThresholdHigh1(15.f),
    m_energyRatioCandidatePeakToClusterPhotonThresholdHigh1(0.4f),
    m_energyRatioMainPeakToClusterPhotonThresholdHigh1(0.9f),
    m_triangularEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1(0.5f),
    m_triangularSumEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1(0.85f),
    m_linearEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1(0.1f),
    m_linearEnergyRatioMainPeakToClusterPhotonThresholdHigh1(1.5f),
    m_smallCandidateFractionThresholdLow(0.5f)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::Run()
{
    // ATTN Implicit assumption that individual physical layers in the ECAL will always correspond to individual pseudo layers
    // Also ECAL BARREL has same layer as ECAL ENDCAP and ecal is the first inner detector
    if (m_transProfileEcalOnly && m_transProfileMaxLayer <= 0)
    {
        m_transProfileMaxLayer = PandoraContentApi::GetPlugins(*this)->GetPseudoLayerPlugin()->GetPseudoLayerAtIp() +
            PandoraContentApi::GetGeometry(*this)->GetSubDetector(ECAL_BARREL).GetNLayers();
    }

    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetAffectedClusterList(pClusterList));

    ClusterVector photonClusterVec, neutralClusterVec, unusedClusterVec;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetAffectedClusterVec(pClusterList, photonClusterVec, neutralClusterVec, unusedClusterVec));

    if (!photonClusterVec.empty())
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->MergePhotonFragmentWithPhotons(photonClusterVec));

    if (!photonClusterVec.empty() && !neutralClusterVec.empty())
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->MergeNeutralFragmentWithPhotons(photonClusterVec, neutralClusterVec));

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->DeleteClusters(photonClusterVec, neutralClusterVec, unusedClusterVec));

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::GetAffectedClusterVec(const ClusterList *const pClusterList, ClusterVector &photonClusterVec,
    ClusterVector &neutralClusterVec, ClusterVector &unusedClusterVec) const
{
    for (ClusterList::const_iterator iter = pClusterList->begin(), iterEnd = pClusterList->end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;

        if (pCluster->GetParticleId() == PHOTON)
        {
            photonClusterVec.push_back(pCluster);
        }
        else if (!pCluster->GetAssociatedTrackList().empty())
        {
            unusedClusterVec.push_back(pCluster);
        }
        else if (pCluster->GetElectromagneticEnergy() < std::numeric_limits<float>::epsilon())
        {
            unusedClusterVec.push_back(pCluster);
        }
        else if (pCluster->PassPhotonId(this->GetPandora()))
        {
            photonClusterVec.push_back(pCluster);
        }
        else
        {
            neutralClusterVec.push_back(pCluster);
        }
    }

    std::sort(photonClusterVec.begin(), photonClusterVec.end(), SortingHelper::SortClustersByNHits);
    std::sort(neutralClusterVec.begin(), neutralClusterVec.end(), SortingHelper::SortClustersByNHits);
    std::sort(unusedClusterVec.begin(), unusedClusterVec.end(), SortingHelper::SortClustersByNHits);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::MergePhotonFragmentWithPhotons(ClusterVector &photonClusterVec) const
{
    const std::size_t nPhotons(photonClusterVec.size());
    if (nPhotons < 2U)
        return STATUS_CODE_SUCCESS;

    std::vector<PfmClusterCache> photonCaches(nPhotons);
    for (std::size_t i = 0U; i < nPhotons; ++i)
    {
        if (NULL != photonClusterVec[i])
            photonCaches[i].Build(photonClusterVec[i]);
    }

    PfmParentSoA pSoA;
    pSoA.Init(photonCaches);

    const unsigned int *const pHits(&pSoA.m_actualHits[0]);
    const unsigned int *const pInner(&pSoA.m_innerLayer[0]);
    const unsigned int *const pOuter(&pSoA.m_outerLayer[0]);
    const float *const pMinX(&pSoA.m_minX[0]);
    const float *const pMaxX(&pSoA.m_maxX[0]);
    const float *const pMinY(&pSoA.m_minY[0]);
    const float *const pMaxY(&pSoA.m_maxY[0]);
    const float *const pMinZ(&pSoA.m_minZ[0]);
    const float *const pMaxZ(&pSoA.m_maxZ[0]);

    const CartesianVector zAxis(0.f, 0.f, 1.f);

    for (int iD = static_cast<int>(nPhotons) - 1; iD >= 0; --iD)
    {
        const Cluster *const pDaughterCluster(photonClusterVec[iD]);
        if (NULL == pDaughterCluster)
            continue;

        const PfmClusterCache &dCache(photonCaches[iD]);
        if (0U == dCache.m_geom.m_actualHits)
            continue;

        const unsigned int dInner(dCache.m_geom.m_innerLayer);
        const unsigned int dOuter(dCache.m_geom.m_outerLayer);
        const float dMinX(dCache.m_geom.m_minX), dMaxX(dCache.m_geom.m_maxX);
        const float dMinY(dCache.m_geom.m_minY), dMaxY(dCache.m_geom.m_maxY);
        const float dMinZ(dCache.m_geom.m_minZ), dMaxZ(dCache.m_geom.m_maxZ);

        const Cluster *pBestParentCluster(NULL);
        int bestParentIdx(-1);
        float bestClusterSeparation(std::numeric_limits<float>::max());

        for (int iP = iD - 1; iP >= 0; --iP)
        {
            const Cluster *const pParentCluster(photonClusterVec[iP]);
            if (NULL == pParentCluster)
                continue;

            if ((0U == pHits[iP]) || (pInner[iP] > dOuter) || (dInner > pOuter[iP]))
                continue;

            const float maxAllowedSep = (m_maxWeightedLayerSeparation < bestClusterSeparation) ?
                m_maxWeightedLayerSeparation : bestClusterSeparation;

            if (maxAllowedSep < 0.f)
                continue;

            if (maxAllowedSep < 1.e18f)
            {
                const float safeSep(maxAllowedSep * 1.001f + 1.e-2f);
                const float ax = (dMinX > pMaxX[iP]) ? (dMinX - pMaxX[iP]) : ((pMinX[iP] > dMaxX) ? (pMinX[iP] - dMaxX) : 0.f);
                if (ax > safeSep)
                    continue;

                const float ay = (dMinY > pMaxY[iP]) ? (dMinY - pMaxY[iP]) : ((pMinY[iP] > dMaxY) ? (pMinY[iP] - dMaxY) : 0.f);
                if (ay > safeSep)
                    continue;

                const float az = (dMinZ > pMaxZ[iP]) ? (dMinZ - pMaxZ[iP]) : ((pMinZ[iP] > dMaxZ) ? (pMinZ[iP] - dMaxZ) : 0.f);
                if (az > safeSep)
                    continue;

                const float aabbDistSq(((ax * ax) + (ay * ay)) + (az * az));
                if (aabbDistSq > (safeSep * safeSep))
                    continue;
            }

            float clusterSeparation(0.f);
            const PfmClusterCache &pCache(photonCaches[iP]);
            if (!ComputeEMWeightedLayerSepFast(pCache, dCache, clusterSeparation))
                continue;

            if ((clusterSeparation > m_maxWeightedLayerSeparation) ||
                (clusterSeparation < m_minWeightedLayerSeparation) ||
                (clusterSeparation > bestClusterSeparation))
            {
                continue;
            }

            try
            {
                PhotonFragmentMergingBaseAlgorithm::Parameters parameters;

                ShowerProfilePlugin::ShowerPeakList showerPeakList;
                PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetShowerPeakList(pParentCluster, pDaughterCluster, showerPeakList));

                const ClusterFitResult &parentFitResult(pParentCluster->GetFitToAllHitsResult());
                const ClusterFitResult &daughterFitResult(pDaughterCluster->GetFitToAllHitsResult());
                const CartesianVector &parentCentroid(pCache.GetEMWeightedPosition());
                const CartesianVector &daughterCentroid(dCache.GetEMWeightedPosition());

                parameters.m_weightedLayerSeparation = clusterSeparation;
                parameters.m_energyOfMainCluster = pParentCluster->GetElectromagneticEnergy();
                parameters.m_energyOfCandidateCluster = pDaughterCluster->GetElectromagneticEnergy();

                parameters.m_energyOfMainPeak = 0.f;
                if (showerPeakList.size() > 0U)
                {
                    for (CaloHitList::const_iterator iter = showerPeakList.at(0).GetPeakCaloHitList().begin(),
                        iterEnd = showerPeakList.at(0).GetPeakCaloHitList().end(); iter != iterEnd; ++iter)
                    {
                        parameters.m_energyOfMainPeak += (*iter)->GetElectromagneticEnergy();
                    }
                }
                parameters.m_energyOfCandidatePeak = 0.f;
                if (showerPeakList.size() > 1U)
                {
                    for (CaloHitList::const_iterator iter = showerPeakList.at(1).GetPeakCaloHitList().begin(),
                        iterEnd = showerPeakList.at(1).GetPeakCaloHitList().end(); iter != iterEnd; ++iter)
                    {
                        parameters.m_energyOfCandidatePeak += (*iter)->GetElectromagneticEnergy();
                    }
                }
                parameters.m_hitSeparation = ComputeExactClosestHitDistance(dCache.m_geom, pCache.m_geom);
                parameters.m_centroidSeparation = (parentCentroid - daughterCentroid).GetMagnitude();
                parameters.m_nCaloHitsMain = pParentCluster->GetNCaloHits();
                parameters.m_nCaloHitsCandidate = pDaughterCluster->GetNCaloHits();
                parameters.m_cosineMain = parentFitResult.IsFitSuccessful() ?
                    parentFitResult.GetDirection().GetCosOpeningAngle(zAxis) : -std::numeric_limits<float>::max();
                parameters.m_cosineCandidate = daughterFitResult.IsFitSuccessful() ?
                    daughterFitResult.GetDirection().GetCosOpeningAngle(zAxis) : -std::numeric_limits<float>::max();
                parameters.m_hasCrossedGap = pCache.DoesClusterCrossGap(this->GetPandora(), m_transProfileMaxLayer);

                if (this->GetPhotonPhotonMergingFlag(parameters))
                {
                    pBestParentCluster = pParentCluster;
                    bestParentIdx = iP;
                    bestClusterSeparation = clusterSeparation;
                }
            }
            catch (StatusCodeException &)
            {
            }
        }

        if (NULL != pBestParentCluster)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            photonClusterVec[iD] = NULL;
            photonCaches[bestParentIdx].Build(pBestParentCluster);
            pSoA.UpdateEntry(static_cast<std::size_t>(bestParentIdx), photonCaches[bestParentIdx]);
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::MergeNeutralFragmentWithPhotons(ClusterVector &photonClusterVec, ClusterVector &neutralClusterVec) const
{
    const std::size_t nPhotons(photonClusterVec.size());
    const std::size_t nNeutrals(neutralClusterVec.size());
    if ((0U == nPhotons) || (0U == nNeutrals))
        return STATUS_CODE_SUCCESS;

    std::vector<PfmClusterCache> photonCaches(nPhotons);
    for (std::size_t i = 0U; i < nPhotons; ++i)
    {
        if (NULL != photonClusterVec[i])
            photonCaches[i].Build(photonClusterVec[i]);
    }

    PfmParentSoA pSoA;
    pSoA.Init(photonCaches);

    const unsigned int *const pHits(&pSoA.m_actualHits[0]);
    const unsigned int *const pInner(&pSoA.m_innerLayer[0]);
    const unsigned int *const pOuter(&pSoA.m_outerLayer[0]);
    const float *const pMinX(&pSoA.m_minX[0]);
    const float *const pMaxX(&pSoA.m_maxX[0]);
    const float *const pMinY(&pSoA.m_minY[0]);
    const float *const pMaxY(&pSoA.m_maxY[0]);
    const float *const pMinZ(&pSoA.m_minZ[0]);
    const float *const pMaxZ(&pSoA.m_maxZ[0]);

    const CartesianVector zAxis(0.f, 0.f, 1.f);
    PfmClusterCache dCache;

    for (int iD = static_cast<int>(nNeutrals) - 1; iD >= 0; --iD)
    {
        const Cluster *const pDaughterCluster(neutralClusterVec[iD]);
        if (NULL == pDaughterCluster)
            continue;

        dCache.Build(pDaughterCluster);
        if (0U == dCache.m_geom.m_actualHits)
            continue;

        const unsigned int dInner(dCache.m_geom.m_innerLayer);
        const unsigned int dOuter(dCache.m_geom.m_outerLayer);
        const float dMinX(dCache.m_geom.m_minX), dMaxX(dCache.m_geom.m_maxX);
        const float dMinY(dCache.m_geom.m_minY), dMaxY(dCache.m_geom.m_maxY);
        const float dMinZ(dCache.m_geom.m_minZ), dMaxZ(dCache.m_geom.m_maxZ);

        const Cluster *pBestParentCluster(NULL);
        int bestParentIdx(-1);
        float bestClusterSeparation(std::numeric_limits<float>::max());

        for (int iP = static_cast<int>(nPhotons) - 1; iP >= 0; --iP)
        {
            const Cluster *const pParentCluster(photonClusterVec[iP]);
            if (NULL == pParentCluster)
                continue;

            if ((0U == pHits[iP]) || (pInner[iP] > dOuter) || (dInner > pOuter[iP]))
                continue;

            const float maxAllowedSep = (m_maxWeightedLayerSeparation < bestClusterSeparation) ?
                m_maxWeightedLayerSeparation : bestClusterSeparation;

            if (maxAllowedSep < 0.f)
                continue;

            if (maxAllowedSep < 1.e18f)
            {
                const float safeSep(maxAllowedSep * 1.001f + 1.e-2f);
                const float ax = (dMinX > pMaxX[iP]) ? (dMinX - pMaxX[iP]) : ((pMinX[iP] > dMaxX) ? (pMinX[iP] - dMaxX) : 0.f);
                if (ax > safeSep)
                    continue;

                const float ay = (dMinY > pMaxY[iP]) ? (dMinY - pMaxY[iP]) : ((pMinY[iP] > dMaxY) ? (pMinY[iP] - dMaxY) : 0.f);
                if (ay > safeSep)
                    continue;

                const float az = (dMinZ > pMaxZ[iP]) ? (dMinZ - pMaxZ[iP]) : ((pMinZ[iP] > dMaxZ) ? (pMinZ[iP] - dMaxZ) : 0.f);
                if (az > safeSep)
                    continue;

                const float aabbDistSq(((ax * ax) + (ay * ay)) + (az * az));
                if (aabbDistSq > (safeSep * safeSep))
                    continue;
            }

            float clusterSeparation(0.f);
            const PfmClusterCache &pCache(photonCaches[iP]);
            if (!ComputeEMWeightedLayerSepFast(pCache, dCache, clusterSeparation))
                continue;

            if ((clusterSeparation > m_maxWeightedLayerSeparation) ||
                (clusterSeparation < m_minWeightedLayerSeparation) ||
                (clusterSeparation > bestClusterSeparation))
            {
                continue;
            }

            try
            {
                PhotonFragmentMergingBaseAlgorithm::Parameters parameters;

                ShowerProfilePlugin::ShowerPeakList showerPeakList;
                PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetShowerPeakList(pParentCluster, pDaughterCluster, showerPeakList));

                const ClusterFitResult &parentFitResult(pParentCluster->GetFitToAllHitsResult());
                const ClusterFitResult &daughterFitResult(pDaughterCluster->GetFitToAllHitsResult());
                const CartesianVector &parentCentroid(pCache.GetEMWeightedPosition());
                const CartesianVector &daughterCentroid(dCache.GetEMWeightedPosition());

                parameters.m_weightedLayerSeparation = clusterSeparation;
                parameters.m_energyOfMainCluster = pParentCluster->GetElectromagneticEnergy();
                parameters.m_energyOfCandidateCluster = pDaughterCluster->GetElectromagneticEnergy();

                parameters.m_energyOfMainPeak = 0.f;
                if (showerPeakList.size() > 0U)
                {
                    for (CaloHitList::const_iterator iter = showerPeakList.at(0).GetPeakCaloHitList().begin(),
                        iterEnd = showerPeakList.at(0).GetPeakCaloHitList().end(); iter != iterEnd; ++iter)
                    {
                        parameters.m_energyOfMainPeak += (*iter)->GetElectromagneticEnergy();
                    }
                }
                parameters.m_energyOfCandidatePeak = 0.f;
                if (showerPeakList.size() > 1U)
                {
                    for (CaloHitList::const_iterator iter = showerPeakList.at(1).GetPeakCaloHitList().begin(),
                        iterEnd = showerPeakList.at(1).GetPeakCaloHitList().end(); iter != iterEnd; ++iter)
                    {
                        parameters.m_energyOfCandidatePeak += (*iter)->GetElectromagneticEnergy();
                    }
                }
                parameters.m_hitSeparation = ComputeExactClosestHitDistance(dCache.m_geom, pCache.m_geom);
                parameters.m_centroidSeparation = (parentCentroid - daughterCentroid).GetMagnitude();
                parameters.m_nCaloHitsMain = pParentCluster->GetNCaloHits();
                parameters.m_nCaloHitsCandidate = pDaughterCluster->GetNCaloHits();
                parameters.m_cosineMain = parentFitResult.IsFitSuccessful() ?
                    parentFitResult.GetDirection().GetCosOpeningAngle(zAxis) : -std::numeric_limits<float>::max();
                parameters.m_cosineCandidate = daughterFitResult.IsFitSuccessful() ?
                    daughterFitResult.GetDirection().GetCosOpeningAngle(zAxis) : -std::numeric_limits<float>::max();
                parameters.m_hasCrossedGap = pCache.DoesClusterCrossGap(this->GetPandora(), m_transProfileMaxLayer);

                if (this->GetPhotonNeutralMergingFlag(parameters))
                {
                    pBestParentCluster = pParentCluster;
                    bestParentIdx = iP;
                    bestClusterSeparation = clusterSeparation;
                }
            }
            catch (StatusCodeException &)
            {
            }
        }

        if (NULL != pBestParentCluster)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pBestParentCluster, pDaughterCluster));
            neutralClusterVec[iD] = NULL;
            photonCaches[bestParentIdx].Build(pBestParentCluster);
            pSoA.UpdateEntry(static_cast<std::size_t>(bestParentIdx), photonCaches[bestParentIdx]);
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::GetEvidenceForMerging(const Cluster *const pParentCluster, const Cluster *const pDaughterCluster,
    const float clusterSeparation, Parameters &parameters) const
{
    ShowerProfilePlugin::ShowerPeakList showerPeakList;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetShowerPeakList(pParentCluster, pDaughterCluster, showerPeakList));

    ClusterFitResult parentFitResult =  (pParentCluster->GetFitToAllHitsResult());
    ClusterFitResult daughterFitResult =  (pDaughterCluster->GetFitToAllHitsResult());
    const CartesianVector parentCentroid(FragmentRemovalHelper::GetEMEnergyWeightedPosition(pParentCluster));
    const CartesianVector daughterCentroid(FragmentRemovalHelper::GetEMEnergyWeightedPosition(pDaughterCluster));

    parameters.m_weightedLayerSeparation = clusterSeparation;
    parameters.m_energyOfMainCluster = pParentCluster->GetElectromagneticEnergy();
    parameters.m_energyOfCandidateCluster = pDaughterCluster->GetElectromagneticEnergy();

    parameters.m_energyOfMainPeak = 0.f;
    if (showerPeakList.size() > 0)
    {
        for (CaloHitList::const_iterator iter = showerPeakList.at(0).GetPeakCaloHitList().begin(); iter !=  showerPeakList.at(0).GetPeakCaloHitList().end(); ++iter)
            parameters.m_energyOfMainPeak += (*iter)->GetElectromagneticEnergy();
    }
    parameters.m_energyOfCandidatePeak = 0.f;
    if (showerPeakList.size() > 1)
    {
        for (CaloHitList::const_iterator iter = showerPeakList.at(1).GetPeakCaloHitList().begin(); iter !=  showerPeakList.at(1).GetPeakCaloHitList().end(); ++iter)
            parameters.m_energyOfCandidatePeak += (*iter)->GetElectromagneticEnergy();
    }
    parameters.m_hitSeparation = ClusterHelper::GetDistanceToClosestHit(pDaughterCluster, pParentCluster);
    parameters.m_centroidSeparation = (parentCentroid - daughterCentroid).GetMagnitude();
    parameters.m_nCaloHitsMain = pParentCluster->GetNCaloHits();
    parameters.m_nCaloHitsCandidate = pDaughterCluster->GetNCaloHits();
    parameters.m_cosineMain = parentFitResult.IsFitSuccessful() ? parentFitResult.GetDirection().GetCosOpeningAngle(CartesianVector(0.f, 0.f, 1.f)) :
        -std::numeric_limits<float>::max();
    parameters.m_cosineCandidate = daughterFitResult.IsFitSuccessful() ? daughterFitResult.GetDirection().GetCosOpeningAngle(CartesianVector(0.f, 0.f, 1.f)) :
        -std::numeric_limits<float>::max();
    parameters.m_hasCrossedGap = ClusterHelper::DoesClusterCrossGapRegion(this->GetPandora(), pParentCluster, 0, m_transProfileMaxLayer);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::GetShowerPeakList(const Cluster *const pParentCluster, const Cluster *const pDaughterCluster,
    ShowerProfilePlugin::ShowerPeakList &showerPeakList) const
{
    ClusterList temporaryList(1, pParentCluster);
    temporaryList.push_back(pDaughterCluster);
    std::string originalClusterListName, peakClusterListName;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::InitializeFragmentation(*this, temporaryList, originalClusterListName,
        peakClusterListName));

    try
    {
        const Cluster *pTempCluster = NULL;
        PandoraContentApi::Cluster::Parameters clusterParameters;
        pDaughterCluster->GetOrderedCaloHitList().FillCaloHitList(clusterParameters.m_caloHitList);
        pParentCluster->GetOrderedCaloHitList().FillCaloHitList(clusterParameters.m_caloHitList);
        PANDORA_THROW_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Cluster::Create(*this, clusterParameters, pTempCluster));

        const ShowerProfilePlugin *const pShowerProfilePlugin(PandoraContentApi::GetPlugins(*this)->GetShowerProfilePlugin());
        pShowerProfilePlugin->CalculateTransverseProfile(pTempCluster, m_transProfileMaxLayer, showerPeakList, false);
    }
    catch (const StatusCodeException &)
    {
        std::cout << "PhotonFragmentMergingBaseAlgorithm::GetShowerPeakList: StatusCodeException caught during fragmentation process." << std::endl;
    }

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::EndFragmentation(*this, originalClusterListName, peakClusterListName));

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonFragmentMergingBaseAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileEcalOnly", m_transProfileEcalOnly));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileMaxLayer", m_transProfileMaxLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinWeightedLayerSeparation", m_minWeightedLayerSeparation));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxWeightedLayerSeparation", m_maxWeightedLayerSeparation));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinRatioTotalShowerPeakEnergyToTotalEnergyThreshold", m_minRatioTotalShowerPeakEnergyToTotalEnergyThreshold));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LowEnergyOfCandidateClusterThreshold", m_lowEnergyOfCandidateClusterThreshold));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdLow1", m_weightedLayerSeparationPhotonNeutralThresholdLow1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdLow2", m_weightedLayerSeparationPhotonNeutralThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestDistanceSeparationPhotonNeutralThresholdLow2", m_hitSeparationPhotonNeutralThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NCaloHitsCandidatePhotonNeutralThresholdLow2", m_nCaloHitsCandidatePhotonNeutralThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestDistanceSeparationPhotonNeutralThresholdLow3", m_hitSeparationPhotonNeutralThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidateToMainNeutralThresholdLow3", m_energyRatioCandidateToMainNeutralThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdLow3", m_weightedLayerSeparationPhotonNeutralThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdHigh1", m_weightedLayerSeparationPhotonNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidatePeakToClusterNeutralThresholdHigh1", m_energyRatioCandidatePeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioMainPeakToClusterNeutralThresholdHigh1", m_energyRatioMainPeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TriangularEnergyRatioMainPeakToClusterNeutralThresholdHigh1", m_triangularEnergyRatioMainPeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TriangularSumEnergyRatioMainPeakToClusterNeutralThresholdHigh1", m_triangularSumEnergyRatioMainPeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "SquareEnergyRatioCandidatePeakToClusterNeutralThresholdHigh1", m_squareEnergyRatioCandidatePeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "SquareEnergyRatioMainPeakToClusterNeutralThresholdHigh1", m_squareEnergyRatioMainPeakToClusterNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidateToMainNeutralThresholdHigh1", m_energyRatioCandidateToMainNeutralThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ClosestDistanceSeparationPhotonNeutralThresholdHigh2", m_hitSeparationPhotonNeutralThresholdHigh2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidateToMainNeutralThresholdHigh2", m_energyRatioCandidateToMainNeutralThresholdHigh2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonNeutralThresholdHigh2", m_weightedLayerSeparationPhotonNeutralThresholdHigh2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonPhotonThresholdLow1", m_weightedLayerSeparationPhotonPhotonThresholdLow1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidatePeakToClusterPhotonThresholdLow1", m_energyRatioCandidatePeakToClusterPhotonThresholdLow1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonPhotonThresholdLow2", m_weightedLayerSeparationPhotonPhotonThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyOfCandidateClusterPhotonPhotonThresholdLow2", m_energyOfCandidateClusterPhotonPhotonThresholdLow2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonPhotonThresholdLow3", m_weightedLayerSeparationPhotonPhotonThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NCaloHitsCandidatePhotonPhotonThresholdLow3", m_nCaloHitsCandidatePhotonPhotonThresholdLow3));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CentroidSeparationPhotonPhotonThresholdLow4", m_centroidSeparationPhotonPhotonThresholdLow4));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "NCaloHitsCandidatePhotonPhotonThresholdLow4", m_nCaloHitsCandidatePhotonPhotonThresholdLow4));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "WeightedLayerSeparationPhotonPhotonThresholdHigh1", m_weightedLayerSeparationPhotonPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioCandidatePeakToClusterPhotonThresholdHigh1", m_energyRatioCandidatePeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyRatioMainPeakToClusterPhotonThresholdHigh1", m_energyRatioMainPeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TriangularEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1", m_triangularEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TriangularSumEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1", m_triangularSumEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LinearEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1", m_linearEnergyRatioCandidatePeakToClusterPhotonThresholdHigh1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LinearEnergyRatioMainPeakToClusterPhotonThresholdHigh1", m_linearEnergyRatioMainPeakToClusterPhotonThresholdHigh1));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
