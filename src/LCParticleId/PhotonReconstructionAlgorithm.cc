/**
 *  @file   LCContent/src/LCParticleId/PhotonReconstructionAlgorithm.cc
 * 
 *  @brief  Implementation of the photon reconstruction algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCParticleId/PhotonReconstructionAlgorithm.h"
#include "LCPlugins/LCShowerProfilePlugin.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>

using namespace pandora;

namespace lc_content
{

PhotonReconstructionAlgorithm::PhotonReconstructionAlgorithm() :
    m_replaceCurrentClusterList(false),
    m_shouldDeleteNonPhotonClusters(true),
    m_minClusterEnergy(0.f),
    m_minPeakEnergy(0.f),
    m_maxPeakRms(5.f),
    m_maxRmsRatio(3.f),
    m_maxLongProfileStart(10.f),
    m_maxLongProfileDiscrepancy(0.8f),
    m_maxSearchLayer(9),
    m_parallelDistanceCut(100.f),
    m_minTrackClusterCosAngle(0.f),
    m_minDistanceToTrackDivisionCut(3.f),
    m_transProfileEcalOnly(true),
    m_transProfileMaxLayer(0),
    m_minDistanceToTrackCutLow(2.f),
    m_minDistanceToTrackCutHigh(200.f),
    m_energyCutForPid1(0.2f),
    m_pidCut1(1.f),
    m_energyCutForPid2(0.5f),
    m_pidCut2(0.6f),
    m_pidCut3(0.4f),
    m_shouldMakePdfHistograms(false),
    m_shouldDrawPdfHistograms(false),
    m_nEnergyBins(0)
{
    for (unsigned int i = 0; i < 16u; ++i)
        m_isFineGranularity[i] = -1;
    for (unsigned int i = 0; i < 6u; ++i)
        m_pdfSlots[i] = NULL;
}

//------------------------------------------------------------------------------------------------------------------------------------------

PhotonReconstructionAlgorithm::~PhotonReconstructionAlgorithm()
{
    if (m_shouldMakePdfHistograms)
        this->NormalizeAndWriteHistograms();

    if (m_shouldDrawPdfHistograms)
        this->DrawHistograms();

    for (PDFVarLikelihoodPDFMap::iterator iter = m_pdfVarLikelihoodPDFMap.begin(), iterEnd = m_pdfVarLikelihoodPDFMap.end(); iter != iterEnd; ++iter)
    {
        LikelihoodPDFObject &likelihoodPDFObject(iter->second);

        for (unsigned int energyBin = 0; energyBin < m_nEnergyBins; ++energyBin)
        {
            delete likelihoodPDFObject.m_pSignalPDF[energyBin];
            delete likelihoodPDFObject.m_pBackgroundPDF[energyBin];
        }

        delete [] likelihoodPDFObject.m_pSignalPDF;
        delete [] likelihoodPDFObject.m_pBackgroundPDF;
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool PhotonReconstructionAlgorithm::IsFineGranularity(const HitType hitType) const
{
    const unsigned int htIdx(static_cast<unsigned int>(hitType));
    if (htIdx < 16u)
    {
        if (m_isFineGranularity[htIdx] < 0)
            m_isFineGranularity[htIdx] = (PandoraContentApi::GetGeometry(*this)->GetHitTypeGranularity(hitType) <= FINE) ? 1 : 0;
        return (m_isFineGranularity[htIdx] != 0);
    }

    return (PandoraContentApi::GetGeometry(*this)->GetHitTypeGranularity(hitType) <= FINE);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::Run()
{
    for (unsigned int i = 0; i < 16u; ++i)
        m_isFineGranularity[i] = -1;

    // ATTN Implicit assumption that individual physical layers in the ECAL will always correspond to individual pseudo layers
    // Also ECAL BARREL has same layer as ECAL ENDCAP and ecal is the first inner detector
    if (m_transProfileEcalOnly && m_transProfileMaxLayer <= 0)
    {
        m_transProfileMaxLayer = PandoraContentApi::GetPlugins(*this)->GetPseudoLayerPlugin()->GetPseudoLayerAtIp() +
            PandoraContentApi::GetGeometry(*this)->GetSubDetector(ECAL_BARREL).GetNLayers();
    }

    std::string inputClusterListName;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->InitialiseInputClusterListName(inputClusterListName));
    ClusterVector clusterVector;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->CreateClustersOfInterest(clusterVector));

    if (clusterVector.empty())
        return STATUS_CODE_SUCCESS;

    TrackVector trackVector;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetTrackVectors(trackVector));

    m_precomputedTracks.clear();
    m_trackNodes.clear();
    m_tracksKdTree.clear();
    m_precomputedTracks.reserve(trackVector.size());

    if (!trackVector.empty())
    {
        m_trackNodes.reserve(trackVector.size());
        float tminX(0.f), tminY(0.f), tminZ(0.f);
        float tmaxX(0.f), tmaxY(0.f), tmaxZ(0.f);

        for (size_t ti = 0, tiEnd = trackVector.size(); ti < tiEnd; ++ti)
        {
            const Track *const pTrack(trackVector[ti]);
            const TrackState &ts(pTrack->GetTrackStateAtCalorimeter());
            const CartesianVector &pos(ts.GetPosition());
            const PrecomputedTrack pt = {
                pTrack,
                pos,
                ts.GetMomentum().GetUnitVector(),
                pTrack->GetEnergyAtDca()
            };
            m_precomputedTracks.push_back(pt);
            m_trackNodes.emplace_back(static_cast<uint32_t>(ti), pos.GetX(), pos.GetY(), pos.GetZ());

            if (0u == ti)
            {
                tminX = tmaxX = pos.GetX();
                tminY = tmaxY = pos.GetY();
                tminZ = tmaxZ = pos.GetZ();
            }
            else
            {
                tminX = std::min(pos.GetX(), tminX);
                tminY = std::min(pos.GetY(), tminY);
                tminZ = std::min(pos.GetZ(), tminZ);
                tmaxX = std::max(pos.GetX(), tmaxX);
                tmaxY = std::max(pos.GetY(), tmaxY);
                tmaxZ = std::max(pos.GetZ(), tmaxZ);
            }
        }

        if (m_trackNodes.size() > 16u)
        {
            const KDTreeCube trackBounds(tminX, tmaxX, tminY, tmaxY, tminZ, tmaxZ);
            m_tracksKdTree.build(m_trackNodes, trackBounds);
        }
    }

    ShowerProfilePlugin::ShowerPeakList showersPhoton, showersCharged;

    for (ClusterVector::const_iterator iter = clusterVector.begin(), iterEnd = clusterVector.end(); iter != iterEnd; ++iter)
    {
        const Cluster *const pCluster = *iter;
        if (!this->PassClusterQualityPreCut(pCluster))
            continue;

        const Track *pMinTrack = NULL;
        float minDistance(std::numeric_limits<float>::max());
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetMinDistanceToTrack(pCluster, m_minDistanceToTrackDivisionCut, minDistance, pMinTrack));

        showersPhoton.clear();
        showersCharged.clear();
        bool fromTrack(false);
        if (pMinTrack && minDistance < m_minDistanceToTrackDivisionCut)
        {
            // cluster close to track
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetTrackClusterShowerList(pCluster, pMinTrack, trackVector, showersPhoton, showersCharged));
            fromTrack = true;
        }
        else
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetTracklessClusterShowerList(pCluster, showersPhoton));
        }

        if (m_shouldMakePdfHistograms)
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->CreatePhotonsForTraining(pCluster, showersPhoton));
        }
        else
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->CreatePhotons(pCluster, showersPhoton, fromTrack));
        }
    }

    m_precomputedTracks.clear();
    m_tracksKdTree.clear();

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->RunNestedFragmentRemovalAlg());
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->ReplaceInputClusterList(inputClusterListName));

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::InitialiseInputClusterListName(std::string &inputClusterListName) const
{
    const ClusterList *pInputClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pInputClusterList, inputClusterListName));
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::CreateClustersOfInterest(ClusterVector &clusterVector) const
{
    // Create list of clusters as region of interests, potential photon candidates
    const ClusterList *pPhotonClusterList = NULL;
    std::string photonClusterListName;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RunClusteringAlgorithm(*this, m_photonClusteringAlgName,
        pPhotonClusterList, photonClusterListName));

    if (pPhotonClusterList->empty())
    {
        std::cout << "PhotonReconstructionAlgorithm::CreateRegionsOfInterests - no photon candidates available, no regions of interests created." << std::endl;
        return STATUS_CODE_SUCCESS;
    }

    // Fragmentation can only proceed with reference to a saved cluster list, so save these temporary clusters
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::SaveList<Cluster>(*this, m_clusterListName));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::ReplaceCurrentList<Cluster>(*this, m_clusterListName));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pPhotonClusterList));

    // Sort the clusters.
    clusterVector.assign(pPhotonClusterList->begin(), pPhotonClusterList->end());
    std::sort(clusterVector.begin(), clusterVector.end(), lc_content::SortingHelper::SortClustersByInnerLayer);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::GetTrackVectors(TrackVector &trackVector) const
{
    const TrackList *pTrackList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pTrackList));

    trackVector.assign(pTrackList->begin(), pTrackList->end());
    std::sort(trackVector.begin(), trackVector.end(), PointerLessThan<Track>());
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool PhotonReconstructionAlgorithm::PassClusterQualityPreCut(const Cluster *const pCluster) const
{
    return ((pCluster->GetElectromagneticEnergy() > m_minClusterEnergy) &&
            this->IsFineGranularity(pCluster->GetInnerLayerHitType()));
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::GetTracklessClusterShowerList(const Cluster *const pCluster, ShowerProfilePlugin::ShowerPeakList &showersPhoton) const
{
    const ShowerProfilePlugin *const pShowerProfilePlugin(PandoraContentApi::GetPlugins(*this)->GetShowerProfilePlugin());
    pShowerProfilePlugin->CalculateTransverseProfile(pCluster, m_transProfileMaxLayer, showersPhoton, false);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::GetTrackClusterShowerList(const Cluster *const pCluster, const Track *const pMinTrack,
    const TrackVector &trackVector, ShowerProfilePlugin::ShowerPeakList &showersPhoton, ShowerProfilePlugin::ShowerPeakList &showersCharged) const
{
    const ShowerProfilePlugin *const pShowerProfilePlugin(PandoraContentApi::GetPlugins(*this)->GetShowerProfilePlugin());
    pShowerProfilePlugin->CalculateTrackBasedTransverseProfile(pCluster, m_transProfileMaxLayer, pMinTrack, trackVector, showersPhoton, showersCharged);
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::CreatePhotons(const Cluster *const pCluster, const ShowerProfilePlugin::ShowerPeakList &showersPhoton, const bool isFromTrack) const
{
    if (showersPhoton.empty())
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->DeleteCluster(pCluster));
        return STATUS_CODE_SUCCESS;
    }

    const size_t nPeaks(showersPhoton.size());
    m_peakPassPreCut.assign(nPeaks, 0u);
    m_peakSafeSkip.assign(nPeaks, 0u);
    m_peakIsPhoton.assign(nPeaks, 0u);
    size_t nPassingPreCut(0u);

    const LCShowerProfilePlugin *const pLcShowerPlugin(m_shouldDeleteNonPhotonClusters ?
        dynamic_cast<const LCShowerProfilePlugin *>(PandoraContentApi::GetPlugins(*this)->GetShowerProfilePlugin()) : NULL);
    const float wholeClusterEmEnergy(pCluster->GetElectromagneticEnergy());
    const unsigned int firstPseudoLayer(PandoraContentApi::GetPlugins(*this)->GetPseudoLayerPlugin()->GetPseudoLayerAtIp());
    constexpr float eps(std::numeric_limits<float>::epsilon());

    for (size_t iPeak = 0; iPeak < nPeaks; ++iPeak)
    {
        const ShowerProfilePlugin::ShowerPeak &showerPeak(showersPhoton[iPeak]);
        const CaloHitList &hitList(showerPeak.GetPeakCaloHitList());

        double emEnergySum(0.);
        double hadEnergySum(0.);
        bool allFineHits(true);
        bool allValidCellSize(true);
        float radLenSum(0.f);
        unsigned int minPl(std::numeric_limits<unsigned int>::max());
        unsigned int maxPl(0u);

        for (CaloHitList::const_iterator hIter = hitList.begin(), hIterEnd = hitList.end(); hIter != hIterEnd; ++hIter)
        {
            const CaloHit *const pHit(*hIter);
            emEnergySum += pHit->GetElectromagneticEnergy();
            hadEnergySum += pHit->GetHadronicEnergy();
            if (!this->IsFineGranularity(pHit->GetHitType()))
                allFineHits = false;
            if (pHit->GetCellLengthScale() < eps)
                allValidCellSize = false;
            radLenSum += pHit->GetNCellRadiationLengths();
            const unsigned int pl(pHit->GetPseudoLayer());
            if (pl < minPl) minPl = pl;
            if (pl > maxPl) maxPl = pl;
        }
        const float peakEmEnergy(static_cast<float>(emEnergySum));
        const float peakHadEnergy(static_cast<float>(hadEnergySum));

        const bool passes(!hitList.empty() &&
            (peakEmEnergy > m_minPeakEnergy) &&
            (showerPeak.GetPeakRms() < m_maxPeakRms) &&
            (showerPeak.GetRmsXYRatio() < m_maxRmsRatio));

        if (passes)
        {
            if (m_shouldDeleteNonPhotonClusters && allFineHits && allValidCellSize &&
                (peakEmEnergy >= eps) && (radLenSum > 0.f) && ((maxPl - minPl) <= 256u))
            {
                const unsigned int span(maxPl - minPl + 1u);
                m_peakLayerCounts.assign(span, 0u);
                float innerHadEnergy(0.f);
                CartesianVector innerDirSum(0.f, 0.f, 0.f);

                for (const CaloHit *const pHit : hitList)
                {
                    const unsigned int pl(pHit->GetPseudoLayer());
                    ++m_peakLayerCounts[pl - minPl];
                    if (pl == minPl)
                    {
                        innerHadEnergy += pHit->GetHadronicEnergy();
                        innerDirSum += pHit->GetExpectedDirection();
                    }
                }

                if ((innerHadEnergy > 0.f) && (innerDirSum.GetMagnitudeSquared() >= eps))
                {
                    m_peakLayerOffsets.resize(span + 1u);
                    uint32_t running(0u);
                    for (unsigned int s = 0u; s < span; ++s)
                    {
                        m_peakLayerOffsets[s] = running;
                        running += m_peakLayerCounts[s];
                    }
                    m_peakLayerOffsets[span] = running;

                    m_orderedPeakHits.resize(hitList.size());
                    for (const CaloHit *const pHit : hitList)
                    {
                        const unsigned int rel(pHit->GetPseudoLayer() - minPl);
                        m_orderedPeakHits[m_peakLayerOffsets[rel]++] = pHit;
                    }

                    bool hasDup(false);
                    double emOrderedSum(0.);
                    uint32_t startOff(0u);
                    float minFirstLayerRadLen(0.f);

                    for (unsigned int s = 0u; s < span; ++s)
                    {
                        const uint32_t endOff(m_peakLayerOffsets[s]);
                        for (uint32_t a = startOff; a < endOff; ++a)
                        {
                            const CaloHit *const pA(m_orderedPeakHits[a]);
                            emOrderedSum += pA->GetElectromagneticEnergy();
                            if (0u == s)
                                minFirstLayerRadLen += pA->GetNCellRadiationLengths();
                            for (uint32_t b = startOff; b < a; ++b)
                            {
                                if (m_orderedPeakHits[b] == pA)
                                {
                                    hasDup = true;
                                    break;
                                }
                            }
                            if (hasDup)
                                break;
                        }
                        if (hasDup)
                            break;
                        startOff = endOff;
                    }

                    const float lowerBoundRadLen((m_peakLayerCounts[0] > 0u) ?
                        ((minFirstLayerRadLen / static_cast<float>(m_peakLayerCounts[0])) *
                         static_cast<float>((minPl >= firstPseudoLayer) ? (minPl + 1u - firstPseudoLayer) : 1u)) : 0.f);

                    if (!hasDup && (static_cast<float>(emOrderedSum) == peakEmEnergy))
                    {
                        bool trackChecked(false);
                        float preMinDist(std::numeric_limits<float>::max());

                        if (lowerBoundRadLen >= 1.f)
                        {
                            const Track *pPreTrack(NULL);
                            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=,
                                this->GetMinDistanceToTrackOrdered(m_orderedPeakHits, minPl, m_peakLayerCounts[0],
                                    peakHadEnergy, m_minDistanceToTrackCutHigh, preMinDist, pPreTrack));
                            trackChecked = true;

                            if (!((preMinDist > m_minDistanceToTrackCutLow) && (preMinDist < m_minDistanceToTrackCutHigh)))
                            {
                                m_peakSafeSkip[iPeak] = 1u;
                                continue;
                            }
                        }

                        if (NULL != pLcShowerPlugin)
                        {
                            float preStart(0.f), preDiscrepancy(0.f);
                            bool longOk(false);
                            try
                            {
                                pLcShowerPlugin->CalculateLongitudinalProfileFromHits(m_orderedPeakHits, preStart, preDiscrepancy);
                                longOk = true;
                            }
                            catch (const StatusCodeException &)
                            {
                                longOk = false;
                            }

                            if (longOk)
                            {
                                if (!((preStart < m_maxLongProfileStart) && (preDiscrepancy < m_maxLongProfileDiscrepancy)))
                                {
                                    m_peakSafeSkip[iPeak] = 1u;
                                    continue;
                                }

                                if (!trackChecked)
                                {
                                    const Track *pPreTrack(NULL);
                                    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=,
                                        this->GetMinDistanceToTrackOrdered(m_orderedPeakHits, minPl, m_peakLayerCounts[0],
                                            peakHadEnergy, m_minDistanceToTrackCutHigh, preMinDist, pPreTrack));

                                    if (!((preMinDist > m_minDistanceToTrackCutLow) && (preMinDist < m_minDistanceToTrackCutHigh)))
                                    {
                                        m_peakSafeSkip[iPeak] = 1u;
                                        continue;
                                    }
                                }

                                if (wholeClusterEmEnergy > eps)
                                {
                                    float pdfVars[6];
                                    pdfVars[PEAKRMS] = showerPeak.GetPeakRms();
                                    pdfVars[RMSXYRATIO] = showerPeak.GetRmsXYRatio();
                                    pdfVars[LONGPROFILESTART] = preStart;
                                    pdfVars[LONGPROFILEDISCREPANCY] = preDiscrepancy;
                                    pdfVars[PEAKENERGYFRACTION] = peakEmEnergy / wholeClusterEmEnergy;
                                    pdfVars[MINDISTANCETOTRACK] = preMinDist;

                                    const float prePid(this->GetPIDForPhotonIDFast(peakEmEnergy, pdfVars));
                                    if (!this->PassPhotonPIDCut(prePid, peakEmEnergy, isFromTrack))
                                    {
                                        m_peakSafeSkip[iPeak] = 1u;
                                        continue;
                                    }
                                    m_peakIsPhoton[iPeak] = 1u;
                                }
                            }
                        }
                    }
                }
            }
            m_peakPassPreCut[iPeak] = 1u;
            ++nPassingPreCut;
        }
        else if (m_shouldDeleteNonPhotonClusters && !hitList.empty() && allFineHits && allValidCellSize && (peakEmEnergy >= eps) && (radLenSum > 0.f))
        {
            m_peakSafeSkip[iPeak] = 1u;
        }
    }

    // If zero peaks pass cluster-independent quality cuts, usedCluster is guaranteed false: skip InitializeFragmentation / EndFragmentation
    if (0u == nPassingPreCut)
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->DeleteCluster(pCluster));
        return STATUS_CODE_SUCCESS;
    }

    std::string originalClusterListName, peakClusterListName;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->InitialiseFragmentation(pCluster, originalClusterListName, peakClusterListName));
    bool usedCluster(false);

    try
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->CreateClustersAndSetPhotonID(showersPhoton, m_peakPassPreCut,
            m_peakSafeSkip, pCluster->GetElectromagneticEnergy(), usedCluster, isFromTrack));
    }
    catch (const StatusCodeException &)
    {
        usedCluster = false;
        std::cout << "PhotonReconstructionAlgorithm::CreatePhotons: StatusCodeException caught during fragmentation process." << std::endl;
    }

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->EndFragmentation(usedCluster, originalClusterListName, peakClusterListName));

    if (!usedCluster)
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->DeleteCluster(pCluster));
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::InitialiseFragmentation(const Cluster *const pCluster, std::string &originalClusterListName, std::string &peakClusterListName) const
{
    const ClusterList clusterList(1, pCluster);
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::InitializeFragmentation(*this, clusterList, originalClusterListName, peakClusterListName));
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::EndFragmentation(const bool usedCluster, const std::string &originalClusterListName, const std::string &peakClusterListName) const
{
    const std::string &clusterListToSaveName((usedCluster) ? peakClusterListName : originalClusterListName);
    const std::string &clusterListToDeleteName((usedCluster) ? originalClusterListName : peakClusterListName);
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::EndFragmentation(*this, clusterListToSaveName, clusterListToDeleteName));
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::CreateClustersAndSetPhotonID(const ShowerProfilePlugin::ShowerPeakList &showersPhoton,
    const std::vector<uint8_t> &peakPassPreCut, const std::vector<uint8_t> &peakSafeSkip,
    const float wholeClusuterEnergy, bool &usedCluster, const bool isFromTrack) const
{
    for (unsigned int iPeak = 0, iPeakEnd = showersPhoton.size(); iPeak < iPeakEnd; ++iPeak)
    {
        if ((0u == peakPassPreCut[iPeak]) && (0u != peakSafeSkip[iPeak]))
            continue;

        const ShowerProfilePlugin::ShowerPeak &showerPeak(showersPhoton[iPeak]);
        const Cluster *pPeakCluster = NULL;
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->CreateCluster(showerPeak, pPeakCluster));
        if (0u != m_peakIsPhoton[iPeak])
        {
            usedCluster = true;
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->SetPhotonID(pPeakCluster));
            continue;
        }
        bool isPhoton(false);
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->CheckAndSetPhotonID(showerPeak, pPeakCluster, wholeClusuterEnergy, isPhoton, isFromTrack));
        if (isPhoton)
        {
            usedCluster = true;
        }
        else
        {
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->DeleteCluster(pPeakCluster));
        }
    }
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::CreateCluster(const ShowerProfilePlugin::ShowerPeak &showerPeak, const Cluster *&pPeakCluster) const
{
    PandoraContentApi::Cluster::Parameters parameters;
    parameters.m_caloHitList = showerPeak.GetPeakCaloHitList();
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Cluster::Create(*this, parameters, pPeakCluster));
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::CheckAndSetPhotonID(const ShowerProfilePlugin::ShowerPeak &showerPeak, const Cluster *const pPeakCluster,
    const float wholeClusterEnergy, bool &isPhoton, const bool isFromTrack) const
{
    const float peakRMS(showerPeak.GetPeakRms());
    const float rmsRatio(showerPeak.GetRmsXYRatio());

    float profileStart(0.f), profileDiscrepancy(0.f);
    PandoraContentApi::GetPlugins(*this)->GetShowerProfilePlugin()->CalculateLongitudinalProfile(pPeakCluster, profileStart, profileDiscrepancy);

    const float clusterEnergy(pPeakCluster->GetElectromagneticEnergy());
    if (!((clusterEnergy > m_minPeakEnergy) &&
          (peakRMS < m_maxPeakRms) &&
          (rmsRatio < m_maxRmsRatio) &&
          (profileStart < m_maxLongProfileStart) &&
          (profileDiscrepancy < m_maxLongProfileDiscrepancy)))
    {
        return STATUS_CODE_SUCCESS;
    }

    const Track *pMinTrack = NULL;
    float minDistance(std::numeric_limits<float>::max());
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetMinDistanceToTrack(pPeakCluster, m_minDistanceToTrackCutHigh, minDistance, pMinTrack));

    if (!((minDistance > m_minDistanceToTrackCutLow) && (minDistance < m_minDistanceToTrackCutHigh)))
        return STATUS_CODE_SUCCESS;

    float pdfVars[6];
    pdfVars[PEAKRMS] = peakRMS;
    pdfVars[RMSXYRATIO] = rmsRatio;
    pdfVars[LONGPROFILESTART] = profileStart;
    pdfVars[LONGPROFILEDISCREPANCY] = profileDiscrepancy;
    pdfVars[PEAKENERGYFRACTION] = clusterEnergy / wholeClusterEnergy;
    pdfVars[MINDISTANCETOTRACK] = minDistance;

    if (this->PassPhotonPIDCut(this->GetPIDForPhotonIDFast(clusterEnergy, pdfVars), clusterEnergy, isFromTrack))
    {
        isPhoton = true;
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->SetPhotonID(pPeakCluster));
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::CalculateForPhotonID(const ShowerProfilePlugin::ShowerPeak &showerPeak, const Cluster *const pPeakCluster,
    const float wholeClusterEnergy, PDFVarFloatMap &pdfVarFloatMap) const
{
    const float peakRMS(showerPeak.GetPeakRms());
    const float rmsRatio(showerPeak.GetRmsXYRatio());

    float profileStart(0.f), profileDiscrepancy(0.f);
    PandoraContentApi::GetPlugins(*this)->GetShowerProfilePlugin()->CalculateLongitudinalProfile(pPeakCluster, profileStart, profileDiscrepancy);

    const float energyFraction(pPeakCluster->GetElectromagneticEnergy() / wholeClusterEnergy);

    const Track *pMinTrack = NULL;
    float minDistance(std::numeric_limits<float>::max());
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetMinDistanceToTrack(pPeakCluster, m_minDistanceToTrackCutHigh, minDistance, pMinTrack));

    if ((!pdfVarFloatMap.insert(PDFVarFloatMap::value_type(PEAKRMS, peakRMS)).second) ||
        (!pdfVarFloatMap.insert(PDFVarFloatMap::value_type(RMSXYRATIO, rmsRatio)).second) ||
        (!pdfVarFloatMap.insert(PDFVarFloatMap::value_type(LONGPROFILESTART, profileStart)).second) ||
        (!pdfVarFloatMap.insert(PDFVarFloatMap::value_type(LONGPROFILEDISCREPANCY, profileDiscrepancy)).second) ||
        (!pdfVarFloatMap.insert(PDFVarFloatMap::value_type(PEAKENERGYFRACTION, energyFraction)).second) ||
        (!pdfVarFloatMap.insert(PDFVarFloatMap::value_type(MINDISTANCETOTRACK, minDistance)).second))
        return STATUS_CODE_FAILURE;

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool PhotonReconstructionAlgorithm::IsPhoton(const pandora::Cluster *const pPeakCluster, const PDFVarFloatMap &pdfVarFloatMap, const bool isFromTrack) const
{
    const float clusterEnergy(pPeakCluster->GetElectromagneticEnergy());
    return (this->PassPhotonQualityCut(clusterEnergy, pdfVarFloatMap) &&
        this->PassPhotonPIDCut(this->GetPIDForPhotonID(clusterEnergy, pdfVarFloatMap), clusterEnergy, isFromTrack));
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::SetPhotonID(const Cluster *const pPeakCluster) const
{
    PandoraContentApi::Cluster::Metadata metadata;
    metadata.m_particleId = PHOTON;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Cluster::AlterMetadata(*this, pPeakCluster, metadata));
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool PhotonReconstructionAlgorithm::PassPhotonQualityCut(const float clusterEnergy, const PDFVarFloatMap &pdfVarFloatMap) const
{
    return (clusterEnergy > m_minPeakEnergy &&
        pdfVarFloatMap.find(PEAKRMS)->second < m_maxPeakRms &&
        pdfVarFloatMap.find(RMSXYRATIO)->second < m_maxRmsRatio &&
        pdfVarFloatMap.find(LONGPROFILESTART)->second < m_maxLongProfileStart &&
        pdfVarFloatMap.find(LONGPROFILEDISCREPANCY)->second < m_maxLongProfileDiscrepancy &&
        pdfVarFloatMap.find(MINDISTANCETOTRACK)->second > m_minDistanceToTrackCutLow &&
        pdfVarFloatMap.find(MINDISTANCETOTRACK)->second < m_minDistanceToTrackCutHigh);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float PhotonReconstructionAlgorithm::GetPIDForPhotonID(const float clusterEnergy, const PDFVarFloatMap &pdfVarFloatMap) const
{
    double yes(1.f), no(1.f);
    const unsigned int energyBin(this->GetEnergyBin(clusterEnergy));

    for (PDFVarLikelihoodPDFMap::const_iterator iter = m_pdfVarLikelihoodPDFMap.begin(), iterEnd = m_pdfVarLikelihoodPDFMap.end(); iter != iterEnd; ++iter)
    {
        const LikelihoodPDFObject &likelihoodPDFObject(iter->second);
        const PDFVar &pdfVar((*iter).first);

        yes *= this->GetHistogramContent(likelihoodPDFObject.m_pSignalPDF[energyBin], pdfVarFloatMap.find(pdfVar)->second);
        no  *= this->GetHistogramContent(likelihoodPDFObject.m_pBackgroundPDF[energyBin], pdfVarFloatMap.find(pdfVar)->second);
    }
    const double yesWeighted(yes * m_nSignalEvents[energyBin]), noWeighted(no * m_nBackgroundEvents[energyBin]);
    return ((yesWeighted + noWeighted) > std::numeric_limits<double>::epsilon() ? static_cast<float>(yesWeighted / (yesWeighted + noWeighted)) : 0.f);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float PhotonReconstructionAlgorithm::GetPIDForPhotonIDFast(const float clusterEnergy, const float pdfVars[6]) const
{
    double yes(1.f), no(1.f);
    const unsigned int energyBin(this->GetEnergyBin(clusterEnergy));

    for (unsigned int i = 0; i < 6u; ++i)
    {
        const LikelihoodPDFObject &likelihoodPDFObject(*m_pdfSlots[i]);
        const float val(pdfVars[i]);
        yes *= this->GetHistogramContent(likelihoodPDFObject.m_pSignalPDF[energyBin], val);
        no  *= this->GetHistogramContent(likelihoodPDFObject.m_pBackgroundPDF[energyBin], val);
    }
    const double yesWeighted(yes * m_nSignalEvents[energyBin]), noWeighted(no * m_nBackgroundEvents[energyBin]);
    return ((yesWeighted + noWeighted) > std::numeric_limits<double>::epsilon() ? static_cast<float>(yesWeighted / (yesWeighted + noWeighted)) : 0.f);
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool PhotonReconstructionAlgorithm::PassPhotonPIDCut(const float pid, const float clusterEnergy, const bool /*isFromTrack*/) const
{
    if (clusterEnergy < m_energyCutForPid1)
    {
        if (pid > m_pidCut1)
            return true;
    }
    else if (clusterEnergy < m_energyCutForPid2)
    {
        if (pid > m_pidCut2)
            return true;
    }
    else
    {
        if (pid > m_pidCut3)
            return true;
    }
    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::DeleteCluster(const Cluster *const pCluster) const
{
    if (m_shouldDeleteNonPhotonClusters)
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::Delete(*this, pCluster));
    }
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::RunNestedFragmentRemovalAlg() const
{
    if (!m_fragmentMergingAlgName.empty())
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RunDaughterAlgorithm(*this, m_fragmentMergingAlgName));
    }
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::ReplaceInputClusterList(const std::string &inputClusterListName) const
{
    const std::string replacementListName(m_replaceCurrentClusterList ? m_clusterListName : inputClusterListName);
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::ReplaceCurrentList<Cluster>(*this, replacementListName));
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void PhotonReconstructionAlgorithm::EvaluateTracksAgainstSearchHits(const uint32_t nHits, const float sumX, const float sumY, const float sumZ,
    const CartesianVector &cluInitialDir, const float cluHadEnergy, const float maxRelevantDistance,
    float &minDistance, const Track *&pMinTrack) const
{
    const float invN(1.f / static_cast<float>(nHits));
    const CartesianVector cluCentre(sumX * invN, sumY * invN, sumZ * invN);
    const float ccx(cluCentre.GetX()), ccy(cluCentre.GetY()), ccz(cluCentre.GetZ());

    const float *const hx(m_searchHitX.data());
    const float *const hy(m_searchHitY.data());
    const float *const hz(m_searchHitZ.data());

    float maxRadiusSq(0.f);
    for (uint32_t hi = 0u; hi < nHits; ++hi)
    {
        const float dx(ccx - hx[hi]), dy(ccy - hy[hi]), dz(ccz - hz[hi]);
        const float d2(((dx * dx) + (dy * dy)) + (dz * dz));
        if (d2 > maxRadiusSq)
            maxRadiusSq = d2;
    }
    const float cluRadius(std::sqrt(maxRadiusSq));
    const float maxParallelCentre(m_parallelDistanceCut + cluRadius * 1.0001f + 1e-2f);
    const float cluInitMagSq(cluInitialDir.GetMagnitudeSquared());
    const float parCutSq(m_parallelDistanceCut * m_parallelDistanceCut);

    const __m256 vSignMask(_mm256_set1_ps(-0.f));
    const __m256 vParCut(_mm256_set1_ps(m_parallelDistanceCut));
    const __m256 vFltMax(_mm256_set1_ps(std::numeric_limits<float>::max()));

    auto runTrackSubset = [&](const uint32_t *const idxPtr, const size_t nIdx, float &outMinDist, const Track *&outMinTrack)
    {
        outMinDist = std::numeric_limits<float>::max();
        outMinTrack = NULL;
        float minEnergyDifference(std::numeric_limits<float>::max());

        for (size_t ci = 0; ci < nIdx; ++ci)
        {
            const size_t ti((NULL != idxPtr) ? static_cast<size_t>(idxPtr[ci]) : ci);
            const PrecomputedTrack &tk(m_precomputedTracks[ti]);
            const CartesianVector centerDiff(cluCentre - tk.trackPosition);

            if (std::fabs(tk.trackDirection.GetDotProduct(centerDiff)) > maxParallelCentre)
                continue;

            if (outMinDist < (std::numeric_limits<float>::max() * 0.1f))
            {
                const float maxCylDist(outMinDist + cluRadius * 1.0001f + 1e-2f);
                if (tk.trackDirection.GetCrossProduct(centerDiff).GetMagnitudeSquared() > (maxCylDist * maxCylDist))
                    continue;
            }

            const float tkDirMagSq(tk.trackDirection.GetMagnitudeSquared());
            if ((tkDirMagSq * cluInitMagSq) < std::numeric_limits<float>::epsilon())
                throw StatusCodeException(STATUS_CODE_NOT_INITIALIZED);

            if (0.f == m_minTrackClusterCosAngle)
            {
                const float dot(tk.trackDirection.GetDotProduct(cluInitialDir));
                if (dot < -1.e-30f)
                    continue;
                if (!(dot > 1.e-30f) && (tk.trackDirection.GetCosOpeningAngle(cluInitialDir) < m_minTrackClusterCosAngle))
                    continue;
            }
            else if (tk.trackDirection.GetCosOpeningAngle(cluInitialDir) < m_minTrackClusterCosAngle)
            {
                continue;
            }

            const __m256 vtpx(_mm256_set1_ps(tk.trackPosition.GetX()));
            const __m256 vtpy(_mm256_set1_ps(tk.trackPosition.GetY()));
            const __m256 vtpz(_mm256_set1_ps(tk.trackPosition.GetZ()));
            const __m256 vtdx(_mm256_set1_ps(tk.trackDirection.GetX()));
            const __m256 vtdy(_mm256_set1_ps(tk.trackDirection.GetY()));
            const __m256 vtdz(_mm256_set1_ps(tk.trackDirection.GetZ()));

            __m256 vMinPerp2(vFltMax);
            unsigned int anyFoundMask(0u);

            for (uint32_t hi = 0u; hi < nHits; hi += 8u)
            {
                const uint32_t rem(nHits - hi);
                const unsigned int tailMask((rem >= 8u) ? 0xFFu : ((1u << rem) - 1u));

                const __m256 vpx(_mm256_sub_ps(_mm256_loadu_ps(hx + hi), vtpx));
                const __m256 vpy(_mm256_sub_ps(_mm256_loadu_ps(hy + hi), vtpy));
                const __m256 vpz(_mm256_sub_ps(_mm256_loadu_ps(hz + hi), vtpz));

                const __m256 vdot(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vtdx, vpx), _mm256_mul_ps(vtdy, vpy)), _mm256_mul_ps(vtdz, vpz)));
                const __m256 vabsDot(_mm256_andnot_ps(vSignMask, vdot));
                const __m256 vParOk(_mm256_cmp_ps(vabsDot, vParCut, _CMP_LE_OQ));
                const unsigned int mask(static_cast<unsigned int>(_mm256_movemask_ps(vParOk)) & tailMask);
                if (0u == mask)
                    continue;

                anyFoundMask |= mask;
                const __m256 vcx(_mm256_sub_ps(_mm256_mul_ps(vtdy, vpz), _mm256_mul_ps(vtdz, vpy)));
                const __m256 vcy(_mm256_sub_ps(_mm256_mul_ps(vtdz, vpx), _mm256_mul_ps(vtdx, vpz)));
                const __m256 vcz(_mm256_sub_ps(_mm256_mul_ps(vtdx, vpy), _mm256_mul_ps(vtdy, vpx)));
                const __m256 vperp2(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vcx, vcx), _mm256_mul_ps(vcy, vcy)), _mm256_mul_ps(vcz, vcz)));

                if (0xFFu == mask)
                {
                    vMinPerp2 = _mm256_min_ps(vMinPerp2, vperp2);
                }
                else
                {
                    const __m256i vIdx(_mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128));
                    const __m256 vValid(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(vIdx, _mm256_set1_epi32(static_cast<int>(mask))), vIdx)));
                    vMinPerp2 = _mm256_min_ps(vMinPerp2, _mm256_blendv_ps(vFltMax, vperp2, vValid));
                }
            }

            if (0u == anyFoundMask)
                continue;

            const __m128 vLo(_mm256_castps256_ps128(vMinPerp2));
            const __m128 vHi(_mm256_extractf128_ps(vMinPerp2, 1));
            __m128 m4(_mm_min_ps(vLo, vHi));
            m4 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_min_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            const float minDistanceSquared(_mm_cvtss_f32(m4));

            const float trackClusterDistance(std::sqrt(minDistanceSquared));
            const float energyDifference(std::fabs(cluHadEnergy - tk.energyAtDca));

            if ((trackClusterDistance < outMinDist) || ((trackClusterDistance == outMinDist) && (energyDifference < minEnergyDifference)))
            {
                outMinDist = trackClusterDistance;
                minEnergyDifference = energyDifference;
                outMinTrack = tk.pTrack;
            }
        }
    };

    if (m_tracksKdTree.empty())
    {
        runTrackSubset(NULL, m_precomputedTracks.size(), minDistance, pMinTrack);
        return;
    }

    const float queryPt[3] = { ccx, ccy, ccz };
    auto queryAndEvalBall = [&](const float targetDist, float &outDist, const Track *&outTrack)
    {
        const float qRad(cluRadius * 1.0001f + std::sqrt(parCutSq + targetDist * targetDist) * 1.001f + 1e-2f);
        float qRadSq(qRad * qRad);
        const KDTreeCube searchBox(build_3d_kd_search_region(cluCentre, qRad, qRad, qRad));
        m_candTrackIndices.clear();
        m_tracksKdTree.searchRadiusBox(searchBox, queryPt, qRadSq, [&](const TrackIndexKDNode3D &node)
        {
            const float dx(node.dims[0] - queryPt[0]);
            const float dy(node.dims[1] - queryPt[1]);
            const float dz(node.dims[2] - queryPt[2]);
            if ((dx * dx + dy * dy + dz * dz) <= qRadSq)
                m_candTrackIndices.push_back(node.data);
        });

        if (m_candTrackIndices.empty())
        {
            outDist = std::numeric_limits<float>::max();
            outTrack = NULL;
            return;
        }
        if (m_candTrackIndices.size() > 1u)
            std::sort(m_candTrackIndices.begin(), m_candTrackIndices.end());

        runTrackSubset(m_candTrackIndices.data(), m_candTrackIndices.size(), outDist, outTrack);
    };

    if (maxRelevantDistance > 300.f)
    {
        const float probe1(250.f);
        float d1(std::numeric_limits<float>::max());
        const Track *t1(NULL);
        queryAndEvalBall(probe1, d1, t1);
        if (d1 <= probe1)
        {
            minDistance = d1;
            pMinTrack = t1;
            return;
        }

        if (maxRelevantDistance > 1000.f)
        {
            const float probe2(850.f);
            float d2(std::numeric_limits<float>::max());
            const Track *t2(NULL);
            queryAndEvalBall(probe2, d2, t2);
            if (d2 <= probe2)
            {
                minDistance = d2;
                pMinTrack = t2;
                return;
            }
        }
    }

    queryAndEvalBall(maxRelevantDistance, minDistance, pMinTrack);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::GetMinDistanceToTrack(const pandora::Cluster *const pCluster,
    const float maxRelevantDistance, float &minDistance, const pandora::Track *&pMinTrack) const
{
    minDistance = std::numeric_limits<float>::max();
    pMinTrack = NULL;

    if (m_precomputedTracks.empty() || (0u == pCluster->GetNCaloHits()) || (pCluster->GetInnerPseudoLayer() > m_maxSearchLayer))
        return STATUS_CODE_SUCCESS;

    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());
    const size_t capNeeded(pCluster->GetNCaloHits() + 8u);
    if (m_searchHitX.capacity() < capNeeded)
    {
        m_searchHitX.reserve(capNeeded);
        m_searchHitY.reserve(capNeeded);
        m_searchHitZ.reserve(capNeeded);
    }
    m_searchHitX.clear();
    m_searchHitY.clear();
    m_searchHitZ.clear();

    float sumX(0.f), sumY(0.f), sumZ(0.f);
    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        if (iter->first > m_maxSearchLayer)
            break;

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CartesianVector &pos((*hitIter)->GetPositionVector());
            const float x(pos.GetX()), y(pos.GetY()), z(pos.GetZ());
            m_searchHitX.push_back(x);
            m_searchHitY.push_back(y);
            m_searchHitZ.push_back(z);
            sumX += x;
            sumY += y;
            sumZ += z;
        }
    }

    const uint32_t nHits(static_cast<uint32_t>(m_searchHitX.size()));
    if (0u == nHits)
        return STATUS_CODE_SUCCESS;

    m_searchHitX.resize(nHits + 8u, 0.f);
    m_searchHitY.resize(nHits + 8u, 0.f);
    m_searchHitZ.resize(nHits + 8u, 0.f);

    this->EvaluateTracksAgainstSearchHits(nHits, sumX, sumY, sumZ,
        pCluster->GetInitialDirection(), pCluster->GetHadronicEnergy(),
        maxRelevantDistance, minDistance, pMinTrack);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::GetMinDistanceToTrackFromHits(const pandora::CaloHitList &caloHitList,
    const float maxRelevantDistance, float &minDistance, const pandora::Track *&pMinTrack) const
{
    minDistance = std::numeric_limits<float>::max();
    pMinTrack = NULL;

    if (m_precomputedTracks.empty() || caloHitList.empty())
        return STATUS_CODE_SUCCESS;

    unsigned int minPseudoLayer(std::numeric_limits<unsigned int>::max());
    double hadEnergySum(0.);
    const size_t capNeeded(caloHitList.size() + 8u);
    if (m_searchHitX.capacity() < capNeeded)
    {
        m_searchHitX.reserve(capNeeded);
        m_searchHitY.reserve(capNeeded);
        m_searchHitZ.reserve(capNeeded);
    }
    m_searchHitX.clear();
    m_searchHitY.clear();
    m_searchHitZ.clear();

    float sumX(0.f), sumY(0.f), sumZ(0.f);
    for (CaloHitList::const_iterator hitIter = caloHitList.begin(), hitIterEnd = caloHitList.end(); hitIter != hitIterEnd; ++hitIter)
    {
        const CaloHit *const pHit(*hitIter);
        const unsigned int pl(pHit->GetPseudoLayer());
        if (pl < minPseudoLayer)
            minPseudoLayer = pl;
        hadEnergySum += pHit->GetHadronicEnergy();
        if (pl <= m_maxSearchLayer)
        {
            const CartesianVector &pos(pHit->GetPositionVector());
            const float x(pos.GetX()), y(pos.GetY()), z(pos.GetZ());
            m_searchHitX.push_back(x);
            m_searchHitY.push_back(y);
            m_searchHitZ.push_back(z);
            sumX += x;
            sumY += y;
            sumZ += z;
        }
    }

    const uint32_t nHits(static_cast<uint32_t>(m_searchHitX.size()));
    if ((minPseudoLayer > m_maxSearchLayer) || (0u == nHits))
        return STATUS_CODE_SUCCESS;

    m_searchHitX.resize(nHits + 8u, 0.f);
    m_searchHitY.resize(nHits + 8u, 0.f);
    m_searchHitZ.resize(nHits + 8u, 0.f);

    CartesianVector innerDirSum(0.f, 0.f, 0.f);
    for (CaloHitList::const_iterator hitIter = caloHitList.begin(), hitIterEnd = caloHitList.end(); hitIter != hitIterEnd; ++hitIter)
    {
        if ((*hitIter)->GetPseudoLayer() == minPseudoLayer)
            innerDirSum += (*hitIter)->GetExpectedDirection();
    }

    this->EvaluateTracksAgainstSearchHits(nHits, sumX, sumY, sumZ,
        innerDirSum.GetUnitVector(), static_cast<float>(hadEnergySum),
        maxRelevantDistance, minDistance, pMinTrack);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::GetMinDistanceToTrackOrdered(const pandora::CaloHitList &orderedHitList,
    const unsigned int innerLayer, const unsigned int firstLayerCount, const float cluHadEnergy,
    const float maxRelevantDistance, float &minDistance, const pandora::Track *&pMinTrack) const
{
    minDistance = std::numeric_limits<float>::max();
    pMinTrack = NULL;

    if (m_precomputedTracks.empty() || orderedHitList.empty() || (innerLayer > m_maxSearchLayer))
        return STATUS_CODE_SUCCESS;

    const size_t capNeeded(orderedHitList.size() + 8u);
    if (m_searchHitX.capacity() < capNeeded)
    {
        m_searchHitX.reserve(capNeeded);
        m_searchHitY.reserve(capNeeded);
        m_searchHitZ.reserve(capNeeded);
    }
    m_searchHitX.clear();
    m_searchHitY.clear();
    m_searchHitZ.clear();

    float sumX(0.f), sumY(0.f), sumZ(0.f);
    for (size_t hi = 0, hiEnd = orderedHitList.size(); hi < hiEnd; ++hi)
    {
        const CaloHit *const pHit(orderedHitList[hi]);
        if (pHit->GetPseudoLayer() > m_maxSearchLayer)
            break;

        const CartesianVector &pos(pHit->GetPositionVector());
        const float x(pos.GetX()), y(pos.GetY()), z(pos.GetZ());
        m_searchHitX.push_back(x);
        m_searchHitY.push_back(y);
        m_searchHitZ.push_back(z);
        sumX += x;
        sumY += y;
        sumZ += z;
    }

    const uint32_t nHits(static_cast<uint32_t>(m_searchHitX.size()));
    if (0u == nHits)
        return STATUS_CODE_SUCCESS;

    m_searchHitX.resize(nHits + 8u, 0.f);
    m_searchHitY.resize(nHits + 8u, 0.f);
    m_searchHitZ.resize(nHits + 8u, 0.f);

    CartesianVector innerDirSum(0.f, 0.f, 0.f);
    for (unsigned int k = 0u; k < firstLayerCount; ++k)
        innerDirSum += orderedHitList[k]->GetExpectedDirection();

    this->EvaluateTracksAgainstSearchHits(nHits, sumX, sumY, sumZ,
        innerDirSum.GetUnitVector(), cluHadEnergy,
        maxRelevantDistance, minDistance, pMinTrack);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ProcessAlgorithm(*this, xmlHandle,
        "PhotonClusterFormation", m_photonClusteringAlgName));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ProcessAlgorithm(*this, xmlHandle,
        "PhotonFragmentMerging", m_fragmentMergingAlgName));

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ReadValue(xmlHandle,
        "ClusterListName", m_clusterListName));

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ReadValue(xmlHandle,
        "ReplaceCurrentClusterList", m_replaceCurrentClusterList));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShouldDeleteNonPhotonClusters", m_shouldDeleteNonPhotonClusters));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinClusterEnergy", m_minClusterEnergy));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinPeakEnergy", m_minPeakEnergy));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxPeakRms", m_maxPeakRms));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLongProfileStart", m_maxLongProfileStart));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLongProfileDiscrepancy", m_maxLongProfileDiscrepancy));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxSearchLayer", m_maxSearchLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ParallelDistanceCut", m_parallelDistanceCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinTrackClusterCosAngle", m_minTrackClusterCosAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDistanceToTrackDivisionCut", m_minDistanceToTrackDivisionCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileEcalOnly", m_transProfileEcalOnly));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileMaxLayer", m_transProfileMaxLayer));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDistanceToTrackCutLow", m_minDistanceToTrackCutLow));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinDistanceToTrackCutHigh", m_minDistanceToTrackCutHigh));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyCutForPid1", m_energyCutForPid1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PidCut1", m_pidCut1));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "EnergyCutForPid2", m_energyCutForPid2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PidCut2", m_pidCut2));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "PidCut3", m_pidCut3));

    return this->ReadHistogramSettings(xmlHandle);
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::ReadHistogramSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->InitialisePDFVarLikelihoodPDFObjectMap());

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ReadValue(xmlHandle, "HistogramFile", m_histogramFile));
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle, "ShouldMakePdfHistograms", m_shouldMakePdfHistograms));
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle, "ShouldDrawPdfHistograms", m_shouldDrawPdfHistograms));

    if (m_shouldMakePdfHistograms)
    {
        return this->InitialiseHistogramWriting(xmlHandle);
    }
    else
    {
        return this->InitialiseHistogramReading();
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::InitialiseHistogramWriting(const pandora::TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ReadValue(xmlHandle, "NEnergyBins", m_nEnergyBins));

    if (0 == m_nEnergyBins || 10000 < m_nEnergyBins)
    {
        std::cout << "PhotonReconstructionAlgorithm::InitialiseHistogramWriting - Invalid number PDF energy bins specified." << std::endl;
        return STATUS_CODE_INVALID_PARAMETER;
    }

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetEnergyBinLowerEdges(xmlHandle, "EnergyBinLowerEdges", m_energyBinLowerEdges));

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->FillPDFVarLikelihoodPDFMapParameters(xmlHandle, PEAKRMS, "PeakRmsNBins", 50,
        "PeakRmsLowValue", 0.f, "PeakRmsHighValue", 5.f));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->FillPDFVarLikelihoodPDFMapParameters(xmlHandle, RMSXYRATIO, "RmsRatioNBins", 30,
        "RmsRatioLowValue", 1.f, "RmsRatioHighValue", 3.f));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->FillPDFVarLikelihoodPDFMapParameters(xmlHandle, LONGPROFILESTART, "LongProfileStartNBins", 11,
        "LongProfileStartLowValue", -0.5f, "LongProfileStartHighValue", 10.5f));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->FillPDFVarLikelihoodPDFMapParameters(xmlHandle, LONGPROFILEDISCREPANCY, "LongProfileDiscrepancyNBins", 42,
        "LongProfileDiscrepancyLowValue", -0.02f, "LongProfileDiscrepancyHighValue", 0.82f));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->FillPDFVarLikelihoodPDFMapParameters(xmlHandle, PEAKENERGYFRACTION, "PeakEnergyFractionNBins", 52,
        "PeakEnergyFractionLowValue", -0.02f, "PeakEnergyFractionHighValue", 1.02f));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->FillPDFVarLikelihoodPDFMapParameters(xmlHandle, MINDISTANCETOTRACK, "MinDistanceToTrackNBins", 40,
        "MinDistanceToTrackLowValue", 0.f, "MinDistanceToTrackHighValue", 20.f));

    for (PDFVarLikelihoodPDFMap::iterator iter = m_pdfVarLikelihoodPDFMap.begin(), iterEnd = m_pdfVarLikelihoodPDFMap.end(); iter != iterEnd; ++iter)
    {
        LikelihoodPDFObject &likelihoodPDFObject(iter->second);
        likelihoodPDFObject.m_pSignalPDF = new Histogram*[m_nEnergyBins];
        likelihoodPDFObject.m_pBackgroundPDF = new Histogram*[m_nEnergyBins];

        for (unsigned int energyBin = 0; energyBin < m_nEnergyBins; ++energyBin)
        {
            likelihoodPDFObject.m_pSignalPDF[energyBin] = new Histogram(likelihoodPDFObject.m_nBins, likelihoodPDFObject.m_lowValue, likelihoodPDFObject.m_highValue);
            likelihoodPDFObject.m_pBackgroundPDF[energyBin] = new Histogram(likelihoodPDFObject.m_nBins, likelihoodPDFObject.m_lowValue, likelihoodPDFObject.m_highValue);
        }
    }

    for (unsigned int energyBin = 0; energyBin < m_nEnergyBins; ++energyBin)
    {
        m_nSignalEvents.push_back(0);
        m_nBackgroundEvents.push_back(0);
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::InitialiseHistogramReading()
{
    TiXmlDocument pdfXmlDocument(m_histogramFile);
    if (!pdfXmlDocument.LoadFile())
    {
        std::cout << "PhotonReconstructionAlgorithm::InitialiseHistogramReading - Invalid xml file specified for pdf histograms." << std::endl;
        return STATUS_CODE_INVALID_PARAMETER;
    }
    const TiXmlHandle pdfXmlHandle(&pdfXmlDocument);

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetNEnergyBins(pdfXmlHandle, "NEnergyBins", m_nEnergyBins));

    if (0 == m_nEnergyBins || 10000 < m_nEnergyBins)
    {
        std::cout << "PhotonReconstructionAlgorithm::InitialiseHistogramReading - Invalid number PDF energy bins specified." << std::endl;
        return STATUS_CODE_INVALID_PARAMETER;
    }

    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetEnergyBinLowerEdges(pdfXmlHandle, "EnergyBinLowerEdges", m_energyBinLowerEdges));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->GetNSignalBackgroundEvts(pdfXmlHandle, "NSignalEvents", "NBackgroundEvents", m_nSignalEvents, m_nBackgroundEvents));

    for (PDFVarLikelihoodPDFMap::iterator iter = m_pdfVarLikelihoodPDFMap.begin(), iterEnd = m_pdfVarLikelihoodPDFMap.end(); iter != iterEnd; ++iter)
    {
        LikelihoodPDFObject &likelihoodPDFObject(iter->second);

        likelihoodPDFObject.m_pSignalPDF = new Histogram*[m_nEnergyBins];
        likelihoodPDFObject.m_pBackgroundPDF = new Histogram*[m_nEnergyBins];

        for (unsigned int energyBin = 0; energyBin < m_nEnergyBins; ++energyBin)
        {
            likelihoodPDFObject.m_pSignalPDF[energyBin] = new Histogram(&pdfXmlHandle, "PhotonSig" + likelihoodPDFObject.m_pdfVarName + "_" + TypeToString(energyBin));
            likelihoodPDFObject.m_pBackgroundPDF[energyBin] = new Histogram(&pdfXmlHandle, "PhotonBkg" + likelihoodPDFObject.m_pdfVarName + "_" + TypeToString(energyBin));
        }
    }
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::InitialisePDFVarLikelihoodPDFObjectMap()
{
    if (false == m_pdfVarLikelihoodPDFMap.insert(PDFVarLikelihoodPDFMap::value_type(PEAKRMS, LikelihoodPDFObject("PeakRms"))).second)
        return STATUS_CODE_FAILURE;
    if (false == m_pdfVarLikelihoodPDFMap.insert(PDFVarLikelihoodPDFMap::value_type(RMSXYRATIO, LikelihoodPDFObject("RmsRatio"))).second)
        return STATUS_CODE_FAILURE;
    if (false == m_pdfVarLikelihoodPDFMap.insert(PDFVarLikelihoodPDFMap::value_type(LONGPROFILESTART, LikelihoodPDFObject("LongProfileStart"))).second)
        return STATUS_CODE_FAILURE;
    if (false == m_pdfVarLikelihoodPDFMap.insert(PDFVarLikelihoodPDFMap::value_type(LONGPROFILEDISCREPANCY, LikelihoodPDFObject("LongProfileDiscrepancy"))).second)
        return STATUS_CODE_FAILURE;
    if (false == m_pdfVarLikelihoodPDFMap.insert(PDFVarLikelihoodPDFMap::value_type(PEAKENERGYFRACTION, LikelihoodPDFObject("PeakEnergyFraction"))).second)
        return STATUS_CODE_FAILURE;
    if (false == m_pdfVarLikelihoodPDFMap.insert(PDFVarLikelihoodPDFMap::value_type(MINDISTANCETOTRACK, LikelihoodPDFObject("MinDistanceToTrack"))).second)
        return STATUS_CODE_FAILURE;

    for (unsigned int i = 0; i < 6u; ++i)
        m_pdfSlots[i] = &(m_pdfVarLikelihoodPDFMap.find(static_cast<PDFVar>(i))->second);

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::GetNEnergyBins(const pandora::TiXmlHandle xmlHandle, const std::string &nEnergyBinsStr, unsigned int &nEnergyBins) const
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ReadValue(xmlHandle, nEnergyBinsStr, nEnergyBins));
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::GetEnergyBinLowerEdges(const TiXmlHandle xmlHandle, const std::string &energyBinLowerEdgesStr,
    pandora::FloatVector &energyBinLowerEdges) const
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ReadVectorOfValues(xmlHandle, energyBinLowerEdgesStr, energyBinLowerEdges));
    std::sort(energyBinLowerEdges.begin(), energyBinLowerEdges.end());
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->ParameterElementNumberCheck(energyBinLowerEdges));
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::ParameterElementNumberCheck(FloatVector &parameter) const
{
    FloatVector::const_iterator binEdgesIter = std::unique(parameter.begin(), parameter.end());
    if ((parameter.size() != m_nEnergyBins) || (parameter.end() != binEdgesIter))
    {
        std::cout << "PhotonReconstructionAlgorithm::ParameterElementNumberCheck - PDF energy binning issue." << std::endl;
        return STATUS_CODE_INVALID_PARAMETER;
    }
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::GetNSignalBackgroundEvts(const pandora::TiXmlHandle xmlHandle, const std::string &nSignalEventsStr,
    const std::string &nBackgroundEventsStr, pandora::IntVector &nSignalEvents, pandora::IntVector &nBackgroundEvents) const
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ReadVectorOfValues(xmlHandle, nSignalEventsStr, nSignalEvents));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ReadVectorOfValues(xmlHandle, nBackgroundEventsStr, nBackgroundEvents));
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::FillPDFVarLikelihoodPDFMapParameters(const TiXmlHandle xmlHandle, const PDFVar pdfVar, const std::string &nBinStr,
    const int nBinDefault, const std::string &lowValueStr, const float lowValueDefault, const std::string &highValueStr, const float highValueDefault)
{
    LikelihoodPDFObject &likelihoodPDFObject(m_pdfVarLikelihoodPDFMap.find(pdfVar)->second);

    likelihoodPDFObject.m_nBins = nBinDefault;
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        nBinStr, likelihoodPDFObject.m_nBins));

    likelihoodPDFObject.m_lowValue = lowValueDefault;
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        lowValueStr, likelihoodPDFObject.m_lowValue));

    likelihoodPDFObject.m_highValue = highValueDefault;
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        highValueStr, likelihoodPDFObject.m_highValue));

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

unsigned int PhotonReconstructionAlgorithm::GetEnergyBin(const float energy) const
{
    FloatVector::const_iterator binEdgesIter = std::upper_bound(m_energyBinLowerEdges.begin(), m_energyBinLowerEdges.end(), energy);
    const unsigned int edgeElementNumber(std::distance(m_energyBinLowerEdges.begin(), binEdgesIter));
    if (0 == edgeElementNumber)
        throw StatusCodeException(STATUS_CODE_NOT_FOUND);
    return static_cast<unsigned int>(edgeElementNumber - 1);
}

//------------------------------------------------------------------------------------------------------------------------------------------

float PhotonReconstructionAlgorithm::GetHistogramContent(const Histogram *const pHistogram, const float value) const
{
    return pHistogram->GetBinContent(pHistogram->GetBinNumber(value));
}

//------------------------------------------------------------------------------------------------------------------------------------------

pandora::StatusCode PhotonReconstructionAlgorithm::CreatePhotonsForTraining(const Cluster *const pCluster, const ShowerProfilePlugin::ShowerPeakList &showersPhoton)
{
    if (showersPhoton.empty())
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->DeleteCluster(pCluster));
        return STATUS_CODE_SUCCESS;
    }
    std::string originalClusterListName, peakClusterListName;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->InitialiseFragmentation(pCluster, originalClusterListName, peakClusterListName));

    try
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->CreateClustersAndTrainPhotonID(showersPhoton, pCluster->GetElectromagneticEnergy()));
    }
    catch (const StatusCodeException &)
    {
        std::cout << "PhotonReconstructionAlgorithm::CreatePhotonsForTraining: StatusCodeException caught during fragmentation process." << std::endl;
    }

    bool dummyBoolean(false);
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->EndFragmentation(dummyBoolean, originalClusterListName, peakClusterListName));
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->DeleteCluster(pCluster));

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::CreateClustersAndTrainPhotonID(const ShowerProfilePlugin::ShowerPeakList &showersPhoton, const float wholeClusuterEnergy)
{
    for (unsigned int iPeak = 0, iPeakEnd = showersPhoton.size(); iPeak < iPeakEnd; ++iPeak)
    {
        const ShowerProfilePlugin::ShowerPeak &showerPeak(showersPhoton[iPeak]);
        const Cluster *pPeakCluster = NULL;
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->CreateCluster(showerPeak, pPeakCluster));
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->TrainPhotonID(showerPeak, pPeakCluster, wholeClusuterEnergy));
    }
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::TrainPhotonID(const ShowerProfilePlugin::ShowerPeak &showerPeak, const Cluster *const pPeakCluster, const float wholeClusuterEnergy)
{
    PDFVarFloatMap pdfVarFloatMap;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->CalculateForPhotonID(showerPeak, pPeakCluster, wholeClusuterEnergy, pdfVarFloatMap));
    if (this->PassPhotonQualityCut(pPeakCluster->GetElectromagneticEnergy(), pdfVarFloatMap))
    {
        PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, this->FillPdfHistograms(pPeakCluster, pdfVarFloatMap));
    }
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode PhotonReconstructionAlgorithm::FillPdfHistograms(const pandora::Cluster *const pCluster, const PDFVarFloatMap &pdfVarFloatMap)
{
    const MCParticle *pMCParticle(NULL);
    try
    {
        pMCParticle = MCParticleHelper::GetMainMCParticle(pCluster);
    }
    catch (const StatusCodeException &)
    {
    }

    const unsigned int energyBin(this->GetEnergyBin(pCluster->GetElectromagneticEnergy()));

    if ((NULL != pMCParticle) && (PHOTON == pMCParticle->GetParticleId()))
    {
        for (PDFVarLikelihoodPDFMap::const_iterator iter = m_pdfVarLikelihoodPDFMap.begin(), iterEnd = m_pdfVarLikelihoodPDFMap.end(); iter != iterEnd; ++iter)
        {
            const LikelihoodPDFObject &likelihoodPDFObject((*iter).second);
            const PDFVar &pdfVar((*iter).first);

            likelihoodPDFObject.m_pSignalPDF[energyBin]->Fill(pdfVarFloatMap.find(pdfVar)->second);
        }
        m_nSignalEvents[energyBin]++;
    }
    else
    {
        for (PDFVarLikelihoodPDFMap::const_iterator iter = m_pdfVarLikelihoodPDFMap.begin(), iterEnd = m_pdfVarLikelihoodPDFMap.end(); iter != iterEnd; ++iter)
        {
            const LikelihoodPDFObject &likelihoodPDFObject((*iter).second);
            const PDFVar &pdfVar((*iter).first);

            likelihoodPDFObject.m_pBackgroundPDF[energyBin]->Fill(pdfVarFloatMap.find(pdfVar)->second);
        }
        m_nBackgroundEvents[energyBin]++;
    }
    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void PhotonReconstructionAlgorithm::NormalizeHistogram(Histogram *const pHistogram) const
{
    const float cumulativeSum(pHistogram->GetCumulativeSum(pHistogram->GetUnderflowBinNumber(), pHistogram->GetOverflowBinNumber()));
    if (std::fabs(cumulativeSum) < std::numeric_limits<float>::epsilon())
    {
        std::cout << "PhotonReconstructionAlgorithm: Cannot normalize empty histogram " << std::endl;
        return;
    }
    pHistogram->Scale(1.f / cumulativeSum);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void PhotonReconstructionAlgorithm::WriteString(TiXmlDocument &xmlDocument, const std::string nameStr, const std::string valueStr)
{
    TiXmlElement *const pStringElement = new TiXmlElement(nameStr);
    pStringElement->LinkEndChild(new TiXmlText(valueStr));
    xmlDocument.LinkEndChild(pStringElement);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void PhotonReconstructionAlgorithm::NormalizeAndWriteHistograms()
{
    std::string energyBinLowerEdgesString, nSignalEventsString, nBackgroundEventsString;

    for (PDFVarLikelihoodPDFMap::iterator iter = m_pdfVarLikelihoodPDFMap.begin(), iterEnd = m_pdfVarLikelihoodPDFMap.end(); iter != iterEnd; ++iter)
    {
        LikelihoodPDFObject &likelihoodPDFObject((*iter).second);
        for (unsigned int energyBin = 0; energyBin < m_nEnergyBins; ++energyBin)
        {
            this->NormalizeHistogram(likelihoodPDFObject.m_pSignalPDF[energyBin]);
            this->NormalizeHistogram(likelihoodPDFObject.m_pBackgroundPDF[energyBin]);
        }
    }
    for (unsigned int energyBin = 0; energyBin < m_nEnergyBins; ++energyBin)
    {
        energyBinLowerEdgesString += TypeToString(m_energyBinLowerEdges[energyBin]) + " ";
        nSignalEventsString += TypeToString(m_nSignalEvents[energyBin]) + " ";
        nBackgroundEventsString += TypeToString(m_nBackgroundEvents[energyBin]) + " ";
    }

    TiXmlDocument xmlDocument;
    this->WriteString(xmlDocument, "NEnergyBins", TypeToString(m_nEnergyBins));
    this->WriteString(xmlDocument, "EnergyBinLowerEdges", energyBinLowerEdgesString);
    this->WriteString(xmlDocument, "NSignalEvents", nSignalEventsString);
    this->WriteString(xmlDocument, "NBackgroundEvents", nBackgroundEventsString);

    for (PDFVarLikelihoodPDFMap::iterator iter = m_pdfVarLikelihoodPDFMap.begin(), iterEnd = m_pdfVarLikelihoodPDFMap.end(); iter != iterEnd; ++iter)
    {
        LikelihoodPDFObject &likelihoodPDFObject((*iter).second);
        for (unsigned int energyBin = 0; energyBin < m_nEnergyBins; ++energyBin)
        {
            likelihoodPDFObject.m_pSignalPDF[energyBin]->WriteToXml(&xmlDocument, "PhotonSig" + likelihoodPDFObject.m_pdfVarName + "_" + TypeToString(energyBin));
            likelihoodPDFObject.m_pBackgroundPDF[energyBin]->WriteToXml(&xmlDocument, "PhotonBkg" + likelihoodPDFObject.m_pdfVarName + "_" + TypeToString(energyBin));
        }
    }
    xmlDocument.SaveFile(m_histogramFile);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void PhotonReconstructionAlgorithm::DrawHistograms() const
{
    for (unsigned int energyBin = 0; energyBin < m_nEnergyBins; ++energyBin)
    {
        std::cout << "PhotonReconstructionAlgorithm: PDF EnergyBin " << energyBin << std::endl;
        for (PDFVarLikelihoodPDFMap::const_iterator iter = m_pdfVarLikelihoodPDFMap.begin(), iterEnd = m_pdfVarLikelihoodPDFMap.end(); iter != iterEnd; ++iter)
        {
            const LikelihoodPDFObject &likelihoodPDFObject((*iter).second);
            std::cout << "PhotonReconstructionAlgorithm: " << likelihoodPDFObject.m_pdfVarName << ", Signal, Background " << std::endl;

            try
            {
                PANDORA_MONITORING_API(DrawPandoraHistogram(this->GetPandora(), *likelihoodPDFObject.m_pSignalPDF[energyBin]));
                PANDORA_MONITORING_API(DrawPandoraHistogram(this->GetPandora(), *likelihoodPDFObject.m_pBackgroundPDF[energyBin]));
            }
            catch (const StatusCodeException &)
            {
                std::cout << "PhotonReconstructionAlgorithm: unable to draw histograms for variable " << likelihoodPDFObject.m_pdfVarName << std::endl;
            }
        }
    }
}

} // namespace lc_content
