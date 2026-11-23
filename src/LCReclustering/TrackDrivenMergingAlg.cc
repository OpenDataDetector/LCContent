/**
 *  @file   LCContent/src/LCReclustering/TrackDrivenMergingAlg.cc
 * 
 *  @brief  Implementation of the track driven merging algorithm class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCHelpers/ClusterHelper.h"
#include "LCHelpers/FastClusterGeom.h"
#include "LCHelpers/FragmentRemovalHelper.h"
#include "LCHelpers/ReclusterHelper.h"
#include "LCHelpers/SortingHelper.h"

#include "LCReclustering/TrackDrivenMergingAlg.h"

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

TrackDrivenMergingAlg::TrackDrivenMergingAlg() :
    m_minTrackAssociations(1),
    m_maxTrackAssociations(std::numeric_limits<unsigned int>::max()),
    m_chiToAttemptMerging(-2.5f),
    m_coarseDaughterChiCut(200.5f),
    m_coneCosineHalfAngle(0.9f),
    m_minConeFractionSingle(0.5f),
    m_minConeFractionMultiple(0.4f),
    m_maxLayerSeparationMultiple(5)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackDrivenMergingAlg::Run()
{
    // Begin by recalculating track-cluster associations
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::RunDaughterAlgorithm(*this, m_trackClusterAssociationAlgName));

    // Examine each cluster in the input list
    const ClusterList *pClusterList = NULL;
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::GetCurrentList(*this, pClusterList));

    ClusterVector clusterVector(pClusterList->begin(), pClusterList->end());
    std::sort(clusterVector.begin(), clusterVector.end(), SortingHelper::SortClustersByInnerLayer);

    const Pandora &pandora(this->GetPandora());
    const float hadronicEnergyResolution(PandoraContentApi::GetSettings(*this)->GetHadronicEnergyResolution());
    const float absChiToAttempt(std::fabs(m_chiToAttemptMerging));
    const float eps(std::numeric_limits<float>::epsilon());

    const unsigned int nClusters(clusterVector.size());

    bool daughtersBuilt(false);
    std::vector<const Cluster *> dClusters;
    std::vector<unsigned int> dOrigIdx;
    std::vector<uint8_t> dAlive;
    std::vector<float> dTrackCompE;
    std::vector<unsigned int> dInnerLayer;
    std::vector<unsigned int> dNHits;
    std::vector<unsigned int> dHitOffset;
    std::vector<unsigned int> dActualHits;
    std::vector<float> dCx, dCy, dCz, dRad;
    std::vector<float> allHx, allHy, allHz;
    std::vector<int> origToDIdx;

    auto ensureDaughtersBuilt = [&]()
    {
        if (daughtersBuilt)
            return;

        daughtersBuilt = true;
        origToDIdx.assign(nClusters, -1);
        dClusters.reserve(nClusters);
        dOrigIdx.reserve(nClusters);
        dAlive.reserve(nClusters);
        dTrackCompE.reserve(nClusters);
        dInnerLayer.reserve(nClusters);
        dNHits.reserve(nClusters);
        dHitOffset.reserve(nClusters);
        dActualHits.reserve(nClusters);
        dCx.reserve(nClusters);
        dCy.reserve(nClusters);
        dCz.reserve(nClusters);
        dRad.reserve(nClusters);

        std::size_t totalTracklessHits(0U);
        for (unsigned int j = 0U; j < nClusters; ++j)
        {
            const Cluster *const pClu(clusterVector[j]);
            if ((NULL != pClu) && pClu->GetAssociatedTrackList().empty())
                totalTracklessHits += pClu->GetNCaloHits();
        }
        allHx.reserve(totalTracklessHits);
        allHy.reserve(totalTracklessHits);
        allHz.reserve(totalTracklessHits);

        for (unsigned int j = 0U; j < nClusters; ++j)
        {
            const Cluster *const pClu(clusterVector[j]);
            if ((NULL == pClu) || !pClu->GetAssociatedTrackList().empty())
                continue;

            const int dIdx(static_cast<int>(dClusters.size()));
            origToDIdx[j] = dIdx;
            dClusters.push_back(pClu);
            dOrigIdx.push_back(j);
            dAlive.push_back(1U);
            dTrackCompE.push_back(pClu->GetTrackComparisonEnergy(pandora));
            const unsigned int nCaloHits(pClu->GetNCaloHits());
            dNHits.push_back(nCaloHits);
            dInnerLayer.push_back((nCaloHits > 0U) ? pClu->GetInnerPseudoLayer() : 0U);

            const unsigned int startOff(static_cast<unsigned int>(allHx.size()));
            dHitOffset.push_back(startOff);

            float sumX(0.f), sumY(0.f), sumZ(0.f);
            unsigned int actHits(0U);
            const OrderedCaloHitList &ohl(pClu->GetOrderedCaloHitList());
            for (OrderedCaloHitList::const_iterator itL = ohl.begin(), itLEnd = ohl.end(); itL != itLEnd; ++itL)
            {
                const CaloHitList *const pHitList(itL->second);
                if ((NULL == pHitList) || pHitList->empty())
                    continue;

                for (CaloHitList::const_iterator itH = pHitList->begin(), itHEnd = pHitList->end(); itH != itHEnd; ++itH)
                {
                    const CartesianVector &pos((*itH)->GetPositionVector());
                    const float hx(pos.GetX()), hy(pos.GetY()), hz(pos.GetZ());
                    allHx.push_back(hx);
                    allHy.push_back(hy);
                    allHz.push_back(hz);
                    sumX += hx;
                    sumY += hy;
                    sumZ += hz;
                    ++actHits;
                }
            }
            dActualHits.push_back(actHits);

            if (0U == actHits)
            {
                dCx.push_back(0.f);
                dCy.push_back(0.f);
                dCz.push_back(0.f);
                dRad.push_back(0.f);
            }
            else
            {
                const float cx(sumX / actHits);
                const float cy(sumY / actHits);
                const float cz(sumZ / actHits);
                float maxDistSq(0.f);
                const float *const hxPtr(&allHx[startOff]);
                const float *const hyPtr(&allHy[startOff]);
                const float *const hzPtr(&allHz[startOff]);
                for (unsigned int k = 0U; k < actHits; ++k)
                {
                    const float dx(cx - hxPtr[k]);
                    const float dy(cy - hyPtr[k]);
                    const float dz(cz - hzPtr[k]);
                    const float d2(((dx * dx) + (dy * dy)) + (dz * dz));
                    if (d2 > maxDistSq)
                        maxDistSq = d2;
                }
                dCx.push_back(cx);
                dCy.push_back(cy);
                dCz.push_back(cz);
                dRad.push_back(std::sqrt(maxDistSq));
            }
        }
    };

    for (unsigned int i = 0; i < nClusters; ++i)
    {
        const Cluster *const pParentCluster = clusterVector[i];

        if (NULL == pParentCluster)
            continue;

        // Only consider contained clusters with specific range of track associations
        const TrackList &parentTrackList(pParentCluster->GetAssociatedTrackList());
        const unsigned int nTrackAssociations(parentTrackList.size());

        if ((nTrackAssociations < m_minTrackAssociations) || (nTrackAssociations > m_maxTrackAssociations))
            continue;

        // Check compatibility of cluster with its associated tracks
        float trackEnergySum(0.);
        for (TrackList::const_iterator trackIter = parentTrackList.begin(), trackIterEnd = parentTrackList.end(); trackIter != trackIterEnd; ++trackIter)
        {
            trackEnergySum += (*trackIter)->GetEnergyAtDca();
        }

        if ((trackEnergySum < eps) || (hadronicEnergyResolution < eps))
            return STATUS_CODE_FAILURE;

        const float sigmaTrackEnergy(hadronicEnergyResolution * trackEnergySum / std::sqrt(trackEnergySum));
        const float parentClusterEnergy(pParentCluster->GetTrackComparisonEnergy(pandora));

        const float originalChi((parentClusterEnergy - trackEnergySum) / sigmaTrackEnergy);

        if (originalChi > m_chiToAttemptMerging)
            continue;

        if (ClusterHelper::IsClusterLeavingDetector(pParentCluster))
            continue;

        ensureDaughtersBuilt();
        const std::size_t nD(dClusters.size());
        if (0U == nD)
            continue;

        const Track *const pFirstTrack(*(parentTrackList.begin()));
        const CartesianVector &coneApex(pFirstTrack->GetTrackStateAtCalorimeter().GetPosition());
        const CartesianVector coneDirection(pFirstTrack->GetTrackStateAtCalorimeter().GetMomentum().GetUnitVector());
        const float apexX(coneApex.GetX()), apexY(coneApex.GetY()), apexZ(coneApex.GetZ());
        const float dirX(coneDirection.GetX()), dirY(coneDirection.GetY()), dirZ(coneDirection.GetZ());

        // Examine pairs of clusters to evaluate merging suitability.
        float highestConeFraction(0.);
        const Cluster *pBestDaughterCluster(NULL);

        const unsigned int MAX_INDEX(std::numeric_limits<unsigned int>::max());
        unsigned int bestDaughterClusterIndex(MAX_INDEX);
        int bestDaughterSoAIdx(-1);

        ClusterConeFractionList clusterConeFractionList;
        const unsigned int parentOuterLayer(pParentCluster->GetOuterPseudoLayer());

        const float *const allHxPtr = allHx.empty() ? nullptr : &allHx[0];
        const float *const allHyPtr = allHy.empty() ? nullptr : &allHy[0];
        const float *const allHzPtr = allHz.empty() ? nullptr : &allHz[0];

        for (std::size_t d = 0U; d < nD; ++d)
        {
            if (!dAlive[d])
                continue;

            const Cluster *const pDaughterCluster(dClusters[d]);
            if (pParentCluster == pDaughterCluster)
                continue;

            const float newChi((parentClusterEnergy + dTrackCompE[d] - trackEnergySum) / sigmaTrackEnergy);
            const float absNewChi(std::fabs(newChi));

            if (absNewChi > m_coarseDaughterChiCut)
                continue;

            const bool canBeSingle(absNewChi < absChiToAttempt);
            const unsigned int daughterInnerLayer(dInnerLayer[d]);
            const bool canBeMultiple((daughterInnerLayer < parentOuterLayer) || ((daughterInnerLayer - parentOuterLayer) < m_maxLayerSeparationMultiple));

            if (!canBeSingle && !canBeMultiple)
                continue;

            const float singleThresh(std::max(highestConeFraction, m_minConeFractionSingle));
            const float reqFrac((canBeSingle && canBeMultiple) ?
                std::min(singleThresh, m_minConeFractionMultiple) :
                (canBeSingle ? singleThresh : m_minConeFractionMultiple));

            const unsigned int nCaloHitsD(dNHits[d]);
            const unsigned int actHitsD(dActualHits[d]);
            float coneFraction(0.f);

            if ((0U != nCaloHitsD) && (0U != actHitsD))
            {
                if (reqFrac >= 1.f)
                    continue;

                if (!FastClusterGeom::DoesConePossiblyIntersectSphere(apexX, apexY, apexZ, dirX, dirY, dirZ,
                        m_coneCosineHalfAngle, dCx[d], dCy[d], dCz[d], dRad[d]))
                {
                    if (reqFrac >= 0.f)
                        continue;
                    coneFraction = 0.f;
                }
                else
                {
                    unsigned int minHitsFloor(0U);
                    if (reqFrac > 0.f)
                    {
                        const float rawNeed(reqFrac * static_cast<float>(nCaloHitsD));
                        minHitsFloor = (rawNeed > 1.f) ? (static_cast<unsigned int>(rawNeed) - 1U) : 0U;
                    }

                    const float *const hxPtr(allHxPtr + dHitOffset[d]);
                    const float *const hyPtr(allHyPtr + dHitOffset[d]);
                    const float *const hzPtr(allHzPtr + dHitOffset[d]);
                    unsigned int nHitsInCone(0U);

                    for (unsigned int k = 0U; k < actHitsD; ++k)
                    {
                        if ((nHitsInCone + (actHitsD - k)) <= minHitsFloor)
                            break;

                        const float dx(hxPtr[k] - apexX);
                        const float dy(hyPtr[k] - apexY);
                        const float dz(hzPtr[k] - apexZ);
                        const float mag(std::sqrt(((dx * dx) + (dy * dy)) + (dz * dz)));

                        if (std::fabs(mag) >= eps)
                        {
                            const float ux(dx / mag);
                            const float uy(dy / mag);
                            const float uz(dz / mag);
                            const float cosTheta(((dirX * ux) + (dirY * uy)) + (dirZ * uz));
                            if (cosTheta > m_coneCosineHalfAngle)
                                ++nHitsInCone;
                        }
                        else if ((std::fabs(dx) < eps) && (std::fabs(dy) < eps) && (std::fabs(dz) < eps))
                        {
                            ++nHitsInCone;
                        }
                    }

                    coneFraction = static_cast<float>(nHitsInCone) / static_cast<float>(nCaloHitsD);
                }
            }
            else if (reqFrac >= 0.f)
            {
                continue;
            }

            if (canBeSingle && (coneFraction > highestConeFraction))
            {
                highestConeFraction = coneFraction;
                pBestDaughterCluster = pDaughterCluster;
                bestDaughterClusterIndex = dOrigIdx[d];
                bestDaughterSoAIdx = static_cast<int>(d);
            }

            if (canBeMultiple && (coneFraction > m_minConeFractionMultiple))
            {
                clusterConeFractionList.insert(ClusterConeFraction(coneFraction, pDaughterCluster, dOrigIdx[d]));
            }
        }

        // If able to find match to a single cluster do so
        if ((highestConeFraction > m_minConeFractionSingle) && (NULL != pBestDaughterCluster) && (MAX_INDEX != bestDaughterClusterIndex))
        {
            clusterVector[bestDaughterClusterIndex] = NULL;
            dAlive[static_cast<std::size_t>(bestDaughterSoAIdx)] = 0U;
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, pBestDaughterCluster));
            continue;
        }

        // If single merge unsuccessful, consider multiple merges: work through the cone fraction list, starting with highest fractions
        float lastChi(originalChi);
        float daughterClusterEnergySum(0.);
        ClusterConeFractionList daughterClusters;
        bool performMultipleMerge(false);

        for (ClusterConeFractionList::const_iterator iter = clusterConeFractionList.begin(), iterEnd = clusterConeFractionList.end();
            iter != iterEnd; ++iter)
        {
            const int dIdx(origToDIdx[iter->GetClusterIndex()]);
            daughterClusterEnergySum += dTrackCompE[static_cast<std::size_t>(dIdx)];
            const float newChi((parentClusterEnergy + daughterClusterEnergySum - trackEnergySum) / sigmaTrackEnergy);

            if ((std::fabs(newChi) > std::fabs(lastChi)) || (newChi > absChiToAttempt))
                break;

            if (std::fabs(newChi) < absChiToAttempt)
                performMultipleMerge = true;

            lastChi = newChi;
            daughterClusters.insert(*iter);
        }

        if (!performMultipleMerge)
            continue;

        // Finally, merge parent with the selected daughter clusters
        for (ClusterConeFractionList::const_iterator iter = daughterClusters.begin(), iterEnd = daughterClusters.end(); iter != iterEnd; ++iter)
        {
            const unsigned int origIdx(iter->GetClusterIndex());
            clusterVector[origIdx] = NULL;
            dAlive[static_cast<std::size_t>(origToDIdx[origIdx])] = 0U;
            PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, PandoraContentApi::MergeAndDeleteClusters(*this, pParentCluster, iter->GetCluster()));
        }
    }

    return STATUS_CODE_SUCCESS;
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode TrackDrivenMergingAlg::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF(STATUS_CODE_SUCCESS, !=, XmlHelper::ProcessAlgorithm(*this, xmlHandle, "TrackClusterAssociation",
        m_trackClusterAssociationAlgName));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinTrackAssociations", m_minTrackAssociations));

    if (m_minTrackAssociations < 1)
        return STATUS_CODE_INVALID_PARAMETER;

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxTrackAssociations", m_maxTrackAssociations));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ChiToAttemptMerging", m_chiToAttemptMerging));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "CoarseDaughterChiCut", m_coarseDaughterChiCut));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ConeCosineHalfAngle", m_coneCosineHalfAngle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinConeFractionSingle", m_minConeFractionSingle));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MinConeFractionMultiple", m_minConeFractionMultiple));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "MaxLayerSeparationMultiple", m_maxLayerSeparationMultiple));

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
