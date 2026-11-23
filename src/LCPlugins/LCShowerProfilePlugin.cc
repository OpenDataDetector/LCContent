/**
 *  @file   LCContent/src/LCPlugins/LCShowerProfilePlugin.cc
 * 
 *  @brief  Implementation of the lc shower profile plugin class.
 * 
 *  $Log: $
 */

#include "Pandora/AlgorithmHeaders.h"

#include "LCPlugins/LCShowerProfilePlugin.h"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace pandora;

namespace lc_content
{

void LCShowerProfilePlugin::FlatShowerProfile::Reset(const int nBins, const size_t reserveHits)
{
    const size_t totalBins(static_cast<size_t>(nBins) * static_cast<size_t>(nBins));
    const FlatBinEntry initEntry = { 0.f, -1, -1, -1, -1, 0u, 0u, 0u, 0u };
    if ((m_nBins != nBins) || (m_bins.size() != totalBins))
    {
        m_nBins = nBins;
        m_bins.assign(totalBins, initEntry);
    }
    else
    {
        FlatBinEntry *const bins(m_bins.data());
        for (size_t i = 0, iEnd = m_touchedBins.size(); i < iEnd; ++i)
            bins[m_touchedBins[i]] = initEntry;
    }
    m_touchedBins.clear();
    m_activeBins.clear();
    m_hitArena.clear();
    if (m_hitArena.capacity() < reserveHits)
        m_hitArena.reserve(reserveHits);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::FlatShowerProfile::AppendUsedHit(const int uBin, const int vBin, const CaloHit *const pCaloHit)
{
    const uint16_t flatIdx(static_cast<uint16_t>(uBin * m_nBins + vBin));
    FlatBinEntry &entry(m_bins[flatIdx]);
    if (0u == entry.m_inTouched)
    {
        entry.m_inTouched = 1u;
        m_touchedBins.push_back(flatIdx);
    }
    if (0u == entry.m_inActive)
    {
        entry.m_inActive = 1u;
        m_activeBins.push_back(flatIdx);
    }
    const int32_t nodeIdx(static_cast<int32_t>(m_hitArena.size()));
    m_hitArena.push_back({ pCaloHit, -1 });
    if (entry.m_headIdx < 0)
        entry.m_headIdx = nodeIdx;
    else
        m_hitArena[static_cast<size_t>(entry.m_tailIdx)].next = nodeIdx;
    entry.m_tailIdx = nodeIdx;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::FlatShowerProfile::AppendUnusedHit(const int uBin, const int vBin, const CaloHit *const pCaloHit)
{
    const uint16_t flatIdx(static_cast<uint16_t>(uBin * m_nBins + vBin));
    FlatBinEntry &entry(m_bins[flatIdx]);
    if (0u == entry.m_inTouched)
    {
        entry.m_inTouched = 1u;
        m_touchedBins.push_back(flatIdx);
    }
    const int32_t nodeIdx(static_cast<int32_t>(m_hitArena.size()));
    m_hitArena.push_back({ pCaloHit, -1 });
    if (entry.m_unusedHeadIdx < 0)
        entry.m_unusedHeadIdx = nodeIdx;
    else
        m_hitArena[static_cast<size_t>(entry.m_unusedTailIdx)].next = nodeIdx;
    entry.m_unusedTailIdx = nodeIdx;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::FlatShowerProfile::FinalizeActiveBins()
{
    if (m_activeBins.size() > 1u)
        std::sort(m_activeBins.begin(), m_activeBins.end());
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::FlatShowerProfile::Swap(FlatShowerProfile &other)
{
    std::swap(m_nBins, other.m_nBins);
    m_bins.swap(other.m_bins);
    m_hitArena.swap(other.m_hitArena);
    m_touchedBins.swap(other.m_touchedBins);
    m_activeBins.swap(other.m_activeBins);
}

//------------------------------------------------------------------------------------------------------------------------------------------

LCShowerProfilePlugin::LCShowerProfilePlugin() :
    m_cachedTkFirst(nullptr),
    m_cachedTkLast(nullptr),
    m_cachedTkVecSize(0u),
    m_cachedTkFirstPos(0.f, 0.f, 0.f),
    m_cachedTkLastPos(0.f, 0.f, 0.f),
    m_showerStartMipFraction(0.8f),
    m_showerStartNonMipLayers(2),
    m_longProfileBinWidth(0.5f),
    m_longProfileNBins(100),
    m_longProfileMinCosAngle(0.3f),
    m_longProfileCriticalEnergy(0.08f),
    m_longProfileParameter0(1.25f),
    m_longProfileParameter1(0.5f),
    m_longProfileMaxDifference(0.1f),
    m_transProfileNBins(41),
    m_transProfilePeakThreshold(std::numeric_limits<float>::epsilon()),
    m_transProfilePeakFindingMetric(0),
    m_transProfileMinNBinsCut(2),
    m_transProfileTrackNearbyNSlices(3),
    m_transProfileMinTrackToPeakCut(1.6f),
    m_transProfileMinDisTrackMatch(1.6f)
{
    for (int d2 = 0; d2 <= 3200; ++d2)
        m_sqrtDist2Table[d2] = std::sqrt(static_cast<float>(d2));

    for (unsigned int i = 0; i < 16u; ++i)
        m_isFineGranularity[i] = -1;

    this->InitLongProfileTables();
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::InitLongProfileTables()
{
    m_longHalfT.resize(m_longProfileNBins);
    m_longExpTerm.resize(m_longProfileNBins);
    float t(0.f);
    for (unsigned int iBin = 0; iBin < m_longProfileNBins; ++iBin)
    {
        t += m_longProfileBinWidth;
        m_longHalfT[iBin] = t / 2.f;
        m_longExpTerm[iBin] = std::exp(-t / 2.);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool LCShowerProfilePlugin::IsFineGranularity(const HitType hitType) const
{
    const unsigned int htIdx(static_cast<unsigned int>(hitType));
    if (htIdx < 16u)
    {
        if (m_isFineGranularity[htIdx] < 0)
            m_isFineGranularity[htIdx] = (this->GetPandora().GetGeometry()->GetHitTypeGranularity(hitType) <= FINE) ? 1 : 0;
        return (m_isFineGranularity[htIdx] != 0);
    }

    return (this->GetPandora().GetGeometry()->GetHitTypeGranularity(hitType) <= FINE);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::CalculateShowerStartLayer(const Cluster *const pCluster, unsigned int &showerStartLayer) const
{
    showerStartLayer = std::numeric_limits<unsigned int>::max();

    const unsigned int innerLayer(pCluster->GetInnerPseudoLayer()), outerLayer(pCluster->GetOuterPseudoLayer());
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    bool foundLastForwardLayer(false);
    unsigned int currentShowerLayers(0), lastForwardLayer(outerLayer);

    OrderedCaloHitList::const_iterator iter(orderedCaloHitList.lower_bound(innerLayer));
    const OrderedCaloHitList::const_iterator iterEnd(orderedCaloHitList.end());

    // Find two consecutive shower layers using single forward map walk
    for (unsigned int iLayer = innerLayer; iLayer <= outerLayer; ++iLayer)
    {
        while ((iter != iterEnd) && (iter->first < iLayer))
            ++iter;

        const bool isLayerPopulated((iter != iterEnd) && (iter->first == iLayer) && !iter->second->empty());
        float mipFraction(0.f);

        if (isLayerPopulated)
        {
            unsigned int nMipHits(0);
            unsigned int nHitsInLayer(0);

            for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
            {
                if ((*hitIter)->IsPossibleMip())
                    nMipHits++;
                ++nHitsInLayer;
            }

            if (0 == nHitsInLayer)
                throw StatusCodeException(STATUS_CODE_FAILURE);

            mipFraction = static_cast<float>(nMipHits) / static_cast<float>(nHitsInLayer);
        }

        if (mipFraction - m_showerStartMipFraction > std::numeric_limits<float>::epsilon())
        {
            currentShowerLayers = 0;
        }
        else if (++currentShowerLayers >= m_showerStartNonMipLayers)
        {
            if (isLayerPopulated)
                lastForwardLayer = iLayer;

            foundLastForwardLayer = true;
            break;
        }
    }

    if (!foundLastForwardLayer)
    {
        showerStartLayer = outerLayer;
        return;
    }

    unsigned int currentMipLayers(0);
    showerStartLayer = lastForwardLayer;

    // Now go backwards over populated layers using reverse map iterator
    for (OrderedCaloHitList::const_reverse_iterator rIter = orderedCaloHitList.rbegin(), rIterEnd = orderedCaloHitList.rend();
         rIter != rIterEnd; ++rIter)
    {
        const unsigned int iLayer(rIter->first);
        if (iLayer > lastForwardLayer)
            continue;
        if (iLayer < innerLayer)
            break;
        if (rIter->second->empty())
            continue;

        unsigned int nMipHits(0);
        unsigned int nHitsInLayer(0);

        for (CaloHitList::const_iterator hitIter = rIter->second->begin(), hitIterEnd = rIter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            if ((*hitIter)->IsPossibleMip())
                nMipHits++;
            ++nHitsInLayer;
        }

        if (0 == nHitsInLayer)
            throw StatusCodeException(STATUS_CODE_FAILURE);

        const float mipFraction(static_cast<float>(nMipHits) / static_cast<float>(nHitsInLayer));

        if (mipFraction - m_showerStartMipFraction < std::numeric_limits<float>::epsilon())
        {
            currentMipLayers = 0;
            showerStartLayer = iLayer;
        }
        else if (++currentMipLayers >= m_showerStartNonMipLayers)
        {
            return;
        }

        if (0 == iLayer)
            return;
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::CalculateLongitudinalProfile(const Cluster *const pCluster, float &profileStart, float &profileDiscrepancy) const
{
    // 1. Construct cluster profile.
    const float clusterEnergy(pCluster->GetElectromagneticEnergy() - pCluster->GetIsolatedElectromagneticEnergy());

    if ((clusterEnergy < std::numeric_limits<float>::epsilon()) || (pCluster->GetNCaloHits() < 1))
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    if (!this->IsFineGranularity(pCluster->GetInnerLayerHitType()))
        return;

    const CartesianVector &clusterDirection(pCluster->GetFitToAllHitsResult().IsFitSuccessful() ?
        pCluster->GetFitToAllHitsResult().GetDirection() : pCluster->GetInitialDirection());

    m_longProfile.assign(m_longProfileNBins, 0.f);
    float *const profile(m_longProfile.data());
    float eCalEnergy(0.f), nRadiationLengths(0.f), nRadiationLengthsInLastLayer(0.f);

    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());
    const unsigned int innerPseudoLayer(pCluster->GetInnerPseudoLayer());
    const unsigned int outerPseudoLayer(pCluster->GetOuterPseudoLayer());
    const unsigned int firstPseudoLayer(this->GetPandora().GetPlugins()->GetPseudoLayerPlugin()->GetPseudoLayerAtIp());

    OrderedCaloHitList::const_iterator iter(orderedCaloHitList.lower_bound(innerPseudoLayer));
    const OrderedCaloHitList::const_iterator iterEnd(orderedCaloHitList.end());

    for (unsigned int iLayer = innerPseudoLayer; iLayer <= outerPseudoLayer; ++iLayer)
    {
        while ((iter != iterEnd) && (iter->first < iLayer))
            ++iter;

        if ((iter == iterEnd) || (iter->first != iLayer) || iter->second->empty())
        {
            nRadiationLengths += nRadiationLengthsInLastLayer;
            continue;
        }

        // Extract information from calo hits
        bool isFineGranularity(true);
        float energyInLayer(0.f), nRadiationLengthsInLayer(0.f);
        unsigned int nHitsInLayer(0u);

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CaloHit *const pHit(*hitIter);
            if (!this->IsFineGranularity(pHit->GetHitType()))
            {
                isFineGranularity = false;
                break;
            }

            energyInLayer += pHit->GetElectromagneticEnergy();
            const float cosOpeningAngle(std::fabs(pHit->GetCellNormalVector().GetCosOpeningAngle(clusterDirection)));
            nRadiationLengthsInLayer += pHit->GetNCellRadiationLengths() / std::max(cosOpeningAngle, m_longProfileMinCosAngle);
            ++nHitsInLayer;
        }

        if (!isFineGranularity)
            break;

        if (0u == nHitsInLayer)
            throw StatusCodeException(STATUS_CODE_FAILURE);

        eCalEnergy += energyInLayer;
        nRadiationLengthsInLayer /= static_cast<float>(nHitsInLayer);
        nRadiationLengthsInLastLayer = nRadiationLengthsInLayer;
        nRadiationLengths += nRadiationLengthsInLayer;

        // Account for layers before start of cluster
        if (innerPseudoLayer == iLayer)
            nRadiationLengths *= static_cast<float>(innerPseudoLayer + 1 - firstPseudoLayer);

        // Finally, create the profile
        const float endPosition(nRadiationLengths / m_longProfileBinWidth);
        const unsigned int endBin(std::min(static_cast<unsigned int>(endPosition), m_longProfileNBins - 1));

        const float deltaPosition(nRadiationLengthsInLayer / m_longProfileBinWidth);

        const float startPosition(endPosition - deltaPosition);
        const unsigned int startBin(static_cast<unsigned int>(startPosition));

        for (unsigned int iBin = startBin; iBin <= endBin; ++iBin)
        {
            float delta(1.f);

            if (startBin == iBin)
            {
                delta -= startPosition - startBin;
            }
            else if (endBin == iBin)
            {
                delta -= 1.f - endPosition + endBin;
            }

            profile[iBin] += energyInLayer * (delta / deltaPosition);
        }
    }

    const unsigned int profileEndBin(std::min(static_cast<unsigned int>(nRadiationLengths / m_longProfileBinWidth), m_longProfileNBins));

    if ((0 == profileEndBin) || (eCalEnergy < std::numeric_limits<float>::epsilon()))
        throw StatusCodeException(STATUS_CODE_FAILURE);

    // 2. Construct expected cluster profile only up to profileEndBin using precomputed exp(-t/2.) table
    const double a(m_longProfileParameter0 + m_longProfileParameter1 * std::log(clusterEnergy / m_longProfileCriticalEnergy));
    const double gammaA(std::exp(lgamma(a)));
    const float aMinus1F(static_cast<float>(a - 1.));
    const double halfClusterEnergy(clusterEnergy / 2.);

    if (m_expectedProfile.size() < profileEndBin)
        m_expectedProfile.resize(profileEndBin);
    float *const expectedProfile(m_expectedProfile.data());

    for (unsigned int iBin = 0; iBin < profileEndBin; ++iBin)
    {
        expectedProfile[iBin] = static_cast<float>(halfClusterEnergy * std::pow(m_longHalfT[iBin], aMinus1F) *
            m_longExpTerm[iBin] * m_longProfileBinWidth / gammaA);
    }

    // 3. Compare the cluster profile with the expected profile
    unsigned int binOffsetAtMinDifference(0);
    float minProfileDifference(std::numeric_limits<float>::max());

    for (unsigned int iBinOffset = 0; iBinOffset < profileEndBin; ++iBinOffset)
    {
        float profileDifference(0.f);

        for (unsigned int iBin = 0; iBin < profileEndBin; ++iBin)
        {
            if (iBin < iBinOffset)
            {
                profileDifference += profile[iBin];
            }
            else
            {
                profileDifference += std::fabs(expectedProfile[iBin - iBinOffset] - profile[iBin]);
            }
        }

        if (profileDifference < minProfileDifference)
        {
            minProfileDifference = profileDifference;
            binOffsetAtMinDifference = iBinOffset;
        }

        if (profileDifference - minProfileDifference > m_longProfileMaxDifference)
            break;
    }

    profileStart = binOffsetAtMinDifference * m_longProfileBinWidth;
    profileDiscrepancy = minProfileDifference / eCalEnergy;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::CalculateLongitudinalProfileFromHits(const CaloHitList &caloHitList, float &profileStart, float &profileDiscrepancy) const
{
    if (caloHitList.empty())
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    double emEnergySum(0.);
    unsigned int innerPseudoLayer(std::numeric_limits<unsigned int>::max());
    unsigned int outerPseudoLayer(0u);
    size_t nHitsTotal(0u);

    for (CaloHitList::const_iterator hIter = caloHitList.begin(), hIterEnd = caloHitList.end(); hIter != hIterEnd; ++hIter)
    {
        const CaloHit *const pHit(*hIter);
        emEnergySum += pHit->GetElectromagneticEnergy();
        const unsigned int pl(pHit->GetPseudoLayer());
        if (pl < innerPseudoLayer) innerPseudoLayer = pl;
        if (pl > outerPseudoLayer) outerPseudoLayer = pl;
        ++nHitsTotal;
    }

    const float clusterEnergy(static_cast<float>(emEnergySum));
    if ((clusterEnergy < std::numeric_limits<float>::epsilon()) || (nHitsTotal < 1u))
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    // Determine dominant inner-layer HitType and initialDirection, plus occupied layer count
    float hitTypeHadEnergy[16] = { 0.f };
    HitType bestInnerHitType(ECAL);
    float bestInnerTypeEnergy(-1.f);
    CartesianVector innerDirSum(0.f, 0.f, 0.f);

    const unsigned int layerSpan(outerPseudoLayer - innerPseudoLayer + 1u);
    const LayerLongAccum zeroAcc = { 0.f, 0.f, 0u, 0u };
    m_layerLongScratch.assign(layerSpan, zeroAcc);
    unsigned int nOccupiedLayers(0u);

    m_fitPointsScratch.clear();
    m_fitPointsScratch.reserve(nHitsTotal);

    for (CaloHitList::const_iterator hIter = caloHitList.begin(), hIterEnd = caloHitList.end(); hIter != hIterEnd; ++hIter)
    {
        const CaloHit *const pHit(*hIter);
        const unsigned int pl(pHit->GetPseudoLayer());
        LayerLongAccum &acc(m_layerLongScratch[pl - innerPseudoLayer]);
        if (0u == acc.nHits)
            ++nOccupiedLayers;
        ++acc.nHits;

        if (pl == innerPseudoLayer)
        {
            innerDirSum += pHit->GetExpectedDirection();
            const HitType ht(pHit->GetHitType());
            const unsigned int htIdx(static_cast<unsigned int>(ht));
            if (htIdx < 16u)
            {
                hitTypeHadEnergy[htIdx] += pHit->GetHadronicEnergy();
                if (hitTypeHadEnergy[htIdx] > bestInnerTypeEnergy)
                {
                    bestInnerTypeEnergy = hitTypeHadEnergy[htIdx];
                    bestInnerHitType = ht;
                }
            }
            else if (pHit->GetHadronicEnergy() > bestInnerTypeEnergy)
            {
                bestInnerTypeEnergy = pHit->GetHadronicEnergy();
                bestInnerHitType = ht;
            }
        }

        m_fitPointsScratch.push_back(ClusterFitPoint(pHit));
    }

    if (!this->IsFineGranularity(bestInnerHitType))
        return;

    CartesianVector clusterDirection(0.f, 0.f, 0.f);
    ClusterFitResult fitResult;
    if ((nOccupiedLayers >= 2u) && (STATUS_CODE_SUCCESS == ClusterFitHelper::FitPoints(m_fitPointsScratch, fitResult)) && fitResult.IsFitSuccessful())
    {
        clusterDirection = fitResult.GetDirection();
    }
    else
    {
        clusterDirection = innerDirSum.GetUnitVector();
    }

    // Reset energy/radLen sums and accumulate per-layer longitudinal profile
    for (unsigned int s = 0u; s < layerSpan; ++s)
    {
        m_layerLongScratch[s].energy = 0.f;
        m_layerLongScratch[s].radLenSum = 0.f;
        m_layerLongScratch[s].nHits = 0u;
        m_layerLongScratch[s].hasNonFine = 0u;
    }

    for (CaloHitList::const_iterator hIter = caloHitList.begin(), hIterEnd = caloHitList.end(); hIter != hIterEnd; ++hIter)
    {
        const CaloHit *const pHit(*hIter);
        LayerLongAccum &acc(m_layerLongScratch[pHit->GetPseudoLayer() - innerPseudoLayer]);
        if (0u != acc.hasNonFine)
            continue;
        if (!this->IsFineGranularity(pHit->GetHitType()))
        {
            acc.hasNonFine = 1u;
            continue;
        }
        acc.energy += pHit->GetElectromagneticEnergy();
        const float cosOpeningAngle(std::fabs(pHit->GetCellNormalVector().GetCosOpeningAngle(clusterDirection)));
        acc.radLenSum += pHit->GetNCellRadiationLengths() / std::max(cosOpeningAngle, m_longProfileMinCosAngle);
        ++acc.nHits;
    }

    m_longProfile.assign(m_longProfileNBins, 0.f);
    float *const profile(m_longProfile.data());
    float eCalEnergy(0.f), nRadiationLengths(0.f), nRadiationLengthsInLastLayer(0.f);
    const unsigned int firstPseudoLayer(this->GetPandora().GetPlugins()->GetPseudoLayerPlugin()->GetPseudoLayerAtIp());

    for (unsigned int iLayer = innerPseudoLayer; iLayer <= outerPseudoLayer; ++iLayer)
    {
        const LayerLongAccum &acc(m_layerLongScratch[iLayer - innerPseudoLayer]);
        if (0u != acc.hasNonFine)
            break;

        if (0u == acc.nHits)
        {
            nRadiationLengths += nRadiationLengthsInLastLayer;
            continue;
        }

        eCalEnergy += acc.energy;
        const float nRadiationLengthsInLayer(acc.radLenSum / static_cast<float>(acc.nHits));
        nRadiationLengthsInLastLayer = nRadiationLengthsInLayer;
        nRadiationLengths += nRadiationLengthsInLayer;

        if (innerPseudoLayer == iLayer)
            nRadiationLengths *= static_cast<float>(innerPseudoLayer + 1 - firstPseudoLayer);

        const float endPosition(nRadiationLengths / m_longProfileBinWidth);
        const unsigned int endBin(std::min(static_cast<unsigned int>(endPosition), m_longProfileNBins - 1));
        const float deltaPosition(nRadiationLengthsInLayer / m_longProfileBinWidth);
        const float startPosition(endPosition - deltaPosition);
        const unsigned int startBin(static_cast<unsigned int>(startPosition));

        for (unsigned int iBin = startBin; iBin <= endBin; ++iBin)
        {
            float delta(1.f);
            if (startBin == iBin)
                delta -= startPosition - startBin;
            else if (endBin == iBin)
                delta -= 1.f - endPosition + endBin;
            profile[iBin] += acc.energy * (delta / deltaPosition);
        }
    }

    const unsigned int profileEndBin(std::min(static_cast<unsigned int>(nRadiationLengths / m_longProfileBinWidth), m_longProfileNBins));
    if ((0 == profileEndBin) || (eCalEnergy < std::numeric_limits<float>::epsilon()))
        throw StatusCodeException(STATUS_CODE_FAILURE);

    const double a(m_longProfileParameter0 + m_longProfileParameter1 * std::log(clusterEnergy / m_longProfileCriticalEnergy));
    const double gammaA(std::exp(lgamma(a)));
    const float aMinus1F(static_cast<float>(a - 1.));
    const double halfClusterEnergy(clusterEnergy / 2.);

    if (m_expectedProfile.size() < profileEndBin)
        m_expectedProfile.resize(profileEndBin);
    float *const expectedProfile(m_expectedProfile.data());

    for (unsigned int iBin = 0; iBin < profileEndBin; ++iBin)
    {
        expectedProfile[iBin] = static_cast<float>(halfClusterEnergy * std::pow(m_longHalfT[iBin], aMinus1F) *
            m_longExpTerm[iBin] * m_longProfileBinWidth / gammaA);
    }

    unsigned int binOffsetAtMinDifference(0);
    float minProfileDifference(std::numeric_limits<float>::max());

    for (unsigned int iBinOffset = 0; iBinOffset < profileEndBin; ++iBinOffset)
    {
        float profileDifference(0.f);
        for (unsigned int iBin = 0; iBin < profileEndBin; ++iBin)
        {
            if (iBin < iBinOffset)
                profileDifference += profile[iBin];
            else
                profileDifference += std::fabs(expectedProfile[iBin - iBinOffset] - profile[iBin]);
        }

        if (profileDifference < minProfileDifference)
        {
            minProfileDifference = profileDifference;
            binOffsetAtMinDifference = iBinOffset;
        }

        if (profileDifference - minProfileDifference > m_longProfileMaxDifference)
            break;
    }

    profileStart = binOffsetAtMinDifference * m_longProfileBinWidth;
    profileDiscrepancy = minProfileDifference / eCalEnergy;
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::CalculateTransverseProfile(const Cluster *const pCluster, const unsigned int maxPseudoLayer, ShowerPeakList &showerPeakList,
    const bool inclusiveMode) const
{
    m_peaksFirst.clear();
    this->CalculateTracklessTransverseShowers(pCluster, maxPseudoLayer, inclusiveMode, m_profileFirst, m_peaksFirst);

    if (inclusiveMode)
        this->AssociateUnavailableBinsToPeaks(m_profileFirst, m_peaksFirst);

    ShowerPeakList showerPeakListNonPhoton;
    this->ConvertBinsToShowerLists(m_profileFirst, m_peaksFirst, showerPeakList, showerPeakListNonPhoton, inclusiveMode);
    std::sort(showerPeakList.begin(), showerPeakList.end(), LCShowerProfilePlugin::SortShowerPeakListByEnergy);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::CalculateTrackBasedTransverseProfile(const Cluster *const pCluster, const unsigned int maxPseudoLayer, const Track *const pMinTrack,
    const TrackVector &trackVector, ShowerPeakList &showerPeakListPhoton, ShowerPeakList &showerPeakListNonPhoton) const
{
    if (m_transProfileTrackNearbyNSlices > maxPseudoLayer || m_transProfileTrackNearbyNSlices == 0)
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    const unsigned int pseudoLayerPerSlice(maxPseudoLayer / m_transProfileTrackNearbyNSlices);

    m_peaksFirst.clear();
    m_trackProjections.clear();
    this->CalculateTrackNearbyTransverseShowers(pCluster, pseudoLayerPerSlice, pMinTrack, trackVector,
        m_profileFirst, m_peaksFirst, m_trackProjections);

    if (m_transProfileTrackNearbyNSlices > 1)
    {
        for (unsigned int nIter = 1, nIterEnd = m_transProfileTrackNearbyNSlices; nIter != nIterEnd; ++nIter)
        {
            if (!this->HasPhotonCandidate(m_peaksFirst))
                return;

            const unsigned int pseudoLayerEnd((nIter == m_transProfileTrackNearbyNSlices - 1) ? maxPseudoLayer : pseudoLayerPerSlice * (nIter + 1));

            m_peaksNext.clear();
            this->CalculateTracklessTransverseShowers(pCluster, pseudoLayerEnd, false, m_profileNext, m_peaksNext);
            this->MarkPeaksCloseToTracks(m_trackProjections, m_peaksNext);
            this->MatchPeaksInTwoSlices(m_peaksFirst, m_peaksNext);
            m_profileFirst.Swap(m_profileNext);
            m_peaksFirst.swap(m_peaksNext);
        }
    }

    this->ConvertBinsToShowerLists(m_profileFirst, m_peaksFirst, showerPeakListPhoton, showerPeakListNonPhoton, false);
    std::sort(showerPeakListPhoton.begin(), showerPeakListPhoton.end(), LCShowerProfilePlugin::SortShowerPeakListByEnergy);
    std::sort(showerPeakListNonPhoton.begin(), showerPeakListNonPhoton.end(), LCShowerProfilePlugin::SortShowerPeakListByEnergy);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::CalculateTracklessTransverseShowers(const Cluster *const pCluster, const unsigned int maxPseudoLayer,
    const bool inclusiveMode, FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const
{
    this->InitialiseTransverseProfile(pCluster, maxPseudoLayer, inclusiveMode, showerProfile);
    this->ProcessShowerProfile(showerProfile, showerPeakObjectVector);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::CalculateTrackNearbyTransverseShowers(const Cluster *const pCluster, const unsigned int maxPseudoLayer,
    const Track *const pMinTrack, const TrackVector &trackVector, FlatShowerProfile &showerProfile,
    ShowerPeakObjectVector &showerPeakObjectVector, TwoDBinVector &trackProjectionVector) const
{
    this->InitialiseTransverseProfileWithTracks(pCluster, maxPseudoLayer, pMinTrack, trackVector, showerProfile, trackProjectionVector);
    this->ProcessShowerProfile(showerProfile, showerPeakObjectVector);
    this->MarkPeaksCloseToTracks(trackProjectionVector, showerPeakObjectVector);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::InitialiseTransverseProfile(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer,
    const bool inclusiveMode, FlatShowerProfile &showerProfile) const
{
    CartesianVector innerLayerCentroid(0.f, 0.f, 0.f), uAxis(0.f, 0.f, 0.f), vAxis(0.f, 0.f, 0.f);
    this->CalculateProjectionAxes(pCluster, innerLayerCentroid, uAxis, vAxis);
    this->InitialiseTwoDShowerProfile(pCluster, maxPseudoLayer, innerLayerCentroid, uAxis, vAxis, inclusiveMode, showerProfile);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::InitialiseTransverseProfileWithTracks(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer,
    const Track *const pMinTrack, const TrackVector &trackVector, FlatShowerProfile &showerProfile, TwoDBinVector &trackProjectionVector) const
{
    CartesianVector innerLayerCentroid(0.f, 0.f, 0.f), uAxis(0.f, 0.f, 0.f), vAxis(0.f, 0.f, 0.f);
    this->CalculateProjectionAxes(pCluster, innerLayerCentroid, uAxis, vAxis, pMinTrack);
    this->FindTracksProjection(pCluster, trackVector, innerLayerCentroid, uAxis, vAxis, trackProjectionVector);
    this->InitialiseTwoDShowerProfile(pCluster, maxPseudoLayer, innerLayerCentroid, uAxis, vAxis, false, showerProfile);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::CalculateProjectionAxes(const Cluster *const pCluster, CartesianVector &innerLayerCentroid, CartesianVector &uAxis,
    CartesianVector &vAxis, const Track *const pMinTrack) const
{
    innerLayerCentroid = pMinTrack ? (pMinTrack->GetTrackStateAtCalorimeter()).GetPosition() : pCluster->GetCentroid(pCluster->GetInnerPseudoLayer());
    if (innerLayerCentroid.GetMagnitudeSquared() < std::numeric_limits<float>::epsilon())
    {
        throw StatusCodeException(STATUS_CODE_FAILURE);
    }

    if ((std::fabs(innerLayerCentroid.GetX()) < std::numeric_limits<float>::epsilon()) &&
        (std::fabs(innerLayerCentroid.GetY()) < std::numeric_limits<float>::epsilon()))
    {
        uAxis.SetValues(1.f, 0.f, 0.f);
    }
    else
    {
        uAxis = CartesianVector(innerLayerCentroid.GetY(), -innerLayerCentroid.GetX(), 0.f).GetUnitVector();
    }
    vAxis = uAxis.GetCrossProduct(innerLayerCentroid).GetUnitVector();
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::InitialiseTwoDShowerProfile(const Cluster *const pCluster, const unsigned int maxPseudoLayer,
    const CartesianVector &innerLayerCentroid, const CartesianVector &uAxis, const CartesianVector &vAxis,
    const bool inclusiveMode, FlatShowerProfile &showerProfile) const
{
    showerProfile.Reset(m_transProfileNBins, pCluster->GetNCaloHits());
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());
    const int nOffsetBins(m_transProfileNBins / 2);

    for (OrderedCaloHitList::const_iterator iter = orderedCaloHitList.begin(), iterEnd = orderedCaloHitList.end(); iter != iterEnd; ++iter)
    {
        const unsigned int pseudoLayer(iter->first);
        if (!inclusiveMode && (pseudoLayer > maxPseudoLayer))
            break;

        for (CaloHitList::const_iterator hitIter = iter->second->begin(), hitIterEnd = iter->second->end(); hitIter != hitIterEnd; ++hitIter)
        {
            const CaloHit *const pCaloHit(*hitIter);
            const float cellLengthScale(pCaloHit->GetCellLengthScale());

            if (cellLengthScale < std::numeric_limits<float>::epsilon())
                throw StatusCodeException(STATUS_CODE_FAILURE);

            int uBin(0), vBin(0);
            this->FindHitPositionProjection(pCaloHit->GetPositionVector(), innerLayerCentroid, uAxis, vAxis, nOffsetBins, cellLengthScale, uBin, vBin);
            if ((uBin >= 0) && (vBin >= 0) && (uBin < m_transProfileNBins) && (vBin < m_transProfileNBins))
            {
                if (pseudoLayer > maxPseudoLayer)
                {
                    showerProfile.AppendUnusedHit(uBin, vBin, pCaloHit);
                }
                else
                {
                    showerProfile.At(uBin, vBin).m_energy += pCaloHit->GetElectromagneticEnergy();
                    showerProfile.AppendUsedHit(uBin, vBin, pCaloHit);
                }
            }
            else if (inclusiveMode)
            {
                int uEdgeBin(0), vEdgeBin(0);
                this->FindBoundaryBins(uBin, vBin, 0, m_transProfileNBins - 1, 0, m_transProfileNBins - 1, uEdgeBin, vEdgeBin);
                showerProfile.AppendUnusedHit(uEdgeBin, vEdgeBin, pCaloHit);
            }
        }
    }
    showerProfile.FinalizeActiveBins();
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::FindTracksProjection(const Cluster *const pCluster, const TrackVector &trackVector, const CartesianVector &innerLayerCentroid,
    const CartesianVector &uAxis, const CartesianVector &vAxis, TwoDBinVector &trackProjectionVector) const
{
    const float cellLengthScale(this->GetCellLengthScale(pCluster));
    if (cellLengthScale < std::numeric_limits<float>::epsilon())
        throw StatusCodeException(STATUS_CODE_FAILURE);

    if (trackVector.empty())
        return;

    const Track *const curFirst(trackVector.front());
    const Track *const curLast(trackVector.back());
    const CartesianVector &curFirstPos((curFirst->GetTrackStateAtCalorimeter()).GetPosition());
    const CartesianVector &curLastPos((curLast->GetTrackStateAtCalorimeter()).GetPosition());
    const bool sameEndpoints =
        (trackVector.size() == m_cachedTkVecSize) &&
        (curFirst == m_cachedTkFirst) &&
        (curLast == m_cachedTkLast) &&
        (curFirstPos.GetX() == m_cachedTkFirstPos.GetX()) &&
        (curFirstPos.GetY() == m_cachedTkFirstPos.GetY()) &&
        (curFirstPos.GetZ() == m_cachedTkFirstPos.GetZ()) &&
        (curLastPos.GetX() == m_cachedTkLastPos.GetX()) &&
        (curLastPos.GetY() == m_cachedTkLastPos.GetY()) &&
        (curLastPos.GetZ() == m_cachedTkLastPos.GetZ());

    if (!sameEndpoints)
    {
        m_cachedTkVecSize = trackVector.size();
        m_cachedTkFirst = curFirst;
        m_cachedTkLast = curLast;
        m_cachedTkFirstPos = curFirstPos;
        m_cachedTkLastPos = curLastPos;
        m_cachedTkPositions.clear();
        m_cachedTkPositions.reserve(trackVector.size());

        for (TrackVector::const_iterator iter = trackVector.begin(), iterEnd = trackVector.end(); iter != iterEnd; ++iter)
        {
            const Track *const pTrack(*iter);
            if (!pTrack->CanFormClusterlessPfo() && !pTrack->CanFormPfo()) continue;
            if (!(pTrack->GetDaughterList()).empty()) continue;
            m_cachedTkPositions.push_back((pTrack->GetTrackStateAtCalorimeter()).GetPosition());
        }
    }

    const int nOffsetBins(m_transProfileNBins / 2);
    const CartesianVector *const tkPos(m_cachedTkPositions.data());
    for (size_t i = 0, iEnd = m_cachedTkPositions.size(); i < iEnd; ++i)
    {
        int uBin(0), vBin(0);
        this->FindHitPositionProjection(tkPos[i], innerLayerCentroid, uAxis, vAxis, nOffsetBins, cellLengthScale, uBin, vBin);
        if ((uBin >= 0) && (vBin >= 0) && (uBin < m_transProfileNBins) && (vBin < m_transProfileNBins))
        {
            trackProjectionVector.push_back(std::make_pair(uBin, vBin));
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

float LCShowerProfilePlugin::GetCellLengthScale(const Cluster *const pCluster) const
{
    const OrderedCaloHitList &orderedCaloHitList(pCluster->GetOrderedCaloHitList());

    if (orderedCaloHitList.empty())
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    OrderedCaloHitList::const_iterator orderedCaloHitListIter(orderedCaloHitList.begin());

    if (orderedCaloHitListIter->second->empty())
        throw StatusCodeException(STATUS_CODE_FAILURE);

    CaloHitList::const_iterator caloHitListIter(orderedCaloHitListIter->second->begin());
    return (*caloHitListIter)->GetCellLengthScale();
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::MaskLowHeightRegions(FlatShowerProfile &showerProfile) const
{
    FlatBinEntry *const bins(showerProfile.m_bins.data());
    if (!(m_transProfilePeakThreshold > 0.f))
    {
        const size_t totalBins(showerProfile.m_bins.size());
        showerProfile.m_activeBins.clear();
        showerProfile.m_activeBins.reserve(totalBins);
        for (size_t idx = 0; idx < totalBins; ++idx)
        {
            FlatBinEntry &b(bins[idx]);
            const uint8_t avail((b.m_energy < m_transProfilePeakThreshold) ? 0u : 1u);
            b.m_isAvailable = avail;
            b.m_potentialPeak = avail;
            if (0u == b.m_inTouched)
            {
                b.m_inTouched = 1u;
                showerProfile.m_touchedBins.push_back(static_cast<uint16_t>(idx));
            }
            if (0u != avail)
                showerProfile.m_activeBins.push_back(static_cast<uint16_t>(idx));
        }
        return;
    }

    const uint16_t *const active(showerProfile.m_activeBins.data());
    for (size_t i = 0, iEnd = showerProfile.m_activeBins.size(); i < iEnd; ++i)
    {
        FlatBinEntry &b(bins[active[i]]);
        const uint8_t avail((b.m_energy < m_transProfilePeakThreshold) ? 0u : 1u);
        b.m_isAvailable = avail;
        b.m_potentialPeak = avail;
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::FindRawPeaksInTwoDShowerProfile(FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const
{
    const int nBins(showerProfile.m_nBins);
    FlatBinEntry *const bins(showerProfile.m_bins.data());
    const uint16_t *const active(showerProfile.m_activeBins.data());
    for (size_t i = 0, iEnd = showerProfile.m_activeBins.size(); i < iEnd; ++i)
    {
        const uint16_t flatIdx(active[i]);
        const FlatBinEntry &entry(bins[flatIdx]);
        if ((0u == entry.m_isAvailable) || (0u == entry.m_potentialPeak))
            continue;

        const int uBin(static_cast<int>(flatIdx) / nBins);
        const int vBin(static_cast<int>(flatIdx) - uBin * nBins);
        if (this->IsPeak(showerProfile, uBin, vBin))
            showerPeakObjectVector.emplace_back(bins[flatIdx].m_energy, uBin, vBin);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::AssociateUnavailableBinsToPeaks(const FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const
{
    if (showerPeakObjectVector.empty())
        return;

    for (int uBin = 0; uBin < m_transProfileNBins; ++uBin)
    {
        for (int vBin = 0; vBin < m_transProfileNBins; ++vBin)
        {
            if (0u != showerProfile.At(uBin, vBin).m_isAvailable)
                continue;

            ShowerPeakObject *bestShowerPeakObject = NULL;
            this->CalculateBestPeakUsingMetric(showerPeakObjectVector, uBin, vBin, bestShowerPeakObject);
            if (bestShowerPeakObject)
            {
                bestShowerPeakObject->m_associatedBins.push_back(std::make_pair(uBin, vBin));
            }
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::AssociateBinsToPeaks(const FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const
{
    if (showerPeakObjectVector.empty())
        return;

    const int nBins(showerProfile.m_nBins);
    const FlatBinEntry *const bins(showerProfile.m_bins.data());
    const uint16_t *const active(showerProfile.m_activeBins.data());
    for (size_t i = 0, iEnd = showerProfile.m_activeBins.size(); i < iEnd; ++i)
    {
        const uint16_t flatIdx(active[i]);
        if (0u == bins[flatIdx].m_isAvailable)
            continue;

        const int uBin(static_cast<int>(flatIdx) / nBins);
        const int vBin(static_cast<int>(flatIdx) - uBin * nBins);
        ShowerPeakObject *bestShowerPeakObject = NULL;
        this->CalculateBestPeakUsingMetric(showerPeakObjectVector, uBin, vBin, bestShowerPeakObject);
        if (bestShowerPeakObject)
        {
            bestShowerPeakObject->m_associatedBins.push_back(std::make_pair(uBin, vBin));
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::AssociateBinsToPeaks(const TwoDBinVector &twoDBinVector, ShowerPeakObjectVector &showerPeakObjectVector) const
{
    if (twoDBinVector.empty() || showerPeakObjectVector.empty())
        return;

    for (TwoDBinVector::const_iterator iter = twoDBinVector.begin(), iterEnd = twoDBinVector.end(); iter != iterEnd; ++iter)
    {
        const TwoDBin twoDBin(*iter);
        ShowerPeakObject *bestShowerPeakObject = NULL;
        this->CalculateBestPeakUsingMetric(showerPeakObjectVector, twoDBin.first, twoDBin.second, bestShowerPeakObject);
        if (bestShowerPeakObject)
        {
            bestShowerPeakObject->m_associatedBins.push_back(twoDBin);
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::ApplyQualityCutPeakNBin(ShowerPeakObjectVector &showerPeakObjectVector, TwoDBinVector &twoDBinVector) const
{
    for (ShowerPeakObjectVector::iterator iter = showerPeakObjectVector.begin(), iterEnd = showerPeakObjectVector.end(); iter != iterEnd; ++iter)
    {
        ShowerPeakObject &showerPeakObject(*iter);
        if (!this->PassQualityCutPeakNBin(showerPeakObject))
        {
            twoDBinVector.insert(twoDBinVector.end(), showerPeakObject.m_associatedBins.begin(), showerPeakObject.m_associatedBins.end());
            showerPeakObject.m_isAvailable = false;
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool LCShowerProfilePlugin::PassQualityCutPeakNBin(const ShowerPeakObject &showerPeakObject) const
{
    return (showerPeakObject.m_associatedBins.size() > m_transProfileMinNBinsCut);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::MarkPeaksCloseToTracks(const TwoDBinVector &trackProjectionVector, ShowerPeakObjectVector &showerPeakObjectVector) const
{
    const float minTrackToPeakCut2(m_transProfileMinTrackToPeakCut * m_transProfileMinTrackToPeakCut);
    for (ShowerPeakObjectVector::iterator iter = showerPeakObjectVector.begin(), iterEnd = showerPeakObjectVector.end(); iter != iterEnd; ++iter)
    {
        ShowerPeakObject &showerPeakObject(*iter);
        if (!showerPeakObject.m_isAvailable)
            continue;

        for (TwoDBinVector::const_iterator tIter = trackProjectionVector.begin(), tIterEnd = trackProjectionVector.end(); tIter != tIterEnd; ++tIter)
        {
            const TwoDBin &trackTwoDBin(*tIter);
            const int uBinDistance(showerPeakObject.GetPeakUBin() - trackTwoDBin.first);
            const int vBinDistance(showerPeakObject.GetPeakVBin() - trackTwoDBin.second);
            const int distance2(uBinDistance * uBinDistance + vBinDistance * vBinDistance);
            if (static_cast<float>(distance2) < minTrackToPeakCut2)
            {
                showerPeakObject.m_isPhotonCandidate = false;
                break;
            }
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::MatchPeaksInTwoSlices(const ShowerPeakObjectVector &showerPeakObjectVectorFirst, ShowerPeakObjectVector &showerPeakObjectVectorNext) const
{
    const float minDisTrackMatch2(m_transProfileMinDisTrackMatch * m_transProfileMinDisTrackMatch);
    for (ShowerPeakObjectVector::iterator iter = showerPeakObjectVectorNext.begin(), iterEnd = showerPeakObjectVectorNext.end(); iter != iterEnd; ++iter)
    {
        ShowerPeakObject &showerPeakObjectNext(*iter);
        if (!showerPeakObjectNext.m_isAvailable || !showerPeakObjectNext.m_isPhotonCandidate)
            continue;

        showerPeakObjectNext.m_isPhotonCandidate = false;
        for (ShowerPeakObjectVector::const_iterator jIter = showerPeakObjectVectorFirst.begin(), jIterEnd = showerPeakObjectVectorFirst.end(); jIter != jIterEnd; ++jIter)
        {
            const ShowerPeakObject &showerPeakObjectFirst(*jIter);
            if (!showerPeakObjectFirst.m_isAvailable || !showerPeakObjectFirst.m_isPhotonCandidate)
                continue;

            const int uBinDistance(showerPeakObjectFirst.GetPeakUBin() - showerPeakObjectNext.GetPeakUBin());
            const int vBinDistance(showerPeakObjectFirst.GetPeakVBin() - showerPeakObjectNext.GetPeakVBin());
            const int distance2(uBinDistance * uBinDistance + vBinDistance * vBinDistance);
            if ((distance2 < minDisTrackMatch2) &&
                ((showerPeakObjectNext.GetPeakEnergy() > showerPeakObjectFirst.GetPeakEnergy()) ||
                 (showerPeakObjectNext.GetPeakEnergy() == showerPeakObjectFirst.GetPeakEnergy())))
            {
                showerPeakObjectNext.m_isPhotonCandidate = true;
                break;
            }
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::ProcessShowerProfile(FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const
{
    this->MaskLowHeightRegions(showerProfile);
    this->FindRawPeaksInTwoDShowerProfile(showerProfile, showerPeakObjectVector);
    this->AssociateBinsToPeaks(showerProfile, showerPeakObjectVector);
    m_discardedBins.clear();
    this->ApplyQualityCutPeakNBin(showerPeakObjectVector, m_discardedBins);
    this->AssociateBinsToPeaks(m_discardedBins, showerPeakObjectVector);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::FindHitPositionProjection(const CartesianVector &hitPosition, const CartesianVector &innerLayerCentroid, const CartesianVector &uAxis,
    const CartesianVector &vAxis, const int nOffsetBins, const float cellLengthScale, int &uBin, int &vBin) const
{
    if (cellLengthScale < std::numeric_limits<float>::epsilon())
        throw StatusCodeException(STATUS_CODE_FAILURE);

    const CartesianVector hitCoordinates((hitPosition - innerLayerCentroid) * (1.f / cellLengthScale));
    const float uValue(hitCoordinates.GetDotProduct(uAxis));
    const float vValue(hitCoordinates.GetDotProduct(vAxis));
    uBin = static_cast<int>(uValue + 0.5f + nOffsetBins);
    vBin = static_cast<int>(vValue + 0.5f + nOffsetBins);
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::FindBoundaryBins(const int uBin, const int vBin, const int uEdgeLow, const int uEdgeHigh, const int vEdgeLow, const int vEdgeHigh,
    int &uEdgeBin, int &vEdgeBin) const
{
    const int uCentralBin((uEdgeLow + uEdgeHigh) / 2);
    const int vCentralBin((vEdgeLow + vEdgeHigh) / 2);
    const int uDisToCentral(uBin - uCentralBin);
    const int vDisToCentral(vBin - vCentralBin);
    const float theta(std::atan2(static_cast<float>(vDisToCentral), static_cast<float>(uDisToCentral)));
    const float quarterPi(std::atan2(1.f, 1.f));
    if (theta >= -quarterPi && theta < quarterPi)
    {
        uEdgeBin = uEdgeHigh;
        vEdgeBin = std::max(std::min(vCentralBin + static_cast<int>((uEdgeHigh - uCentralBin) * std::tan(theta)), vEdgeLow), vEdgeHigh);
    }
    else if (theta >= quarterPi && theta < 3 * quarterPi)
    {
        vEdgeBin = vEdgeHigh;
        uEdgeBin = std::max(std::min(uCentralBin + static_cast<int>((vEdgeHigh - vCentralBin) / std::tan(theta)), uEdgeLow), uEdgeHigh);
    }
    else if (theta >= 3 * quarterPi && theta < 3 * -quarterPi)
    {
        uEdgeBin = uEdgeLow;
        vEdgeBin = std::max(std::min(vCentralBin + static_cast<int>((uCentralBin - uEdgeLow) * std::tan(theta)), vEdgeLow), vEdgeHigh);
    }
    else if (theta >= 3 * -quarterPi && theta < -quarterPi)
    {
        vEdgeBin = vEdgeLow;
        uEdgeBin = std::max(std::min(uCentralBin + static_cast<int>((vCentralBin - vEdgeLow) / std::tan(theta)), uEdgeLow), uEdgeHigh);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::ConvertBinsToShowerLists(const FlatShowerProfile &showerProfile, const ShowerPeakObjectVector &showerPeakObjectVector,
    ShowerPeakList &showerPeakListPhoton, ShowerPeakList &showerPeakListNonPhoton, const bool inclusiveMode) const
{
    const ArenaHitNode *const arena(showerProfile.m_hitArena.data());

    for (ShowerPeakObjectVector::const_iterator iter = showerPeakObjectVector.begin(), iterEnd = showerPeakObjectVector.end(); iter != iterEnd; ++iter)
    {
        const ShowerPeakObject &showerPeakObject(*iter);
        if (!showerPeakObject.m_isAvailable)
            continue;

        float peakTotalEnergy(0.f), uBar(0.f), vBar(0.f), uuBar(0.f), vvBar(0.f);
        CaloHitList caloHitList;
        for (TwoDBinVector::const_iterator bIter = showerPeakObject.m_associatedBins.begin(), bIterEnd = showerPeakObject.m_associatedBins.end(); bIter != bIterEnd; ++bIter)
        {
            const TwoDBin &twoDBin(*bIter);
            const FlatBinEntry &entry(showerProfile.At(twoDBin.first, twoDBin.second));
            const float energy(entry.m_energy);
            peakTotalEnergy += energy;
            const float uBinDifference(twoDBin.first - showerPeakObject.GetPeakUBin());
            const float vBinDifference(twoDBin.second - showerPeakObject.GetPeakVBin());
            uBar += uBinDifference * energy;
            vBar += vBinDifference * energy;
            uuBar += uBinDifference * uBinDifference * energy;
            vvBar += vBinDifference * vBinDifference * energy;

            for (int32_t nodeIdx = entry.m_headIdx; nodeIdx >= 0; nodeIdx = arena[nodeIdx].next)
                caloHitList.push_back(arena[nodeIdx].pCaloHit);

            if (inclusiveMode)
            {
                for (int32_t nodeIdx = entry.m_unusedHeadIdx; nodeIdx >= 0; nodeIdx = arena[nodeIdx].next)
                    caloHitList.push_back(arena[nodeIdx].pCaloHit);
            }
        }

        if (peakTotalEnergy < std::numeric_limits<float>::epsilon())
            throw StatusCodeException(STATUS_CODE_FAILURE);

        uBar /= peakTotalEnergy;
        vBar /= peakTotalEnergy;
        uuBar /= peakTotalEnergy;
        vvBar /= peakTotalEnergy;
        const float meanSquareDeviation(uuBar + vvBar - uBar * uBar - vBar * vBar);
        const float peakRms((meanSquareDeviation > 0.f) ? std::sqrt(meanSquareDeviation) : std::numeric_limits<float>::max());

        const float meanSquareDeviationU(uuBar - uBar * uBar);
        const float peakRmsU((meanSquareDeviationU > 0.f) ? std::sqrt(meanSquareDeviationU) : std::numeric_limits<float>::max());
        const float meanSquareDeviationV(vvBar - vBar * vBar);
        const float peakRmsV((meanSquareDeviationV > 0.f) ? std::sqrt(meanSquareDeviationV) : std::numeric_limits<float>::max());
        const float rmsRatio(peakRmsU > peakRmsV ? peakRmsU / peakRmsV : peakRmsV / peakRmsU);

        if (showerPeakObject.m_isPhotonCandidate)
        {
            showerPeakListPhoton.push_back(ShowerPeak(peakTotalEnergy, peakRms, rmsRatio, caloHitList));
        }
        else
        {
            showerPeakListNonPhoton.push_back(ShowerPeak(peakTotalEnergy, peakRms, rmsRatio, caloHitList));
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool LCShowerProfilePlugin::IsPeak(FlatShowerProfile &showerProfile, const int uBin, const int vBin) const
{
    return ((uBin <= 1 || uBin >= m_transProfileNBins - 2 || vBin <= 1 || vBin >= m_transProfileNBins - 2) ?
        this->Check8NeighbourFull(showerProfile, uBin, vBin) :
        this->Check8NeighbourFast(showerProfile, uBin, vBin));
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool LCShowerProfilePlugin::Check8NeighbourFull(FlatShowerProfile &showerProfile, const int uBin, const int vBin) const
{
    FlatBinEntry &center(showerProfile.At(uBin, vBin));
    const float centerEnergy(center.m_energy);

    for (int uBinStart = uBin - 1, uBinEnd = uBin + 1; uBinStart <= uBinEnd; ++uBinStart)
    {
        if ((uBinStart < 0) || (uBinStart > m_transProfileNBins - 1))
            continue;

        for (int vBinStart = vBin - 1, vBinEnd = vBin + 1; vBinStart <= vBinEnd; ++vBinStart)
        {
            if ((uBinStart == uBin) && (vBinStart == vBin))
                continue;
            if ((vBinStart < 0) || (vBinStart > m_transProfileNBins - 1))
                continue;

            FlatBinEntry &nb(showerProfile.At(uBinStart, vBinStart));
            if (0u == nb.m_isAvailable)
                continue;

            if (nb.m_energy > centerEnergy)
            {
                center.m_potentialPeak = 0u;
                return false;
            }
            else
            {
                nb.m_potentialPeak = 0u;
            }
        }
    }
    return true;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool LCShowerProfilePlugin::Check8NeighbourFast(FlatShowerProfile &showerProfile, const int uBin, const int vBin) const
{
    FlatBinEntry &center(showerProfile.At(uBin, vBin));
    const float centerEnergy(center.m_energy);

    for (int uBinStart = uBin - 1, uBinEnd = uBin + 1; uBinStart <= uBinEnd; ++uBinStart)
    {
        for (int vBinStart = vBin - 1, vBinEnd = vBin + 1; vBinStart <= vBinEnd; ++vBinStart)
        {
            if ((uBinStart == uBin) && (vBinStart == vBin))
                continue;

            FlatBinEntry &nb(showerProfile.At(uBinStart, vBinStart));
            if (0u == nb.m_isAvailable)
                continue;

            if (nb.m_energy > centerEnergy)
            {
                center.m_potentialPeak = 0u;
                return false;
            }
            else
            {
                nb.m_potentialPeak = 0u;
            }
        }
    }
    return true;
}

//------------------------------------------------------------------------------------------------------------------------------------------

float LCShowerProfilePlugin::CalculatePeakFindingMetric(const float distance, const float energy, const float sqrtEnergy) const
{
    if (energy < std::numeric_limits<float>::epsilon())
        throw StatusCodeException(STATUS_CODE_FAILURE);
    switch (m_transProfilePeakFindingMetric)
    {
        case 0:
            return distance / sqrtEnergy;
        case 1:
            return distance;
        case 2:
            return distance / energy;
        case 3:
            return distance / energy / energy;
        default:
            std::cout << "LCShowerProfilePlugin::CalculatePeakFindingMetric invalid parameter for m_transProfilePeakFindingMetric: " << m_transProfilePeakFindingMetric << std::endl;
            throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

void LCShowerProfilePlugin::CalculateBestPeakUsingMetric(ShowerPeakObjectVector &showerPeakObjectVector, const int uBin, const int vBin,
    ShowerPeakObject *&bestShowerPeakObject) const
{
    float minMetric(std::numeric_limits<float>::max());
    ShowerPeakObject *const peaks(showerPeakObjectVector.data());
    const size_t nPeaks(showerPeakObjectVector.size());

    for (size_t i = 0; i < nPeaks; ++i)
    {
        ShowerPeakObject *const showerPeakObject(&peaks[i]);
        if (!showerPeakObject->m_isAvailable)
            continue;

        const int du(uBin - showerPeakObject->GetPeakUBin());
        const int dv(vBin - showerPeakObject->GetPeakVBin());
        if ((0 == du) && (0 == dv))
        {
            bestShowerPeakObject = NULL;
            return;
        }

        const int distance2(du * du + dv * dv);
        const float dist((distance2 <= 3200) ? m_sqrtDist2Table[distance2] : std::sqrt(static_cast<float>(distance2)));
        const float metric(this->CalculatePeakFindingMetric(dist, showerPeakObject->GetPeakEnergy(), showerPeakObject->GetSqrtPeakEnergy()));
        if (metric < minMetric)
        {
            minMetric = metric;
            bestShowerPeakObject = showerPeakObject;
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool LCShowerProfilePlugin::HasPhotonCandidate(const ShowerPeakObjectVector &showerPeakObjectVector) const
{
    for (ShowerPeakObjectVector::const_iterator iter = showerPeakObjectVector.begin(), iterEnd = showerPeakObjectVector.end(); iter != iterEnd; ++iter)
    {
        const ShowerPeakObject &showerPeakObject(*iter);
        if (showerPeakObject.m_isAvailable && showerPeakObject.m_isPhotonCandidate)
        {
            return true;
        }
    }
    return false;
}

//------------------------------------------------------------------------------------------------------------------------------------------

bool LCShowerProfilePlugin::SortShowerPeakListByEnergy(const ShowerPeak &lhs, const ShowerPeak &rhs)
{
    return (lhs.GetPeakEnergy() > rhs.GetPeakEnergy());
}

//------------------------------------------------------------------------------------------------------------------------------------------

StatusCode LCShowerProfilePlugin::ReadSettings(const TiXmlHandle xmlHandle)
{
    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShowerStartMipFraction", m_showerStartMipFraction));

    PANDORA_RETURN_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "ShowerStartNonMipLayers", m_showerStartNonMipLayers));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LongProfileBinWidth", m_longProfileBinWidth));

    if (m_longProfileBinWidth < std::numeric_limits<float>::epsilon())
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LongProfileNBins", m_longProfileNBins));

    if (0 == m_longProfileNBins)
        throw StatusCodeException(STATUS_CODE_INVALID_PARAMETER);

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LongProfileMinCosAngle", m_longProfileMinCosAngle));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LongProfileCriticalEnergy", m_longProfileCriticalEnergy));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LongProfileParameter0", m_longProfileParameter0));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LongProfileParameter1", m_longProfileParameter1));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "LongProfileMaxDifference", m_longProfileMaxDifference));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileNBins", m_transProfileNBins));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfilePeakThreshold", m_transProfilePeakThreshold));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfilePeakFindingMetric", m_transProfilePeakFindingMetric));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileMinNBinsCut", m_transProfileMinNBinsCut));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileTrackNearbyNSlices", m_transProfileTrackNearbyNSlices));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileMinTrackToPeakCut", m_transProfileMinTrackToPeakCut));

    PANDORA_THROW_RESULT_IF_AND_IF(STATUS_CODE_SUCCESS, STATUS_CODE_NOT_FOUND, !=, XmlHelper::ReadValue(xmlHandle,
        "TransProfileMinDisTrackMatch", m_transProfileMinDisTrackMatch));

    this->InitLongProfileTables();

    return STATUS_CODE_SUCCESS;
}

} // namespace lc_content
