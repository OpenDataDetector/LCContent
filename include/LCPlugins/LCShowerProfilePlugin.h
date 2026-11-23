/**
 *  @file   LCContent/include/LCPlugins/LCShowerProfilePlugin.h
 * 
 *  @brief  Header file for the lc shower profile plugin class.
 * 
 *  $Log: $
 */
#ifndef LC_SHOWER_PROFILE_PLUGIN_H
#define LC_SHOWER_PROFILE_PLUGIN_H 1

#include "Plugins/ShowerProfilePlugin.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace lc_content
{
/**
 *  @brief  LCShowerProfilePlugin class
 */
class LCShowerProfilePlugin : public pandora::ShowerProfilePlugin
{
public:
    /**
     *  @brief  Default constructor
     */
    LCShowerProfilePlugin();

    void CalculateShowerStartLayer(const pandora::Cluster *const pCluster, unsigned int &showerStartLayer) const;
    void CalculateLongitudinalProfile(const pandora::Cluster *const pCluster, float &profileStart, float &profileDiscrepancy) const;
    void CalculateLongitudinalProfileFromHits(const pandora::CaloHitList &caloHitList, float &profileStart, float &profileDiscrepancy) const;
    void CalculateTransverseProfile(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer, ShowerPeakList &showerPeakList) const;
    void CalculateTransverseProfile(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer, ShowerPeakList &showerPeakList,
        const bool inclusiveMode) const;
    void CalculateTrackBasedTransverseProfile(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer, const pandora::Track *const pMinTrack,
        const pandora::TrackVector &trackVector, ShowerPeakList &showerPeakListPhoton, ShowerPeakList &showerPeakListNonPhoton) const;

private:
    struct ArenaHitNode
    {
        const pandora::CaloHit *pCaloHit;
        int32_t                 next;
    };

    struct FlatBinEntry
    {
        float       m_energy;
        int32_t     m_headIdx;
        int32_t     m_tailIdx;
        int32_t     m_unusedHeadIdx;
        int32_t     m_unusedTailIdx;
        uint8_t     m_isAvailable;
        uint8_t     m_potentialPeak;
        uint8_t     m_inTouched;
        uint8_t     m_inActive;
    };

    struct FlatShowerProfile
    {
        int                         m_nBins;
        std::vector<FlatBinEntry>   m_bins;
        std::vector<ArenaHitNode>   m_hitArena;
        std::vector<uint16_t>       m_touchedBins;
        std::vector<uint16_t>       m_activeBins;

        FlatShowerProfile();

        void Reset(const int nBins, const size_t reserveHits);
        FlatBinEntry &At(const int uBin, const int vBin);
        const FlatBinEntry &At(const int uBin, const int vBin) const;
        void AppendUsedHit(const int uBin, const int vBin, const pandora::CaloHit *const pCaloHit);
        void AppendUnusedHit(const int uBin, const int vBin, const pandora::CaloHit *const pCaloHit);
        void FinalizeActiveBins();
        void Swap(FlatShowerProfile &other);
    };

    struct LayerLongAccum
    {
        float           energy;
        float           radLenSum;
        unsigned int    nHits;
        uint8_t         hasNonFine;
    };

    typedef std::pair<int, int> TwoDBin;                    ///< The two dimensional bin typedef
    typedef std::vector<TwoDBin> TwoDBinVector;             ///< The two dimensional bin vector typedef

    /**
     *  @brief  ShowerPeakObject class
     */
    class ShowerPeakObject
    {
    public:
        /**
         *  @brief  Default constructor
         */
        ShowerPeakObject(const float energy, const int uBin, const int vBin);

        float GetPeakEnergy() const;
        float GetSqrtPeakEnergy() const;
        int GetPeakUBin() const;
        int GetPeakVBin() const;

        TwoDBinVector               m_associatedBins;       ///< The bins associated to this peak
        bool                        m_isAvailable;          ///< Whether this is avaiable
        bool                        m_isPhotonCandidate;    ///< Whether this is photon candidate

    private:
        float                       m_energy;               ///< The energy associated with the shower profile entry
        float                       m_sqrtEnergy;           ///< Precomputed sqrt(m_energy)
        int                         m_uBin;                 ///< The u bin of the peak
        int                         m_vBin;                 ///< The v bin of the peak
    };

    typedef std::vector<ShowerPeakObject> ShowerPeakObjectVector;   ///< The shower peak object vector

    void InitLongProfileTables();
    bool IsFineGranularity(const pandora::HitType hitType) const;

    void CalculateTracklessTransverseShowers(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer,
        const bool inclusiveMode, FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const;

    void CalculateTrackNearbyTransverseShowers(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer,
        const pandora::Track *const pMinTrack, const pandora::TrackVector &trackVector, FlatShowerProfile &showerProfile,
        ShowerPeakObjectVector &showerPeakObjectVector, TwoDBinVector &trackProjectionVector) const;

    void InitialiseTransverseProfile(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer,
        const bool inclusiveMode, FlatShowerProfile &showerProfile) const;

    void InitialiseTransverseProfileWithTracks(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer,
        const pandora::Track *const pMinTrack, const pandora::TrackVector &trackVector, FlatShowerProfile &showerProfile,
        TwoDBinVector &trackProjectionVector) const;

    void CalculateProjectionAxes(const pandora::Cluster *const pCluster, pandora::CartesianVector &innerLayerCentroid,
        pandora::CartesianVector &uAxis, pandora::CartesianVector &vAxis, const pandora::Track *const pMinTrack = NULL) const;

    void InitialiseTwoDShowerProfile(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer,
        const pandora::CartesianVector &innerLayerCentroid, const pandora::CartesianVector &uAxis,
        const pandora::CartesianVector &vAxis, const bool inclusiveMode, FlatShowerProfile &showerProfile) const;

    void FindTracksProjection(const pandora::Cluster *const pCluster, const pandora::TrackVector &trackVector,
        const pandora::CartesianVector &innerLayerCentroid, const pandora::CartesianVector &uAxis,
        const pandora::CartesianVector &vAxis, TwoDBinVector &trackProjectionVector) const;

    float GetCellLengthScale(const pandora::Cluster *const pCluster) const;

    void MaskLowHeightRegions(FlatShowerProfile &showerProfile) const;
    void FindRawPeaksInTwoDShowerProfile(FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const;
    void AssociateUnavailableBinsToPeaks(const FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const;
    void AssociateBinsToPeaks(const FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const;
    void AssociateBinsToPeaks(const TwoDBinVector &twoDBinVector, ShowerPeakObjectVector &showerPeakObjectVector) const;
    void ApplyQualityCutPeakNBin(ShowerPeakObjectVector &showerPeakObjectVector, TwoDBinVector &twoDBinVector) const;
    bool PassQualityCutPeakNBin(const ShowerPeakObject &showerPeakObject) const;
    void MarkPeaksCloseToTracks(const TwoDBinVector &trackProjectionVector, ShowerPeakObjectVector &showerPeakObjectVector) const;
    void MatchPeaksInTwoSlices(const ShowerPeakObjectVector &showerPeakObjectVectorFirst, ShowerPeakObjectVector &showerPeakObjectVectorNext) const;
    void ProcessShowerProfile(FlatShowerProfile &showerProfile, ShowerPeakObjectVector &showerPeakObjectVector) const;

    void ConvertBinsToShowerLists(const FlatShowerProfile &showerProfile, const ShowerPeakObjectVector &showerPeakObjectVector,
        ShowerPeakList &showerPeakListPhoton, ShowerPeakList &showerPeakListNonPhoton, const bool inclusiveMode) const;

    void FindHitPositionProjection(const pandora::CartesianVector &hitPosition, const pandora::CartesianVector &innerLayerCentroid,
        const pandora::CartesianVector &uAxis, const pandora::CartesianVector &vAxis, const int nOffsetBins,
        const float cellLengthScale, int &uBin, int &vBin) const;

    void FindBoundaryBins(const int uBin, const int vBin, const int uEdgeLow, const int uEdgeHigh, const int vEdgeLow,
        const int vEdgeHigh, int &uEdgeBin, int &vEdgeBin) const;

    bool IsPeak(FlatShowerProfile &showerProfile, const int uBin, const int vBin) const;
    bool Check8NeighbourFull(FlatShowerProfile &showerProfile, const int uBin, const int vBin) const;
    bool Check8NeighbourFast(FlatShowerProfile &showerProfile, const int uBin, const int vBin) const;

    float CalculatePeakFindingMetric(const float distance, const float energy, const float sqrtEnergy) const;
    void CalculateBestPeakUsingMetric(ShowerPeakObjectVector &showerPeakObjectVector, const int uBin, const int vBin,
        ShowerPeakObject *&bestShowerPeakObject) const;
    bool HasPhotonCandidate(const ShowerPeakObjectVector &showerPeakObjectVector) const;
    static bool SortShowerPeakListByEnergy(const ShowerPeak &lhs, const ShowerPeak &rhs);

    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    float                                   m_sqrtDist2Table[3201];
    std::vector<float>                      m_longHalfT;
    std::vector<double>                     m_longExpTerm;

    mutable signed char                     m_isFineGranularity[16];
    mutable pandora::FloatVector            m_longProfile;
    mutable pandora::FloatVector            m_expectedProfile;
    mutable FlatShowerProfile               m_profileFirst;
    mutable FlatShowerProfile               m_profileNext;
    mutable ShowerPeakObjectVector          m_peaksFirst;
    mutable ShowerPeakObjectVector          m_peaksNext;
    mutable TwoDBinVector                   m_discardedBins;
    mutable TwoDBinVector                   m_trackProjections;
    mutable const pandora::Track           *m_cachedTkFirst;
    mutable const pandora::Track           *m_cachedTkLast;
    mutable size_t                          m_cachedTkVecSize;
    mutable pandora::CartesianVector        m_cachedTkFirstPos;
    mutable pandora::CartesianVector        m_cachedTkLastPos;
    mutable std::vector<pandora::CartesianVector> m_cachedTkPositions;
    mutable std::vector<LayerLongAccum>     m_layerLongScratch;
    mutable pandora::ClusterFitPointList    m_fitPointsScratch;

    float        m_showerStartMipFraction;                  ///< Max layer mip-fraction to declare layer as shower-like
    unsigned int m_showerStartNonMipLayers;                 ///< Number of successive shower-like layers to identify shower start

    float        m_longProfileBinWidth;                     ///< Bin width used to construct longitudinal profile, units radiation lengths
    unsigned int m_longProfileNBins;                        ///< Number of bins used to construct longitudinal profile
    float        m_longProfileMinCosAngle;                  ///< Min angular correction used to adjust radiation length measures
    float        m_longProfileCriticalEnergy;               ///< Critical energy, used to calculate argument for gamma function
    float        m_longProfileParameter0;                   ///< Parameter0, used to calculate argument for gamma function
    float        m_longProfileParameter1;                   ///< Parameter1, used to calculate argument for gamma function
    float        m_longProfileMaxDifference;                ///< Max difference between current and best longitudinal profile comparisons

    int          m_transProfileNBins;                       ///< Number of bins used to construct transverse profile
    float        m_transProfilePeakThreshold;               ///< Minimum energy for a bin to consider
    unsigned int m_transProfilePeakFindingMetric;           ///< The metric for peak association
    unsigned int m_transProfileMinNBinsCut;                 ///< The minimum number for bins of a substantial peak
    unsigned int m_transProfileTrackNearbyNSlices;          ///< The number of slices to analyse the EM shower
    float        m_transProfileMinTrackToPeakCut;           ///< The minimum 2D distance of a track to the peak postion
    float        m_transProfileMinDisTrackMatch ;           ///< The maximum allowed shift of 2D distance of the peak position through the slices
};

//------------------------------------------------------------------------------------------------------------------------------------------

inline void LCShowerProfilePlugin::CalculateTransverseProfile(const pandora::Cluster *const pCluster, const unsigned int maxPseudoLayer, ShowerPeakList &showerPeakList) const
{
    return CalculateTransverseProfile(pCluster, maxPseudoLayer, showerPeakList, false);
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline LCShowerProfilePlugin::FlatShowerProfile::FlatShowerProfile() :
    m_nBins(0)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline LCShowerProfilePlugin::FlatBinEntry &LCShowerProfilePlugin::FlatShowerProfile::At(const int uBin, const int vBin)
{
    return m_bins[static_cast<size_t>(uBin) * static_cast<size_t>(m_nBins) + static_cast<size_t>(vBin)];
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline const LCShowerProfilePlugin::FlatBinEntry &LCShowerProfilePlugin::FlatShowerProfile::At(const int uBin, const int vBin) const
{
    return m_bins[static_cast<size_t>(uBin) * static_cast<size_t>(m_nBins) + static_cast<size_t>(vBin)];
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline LCShowerProfilePlugin::ShowerPeakObject::ShowerPeakObject(const float energy, const int uBin, const int vBin) :
    m_isAvailable(true),
    m_isPhotonCandidate(true),
    m_energy(energy),
    m_sqrtEnergy((energy > 0.f) ? std::sqrt(energy) : 0.f),
    m_uBin(uBin),
    m_vBin(vBin)
{
    m_associatedBins.push_back(std::make_pair(uBin, vBin));
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline float LCShowerProfilePlugin::ShowerPeakObject::GetPeakEnergy() const
{
    return m_energy;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline float LCShowerProfilePlugin::ShowerPeakObject::GetSqrtPeakEnergy() const
{
    return m_sqrtEnergy;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline int LCShowerProfilePlugin::ShowerPeakObject::GetPeakUBin() const
{
    return m_uBin;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline int LCShowerProfilePlugin::ShowerPeakObject::GetPeakVBin() const
{
    return m_vBin;
}

} // namespace lc_content

#endif // #ifndef LC_SHOWER_PROFILE_PLUGIN_H
