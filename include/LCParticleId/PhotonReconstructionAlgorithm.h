/**
 *  @file   LCContent/include/LCParticleId/PhotonReconstructionAlgorithm.h
 * 
 *  @brief  Header file for the photon reconstruction algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_PHOTON_RECONSTRUCTION_ALGORITHM_H
#define LC_PHOTON_RECONSTRUCTION_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include "LCUtility/KDTreeLinkerAlgoT.h"

#include <cstdint>
#include <vector>

namespace pandora { class TiXmlDocument; }

namespace lc_content
{

/**
 *  @brief  PhotonReconstructionAlgorithm class
 */
class PhotonReconstructionAlgorithm : public pandora::Algorithm
{
public:
    /**
     *  @brief Default constructor
     */
    PhotonReconstructionAlgorithm();

    /**
     *  @param  Destructor
     */
    ~PhotonReconstructionAlgorithm();

private:
    /**
     *  @brief  pdf variables
     */
    enum PDFVar
    {
        PEAKRMS = 0,
        RMSXYRATIO = 1,
        LONGPROFILESTART = 2,
        LONGPROFILEDISCREPANCY = 3,
        PEAKENERGYFRACTION = 4,
        MINDISTANCETOTRACK = 5
    };

    /**
     *  @brief  likelihood pdf obejct class
     */
    class LikelihoodPDFObject
    {
    public:
        LikelihoodPDFObject(const std::string &pdfVarName);

        std::string             m_pdfVarName;           /// pdf variable name
        int                     m_nBins;                /// number of bins
        float                   m_lowValue;             /// The min value
        float                   m_highValue;            /// The max value
        pandora::Histogram    **m_pSignalPDF;           /// The signal pdf
        pandora::Histogram    **m_pBackgroundPDF;       /// The background pdf
    };

    struct PrecomputedTrack
    {
        const pandora::Track           *pTrack;
        pandora::CartesianVector        trackPosition;
        pandora::CartesianVector        trackDirection;
        float                           energyAtDca;
    };

    typedef KDTreeLinkerAlgo<uint32_t, 3>           TrackIndexKDTree3D;
    typedef KDTreeNodeInfoT<uint32_t, 3>            TrackIndexKDNode3D;
    typedef std::map<PDFVar, LikelihoodPDFObject>   PDFVarLikelihoodPDFMap;   /// The pdf variable to pdf object map
    typedef std::map<PDFVar, float>                 PDFVarFloatMap;           /// The pdf variable to float object map

    pandora::StatusCode Run();

    bool IsFineGranularity(const pandora::HitType hitType) const;

    pandora::StatusCode InitialiseInputClusterListName(std::string &inputClusterListName) const;
    pandora::StatusCode CreateClustersOfInterest(pandora::ClusterVector &clusterVector) const;
    pandora::StatusCode GetTrackVectors(pandora::TrackVector &trackVector) const;
    bool PassClusterQualityPreCut(const pandora::Cluster *const pCluster) const;

    pandora::StatusCode GetTracklessClusterShowerList(const pandora::Cluster *const pCluster, pandora::ShowerProfilePlugin::ShowerPeakList &showersPhoton) const;
    pandora::StatusCode GetTrackClusterShowerList(const pandora::Cluster *const pCluster, const pandora::Track *const pMinTrack, const pandora::TrackVector &trackVector,
        pandora::ShowerProfilePlugin::ShowerPeakList &showersPhoton, pandora::ShowerProfilePlugin::ShowerPeakList &showersCharged) const;

    pandora::StatusCode CreatePhotons(const pandora::Cluster *const pCluster, const pandora::ShowerProfilePlugin::ShowerPeakList &showersPhoton, const bool isFromTrack) const;
    pandora::StatusCode InitialiseFragmentation(const pandora::Cluster *const pCluster, std::string &originalClusterListName, std::string &peakClusterListName) const;
    pandora::StatusCode EndFragmentation(const bool usedCluster, const std::string &originalClusterListName, const std::string &peakClusterListName) const;

    pandora::StatusCode CreateClustersAndSetPhotonID(const pandora::ShowerProfilePlugin::ShowerPeakList &showersPhoton,
        const std::vector<uint8_t> &peakPassPreCut, const std::vector<uint8_t> &peakSafeSkip,
        const float wholeClusuterEnergy, bool &usedCluster, const bool isFromTrack) const;

    pandora::StatusCode CreateCluster(const pandora::ShowerProfilePlugin::ShowerPeak &showerPeak, const pandora::Cluster *&pPeakCluster) const;

    pandora::StatusCode CheckAndSetPhotonID(const pandora::ShowerProfilePlugin::ShowerPeak &showerPeak, const pandora::Cluster *const pPeakCluster,
        const float wholeClusuterEnergy, bool &isPhoton, const bool isFromTrack) const;

    pandora::StatusCode CalculateForPhotonID(const pandora::ShowerProfilePlugin::ShowerPeak &showerPeak, const pandora::Cluster *const pPeakCluster,
        const float wholeClusuterEnergy, PDFVarFloatMap &pdfVarFloatMap) const;

    bool IsPhoton(const pandora::Cluster *const pPeakCluster, const PDFVarFloatMap &pdfVarFloatMap, const bool isFromTrack) const;
    pandora::StatusCode SetPhotonID(const pandora::Cluster *const pPeakCluster) const;
    bool PassPhotonQualityCut(const float clusterEnergy, const PDFVarFloatMap &pdfVarFloatMap) const;
    float GetPIDForPhotonID(const float clusterEnergy, const PDFVarFloatMap &pdfVarFloatMap) const;
    float GetPIDForPhotonIDFast(const float clusterEnergy, const float pdfVars[6]) const;
    bool PassPhotonPIDCut(const float pid, const float clusterEnergy, const bool isFromTrack) const;
    pandora::StatusCode DeleteCluster(const pandora::Cluster *const pCluster) const;
    pandora::StatusCode RunNestedFragmentRemovalAlg() const;
    pandora::StatusCode ReplaceInputClusterList(const std::string &inputClusterListName) const;

    pandora::StatusCode GetMinDistanceToTrack(const pandora::Cluster *const pCluster, const float maxRelevantDistance,
        float &minDistance, const pandora::Track *&pMinTrack) const;

    pandora::StatusCode GetMinDistanceToTrackFromHits(const pandora::CaloHitList &caloHitList, const float maxRelevantDistance,
        float &minDistance, const pandora::Track *&pMinTrack) const;

    pandora::StatusCode GetMinDistanceToTrackOrdered(const pandora::CaloHitList &orderedHitList, const unsigned int innerLayer,
        const unsigned int firstLayerCount, const float cluHadEnergy, const float maxRelevantDistance,
        float &minDistance, const pandora::Track *&pMinTrack) const;

    void EvaluateTracksAgainstSearchHits(const uint32_t nHits, const float sumX, const float sumY, const float sumZ,
        const pandora::CartesianVector &cluInitialDir, const float cluHadEnergy, const float maxRelevantDistance,
        float &minDistance, const pandora::Track *&pMinTrack) const;

    mutable std::vector<PrecomputedTrack>           m_precomputedTracks;
    mutable std::vector<TrackIndexKDNode3D>         m_trackNodes;
    mutable TrackIndexKDTree3D                      m_tracksKdTree;
    mutable std::vector<pandora::CartesianVector>   m_searchHitPositions;
    mutable std::vector<float>                      m_searchHitX;
    mutable std::vector<float>                      m_searchHitY;
    mutable std::vector<float>                      m_searchHitZ;
    mutable std::vector<uint32_t>                   m_candTrackIndices;
    mutable std::vector<uint8_t>                    m_peakPassPreCut;
    mutable std::vector<uint8_t>                    m_peakSafeSkip;
    mutable std::vector<uint8_t>                    m_peakIsPhoton;
    mutable pandora::CaloHitList                    m_orderedPeakHits;
    mutable std::vector<uint32_t>                   m_peakLayerCounts;
    mutable std::vector<uint32_t>                   m_peakLayerOffsets;
    mutable signed char                             m_isFineGranularity[16];
    const LikelihoodPDFObject                      *m_pdfSlots[6];

    // histogram functions
    pandora::StatusCode ReadHistogramSettings(const pandora::TiXmlHandle xmlHandle);
    pandora::StatusCode InitialiseHistogramWriting(const pandora::TiXmlHandle xmlHandle);
    pandora::StatusCode InitialiseHistogramReading();
    pandora::StatusCode InitialisePDFVarLikelihoodPDFObjectMap();
    pandora::StatusCode GetNEnergyBins(const pandora::TiXmlHandle xmlHandle, const std::string &nEnergyBinsStr, unsigned int &nEnergyBins) const;
    pandora::StatusCode GetEnergyBinLowerEdges(const pandora::TiXmlHandle xmlHandle, const std::string &energyBinLowerEdgesStr, pandora::FloatVector &energyBinLowerEdges) const;
    pandora::StatusCode ParameterElementNumberCheck(pandora::FloatVector &parameter) const;
    pandora::StatusCode GetNSignalBackgroundEvts(const pandora::TiXmlHandle xmlHandle, const std::string &nSignalEventsStr, const std::string &nBackgroundEventsStr,
        pandora::IntVector &nSignalEvents, pandora::IntVector &nBackgroundEvents) const;
    pandora::StatusCode FillPDFVarLikelihoodPDFMapParameters(const pandora::TiXmlHandle xmlHandle, const PDFVar histVar, const std::string &nBinStr,
        const int nBinDefault, const std::string &lowValueStr, const float lowValueDefault, const std::string &highValueStr, const float highValueDefault);
    unsigned int GetEnergyBin(const float energy) const;
    float GetHistogramContent(const pandora::Histogram *const pHistogram, const float value) const;
    pandora::StatusCode CreatePhotonsForTraining(const pandora::Cluster *const pCluster, const pandora::ShowerProfilePlugin::ShowerPeakList &showersPhoton);
    pandora::StatusCode CreateClustersAndTrainPhotonID(const pandora::ShowerProfilePlugin::ShowerPeakList &showersPhoton, const float wholeClusuterEnergy);
    pandora::StatusCode TrainPhotonID(const pandora::ShowerProfilePlugin::ShowerPeak &showerPeak, const pandora::Cluster *const pCluster, const float wholeClusuterEnergy);
    pandora::StatusCode FillPdfHistograms(const pandora::Cluster *const pCluster, const PDFVarFloatMap &pdfVarFloatMap);
    void NormalizeHistogram(pandora::Histogram *const pHistogram) const;
    void WriteString(pandora::TiXmlDocument &xmlDocument, const std::string nameStr, const std::string valueStr);
    void NormalizeAndWriteHistograms();
    void DrawHistograms() const;

    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    std::string             m_photonClusteringAlgName;      ///< The name of the photon clustering algorithm to run
    std::string             m_fragmentMergingAlgName;       ///< The name of the photon fragment merging algorithm to run

    std::string             m_clusterListName;              ///< The name of the output cluster list 
    bool                    m_replaceCurrentClusterList;    ///< Whether to subsequently use the new cluster list as the "current" list
    bool                    m_shouldDeleteNonPhotonClusters;///< Whether to delete clusters that are not reconstructed photons

    float                   m_minClusterEnergy;             ///< The minimum energy to consider a cluster
    float                   m_minPeakEnergy;                ///< The minimum energy to consider a transverse profile peak
    float                   m_maxPeakRms;                   ///< The maximum rms value to consider a transverse profile peak
    float                   m_maxRmsRatio;                  ///< The max rms ratio
    float                   m_maxLongProfileStart;          ///< The maximum longitudinal shower profile start
    float                   m_maxLongProfileDiscrepancy;    ///< The maximum longitudinal shower profile discrepancy
    unsigned int            m_maxSearchLayer;               ///< Max pseudo layer to examine when calculating track-cluster distance
    float                   m_parallelDistanceCut;          ///< Max allowed projection of track-hit separation along track direction
    float                   m_minTrackClusterCosAngle;      ///< Min cos(angle) between track and cluster initial direction
    float                   m_minDistanceToTrackDivisionCut;///< Minimum distance to track to separate clusters close to track or not
    bool                    m_transProfileEcalOnly;         ///< Transverse profile shower calculator uses EcalOnly. Can be overridden by the m_transProfileMaxLayer
    unsigned int            m_transProfileMaxLayer;         ///< Maximum layer to consider in calculation of shower transverse profiles
    float                   m_minDistanceToTrackCutLow;     ///< Minimum distance to track to consider
    float                   m_minDistanceToTrackCutHigh;    ///< Maximum distance to track to consider
    float                   m_energyCutForPid1;             ///< The energy cut for pid test range 1
    float                   m_pidCut1;                      ///< The pid cut to apply for photon cluster identification for energy in range 1
    float                   m_energyCutForPid2;             ///< The energy cut for pid test range 2
    float                   m_pidCut2;                      ///< The pid cut to apply for photon cluster identification for energy in range 2
    float                   m_pidCut3;                      ///< The pid cut to apply for photon cluster identification for energy in range 3

    // histogram settings
    std::string             m_histogramFile;                ///< The name of the file containing (or to contain) pdf histograms
    bool                    m_shouldMakePdfHistograms;      ///< Whether to create pdf histograms, rather than perform photon reconstruction
    bool                    m_shouldDrawPdfHistograms;      ///< Whether to draw pdf histograms at end of reconstruction (requires monitoring)

    unsigned int            m_nEnergyBins;                  ///< Number of pdf energy bins
    pandora::FloatVector    m_energyBinLowerEdges;          ///< List of lower edges of the pdf energy bins
    pandora::IntVector      m_nSignalEvents;                ///< Number of signal(photons) pfos in training
    pandora::IntVector      m_nBackgroundEvents;            ///< Number of background pfos in training
    PDFVarLikelihoodPDFMap  m_pdfVarLikelihoodPDFMap;       ///< Histogram varible to signal background map
};

//------------------------------------------------------------------------------------------------------------------------------------------

inline PhotonReconstructionAlgorithm::LikelihoodPDFObject::LikelihoodPDFObject(const std::string &pdfVarName):
    m_pdfVarName(pdfVarName),
    m_nBins(0),
    m_lowValue(0.f),
    m_highValue(0.f),
    m_pSignalPDF(NULL),
    m_pBackgroundPDF(NULL)
{
}

} // namespace lc_content

#endif // #ifndef LC_PHOTON_RECONSTRUCTION_ALGORITHM_H
