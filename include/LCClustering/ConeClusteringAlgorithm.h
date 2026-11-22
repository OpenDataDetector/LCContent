/**
 *  @file   LCContent/include/LCClustering/ConeClusteringAlgorithm.h
 * 
 *  @brief  Header file for the clustering algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_CONE_CLUSTERING_ALGORITHM_H
#define LC_CONE_CLUSTERING_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include "Helpers/ClusterFitHelper.h"

#include "Objects/CaloHit.h"
#include "Objects/CartesianVector.h"

#include "LCUtility/KDTreeLinkerAlgoT.h"

#include <cstdint>
#include <vector>

namespace lc_content
{

/**
 *  @brief  ConeClusteringAlgorithm class
 */
class ConeClusteringAlgorithm : public pandora::Algorithm
{
public:
    /**
     *  @brief Default constructor
     */
    ConeClusteringAlgorithm();

private:
    struct LayerSpan
    {
        unsigned int    layer;
        uint32_t        offset;
        uint32_t        count;
    };

    struct ClusterState
    {
        const pandora::Cluster                 *pCluster;
        pandora::ClusterFitResult               fitResult;
        unsigned int                            fittedNHits;
        bool                                    isTrackSeeded;
        pandora::CartesianVector                trackSeedPos;
        pandora::CartesianVector                trackDirection;
        uint64_t                                trackLikeBits[4];
        std::vector<uint8_t>                    trackLikeExtra;
        std::vector<pandora::CartesianVector>   hitPositions;
        std::vector<LayerSpan>                  layerSpans;

        ClusterState();

        void AddHitPosition(const unsigned int layer, const pandora::CartesianVector &pos);
        const LayerSpan *FindLayerSpan(const unsigned int searchLayer) const;
        bool HasLayer(const unsigned int searchLayer) const;
        void SetTrackLikeHitInLayer(const unsigned int layer);
        bool HasTrackLikeHitInLayer(const unsigned int layer) const;
        bool HasTrackLikeHitInRange(const int startLayer, const int endLayerExclusive) const;
    };

    struct HitEvalContext
    {
        const pandora::CaloHit         *pCaloHit;
        pandora::CartesianVector        hitPosition;
        pandora::CartesianVector        expectedDirection;
        unsigned int                    pseudoLayer;
        bool                            isFine;
        float                           cellLengthScale;
        float                           sameLayerDCut;
        float                           tanConeAngle;
        float                           conePadTerm;
    };

    struct CacheSlice
    {
        uint32_t    offset;
        uint32_t    length;
    };

    typedef KDTreeLinkerAlgo<int32_t, 4> HitKDTree4D;
    typedef KDTreeNodeInfoT<int32_t, 4> HitKDNode4D;
    typedef KDTreeLinkerAlgo<int32_t, 3> TrackKDTree3D;
    typedef KDTreeNodeInfoT<int32_t, 3> TrackKDNode3D;
    typedef KDTreeLinkerAlgo<uint32_t, 3> HitClusterKDTree3D;
    typedef KDTreeNodeInfoT<uint32_t, 3> HitClusterKDNode3D;

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    /**
     *  @brief  Seed clusters with tracks and populate m_tracksKdTree with cluster indices
     */
    pandora::StatusCode SeedClustersAndBuildTrackKDTree(const pandora::TrackList *const pTrackList,
        pandora::ClusterVector &clusterVector, std::vector<ClusterState> &clusterStates);

    /**
     *  @brief  Incrementally update linear fit results only for clusters whose hit count changed since last fit
     */
    void UpdateClusterFitResults(std::vector<ClusterState> &clusterStates) const;

    /**
     *  @brief  Evaluate HitType granularity using per-Run cache
     */
    bool IsFineGranularity(const pandora::HitType hitType) const;

    /**
     *  @brief  Build precomputed per-hit evaluation context
     */
    HitEvalContext MakeHitEvalContext(const pandora::CaloHit *const pCaloHit) const;

    /**
     *  @brief  Match clusters to calo hits in previous pseudo layers
     */
    pandora::StatusCode FindHitsInPreviousLayers(const unsigned int pseudoLayer, const unsigned int minPseudoLayer,
        const std::vector<uint32_t> &layerSelIds, const std::vector<const pandora::CaloHit *> &selectableHits,
        const std::vector<HitClusterKDTree3D> &layerClusteredTrees, std::vector<int32_t> &selHitClusterId,
        std::vector<ClusterState> &clusterStates, std::vector<uint32_t> &seenStamp, uint32_t &curStamp,
        std::vector<TrackKDNode3D> &foundTracks, std::vector<uint32_t> &nearbyTrackClusterIds,
        std::vector<uint32_t> &nearbyClusterIds);

    /**
     *  @brief  Match clusters to calo hits in current pseudo layer
     */
    pandora::StatusCode FindHitsInSameLayer(const unsigned int pseudoLayer, const std::vector<uint32_t> &layerSelIds,
        const std::vector<const pandora::CaloHit *> &selectableHits, std::vector<int32_t> &selHitClusterId,
        std::vector<int32_t> &selHitLocalIdx, pandora::ClusterVector &clusterVector, std::vector<ClusterState> &clusterStates,
        std::vector<uint32_t> &seenStamp, uint32_t &curStamp, std::vector<TrackKDNode3D> &foundTracks,
        std::vector<HitKDNode4D> &foundHits4D, std::vector<uint32_t> &trackCachePool, std::vector<uint32_t> &hitCachePool,
        std::vector<uint32_t> &nearbyClusterIds);

    /**
     *  @brief  Get the "generic distance" between a calo hit and a cluster; the smaller the distance, the stronger the association
     */
    pandora::StatusCode GetGenericDistanceToHit(const ClusterState &state, const HitEvalContext &ctx,
        const unsigned int searchLayer, const float cutoff, float &genericDistance) const;

    /**
     *  @brief  Get the generic distance between a calo hit and a cluster in the same pseudo layer
     */
    pandora::StatusCode GetDistanceToHitInSameLayer(const HitEvalContext &ctx, const pandora::CartesianVector *const layerPositions,
        const uint32_t nPositions, float &distance) const;

    /**
     *  @brief  Get the smallest cone approach distance between a calo hit and contiguous cluster positions in searchLayer
     */
    pandora::StatusCode GetConeApproachDistanceToHit(const HitEvalContext &ctx, const pandora::CartesianVector *const layerPositions,
        const uint32_t nPositions, const pandora::CartesianVector &clusterDirection, const float maxRawDistance, float &distance) const;

    /**
     *  @brief  Get the cone approach distance between a calo hit and a single point
     */
    pandora::StatusCode GetConeApproachDistanceToHit(const HitEvalContext &ctx, const pandora::CartesianVector &clusterPosition,
        const pandora::CartesianVector &clusterDirection, const float maxRawDistance, float &distance) const;

    /**
     *  @brief  Get the distance between a calo hit and the track seed (projected) position at the calorimeter surface, gated by layer/history
     */
    pandora::StatusCode GetDistanceToTrackSeed(const ClusterState &state, const HitEvalContext &ctx,
        const unsigned int searchLayer, float &distance) const;

    /**
     *  @brief  Get the distance between a calo hit and the track seed (projected) position at the calorimeter surface
     */
    pandora::StatusCode GetDistanceToTrackSeed(const ClusterState &state, const pandora::CaloHit *const pCaloHit,
        const bool isFine, const float cellLengthScale, float &distance) const;

    /**
     *  @brief  Remove any empty clusters at the end of the algorithm
     */
    pandora::StatusCode RemoveEmptyClusters(const pandora::ClusterVector &clusterVector) const;

    TrackKDTree3D                   m_tracksKdTree;
    HitKDTree4D                     m_hitsKdTree;
    mutable signed char             m_isFineGranularity[16];
    mutable const pandora::GeometryManager *m_pGeometry;

    unsigned int    m_clusterSeedStrategy;          ///< Flag determining if and how clusters should be seeded with tracks

    bool            m_shouldUseOnlyECalHits;        ///< Whether to only use ecal hits in the clustering algorithm
    bool            m_shouldUseIsolatedHits;        ///< Whether to use isolated hits in the clustering algorithm

    unsigned int    m_layersToStepBackFine;         ///< Number of layers to step back when associating a fine granularity hit to clusters
    unsigned int    m_layersToStepBackCoarse;       ///< Number of layers to step back when associating a coarse granularity hit to clusters

    unsigned int    m_clusterFormationStrategy;     ///< Flag determining when to add "best" calo hit found to clusters
    float           m_genericDistanceCut;           ///< Generic distance cut to apply throughout algorithm

    float           m_minHitTrackCosAngle;          ///< Min cos(angle) between calo hit position and track projection
    float           m_minHitClusterCosAngle;        ///< Min cos(angle) between calo hit position and cluster searchlayer centroid

    bool            m_shouldUseTrackSeed;           ///< Whether to use track seed information in clustering
    unsigned int    m_trackSeedCutOffLayer;         ///< Pseudo layer beyond which track seed is no longer considered
    bool            m_shouldFollowInitialDirection; ///< Whether the cluster should grow preferentially in its initial direction

    float           m_sameLayerPadWidthsFine;       ///< Fine adjacent pad widths used to calculate generic distance to same layer hit
    float           m_sameLayerPadWidthsCoarse;     ///< Coarse adjacent pad widths used to calculate generic distance to same layer hit

    float           m_coneApproachMaxSeparation2;   ///< Maximum separation between calo hit and specified cluster position (squared)
    float           m_tanConeAngleFine;             ///< Fine tan cone angle used to calculate cone approach distance
    float           m_tanConeAngleCoarse;           ///< Coarse tan cone angle used to calculate cone approach distance
    float           m_additionalPadWidthsFine;      ///< Fine adjacent pad widths used to calculate cone approach distance
    float           m_additionalPadWidthsCoarse;    ///< Coarse adjacent pad widths used to calculate cone approach distance
    float           m_maxClusterDirProjection;      ///< Max projection of cluster-hit separation in cluster dir to calculate cone distance
    float           m_minClusterDirProjection;      ///< Min projection of cluster-hit separation in cluster dir to calculate cone distance

    float           m_trackPathWidth;               ///< Track path width, used to determine whether hits are associated with seed track
    float           m_maxTrackSeedSeparation2;      ///< Maximum distance between a calo hit and track seed (squared)

    unsigned int    m_maxLayersToTrackSeed;         ///< Max number of layers to the track seed for trackSeedDistance to be calculated
    unsigned int    m_maxLayersToTrackLikeHit;      ///< Max number of layers to a "track-like" hit for trackSeedDistance to be calculated

    unsigned int    m_nLayersSpannedForFit;         ///< Min number of layers spanned by cluster before current direction fit is performed
    unsigned int    m_nLayersSpannedForApproxFit;   ///< If current fit fails, but cluster spans enough layers, calculate an approximate fit
    unsigned int    m_nLayersToFit;                 ///< Number of layers (from outermost layer) to examine in current direction fit
    float           m_nLayersToFitLowMipCut;        ///< Low cluster mip fraction threshold, below which may need to fit more layers
    unsigned int    m_nLayersToFitLowMipMultiplier; ///< Number of layers to fit multiplier for low mip fraction clusters

    float           m_fitSuccessDotProductCut1;     ///< 1. Min value of dot product (current fit dir dot initial dir) for fit success
    float           m_fitSuccessChi2Cut1;           ///< 1. Max value of fit chi2 for fit success

    float           m_fitSuccessDotProductCut2;     ///< 2. Min value of dot product (current fit dir dot initial dir) for fit success
    float           m_fitSuccessChi2Cut2;           ///< 2. Max value of fit chi2 for fit success

    float           m_mipTrackChi2Cut;              ///< Max value of fit chi2 for track seeded cluster to retain its IsMipTrack status

    unsigned int    m_firstLayer;                   ///< cache the pseudo layer at IP
};

} // namespace lc_content

#endif // #ifndef LC_CONE_CLUSTERING_ALGORITHM_H
