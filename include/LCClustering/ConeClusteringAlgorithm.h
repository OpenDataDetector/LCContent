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

#include <array>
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
    struct HitEvalContext
    {
        const pandora::CaloHit         *pCaloHit;
        pandora::CartesianVector        hitPosition;
        pandora::CartesianVector        expectedDirection;
        unsigned int                    pseudoLayer;
        bool                            isFine;
        float                           cellLengthScale;
        float                           sameLayerDCut;
        float                           invSameLayerCutSq;
        float                           tanConeAngle;
        float                           conePadTerm;
    };

    struct LayerSpan
    {
        unsigned int                    layer;
        uint32_t                        offset;
        uint32_t                        count;
        float                           minX;
        float                           minY;
        float                           minZ;
        float                           maxX;
        float                           maxY;
        float                           maxZ;
        double                          sumPosX;
        double                          sumPosY;
        double                          sumPosZ;
        pandora::CartesianVector        sumNormal;
        float                           sumCellLengthScale;
        float                           sumInputEnergy;
        uint8_t                         fitPointState;
        uint32_t                        fitPointIndex;

        LayerSpan() :
            layer(0u), offset(0u), count(0u),
            minX(0.f), minY(0.f), minZ(0.f),
            maxX(0.f), maxY(0.f), maxZ(0.f),
            sumPosX(0.), sumPosY(0.), sumPosZ(0.),
            sumNormal(0.f, 0.f, 0.f),
            sumCellLengthScale(0.f),
            sumInputEnergy(0.f),
            fitPointState(0u),
            fitPointIndex(0u)
        {
        }

        pandora::CartesianVector GetCentroid() const;
    };

    struct alignas(64) SpanLeaf
    {
        uint32_t    cid;
        uint16_t    flags;      ///< bit0: bypassCone (trackSeedCutOff), bit1: hasDir2, bit2: dir1MipScale5, bit3: dir2InitScale5
        uint16_t    reserved;
        float       minX;
        float       minY;
        float       minZ;
        float       maxX;
        float       maxY;
        float       maxZ;
        float       u1x;
        float       u1y;
        float       u1z;
        float       u2x;
        float       u2y;
        float       u2z;
        float       pad;
    };

    struct SpanBVHNode
    {
        float       minX;
        float       minY;
        float       minZ;
        int32_t     leftOrStart;
        float       maxX;
        float       maxY;
        float       maxZ;
        int32_t     count;
    };

    struct LayerSpanIndex
    {
        enum { LEAF_CAP = 4, MIN_SPANS_FOR_BVH = 20 };

        std::vector<SpanLeaf>       leaves;
        std::vector<SpanBVHNode>    nodes;

        void clear()
        {
            leaves.clear();
            nodes.clear();
        }

        bool empty() const { return leaves.empty(); }

        void Build();

        template <typename Visitor>
        void Query(const float qx, const float qy, const float qz, const float maxDistSq, Visitor visitLeaf) const;
    };

    struct ClusterState
    {
        const pandora::Track                   *pTrackSeed;
        const pandora::CaloHit                 *pFirstHit;
        pandora::ClusterFitResult               fitResult;
        unsigned int                            nCaloHits;
        unsigned int                            nPossibleMipHits;
        unsigned int                            fittedNHits;
        double                                  hadronicEnergy;
        float                                   trackSeedEnergy;
        bool                                    isTrackSeeded;
        mutable bool                            initialDirDirty;
        mutable pandora::CartesianVector        initialDirection;
        pandora::CartesianVector                innerExpectedDirSum;
        pandora::CartesianVector                trackSeedPos;
        pandora::CartesianVector                trackDirection;
        uint64_t                                trackLikeBits[4];
        std::vector<uint8_t>                    trackLikeExtra;
        std::vector<const pandora::CaloHit *>   hitCaloHits;
        std::vector<pandora::CartesianVector>   hitPositions;
        std::vector<LayerSpan>                  layerSpans;
        pandora::ClusterFitPointList            cachedFitPoints;

        ClusterState();

        void Reset();
        void RecordHit(const HitEvalContext &ctx);
        const pandora::CartesianVector &GetInitialDirection() const;
        const LayerSpan *FindLayerSpan(const unsigned int searchLayer) const;
        bool HasLayer(const unsigned int searchLayer) const;
        void SetTrackLikeHitInLayer(const unsigned int layer);
        bool HasTrackLikeHitInLayer(const unsigned int layer) const;
        bool HasTrackLikeHitInRange(const int startLayer, const int endLayerExclusive) const;
    };

    class ClusterStatePool
    {
    public:
        ClusterStatePool() : m_activeSize(0u) {}

        void clear() { m_activeSize = 0u; }

        void reserve(const size_t n)
        {
            if (m_storage.capacity() < n)
                m_storage.reserve(n);
        }

        size_t size() const { return m_activeSize; }

        ClusterState &operator[](const size_t idx) { return m_storage[idx]; }
        const ClusterState &operator[](const size_t idx) const { return m_storage[idx]; }

        ClusterState &alloc()
        {
            if (m_activeSize == m_storage.size())
            {
                m_storage.emplace_back();
                return m_storage[m_activeSize++];
            }
            ClusterState &st(m_storage[m_activeSize++]);
            st.Reset();
            return st;
        }

    private:
        std::vector<ClusterState>   m_storage;
        size_t                      m_activeSize;
    };

    struct CacheSlice
    {
        uint32_t    offset;
        uint32_t    length;
    };

    typedef KDTreeLinkerAlgo<int32_t, 3> TrackKDTree3D;
    typedef KDTreeNodeInfoT<int32_t, 3> TrackKDNode3D;
#ifdef PANDORA_STRICT_BYTE_IDENTICAL
    typedef KDTreeLinkerAlgo<int32_t, 4> HitKDTree4D;
    typedef KDTreeNodeInfoT<int32_t, 4> HitKDNode4D;
#else
    typedef KDTreeLinkerAlgo<uint32_t, 3> SameLayerKDTree3D;
    typedef KDTreeNodeInfoT<uint32_t, 3> SameLayerKDNode3D;
#endif

    struct ScratchWorkspace
    {
        std::vector<const pandora::CaloHit *>   selectableHits;
        std::vector<HitEvalContext>             hitContexts;
        ClusterStatePool                        clusterStates;
        std::vector<TrackKDNode3D>              trackNodes;
        std::vector<std::vector<uint32_t> >     layerSelectableIds;
        std::vector<int32_t>                    selHitClusterId;
        std::vector<int32_t>                    selHitLocalIdx;
        std::vector<LayerSpanIndex>             layerSpanIndices;
        std::vector<uint32_t>                   seenStamp;
        std::vector<TrackKDNode3D>              foundTracks;
        std::vector<uint32_t>                   nearbyTrackClusterIds;
        std::vector<uint32_t>                   nearbyClusterIds;
        std::vector<uint32_t>                   trackCachePool;
        std::vector<uint32_t>                   hitCachePool;
#ifdef PANDORA_STRICT_BYTE_IDENTICAL
        std::vector<HitKDNode4D>                hitNodes4D;
        std::vector<HitKDNode4D>                foundHits4D;
        HitKDTree4D                             hitsKdTree;
        std::array<float, 4>                    minpos4;
        std::array<float, 4>                    maxpos4;
        unsigned int                            nAvailHits4D;
        bool                                    hitsKdTreeBuilt;
#else
        std::vector<SameLayerKDNode3D>          sameLayerNodes;
        std::vector<SameLayerKDNode3D>          foundSameLayerHits;
        SameLayerKDTree3D                       sameLayerTree;
#endif
        mutable pandora::ClusterFitPointList    fitPoints;

        std::vector<uint8_t>                    available;
        std::vector<uint8_t>                    inWorklist;
        std::vector<uint32_t>                   workRing;
        std::vector<uint8_t>                    tracksCached;
        std::vector<uint8_t>                    hitsCached;
        std::vector<CacheSlice>                 trackSlices;
        std::vector<CacheSlice>                 hitSlices;
        std::array<float, 3>                    tkBoundsMin;
        std::array<float, 3>                    tkBoundsMax;
    };

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    pandora::StatusCode SeedClustersAndBuildTrackKDTree(const pandora::TrackList *const pTrackList,
        ClusterStatePool &clusterStates);

    void UpdateClusterFitResults(ClusterStatePool &clusterStates) const;

    void RefreshSpanIndexDirections(LayerSpanIndex &spanIdx, const ClusterStatePool &clusterStates,
        const unsigned int searchLayer) const;

    static bool SortClusterStatesByNHits(const ClusterState &lhs, const ClusterState &rhs);

    static float PointToSpanBoxDistSq(const float hx, const float hy, const float hz, const LayerSpan &span);

    bool IsFineGranularity(const pandora::HitType hitType) const;

    HitEvalContext MakeHitEvalContext(const pandora::CaloHit *const pCaloHit) const;

    pandora::StatusCode FindHitsInPreviousLayers(const unsigned int pseudoLayer, const unsigned int minPseudoLayer,
        const int maxTrackLikeLayer, const std::vector<uint32_t> &layerSelIds, uint32_t &curStamp);

    pandora::StatusCode FindHitsInSameLayer(const unsigned int pseudoLayer, const std::vector<uint32_t> &layerSelIds,
        uint32_t &curStamp);

    pandora::StatusCode GetGenericDistanceToHit(const ClusterState &state, const HitEvalContext &ctx,
        const unsigned int searchLayer, const float cutoff, float &genericDistance) const;

    pandora::StatusCode GetDistanceToHitInSameLayer(const HitEvalContext &ctx, const LayerSpan &span,
        const pandora::CartesianVector *const layerPositions, const float cutoff, float &distance) const;

    pandora::StatusCode GetConeApproachDistanceToHit(const HitEvalContext &ctx, const LayerSpan &span,
        const pandora::CartesianVector *const layerPositions, const pandora::CartesianVector &clusterDirection,
        const float maxRawDistance, float &distance) const;

    pandora::StatusCode GetConeApproachDistanceToHit(const HitEvalContext &ctx, const pandora::CartesianVector &clusterPosition,
        const pandora::CartesianVector &clusterDirection, const float maxRawDistance, float &distance) const;

    pandora::StatusCode GetDistanceToTrackSeed(const ClusterState &state, const HitEvalContext &ctx,
        const unsigned int searchLayer, float &distance) const;

    pandora::StatusCode GetDistanceToTrackSeed(const ClusterState &state, const pandora::CartesianVector &hitPosition,
        const bool isFine, const float cellLengthScale, float &distance) const;

    pandora::StatusCode MaterializeClusters(const ClusterStatePool &clusterStates) const;

    TrackKDTree3D                           m_tracksKdTree;
    ScratchWorkspace                        m_workspace;
    mutable signed char                     m_isFineGranularity[16];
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
