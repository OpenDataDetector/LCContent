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
#include "Api/PandoraContentApi.h"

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

    struct HitRecordData
    {
        const pandora::CaloHit         *pCaloHit;
        pandora::CartesianVector        cellNormalVector;
        float                           hadronicEnergy;
        float                           inputEnergy;
        uint8_t                         isPossibleMip;
    };

    struct Node4DRank
    {
        float       coords[3];
        uint32_t    packed;     ///< (pseudoLayer << 22) | uint32_t(selId + 1) when fast-packed, else selId index
    };

    struct Node4DFloat
    {
        float       dims[4];
        int32_t     selId;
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

    struct RawSpanItem
    {
        uint32_t    cid;
        uint32_t    spanCount;
        uint32_t    spanOffset;
        uint16_t    flags;
        uint16_t    pad;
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
    };

    struct alignas(32) SpanLeafBlock8
    {
        float       minX[8];
        float       minY[8];
        float       minZ[8];
        float       maxX[8];
        float       maxY[8];
        float       maxZ[8];
        float       u1x[8];
        float       u1y[8];
        float       u1z[8];
        float       u2x[8];
        float       u2y[8];
        float       u2z[8];
        uint32_t    cid[8];
        uint16_t    flags[8];   ///< bit0: bypass, bit1: fitOk, bit2: mip5, bit3: u1Init5, bit4: u2Init5, bit5: unscaled, bit6: evalTkSeed, bit7: isTkSeeded, bit8: multiHit
        uint32_t    spanCount[8];
        uint32_t    spanOffset[8];
        float       bUMinX;
        float       bUMinY;
        float       bUMinZ;
        float       bUMaxX;
        float       bUMaxY;
        float       bUMaxZ;
        float       bUpMin;
        float       bUpMax;
        uint16_t    blockFlags;
        uint8_t     count;
        uint8_t     pad0;
        uint32_t    pad1;
    };

    struct alignas(32) SpanBVHNode8
    {
        float       minX[8];
        float       minY[8];
        float       minZ[8];
        float       maxX[8];
        float       maxY[8];
        float       maxZ[8];
        float       uMinX[8];
        float       uMinY[8];
        float       uMinZ[8];
        float       uMaxX[8];
        float       uMaxY[8];
        float       uMaxZ[8];
        float       upMin[8];
        float       upMax[8];
        int32_t     childIdx[8];    ///< >= 0: child SpanBVHNode8 index; < 0: ~leafBlockIdx
        uint16_t    flags[8];
        uint16_t    unionFlags;
        uint8_t     childCount;
        uint8_t     pad[13];
    };

    struct LayerSpanIndex
    {
        enum { LEAF_CAP = 8 };

        std::vector<SpanLeafBlock8> blocks;
        std::vector<SpanBVHNode8>   nodes;
        float                       rMinX;
        float                       rMinY;
        float                       rMinZ;
        float                       rMaxX;
        float                       rMaxY;
        float                       rMaxZ;
        unsigned int                lastRefreshedEpoch;
        uint16_t                    rootFlags;

        LayerSpanIndex() :
            rMinX(0.f), rMinY(0.f), rMinZ(0.f),
            rMaxX(0.f), rMaxY(0.f), rMaxZ(0.f),
            lastRefreshedEpoch(0u), rootFlags(0u)
        {
        }

        void clear()
        {
            blocks.clear();
            nodes.clear();
            lastRefreshedEpoch = 0u;
            rootFlags = 0u;
        }

        bool empty() const { return blocks.empty(); }

        void Build(std::vector<RawSpanItem> &items, const unsigned int fitEpoch, std::vector<int32_t> &cidToLoc);
        void PropagateNodeDirections();
    };

    struct RawTrackSeedItem
    {
        uint32_t    cid;
        int32_t     packedLoc;
        float       tx;
        float       ty;
        float       tz;
        float       ix;
        float       iy;
        float       iz;
    };

    struct alignas(32) TrackSeedBlock8
    {
        float       tx[8];
        float       ty[8];
        float       tz[8];
        float       ix[8];
        float       iy[8];
        float       iz[8];
        uint32_t    cid[8];
        int32_t     packedLoc[8];
        uint8_t     count;
        uint8_t     pad[31];
    };

    struct TrackSeedBVHNode
    {
        float       minX;
        float       minY;
        float       minZ;
        int32_t     leftOrBlock;
        float       maxX;
        float       maxY;
        float       maxZ;
        int32_t     count;
    };

    struct LayerTrackSeedIndex
    {
        enum { LEAF_CAP = 8 };

        std::vector<TrackSeedBlock8>    blocks;
        std::vector<TrackSeedBVHNode>   nodes;
        float                           bMinX;
        float                           bMinY;
        float                           bMinZ;
        float                           bMaxX;
        float                           bMaxY;
        float                           bMaxZ;

        LayerTrackSeedIndex() :
            bMinX(0.f), bMinY(0.f), bMinZ(0.f),
            bMaxX(0.f), bMaxY(0.f), bMaxZ(0.f)
        {
        }

        void clear()
        {
            blocks.clear();
            nodes.clear();
        }

        bool empty() const { return blocks.empty(); }

        void Build(std::vector<RawTrackSeedItem> &items);
    };

    struct ClusterSortKey
    {
        uint32_t    nCaloHits;
        float       sortEnergy;
    };

    struct CandRef
    {
        uint32_t    cid;
        int32_t     packedLoc;
    };

    struct ClusterState
    {
        const pandora::Track                   *pTrackSeed;
        const pandora::CaloHit                 *pFirstHit;
        pandora::ClusterFitResult               fitResult;
        unsigned int                            nCaloHits;
        unsigned int                            nPossibleMipHits;
        unsigned int                            fittedNHits;
        unsigned int                            fitUpdatedEpoch;
        double                                  hadronicEnergy;
        float                                   trackSeedEnergy;
        bool                                    isTrackSeeded;
        bool                                    fitDirty;
        mutable bool                            initialDirDirty;
        mutable pandora::CartesianVector        initialDirection;
        pandora::CartesianVector                innerExpectedDirSum;
        pandora::CartesianVector                trackSeedPos;
        pandora::CartesianVector                trackDirection;
        uint64_t                                trackLikeBits[4];
        std::vector<uint8_t>                    trackLikeExtra;
        std::vector<const pandora::CaloHit *>   hitCaloHits;
        std::vector<float>                      hitPosX;
        std::vector<float>                      hitPosY;
        std::vector<float>                      hitPosZ;
        std::vector<LayerSpan>                  layerSpans;
        pandora::ClusterFitPointList            cachedFitPoints;

        ClusterState();

        void Reset();
        void RecordHit(const HitEvalContext &ctx, const HitRecordData &rec);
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

    struct ScratchWorkspace
    {
        enum
        {
            SAME_LAYER_HASH_BITS = 14,
            SAME_LAYER_HASH_SIZE = (1 << SAME_LAYER_HASH_BITS),
            SAME_LAYER_HASH_MASK = SAME_LAYER_HASH_SIZE - 1
        };

        const pandora::CaloHitList                     *pCurrentCaloHitList;
        std::vector<HitEvalContext>                     hitContexts;
        std::vector<HitRecordData>                      hitRecords;
        std::vector<Node4DRank>                         nodes4D;
        std::vector<Node4DFloat>                        nodes4DFallback;
        std::vector<int32_t>                            kdRank;
        bool                                            nodes4DPopulated;
        bool                                            nodes4DFastPacked;
        bool                                            kdRanksBuilt;
        unsigned int                                    fitEpoch;
        unsigned int                                    minSpanForAnyFit;

        ClusterStatePool                                clusterStates;
        std::vector<ClusterSortKey>                     clusterSortKeys;
        std::vector<uint32_t>                           dirtyFitClusterIds;
        std::vector<int32_t>                            cidToPackedLoc;
        std::vector<TrackKDNode3D>                      trackNodes;
        std::vector<uint32_t>                           layerSelOffsets;
        std::vector<uint32_t>                           layerSelCursor;
        std::vector<uint32_t>                           layerSelFlat;
        std::vector<int32_t>                            selHitClusterId;
        std::vector<int32_t>                            selHitLocalIdx;
        std::vector<RawSpanItem>                        rawSpanItems;
        std::vector<RawTrackSeedItem>                   rawTrackSeedItems;
        std::vector<LayerSpanIndex>                     layerSpanIndices;
        std::vector<LayerTrackSeedIndex>                layerTrackSeedIndices;
        std::vector<uint32_t>                           seenStamp;
        std::vector<TrackKDNode3D>                      foundTracks;
        std::vector<uint32_t>                           nearbyTrackClusterIds;
        std::vector<uint32_t>                           nearbyClusterIds;
        std::vector<CandRef>                            nearbyCandRefs;
        std::vector<uint32_t>                           trackCachePool;
        std::vector<uint32_t>                           hitCachePool;
        std::vector<uint32_t>                           pushBuf;
        mutable pandora::ClusterFitPointList            fitPoints;
        mutable PandoraContentApi::Cluster::Parameters  clusterParams;

        std::vector<float>                              layerPosX;
        std::vector<float>                              layerPosY;
        std::vector<float>                              layerPosZ;
        std::vector<int32_t>                            gridNext;
        std::array<int32_t, SAME_LAYER_HASH_SIZE>       gridHead;
        std::array<uint32_t, SAME_LAYER_HASH_SIZE>      gridBucketStamp;
        uint32_t                                        gridStamp;

        std::vector<uint8_t>                            available;
        std::vector<uint8_t>                            inWorklist;
        std::vector<uint32_t>                           workRing;
        std::vector<uint8_t>                            tracksCached;
        std::vector<uint8_t>                            hitsCached;
        std::vector<CacheSlice>                         trackSlices;
        std::vector<CacheSlice>                         hitSlices;
        std::array<float, 3>                            tkBoundsMin;
        std::array<float, 3>                            tkBoundsMax;

        ScratchWorkspace() :
            pCurrentCaloHitList(nullptr),
            nodes4DPopulated(false),
            nodes4DFastPacked(false),
            kdRanksBuilt(false),
            fitEpoch(0u),
            minSpanForAnyFit(6u),
            gridStamp(0u)
        {
            gridHead.fill(-1);
            gridBucketStamp.fill(0u);
            tkBoundsMin.fill(0.f);
            tkBoundsMax.fill(0.f);
        }
    };

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    pandora::StatusCode SeedClustersAndBuildTrackKDTree(const pandora::TrackList *const pTrackList,
        ClusterStatePool &clusterStates);

    void BuildExact4DKDRanks();

    void RecordHitForCluster(const uint32_t cid, const uint32_t selId, const HitEvalContext &ctx);

    void UpdateClusterFitResults(ClusterStatePool &clusterStates);

    void RefreshSpanIndexDirections(LayerSpanIndex &spanIdx, const ClusterStatePool &clusterStates,
        const unsigned int searchLayer, const unsigned int curFitEpoch) const;

    static bool SortClusterStatesByNHits(const ClusterState &lhs, const ClusterState &rhs);

    static float PointToSpanBoxDistSq(const float hx, const float hy, const float hz, const LayerSpan &span);

    bool IsFineGranularity(const pandora::HitType hitType) const;

    HitEvalContext MakeHitEvalContext(const pandora::CaloHit *const pCaloHit) const;

    pandora::StatusCode FindHitsInPreviousLayers(const unsigned int pseudoLayer, const unsigned int minPseudoLayer,
        const int maxTrackLikeLayer, const uint32_t *const layerSelIds, const uint32_t nLayerHits, uint32_t &curStamp);

    pandora::StatusCode FindHitsInSameLayer(const unsigned int pseudoLayer, const uint32_t *const layerSelIds,
        const uint32_t nLayerHits, uint32_t &curStamp);

    pandora::StatusCode GetGenericDistanceToHit(const ClusterState &state, const HitEvalContext &ctx,
        const unsigned int searchLayer, const float cutoff, float &genericDistance) const;

    pandora::StatusCode GetGenericDistanceFromSpanBlock(const SpanLeafBlock8 &blk, const int lane, const uint32_t cid,
        const HitEvalContext &ctx, const float cutoff, float &genericDistance) const;

    pandora::StatusCode GetDistanceToHitInSameLayer(const HitEvalContext &ctx, const ClusterState &state,
        const LayerSpan &span, const float cutoff, float &distance) const;

    pandora::StatusCode GetConeApproachDistanceFromRawSpan(const HitEvalContext &ctx, const uint32_t cid,
        const uint32_t nPositions, const uint32_t offset,
        const float minX, const float minY, const float minZ,
        const float maxX, const float maxY, const float maxZ,
        const float ux, const float uy, const float uz,
        const float maxRawDistance, float &distance) const;

    pandora::StatusCode GetConeApproachDistanceToHit(const HitEvalContext &ctx, const ClusterState &state,
        const LayerSpan &span, const pandora::CartesianVector &clusterDirection,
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
