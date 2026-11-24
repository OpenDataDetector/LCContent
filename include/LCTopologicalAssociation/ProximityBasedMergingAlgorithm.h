/**
 *  @file   LCContent/include/LCTopologicalAssociation/ProximityBasedMergingAlgorithm.h
 * 
 *  @brief  Header file for the proximity based merging algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_PROXIMITY_BASED_MERGING_ALGORITHM_H
#define LC_PROXIMITY_BASED_MERGING_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include "Objects/CartesianVector.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace lc_content
{

/**
 *  @brief  ProximityBasedMergingAlgorithm class
 */
class ProximityBasedMergingAlgorithm : public pandora::Algorithm
{
public:
    /**
     *  @brief Default constructor
     */
    ProximityBasedMergingAlgorithm();

private:
    struct ParentLayerBox
    {
        float   minX;
        float   minY;
        float   minZ;
        float   maxX;
        float   maxY;
        float   maxZ;
    };

    struct ParentLayerFilter
    {
        unsigned int    innerLayer;
        unsigned int    outerLayer;
        unsigned int    showerStartLayer;
        float           maxDaughterE;
        uint8_t         active;
        uint8_t         showerStartValid;
        uint8_t         sigmaSafe;
    };

    struct ClusterMergeInfo
    {
        const pandora::Cluster     *pCluster;
        pandora::CartesianVector    centre;
        pandora::CartesianVector    dir0;
        float                       radius;
        float                       deltaDirMax;
        float                       dirNormMax;
        float                       minDirNormSq;
        float                       nMinX;
        float                       nMaxX;
        float                       nMinY;
        float                       nMaxY;
        float                       nMinZ;
        float                       nMaxZ;
        float                       maxRho;
        float                       minHitR;
        float                       minMarginR;
        float                       uMinX;
        float                       uMaxX;
        float                       uMinY;
        float                       uMaxY;
        float                       uMinZ;
        float                       uMaxZ;
        unsigned int                innerLayer;
        unsigned int                outerLayer;
        unsigned int                showerStartLayer;
        uint32_t                    hitPoolOffset;
        uint32_t                    layerOffsetBase;
        uint32_t                    layerBoxBase;
        float                       hadronicEnergy;
        float                       trackEnergySum;
        float                       sigmaE;
        float                       chi0Sq;
        uint8_t                     canMergeState; ///< 0 = unknown, 1 = mergeable, 2 = not mergeable
        bool                        geomValid;
        bool                        sweptValid;
        bool                        sphereValid;
        bool                        showerStartValid;
        bool                        hasTracks;

        ClusterMergeInfo(const pandora::Cluster *const pClu, const float hadEnergyRes, const uint8_t initMergeState);
    };

    struct SpatialBitsetIndex
    {
        enum { N_SLABS = 64, N_LAYERS = 128 };

        std::size_t             m_nWords;
        unsigned int            m_genDistLayers;
        std::vector<uint64_t>   m_xSlabs;
        std::vector<uint64_t>   m_ySlabs;
        std::vector<uint64_t>   m_zSlabs;
        std::vector<uint64_t>   m_layerSlabs;
        std::vector<uint16_t>   m_layerWordLo;
        std::vector<uint16_t>   m_layerWordHi;
        std::vector<uint8_t>    m_xLo;
        std::vector<uint8_t>    m_xHi;
        std::vector<uint8_t>    m_yLo;
        std::vector<uint8_t>    m_yHi;
        std::vector<uint8_t>    m_zLo;
        std::vector<uint8_t>    m_zHi;
        std::vector<uint8_t>    m_lLo;
        std::vector<uint8_t>    m_lHi;
        std::vector<uint8_t>    m_inIndex;

        SpatialBitsetIndex() : m_nWords(0u), m_genDistLayers(0u) {}

        static inline int SlabUnit(const float u)
        {
            const int s(static_cast<int>(std::floor((u + 1.04f) * (static_cast<float>(N_SLABS) / 2.08f))));
            return (s < 0) ? 0 : ((s >= static_cast<int>(N_SLABS)) ? (static_cast<int>(N_SLABS) - 1) : s);
        }

        static inline int ClampLayer(const int l)
        {
            return (l < 0) ? 0 : ((l >= static_cast<int>(N_LAYERS)) ? (static_cast<int>(N_LAYERS) - 1) : l);
        }

        void Init(const std::size_t nClusters, const unsigned int genDistLayers);
        void InsertCluster(const std::size_t idx, const ClusterMergeInfo &info);
        void RemoveCluster(const std::size_t idx);
        void ExpandCluster(const std::size_t idx, const ClusterMergeInfo &info);
    };

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    bool EnsureCanMerge(ClusterMergeInfo &info) const;
    void EnsureParentGeom(ClusterMergeInfo &pInfo, const bool computeUnitBounds);

    pandora::StatusCode GetGenericDistanceBetweenClusters(const ClusterMergeInfo &pInfo,
        const pandora::CartesianVector &headCentre, const float headRadius,
        const float dHeadMinX, const float dHeadMinY, const float dHeadMinZ,
        const float dHeadMaxX, const float dHeadMaxY, const float dHeadMaxZ,
        const unsigned int minExamLayer, const unsigned int maxExamLayer,
        const float *const daughterHeadX, const float *const daughterHeadY, const float *const daughterHeadZ,
        const uint32_t *const daughterSlotOffsets,
        const unsigned int startLayer, const unsigned int endLayer, const float maxGenericDistCutoff, float &distance) const;

    bool IsClusterFragment(const ClusterMergeInfo &bestPInfo, const ClusterMergeInfo &dInfo, float &cachedBField, bool &bFieldValid) const;
    bool HasContactLayersFast(const ClusterMergeInfo &dInfo, const ClusterMergeInfo &bestPInfo) const;
    bool HasSufficientCloseHits(const ClusterMergeInfo &dInfo, const ClusterMergeInfo &bestPInfo) const;

    pandora::ClusterVector                  m_clusterVector;
    std::vector<ClusterMergeInfo>           m_infos;
    std::vector<ParentLayerFilter>          m_parentFilters;
    uint32_t                                m_pPoolSize;
    std::vector<float>                      m_pPosX;
    std::vector<float>                      m_pPosY;
    std::vector<float>                      m_pPosZ;
    std::vector<float>                      m_pDirX;
    std::vector<float>                      m_pDirY;
    std::vector<float>                      m_pDirZ;
    std::vector<uint32_t>                   m_parentLayerOffsetsPool;
    std::vector<ParentLayerBox>             m_parentLayerBoxPool;
    SpatialBitsetIndex                      m_spatialIndex;
    std::vector<float>                      m_daughterHeadX;
    std::vector<float>                      m_daughterHeadY;
    std::vector<float>                      m_daughterHeadZ;
    std::vector<uint32_t>                   m_daughterSlotOffsets;
    mutable std::vector<float>              m_daughterScratchX;
    mutable std::vector<float>              m_daughterScratchY;
    mutable std::vector<float>              m_daughterScratchZ;
    mutable std::vector<float>              m_parentCloseScratchX;
    mutable std::vector<float>              m_parentCloseScratchY;
    mutable std::vector<float>              m_parentCloseScratchZ;

    std::string     m_trackClusterAssociationAlgName;   ///< The name of the track-cluster association algorithm to run

    float           m_canMergeMinMipFraction;           ///< The minimum mip fraction for clusters (flagged as photons) to be merged
    float           m_canMergeMaxRms;                   ///< The maximum all hit fit rms for clusters (flagged as photons) to be merged

    unsigned int    m_minClusterInnerLayer;             ///< Min inner layer number for merging (for either parent or daughter cluster)
    int             m_minLayerSpan;                     ///< Min span between parent and daughter outer and inner layers
    int             m_minShowerLayerSpan;               ///< Min span between daughter inner layer and parent shower max layer

    float           m_maxTrackClusterChi;               ///< Max no. standard deviations between clusters and associated track energies
    float           m_maxTrackClusterDChi2;             ///< Max diff between chi2 using parent+daughter energies and that using only parent

    unsigned int    m_nGenericDistanceLayers;           ///< Number of layers to examine when calculating generic distance between clusters
    float           m_maxGenericDistance;               ///< Max value of generic distance between two clusters for clusters to be merged
    unsigned int    m_nAdjacentLayersToExamine;         ///< Number of adjacent layers to examine when calculating cluster generic distance
    float           m_maxParallelDistance;              ///< Max component of hit position difference in (radial) direction of parent hit

    float           m_maxInnerLayerSeparation;          ///< Maximum distance between parent and daughter inner layer centroids

    float           m_clusterContactThreshold;          ///< Threshold distance for labelling layers in parent and daughter as "in contact"
    float           m_minContactFraction;               ///< Min fraction of overlapping parent/daughter layers that must be in contact

    float           m_closeHitThreshold;                ///< Threshold distance for labelling hits in parent and daughter as "close"
    float           m_minCloseHitFraction;              ///< Max fraction of daughter cluster hits that must be close to parent hits

    float           m_maxHelixPathlengthToDaughter;     ///< Max path length from helix calorimeter intersection to daughter cluster z coordinate
    unsigned int    m_helixDistanceNLayers;             ///< Layers to examine to calculate distance from helix to hits in daughter cluster
    unsigned int    m_helixDistanceMaxOccupiedLayers;   ///< Max number of occupied layers to consider in helix-cluster distance calculation
    float           m_maxClusterHelixDistance;          ///< Max distance between parent cluster associated helix projections and daughter
};

} // namespace lc_content

#endif // #ifndef LC_PROXIMITY_BASED_MERGING_ALGORITHM_H
