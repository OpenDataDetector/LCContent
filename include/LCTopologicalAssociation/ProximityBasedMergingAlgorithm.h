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
    struct ClusterMergeInfo
    {
        const pandora::Cluster     *pCluster;
        pandora::CartesianVector    centre;
        float                       radius;
        unsigned int                innerLayer;
        unsigned int                outerLayer;
        unsigned int                showerStartLayer;
        float                       hadronicEnergy;
        float                       trackEnergySum;
        bool                        sphereValid;
        bool                        showerStartValid;
        bool                        canMerge;
        bool                        hasTracks;

        ClusterMergeInfo(const pandora::Cluster *const pClu);
    };

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    /**
     *  @brief  Get generic distance between hits in parent cluster candidate and flattened head hits of daughter cluster
     */
    pandora::StatusCode GetGenericDistanceBetweenClusters(const pandora::Cluster *const pParentCluster,
        const pandora::CartesianVector &headCentre, const float headRadius,
        const unsigned int minExamLayer, const unsigned int maxExamLayer,
        const pandora::CartesianVector *const daughterHeadPositions, const uint32_t *const daughterSlotOffsets,
        const unsigned int startLayer, const unsigned int endLayer, const float maxGenericDistCutoff, float &distance) const;

    /**
     *  @brief  Whether a daughter candidate cluster is consistent with being a fragment of a parent candidate cluster
     * 
     *  @param  pParentCluster address of the parent candidate cluster
     *  @param  pDaughterCluster address of the daughter candidate cluster
     * 
     *  @return boolean
     */
    bool IsClusterFragment(const pandora::Cluster *const pParentCluster, const pandora::Cluster *const pDaughterCluster) const;

    pandora::ClusterVector                  m_clusterVector;
    std::vector<ClusterMergeInfo>           m_infos;
    std::vector<pandora::CartesianVector>   m_daughterHeadPositions;
    std::vector<uint32_t>                   m_daughterSlotOffsets;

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
