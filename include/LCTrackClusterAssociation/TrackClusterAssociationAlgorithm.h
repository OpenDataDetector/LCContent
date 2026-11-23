/**
 *  @file   LCContent/include/LCTrackClusterAssociation/TrackClusterAssociationAlgorithm.h
 * 
 *  @brief  Header file for the track-cluster association algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_TRACK_CLUSTER_ASSOCIATION_ALGORITHM_H
#define LC_TRACK_CLUSTER_ASSOCIATION_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include "Objects/CartesianVector.h"

#include "LCObjects/LCTrack.h"
#include "LCUtility/KDTreeLinkerAlgoT.h"

#include <array>
#include <cstdint>
#include <vector>

namespace lc_content
{

/**
 *  @brief  TrackClusterAssociationAlgorithm class
 */
class TrackClusterAssociationAlgorithm : public pandora::Algorithm
{
public:
    /**
     *  @brief Default constructor
     */
    TrackClusterAssociationAlgorithm();

private:
    struct CandClusterInfo
    {
        const pandora::Cluster     *pCluster;
        pandora::CartesianVector    initialDir;
        float                       hadEnergy;
        float                       minX;
        float                       minY;
        float                       minZ;
        float                       maxX;
        float                       maxY;
        float                       maxZ;
        uint32_t                    hitOffset;
        uint32_t                    hitCount;
        uint8_t                     initialDirValid;

        CandClusterInfo() :
            pCluster(nullptr),
            initialDir(0.f, 0.f, 0.f),
            hadEnergy(0.f),
            minX(0.f),
            minY(0.f),
            minZ(0.f),
            maxX(0.f),
            maxY(0.f),
            maxZ(0.f),
            hitOffset(0u),
            hitCount(0u),
            initialDirValid(0u)
        {
        }
    };

    typedef KDTreeLinkerAlgo<uint32_t, 3> LayerClusterKDTree3D;
    typedef KDTreeNodeInfoT<uint32_t, 3> LayerClusterKDNode3D;

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    pandora::TrackVector                            m_trackVector;
    std::vector<CandClusterInfo>                    m_candClusters;
    std::vector<pandora::CartesianVector>           m_clusterHitPositions;
    std::vector<LayerClusterKDNode3D>               m_allHitNodes;
    LayerClusterKDTree3D                            m_hitTree;
    std::vector<uint32_t>                           m_seenStamp;
    std::vector<uint32_t>                           m_nearbyClusterIds;
    LCTrackStates                                   m_singleStateVec;

    float           m_lowEnergyCut;                     ///< Energy cut (GeV). Algorithm prefers to associate tracks to high-energy clusters
    float           m_maxTrackClusterDistance;          ///< Max distance between track and cluster to allow association

    unsigned int    m_maxSearchLayer;                   ///< Max pseudo layer to examine when calculating track-cluster distance
    float           m_parallelDistanceCut;              ///< Max allowed projection of track-hit separation along track direction
    float           m_minTrackClusterCosAngle;          ///< Min cos(angle) between track and cluster initial direction
};

} // namespace lc_content

#endif // #ifndef LC_TRACK_CLUSTER_ASSOCIATION_ALGORITHM_H
