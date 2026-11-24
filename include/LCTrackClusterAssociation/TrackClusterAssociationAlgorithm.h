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

    struct CachedTrackState
    {
        pandora::CartesianVector    pos;
        pandora::CartesianVector    dir;
        float                       parAbsUx;
        float                       parAbsUy;
        float                       parAbsUz;
        float                       qMinX;
        float                       qMaxX;
        float                       qMinY;
        float                       qMaxY;
        float                       qMinZ;
        float                       qMaxZ;
    };

    struct TrackEntry
    {
        const pandora::Track   *pTrack;
        uint32_t                stateOffset;
        uint32_t                stateCount;
    };

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    pandora::TrackVector                    m_trackVector;
    std::vector<TrackEntry>                 m_trackEntries;
    std::vector<CachedTrackState>           m_cachedStates;
    std::vector<CandClusterInfo>            m_candClusters;
    std::vector<float>                      m_cMinX;
    std::vector<float>                      m_cMinY;
    std::vector<float>                      m_cMinZ;
    std::vector<float>                      m_cMaxX;
    std::vector<float>                      m_cMaxY;
    std::vector<float>                      m_cMaxZ;
    std::vector<float>                      m_hitX;
    std::vector<float>                      m_hitY;
    std::vector<float>                      m_hitZ;
    std::vector<uint32_t>                   m_gridCellEpoch;
    std::vector<int32_t>                    m_gridCellHead;
    std::vector<int32_t>                    m_gridNext;
    std::vector<uint32_t>                   m_gridCid;
    uint32_t                                m_gridEpoch;
    std::vector<uint32_t>                   m_seenStamp;
    uint32_t                                m_seenEpoch;
    std::vector<uint32_t>                   m_nearbyClusterIds;
    LCTrackStates                           m_singleStateVec;

    float           m_lowEnergyCut;                     ///< Energy cut (GeV). Algorithm prefers to associate tracks to high-energy clusters
    float           m_maxTrackClusterDistance;          ///< Max distance between track and cluster to allow association

    unsigned int    m_maxSearchLayer;                   ///< Max pseudo layer to examine when calculating track-cluster distance
    float           m_parallelDistanceCut;              ///< Max allowed projection of track-hit separation along track direction
    float           m_minTrackClusterCosAngle;          ///< Min cos(angle) between track and cluster initial direction
};

} // namespace lc_content

#endif // #ifndef LC_TRACK_CLUSTER_ASSOCIATION_ALGORITHM_H
