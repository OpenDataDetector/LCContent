/**
 *  @file   LCContent/include/LCTopologicalAssociation/SoftClusterMergingAlgorithm.h
 * 
 *  @brief  Header file for the soft cluster merging algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_SOFT_CLUSTER_MERGING_ALGORITHM_H
#define LC_SOFT_CLUSTER_MERGING_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include <cstdint>
#include <string>
#include <vector>

namespace lc_content
{

/**
 *  @brief  SoftClusterMergingAlgorithm class
 */
class SoftClusterMergingAlgorithm : public pandora::Algorithm
{
public:
    /**
     *  @brief Default constructor
     */
    SoftClusterMergingAlgorithm();

    /**
     *  @brief Destructor
     */
    ~SoftClusterMergingAlgorithm();

private:
    struct InputClusterEntry
    {
        const pandora::Cluster *pCluster;
        uint8_t                 listIdx;
    };

    struct alignas(16) BuildHit
    {
        float       x;
        float       y;
        float       z;
        uint32_t    hitIdx;
    };

    struct alignas(32) SoftBVHNode
    {
        float       minX;
        float       minY;
        float       minZ;
        uint32_t    leftOrStart;
        float       maxX;
        float       maxY;
        float       maxZ;
        uint32_t    count;
    };

    struct CandLeaf
    {
        uint32_t    nodeIdx;
        int32_t     knownParent;
        float       centerDistSq;
    };

    pandora::StatusCode Run();

    void CollectInputClusters(std::vector<InputClusterEntry> &entries, std::vector<std::string> &listNames) const;
    bool IsSoftCluster(const pandora::Cluster *const pDaughterCluster) const;
    bool CanNeverBeSoftInFuture(const pandora::Cluster *const pCluster) const;
    bool CanMergeSoftCluster(const pandora::Cluster *const pDaughterCluster, const float closestDistance, const bool isOuterFine) const;
    float GetMaxAcceptableDistance(const pandora::Cluster *const pDaughterCluster, const float distanceCut) const;

    void BuildBVH(const uint32_t nNodes, const float rootMin[3], const float rootMax[3]);

    uint32_t FindRootCluster(const uint32_t p);
    void UniteClusters(const uint32_t p, const uint32_t q);

    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    // Reusable scratch workspaces across calls
    std::vector<InputClusterEntry>          m_inputEntries;
    std::vector<std::string>                m_listNames;
    pandora::ClusterVector                  m_clusterVector;
    std::vector<uint8_t>                    m_clusterListIdx;
    std::vector<uint32_t>                   m_quickUnionId;
    std::vector<uint8_t>                    m_canBeParent;
    std::vector<uint8_t>                    m_canNeverBeSoft;
    std::vector<uint8_t>                    m_isSoftNonParent;
    std::vector<float>                      m_clusterHadEnergy;
    std::vector<const pandora::CaloHit *>   m_allHits;
    std::vector<uint32_t>                   m_hitToOrigCluster;
    std::vector<uint32_t>                   m_hitPseudoLayer;
    std::vector<std::vector<uint32_t> >     m_clusterHitIndices;
    std::vector<BuildHit>                   m_buildHits;
    std::vector<SoftBVHNode>                m_bvhNodes;
    std::vector<int32_t>                    m_bvhUniformCluster;
    std::vector<uint32_t>                   m_bvhInternalOrder;
    std::vector<float>                      m_bvhX;
    std::vector<float>                      m_bvhY;
    std::vector<float>                      m_bvhZ;
    std::vector<uint32_t>                   m_bvhHitIdx;
    std::vector<uint32_t>                   m_bvhOrigCluster;
    std::vector<CandLeaf>                   m_candLeaves;
    std::vector<float>                      m_firstSearchRadius;
    std::vector<uint64_t>                   m_softGridRaw;
    std::vector<uint64_t>                   m_softGridTmp;
    std::vector<uint64_t>                   m_softGridDilated;

    bool                    m_shouldUseCurrentClusterList;          ///< Whether to use clusters from the current list in the algorithm
    bool                    m_updateCurrentTrackClusterAssociations;///< Whether to update track-cluster associations for current list
    std::string             m_trackClusterAssociationAlgName;       ///< The name of the track-cluster association algorithm to run

    pandora::StringVector   m_additionalClusterListNames;           ///< Additional cluster lists from which to consider clusters

    unsigned int            m_maxHitsInSoftCluster;                 ///< Max number of hits in a soft cluster
    unsigned int            m_maxLayersSpannedBySoftCluster;        ///< Max number of pseudo layers spanned by a soft cluster
    float                   m_maxHadEnergyForSoftClusterNoTrack;    ///< Max hadronic energy for a soft cluster with no track associations

    float                   m_minClusterHadEnergy;                  ///< Min hadronic energy in an "acceptable" cluster
    float                   m_minClusterEMEnergy;                   ///< Min electromagnetic energy in an "acceptable" cluster

    float                   m_minCosOpeningAngle;                   ///< Min cos(angle) between cluster directions to consider merging clusters
    unsigned int            m_minHitsInCluster;                     ///< Min number of hits in an "acceptable" cluster

    float                   m_closestDistanceCut0;                  ///< Single cut: max distance at which can automatically merge parent/daughter

    float                   m_closestDistanceCut1;                  ///< 1st pair of cuts: max distance between daughter and parent clusters
    unsigned int            m_innerLayerCut1;                       ///< 1st pair of cuts: max daughter inner pseudo layer
    float                   m_closestDistanceCut2;                  ///< 2nd pair of cuts: max distance between daughter and parent clusters
    unsigned int            m_innerLayerCut2;                       ///< 2nd pair of cuts: max daughter inner pseudo layer
        
    float                   m_maxClusterDistanceFine;               ///< Fine granularity max distance between parent and daughter clusters
    float                   m_maxClusterDistanceCoarse;             ///< Coarse granularity max distance between parent and daughter clusters
};

} // namespace lc_content

#endif // #ifndef LC_SOFT_CLUSTER_MERGING_ALGORITHM_H
