/**
 *  @file   LCContent/include/LCTopologicalAssociation/ShowerMipMerging4Algorithm.h
 * 
 *  @brief  Header file for the shower mip merging 4 algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_SHOWER_MIP_MERGING_4_ALGORITHM_H
#define LC_SHOWER_MIP_MERGING_4_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include "Objects/CartesianVector.h"

#include <cstdint>
#include <vector>

namespace lc_content
{

/**
 *  @brief  ShowerMipMerging4Algorithm class
 */
class ShowerMipMerging4Algorithm : public pandora::Algorithm
{
public:
    /**
     *  @brief Default constructor
     */
    ShowerMipMerging4Algorithm();

private:
    struct ParentEntry
    {
        uint32_t                    clusterIdx;
        unsigned int                outerLayer;
        pandora::CartesianVector    innerCentroid;
        pandora::CartesianVector    projDir;
        uint8_t                     projValid;
    };

    struct DaughterExamInfo
    {
        pandora::CartesianVector    examCentre;
        float                       examRadius;
        uint32_t                    hitOffset;
        uint32_t                    hitCount;
        uint8_t                     valid;
    };

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    void EnsureDaughterExamHits(const size_t idx);

    float GetDistanceFromInitialProjection(const pandora::Cluster *const pClusterToProject, const pandora::Cluster *const pClusterToExamine) const;

    pandora::ClusterVector              m_clusterVector;
    std::vector<unsigned int>           m_innerLayers;
    std::vector<unsigned int>           m_outerLayers;
    std::vector<unsigned int>           m_nHitsVec;
    std::vector<uint8_t>                m_alive;
    std::vector<ParentEntry>            m_parentEntries;
    std::vector<int32_t>                m_clusterToParentEntry;
    std::vector<DaughterExamInfo>       m_examInfos;
    std::vector<float>                  m_examHx;
    std::vector<float>                  m_examHy;
    std::vector<float>                  m_examHz;

    float           m_canMergeMinMipFraction;           ///< The min mip fraction for clusters (flagged as photons) to be merged
    float           m_canMergeMaxRms;                   ///< The max all hit fit rms for clusters (flagged as photons) to be merged

    unsigned int    m_minCaloHitsPerDaughterCluster;    ///< The min number of calo hits for cluster to be used as a daughter cluster
    unsigned int    m_minCaloHitsPerParentCluster;      ///< The min number of calo hits for cluster to be used as a parent cluster

    unsigned int    m_maxLayerDifference;               ///< The max difference between parent outer and daughter inner pseudo layers

    float           m_maxProjectionDistance;            ///< Max value of distance between daughter cluster hits and parent projection
    float           m_maxProjectionDistanceRatio;       ///< Max ratio (perp./parallel distances) to allow projection distance calculation
    unsigned int    m_nProjectionExaminationLayers;     ///< Number of layers to examine to calculate distance from initial projection

    float           m_maxCentroidDistance;              ///< Max value of closest layer centroid separation between parent/daughter clusters
};

} // namespace lc_content

#endif // #ifndef LC_SHOWER_MIP_MERGING_4_ALGORITHM_H
