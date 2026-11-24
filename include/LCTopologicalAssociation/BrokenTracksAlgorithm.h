/**
 *  @file   LCContent/include/LCTopologicalAssociation/BrokenTracksAlgorithm.h
 * 
 *  @brief  Header file for the broken tracks algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_BROKEN_TRACKS_ALGORITHM_H
#define LC_BROKEN_TRACKS_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include "Helpers/ClusterFitHelper.h"

#include <vector>

namespace lc_content
{

/**
 *  @brief  BrokenTracksAlgorithm class
 */
class BrokenTracksAlgorithm : public pandora::Algorithm
{
public:
    /**
     *  @brief Default constructor
     */
    BrokenTracksAlgorithm();

private:
    struct FastBrokenRelation
    {
        const pandora::Cluster     *m_pCluster;
        pandora::ClusterFitResult   m_startFitResult;
        pandora::ClusterFitResult   m_endFitResult;
        unsigned int                m_innerLayer;
        unsigned int                m_outerLayer;
        pandora::CartesianVector    m_innerCentroid;
        pandora::CartesianVector    m_outerCentroid;
        bool                        m_isInnerFine;
        bool                        m_isDefunct;
    };

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    /**
     *  @brief  ClusterFitRelation class
     */
    class ClusterFitRelation
    {
    public:
        ClusterFitRelation(const pandora::Cluster *const pCluster, const pandora::ClusterFitResult &startFitResult, const pandora::ClusterFitResult &endFitResult);
        const pandora::Cluster *GetCluster() const;
        const pandora::ClusterFitResult &GetStartFitResult() const;
        const pandora::ClusterFitResult &GetEndFitResult() const;
        void SetStartFitResult(const pandora::ClusterFitResult &startFitResult);
        void SetEndFitResult(const pandora::ClusterFitResult &endFitResult);
        bool IsDefunct() const;
        void SetAsDefunct();

    private:
        bool                        m_isDefunct;
        const pandora::Cluster     *m_pCluster;
        pandora::ClusterFitResult   m_startFitResult;
        pandora::ClusterFitResult   m_endFitResult;
    };

    typedef std::vector<ClusterFitRelation *> ClusterFitRelationList;

    pandora::ClusterVector              m_clusterVector;
    std::vector<FastBrokenRelation>     m_relations;

    float           m_canMergeMinMipFraction;           ///< The min mip fraction for clusters (flagged as photons) to be merged

    unsigned int    m_minHitsInCluster;                 ///< Min number of calo hits in cluster
    unsigned int    m_minOccupiedLayersForStartFit;     ///< Min number of occupied layers in cluster to allow fit to start of cluster
    unsigned int    m_minOccupiedLayersForEndFit;       ///< Min number of occupied layers in cluster to allow fit to end of cluster

    unsigned int    m_nStartLayersToFit;                ///< The number of occupied pseudolayers to use in fit to the start of the cluster
    unsigned int    m_nEndLayersToFit;                  ///< The number of occupied pseudolayers to use in fit to the end of the cluster
    float           m_maxFitRms;                        ///< The max value of the start/end fit rms for cluster to be considered

    float           m_fitDirectionDotProductCut;        ///< Cut on max value of dot product between cluster fit directions
    float           m_trackMergeCutFine;                ///< Fine granularity cut on closest distance of approach between two cluster fits
    float           m_trackMergeCutCoarse;              ///< Coarse granularity cut on closest distance of approach between two cluster fits

    float           m_trackMergePerpCutFine;            ///< Fine granularity cut on perp. distance between fit directions and centroid difference
    float           m_trackMergePerpCutCoarse;          ///< Coarse granularity cut on perp. distance between fit directions and centroid difference

    unsigned int    m_maxLayerDifference;               ///< The max difference (for merging) between cluster outer and inner pseudo layers
    float           m_maxCentroidDifference;            ///< The max difference (for merging) between cluster outer and inner centroids

    bool            m_shouldPerformGapCheck;            ///< Whether to check if clusters pass through detector gaps
    float           m_maxChi2ForGapCheck;               ///< The max chi2 to check whether clusters pass through detector gaps
};

//------------------------------------------------------------------------------------------------------------------------------------------

inline BrokenTracksAlgorithm::ClusterFitRelation::ClusterFitRelation(const pandora::Cluster *const pCluster, const pandora::ClusterFitResult &startFitResult,
        const pandora::ClusterFitResult &endFitResult) :
    m_isDefunct(false),
    m_pCluster(pCluster),
    m_startFitResult(startFitResult),
    m_endFitResult(endFitResult)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline const pandora::Cluster *BrokenTracksAlgorithm::ClusterFitRelation::GetCluster() const
{
    if (m_isDefunct)
        throw pandora::StatusCodeException(pandora::STATUS_CODE_NOT_ALLOWED);

    return m_pCluster;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline const pandora::ClusterFitResult &BrokenTracksAlgorithm::ClusterFitRelation::GetStartFitResult() const
{
    if (m_isDefunct)
        throw pandora::StatusCodeException(pandora::STATUS_CODE_NOT_ALLOWED);

    return m_startFitResult;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline const pandora::ClusterFitResult &BrokenTracksAlgorithm::ClusterFitRelation::GetEndFitResult() const
{
    if (m_isDefunct)
        throw pandora::StatusCodeException(pandora::STATUS_CODE_NOT_ALLOWED);

    return m_endFitResult;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void BrokenTracksAlgorithm::ClusterFitRelation::SetStartFitResult(const pandora::ClusterFitResult &startFitResult)
{
    m_startFitResult = startFitResult;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void BrokenTracksAlgorithm::ClusterFitRelation::SetEndFitResult(const pandora::ClusterFitResult &endFitResult)
{
    m_endFitResult = endFitResult;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline bool BrokenTracksAlgorithm::ClusterFitRelation::IsDefunct() const
{
    return m_isDefunct;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void BrokenTracksAlgorithm::ClusterFitRelation::SetAsDefunct()
{
    m_isDefunct = true;
}

} // namespace lc_content

#endif // #ifndef LC_BROKEN_TRACKS_ALGORITHM_H
