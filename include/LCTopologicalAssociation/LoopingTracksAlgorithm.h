/**
 *  @file   LCContent/include/LCTopologicalAssociation/LoopingTracksAlgorithm.h
 * 
 *  @brief  Header file for the looping tracks algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_LOOPING_TRACKS_ALGORITHM_H
#define LC_LOOPING_TRACKS_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include "Helpers/ClusterFitHelper.h"

#include <cstdint>
#include <vector>

namespace lc_content
{

/**
 *  @brief  LoopingTracksAlgorithm class
 */
class LoopingTracksAlgorithm : public pandora::Algorithm
{
public:
    /**
     *  @brief Default constructor
     */
    LoopingTracksAlgorithm();

private:
    struct FastLoopingRelation
    {
        const pandora::Cluster     *m_pCluster;
        pandora::ClusterFitResult   m_fitResult;
        unsigned int                m_outerLayer;
        pandora::CartesianVector    m_outerCentroid;
        const pandora::CaloHitList *m_pOuterHits;
        float                       m_outerRadius;
        float                       m_mipFraction;
        bool                        m_isFine;
        bool                        m_isDefunct;

        FastLoopingRelation() :
            m_pCluster(nullptr),
            m_outerLayer(0U),
            m_outerCentroid(0.f, 0.f, 0.f),
            m_pOuterHits(nullptr),
            m_outerRadius(0.f),
            m_mipFraction(0.f),
            m_isFine(false),
            m_isDefunct(true)
        {
        }
    };

    struct LoopingFilter
    {
        unsigned int    outerLayer;
        uint8_t         isDefunct;
    };

    struct LoopBucketItem
    {
        uint32_t        jAndFine;
        float           ox;
        float           oy;
        float           oz;
        float           outerRad;
        float           dx;
        float           dy;
        float           dz;
    };

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    /**
     *  @brief  ClusterFitRelation class
     */
    class ClusterFitRelation
    {
    public:
        ClusterFitRelation(const pandora::Cluster *const pCluster, const pandora::ClusterFitResult &clusterFitResult);
        const pandora::Cluster *GetCluster() const;
        const pandora::ClusterFitResult &GetClusterFitResult() const;
        void SetClusterFitResult(const pandora::ClusterFitResult &clusterFitResult);
        bool IsDefunct() const;
        void SetAsDefunct();

    private:
        bool                        m_isDefunct;
        const pandora::Cluster     *m_pCluster;
        pandora::ClusterFitResult   m_clusterFitResult;
    };

    typedef std::vector<ClusterFitRelation *> ClusterFitRelationList;

    float GetClosestDistanceBetweenOuterLayerHits(const pandora::Cluster *const pClusterI, const pandora::Cluster *const pClusterJ) const;

    pandora::ClusterVector                      m_clusterVector;
    std::vector<FastLoopingRelation>            m_relations;
    std::vector<LoopingFilter>                  m_filters;
    std::vector<std::vector<LoopBucketItem> >   m_outerLayerBuckets;
    std::vector<uint32_t>                       m_candJ;

    unsigned int    m_nLayersToFit;                     ///< The number of occupied pseudolayers to use in fit to the end of the cluster
    float           m_fitChi2Cut;                       ///< The chi2 cut to apply to fit results

    float           m_canMergeMinMipFraction;           ///< The minimum mip fraction for clusters (flagged as photons) to be merged
    float           m_canMergeMaxRms;                   ///< The maximum all hit fit rms for clusters (flagged as photons) to be merged

    unsigned int    m_minHitsInCluster;                 ///< Min number of calo hits in cluster
    unsigned int    m_minOccupiedLayersInCluster;       ///< Min number of occupied layers in cluster

    unsigned int    m_maxOuterLayerDifference;          ///< The maximum difference (for merging) between cluster outer pseudo layers
    float           m_maxCentroidDifference;            ///< The maximum difference (for merging) between cluster outer layer centroids

    float           m_fitDirectionDotProductCutFine;    ///< Fine granularity cut on max value of dot product between cluster fit directions
    float           m_fitDirectionDotProductCutCoarse;  ///< Coarse granularity cut on max value of dot product between cluster fit directions

    float           m_closestHitDistanceCutFine;        ///< Fine granularity cut on distance between cluster hits in outermost pseudolayers
    float           m_closestHitDistanceCutCoarse;      ///< Coarse granularity cut on distance between cluster hits in outermost pseudolayers

    float           m_fitResultsClosestApproachCutFine; ///< Fine granularity cut on closest distance of approach between two cluster fits
    float           m_fitResultsClosestApproachCutCoarse; ///< Coarse granularity cut on closest distance of approach between two cluster fits

    unsigned int    m_nGoodFeaturesForClusterMerge;     ///< Number of identified "good features" required to merge fine granularity clusters

    float           m_goodFeaturesMaxFitDotProduct;     ///< Max dot product between cluster fit directions for good feature
    float           m_goodFeaturesMaxFitApproach;       ///< Max distance of closest approach between cluster fit results for good feature
    unsigned int    m_goodFeaturesMaxLayerDifference;   ///< Max difference between cluster outer pseudo layers for good feature
    float           m_goodFeaturesMinMipFraction;       ///< Min cluster mip fraction for good feature
};

//------------------------------------------------------------------------------------------------------------------------------------------

inline LoopingTracksAlgorithm::ClusterFitRelation::ClusterFitRelation(const pandora::Cluster *const pCluster, const pandora::ClusterFitResult &clusterFitResult) :
    m_isDefunct(false),
    m_pCluster(pCluster),
    m_clusterFitResult(clusterFitResult)
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline const pandora::Cluster *LoopingTracksAlgorithm::ClusterFitRelation::GetCluster() const
{
    if (m_isDefunct)
        throw pandora::StatusCodeException(pandora::STATUS_CODE_NOT_ALLOWED);

    return m_pCluster;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline const pandora::ClusterFitResult &LoopingTracksAlgorithm::ClusterFitRelation::GetClusterFitResult() const
{
    if (m_isDefunct)
        throw pandora::StatusCodeException(pandora::STATUS_CODE_NOT_ALLOWED);

    return m_clusterFitResult;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void LoopingTracksAlgorithm::ClusterFitRelation::SetClusterFitResult(const pandora::ClusterFitResult &clusterFitResult)
{
    m_clusterFitResult = clusterFitResult;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline bool LoopingTracksAlgorithm::ClusterFitRelation::IsDefunct() const
{
    return m_isDefunct;
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void LoopingTracksAlgorithm::ClusterFitRelation::SetAsDefunct()
{
    m_isDefunct = true;
}

} // namespace lc_content

#endif // #ifndef LC_LOOPING_TRACKS_ALGORITHM_H
