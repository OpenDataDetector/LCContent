/**
 *  @file   LCContent/include/LCUtility/CaloHitPreparationAlgorithm.h
 * 
 *  @brief  Header file for the calo hit preparation algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_CALO_HIT_PREPARATION_ALGORITHM_H
#define LC_CALO_HIT_PREPARATION_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include <vector>

namespace lc_content
{

template<typename, unsigned int> class KDTreeLinkerAlgo;
template<typename, unsigned int> class KDTreeNodeInfoT;

//------------------------------------------------------------------------------------------------------------------------------------------

/**
 *  @brief  CaloHitPreparationAlgorithm class
 */
class CaloHitPreparationAlgorithm : public pandora::Algorithm
{
public:
    typedef KDTreeLinkerAlgo<const pandora::CaloHit*, 4> HitKDTree4D;
    typedef KDTreeNodeInfoT<const pandora::CaloHit*, 4> HitKDNode4D;
    typedef KDTreeLinkerAlgo<const pandora::CaloHit*, 3> HitKDTree3D;
    typedef KDTreeNodeInfoT<const pandora::CaloHit*, 3> HitKDNode3D;

    /**
     *  @brief Default constructor
     */
    CaloHitPreparationAlgorithm();

    /**
     * @brief Destructor
     */
    ~CaloHitPreparationAlgorithm();

private:
    pandora::StatusCode Run();

    /**
     *  @brief  Initialize per-layer 3D kd-trees of the input hits to the preparation alg.
     * 
     *  @param  hitsByLayer -- the pseudolayer-partitioned calorimeter hit vectors
     */
    void InitializeKDTree(const std::vector<pandora::CaloHitVector> &hitsByLayer);

    /**
     *  @brief  Calculate calo hit properties for a particular calo hit, through comparison with an ordered list of other hits.
     * 
     *  @param  pCaloHit the calo hit
     */
    void CalculateCaloHitProperties(const pandora::CaloHit *const pCaloHit);

    /**
     *  @brief  Count number of "nearby" hits using the isolation scheme, stopping once maxCountNeeded is reached
     * 
     *  @param  searchLayer the pseudolayer to search in
     *  @param  pCaloHit the calo hit
     *  @param  maxCountNeeded early-exit count threshold
     * 
     *  @return the number of nearby hits (capped at maxCountNeeded)
     */
    unsigned int IsolationCountNearbyHits(unsigned int searchLayer, const pandora::CaloHit *const pCaloHit, unsigned int maxCountNeeded);

    /**
     *  @brief  Count number of "nearby" hits using the mip identification scheme, stopping once m_mipMaxNearbyHits + 1 is reached
     * 
     *  @param  searchLayer the pseudolayer to search in
     *  @param  pCaloHit the calo hit
     * 
     *  @return the number of nearby hits (capped at m_mipMaxNearbyHits + 1)
     */
    unsigned int MipCountNearbyHits(unsigned int searchLayer, const pandora::CaloHit *const pCaloHit);

    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    float           m_caloHitMaxSeparation2;            ///< Max separation to consider associations between hits, units mm (used squared)
    float           m_isolationCaloHitMaxSeparation2;   ///< Max separation considered when identifying isolated hits, units mm (used squared)

    unsigned int    m_isolationNLayers;                 ///< Number of adjacent layers to use in isolation calculation
    float           m_isolationCutDistanceFine2;        ///< Fine granularity isolation cut distance, units mm (used squared)
    float           m_isolationCutDistanceCoarse2;      ///< Coarse granularity isolation cut distance, units mm (used squared)
    float           m_isolationSearchSafetyFactor;      ///< Safety factor, applied to isolation cut distance, to define kd-tree search region
    unsigned int    m_isolationMaxNearbyHits;           ///< Max number of "nearby" hits for a hit to be considered isolated

    float           m_mipLikeMipCut;                    ///< Mip equivalent energy cut for hit to be flagged as possible mip
    unsigned int    m_mipNCellsForNearbyHit;            ///< Separation (in calo cells) for hits to be declared "nearby"
    unsigned int    m_mipMaxNearbyHits;                 ///< Max number of "nearby" hits for hit to be flagged as possible mip

    std::vector<HitKDTree3D>    m_layerKdTrees;         ///< Per-pseudolayer 3D kd-trees in x,y,z (cleared at end of Run)
    signed char                 m_isFineGranularity[16];///< Per-HitType granularity cache within Run
};

} // namespace lc_content

#endif // #ifndef LC_CALO_HIT_PREPARATION_ALGORITHM_H
