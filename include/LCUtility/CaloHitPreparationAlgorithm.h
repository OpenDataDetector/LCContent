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

#include "LCUtility/KDTreeLinkerAlgoT.h"

#include <cstdint>
#include <vector>

namespace lc_content
{

/**
 *  @brief  CaloHitPreparationAlgorithm class
 */
class CaloHitPreparationAlgorithm : public pandora::Algorithm
{
public:
    typedef KDTreeLinkerAlgo<const pandora::CaloHit*, 4> HitKDTree4D;
    typedef KDTreeNodeInfoT<const pandora::CaloHit*, 4> HitKDNode4D;
    typedef KDTreeLinkerAlgo<uint32_t, 3> HitKDTree3D;
    typedef KDTreeNodeInfoT<uint32_t, 3> HitKDNode3D;

    /**
     *  @brief Default constructor
     */
    CaloHitPreparationAlgorithm();

    /**
     * @brief Destructor
     */
    ~CaloHitPreparationAlgorithm();

private:
    struct LayerHitEntry
    {
        float                   x;
        float                   y;
        float                   z;
        float                   posMagSq;
        float                   cellScale;
        float                   mipEnergy;
        int16_t                 gx;
        int16_t                 gy;
        int16_t                 gz;
        uint8_t                 isBarrel;
        uint8_t                 isMuon;
        uint8_t                 isDigital;
        uint8_t                 isFine;
        int32_t                 nextInBucket;
        const pandora::CaloHit *pCaloHit;
    };

    struct LayerGrid
    {
        std::vector<LayerHitEntry>  hits;
        std::vector<int32_t>        bucketHeads;
        uint32_t                    hashMask;
        uint8_t                     kdTreeBuilt;

        LayerGrid() : hashMask(0u), kdTreeBuilt(0u) {}
    };

    pandora::StatusCode Run();

    void InitializeLayerGrids(const unsigned int maxLayer);
    void EnsureLayerKDTree(const unsigned int layer) const;

    void CalculateCaloHitProperties(const unsigned int pseudoLayer, const uint32_t selfLocalIdx,
        const LayerHitEntry &hitEntry);

    template <bool IsSameLayer>
    unsigned int IsolationCountNearbyHits(const unsigned int searchLayer, const uint32_t selfLocalIdx,
        const pandora::CartesianVector &positionVector, const float positionMagnitudeSquared,
        const float isolationCutDistanceSquared, const float searchDistance, const KDTreeCube &searchRegionIso,
        const unsigned int maxCountNeeded) const;

    unsigned int MipCountNearbyHits(const unsigned int searchLayer, const uint32_t selfLocalIdx,
        const LayerHitEntry &hitEntry) const;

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

    float                               m_mipSearchDistance;
    float                               m_isoSearchDistanceFine;
    float                               m_isoSearchDistanceCoarse;
    unsigned int                        m_activeLayers;
    pandora::CaloHitVector              m_inputHits;
    pandora::CaloHitVector              m_sortedHits;
    std::vector<unsigned int>           m_layerCounts;
    std::vector<pandora::CaloHitVector> m_hitsByLayer;
    std::vector<LayerGrid>              m_layerGrids;
    mutable std::vector<HitKDNode3D>    m_layerNodes;
    mutable std::vector<HitKDTree3D>    m_layerKdTrees;
    signed char                         m_isFineGranularity[16];
};

} // namespace lc_content

#endif // #ifndef LC_CALO_HIT_PREPARATION_ALGORITHM_H
