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
    struct HitProps
    {
        const pandora::CaloHit *pCaloHit;
        float                   posMagSq;
        float                   cellScale;
        float                   mipEnergy;
        uint8_t                 isBarrel;
        uint8_t                 isMuon;
        uint8_t                 isDigital;
        uint8_t                 isFine;
    };

    struct RawInputHit
    {
        float       x;
        float       y;
        float       z;
        uint32_t    pseudoLayer;
        HitProps    props;
    };

    struct BuildHitScratch
    {
        uint32_t    rawIdx;
        uint32_t    cellId;
    };

    struct CellInfo
    {
        int16_t     gx;
        int16_t     gy;
        int16_t     gz;
        uint16_t    sameNbrCount;
        uint32_t    start;
        uint32_t    end;
        uint32_t    sameNbrOffset;
    };

    struct CellHashSlot
    {
        uint64_t    key;
        uint32_t    cellId;
        uint32_t    pad;
    };

    struct NbrCellSpan
    {
        int16_t     gx;
        int16_t     gy;
        int16_t     gz;
        int16_t     pad;
        uint32_t    start;
        uint32_t    end;
    };

    struct AdjLayerNbrCache
    {
        NbrCellSpan spans[27];
        int8_t      count;
    };

    struct LayerGrid
    {
        std::vector<float>              hx;
        std::vector<float>              hy;
        std::vector<float>              hz;
        std::vector<HitProps>           props;
        std::vector<CellInfo>           cells;
        std::vector<CellHashSlot>       cellHash;
        mutable std::vector<NbrCellSpan> sameNbrPool;
        uint32_t                        hashMask;
        float                           cellSize;
        float                           invCellSize;

        LayerGrid() : hashMask(0u), cellSize(100.f), invCellSize(0.01f) {}

        int32_t FindCell(const int16_t gx, const int16_t gy, const int16_t gz) const;
        void EnsureSameLayerNbrs(const uint32_t cellId) const;
    };

    pandora::StatusCode Run();

    void InitializeLayerGrids(const unsigned int maxLayer);

    void ProcessCellHits(const unsigned int pseudoLayer, const uint32_t cellId);

    unsigned int IsolationCountSameLayer(const unsigned int searchLayer, const uint32_t queryCellId, const uint32_t selfLocalIdx,
        const int16_t gxLo, const int16_t gxHi, const int16_t gyLo, const int16_t gyHi, const int16_t gzLo, const int16_t gzHi,
        const pandora::CartesianVector &positionVector, const float positionMagnitudeSquared,
        const float isolationCutDistanceSquared, const KDTreeCube &searchRegionIso,
        const unsigned int maxCountNeeded) const;

    unsigned int IsolationCountAdjLayer(const unsigned int searchLayer, const int16_t cx0, const int16_t cy0, const int16_t cz0,
        const int16_t gxLo, const int16_t gxHi, const int16_t gyLo, const int16_t gyHi, const int16_t gzLo, const int16_t gzHi,
        AdjLayerNbrCache *const pAdjCache, const pandora::CartesianVector &positionVector, const float positionMagnitudeSquared,
        const float isolationCutDistanceSquared, const KDTreeCube &searchRegionIso,
        const unsigned int maxCountNeeded) const;

    unsigned int MipCountNearbyHits(const unsigned int searchLayer, const uint32_t queryCellId, const uint32_t selfLocalIdx,
        const float qx, const float qy, const float qz, const HitProps &hitProps) const;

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
    pandora::CaloHitVector              m_sortedHits;
    std::vector<RawInputHit>            m_rawHitInfos;
    std::vector<uint32_t>               m_radixA;
    std::vector<uint32_t>               m_radixB;
    std::vector<unsigned int>           m_layerCounts;
    std::vector<std::vector<uint32_t> > m_rawIdxByLayer;
    std::vector<LayerGrid>              m_layerGrids;
    std::vector<BuildHitScratch>        m_buildScratch;
    std::vector<uint32_t>               m_cellWriteCursors;
    signed char                         m_isFineGranularity[16];
};

} // namespace lc_content

#endif // #ifndef LC_CALO_HIT_PREPARATION_ALGORITHM_H
