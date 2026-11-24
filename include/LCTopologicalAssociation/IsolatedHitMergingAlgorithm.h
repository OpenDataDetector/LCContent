/**
 *  @file   LCContent/include/LCTopologicalAssociation/IsolatedHitMergingAlgorithm.h
 * 
 *  @brief  Header file for the isolated hit merging algorithm class.
 * 
 *  $Log: $
 */
#ifndef LC_ISOLATED_HIT_MERGING_ALGORITHM_H
#define LC_ISOLATED_HIT_MERGING_ALGORITHM_H 1

#include "Pandora/Algorithm.h"

#include "Objects/CartesianVector.h"

#include <cstdint>
#include <vector>

namespace lc_content
{

/**
 *  @brief  IsolatedHitMergingAlgorithm class
 */
class IsolatedHitMergingAlgorithm : public pandora::Algorithm
{
public:
    /**
     *  @brief Default constructor
     */
    IsolatedHitMergingAlgorithm();

private:
    struct HostClusterRecord
    {
        const pandora::Cluster     *pCluster;
        float                       minX;
        float                       minY;
        float                       minZ;
        float                       maxX;
        float                       maxY;
        float                       maxZ;
        pandora::CartesianVector    initialDir;
        float                       initialDirMagSq;
        uint32_t                    centroidOffset;
        uint32_t                    centroidCount;
        unsigned int                nCaloHits;
        uint8_t                     inInputList;
        uint8_t                     centroidsReady;

        HostClusterRecord() :
            pCluster(nullptr),
            minX(0.f),
            minY(0.f),
            minZ(0.f),
            maxX(0.f),
            maxY(0.f),
            maxZ(0.f),
            initialDir(0.f, 0.f, 0.f),
            initialDirMagSq(0.f),
            centroidOffset(0u),
            centroidCount(0u),
            nCaloHits(0u),
            inInputList(0u),
            centroidsReady(0u)
        {
        }
    };

    pandora::StatusCode Run();
    pandora::StatusCode ReadSettings(const pandora::TiXmlHandle xmlHandle);

    void EnsureHostCentroids(HostClusterRecord &hInfo);

    /**
     *  @brief  Get closest distance between a specified calo hit and a non-isolated hit in a specified cluster
     * 
     *  @param  pCluster address of the cluster
     *  @param  pCaloHit address of the calo hit
     * 
     *  @return The closest distance between the calo hit and a non-isolated hit in the cluster
     */
    float GetDistanceToHit(const pandora::Cluster *const pCluster, const pandora::CaloHit *const pCaloHit) const;

    pandora::ClusterVector                  m_clusterVector;
    pandora::CaloHitVector                  m_availableIsolatedHits;
    std::vector<HostClusterRecord>          m_hostInfos;
    std::vector<pandora::CartesianVector>   m_centroidsPool;
    std::vector<std::vector<uint32_t> >     m_gridCells;
    std::vector<uint32_t>                   m_touchedGridCells;

    bool                    m_shouldUseCurrentClusterList;  ///< Whether to use clusters from the current list in the algorithm
    pandora::StringVector   m_additionalClusterListNames;   ///< Additional cluster lists from which to consider clusters

    unsigned int            m_minHitsInCluster;             ///< Min number of hits allowed in a cluster - smaller clusters will be split up
    float                   m_maxRecombinationDistance;     ///< Max distance between calo hit and cluster to allow addition of hit
    float                   m_minCosOpeningAngle;           ///< Min cos(angle) between hit and cluster directions to allow addition of hit
};

} // namespace lc_content

#endif // #ifndef LC_ISOLATED_HIT_MERGING_ALGORITHM_H
