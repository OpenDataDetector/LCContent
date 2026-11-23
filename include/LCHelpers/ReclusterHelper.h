/**
 *  @file   LCContent/include/LCHelpers/ReclusterHelper.h
 * 
 *  @brief  Header file for the recluster helper class.
 * 
 *  $Log: $
 */
#ifndef LC_RECLUSTER_HELPER_H
#define LC_RECLUSTER_HELPER_H 1

#include "Pandora/PandoraInputTypes.h"
#include "Pandora/PandoraInternal.h"

#include "Objects/CaloHit.h"
#include "Objects/Cluster.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace lc_content
{

/**
 *  @brief  Exact collision-free post-clustering partition cache for deduplicating identical reclustering trials
 */
class ReclusterPartitionCache
{
public:
    struct TrialOutcome
    {
        uint64_t    m_hash;
        uint32_t    m_offset;
        uint32_t    m_length;
        float       m_reclusterChi2;
        bool        m_hasChi2ForHalt;
    };

    void Reset()
    {
        m_arena.clear();
        m_outcomes.clear();
    }

    const TrialOutcome *FindOrInsert(const pandora::ClusterList *const pReclusterList, std::size_t &outTrialIdx)
    {
        m_scratch.clear();
        m_scratch.push_back(static_cast<uintptr_t>(pReclusterList->size()));

        for (const pandora::Cluster *const pCluster : *pReclusterList)
        {
            const pandora::Track *const pSeed(pCluster->IsTrackSeeded() ? pCluster->GetTrackSeed() : nullptr);
            m_scratch.push_back(reinterpret_cast<uintptr_t>(pSeed));
            const uintptr_t counts((static_cast<uintptr_t>(pCluster->GetNCaloHits()) << 32) |
                                   static_cast<uintptr_t>(pCluster->GetNIsolatedCaloHits()));
            m_scratch.push_back(counts);

            const pandora::OrderedCaloHitList &ohl(pCluster->GetOrderedCaloHitList());
            for (pandora::OrderedCaloHitList::const_iterator lIter = ohl.begin(), lIterEnd = ohl.end(); lIter != lIterEnd; ++lIter)
            {
                for (const pandora::CaloHit *const pHit : *lIter->second)
                    m_scratch.push_back(reinterpret_cast<uintptr_t>(pHit));
            }

            const pandora::CaloHitList &isoList(pCluster->GetIsolatedCaloHitList());
            for (const pandora::CaloHit *const pIsoHit : isoList)
                m_scratch.push_back(reinterpret_cast<uintptr_t>(pIsoHit));
        }

        const uintptr_t *const data(m_scratch.data());
        const std::size_t len(m_scratch.size());
        uint64_t h(14695981039346656037ULL ^ static_cast<uint64_t>(len));
        for (std::size_t i = 0; i < len; ++i)
        {
            uint64_t x(static_cast<uint64_t>(data[i]));
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            h ^= x;
            h *= 1099511628211ULL;
        }

        for (std::size_t k = 0, kEnd = m_outcomes.size(); k < kEnd; ++k)
        {
            const TrialOutcome &prev(m_outcomes[k]);
            if ((prev.m_hash == h) && (prev.m_length == static_cast<uint32_t>(len)))
            {
                if (0 == std::memcmp(m_arena.data() + prev.m_offset, data, len * sizeof(uintptr_t)))
                    return &prev;
            }
        }

        const uint32_t off(static_cast<uint32_t>(m_arena.size()));
        m_arena.insert(m_arena.end(), data, data + len);
        outTrialIdx = m_outcomes.size();
        m_outcomes.push_back(TrialOutcome{h, off, static_cast<uint32_t>(len), 0.f, false});
        return nullptr;
    }

    void RecordHaltChi2(const std::size_t trialIdx, const float reclusterChi2)
    {
        m_outcomes[trialIdx].m_reclusterChi2 = reclusterChi2;
        m_outcomes[trialIdx].m_hasChi2ForHalt = true;
    }

private:
    std::vector<uintptr_t>      m_arena;
    std::vector<uintptr_t>      m_scratch;
    std::vector<TrialOutcome>   m_outcomes;
};

/**
 *  @brief  ReclusterResult class
 */
class ReclusterResult
{
public:
    /**
     *  @brief  Get the total chi value for the suitability of all track/cluster associations
     * 
     *  @return the total chi value
     */
    float GetChi() const;

    /**
     *  @brief  Get the total chi2 value for the suitability of all track/cluster associations
     * 
     *  @return the total chi2 value
     */
    float GetChi2() const;

    /**
     *  @brief  Get the chi per degree of freedom value for suitability of track/cluster associations
     * 
     *  @return the chi per degree of freedom value
     */
    float GetChiPerDof() const;

    /**
     *  @brief  Get the chi2 per degree of freedom value for suitability of track/cluster associations
     * 
     *  @return the chi2 per degree of freedom value
     */
    float GetChi2PerDof() const;

    /**
     *  @brief  Get the total hadronic energy in clusters that have no track associations
     * 
     *  @return the total hadronic energy in clusters that have no track associations
     */
    float GetUnassociatedEnergy() const;

    /**
     *  @brief  Get the minimum energy of a cluster associated with a track
     * 
     *  @return the minimum energy of a cluster associated with a track
     */
    float GetMinTrackAssociationEnergy() const;

    /**
     *  @brief  Get the number of excess track-cluster associations
     * 
     *  @return the number of excess track-cluster associations
     */
    unsigned int GetNExcessTrackAssociations() const;

    /**
     *  @brief  Set the total chi value for the suitability of all track/cluster associations
     * 
     *  @param  chi the total chi value
     */
    void SetChi(float chi);

    /**
     *  @brief  Set the total chi2 value for the suitability of all track/cluster associations
     * 
     *  @param  chi the total chi2 value
     */
    void SetChi2(float chi2);

    /**
     *  @brief  Set the chi per degree of freedom value for suitability of track/cluster associations
     * 
     *  @param  chiPerDof the chi per degree of freedom value
     */
    void SetChiPerDof(float chiPerDof);

    /**
     *  @brief  Set the chi2 per degree of freedom value for suitability of track/cluster associations
     * 
     *  @param  chi2PerDof the chi2 per degree of freedom value
     */
    void SetChi2PerDof(float chi2PerDof);

    /**
     *  @brief  Set the total hadronic energy in clusters that have no track associations
     * 
     *  @param  unassociatedEnergy the total hadronic energy in clusters that have no track associations
     */
    void SetUnassociatedEnergy(float unassociatedEnergy);

    /**
     *  @brief  Set the minimum energy of a cluster associated with a track
     * 
     *  @param  minTrackAssociationEnergy the minimum energy of a cluster associated with a track
     */
    void SetMinTrackAssociationEnergy(float minTrackAssociationEnergy);

    /**
     *  @brief  Set the number of excess track-cluster associations
     * 
     *  @param  nExcessTrackAssociations the number of excess track-cluster associations
     */
    void SetNExcessTrackAssociations(unsigned int nExcessTrackAssociations);

private:
    pandora::InputFloat     m_chi;                          ///< Total chi value for the suitability of all track/cluster associations
    pandora::InputFloat     m_chi2;                         ///< Total chi2 value for the suitability of all track/cluster associations
    pandora::InputFloat     m_chiPerDof;                    ///< Chi per degree of freedom value for suitability of track/cluster associations
    pandora::InputFloat     m_chi2PerDof;                   ///< Chi2 per degree of freedom value for suitability of track/cluster associations
    pandora::InputFloat     m_unassociatedEnergy;           ///< Total hadronic energy in clusters that have no track associations
    pandora::InputFloat     m_minTrackAssociationEnergy;    ///< Minimum energy of a cluster associated with a track
    pandora::InputUInt      m_nExcessTrackAssociations;     ///< Number of excess track-cluster associations
};

//------------------------------------------------------------------------------------------------------------------------------------------

/**
 *  @brief  ReclusterHelper class
 */
class ReclusterHelper
{
public:
    /**
     *  @brief  Evaluate the compatibility of a cluster with its associated tracks. Reclustering can be used to split up a
     *          cluster and produce more favourable track/cluster matches.
     *
     *  @param  pandora the associated pandora instance
     *  @param  pCluster address of the cluster
     *  @param  trackList address of the list of tracks associated with the cluster
     * 
     *  @return the chi value for the suitability of the track/cluster associations
     */
    static float GetTrackClusterCompatibility(const pandora::Pandora &pandora, const pandora::Cluster *const pCluster,
        const pandora::TrackList &trackList);

    /**
     *  @brief  Evaluate the compatibility of a cluster with its associated tracks. Reclustering can be used to split up a
     *          cluster and produce more favourable track/cluster matches.
     * 
     *  @param  pandora the associated pandora instance
     *  @param  clusterEnergy the cluster energy
     *  @param  trackEnergy the sum of the energies of the associated tracks
     * 
     *  @return the chi value for the suitability of the track/cluster associations
     */
    static float GetTrackClusterCompatibility(const pandora::Pandora &pandora, const float clusterEnergy, const float trackEnergy);

    /**
     *  @brief  Extract recluster results, indicating suitability of recluster candidates as a replacement for the original clusters
     * 
     *  @param  pandora the associated pandora instance
     *  @param  pReclusterCandidatesList address of the recluster candidates list
     *  @param  reclusterResult to receive the recluster results
     */
    static pandora::StatusCode ExtractReclusterResults(const pandora::Pandora &pandora, const pandora::ClusterList *const pReclusterCandidatesList,
        ReclusterResult &reclusterResult);
};

//------------------------------------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------------------------------------

inline float ReclusterResult::GetChi() const
{
    return m_chi.Get();
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline float ReclusterResult::GetChi2() const
{
    return m_chi2.Get();
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline float ReclusterResult::GetChiPerDof() const
{
    return m_chiPerDof.Get();
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline float ReclusterResult::GetChi2PerDof() const
{
    return m_chi2PerDof.Get();
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline float ReclusterResult::GetUnassociatedEnergy() const
{
    return m_unassociatedEnergy.Get();
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline float ReclusterResult::GetMinTrackAssociationEnergy() const
{
    return m_minTrackAssociationEnergy.Get();
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline unsigned int ReclusterResult::GetNExcessTrackAssociations() const
{
    return m_nExcessTrackAssociations.Get();
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void ReclusterResult::SetChi(float chi)
{
    m_chi = chi;
    if (!m_chi.IsInitialized())
        throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void ReclusterResult::SetChi2(float chi2)
{
    m_chi2 = chi2;
    if (!m_chi2.IsInitialized())
        throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void ReclusterResult::SetChiPerDof(float chiPerDof)
{
    m_chiPerDof = chiPerDof;
    if (!m_chiPerDof.IsInitialized())
        throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void ReclusterResult::SetChi2PerDof(float chi2PerDof)
{
    m_chi2PerDof = chi2PerDof;
    if (!m_chi2PerDof.IsInitialized())
        throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void ReclusterResult::SetUnassociatedEnergy(float unassociatedEnergy)
{
    m_unassociatedEnergy = unassociatedEnergy;
    if (!m_unassociatedEnergy.IsInitialized())
        throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void ReclusterResult::SetMinTrackAssociationEnergy(float minTrackAssociationEnergy)
{
    m_minTrackAssociationEnergy = minTrackAssociationEnergy;
    if (!m_minTrackAssociationEnergy.IsInitialized())
        throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);
}

//------------------------------------------------------------------------------------------------------------------------------------------

inline void ReclusterResult::SetNExcessTrackAssociations(unsigned int nExcessTrackAssociations)
{
    m_nExcessTrackAssociations = nExcessTrackAssociations;
    if (!m_nExcessTrackAssociations.IsInitialized())
        throw pandora::StatusCodeException(pandora::STATUS_CODE_INVALID_PARAMETER);
}

} // namespace lc_content

#endif // #ifndef LC_RECLUSTER_HELPER_H
