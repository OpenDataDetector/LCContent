/**
 *  @file   LCContent/include/LCUtility/KDTreeLinkerAlgoT.h
 * 
 *  @brief  Header file for the kd tree linker algo template class
 * 
 *  $Log: $
 */
#ifndef LC_KD_TREE_LINKER_ALGO_TEMPLATED_H
#define LC_KD_TREE_LINKER_ALGO_TEMPLATED_H

#include "LCUtility/KDTreeLinkerToolsT.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace lc_content
{

/**
 *  @brief  Flat implicit-median KDTree with exact pre-order range and branch-and-bound queries
 */
template <typename DATA, unsigned DIM = 2>
class KDTreeLinkerAlgo
{
public:
    /**
     *  @brief  Default constructor
     */
    KDTreeLinkerAlgo();

    /**
     *  @brief  Destructor calls clear
     */
    ~KDTreeLinkerAlgo();

    /**
     *  @brief  Build the KD tree from the "eltList" in the space defined by "region"
     * 
     *  @param  eltList
     *  @param  region
     */
    void build(std::vector<KDTreeNodeInfoT<DATA, DIM> > &eltList, const KDTreeBoxT<DIM> &region);

    /**
     *  @brief  Search in the KDTree for all points contained in the given searchBox
     *          in exact pre-order matching the recursive implementation
     * 
     *  @param  searchBox
     *  @param  resRecHitList
     */
    void search(const KDTreeBoxT<DIM> &searchBox, std::vector<KDTreeNodeInfoT<DATA, DIM> > &resRecHitList) const;

    /**
     *  @brief  Visit leaves inside searchBox in exact pre-order, stopping immediately when visitLeaf(node) returns false
     * 
     *  @param  searchBox
     *  @param  visitLeaf
     */
    template <typename Visitor>
    void searchUntil(const KDTreeBoxT<DIM> &searchBox, Visitor visitLeaf) const;

    /**
     *  @brief  Visit leaves inside searchBox in exact pre-order while pruning subtrees whose bounding box
     *          exceeds maxDist2Limit * 1.0001f + 1e-3f from queryPt (maxDist2Limit may shrink dynamically)
     * 
     *  @param  searchBox
     *  @param  queryPt
     *  @param  maxDist2Limit
     *  @param  visitLeaf
     */
    template <typename Visitor>
    void searchRadiusBox(const KDTreeBoxT<DIM> &searchBox, const float queryPt[DIM], float &maxDist2Limit, Visitor visitLeaf) const;

    /**
     *  @brief  findNearestNeighbour
     * 
     *  @param  point
     *  @param  result
     *  @param  distance
     */
    void findNearestNeighbour(const KDTreeNodeInfoT<DATA, DIM> &point, const KDTreeNodeInfoT<DATA, DIM> *&result, float &distance) const;

    /**
     *  @brief  Whether the tree is empty
     * 
     *  @return boolean
     */
    bool empty() const;

    /**
     *  @brief  Return the number of nodes + leaves in the tree (nElements == (size() + 1) / 2)
     * 
     *  @return the number of nodes + leaves in the tree
     */
    int size() const;

    /**
     *  @brief  Clear all allocated structures
     */
    void clear();

private:
    struct SearchFrame
    {
        int             low;
        int             high;
        int             depth;
        unsigned char   loMask;
        unsigned char   hiMask;
        unsigned char   interLoMask;
        unsigned char   interHiMask;
        unsigned char   isRoot;
    };

    struct RadiusFrame
    {
        int                 low;
        int                 high;
        int                 depth;
        unsigned char       loMask;
        unsigned char       hiMask;
        unsigned char       interLoMask;
        unsigned char       interHiMask;
        unsigned char       isFC;
        unsigned char       isRoot;
        KDTreeBoxT<DIM>     box;
    };

    /**
     *  @brief  Fast median search with Wirth algorithm in leaves_ between low and high indexes.
     */
    int medianSearch(int low, int high, int treeDepth);

    /**
     *  @brief  Recursive implicit-median builder.
     */
    void recBuild(int low, int high, int depth);

    /**
     *  @brief  Recursive nearest neighbour search on flat arrays.
     */
    void recNearestNeighbour(unsigned depth, int low, int high, const KDTreeNodeInfoT<DATA, DIM> &point,
        const KDTreeNodeInfoT<DATA, DIM> *&bestMatch, float &bestDist) const;

    /**
     *  @brief  Squared distance between two node infos.
     */
    float dist2(const KDTreeNodeInfoT<DATA, DIM> &a, const KDTreeNodeInfoT<DATA, DIM> &b) const;

    /**
     *  @brief  Squared distance from queryPt to an axis-aligned box.
     */
    static float pointBoxDistSq(const float queryPt[DIM], const KDTreeBoxT<DIM> &box);

    std::vector<KDTreeNodeInfoT<DATA, DIM> >    leaves_;
    std::vector<float>                          splitVals_;
    KDTreeBoxT<DIM>                             rootRegion_;
};

//------------------------------------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline KDTreeLinkerAlgo<DATA, DIM>::KDTreeLinkerAlgo()
{
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline KDTreeLinkerAlgo<DATA, DIM>::~KDTreeLinkerAlgo()
{
    this->clear();
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline void KDTreeLinkerAlgo<DATA, DIM>::build(std::vector<KDTreeNodeInfoT<DATA, DIM> > &eltList, const KDTreeBoxT<DIM> &region)
{
    leaves_.clear();
    splitVals_.clear();

    if (!eltList.empty())
    {
        rootRegion_ = region;
        if ((eltList.capacity() > 2 * eltList.size()) && (eltList.capacity() > 64))
        {
            leaves_.assign(eltList.begin(), eltList.end());
        }
        else
        {
            leaves_.swap(eltList);
        }

        const int nLeaves = static_cast<int>(leaves_.size());
        if (nLeaves >= 2)
        {
            splitVals_.resize(static_cast<size_t>(nLeaves), 0.f);
            this->recBuild(0, nLeaves, 0);
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline int KDTreeLinkerAlgo<DATA, DIM>::medianSearch(int low, int high, int treeDepth)
{
    const int nbrElts = high - low;
    int median = nbrElts / 2 - (1 - 1 * (nbrElts & 1));
    median += low;

    int l = low;
    int m = high - 1;

    while (l < m)
    {
        KDTreeNodeInfoT<DATA, DIM> elt = leaves_[median];
        int i = l;
        int j = m;

        do
        {
            const unsigned thedim = static_cast<unsigned>(treeDepth) % DIM;
            while (leaves_[i].dims[thedim] < elt.dims[thedim]) ++i;
            while (leaves_[j].dims[thedim] > elt.dims[thedim]) --j;

            if (i <= j)
            {
                std::swap(leaves_[i], leaves_[j]);
                i++;
                j--;
            }
        }
        while (i <= j);

        if (j < median) l = i;
        if (i > median) m = j;
    }

    return median;
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline void KDTreeLinkerAlgo<DATA, DIM>::recBuild(int low, int high, int depth)
{
    const int portionSize = high - low;
    if (portionSize <= 1)
        return;

    int medianId = this->medianSearch(low, high, depth);
    const unsigned thedim = static_cast<unsigned>(depth) % DIM;
    const float medianVal = leaves_[medianId].dims[thedim];

    ++depth;
    ++medianId;
    splitVals_[medianId] = medianVal;

    this->recBuild(low, medianId, depth);
    this->recBuild(medianId, high, depth);
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline void KDTreeLinkerAlgo<DATA, DIM>::search(const KDTreeBoxT<DIM> &trackBox, std::vector<KDTreeNodeInfoT<DATA, DIM> > &resRecHitList) const
{
    const int nLeaves = static_cast<int>(leaves_.size());
    if (0 == nLeaves)
        return;

    if (1 == nLeaves)
    {
        bool isInside = true;
        const KDTreeNodeInfoT<DATA, DIM> &leaf = leaves_[0];
        for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
        {
            const float thedim = leaf.dims[dimIdx];
            isInside = isInside && thedim >= trackBox.dimmin[dimIdx] && thedim <= trackBox.dimmax[dimIdx];
        }
        if (isInside)
            resRecHitList.push_back(leaf);
        return;
    }

    const unsigned fullMask = (1u << DIM) - 1u;
    unsigned rootLoMask = 0u;
    unsigned rootHiMask = 0u;
    unsigned rootInterLoMask = 0u;
    unsigned rootInterHiMask = 0u;

    for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
    {
        const unsigned bit = 1u << dimIdx;
        if (rootRegion_.dimmin[dimIdx] >= trackBox.dimmin[dimIdx]) rootLoMask |= bit;
        if (rootRegion_.dimmax[dimIdx] <= trackBox.dimmax[dimIdx]) rootHiMask |= bit;
        if (rootRegion_.dimmin[dimIdx] < trackBox.dimmax[dimIdx]) rootInterLoMask |= bit;
        if (rootRegion_.dimmax[dimIdx] > trackBox.dimmin[dimIdx]) rootInterHiMask |= bit;
    }

    SearchFrame stack[64];
    int sp = 0;
    stack[sp++] = {0, nLeaves, 0,
        static_cast<unsigned char>(rootLoMask),
        static_cast<unsigned char>(rootHiMask),
        static_cast<unsigned char>(rootInterLoMask),
        static_cast<unsigned char>(rootInterHiMask),
        1};

    while (sp > 0)
    {
        const SearchFrame cur = stack[--sp];

        if (!cur.isRoot)
        {
            if (static_cast<unsigned>(cur.loMask & cur.hiMask) == fullMask)
            {
                resRecHitList.insert(resRecHitList.end(), leaves_.begin() + cur.low, leaves_.begin() + cur.high);
                continue;
            }
            if (cur.high - cur.low == 1)
            {
                bool isInside = true;
                const KDTreeNodeInfoT<DATA, DIM> &leaf = leaves_[cur.low];
                for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
                {
                    const float thedim = leaf.dims[dimIdx];
                    isInside = isInside && thedim >= trackBox.dimmin[dimIdx] && thedim <= trackBox.dimmax[dimIdx];
                }
                if (isInside)
                    resRecHitList.push_back(leaf);
                continue;
            }
        }

        const int mid = cur.low + ((cur.high - cur.low + 1) >> 1);
        const unsigned splitDim = static_cast<unsigned>(cur.depth) % DIM;
        const float splitVal = splitVals_[mid];
        const unsigned bit = 1u << splitDim;

        const unsigned rLo = (splitVal >= trackBox.dimmin[splitDim]) ? (cur.loMask | bit) : (cur.loMask & ~bit);
        const unsigned rHi = cur.hiMask;
        const unsigned rILo = (splitVal < trackBox.dimmax[splitDim]) ? (cur.interLoMask | bit) : (cur.interLoMask & ~bit);
        const unsigned rIHi = cur.interHiMask;

        if (((rLo & rHi) == fullMask) || ((rILo & rIHi) == fullMask))
        {
            stack[sp++] = {mid, cur.high, cur.depth + 1,
                static_cast<unsigned char>(rLo),
                static_cast<unsigned char>(rHi),
                static_cast<unsigned char>(rILo),
                static_cast<unsigned char>(rIHi),
                0};
        }

        const unsigned lLo = cur.loMask;
        const unsigned lHi = (splitVal <= trackBox.dimmax[splitDim]) ? (cur.hiMask | bit) : (cur.hiMask & ~bit);
        const unsigned lILo = cur.interLoMask;
        const unsigned lIHi = (splitVal > trackBox.dimmin[splitDim]) ? (cur.interHiMask | bit) : (cur.interHiMask & ~bit);

        if (((lLo & lHi) == fullMask) || ((lILo & lIHi) == fullMask))
        {
            stack[sp++] = {cur.low, mid, cur.depth + 1,
                static_cast<unsigned char>(lLo),
                static_cast<unsigned char>(lHi),
                static_cast<unsigned char>(lILo),
                static_cast<unsigned char>(lIHi),
                0};
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
template <typename Visitor>
inline void KDTreeLinkerAlgo<DATA, DIM>::searchUntil(const KDTreeBoxT<DIM> &trackBox, Visitor visitLeaf) const
{
    const int nLeaves = static_cast<int>(leaves_.size());
    if (0 == nLeaves)
        return;

    if (1 == nLeaves)
    {
        bool isInside = true;
        const KDTreeNodeInfoT<DATA, DIM> &leaf = leaves_[0];
        for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
        {
            const float thedim = leaf.dims[dimIdx];
            isInside = isInside && thedim >= trackBox.dimmin[dimIdx] && thedim <= trackBox.dimmax[dimIdx];
        }
        if (isInside)
            (void) visitLeaf(leaf);
        return;
    }

    const unsigned fullMask = (1u << DIM) - 1u;
    unsigned rootLoMask = 0u;
    unsigned rootHiMask = 0u;
    unsigned rootInterLoMask = 0u;
    unsigned rootInterHiMask = 0u;

    for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
    {
        const unsigned bit = 1u << dimIdx;
        if (rootRegion_.dimmin[dimIdx] >= trackBox.dimmin[dimIdx]) rootLoMask |= bit;
        if (rootRegion_.dimmax[dimIdx] <= trackBox.dimmax[dimIdx]) rootHiMask |= bit;
        if (rootRegion_.dimmin[dimIdx] < trackBox.dimmax[dimIdx]) rootInterLoMask |= bit;
        if (rootRegion_.dimmax[dimIdx] > trackBox.dimmin[dimIdx]) rootInterHiMask |= bit;
    }

    SearchFrame stack[64];
    int sp = 0;
    stack[sp++] = {0, nLeaves, 0,
        static_cast<unsigned char>(rootLoMask),
        static_cast<unsigned char>(rootHiMask),
        static_cast<unsigned char>(rootInterLoMask),
        static_cast<unsigned char>(rootInterHiMask),
        1};

    while (sp > 0)
    {
        const SearchFrame cur = stack[--sp];

        if (!cur.isRoot)
        {
            if (static_cast<unsigned>(cur.loMask & cur.hiMask) == fullMask)
            {
                for (int idx = cur.low; idx < cur.high; ++idx)
                {
                    if (!visitLeaf(leaves_[idx]))
                        return;
                }
                continue;
            }
            if (cur.high - cur.low == 1)
            {
                bool isInside = true;
                const KDTreeNodeInfoT<DATA, DIM> &leaf = leaves_[cur.low];
                for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
                {
                    const float thedim = leaf.dims[dimIdx];
                    isInside = isInside && thedim >= trackBox.dimmin[dimIdx] && thedim <= trackBox.dimmax[dimIdx];
                }
                if (isInside && !visitLeaf(leaf))
                    return;
                continue;
            }
        }

        const int mid = cur.low + ((cur.high - cur.low + 1) >> 1);
        const unsigned splitDim = static_cast<unsigned>(cur.depth) % DIM;
        const float splitVal = splitVals_[mid];
        const unsigned bit = 1u << splitDim;

        const unsigned rLo = (splitVal >= trackBox.dimmin[splitDim]) ? (cur.loMask | bit) : (cur.loMask & ~bit);
        const unsigned rHi = cur.hiMask;
        const unsigned rILo = (splitVal < trackBox.dimmax[splitDim]) ? (cur.interLoMask | bit) : (cur.interLoMask & ~bit);
        const unsigned rIHi = cur.interHiMask;

        if (((rLo & rHi) == fullMask) || ((rILo & rIHi) == fullMask))
        {
            stack[sp++] = {mid, cur.high, cur.depth + 1,
                static_cast<unsigned char>(rLo),
                static_cast<unsigned char>(rHi),
                static_cast<unsigned char>(rILo),
                static_cast<unsigned char>(rIHi),
                0};
        }

        const unsigned lLo = cur.loMask;
        const unsigned lHi = (splitVal <= trackBox.dimmax[splitDim]) ? (cur.hiMask | bit) : (cur.hiMask & ~bit);
        const unsigned lILo = cur.interLoMask;
        const unsigned lIHi = (splitVal > trackBox.dimmin[splitDim]) ? (cur.interHiMask | bit) : (cur.interHiMask & ~bit);

        if (((lLo & lHi) == fullMask) || ((lILo & lIHi) == fullMask))
        {
            stack[sp++] = {cur.low, mid, cur.depth + 1,
                static_cast<unsigned char>(lLo),
                static_cast<unsigned char>(lHi),
                static_cast<unsigned char>(lILo),
                static_cast<unsigned char>(lIHi),
                0};
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline float KDTreeLinkerAlgo<DATA, DIM>::pointBoxDistSq(const float queryPt[DIM], const KDTreeBoxT<DIM> &box)
{
    float d2 = 0.f;
    for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
    {
        const float q = queryPt[dimIdx];
        if (q < box.dimmin[dimIdx])
        {
            const float diff = box.dimmin[dimIdx] - q;
            d2 += diff * diff;
        }
        else if (q > box.dimmax[dimIdx])
        {
            const float diff = q - box.dimmax[dimIdx];
            d2 += diff * diff;
        }
    }
    return d2;
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
template <typename Visitor>
inline void KDTreeLinkerAlgo<DATA, DIM>::searchRadiusBox(const KDTreeBoxT<DIM> &trackBox, const float queryPt[DIM],
    float &maxDist2Limit, Visitor visitLeaf) const
{
    const int nLeaves = static_cast<int>(leaves_.size());
    if (0 == nLeaves)
        return;

    if (1 == nLeaves)
    {
        bool isInside = true;
        const KDTreeNodeInfoT<DATA, DIM> &leaf = leaves_[0];
        for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
        {
            const float thedim = leaf.dims[dimIdx];
            isInside = isInside && thedim >= trackBox.dimmin[dimIdx] && thedim <= trackBox.dimmax[dimIdx];
        }
        if (isInside)
            visitLeaf(leaf);
        return;
    }

    const unsigned fullMask = (1u << DIM) - 1u;
    unsigned rootLoMask = 0u;
    unsigned rootHiMask = 0u;
    unsigned rootInterLoMask = 0u;
    unsigned rootInterHiMask = 0u;

    for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
    {
        const unsigned bit = 1u << dimIdx;
        if (rootRegion_.dimmin[dimIdx] >= trackBox.dimmin[dimIdx]) rootLoMask |= bit;
        if (rootRegion_.dimmax[dimIdx] <= trackBox.dimmax[dimIdx]) rootHiMask |= bit;
        if (rootRegion_.dimmin[dimIdx] < trackBox.dimmax[dimIdx]) rootInterLoMask |= bit;
        if (rootRegion_.dimmax[dimIdx] > trackBox.dimmin[dimIdx]) rootInterHiMask |= bit;
    }

    RadiusFrame stack[64];
    int sp = 0;
    stack[sp++] = {0, nLeaves, 0,
        static_cast<unsigned char>(rootLoMask),
        static_cast<unsigned char>(rootHiMask),
        static_cast<unsigned char>(rootInterLoMask),
        static_cast<unsigned char>(rootInterHiMask),
        0, 1, rootRegion_};

    while (sp > 0)
    {
        const RadiusFrame cur = stack[--sp];

        if (!cur.isRoot)
        {
            if (pointBoxDistSq(queryPt, cur.box) > (maxDist2Limit * 1.0001f + 1e-3f))
                continue;

            if (cur.isFC)
            {
                if ((cur.high - cur.low) <= 8)
                {
                    for (int idx = cur.low; idx < cur.high; ++idx)
                        visitLeaf(leaves_[idx]);
                    continue;
                }
            }
            else if ((cur.high - cur.low) == 1)
            {
                bool isInside = true;
                const KDTreeNodeInfoT<DATA, DIM> &leaf = leaves_[cur.low];
                for (unsigned dimIdx = 0; dimIdx < DIM; ++dimIdx)
                {
                    const float thedim = leaf.dims[dimIdx];
                    isInside = isInside && thedim >= trackBox.dimmin[dimIdx] && thedim <= trackBox.dimmax[dimIdx];
                }
                if (isInside)
                    visitLeaf(leaf);
                continue;
            }
        }

        const int mid = cur.low + ((cur.high - cur.low + 1) >> 1);
        const unsigned splitDim = static_cast<unsigned>(cur.depth) % DIM;
        const float splitVal = splitVals_[mid];
        const unsigned bit = 1u << splitDim;
        const float limitWithSlack = maxDist2Limit * 1.0001f + 1e-3f;

        const unsigned rLo = (splitVal >= trackBox.dimmin[splitDim]) ? (cur.loMask | bit) : (cur.loMask & ~bit);
        const unsigned rHi = cur.hiMask;
        const unsigned rILo = (splitVal < trackBox.dimmax[splitDim]) ? (cur.interLoMask | bit) : (cur.interLoMask & ~bit);
        const unsigned rIHi = cur.interHiMask;
        const unsigned char rFC = (cur.isFC || ((rLo & rHi) == fullMask)) ? 1 : 0;

        if (rFC || ((rILo & rIHi) == fullMask))
        {
            KDTreeBoxT<DIM> rightBox = cur.box;
            rightBox.dimmin[splitDim] = splitVal;
            if (!(pointBoxDistSq(queryPt, rightBox) > limitWithSlack))
            {
                stack[sp++] = {mid, cur.high, cur.depth + 1,
                    static_cast<unsigned char>(rLo),
                    static_cast<unsigned char>(rHi),
                    static_cast<unsigned char>(rILo),
                    static_cast<unsigned char>(rIHi),
                    rFC, 0, rightBox};
            }
        }

        const unsigned lLo = cur.loMask;
        const unsigned lHi = (splitVal <= trackBox.dimmax[splitDim]) ? (cur.hiMask | bit) : (cur.hiMask & ~bit);
        const unsigned lILo = cur.interLoMask;
        const unsigned lIHi = (splitVal > trackBox.dimmin[splitDim]) ? (cur.interHiMask | bit) : (cur.interHiMask & ~bit);
        const unsigned char lFC = (cur.isFC || ((lLo & lHi) == fullMask)) ? 1 : 0;

        if (lFC || ((lILo & lIHi) == fullMask))
        {
            KDTreeBoxT<DIM> leftBox = cur.box;
            leftBox.dimmax[splitDim] = splitVal;
            if (!(pointBoxDistSq(queryPt, leftBox) > limitWithSlack))
            {
                stack[sp++] = {cur.low, mid, cur.depth + 1,
                    static_cast<unsigned char>(lLo),
                    static_cast<unsigned char>(lHi),
                    static_cast<unsigned char>(lILo),
                    static_cast<unsigned char>(lIHi),
                    lFC, 0, leftBox};
            }
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline void KDTreeLinkerAlgo<DATA, DIM>::findNearestNeighbour(const KDTreeNodeInfoT<DATA, DIM> &point,
    const KDTreeNodeInfoT<DATA, DIM> *&result, float &distance) const
{
    result = nullptr;
    distance = std::numeric_limits<float>::max();

    if (!leaves_.empty())
    {
        const KDTreeNodeInfoT<DATA, DIM> *bestMatch = nullptr;
        this->recNearestNeighbour(0, 0, static_cast<int>(leaves_.size()), point, bestMatch, distance);

        if (distance != std::numeric_limits<float>::max())
        {
            result = bestMatch;
            distance = std::sqrt(distance);
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline void KDTreeLinkerAlgo<DATA, DIM>::recNearestNeighbour(unsigned int depth, int low, int high,
    const KDTreeNodeInfoT<DATA, DIM> &point, const KDTreeNodeInfoT<DATA, DIM> *&bestMatch, float &bestDist) const
{
    if ((high - low) == 1)
    {
        const float d2 = this->dist2(point, leaves_[low]);
        if (d2 < bestDist)
        {
            bestDist = d2;
            bestMatch = &leaves_[low];
        }
        return;
    }

    const unsigned int currentDim = depth % DIM;
    const int mid = low + ((high - low + 1) >> 1);
    const float distToAxis = point.dims[currentDim] - splitVals_[mid];

    if (distToAxis < 0.f)
    {
        this->recNearestNeighbour(depth + 1, low, mid, point, bestMatch, bestDist);
        if (bestDist > (distToAxis * distToAxis))
            this->recNearestNeighbour(depth + 1, mid, high, point, bestMatch, bestDist);
    }
    else
    {
        this->recNearestNeighbour(depth + 1, mid, high, point, bestMatch, bestDist);
        if (bestDist > (distToAxis * distToAxis))
            this->recNearestNeighbour(depth + 1, low, mid, point, bestMatch, bestDist);
    }
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline float KDTreeLinkerAlgo<DATA, DIM>::dist2(const KDTreeNodeInfoT<DATA, DIM> &a, const KDTreeNodeInfoT<DATA, DIM> &b) const
{
    double d = 0.;

    for (unsigned i = 0; i < DIM; ++i)
    {
        const double diff = a.dims[i] - b.dims[i];
        d += diff * diff;
    }

    return static_cast<float>(d);
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline bool KDTreeLinkerAlgo<DATA, DIM>::empty() const
{
    return leaves_.empty();
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline int KDTreeLinkerAlgo<DATA, DIM>::size() const
{
    return leaves_.empty() ? 0 : static_cast<int>(2 * leaves_.size() - 1);
}

//------------------------------------------------------------------------------------------------------------------------------------------

template <typename DATA, unsigned DIM>
inline void KDTreeLinkerAlgo<DATA, DIM>::clear()
{
    std::vector<KDTreeNodeInfoT<DATA, DIM> >().swap(leaves_);
    std::vector<float>().swap(splitVals_);
}

} // namespace lc_content

#endif // LC_KD_TREE_LINKER_ALGO_TEMPLATED_H
