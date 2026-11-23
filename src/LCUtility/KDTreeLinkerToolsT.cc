/**
 *  @file   LCContent/src/LCUtility/KDTreeLinkerToolsT.cc
 * 
 *  @brief  Implementation of the kd tree linker tools template class
 * 
 *  $Log: $
 */

#include "LCUtility/KDTreeLinkerToolsT.h"

namespace lc_content
{

template<>
KDTreeCube fill_and_bound_3d_kd_tree<const pandora::Track>(const pandora::Algorithm *const /*caller*/,
    const typename pandora::ManagedObjectContainer<const pandora::Track>::Type &points,
    std::vector<KDTreeNodeInfoT<const pandora::Track*, 3> > &nodes, bool passthru)
{
    std::array<float, 3> minpos{ {0.f, 0.f, 0.f} }, maxpos{ {0.f, 0.f, 0.f} };

    if (passthru)
        nodes.reserve(nodes.size() + points.size());

    unsigned i = 0;

    for (const pandora::Track *const point : points)
    {
        if (!passthru && !point->CanFormPfo())
            continue;

        const pandora::CartesianVector &pos = kdtree_type_adaptor<const pandora::Track>::position(point);
        nodes.emplace_back(point, pos.GetX(), pos.GetY(), pos.GetZ());

        if (0 == i)
        {
            minpos[0] = pos.GetX(); minpos[1] = pos.GetY(); minpos[2] = pos.GetZ();
            maxpos[0] = pos.GetX(); maxpos[1] = pos.GetY(); maxpos[2] = pos.GetZ();
        }
        else
        {
            minpos[0] = std::min(pos.GetX(), minpos[0]);
            minpos[1] = std::min(pos.GetY(), minpos[1]);
            minpos[2] = std::min(pos.GetZ(), minpos[2]);
            maxpos[0] = std::max(pos.GetX(), maxpos[0]);
            maxpos[1] = std::max(pos.GetY(), maxpos[1]);
            maxpos[2] = std::max(pos.GetZ(), maxpos[2]);
        }

        ++i;
    }

    return KDTreeCube(minpos[0], maxpos[0], minpos[1], maxpos[1], minpos[2], maxpos[2]);
}

//------------------------------------------------------------------------------------------------------------------------------------------

KDTreeTesseract fill_and_bound_4d_kd_tree(const pandora::Algorithm *const caller, const pandora::CaloHitList &points,
    std::vector<KDTreeNodeInfoT<const pandora::CaloHit*, 4> > &nodes, bool passthru)
{
    std::array<float, 4> minpos{ {0.f, 0.f, 0.f, 0.f} }, maxpos{ {0.f, 0.f, 0.f, 0.f} };

    if (passthru)
        nodes.reserve(nodes.size() + points.size());

    unsigned i = 0;

    for (const pandora::CaloHit *const point : points)
    {
        if (!passthru && !PandoraContentApi::IsAvailable(*caller, point))
            continue;

        const pandora::CartesianVector &pos = kdtree_type_adaptor<const pandora::CaloHit>::position(point);
        const float layer = static_cast<float>(point->GetPseudoLayer());
        nodes.emplace_back(point, pos.GetX(), pos.GetY(), pos.GetZ(), layer);

        if (0 == i)
        {
            minpos[0] = pos.GetX(); minpos[1] = pos.GetY(); minpos[2] = pos.GetZ(); minpos[3] = layer;
            maxpos[0] = pos.GetX(); maxpos[1] = pos.GetY(); maxpos[2] = pos.GetZ(); maxpos[3] = layer;
        }
        else
        {
            minpos[0] = std::min(pos.GetX(), minpos[0]);
            minpos[1] = std::min(pos.GetY(), minpos[1]);
            minpos[2] = std::min(pos.GetZ(), minpos[2]);
            minpos[3] = std::min(layer, minpos[3]);
            maxpos[0] = std::max(pos.GetX(), maxpos[0]);
            maxpos[1] = std::max(pos.GetY(), maxpos[1]);
            maxpos[2] = std::max(pos.GetZ(), maxpos[2]);
            maxpos[3] = std::max(layer, maxpos[3]);
        }

        ++i;
    }

    return KDTreeTesseract(minpos[0], maxpos[0], minpos[1], maxpos[1], minpos[2], maxpos[2], minpos[3], maxpos[3]);
}

} // namespace lc_content
