/// @file bondParticlePairBoundsCpu.cpp
#include "interaction/types/Bond.h"
#include "math/Vec3.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <cstdio>
#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <tuple>

int main()
{
    using namespace fundem;
    SphereStorage spheres(3);
    LevelSetParticleStorage levelSets(2);
    Bond bond;
    bond.setParticlePair(spheres, levelSets, {1, 2, 3}, Vec3::unitY(), 2, 1);
    if (bond.pairType() != Bond::PairType::SphereLevelSet || bond.masterParticleIndex() != 2 ||
        bond.slaveParticleIndex() != 1)
    {
        std::fprintf(stderr, "Valid last row of each particle storage was not bound\n");
        return 1;
    }
    const Bond original = bond;
    const auto isPairRejected = [&](
        const auto& particleTables,
        int masterIndex,
        int slaveIndex,
        std::string_view invalidEndpoint)
    {
        try
        {
            std::apply([&](const auto&... tables)
            {
                bond.setParticlePair(tables..., {}, Vec3::unitX(), masterIndex, slaveIndex);
            }, particleTables);
        }
        catch (const std::out_of_range& error)
        {
            return std::string_view(error.what()).find(invalidEndpoint) != std::string_view::npos &&
                bond.pairType() == original.pairType() &&
                bond.masterParticleIndex() == original.masterParticleIndex() &&
                bond.slaveParticleIndex() == original.slaveParticleIndex() &&
                bond.referenceMidpoint() == original.referenceMidpoint() && bond.referenceNormal() == original.referenceNormal() &&
                bond.masterEndpointLocalPosition() == original.masterEndpointLocalPosition() &&
                bond.slaveEndpointLocalPosition() == original.slaveEndpointLocalPosition();
        }
        return false;
    };

    for (const int invalidSphereIndex : {-1, 3})
    {
        if (!isPairRejected(std::tie(spheres), invalidSphereIndex, 0, "master") ||
            !isPairRejected(std::tie(spheres), 0, invalidSphereIndex, "slave") ||
            !isPairRejected(std::tie(spheres, levelSets), invalidSphereIndex, 0, "master"))
        {
            std::fprintf(stderr, "Invalid sphere index %d was accepted or changed the bond\n", invalidSphereIndex);
            return 1;
        }
    }
    for (const int invalidLevelSetIndex : {-1, 2})
    {
        if (!isPairRejected(std::tie(levelSets), invalidLevelSetIndex, 0, "master") ||
            !isPairRejected(std::tie(levelSets), 0, invalidLevelSetIndex, "slave") ||
            !isPairRejected(std::tie(spheres, levelSets), 0, invalidLevelSetIndex, "slave"))
        {
            std::fprintf(stderr, "Invalid level-set index %d was accepted or changed the bond\n", invalidLevelSetIndex);
            return 1;
        }
    }
}
