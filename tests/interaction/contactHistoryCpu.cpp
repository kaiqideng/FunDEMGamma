/// @file contactHistoryCpu.cpp
#include "interaction/types/LevelSetContact.h"
#include "interaction/types/LevelSetContactHistory.h"
#include "interaction/types/SphereRelatedContact.h"
#include "interaction/types/SphereRelatedContactHistory.h"
#include "math/Vec3.h"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace
{
    using namespace fundem;

    void require(bool condition, const char* description)
    {
        if (!condition)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    void checkSphereHistory()
    {
        SphereRelatedContact previous;
        SphereRelatedContactHistory history;
        require(history.slaveParticleIndex() == -1 && history.slidingSpringDeformation() == Vec3{} &&
                history.rollingSpringDeformation() == Vec3{} && history.torsionalSpringDeformation() == Vec3{} &&
                !history.tryRestore(previous), "unassigned sphere history");

        previous.setParticleIndices(1, 7);
        previous.setSlidingSpringDeformation({1, 2, 3});
        previous.setRollingSpringDeformation({4, 5, 6});
        previous.setTorsionalSpringDeformation(-2 * Vec3::unitZ());
        previous.setNormal(Vec3::unitZ());
        history.capture(previous);
        previous.setSlidingSpringDeformation({});
        require(history.slaveParticleIndex() == 7 && history.slidingSpringDeformation() == Vec3{1, 2, 3},
                "sphere history owns its captured values");

        SphereRelatedContact current;
        current.setParticleIndices(1, 8);
        current.setRollingSpringDeformation(Vec3::unitZ());
        require(!history.tryRestore(current) && current.slidingSpringDeformation() == Vec3{} &&
                current.rollingSpringDeformation() == Vec3::unitZ() && current.torsionalSpringDeformation() == Vec3{},
                "unmatched sphere keeps its spring state");
        current.setParticleIndices(1, 7);
        current.setNormal(Vec3::unitZ());
        current.setOverlap(0.125);
        current.setRollingElasticEnergy(11);
        require(history.tryRestore(current) && current.slidingSpringDeformation() == Vec3{1, 2, 3} &&
                current.rollingSpringDeformation() == Vec3{4, 5, 6} &&
                current.torsionalSpringDeformation() == -2 * Vec3::unitZ() &&
                current.overlap() == 0.125 && current.rollingElasticEnergy() == 11, "sphere restores only springs");
    }

    void checkLevelSetHistory()
    {
        std::array<LevelSetContactHistory, 2> histories{};
        std::array<int, 2> historyEndOffsets{};
        LevelSetContact previous;
        require(histories[0].slaveParticleIndex() == -1 && histories[0].tangentialSpringDeformation() == Vec3{} &&
                !histories[0].tryRestore(previous), "unassigned nodal history");

        const std::array<Vec3, 2> nodeDeformations{Vec3::unitX(), Vec3::unitY()};
        previous.setParticleIndices(2, 5);
        for (int globalSurfaceNodeIndex = 0; globalSurfaceNodeIndex < 2; ++globalSurfaceNodeIndex)
        {
            previous.setGlobalSurfaceNodeIndex(globalSurfaceNodeIndex);
            previous.setTangentialSpringDeformation(nodeDeformations[globalSurfaceNodeIndex]);
            histories[globalSurfaceNodeIndex].capture(previous);
            historyEndOffsets[globalSurfaceNodeIndex] = globalSurfaceNodeIndex + 1;
        }
        LevelSetContact current;
        current.setArea(0.25);
        current.setTangentialElasticEnergy(3);
        for (int globalSurfaceNodeIndex = 0; globalSurfaceNodeIndex < 2; ++globalSurfaceNodeIndex)
        {
            current.setParticleIndices(2, 5);
            current.setGlobalSurfaceNodeIndex(globalSurfaceNodeIndex);
            const int beginOffset = globalSurfaceNodeIndex == 0 ? 0 : historyEndOffsets[globalSurfaceNodeIndex - 1];
            const int endOffset = historyEndOffsets[globalSurfaceNodeIndex];
            require(endOffset == beginOffset + 1 && histories[beginOffset].tryRestore(current) &&
                        current.tangentialSpringDeformation() == nodeDeformations[globalSurfaceNodeIndex] &&
                        current.area() == 0.25 && current.tangentialElasticEnergy() == 3 &&
                        current.globalSurfaceNodeIndex() == globalSurfaceNodeIndex,
                    "nodal history within the selected owner range");
        }
        current.setParticleIndices(2, 9);
        require(!histories[1].tryRestore(current) && current.tangentialSpringDeformation() == Vec3::unitY(),
                "unmatched nodal contact keeps its spring state");
    }
}

int main()
{
    checkSphereHistory();
    checkLevelSetHistory();
}
