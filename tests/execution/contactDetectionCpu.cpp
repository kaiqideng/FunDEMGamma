/// @file contactDetectionCpu.cpp
#include "ContactDetectionCases.h"

int main()
{
    using namespace fundem;
    for (int result : {test::checkSphereDetection(), test::checkCellBoundaries(), test::checkLevelSetDetection()})
    {
        if (result != 0)
        {
            return test::reportDetectionResult(result);
        }
    }

    GeometryStorage storage;
    test::addDetectionGrids(storage);
    const auto& grid = storage.geometry(1);
    int corners[8]{};
    Vec3 nodeOffset;
    if (!findLevelSetCell(corners, nodeOffset, {2.625, -2.75, 5.125}, grid.gridOrigin(), grid.gridNodeCountsPerAxis(),
                          grid.gridSpacing(), grid.inverseGridSpacing()))
    {
        return test::reportDetectionResult(__LINE__);
    }
    Real distances[8];
    for (int cornerIndex = 0; cornerIndex < 8; ++cornerIndex)
    {
        distances[cornerIndex] = storage.signedDistance(1, corners[cornerIndex]).value();
    }
    return test::reportDetectionResult(test::checkTrilinearContact(nodeOffset, distances, grid.inverseGridSpacing()));
}
