/// @file contactDetectionCpu.cpp
#include "ContactDetectionCases.h"

int main()
{
    using namespace fundem;
    for (int result : {test::checkSphereDetection(), test::checkSdfCellBoundaries(), test::checkLevelSetDetection()})
    {
        if (result != 0)
        {
            return test::reportDetectionResult(result);
        }
    }

    GeometryStorage storage;
    test::addDetectionSdfGrids(storage);
    const auto& sampledGeometry = storage.geometry(1);
    int sdfCornerNodeIndices[8]{};
    Vec3 nearestSdfGridNodeOffset;
    if (!findSdfInterpolationCell(sdfCornerNodeIndices,
                                  nearestSdfGridNodeOffset,
                                  {2.625, -2.75, 5.125},
                                  sampledGeometry.gridOrigin(),
                                  sampledGeometry.gridNodeCountsPerAxis(),
                                  sampledGeometry.gridSpacing(),
                                  sampledGeometry.inverseGridSpacing()))
    {
        return test::reportDetectionResult(__LINE__);
    }
    Real sdfCornerSignedDistances[8];
    for (int sdfCornerIndex = 0; sdfCornerIndex < 8; ++sdfCornerIndex)
    {
        sdfCornerSignedDistances[sdfCornerIndex] =
            storage.signedDistance(1, sdfCornerNodeIndices[sdfCornerIndex]);
    }
    return test::reportDetectionResult(test::checkTrilinearContact(
        nearestSdfGridNodeOffset, sdfCornerSignedDistances, sampledGeometry.inverseGridSpacing()));
}
