/// @file GeometryInput.cpp
#include "GeometryInput.h"

#include <utility>

namespace fundem
{
    const Vec3& GeometryInput::gridOrigin() const noexcept
    {
        return gridOrigin_;
    }

    const FixedArray<int, 3>& GeometryInput::gridNodeCountsPerAxis() const noexcept
    {
        return gridNodeCountsPerAxis_;
    }

    Real GeometryInput::gridSpacing() const noexcept
    {
        return gridSpacing_;
    }

    LevelSetVerletEnvelopeAxis GeometryInput::verletEnvelopeAxis() const noexcept
    {
        return verletEnvelopeAxis_;
    }

    Real GeometryInput::volume() const noexcept
    {
        return volume_;
    }

    const Mat3& GeometryInput::unitDensityInertiaTensor() const noexcept
    {
        return unitDensityInertiaTensor_;
    }

    const std::vector<SignedDistance>& GeometryInput::signedDistances() const noexcept
    {
        return signedDistances_;
    }

    const std::vector<SurfaceNode>& GeometryInput::surfaceNodes() const noexcept
    {
        return surfaceNodes_;
    }

    const std::vector<SurfaceTriangle>& GeometryInput::surfaceTriangles() const noexcept
    {
        return surfaceTriangles_;
    }

    void GeometryInput::setGrid(
        const Vec3& gridOrigin,
        const FixedArray<int, 3>& gridNodeCountsPerAxis,
        Real gridSpacing) noexcept
    {
        gridOrigin_ = gridOrigin;
        gridNodeCountsPerAxis_ = gridNodeCountsPerAxis;
        gridSpacing_ = gridSpacing;
    }

    void GeometryInput::setVerletEnvelopeAxis(LevelSetVerletEnvelopeAxis axis) noexcept
    {
        verletEnvelopeAxis_ = axis;
    }

    void GeometryInput::setVolume(Real volume) noexcept
    {
        volume_ = volume;
    }

    void GeometryInput::setUnitDensityInertiaTensor(const Mat3& unitDensityInertiaTensor) noexcept
    {
        unitDensityInertiaTensor_ = unitDensityInertiaTensor;
    }

    void GeometryInput::setSignedDistances(std::vector<SignedDistance> signedDistances) noexcept
    {
        signedDistances_ = std::move(signedDistances);
    }

    void GeometryInput::setSurfaceNodes(std::vector<SurfaceNode> surfaceNodes) noexcept
    {
        surfaceNodes_ = std::move(surfaceNodes);
    }

    void GeometryInput::setSurfaceTriangles(std::vector<SurfaceTriangle> surfaceTriangles) noexcept
    {
        surfaceTriangles_ = std::move(surfaceTriangles);
    }
} // namespace fundem
