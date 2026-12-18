/// @file SPHFastStartData.h
#pragma once

#include "math/Mat3.h"
#include "sph/SPHTypes.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace fundem
{
    /// Ordered membership of one native relation, with one final offset after its source rows.
    struct SPHFastStartRelation
    {
        std::vector<std::size_t> offsets;
        std::vector<std::size_t> neighbors;
    };

    /// Native fluid values in their current native row order.
    struct SPHFastStartFluidRow
    {
        std::size_t originalId{};
        Vec3 position{};
        Vec3 velocity{};
        Vec3 displacement{};
        Vec3 force{};
        Vec3 forcePrior{};
        Vec3 gravityForce{};
        Vec3 previousGravityForce{};
        Vec3 viscousForce{};
        Vec3 previousViscousForce{};
        Real mass{};
        Real density{};
        Real pressure{};
        Real volume{};
        Real referenceVolume{};
        Real compression{};
        Real compressionRate{};
        Mat3 linearCorrectionMatrix{};
        Vec3 previousSurfaceTensionForce{}; ///< Contribution already included in forcePrior.
    };

    /// Native wall kinematics and force contributions in one fixed or moving group's row order.
    struct SPHFastStartWallRow
    {
        Vec3 position{};
        Vec3 normal{};
        Vec3 velocity{};
        Vec3 acceleration{};
        Vec3 force{};
        Vec3 forcePrior{};
        Vec3 pressureForce{};
        Vec3 previousPressureForce{};
        Vec3 viscousForce{};
        Vec3 previousViscousForce{};
    };

    struct SPHFastStartWallGroup
    {
        std::vector<SPHFastStartWallRow> rows;
        SPHFastStartRelation fluidToWall;
        SPHFastStartRelation wallToFluid;
    };

    /// Timing and load reference points of a prepared step that has not yet executed.
    struct SPHFastStartPendingAcousticStep
    {
        Real startTime{};
        Real endTime{};
        Real dt{};
        std::vector<Vec3> ownerTorqueCenters;
    };

    /// Complete native SPH state at a completed DEM endpoint.
    struct SPHBackendFastStartData
    {
        FluidConfig config;
        std::vector<FluidJet> jets; ///< Inlet order and schedule on the continuous native clock.
        FluidProperties properties;
        Vec3 gravity{};
        std::vector<WallSample> wallSamples;
        std::vector<WallMotion> initialWallMotions;
        std::vector<SPHFastStartFluidRow> fluid;
        SPHFastStartWallGroup fixedWall;
        SPHFastStartWallGroup movingWall;
        SPHFastStartRelation innerRelation;
        SPHCouplingResult published;
        std::optional<SPHFastStartPendingAcousticStep> pending;
        Real nativeTime{};
        Real advectionTimeStep{};
        Real advectionElapsed{};
        std::size_t advectionStepIndex{};
    };
} // namespace fundem
