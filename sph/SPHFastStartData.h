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
        std::vector<std::size_t> offsets_;
        std::vector<std::size_t> neighbors_;
    };

    /// Native fluid values in their current native row order.
    struct SPHFastStartFluidRow
    {
        std::size_t originalId_{};
        Vec3 position_{};
        Vec3 velocity_{};
        Vec3 displacement_{};
        Vec3 force_{};
        Vec3 forcePrior_{};
        Vec3 gravityForce_{};
        Vec3 previousGravityForce_{};
        Vec3 viscousForce_{};
        Vec3 previousViscousForce_{};
        Real mass_{};
        Real density_{};
        Real pressure_{};
        Real volume_{};
        Real referenceVolume_{};
        Real compression_{};
        Real compressionRate_{};
        Mat3 linearCorrectionMatrix_{};
        Vec3 previousSurfaceTensionForce_{}; ///< Contribution already included in forcePrior_.
    };

    /// Native wall kinematics and force contributions in one fixed or moving group's row order.
    struct SPHFastStartWallRow
    {
        Vec3 position_{};
        Vec3 normal_{};
        Vec3 velocity_{};
        Vec3 acceleration_{};
        Vec3 force_{};
        Vec3 forcePrior_{};
        Vec3 pressureForce_{};
        Vec3 previousPressureForce_{};
        Vec3 viscousForce_{};
        Vec3 previousViscousForce_{};
    };

    struct SPHFastStartWallGroup
    {
        std::vector<SPHFastStartWallRow> rows_;
        SPHFastStartRelation fluidToWall_;
        SPHFastStartRelation wallToFluid_;
    };

    /// Timing and load reference points of a prepared step that has not yet executed.
    struct SPHFastStartPendingAcousticStep
    {
        Real startTime_{};
        Real endTime_{};
        Real dt_{};
        std::vector<Vec3> ownerTorqueCenters_;
    };

    /// Complete native SPH state at a completed DEM endpoint.
    struct SPHBackendFastStartData
    {
        FluidConfig config_;
        std::vector<FluidJet> jets_; ///< Inlet order and schedule on the continuous native clock.
        FluidProperties properties_;
        Vec3 gravity_{};
        std::vector<WallSample> wallSamples_;
        std::vector<WallMotion> initialWallMotions_;
        std::vector<SPHFastStartFluidRow> fluid_;
        SPHFastStartWallGroup fixedWall_;
        SPHFastStartWallGroup movingWall_;
        SPHFastStartRelation innerRelation_;
        SPHCouplingResult published_;
        std::optional<SPHFastStartPendingAcousticStep> pending_;
        Real nativeTime_{};
        Real advectionTimeStep_{};
        Real advectionElapsed_{};
        std::size_t advectionStepIndex_{};
    };
} // namespace fundem
