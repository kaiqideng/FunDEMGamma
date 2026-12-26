/// @file checkpoint.h
/// Input validation and native checkpoint columns, including ordered neighbor rows.
#pragma once

#include "nativeParticles.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace fundem::detail
{
    inline SPH::Vecd toNativeCheckpointValue(const Vec3& value)
    {
        return toSphinxsysVector(value);
    }
    inline Vec3 fromNativeCheckpointValue(const SPH::Vecd& value)
    {
        return fromSphinxsysVector(value);
    }
    inline SPH::Real toNativeCheckpointValue(Real value)
    {
        return value;
    }
    inline Real fromNativeCheckpointValue(SPH::Real value)
    {
        return value;
    }
    inline SPH::UnsignedInt toNativeCheckpointValue(std::size_t value)
    {
        return static_cast<SPH::UnsignedInt>(value);
    }
    inline std::size_t fromNativeCheckpointValue(SPH::UnsignedInt value)
    {
        return value;
    }

    inline SPH::Matd toNativeCheckpointValue(const Mat3& value)
    {
        SPH::Matd result;
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
                result(row, column) = value(row, column);
            }
        }
        return result;
    }

    inline Mat3 fromNativeCheckpointValue(const SPH::Matd& value)
    {
        return {value(0, 0),
                value(0, 1),
                value(0, 2),
                value(1, 0),
                value(1, 1),
                value(1, 2),
                value(2, 0),
                value(2, 1),
                value(2, 2)};
    }

    /// Captures one typed native particle field in its existing row order.
    /// @tparam t_row Saved fluid or wall row.
    /// @tparam t_value Stored member type.
    template <class t_row, class t_value>
    inline void captureCheckpointColumn(std::vector<t_row>& rows,
                                        SPH::BaseParticles& particles,
                                        const char* name,
                                        t_value t_row::*member)
    {
        using NativeValue = decltype(toNativeCheckpointValue(std::declval<t_value>()));
        auto* variable = particles.getVariableByName<NativeValue>(name);
#if FUNDEMGAMMA_SPH_HAS_GPU
        // The native method leaves host-only fields untouched.
        variable->prepareForOutput(GpuExecutionPolicy{});
#endif
        const auto* source = variable->Data();
        for (std::size_t row = 0; row < rows.size(); ++row)
        {
            rows[row].*member = fromNativeCheckpointValue(source[row]);
        }
    }

    /// Restore a native field and synchronize it only if its device storage already exists.
    /// @tparam t_policy Execution policy of the destination body.
    /// @tparam t_row Saved fluid or wall row.
    /// @tparam t_value Type of the restored member.
    template <class t_policy, class t_row, class t_value>
    inline void restoreCheckpointColumn(SPH::BaseParticles& particles,
                                        const std::vector<t_row>& rows,
                                        t_policy policy,
                                        const char* name,
                                        t_value t_row::*member,
                                        std::size_t firstRow = 0)
    {
        using NativeValue = decltype(toNativeCheckpointValue(std::declval<t_value>()));
        auto* variable = particles.getVariableByName<NativeValue>(name);
        auto* destination = variable->Data();
        for (std::size_t row = 0; row < rows.size(); ++row)
        {
            destination[firstRow + row] = toNativeCheckpointValue(rows[row].*member);
        }
        variable->finalizeLoadIn(policy);
    }

    /// Enumerate the native fluid fields registered for the selected physical model.
    /// @tparam t_visit Receives the native field name and its saved row member.
    template <class t_visit>
    inline void visitFluidCheckpointColumns(t_visit visit, KernelCorrection correction, bool hasSurfaceTension)
    {
        using Row = SPHFastStartFluidRow;
        visit("OriginalID", &Row::originalId_);
        visit("Position", &Row::position_);
        visit("Velocity", &Row::velocity_);
        visit("Displacement", &Row::displacement_);
        visit("Force", &Row::force_);
        visit("ForcePrior", &Row::forcePrior_);
        visit("GravityForceCK", &Row::gravityForce_);
        visit("PreviousGravityForceCK", &Row::previousGravityForce_);
        visit("ViscousForce", &Row::viscousForce_);
        visit("PreviousViscousForce", &Row::previousViscousForce_);
        if (hasSurfaceTension)
        {
            visit("PreviousSurfaceTensionForce", &Row::previousSurfaceTensionForce_);
        }
        visit("Mass", &Row::mass_);
        visit("Density", &Row::density_);
        visit("Pressure", &Row::pressure_);
        visit("VolumetricMeasure", &Row::volume_);
        visit("VolumetricMeasureRef", &Row::referenceVolume_);
        visit("Compression", &Row::compression_);
        visit("CompressionRate", &Row::compressionRate_);
        if (correction == KernelCorrection::Linear)
        {
            visit("LinearCorrectionMatrix", &Row::linearCorrectionMatrix_);
        }
    }

    /// Enumerate the wall fields shared by both wall groups.
    /// @tparam t_visit Receives the native field name and its saved row member.
    template <class t_visit>
    inline void visitWallCheckpointColumns(t_visit visit)
    {
        using Row = SPHFastStartWallRow;
        visit("Position", &Row::position_);
        visit("NormalDirection", &Row::normal_);
        visit("Velocity", &Row::velocity_);
        visit("Acceleration", &Row::acceleration_);
        visit("Force", &Row::force_);
        visit("ForcePrior", &Row::forcePrior_);
        visit("PressureForceFromFluid", &Row::pressureForce_);
        visit("PreviousPressureForceFromFluid", &Row::previousPressureForce_);
        visit("ViscousForceFromFluid", &Row::viscousForce_);
        visit("PreviousViscousForceFromFluid", &Row::previousViscousForce_);
    }

    /// Captures the active portion of the native relation's ordered compressed rows.
    /// @tparam t_relation Inner or fluid-wall relation.
    template <class t_relation>
    inline void captureCheckpointRelation(SPHFastStartRelation& saved,
                                          t_relation& relation,
                                          std::size_t sourceCount,
                                          bool keepNeighbors)
    {
        // The next advection update will rebuild these rows. Keep the archive's CSR shape.
        if (!keepNeighbors)
        {
            saved.offsets_.assign(sourceCount + 1, 0);
            saved.neighbors_.clear();
            return;
        }
#if FUNDEMGAMMA_SPH_HAS_GPU
        relation.dvParticleOffset()->prepareForOutput(GpuExecutionPolicy{});
        relation.dvNeighborIndex()->prepareForOutput(GpuExecutionPolicy{});
#endif
        const auto* offsets = relation.dvParticleOffset()->Data();
        const auto* neighbors = relation.dvNeighborIndex()->Data();
        saved.offsets_.assign(offsets, offsets + sourceCount + 1);
        saved.neighbors_.assign(neighbors, neighbors + saved.offsets_.back());
    }

    /// Restores validated compressed rows and refreshes native views if the indices reallocate.
    /// @tparam t_relation Inner or contact relation.
    /// @tparam t_policy Execution policy used to allocate the neighbor index column.
    template <class t_relation, class t_policy>
    inline void restoreCheckpointRelation(t_relation& relation, const SPHFastStartRelation& saved, t_policy policy)
    {
        auto* indices = relation.dvNeighborIndex();
        if (saved.neighbors_.size() > indices->getSize())
        {
            // CK reallocates an existing device delegate. A fresh relation can still be lazy.
            indices->DelegatedData(policy);
            indices->reallocateData(policy, static_cast<SPH::UnsignedInt>(saved.neighbors_.size()));
            relation.resetComputingKernelUpdated();
        }
        std::copy(saved.offsets_.begin(), saved.offsets_.end(), relation.dvParticleOffset()->Data());
        std::copy(saved.neighbors_.begin(), saved.neighbors_.end(), indices->Data());
        relation.dvParticleOffset()->finalizeLoadIn(policy);
        indices->finalizeLoadIn(policy);
    }

    inline void validateWallMotions(const std::vector<WallMotion>& motions)
    {
        for (const auto& motion : motions)
        {
            const Real orientationNorm = normSquared(motion.orientation_);
            if (!isFinite(motion.position_) || !isFinite(orientationNorm) ||
                std::abs(orientationNorm - 1) > k_unitTolerance || !isFinite(motion.linearVelocity_) ||
                !isFinite(motion.angularVelocity_) || !isFinite(motion.linearAcceleration_) ||
                !isFinite(motion.angularAcceleration_))
            {
                throw std::invalid_argument("Invalid world kinematics for a SPHinXsys wall owner.");
            }
        }
    }

    inline void
    requireMatchingProperties(const FluidProperties& actual, const FluidProperties& expected, std::size_t particleIndex)
    {
        const std::array<std::pair<Real FluidProperties::*, const char*>, 6> fields{{
            {&FluidProperties::spacing_, "spacing"},
            {&FluidProperties::smoothingLength_, "smoothing length"},
            {&FluidProperties::referenceDensity_, "reference density"},
            {&FluidProperties::soundSpeed_, "sound speed"},
            {&FluidProperties::dynamicViscosity_, "dynamic viscosity"},
            {&FluidProperties::surfaceTension_, "surface tension"},
        }};
        for (const auto& [member, name] : fields)
        {
            if (actual.*member != expected.*member)
            {
                throw std::invalid_argument("SPH particle " + std::to_string(particleIndex) + " has a different " +
                                            name + " from SPH particle 0.");
            }
        }
    }

    /// Validate particle and wall rows before creating any native operators.
    /// @tparam t_fluidRow Fresh inputs carry optional material overrides. Checkpoints store one shared material.
    template <class t_fluidRow>
    inline void validateInputs(const FluidConfig& config,
                               const FluidProperties& properties,
                               const std::vector<t_fluidRow>& fluid,
                               const std::vector<WallSample>& walls,
                               const std::vector<WallMotion>& initialWallMotions,
                               const Vec3& gravity,
                               Real timeOrigin,
                               bool hasJets)
    {
        const Vec3 extent = config.domainMaximum_ - config.domainMinimum_;
        if (!isFinite(config.domainMinimum_) || !isFinite(config.domainMaximum_) || !isFinite(extent) ||
            extent.x <= 0 || extent.y <= 0 || extent.z <= 0 || !isFinite(gravity) ||
            !isFinite(config.referenceVelocity_) || config.referenceVelocity_ < 0 || !isFinite(timeOrigin))
        {
            throw std::invalid_argument("SPHinXsys requires finite domain bounds, gravity, and time settings.");
        }
        if ((fluid.empty() && !hasJets) || fluid.size() > std::numeric_limits<SPH::UnsignedInt>::max() ||
            walls.size() > std::numeric_limits<SPH::UnsignedInt>::max())
        {
            throw std::invalid_argument("SPHinXsys requires a representable, nonempty fluid population.");
        }

        if (!isPositiveFinite(properties.spacing_) || !isPositiveFinite(properties.smoothingLength_) ||
            !isPositiveFinite(properties.referenceDensity_) || !isPositiveFinite(properties.soundSpeed_) ||
            !isFinite(properties.dynamicViscosity_) || properties.dynamicViscosity_ < 0 ||
            !isFinite(properties.surfaceTension_) || properties.surfaceTension_ < 0 ||
            !isFinite(config.defaultProperties_.surfaceTension_) || config.defaultProperties_.surfaceTension_ < 0)
        {
            throw std::invalid_argument("Invalid material or adaptation parameters for the SPHinXsys fluid body.");
        }
        // The reference spacing was validated positive above.
        const Real smoothingRatio = properties.smoothingLength_ / properties.spacing_;
        if (!isPositiveFinite(smoothingRatio))
        {
            throw std::invalid_argument("The SPHinXsys smoothing length to spacing ratio is unrepresentable.");
        }
        for (std::size_t index = 0; index < fluid.size(); ++index)
        {
            const auto& particle = fluid[index];
            bool validPosition = isFinite(particle.position_);
            if constexpr (std::is_same_v<t_fluidRow, FluidParticleInput>)
            {
                requireMatchingProperties(particle.properties_.value_or(config.defaultProperties_), properties, index);
                validPosition = isInsideDomain(particle.position_, config);
            }
            if (!validPosition || !isFinite(particle.velocity_) || !isPositiveFinite(particle.mass_) ||
                !isPositiveFinite(particle.density_))
            {
                throw std::invalid_argument("Invalid initial state for SPH particle " + std::to_string(index) + '.');
            }
            // Both density denominators have been validated strictly positive and finite.
            if (!isPositiveFinite(particle.mass_ / properties.referenceDensity_) ||
                !isPositiveFinite(particle.mass_ / particle.density_))
            {
                throw std::invalid_argument("SPH particle " + std::to_string(index) + " has unrepresentable volume.");
            }
        }

        validateWallMotions(initialWallMotions);
        std::vector<std::optional<bool>> movingOwners(initialWallMotions.size());
        for (const auto& sample : walls)
        {
            const Real normalNorm = normSquared(sample.localNormal_);
            if (sample.ownerIndex_ >= initialWallMotions.size() || !isFinite(sample.localPosition_) ||
                !isFinite(normalNorm) || std::abs(normalNorm - 1) > k_unitTolerance ||
                !isPositiveFinite(sample.volume_))
            {
                throw std::invalid_argument("Invalid local SPHinXsys wall sample or owner index.");
            }
            auto& moving = movingOwners[sample.ownerIndex_];
            if (moving && *moving != sample.moving_)
            {
                throw std::invalid_argument("SPHinXsys samples of a single owner must use the same motion mode.");
            }
            moving = sample.moving_;

            Vec3 position, normal, velocity, acceleration;
            transformWallSample(
                position, normal, velocity, acceleration, sample, initialWallMotions[sample.ownerIndex_]);
            if (!isInsideDomain(position, config) || !isFinite(normal) || !isFinite(velocity) ||
                !isFinite(acceleration))
            {
                throw std::invalid_argument("Invalid initial world kinematics for a SPHinXsys wall sample.");
            }
        }
    }

    /// Resolve one liquid material, matching the original first-row override convention.
    inline FluidProperties validateInitialInputs(const FluidConfig& config,
                                                 const std::vector<FluidParticleInput>& fluid,
                                                 const std::vector<WallSample>& walls,
                                                 const std::vector<WallMotion>& initialWallMotions,
                                                 const Vec3& gravity,
                                                 Real timeOrigin,
                                                 bool hasJets)
    {
        const auto properties =
            fluid.empty() ? config.defaultProperties_ : fluid.front().properties_.value_or(config.defaultProperties_);
        validateInputs(config, properties, fluid, walls, initialWallMotions, gravity, timeOrigin, hasJets);
        return properties;
    }

    inline void
    validateCheckpointRelation(const SPHFastStartRelation& relation, std::size_t sourceCount, std::size_t targetCount)
    {
        if (relation.offsets_.size() != sourceCount + 1 || relation.offsets_.front() != 0 ||
            relation.offsets_.back() != relation.neighbors_.size() ||
            relation.neighbors_.size() > std::numeric_limits<SPH::UnsignedInt>::max() ||
            !std::is_sorted(relation.offsets_.begin(), relation.offsets_.end()) ||
            std::any_of(relation.neighbors_.begin(),
                        relation.neighbors_.end(),
                        [targetCount](std::size_t index)
                        {
                            return index >= targetCount;
                        }))
        {
            throw std::invalid_argument("Invalid native SPH checkpoint relation.");
        }
    }

    inline void
    validateCheckpointWallGroup(const SPHFastStartWallGroup& group, std::size_t wallCount, std::size_t fluidCount)
    {
        if (group.rows_.size() != wallCount)
        {
            throw std::invalid_argument("The native SPH checkpoint wall group has the wrong particle count.");
        }
        if (wallCount == 0)
        {
            if (!group.fluidToWall_.offsets_.empty() || !group.fluidToWall_.neighbors_.empty() ||
                !group.wallToFluid_.offsets_.empty() || !group.wallToFluid_.neighbors_.empty())
            {
                throw std::invalid_argument("An absent native SPH wall group has checkpoint relations.");
            }
            return;
        }
        validateCheckpointRelation(group.fluidToWall_, fluidCount, wallCount);
        validateCheckpointRelation(group.wallToFluid_, wallCount, fluidCount);
        for (const auto& row : group.rows_)
        {
            const Real normalNorm = normSquared(row.normal_);
            if (!isFinite(row.position_) || !isFinite(normalNorm) || std::abs(normalNorm - 1) > k_unitTolerance ||
                !isFinite(row.velocity_) || !isFinite(row.acceleration_) || !isFinite(row.force_) ||
                !isFinite(row.forcePrior_) || !isFinite(row.pressureForce_) || !isFinite(row.previousPressureForce_) ||
                !isFinite(row.viscousForce_) || !isFinite(row.previousViscousForce_))
            {
                throw std::invalid_argument("Invalid native SPH checkpoint wall particle state.");
            }
        }
    }

    /// Validate native rows in place, including the identity permutation and ordered neighbor tables.
    inline void validateNativeCheckpoint(const SPHBackendFastStartData& data)
    {
        const auto& fluid = data.fluid_;
        const auto& published = data.published_;
        validateInputs(data.config_,
                       data.properties_,
                       fluid,
                       data.wallSamples_,
                       data.initialWallMotions_,
                       data.gravity_,
                       published.acceptedTime_,
                       !data.jets_.empty());
        if (fluid.empty())
        {
            // An idle inlet has no active row against which to validate the saved material.
            requireMatchingProperties(data.properties_, data.config_.defaultProperties_, 0);
        }
        const auto correction = data.config_.kernelCorrection_;
        if (correction != KernelCorrection::None && correction != KernelCorrection::Linear)
        {
            throw std::invalid_argument("Unknown SPH checkpoint kernel gradient correction.");
        }
        if (fluid.size() >= std::numeric_limits<SPH::UnsignedInt>::max() ||
            data.wallSamples_.size() >= std::numeric_limits<SPH::UnsignedInt>::max() ||
            published.fluid_.size() != fluid.size() || published.jetCount_ != data.jets_.size() ||
            (fluid.empty() && data.advectionElapsed_ != 0))
        {
            throw std::invalid_argument("Invalid native SPH checkpoint population or publication size.");
        }
        if (!isFinite(data.nativeTime_) || data.nativeTime_ < 0 || !isFinite(published.DEMEndpointTime_) ||
            !isFinite(published.positionCommitTime_) || published.positionCommitTime_ > published.acceptedTime_ ||
            published.acceptedTime_ > published.DEMEndpointTime_ || !isFinite(data.advectionElapsed_) ||
            data.advectionElapsed_ < 0 || !(data.advectionTimeStep_ >= 0) ||
            (data.advectionElapsed_ > 0 && data.advectionElapsed_ >= data.advectionTimeStep_))
        {
            throw std::invalid_argument("Invalid native SPH checkpoint clocks or advection window.");
        }

        const std::size_t ownerCount = data.initialWallMotions_.size();
        if (data.pending_)
        {
            const auto& step = *data.pending_;
            if (step.startTime_ != published.acceptedTime_ || !isPositiveFinite(step.dt_) || !isFinite(step.endTime_) ||
                step.endTime_ <= step.startTime_ || step.endTime_ != step.startTime_ + step.dt_ ||
                !(data.advectionTimeStep_ > 0) || step.ownerTorqueCenters_.size() != ownerCount ||
                std::any_of(step.ownerTorqueCenters_.begin(),
                            step.ownerTorqueCenters_.end(),
                            [](const Vec3& center)
                            {
                                return !isFinite(center);
                            }))
            {
                throw std::invalid_argument("Invalid pending acoustic step in the native SPH checkpoint.");
            }
        }

        std::vector<bool> seen(fluid.size());
        for (std::size_t index = 0; index < fluid.size(); ++index)
        {
            const auto& row = data.fluid_[index];
            const auto& visible = published.fluid_[index];
            if (visible.jetIndex_ < -1 || (visible.jetIndex_ == -1 && visible.isJetInlet_) ||
                (visible.jetIndex_ >= 0 && static_cast<std::size_t>(visible.jetIndex_) >= data.jets_.size()) ||
                row.originalId_ >= fluid.size() || seen[row.originalId_] || visible.originalId_ != index ||
                !isFinite(row.displacement_) || !isFinite(row.force_) || !isFinite(row.forcePrior_) ||
                !isFinite(row.gravityForce_) || !isFinite(row.previousGravityForce_) || !isFinite(row.viscousForce_) ||
                !isFinite(row.previousViscousForce_) || !isFinite(row.previousSurfaceTensionForce_) ||
                (data.properties_.surfaceTension_ == 0 && row.previousSurfaceTensionForce_ != Vec3{}) ||
                !isFinite(row.pressure_) || !isPositiveFinite(row.volume_) || !isPositiveFinite(row.referenceVolume_) ||
                !isPositiveFinite(row.compression_) || !isFinite(row.compressionRate_) ||
                !isFinite(row.linearCorrectionMatrix_) || !isFinite(visible.position_) ||
                !isFinite(visible.velocity_) || !isPositiveFinite(visible.density_) || !isFinite(visible.pressure_))
            {
                throw std::invalid_argument("Invalid native SPH checkpoint fluid particle state or identity.");
            }
            seen[row.originalId_] = true;
        }
        if (!published.wallLoads_.empty() && published.wallLoads_.size() != ownerCount)
        {
            throw std::invalid_argument("The native SPH checkpoint has the wrong number of accepted wall loads.");
        }
        for (const auto& load : published.wallLoads_)
        {
            if (!isFinite(load.force_) || !isFinite(load.torque_) || !isFinite(load.torqueCenter_) ||
                load.sampleTime_ != published.acceptedTime_ || !isFinite(load.wallMotionTime_) ||
                load.wallMotionTime_ >= load.sampleTime_)
            {
                throw std::invalid_argument("Invalid accepted wall load in the native SPH checkpoint.");
            }
        }

        const auto movingCount = static_cast<std::size_t>(std::count_if(data.wallSamples_.begin(),
                                                                        data.wallSamples_.end(),
                                                                        [](const WallSample& sample)
                                                                        {
                                                                            return sample.moving_;
                                                                        }));
        validateCheckpointRelation(data.innerRelation_, fluid.size(), fluid.size());
        validateCheckpointWallGroup(data.fixedWall_, data.wallSamples_.size() - movingCount, fluid.size());
        validateCheckpointWallGroup(data.movingWall_, movingCount, fluid.size());
    }
} // namespace fundem::detail
