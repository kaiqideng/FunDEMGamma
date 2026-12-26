/// @file JetInlet.h
/// Circular inlet geometry, release scheduling and native velocity conditions.
#pragma once

#include "nativeParticles.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>

namespace fundem::detail
{
    /// Discrete circular section and stable particle-ID ranges of one finite inlet.
    class JetInlet
    {
    public:
        using RangeIdentifier = SPH::SPHBody;
        using VelocityCondition = SPH::fluid_dynamics::EmitterInflowConditionCK<JetInlet, SPH::ConstantInflowSpeed>;

        FluidJet source_;
        Vec3 velocity_;
        std::vector<Vec3> section_;
        std::vector<std::size_t> layerStarts_; ///< First original ID of each created layer.
        std::size_t layerCount_{};
        std::size_t bufferLayers_{};
        std::size_t releasedLayers_{};
        Real layerPeriod_{};

        /// The CK inlet reads its reference frame here. Only the scheduled rows belong to this jet.
        SPH::SingleVariable<SPH::OrientedBox>* svOrientedBox()
        {
            return nozzle_.get();
        }
        /// Supplies the native fluid body to the CK velocity condition.
        SPH::SPHBody& getSPHBody()
        {
            return *fluid_;
        }
        /// Supplies the uninterrupted fluid clock, including after a restart.
        SPH::SPHSystem& getSPHSystem()
        {
            return fluid_->getSPHSystem();
        }

        /// Bind after the acoustic operators have registered the velocity field and reserved all rows.
        /// @tparam t_policy Native policy used to delegate the inlet frame and velocity columns.
        template <class t_policy>
        void bindVelocityCondition(SPH::FluidBody& fluid, Real spacing, t_policy policy)
        {
            fluid_ = &fluid;
            // Use a signed speed along the nearest coordinate axis. Axis-aligned jets need no rotation.
            const SPH::Vecd direction = toSphinxsysVector(velocity_);
            Eigen::Index axis;
            direction.cwiseAbs().maxCoeff(&axis);
            const Real axialSpeed = std::copysign(source_.speed_, direction[axis]);
            const SPH::Vecd alignedDirection = axialSpeed < 0 ? -direction : direction;
            const SPH::Vecd rotationAxis = SPH::Vecd::Unit(axis).cross(alignedDirection);
            SPH::Rotation3d rotation = SPH::Rotation3d::Identity();
            if (rotationAxis.squaredNorm() > 0)
            {
                rotation =
                    SPH::Rotation3d(std::atan2(rotationAxis.norm(), alignedDirection[axis]), rotationAxis.normalized());
            }

            SPH::Vecd halfSize = SPH::Vecd::Constant(source_.radius_);
            halfSize[axis] = 0.5 * bufferLayers_ * spacing;
            const Vec3 center = source_.outletCenter_ - (0.5 * bufferLayers_ * layerPeriod_) * velocity_;
            nozzle_ = std::make_unique<SPH::SingleVariable<SPH::OrientedBox>>(
                "JetInlet", static_cast<int>(axis), SPH::Transform(rotation, toSphinxsysVector(center)), halfSize);
            VelocityCondition condition(*this, axialSpeed);
            velocityKernel_.emplace(policy, condition);
#if FUNDEMGAMMA_SPH_HAS_GPU
            if constexpr (std::is_same_v<t_policy, GpuExecutionPolicy>)
            {
                uploadDeviceArray(deviceSection_, section_);
            }
#endif
        }

        /// Impose the native velocity only on unreleased disks, using their current sorted rows.
        void updateVelocity(const SPH::UnsignedInt* sortedRows)
        {
            for (auto layer = releasedLayers_; layer < layerStarts_.size(); ++layer)
            {
                const auto start = layerStarts_[layer];
                for (std::size_t point = 0; point < section_.size(); ++point)
                {
                    velocityKernel_->update(sortedRows[start + point]);
                }
            }
        }

#if FUNDEMGAMMA_SPH_HAS_GPU
        /// Apply the same CK condition as on the host. Merge adjacent disks of a single inlet.
        sycl::event
        launchUpdateVelocity(sycl::queue& queue, sycl::event velocitiesReady, const SPH::UnsignedInt* sortedRows) const
        {
            const auto kernel = *velocityKernel_;
            for (auto layer = releasedLayers_; layer < layerStarts_.size();)
            {
                const auto firstId = layerStarts_[layer++];
                auto endId = firstId + section_.size();
                while (layer < layerStarts_.size() && layerStarts_[layer] == endId)
                {
                    endId += section_.size();
                    ++layer;
                }
                velocitiesReady = queue.parallel_for(sycl::range<1>(endId - firstId),
                                                     velocitiesReady,
                                                     [=](sycl::id<1> index)
                                                     {
                                                         auto condition = kernel;
                                                         condition.update(sortedRows[firstId + index[0]]);
                                                     });
            }
            return velocitiesReady;
        }

        /// Initialize only newly activated rows in the native, preallocated device columns.
        /// Layer start IDs, release times and the total row count are shared with the CPU schedule.
        void launchInject(sycl::queue& queue,
                          SPH::BaseParticles& particles,
                          const FluidProperties& properties,
                          const Vec3& gravity,
                          std::size_t firstRow,
                          std::size_t firstLayer,
                          Real time,
                          KernelCorrection correction) const
        {
            const GpuExecutionPolicy policy{};
            const auto vectorField = [&](const char* name)
            {
                return particles.getVariableByName<SPH::Vecd>(name)->DelegatedData(policy);
            };
            const auto scalarField = [&](const char* name)
            {
                return particles.getVariableByName<SPH::Real>(name)->DelegatedData(policy);
            };
            auto* originalIds = particles.getVariableByName<SPH::UnsignedInt>("OriginalID")->DelegatedData(policy);
            auto* sortedRows = particles.getVariableByName<SPH::UnsignedInt>("SortedID")->DelegatedData(policy);
            auto* positions = vectorField("Position");
            auto* velocities = vectorField("Velocity");
            auto* displacements = vectorField("Displacement");
            auto* forces = vectorField("Force");
            auto* priorForces = vectorField("ForcePrior");
            auto* gravityForces = vectorField("GravityForceCK");
            auto* previousGravity = vectorField("PreviousGravityForceCK");
            auto* viscousForces = vectorField("ViscousForce");
            auto* previousViscous = vectorField("PreviousViscousForce");
            auto* previousSurface =
                properties.surfaceTension_ > 0 ? vectorField("PreviousSurfaceTensionForce") : nullptr;
            auto* masses = scalarField("Mass");
            auto* densities = scalarField("Density");
            auto* pressures = scalarField("Pressure");
            auto* volumes = scalarField("VolumetricMeasure");
            auto* referenceVolumes = scalarField("VolumetricMeasureRef");
            auto* compression = scalarField("Compression");
            auto* compressionRates = scalarField("CompressionRate");
            auto* matrices =
                correction == KernelCorrection::Linear
                    ? particles.getVariableByName<SPH::Matd>("LinearCorrectionMatrix")->DelegatedData(policy)
                    : nullptr;

            const auto* section = deviceSection_.get();
            const auto sectionSize = section_.size();
            const auto count = (layerStarts_.size() - firstLayer) * sectionSize;
            const Real elapsed = time - source_.startTime_;
            const Real period = layerPeriod_;
            const Vec3 velocity = velocity_;
            const Real density = properties.referenceDensity_;
            const Real spacing = properties.spacing_;
            const Real volume = spacing * spacing * spacing;
            const Real mass = density * volume;
            const Vec3 weight = mass * gravity;
            queue
                .parallel_for(sycl::range<1>(count),
                              [=](sycl::id<1> index)
                              {
                                  const auto row = firstRow + index[0];
                // Every circular section includes the nozzle center.
                                  const auto layer = firstLayer + index[0] / sectionSize;
                                  const Real timeToOutlet = (layer + 0.5) * period - elapsed;
                                  const Vec3 point = section[index[0] % sectionSize] - timeToOutlet * velocity;
                                  originalIds[row] = sortedRows[row] = static_cast<SPH::UnsignedInt>(row);
                                  positions[row] = toSphinxsysVector(point);
                                  velocities[row] = toSphinxsysVector(velocity);
                                  displacements[row].setZero();
                                  forces[row].setZero();
                                  priorForces[row] = gravityForces[row] = previousGravity[row] =
                                      toSphinxsysVector(weight);
                                  viscousForces[row].setZero();
                                  previousViscous[row].setZero();
                                  if (previousSurface)
                                  {
                                      previousSurface[row].setZero();
                                  }
                                  masses[row] = mass;
                                  densities[row] = density;
                                  pressures[row] = 0;
                                  volumes[row] = referenceVolumes[row] = volume;
                                  compression[row] = 1;
                                  compressionRates[row] = 0;
                                  if (matrices)
                                  {
                                      matrices[row].setIdentity();
                                  }
                              })
                .wait_and_throw();
        }
#endif

        /// The first particle center starts half a spacing upstream of the outlet.
        Real nextEventTime() const noexcept
        {
            if (layerStarts_.empty())
            {
                return source_.startTime_;
            }
            if (releasedLayers_ == layerCount_)
            {
                return std::numeric_limits<Real>::infinity();
            }
            return source_.startTime_ + (releasedLayers_ + 0.5) * layerPeriod_;
        }

    private:
#if FUNDEMGAMMA_SPH_HAS_GPU
        DeviceArray<Vec3> deviceSection_{nullptr, SPH::freeDeviceData<Vec3>}; ///< Fixed disk in world coordinates.
#endif
        SPH::FluidBody* fluid_{}; ///< Borrowed while the native boundary is active.
        std::unique_ptr<SPH::SingleVariable<SPH::OrientedBox>> nozzle_; ///< Stable CK frame across sorting.
        std::optional<VelocityCondition::UpdateKernel> velocityKernel_; ///< Bound to the reserved fluid arrays.
    };

    /// Build sections in each nozzle's own plane and recover the layer order after native sorting.
    inline std::vector<JetInlet> initializeJets(const std::vector<FluidJet>& jets,
                                                const FluidProperties& properties,
                                                const FluidConfig& config,
                                                const SPHBackendFastStartData* saved)
    {
        const Real spacing = properties.spacing_;
        const Real maxRows = static_cast<Real>(std::numeric_limits<SPH::UnsignedInt>::max() - 1);
        std::vector<JetInlet> inlets;
        for (const auto& jet : jets)
        {
            Vec3 axis = jet.direction_;
            if (!isFinite(jet.outletCenter_) || !tryNormalize(axis) || !isPositiveFinite(jet.radius_) ||
                !isPositiveFinite(jet.speed_) || !isFinite(jet.startTime_) || jet.startTime_ < 0 ||
                !isPositiveFinite(jet.duration_) || !isFinite(jet.startTime_ + jet.duration_))
            {
                throw std::invalid_argument("Invalid SPH jet outlet, direction, radius, speed or timing.");
            }
            // The common spacing and prescribed speed are positive. Count only complete layers.
            const Real lengthInLayers = jet.speed_ * jet.duration_ / spacing;
            const Real radius = jet.radius_ / spacing;
            const Real layers = std::floor(lengthInLayers + 8 * std::numeric_limits<Real>::epsilon() * lengthInLayers);
            if (layers < 1 || layers > maxRows || radius * radius * layers > maxRows)
            {
                throw std::invalid_argument("An SPH jet must supply at least one layer within native capacity.");
            }
            auto& inlet = inlets.emplace_back();
            inlet.source_ = jet;
            inlet.velocity_ = jet.speed_ * axis;
            inlet.layerPeriod_ = spacing / jet.speed_;
            inlet.layerCount_ = static_cast<std::size_t>(layers);
            inlet.bufferLayers_ =
                static_cast<std::size_t>(std::min(layers, std::ceil(2 * properties.smoothingLength_ / spacing) + 1));
            if (!(jet.startTime_ + 0.5 * inlet.layerPeriod_ > jet.startTime_))
            {
                throw std::invalid_argument("The jet layer interval is too small for the selected start time.");
            }

            const Vec3 tangent = normalizedOrZero(cross(axis, std::abs(axis.x) < 0.9 ? Vec3::unitX() : Vec3::unitY()));
            const Vec3 bitangent = cross(axis, tangent);
            const Real radiusSquared = radius * radius * (1 + 8 * std::numeric_limits<Real>::epsilon());
            const int limit = static_cast<int>(std::ceil(radius));
            for (int j = -limit; j <= limit; ++j)
            {
                for (int i = -limit; i <= limit; ++i)
                {
                    if (Real(i) * i + Real(j) * j > radiusSquared)
                    {
                        continue;
                    }
                    const Vec3 point = jet.outletCenter_ + spacing * (i * tangent + j * bitangent);
                    const Real depth =
                        inlet.layerCount_ > inlet.bufferLayers_ ? inlet.bufferLayers_ : inlet.bufferLayers_ - 0.5;
                    if (!isInsideDomain(point, config) || !isInsideDomain(point - depth * spacing * axis, config))
                    {
                        throw std::invalid_argument("The SPH domain must contain the outlet and its inlet layers.");
                    }
                    inlet.section_.push_back(point);
                }
            }
        }
        if (!saved || inlets.empty())
        {
            return inlets;
        }

        // Published rows are in original ID order even after a native sort.
        const auto& rows = saved->published_.fluid_;
        for (std::size_t id = 0; id < rows.size();)
        {
            const auto& first = rows[id];
            if (first.jetIndex_ < 0)
            {
                ++id;
                continue;
            }
            auto& inlet = inlets.at(first.jetIndex_);
            if (inlet.section_.size() > rows.size() - id || inlet.layerStarts_.size() >= inlet.layerCount_ ||
                (!first.isJetInlet_ && inlet.releasedLayers_ != inlet.layerStarts_.size()))
            {
                throw std::invalid_argument("Invalid SPH jet layer in checkpoint.");
            }
            inlet.layerStarts_.push_back(id);
            inlet.releasedLayers_ += !first.isJetInlet_;
            for (std::size_t i = 0; i < inlet.section_.size(); ++i, ++id)
            {
                if (rows[id].jetIndex_ != first.jetIndex_ || rows[id].isJetInlet_ != first.isJetInlet_)
                {
                    throw std::invalid_argument("Inconsistent SPH jet particle provenance in checkpoint.");
                }
            }
        }
        for (const auto& inlet : inlets)
        {
            const auto expected = saved->nativeTime_ < inlet.source_.startTime_
                                      ? 0
                                      : std::min(inlet.layerCount_, inlet.releasedLayers_ + inlet.bufferLayers_);
            if (inlet.layerStarts_.size() != expected || inlet.nextEventTime() <= saved->nativeTime_)
            {
                throw std::invalid_argument("Invalid SPH jet progress in checkpoint.");
            }
        }
        return inlets;
    }
} // namespace fundem::detail
