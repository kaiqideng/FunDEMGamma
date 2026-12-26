/// @file GpuAcousticStep.h
/// Device CFL estimates and ordered pressure, velocity and density integration.
#pragma once

#include "JetInlet.h"
#include "WallParticleGroup.h"

#include <cuda.h>

#include <array>
#include <cstddef>

namespace fundem::detail
{
    /// Reduces the native CFL kernels into reusable storage. Only the final maxima cross
    /// to the host, including the velocity bound when opening an advection window.
    class GpuTimeSteps
    {
        using Acoustic = SPH::fluid_dynamics::AcousticTimeStepCK<SPH::WeaklyCompressibleFluid>;
        using Advection = SPH::fluid_dynamics::AdvectionTimeStepCK;
        using Maxima = std::array<Real, 2>;
        static constexpr std::size_t k_groupSize = 128;
        static constexpr std::size_t k_particlesPerGroup = 4 * k_groupSize;

    public:
        /// Reserve partial results for the full fluid capacity, including unreleased jet layers.
        GpuTimeSteps(SPH::FluidBody& body, Real referenceVelocity)
            : particles_(body.getBaseParticles()), acoustic_(body), advection_(body, referenceVelocity)
        {
            const std::size_t capacity = particles_.ParticlesBound();
            const auto groups = (capacity + k_particlesPerGroup - 1) / k_particlesPerGroup;
            partials_.reset(SPH::allocateDeviceOnly<Maxima>(groups));
            maxima_.reset(SPH::allocateHostStaging<Maxima>(1));
            if (!partials_ || !maxima_)
            {
                throw std::bad_alloc();
            }
        }

        /// Estimate the acoustic limit for a nonempty fluid. Velocity is unchanged by viscosity
        /// and surface tension, so the advection maximum can share the post-force traversal.
        Real launchEstimate(Real* advectionTimeStep)
        {
            const std::size_t count = particles_.TotalRealParticles();
            // A small jet fits in one work group. Its lanes stride over the active rows.
            const auto groups =
                count <= 4 * k_particlesPerGroup ? 1 : (count + k_particlesPerGroup - 1) / k_particlesPerGroup;
            auto* acoustic = acousticKernel_.getComputingKernel();
            auto* advection = advectionTimeStep ? advectionKernel_.getComputingKernel() : nullptr;
            auto* maxima = maxima_.get();
            auto* partials = groups == 1 ? maxima : partials_.get();
            auto& queue = SPH::execution::execution_instance.getQueue();
            const sycl::nd_range<1> work{groups * k_groupSize, k_groupSize};
            auto reduced = queue.parallel_for(
                work,
                [=](sycl::nd_item<1> item)
                {
                    Real acousticSpeed = SPH::MinReal;
                    Real speedSquared = SPH::MinReal;
                    for (auto row = item.get_global_linear_id(); row < count; row += groups * k_groupSize)
                    {
                        acousticSpeed = sycl::max(acousticSpeed, acoustic->reduce(row, 0));
                        if (advection)
                        {
                            speedSquared = sycl::max(speedSquared, advection->reduce(row, 0));
                        }
                    }
                    acousticSpeed = sycl::reduce_over_group(item.get_group(), acousticSpeed, sycl::maximum<Real>{});
                    if (advection)
                    {
                        speedSquared = sycl::reduce_over_group(item.get_group(), speedSquared, sycl::maximum<Real>{});
                    }
                    if (item.get_local_linear_id() == 0)
                    {
                        partials[item.get_group_linear_id()] = {acousticSpeed, speedSquared};
                    }
                });
            if (groups > 1)
            {
                const sycl::nd_range<1> finalGroup{k_groupSize, k_groupSize};
                reduced = queue.parallel_for(finalGroup,
                                             reduced,
                                             [=](sycl::nd_item<1> item)
                                             {
                                                 const auto lane = item.get_local_linear_id();
                                                 for (std::size_t field = 0; field < (advection ? 2u : 1u); ++field)
                                                 {
                                                     Real maximum = SPH::MinReal;
                                                     for (auto group = lane; group < groups; group += k_groupSize)
                                                     {
                                                         maximum = sycl::max(maximum, partials[group][field]);
                                                     }
                                                     maximum = sycl::reduce_over_group(
                                                         item.get_group(), maximum, sycl::maximum<Real>{});
                                                     if (lane == 0)
                                                     {
                                                         maxima[0][field] = maximum;
                                                     }
                                                 }
                                             });
            }
            reduced.wait_and_throw();
            if (advectionTimeStep)
            {
                *advectionTimeStep = Advection::FinishDynamics(advection_).Result(maxima[0][1]);
            }
            return Acoustic::FinishDynamics(acoustic_).Result(maxima[0][0]);
        }

    private:
        SPH::BaseParticles& particles_;
        Acoustic acoustic_;
        Advection advection_;
        SPH::execution::Implementation<GpuExecutionPolicy, Acoustic, Acoustic::ReduceKernel> acousticKernel_{acoustic_};
        SPH::execution::Implementation<GpuExecutionPolicy, Advection, Advection::ReduceKernel> advectionKernel_{
            advection_};
        DeviceArray<Maxima> partials_{nullptr, SPH::freeDeviceData<Maxima>}; ///< One pair per group.
        DeviceArray<Maxima> maxima_{nullptr, SPH::freeDeviceData<Maxima>}; ///< Pinned final bounds.
    };

    /// Native CK operators for one fixed or moving wall group. Neighbor storage can
    /// grow between windows, so every interaction follows its own relation's invalidation.
    /// @tparam t_correction Gradient correction shared with the fluid.
    template <class t_correction>
    class GpuAcousticWall
    {
        using Contact = SPH::Contact<SPH::Wall, Riemann, t_correction>;
        using Momentum = SPH::fluid_dynamics::AcousticStep1stHalf<Contact>;
        using Density = SPH::fluid_dynamics::AcousticStep2ndHalf<Contact>;
        using Reaction = SPH::FSI::PressureForceFromFluid<SPH::Contact<SPH::WithUpdate, Riemann, t_correction>>;

    public:
        /// Bind both directions of the wall relation before delegating the force columns.
        explicit GpuAcousticWall(WallParticleGroup& wall)
            : wall_(wall), sampleCount_(wall.particles().TotalRealParticles()), momentum_(wall.fluidToWall()),
              density_(wall.fluidToWall()), reaction_(wall.wallToFluid())
        {
            momentum_.registerComputingKernel(&momentumKernel_);
            density_.registerComputingKernel(&densityKernel_);
            reaction_.registerComputingKernel(&reactionKernel_);
        }

        /// Retain the native zero-neighbor update to clear previous pressure loads.
        sycl::event launchReaction(sycl::queue& queue, const sycl::event& velocitiesReady, Real dt)
        {
            auto* reaction = reactionKernel_.getComputingKernel();
            auto* update = updateKernel_.getComputingKernel();
            return queue.parallel_for(sycl::range<1>(sampleCount_),
                                      velocitiesReady,
                                      [=](sycl::id<1> row)
                                      {
                                          reaction->interact(row[0], dt);
                                          update->update(row[0], dt);
                                      });
        }

        /// Read fresh offsets after a possible resize of the fluid-to-wall relation.
        const SPH::UnsignedInt* fluidOffsets()
        {
            return wall_.fluidToWall().dvParticleOffset()->DelegatedData(GpuExecutionPolicy{});
        }

    private:
        WallParticleGroup& wall_;
        const std::size_t sampleCount_; ///< Fixed at binding. Do not read a managed counter during GPU work.
        Momentum momentum_;
        Density density_;
        Reaction reaction_;

    public:
        SPH::execution::Implementation<GpuExecutionPolicy, Momentum, typename Momentum::InteractKernel> momentumKernel_{
            momentum_};
        SPH::execution::Implementation<GpuExecutionPolicy, Density, typename Density::InteractKernel> densityKernel_{
            density_};

    private:
        SPH::execution::Implementation<GpuExecutionPolicy, Reaction, typename Reaction::InteractKernel> reactionKernel_{
            reaction_};
        SPH::execution::Implementation<GpuExecutionPolicy, Reaction, typename Reaction::UpdateKernel> updateKernel_{
            reaction_};
    };

    /// Submit both CK acoustic halves as a single dependency chain on the native queue.
    /// @tparam t_correction Gradient correction selected when the solver is initialized.
    template <class t_correction>
    class GpuAcousticStep final : public SPH::BaseDynamics<void>
    {
        using Inner = SPH::Inner<SPH::OneLevel, Riemann, t_correction>;
        using Momentum = SPH::fluid_dynamics::AcousticStep1stHalf<Inner>;
        using Density = SPH::fluid_dynamics::AcousticStep2ndHalf<Inner>;
        using Wall = GpuAcousticWall<t_correction>;

        /// Evaluate the native pressure flux in CSR order. Within an advection window
        /// the particle positions and directed neighbor indices are fixed.
        class MomentumKernel : public Momentum::InteractKernel
        {
        public:
            using Momentum::InteractKernel::InteractKernel;

            /// At the first evaluation populate one derivative per directed neighbor.
            void interact(std::size_t row, Real* derivatives, bool refresh)
            {
                using Pressure = typename t_correction::CorrectionDataType;
                const Real pressure = this->p_[row];
                SPH::Vecd force = SPH::Vecd::Zero();
                Real dissipation = 0;
                for (auto pair = this->FirstNeighbor(row); pair != this->LastNeighbor(row); ++pair)
                {
                    const auto neighbor = this->neighbor_index_[pair];
                    const Real derivative = refresh ? this->dW_ij(row, neighbor) : derivatives[pair];
                    if (refresh && derivatives)
                    {
                        derivatives[pair] = derivative;
                    }
                    const Real gradient = derivative * this->Vol_[neighbor];
                    const auto direction = this->e_ij(row, neighbor);
                    const Real otherPressure = this->p_[neighbor];
                    const auto flux =
                        this->riemann_.AverageP(row,
                                                neighbor,
                                                static_cast<Pressure>(this->correction_(neighbor, row) * pressure),
                                                static_cast<Pressure>(this->correction_(row) * otherPressure));
                    force -= flux * 2.0 * gradient * direction;
                    dissipation += this->riemann_.DissipativeUJump(row, neighbor, pressure - otherPressure) * gradient;
                }
                this->force_[row] += force * this->Vol_[row];
                this->compression_rate_[row] = dissipation * this->compression_[row];
            }
        };

        /// Reuse the derivative while evaluating the second half with the updated velocities.
        class DensityKernel : public Density::InteractKernel
        {
        public:
            using Density::InteractKernel::InteractKernel;

            /// Preserve the native pressure dissipation, gradient correction and neighbor order.
            void interact(std::size_t row, const Real* derivatives)
            {
                const SPH::Vecd velocity = this->vel_[row];
                Real divergence = 0;
                SPH::Vecd dissipation = SPH::Vecd::Zero();
                for (auto pair = this->FirstNeighbor(row); pair != this->LastNeighbor(row); ++pair)
                {
                    const auto neighbor = this->neighbor_index_[pair];
                    const Real derivative = derivatives ? derivatives[pair] : this->dW_ij(row, neighbor);
                    const Real gradient = derivative * this->Vol_[neighbor];
                    const auto direction = this->e_ij(row, neighbor);
                    const SPH::Vecd otherVelocity = this->vel_[neighbor];
                    const SPH::Vecd average = this->riemann_.AverageV(row, neighbor, velocity, otherVelocity);
                    divergence += 2.0 * (velocity - average).dot(this->correction_(row) * direction) * gradient;
                    const Real jump = (velocity - otherVelocity).dot(direction);
                    dissipation += this->riemann_.DissipativePJump(row, neighbor, jump) * gradient * direction;
                }
                this->compression_rate_[row] += divergence * this->compression_[row];
                this->force_[row] = dissipation * this->Vol_[row];
            }
        };

    public:
        /// Preserve the native inner, fixed-wall, moving-wall accumulation order.
        GpuAcousticStep(SPH::Inner<>& inner,
                        WallParticleGroup* fixed,
                        WallParticleGroup* moving,
                        const std::vector<JetInlet>& inlets)
            : inner_(inner), inlets_(inlets), momentum_(inner), density_(inner)
        {
            momentum_.registerComputingKernel(&momentumKernel_);
            density_.registerComputingKernel(&densityKernel_);
            if (fixed)
            {
                fixed_ = std::make_unique<Wall>(*fixed);
            }
            if (moving)
            {
                moving_ = std::make_unique<Wall>(*moving);
            }
        }

        /// Each fluid row owns its force and compression rate. Only pressure and velocity
        /// cross row boundaries. Wall reactions must see the old density before the last pass.
        void exec(Real dt) override
        {
            // A restored solver has no derivative cache, even in the middle of a window.
            const std::size_t neighborCapacity = inner_.dvNeighborIndex()->getSize();
            const bool grew = neighborCapacity > neighborCapacity_;
            if (grew)
            {
                reserveDerivatives(neighborCapacity);
            }
            auto* derivatives = derivatives_.get();
            const bool refresh = !derivatives || grew || !this->checkNewlyUpdated();
            this->setUpdated(inner_.getSPHBody());
            auto& queue = SPH::execution::execution_instance.getQueue();
            auto& particles = inner_.getSPHBody().getBaseParticles();
            const auto count = particles.TotalRealParticles();
            const sycl::range<1> rows(count);
            auto* initialize = initializeKernel_.getComputingKernel();
            auto* momentum = momentumKernel_.getComputingKernel();
            auto* velocity = velocityKernel_.getComputingKernel();
            auto* displacement = displacementKernel_.getComputingKernel();
            auto* density = densityKernel_.getComputingKernel();
            auto* update = updateKernel_.getComputingKernel();
            auto* fixedMomentum = fixed_ ? fixed_->momentumKernel_.getComputingKernel() : nullptr;
            auto* movingMomentum = moving_ ? moving_->momentumKernel_.getComputingKernel() : nullptr;
            auto* fixedDensity = fixed_ ? fixed_->densityKernel_.getComputingKernel() : nullptr;
            auto* movingDensity = moving_ ? moving_->densityKernel_.getComputingKernel() : nullptr;
            const auto* fixedOffsets = fixed_ ? fixed_->fluidOffsets() : nullptr;
            const auto* movingOffsets = moving_ ? moving_->fluidOffsets() : nullptr;

            const auto* sortedRows =
                inlets_.empty()
                    ? nullptr
                    : particles.getVariableByName<SPH::UnsignedInt>("SortedID")->DelegatedData(GpuExecutionPolicy{});
            const auto pressuresReady = queue.parallel_for(rows,
                                                           [=](sycl::id<1> row)
                                                           {
                                                               initialize->initialize(row[0], dt);
                                                           });
            auto velocitiesReady = queue.parallel_for(rows,
                                                      pressuresReady,
                                                      [=](sycl::id<1> row)
                                                      {
                                                          const auto i = row[0];
                                                          momentum->interact(i, derivatives, refresh);
                                                          if (fixedOffsets && fixedOffsets[i] != fixedOffsets[i + 1])
                                                          {
                                                              fixedMomentum->interact(i, dt);
                                                          }
                                                          if (movingOffsets && movingOffsets[i] != movingOffsets[i + 1])
                                                          {
                                                              movingMomentum->interact(i, dt);
                                                          }
                                                          velocity->update(i, dt);
                                                      });

            for (const auto& inlet : inlets_)
            {
                velocitiesReady = inlet.launchUpdateVelocity(queue, velocitiesReady, sortedRows);
            }

            const auto ratesReady =
                queue.parallel_for(rows,
                                   velocitiesReady,
                                   [=](sycl::id<1> row)
                                   {
                                       const auto i = row[0];
                                       displacement->initialize(i, dt);
                                       density->interact(i, derivatives);
                                       if (fixedOffsets && fixedOffsets[i] != fixedOffsets[i + 1])
                                       {
                                           fixedDensity->interact(i, dt);
                                       }
                                       if (movingOffsets && movingOffsets[i] != movingOffsets[i + 1])
                                       {
                                           movingDensity->interact(i, dt);
                                       }
                                   });

            // Pressure reactions read the same velocities, but write only wall rows.
            dependencies_.clear();
            dependencies_.push_back(ratesReady);
            for (auto* wall : {fixed_.get(), moving_.get()})
            {
                if (wall)
                {
                    dependencies_.push_back(wall->launchReaction(queue, velocitiesReady, dt));
                }
            }
            queue
                .parallel_for(rows,
                              dependencies_,
                              [=](sycl::id<1> row)
                              {
                                  update->update(row[0], dt);
                              })
                .wait_and_throw();
        }

    private:
        /// A derivative is optional. Reserve at most a quarter of currently free device
        /// memory and retry only when the native neighbor table grows. Both halves can
        /// evaluate the same native derivative directly when there is no cache.
        void reserveDerivatives(std::size_t neighborCapacity)
        {
            derivatives_.reset();
            neighborCapacity_ = neighborCapacity;
            std::size_t freeBytes = 0;
            std::size_t totalBytes = 0;
            if (cuMemGetInfo(&freeBytes, &totalBytes) != CUDA_SUCCESS ||
                neighborCapacity > freeBytes / (4 * sizeof(Real)))
            {
                return;
            }
            try
            {
                derivatives_.reset(SPH::allocateDeviceOnly<Real>(neighborCapacity));
            }
            catch (const sycl::exception& error)
            {
                if (error.code() != sycl::errc::memory_allocation)
                {
                    throw;
                }
            }
        }

        SPH::Inner<>& inner_;
        DeviceArray<Real> derivatives_{nullptr, SPH::freeDeviceData<Real>}; ///< dW per directed fluid pair.
        std::size_t neighborCapacity_{0}; ///< Last allocation decision, including uncached runs.
        const std::vector<JetInlet>& inlets_;
        Momentum momentum_;
        Density density_;
        std::unique_ptr<Wall> fixed_;
        std::unique_ptr<Wall> moving_;
        std::vector<sycl::event> dependencies_; ///< Fluid rates and one event per active wall group.
        SPH::execution::Implementation<GpuExecutionPolicy, Momentum, typename Momentum::InitializeKernel>
            initializeKernel_{momentum_};
        SPH::execution::Implementation<GpuExecutionPolicy, Momentum, MomentumKernel> momentumKernel_{momentum_};
        SPH::execution::Implementation<GpuExecutionPolicy, Momentum, typename Momentum::UpdateKernel> velocityKernel_{
            momentum_};
        SPH::execution::Implementation<GpuExecutionPolicy, Density, typename Density::InitializeKernel>
            displacementKernel_{density_};
        SPH::execution::Implementation<GpuExecutionPolicy, Density, DensityKernel> densityKernel_{density_};
        SPH::execution::Implementation<GpuExecutionPolicy, Density, typename Density::UpdateKernel> updateKernel_{
            density_};
    };
} // namespace fundem::detail
