/// @file SPHSolver.h
#pragma once

#include "execution/cpu/SPHNeighborhood.h"
#include "execution/sharedCore/SPHAcousticPair.h"
#include "math/Constants.h"
#include "math/Vec3.h"
#include "particle/storage/SPHParticleStorage.h"
#include "particle/types/SPHParticle.h"

#include <cstddef>
#include <limits>
#include <vector>

namespace fundem
{
    class SPHDEMSolverCpu;
    class SPHWallBoundaryCpu;

    /// Owns weakly compressible SPH state and controls advection and acoustic time stepping.
    class SPHSolver
    {
    public:
        /// Holds the acoustic and advection CFL limits for the same completed state.
        class TimeStepLimits
        {
        public:
            Real acousticTimeStep{};  ///< Acoustic time-step limit [s].
            Real advectionTimeStep{}; ///< Advection time-step limit [s].
        };

        /// Sets the bounds used to validate initial particle positions.
        /// @param minimum Lower world-coordinate bounds [m].
        /// @param maximum Upper world-coordinate bounds [m].
        /// @throws std::invalid_argument if the bounds are nonfinite or unordered.
        void setDomain(const Vec3& minimum, const Vec3& maximum);

        /// Sets uniform gravitational acceleration before initialization.
        /// @param gravity World-coordinate gravitational acceleration [m/s²].
        /// @throws std::invalid_argument if the acceleration is nonfinite.
        void setGravity(const Vec3& gravity);

        /// Sets the minimum velocity scale used in the advection CFL calculation.
        /// @param referenceVelocity Nonnegative reference speed [m/s].
        /// @throws std::invalid_argument if the speed is nonfinite or negative.
        void setReferenceVelocity(Real referenceVelocity);

        /// Attaches a CPU wall boundary before initialization. The boundary must outlive the solver's use of it.
        /// @param boundary CPU boundary with its wall samples and owner motions configured.
        void setWallBoundary(SPHWallBoundaryCpu& boundary);

        /// Evaluates the completed CPU fluid state's loads on the current rigid wall poses.
        /// @param[out] forces World forces indexed by native wall owner [N].
        /// @param[out] torques World torques about the corresponding owner center [N m].
        void evaluateWallLoads(std::vector<Vec3>& forces, std::vector<Vec3>& torques) const;

        /// Appends a particle and keeps its individual reference properties.
        /// @param particle Initial particle state and reference properties.
        /// @return Index of the new host particle row.
        /// @throws std::invalid_argument if the particle fails validation.
        std::size_t addParticle(const SPHParticle& particle);

        /// Validates the initial configuration, builds the first stencil, and fixes the particle row layout.
        /// @throws std::invalid_argument if the initial state or grid scales are invalid.
        void initialize();

        /// Advances one acoustic step in the current advection interval.
        /// @param maximumTimeStep Finite, positive upper bound supplied after initialization [s].
        /// @return Accepted time increment [s].
        /// @throws std::runtime_error if the clock cannot advance or the candidate state fails validation.
        Real step(Real maximumTimeStep);

        /// Advances acoustic steps to a specified time.
        /// @param targetTime Finite absolute time at or after the current time [s].
        void advanceTo(Real targetTime);

        /// Returns the time of the last completed step [s].
        Real time() const noexcept
        {
            return time_;
        }

        /// Returns the cached CFL limits for the last completed state.
        TimeStepLimits timeStepLimits() const noexcept
        {
            return timeStepLimits_;
        }

        /// Borrows completed host particle rows, which are overwritten by the next accepted step.
        const SPHParticleStorage& particles() const noexcept
        {
            return particles_;
        }

        /// Borrows the completed-state neighbor list, which is replaced by the next accepted step.
        const SPHNeighborhood& neighborhood() const noexcept
        {
            return neighborhood_;
        }

        /// Borrows the normalized density estimates for the completed-state neighbor list [kg/m³].
        const std::vector<Real>& densitySummation() const noexcept
        {
            return densitySummation_;
        }

    private:
        friend class SPHDEMSolverCpu;

        /// Removes the matching borrowed boundary and schedules a wall-free advection rebuild.
        /// @param boundary Boundary whose owning coupled solver is being destroyed.
        void detachWallBoundary(const SPHWallBoundaryCpu& boundary) noexcept;

        /// Accumulates the maximum CFL signals for one candidate or completed fluid state.
        class TimeStepSignals
        {
        public:
            /// Updates the maxima using a particle and its carried force.
            /// @param particle Particle with the velocity and acoustic properties to reduce.
            /// @param carriedForce Sum of its prior and carried pressure-dissipation forces [N].
            void accumulate(const SPHParticle& particle, const Vec3& carriedForce) noexcept;

            Real maximumAcousticVelocity{}; ///< Maximum sum of sound speed and particle speed [m/s].
            Real maximumParticleSpeed{}; ///< Maximum particle speed [m/s].
            Real maximumSquaredAcceleration{}; ///< Maximum squared acceleration [m²/s⁴].
        };

        /// Stores one pair's acoustic coefficients and kernel geometry for the current advection interval.
        class AcousticPairGeometry
        {
        public:
            std::size_t firstParticleIndex; ///< Host row of the first particle.
            std::size_t secondParticleIndex; ///< Host row of the second particle.
            Vec3 directionFromSecondToFirst; ///< Unit direction from the second particle to the first.
            Real radialKernelDerivative; ///< Radial derivative of the smoothing kernel [1/m⁴].
            SPHAcousticPair acousticCoefficients; ///< Coefficients constructed from the two reference states.
        };

        /// Throws std::logic_error if initialization has locked configuration.
        void requireConfiguration() const;

        /// Converts reduced signals to CFL limits using the minimum fluid smoothing length.
        /// @param[out] acousticTimeStep Acoustic CFL limit [s].
        /// @param[out] advectionTimeStep Advection CFL limit [s].
        /// @param signals Maxima from the particle state and carried forces.
        void computeTimeStepLimits(Real& acousticTimeStep,
                                   Real& advectionTimeStep,
                                   const TimeStepSignals& signals) const noexcept;

        /// Allocates host work rows, sets their initial EOS state and builds the initial CPU stencil.
        void initializeCpu();

        /// Refreshes the CPU stencil before an acoustic step when the advection interval or wall motion requires it.
        /// @param isAdvectionIntervalComplete Whether to start a new advection interval.
        void prepareAcousticStepCpu(bool isAdvectionIntervalComplete);

        /// Stores the advection volumes, prior forces and CPU acoustic stencil from the completed particle state.
        void prepareAdvectionCpu();

        /// Reduces CFL signals for the completed fluid state and the currently held forces.
        void updateCompletedTimeStepLimitsCpu() noexcept;

        /// Advances half-step position and density, then performs the full velocity update on the candidate rows.
        /// @param timeStep Full acoustic time increment [s].
        void advancePressureHalfCpu(Real timeStep);

        /// Completes the candidate drift and density update, and stores the pressure dissipation for the next step.
        /// @param[out] nextTimeStepLimits CFL limits for the candidate rows.
        /// @param timeStep Full acoustic time increment [s].
        void advanceDensityHalfCpu(TimeStepLimits& nextTimeStepLimits, Real timeStep);

        /// Validates diagnostics and publishes the CPU candidate rows and carried forces.
        /// @param nextTimeStepLimits Limits reduced from the CPU candidate rows.
        void publishAcousticStepCpu(const TimeStepLimits& nextTimeStepLimits);

        /// Updates forces, gradient sums and density estimates for a candidate or completed state.
        /// @param[in,out] particles Particle rows receiving their diagnostic force and gradient sum.
        /// @param[out] densitySummation Normalized density estimates [kg/m³].
        /// @param neighborhood Neighbor list for the supplied particle positions.
        /// @param carriedDissipation Pressure-dissipation forces carried into the next acoustic step [N].
        /// @throws std::runtime_error if a diagnostic is nonfinite.
        void updateDiagnosticsCpu(SPHParticleStorage& particles,
                                  std::vector<Real>& densitySummation,
                                  const SPHNeighborhood& neighborhood,
                                  const std::vector<Vec3>& carriedDissipation) const;

        SPHParticleStorage particles_; ///< Last completed host particle state.
        SPHParticleStorage stageParticles_; ///< Candidate state for the in-progress acoustic step.
        SPHNeighborhood neighborhood_; ///< Completed-state neighbor list.
        SPHNeighborhood stageNeighborhood_; ///< Candidate neighbor list used before publication.
        std::vector<AcousticPairGeometry> acousticPairs_; ///< Frozen acoustic stencil for an advection interval.
        std::vector<Real> advectionVolumes_; ///< Particle volumes held over an advection interval [m³].
        std::vector<Vec3> priorForces_; ///< Gravity and viscosity forces held over an advection interval [N].
        std::vector<Vec3> fluidPriorForces_; ///< Cached gravity and fluid viscosity before adding wall viscosity [N].
        SPHWallBoundaryCpu* wallBoundary_{nullptr}; ///< Optional borrowed rigid wall boundary.
        std::vector<Vec3> pressureDissipationForces_; ///< Held pressure-dissipation forces for the next update [N].
        std::vector<Vec3> stagePressureDissipationForces_; ///< Candidate pressure-dissipation forces [N].
        std::vector<Real> densitySummation_; ///< Completed normalized density estimates [kg/m³].
        std::vector<Real> stageDensitySummation_; ///< Candidate normalized density estimates [kg/m³].
        Vec3 minimum_{}; ///< Lower initial domain bounds [m].
        Vec3 maximum_{}; ///< Upper initial domain bounds [m].
        Vec3 gravity_{}; ///< World-coordinate gravitational acceleration [m/s²].
        Real referenceVelocity_{}; ///< Reference advection speed [m/s].
        Real minimumSmoothingLength_{}; ///< Smallest fluid smoothing length [m].
        Real viscousSpeed_{}; ///< Velocity scale for the advection viscosity limit [m/s].
        TimeStepLimits timeStepLimits_{}; ///< CFL limits for the last completed state.
        Real time_{}; ///< Time of the last completed step [s].
        Real advectionTimeRemaining_{std::numeric_limits<Real>::infinity()}; ///< Remaining advection interval [s].
        bool initialized_{false}; ///< True once the initial particle layout is locked.
    };

    /// Source-compatible name for existing CPU SPH callers.
    using SPHSolverCpu = SPHSolver;
} // namespace fundem
