/// @file SPHSolver.h
#pragma once

#include "execution/cpu/SPHNeighborhood.h"
#include "execution/sharedCore/sphFluidFunction.h"
#include "particle/storage/SPHParticleStorage.h"

#include <cstddef>
#include <vector>

namespace fundem
{
    /// Standalone CPU solver for weakly compressible SPH with per-particle fluid properties.
    class SPHSolver
    {
    public:
        struct TimeStepLimits
        {
            Real acoustic;
            Real advection;
        };

        void setDomain(const Vec3& minimum, const Vec3& maximum);
        void setGravity(const Vec3& gravity);
        void setReferenceVelocity(Real referenceVelocity);
        std::size_t addParticle(const SPHParticle& particle);
        void initialize();

        /// Advances one acoustic step and returns the accepted time increment [s].
        Real step(Real maximumTimeStep);
        void advanceTo(Real targetTime);

        Real time() const noexcept { return time_; }
        TimeStepLimits timeStepLimits() const;
        const SPHParticleStorage& particles() const noexcept { return particles_; }
        const SPHNeighborhood& neighborhood() const noexcept { return neighborhood_; }

        /// Normalized kernel estimate of the local compression, expressed as density [kg/m³].
        /// The pressure state evolves separately through the acoustic continuity equation.
        const std::vector<Real>& densitySummation() const noexcept { return densitySummation_; }

    private:
        void requireConfiguration() const;
        void requireInitialized() const;
        TimeStepLimits computeTimeStepLimits() const;
        struct AcousticPairGeometry
        {
            std::size_t first;
            std::size_t second;
            Vec3 direction;         ///< Unit vector from the second particle to the first.
            Real kernelDerivative;
            SPHAcousticPair acoustic;
        };

        void prepareAdvection();
        void advanceAcousticStep(Real timeStep);
        void advancePressureHalf(Real timeStep);
        void advanceDensityHalf(Real timeStep);
        void updateDiagnostics(SPHParticleStorage& particles, const SPHNeighborhood& neighborhood,
            const std::vector<Vec3>& carriedDissipation) const;
        static void sumDensity(const SPHParticleStorage& particles,
            const SPHNeighborhood& neighborhood, std::vector<Real>& densitySummation);

        SPHParticleStorage particles_;
        SPHParticleStorage stageParticles_;
        SPHNeighborhood neighborhood_;
        SPHNeighborhood stageNeighborhood_;
        std::vector<AcousticPairGeometry> acousticPairs_;
        std::vector<Real> advectionVolumes_;
        std::vector<Vec3> priorForces_;
        std::vector<Vec3> pressureDissipation_;
        std::vector<Vec3> stagePressureDissipation_;
        std::vector<Real> densitySummation_;
        std::vector<Real> stageDensitySummation_;
        Vec3 minimum_{};
        Vec3 maximum_{};
        Vec3 gravity_{};
        Real referenceVelocity_{};
        Real time_{};
        Real advectionTimeRemaining_{};
        bool initialized_{false};
    };
} // namespace fundem
