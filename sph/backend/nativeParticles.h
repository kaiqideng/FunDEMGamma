/// @file nativeParticles.h
/// Particle generation, value conversion and execution policies shared by the SPHinXsys operators.
#pragma once

#include "sph/SPHFastStartData.h"
#include "sph/wall/sphWallSampling.h"
#include "sphinxsys.h"

#include <cmath>
#include <memory>
#include <type_traits>
#include <vector>

namespace fundem::detail
{
    /// One native quadrature point used to generate a wall or a fluid body.
    class ParticlePositionAndVolume
    {
    public:
        SPH::Vecd position_;
        SPH::Real volume_;
    };

    /// Tag selecting the native particle generator for supplied quadrature points.
    class ParticlePositionsAndVolumes;
} // namespace fundem::detail

namespace SPH
{
    /// Registers the supplied world positions and quadrature volumes with the native body.
    template <>
    class ParticleGenerator<BaseParticles, fundem::detail::ParticlePositionsAndVolumes>
        : public ParticleGenerator<BaseParticles>
    {
    public:
        ParticleGenerator(SPHBody& body,
                          BaseParticles& particles,
                          const std::vector<fundem::detail::ParticlePositionAndVolume>& points,
                          UnsignedInt reserve = 0)
            : ParticleGenerator<BaseParticles>(body, particles), points_(points), reserve_(reserve)
        {
        }

    private:
        /// Preserve the supplied order, including original IDs across a restart.
        void prepareGeometricData() override
        {
            for (const auto& point : points_)
            {
                addPositionAndVolumetricMeasure(point.position_, point.volume_);
            }
        }

        /// Reserve all finite jet rows before the native operators bind their field pointers.
        void setAllParticleBounds() override
        {
            ParticleGenerator<BaseParticles>::setAllParticleBounds();
            base_particles_.increaseParticlesBounds(reserve_);
        }

        const std::vector<fundem::detail::ParticlePositionAndVolume>& points_;
        UnsignedInt reserve_;
    };
} // namespace SPH

namespace fundem::detail
{
    using CpuExecutionPolicy = SPH::execution::ParallelPolicy;
    static_assert(std::is_same_v<SPH::Real, double>, "The SPHinXsys backend requires double precision.");
    using Riemann = SPH::AcousticRiemannSolverCK;
#if FUNDEMGAMMA_SPH_HAS_GPU
    using GpuExecutionPolicy = SPH::execution::ParallelDevicePolicy;

    /// USM storage allocated and released through the native SYCL queue.
    /// @tparam t_value One row shared with CUDA on the same device.
    template <class t_value>
    using DeviceArray = std::unique_ptr<t_value[], void (*)(t_value*)>;

    /// Upload one fixed layout once, before any acoustic steps.
    /// @tparam t_value Trivially copyable row stored in a device array.
    template <class t_value>
    inline void uploadDeviceArray(DeviceArray<t_value>& device, const std::vector<t_value>& host)
    {
        static_assert(std::is_trivially_copyable_v<t_value>);
        device.reset(SPH::allocateDeviceOnly<t_value>(host.size()));
        if (!device)
        {
            throw std::bad_alloc();
        }
        SPH::copyToDevice(host.data(), device.get(), host.size());
    }
#endif

    inline constexpr Real k_unitTolerance{1e-8};

    inline SPH::Vecd toSphinxsysVector(const Vec3& value)
    {
        return {value.x, value.y, value.z};
    }
    inline Vec3 fromSphinxsysVector(const SPH::Vecd& value)
    {
        return {value[0], value[1], value[2]};
    }

    inline bool isPositiveFinite(Real value) noexcept
    {
        return value > 0 && isFinite(value);
    }

    inline bool isInsideDomain(const Vec3& position, const FluidConfig& config) noexcept
    {
        const auto& lower = config.domainMinimum_;
        const auto& upper = config.domainMaximum_;
        return position.x >= lower.x && position.x <= upper.x && position.y >= lower.y && position.y <= upper.y &&
               position.z >= lower.z && position.z <= upper.z;
    }
} // namespace fundem::detail
