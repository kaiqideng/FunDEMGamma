/// @file sphWallFunction.h
#pragma once

#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Extrapolates the fluid pressure to an accelerating SPH wall sample.
    /// @param directionFromWallToFluid Unit world direction from the wall sample to the fluid particle.
    /// @param fluidPriorAcceleration Acceleration from gravity and prior forces in world coordinates [m/s²].
    /// @param wallAcceleration Wall acceleration in world coordinates [m/s²].
    /// @param pressure Fluid gauge pressure [Pa].
    /// @param density Fluid density [kg/m³].
    /// @param distance Distance between the wall and fluid samples [m].
    /// @return Wall ghost gauge pressure [Pa].
    FUNDEM_MATH_HD constexpr Real computeSPHWallPressure(const Vec3& directionFromWallToFluid,
                                                         const Vec3& fluidPriorAcceleration,
                                                         const Vec3& wallAcceleration,
                                                         Real pressure,
                                                         Real density,
                                                         Real distance) noexcept
    {
        const Real accelerationTowardWall = dot(wallAcceleration - fluidPriorAcceleration, directionFromWallToFluid);
        return pressure + density * distance * detail::max(accelerationTowardWall, Real{0});
    }

    /// Orients the wall normal toward a fluid neighbor for the CK velocity jump.
    /// @param wallNormal Unit wall normal in world coordinates.
    /// @param directionFromWallToFluid Unit world direction from the wall sample to the fluid particle.
    /// @return Oriented normal in world coordinates, or zero for a tangential pair.
    FUNDEM_MATH_HD constexpr Vec3 computeSPHWallNormalTowardFluid(const Vec3& wallNormal,
                                                                  const Vec3& directionFromWallToFluid) noexcept
    {
        const Real normalAlignment = dot(directionFromWallToFluid, wallNormal);
        const Real orientationSign = normalAlignment < 0 ? -1 : (normalAlignment > 0 ? 1 : 0);
        return orientationSign * wallNormal;
    }

    /// Returns the CK wall pressure force on a fluid particle.
    /// @param directionFromWallToFluid Unit world direction from the wall sample to the fluid particle.
    /// @param pressure Fluid gauge pressure [Pa].
    /// @param wallPressure Wall ghost gauge pressure [Pa].
    /// @param radialKernelDerivative Radial kernel derivative [1/m⁴].
    /// @param volumeProduct Product of fluid and wall volumes [m⁶].
    /// @return Pressure force on the fluid particle in world coordinates [N].
    FUNDEM_MATH_HD constexpr Vec3 computeSPHWallPressureForce(const Vec3& directionFromWallToFluid,
                                                              Real pressure,
                                                              Real wallPressure,
                                                              Real radialKernelDerivative,
                                                              Real volumeProduct) noexcept
    {
        return (-volumeProduct * (pressure + wallPressure) * radialKernelDerivative) * directionFromWallToFluid;
    }
} // namespace fundem
