/// @file SPHTypes.h
#pragma once

#include "math/Quaternion.h"
#include "math/Vec3.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace fundem
{
    /// Material and resolution inputs for one native fluid body.
    struct FluidProperties
    {
        Real spacing_{};           ///< Reference particle spacing [m].
        Real smoothingLength_{};   ///< Reference smoothing length [m].
        Real referenceDensity_{};  ///< Reference density [kg/m³].
        Real soundSpeed_{};        ///< Reference sound speed [m/s].
        Real dynamicViscosity_{};  ///< Dynamic viscosity [Pa·s].
        Real surfaceTension_{0};   ///< Liquid free-surface tension [N/m]. Zero disables the capillary model.
    };

    /// Selects the kernel gradient used by the fluid and wall interactions.
    enum class KernelCorrection
    {
        None,
        Linear
    };

    /// Native SPH domain and defaults for particle inputs without explicit properties.
    struct FluidConfig
    {
        Vec3 domainMinimum_{};              ///< World-space domain minimum [m].
        Vec3 domainMaximum_{};              ///< World-space domain maximum [m].
        FluidProperties defaultProperties_{};
        Real referenceVelocity_{};          ///< Reference advective velocity [m/s].
        KernelCorrection kernelCorrection_{KernelCorrection::None}; ///< Shared fluid and wall gradient correction.
    };

    /// Finite circular inlet in world coordinates, using the common fluid material and spacing.
    class FluidJet
    {
    public:
        Vec3 outletCenter_{}; ///< Center of the outlet plane [m].
        Vec3 direction_{};    ///< Nonzero downstream axis, normalized when preparing the inlet.
        Real radius_{0};      ///< Radius of the circular cross section [m].
        Real speed_{0};       ///< Prescribed axial velocity [m/s].
        Real startTime_{0};   ///< Start on the original fluid clock, preserved across restarts [s].
        Real duration_{0};    ///< Duration of the prescribed supply [s].
    };

    /// Initial particle input. Its insertion index is preserved when native rows are sorted.
    struct FluidParticleInput
    {
        Vec3 position_{};                           ///< Initial world-space position [m].
        Vec3 velocity_{};                           ///< Initial world-space velocity [m/s].
        Real mass_{};                               ///< Particle mass [kg].
        Real density_{};                            ///< Initial density [kg/m³].
        std::optional<FluidProperties> properties_; ///< Defaults to FluidConfig::defaultProperties_.
    };

    /// Published native fluid values, indexed by the original particle ID.
    struct FluidState
    {
        std::size_t originalId_{};
        Vec3 position_{}; ///< Last committed world-space position [m].
        Vec3 velocity_{}; ///< Velocity after the accepted acoustic step [m/s].
        Real density_{};  ///< Current density [kg/m³].
        Real pressure_{}; ///< Pressure from the accepted density and the fluid equation of state [Pa].
        int jetIndex_{-1}; ///< Insertion index of the source jet, or -1 for initial fluid.
        bool isJetInlet_{false}; ///< Prescribed only until the particle crosses the outlet.
    };

    /// Fixed local geometry of one native wall particle.
    struct WallSample
    {
        std::size_t ownerIndex_{}; ///< Index into the owning level-set binding table.
        Vec3 localPosition_{};    ///< Position relative to the owner's center [m].
        Vec3 localNormal_{};      ///< Outward unit normal in owner coordinates.
        Real volume_{};           ///< Particle volume [m³].
        bool moving_{};           ///< Selects the moving-wall contact relation.
    };

    /// Motion at one time, expressed in world coordinates.
    struct WallMotion
    {
        Vec3 position_{};            ///< Owner center [m].
        Quaternion orientation_{};   ///< Rotation from local to world coordinates.
        Vec3 linearVelocity_{};      ///< Center velocity [m/s].
        Vec3 angularVelocity_{};     ///< Angular velocity [rad/s].
        Vec3 linearAcceleration_{};  ///< Center acceleration [m/s²].
        Vec3 angularAcceleration_{}; ///< Angular acceleration [rad/s²].
    };

    /// Native fluid reaction summed over the samples of one owner.
    struct WallLoad
    {
        Vec3 force_{};          ///< World-space force [N].
        Vec3 torque_{};         ///< World-space torque about torqueCenter_ [N·m].
        Vec3 torqueCenter_{};   ///< World-space reference point for the torque [m].
        Real sampleTime_{};     ///< Acoustic endpoint at which the reaction was accepted [s].
        Real wallMotionTime_{}; ///< Time of the wall state used by the acoustic step [s].
    };

    /// Fluid snapshot and owner-indexed reactions, published after an accepted step.
    struct SPHCouplingResult
    {
        std::vector<FluidState> fluid_;
        std::vector<WallLoad> wallLoads_;
        Real DEMEndpointTime_{};    ///< DEM evaluation time when this snapshot was published [s].
        Real acceptedTime_{};       ///< Last accepted acoustic endpoint [s].
        Real positionCommitTime_{}; ///< Time of the last native particle position update [s].
        std::size_t jetCount_{};    ///< Configured inlets, including those scheduled to start later.
    };
} // namespace fundem
