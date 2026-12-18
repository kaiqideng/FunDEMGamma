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
        Real spacing{};           ///< Reference particle spacing [m].
        Real smoothingLength{};   ///< Reference smoothing length [m].
        Real referenceDensity{};  ///< Reference density [kg/m³].
        Real soundSpeed{};        ///< Reference sound speed [m/s].
        Real dynamicViscosity{};  ///< Dynamic viscosity [Pa·s].
        Real surfaceTension{0};   ///< Liquid free-surface tension [N/m]. Zero disables the capillary model.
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
        Vec3 domainMinimum{};              ///< World-space domain minimum [m].
        Vec3 domainMaximum{};              ///< World-space domain maximum [m].
        FluidProperties defaultProperties{};
        Real referenceVelocity{};          ///< Reference advective velocity [m/s].
        KernelCorrection kernelCorrection{KernelCorrection::None}; ///< Shared fluid and wall gradient correction.
    };

    /// Finite circular inlet in world coordinates, using the common fluid material and spacing.
    class FluidJet
    {
    public:
        Vec3 outletCenter{}; ///< Center of the outlet plane [m].
        Vec3 direction{};    ///< Nonzero downstream axis, normalized when preparing the inlet.
        Real radius{0};      ///< Radius of the circular cross section [m].
        Real speed{0};       ///< Prescribed axial velocity [m/s].
        Real startTime{0};   ///< Start on the original fluid clock, preserved across restarts [s].
        Real duration{0};    ///< Duration of the prescribed supply [s].
    };

    /// Initial particle input. Its insertion index is preserved when native rows are sorted.
    struct FluidParticleInput
    {
        Vec3 position{};                           ///< Initial world-space position [m].
        Vec3 velocity{};                           ///< Initial world-space velocity [m/s].
        Real mass{};                               ///< Particle mass [kg].
        Real density{};                            ///< Initial density [kg/m³].
        std::optional<FluidProperties> properties; ///< Defaults to FluidConfig::defaultProperties.
    };

    /// Published native fluid values, indexed by the original particle ID.
    struct FluidState
    {
        std::size_t originalId{};
        Vec3 position{}; ///< Last committed world-space position [m].
        Vec3 velocity{}; ///< Velocity after the accepted acoustic step [m/s].
        Real density{};  ///< Current density [kg/m³].
        Real pressure{}; ///< Pressure from the accepted density and the fluid equation of state [Pa].
        int jetIndex{-1}; ///< Insertion index of the source jet, or -1 for initial fluid.
        bool isJetInlet{false}; ///< Prescribed only until the particle crosses the outlet.
    };

    /// Fixed local geometry of one native wall particle.
    struct WallSample
    {
        std::size_t ownerIndex{}; ///< Index into the owning level-set binding table.
        Vec3 localPosition{};    ///< Position relative to the owner's center [m].
        Vec3 localNormal{};      ///< Outward unit normal in owner coordinates.
        Real volume{};           ///< Particle volume [m³].
        bool moving{};           ///< Selects the moving-wall contact relation.
    };

    /// Motion at one time, expressed in world coordinates.
    struct WallMotion
    {
        Vec3 position{};            ///< Owner center [m].
        Quaternion orientation{};   ///< Rotation from local to world coordinates.
        Vec3 linearVelocity{};      ///< Center velocity [m/s].
        Vec3 angularVelocity{};     ///< Angular velocity [rad/s].
        Vec3 linearAcceleration{};  ///< Center acceleration [m/s²].
        Vec3 angularAcceleration{}; ///< Angular acceleration [rad/s²].
    };

    /// Native fluid reaction summed over the samples of one owner.
    struct WallLoad
    {
        Vec3 force{};          ///< World-space force [N].
        Vec3 torque{};         ///< World-space torque about torqueCenter [N·m].
        Vec3 torqueCenter{};   ///< World-space reference point for the torque [m].
        Real sampleTime{};     ///< Acoustic endpoint at which the reaction was accepted [s].
        Real wallMotionTime{}; ///< Time of the wall state used by the acoustic step [s].
    };

    /// Fluid snapshot and owner-indexed reactions, published after an accepted step.
    struct SPHCouplingResult
    {
        std::vector<FluidState> fluid;
        std::vector<WallLoad> wallLoads;
        Real DEMEndpointTime{};    ///< DEM evaluation time when this snapshot was published [s].
        Real acceptedTime{};       ///< Last accepted acoustic endpoint [s].
        Real positionCommitTime{}; ///< Time of the last native particle position update [s].
        std::size_t jetCount{};    ///< Configured inlets, including those scheduled to start later.
    };
} // namespace fundem
