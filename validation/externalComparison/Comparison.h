/// @file Comparison.h
#pragma once

#include "solver/DEMSolver.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace fundem::validation
{
    /// Stores one source comparison at its original nominal step.
    class Check
    {
    public:
        int step_{0};
        std::string metric_;
        std::string target_;
        std::string errorKind_;
        Real expected_{0};
        Real tolerance_{0};
    };

    /// Stores the original case duration, loading and numerical criteria.
    class CaseSettings
    {
    public:
        const char* id_{nullptr};
        const char* family_{nullptr};
        const char* historicalOutcome_{nullptr};
        Real timeStep_{0};
        int steps_{0};
        Vec3 gravity_{};
        std::vector<Check> checks_;
    };

    /// Runs a reference case through the ordinary CPU DEMSolver lifecycle.
    class ComparisonSolver final : public DEMSolver
    {
    public:
        /// Opens the output tables for a case at the source or refined time step.
        ComparisonSolver(std::string_view caseId, const std::filesystem::path& outputDirectory, bool halfStep);

        /// Configures the case and its requested step size.
        void configure() override;
        /// Writes the completion and numerical check counts after run().
        void writeSummary();

        /// Adds a bulk material and retains its source restitution for pair setup.
        int addParticleMaterial(Real youngModulus, Real poissonRatio, Real restitution, Real density);
        /// Adds a sphere and records its original fixture identity and initial kinematics.
        int addSphere(
            const std::string& id, const Vec3& position, const Vec3& velocity, const Vec3& angularVelocity,
            const Quaternion& orientation, int materialIndex, Real radius);
        /// Adds a fixed level-set wall and records its original fixture identity.
        int addWall(
            const std::string& id, const GeometryInput& geometry,
            const Vec3& position, const Vec3& velocity, const Vec3& angularVelocity,
            const Quaternion& orientation, int materialIndex);
        /// Assigns the source pair stiffness, dashpots and friction parameters in component order.
        void setContactPair(
            const std::array<Real, 4>& stiffness, const std::array<Real, 4>& damping,
            const std::array<Real, 3>& friction, int first, int second,
            bool linearStiffnessEnabled, bool dashpotEnabled);
        using DEMSolver::setDomain;
        /// Sets the source linear drag rate [1/s].
        void setDragRate(Real dragRate) noexcept;

    private:
        /// Records the source body ID and the state defining its initial approach.
        class Body
        {
        public:
            std::string id_;
            bool sphere_{false};
            std::size_t index_{0};
            Vec3 initialPosition_{};
            Vec3 initialVelocity_{};
            Vec3 completedVelocity_{};
            Vec3 completedAngularVelocity_{};
        };

        /// Returns a particle row corresponding to a source body identity.
        const RigidBody& particle(const Body& body) const;
        /// Applies prescribed drag and samples step observables through the CPU load callback.
        void applyExternalLoadsCpu(
            const DEMParticleStatesHost<Sphere>& sphereStates,
            const DEMParticleStatesHost<LevelSetParticle>& levelSetParticleStates,
            const SphereRelatedInteractionStorage& sphereSphere,
            const SphereRelatedInteractionStorage& sphereLevelSet,
            const LevelSetInteractionStorage& levelSetLevelSet,
            std::size_t evaluationStep) override;
        /// Evaluates a checkpoint using the current completed-step kinematics and contact totals.
        Real measure(const Check& check, Real normalForce, Real overlap, Real energy, Real momentumX) const;

        std::string caseId_;
        std::filesystem::path outputDirectory_;
        const int refinementFactor_;
        CaseSettings settings_;
        std::vector<Real> materialRestitutions_;
        std::vector<Body> bodies_;
        std::ofstream trajectory_;
        std::ofstream contacts_;
        std::ofstream comparisons_;
        Real dragRate_{0};
        std::size_t checksEvaluated_{0};
        std::size_t checksPassed_{0};
    };

    /// Defines the named source LAMMPS scene and returns its acceptance inputs.
    CaseSettings configureLammpsCase(ComparisonSolver& solver, std::string_view caseId);
    /// Defines the named source PFC scene and returns its timing inputs.
    CaseSettings configurePfcCase(ComparisonSolver& solver, std::string_view caseId);
} // namespace fundem::validation
