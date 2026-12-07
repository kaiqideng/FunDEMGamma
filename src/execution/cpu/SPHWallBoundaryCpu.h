/// @file SPHWallBoundaryCpu.h
#pragma once

#include "execution/cpu/SPHWallNeighborhood.h"
#include "execution/sharedCore/SPHAcousticPair.h"
#include "execution/sharedCore/SPHWallBodyMotion.h"
#include "math/Vec3.h"
#include "particle/storage/SPHParticleStorage.h"
#include "particle/storage/SPHWallParticleStorage.h"

#include <cstddef>
#include <vector>

namespace fundem
{
    /// Couples a CPU fluid to wall samples and holds the wall reactions from the two acoustic halves.
    class SPHWallBoundaryCpu
    {
    public:
        /// Borrows the wall rows for the lifetime of this initialized boundary.
        /// @param wallParticles Wall storage whose row indices and owners stay fixed after initialize.
        void setWallParticles(SPHWallParticleStorage& wallParticles);

        /// Updates the rigid motions and their wall sample kinematics.
        /// @param bodyMotions Motion of each rigid owner, in the same row order throughout the run.
        void setBodyMotions(const std::vector<SPHWallBodyMotion>& bodyMotions);

        /// Validates wall owner rows and prepares the first wall grid.
        /// @param fluid Completed fluid rows with fixed positive smoothing lengths.
        void initialize(const SPHParticleStorage& fluid);

        /// Returns whether the wall geometry or held wall viscosity needs refreshing.
        bool requiresAdvectionRefresh() const noexcept;

        /// Freezes the wall stencil and adds the held wall viscosity to each fluid row.
        /// @param[in,out] priorForces Fluid prior forces, assembled without wall viscosity [N].
        /// @param fluid Completed fluid rows at the start of this advection interval.
        /// @param volumes Fluid volumes that are held over the advection interval [m³].
        void prepareAdvection(std::vector<Vec3>& priorForces,
                              const SPHParticleStorage& fluid,
                              const std::vector<Real>& volumes);

        /// Adds wall pressure and the pressure-jump density rate before the full fluid velocity update.
        /// @param[in,out] stage Fluid candidate rows receiving pressure forces and density rates.
        /// @param priorForces Complete fluid prior forces held over the advection interval [N].
        /// @param volumes Fluid volumes held over the advection interval [m³].
        void addPressureHalf(SPHParticleStorage& stage,
                             const std::vector<Vec3>& priorForces,
                             const std::vector<Real>& volumes);

        /// Adds wall continuity and prepares the opposite wall pressure dissipation for the next velocity update.
        /// @param[in,out] stage Fluid candidate rows receiving density rates.
        /// @param[in,out] stagePressureDissipation Candidate dissipation forces by fluid row [N].
        /// @param volumes Fluid volumes held over the advection interval [m³].
        void addDensityHalf(SPHParticleStorage& stage,
                            std::vector<Vec3>& stagePressureDissipation,
                            const std::vector<Real>& volumes);

        /// Publishes the wall reactions used in the accepted velocity update and the new wall dissipation history.
        void acceptStep() noexcept;

        /// Adds current wall pressure and support weights using the current wall grid.
        /// @param[in,out] totalWeight Sum of kernel volume weights.
        /// @param[in,out] weightedCompression Kernel-weighted compression sum.
        /// @param[in,out] particle Fluid row receiving its diagnostic pressure force and kernel gradient.
        /// @param priorForce Complete held prior force on the fluid row [N].
        void addDiagnostics(Real& totalWeight,
                            Real& weightedCompression,
                            SPHParticle& particle,
                            const Vec3& priorForce) const;

        /// Evaluates endpoint reactions from the current state without advancing an acoustic stage.
        /// @param[out] forces World force per owner [N].
        /// @param[out] torques World torque about each owner's center of mass [N m].
        /// @param fluid Completed fluid rows at the endpoint.
        /// @param fluidPriorForces Gravity and held fluid-fluid viscous force per fluid row [N].
        void evaluateEndpointLoads(std::vector<Vec3>& forces,
                                   std::vector<Vec3>& torques,
                                   const SPHParticleStorage& fluid,
                                   const std::vector<Vec3>& fluidPriorForces) const;

        /// Borrows the wall forces from the last accepted fluid velocity update [N].
        const std::vector<Vec3>& bodyForces() const noexcept;

        /// Borrows the torques about the owner centers from the last accepted velocity update [N m].
        const std::vector<Vec3>& bodyTorques() const noexcept;

    private:
        /// Owns the geometry, held viscosity and acoustic coefficients for one frozen fluid-wall pair.
        class WallPair
        {
        public:
            std::size_t fluidIndex; ///< Fluid row.
            std::size_t wallIndex; ///< Stable sample row.
            Vec3 directionFromWallToFluid; ///< Unit direction to the fluid particle.
            Real distance; ///< Pair distance [m].
            Real radialKernelDerivative; ///< Kernel derivative [1/m⁴].
            Vec3 viscousForceOnFluid; ///< Held wall viscous force on the fluid row [N].
        };

        /// Holds a delayed acoustic reaction on a wall sample until the next fluid velocity update.
        class WallPressureReaction
        {
        public:
            std::size_t wallIndex; ///< Stable sample row.
            Vec3 force; ///< Pressure dissipation force on the wall sample in world coordinates [N].
        };

        /// Refreshes the wall cell index after placement or motion.
        void rebuildWallGrid();

        /// Adds the reaction force and its torque to the owner of a sample.
        /// @param[in,out] forces World force per owner [N].
        /// @param[in,out] torques World torque about each owner center [N m].
        /// @param sample Wall row carrying the reaction.
        /// @param forceOnWall Reaction force in world coordinates [N].
        void addReaction(std::vector<Vec3>& forces,
                         std::vector<Vec3>& torques,
                         const SPHWallParticle& sample,
                         const Vec3& forceOnWall) const noexcept;

        SPHWallParticleStorage* wallParticles_{}; ///< Borrowed wall storage.
        std::vector<SPHWallBodyMotion> bodyMotions_; ///< Current kinematics by owner.
        SPHWallNeighborhood wallNeighborhood_; ///< Grid of placed walls at the last refresh.
        std::vector<SPHAcousticPair> acousticCoefficients_; ///< Wall acoustic coefficients by fluid row.
        std::vector<WallPair> acousticPairs_; ///< Frozen fluid-wall stencil.
        std::vector<WallPressureReaction> pressureReactions_; ///< Carried wall pressure dissipation.
        std::vector<WallPressureReaction> candidatePressureReactions_; ///< Next acoustic reactions.
        std::vector<Vec3> bodyForces_; ///< Accepted forces by rigid owner [N].
        std::vector<Vec3> bodyTorques_; ///< Accepted torques by rigid owner [N m].
        std::vector<Vec3> candidateBodyForces_; ///< Candidate forces by rigid owner [N].
        std::vector<Vec3> candidateBodyTorques_; ///< Candidate torques by rigid owner [N m].
        Real maximumSupportRadius_{}; ///< Largest fluid kernel support radius [m].
        bool gridNeedsRefresh_{true}; ///< Placed sample positions changed since the wall grid was built.
        bool advectionNeedsRefresh_{true}; ///< Wall geometry or velocity changed since the stencil was built.
        bool initialized_{}; ///< True after wall rows and owners are fixed.
    };
} // namespace fundem
