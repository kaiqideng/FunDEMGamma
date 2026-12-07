/// @file SPHWallBoundaryCpu.cpp
#include "SPHWallBoundaryCpu.h"

#include "execution/sharedCore/sphFluidFunction.h"
#include "execution/sharedCore/sphWallFunction.h"
#include "particle/types/SPHParticle.h"
#include "particle/types/SPHWallParticle.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fundem
{
    namespace
    {
        /// Computes the mirrored wall viscosity on a fluid row at the supplied pair distance.
        /// @param fluid Fluid row receiving the force.
        /// @param wall Wall sample in world coordinates.
        /// @param derivative Radial kernel derivative [1/m⁴].
        /// @param distance Pair separation [m].
        /// @param fluidVolume Volume of the fluid row [m³].
        /// @return Viscous force on the fluid [N].
        Vec3 computeWallViscosity(const SPHParticle& fluid,
                                  const SPHWallParticle& wall,
                                  Real derivative,
                                  Real distance,
                                  Real fluidVolume) noexcept
        {
            return computeSPHViscousForce(2 * (fluid.velocity() - wall.velocity()),
                                          fluid.dynamicViscosity(),
                                          derivative,
                                          distance,
                                          fluid.smoothingLength(),
                                          fluidVolume * wall.volume());
        }

        /// Constructs wall acoustic coefficients with the fluid reference material on both sides.
        /// @param fluid Fluid row supplying the reference density and sound speed.
        /// @return Pair acoustic coefficients.
        SPHAcousticPair computeWallAcousticCoefficients(const SPHParticle& fluid) noexcept
        {
            return SPHAcousticPair(
                fluid.referenceDensity(), fluid.referenceDensity(), fluid.soundSpeed(), fluid.soundSpeed());
        }
    } // namespace

    void SPHWallBoundaryCpu::setWallParticles(SPHWallParticleStorage& wallParticles)
    {
        if (initialized_)
        {
            throw std::logic_error("Attach SPH wall particles before initializing the boundary.");
        }
        wallParticles_ = &wallParticles;
    }

    void SPHWallBoundaryCpu::setBodyMotions(const std::vector<SPHWallBodyMotion>& bodyMotions)
    {
        if (initialized_)
        {
            if (bodyMotions.size() != bodyMotions_.size())
            {
                throw std::invalid_argument("The initialized SPH wall owner count cannot change.");
            }
            for (std::size_t ownerIndex = 0; ownerIndex < bodyMotions.size(); ++ownerIndex)
            {
                const auto& previous = bodyMotions_[ownerIndex];
                const auto& current = bodyMotions[ownerIndex];
                const bool poseChanged =
                    !(previous.position == current.position && previous.orientation == current.orientation);
                const bool velocityChanged =
                    !(previous.velocity == current.velocity && previous.angularVelocity == current.angularVelocity);
                const bool accelerationChanged = !(previous.acceleration == current.acceleration &&
                                                   previous.angularAcceleration == current.angularAcceleration);
                if (poseChanged || velocityChanged || accelerationChanged)
                {
                    wallParticles_->updateKinematics(ownerIndex,
                                                     current.position,
                                                     current.orientation,
                                                     current.velocity,
                                                     current.angularVelocity,
                                                     current.acceleration,
                                                     current.angularAcceleration);
                    gridNeedsRefresh_ = gridNeedsRefresh_ || poseChanged;
                    advectionNeedsRefresh_ = advectionNeedsRefresh_ || poseChanged || velocityChanged;
                }
            }
        }
        bodyMotions_ = bodyMotions;
    }

    void SPHWallBoundaryCpu::initialize(const SPHParticleStorage& fluid)
    {
        if (initialized_)
        {
            return;
        }
        if (wallParticles_ == nullptr)
        {
            throw std::logic_error("Attach the wall storage before initializing the SPH wall boundary.");
        }
        for (std::size_t wallIndex = 0; wallIndex < wallParticles_->size(); ++wallIndex)
        {
            if (wallParticles_->host(wallIndex).ownerIndex() >= bodyMotions_.size())
            {
                throw std::invalid_argument("Each SPH wall particle must have a valid rigid owner.");
            }
        }
        for (std::size_t ownerIndex = 0; ownerIndex < bodyMotions_.size(); ++ownerIndex)
        {
            const auto& motion = bodyMotions_[ownerIndex];
            wallParticles_->updateKinematics(ownerIndex,
                                             motion.position,
                                             motion.orientation,
                                             motion.velocity,
                                             motion.angularVelocity,
                                             motion.acceleration,
                                             motion.angularAcceleration);
        }
        acousticCoefficients_.reserve(fluid.size());
        for (std::size_t fluidIndex = 0; fluidIndex < fluid.size(); ++fluidIndex)
        {
            const auto& particle = fluid.host(fluidIndex);
            maximumSupportRadius_ = std::max(maximumSupportRadius_, particle.supportRadius());
            acousticCoefficients_.push_back(computeWallAcousticCoefficients(particle));
        }
        bodyForces_.resize(bodyMotions_.size());
        bodyTorques_.resize(bodyMotions_.size());
        candidateBodyForces_.resize(bodyMotions_.size());
        candidateBodyTorques_.resize(bodyMotions_.size());
        rebuildWallGrid();
        initialized_ = true;
    }

    bool SPHWallBoundaryCpu::requiresAdvectionRefresh() const noexcept
    {
        return advectionNeedsRefresh_;
    }

    void SPHWallBoundaryCpu::prepareAdvection(std::vector<Vec3>& priorForces,
                                              const SPHParticleStorage& fluid,
                                              const std::vector<Real>& volumes)
    {
        if (gridNeedsRefresh_)
        {
            rebuildWallGrid();
        }
        acousticPairs_.clear();
        for (std::size_t fluidIndex = 0; fluidIndex < fluid.size(); ++fluidIndex)
        {
            const auto& particle = fluid.host(fluidIndex);
            wallNeighborhood_.visitNeighbors(
                *wallParticles_,
                particle,
                [&](std::size_t wallIndex, const SPHWallParticle& sample, const Vec3& separation, Real distance)
                {
                    if (distance == 0)
                    {
                        return;
                    }
                    const Real derivative = computeSPHKernelDerivative(distance, particle.smoothingLength());
                    const Vec3 viscosity =
                        computeWallViscosity(particle, sample, derivative, distance, volumes[fluidIndex]);
                    acousticPairs_.push_back(
                        {fluidIndex, wallIndex, separation / distance, distance, derivative, viscosity});
                });
        }
        pressureReactions_.reserve(acousticPairs_.size());
        candidatePressureReactions_.reserve(acousticPairs_.size());
        for (const WallPair& pair : acousticPairs_)
        {
            priorForces[pair.fluidIndex] += pair.viscousForceOnFluid;
        }
        advectionNeedsRefresh_ = false;
    }

    void SPHWallBoundaryCpu::addPressureHalf(SPHParticleStorage& stage,
                                             const std::vector<Vec3>& priorForces,
                                             const std::vector<Real>& volumes)
    {
        std::fill(candidateBodyForces_.begin(), candidateBodyForces_.end(), Vec3{});
        std::fill(candidateBodyTorques_.begin(), candidateBodyTorques_.end(), Vec3{});
        for (const WallPressureReaction& reaction : pressureReactions_)
        {
            addReaction(
                candidateBodyForces_, candidateBodyTorques_, wallParticles_->host(reaction.wallIndex), reaction.force);
        }
        for (const WallPair& pair : acousticPairs_)
        {
            auto& particle = stage.host(pair.fluidIndex);
            const auto& sample = wallParticles_->host(pair.wallIndex);
            const Real wallPressure = computeSPHWallPressure(pair.directionFromWallToFluid,
                                                             particle.inverseMass() * priorForces[pair.fluidIndex],
                                                             sample.acceleration(),
                                                             particle.pressure(),
                                                             particle.density(),
                                                             pair.distance);
            const Vec3 pressureForce = computeSPHWallPressureForce(pair.directionFromWallToFluid,
                                                                   particle.pressure(),
                                                                   wallPressure,
                                                                   pair.radialKernelDerivative,
                                                                   volumes[pair.fluidIndex] * sample.volume());
            particle.addForce(pressureForce);
            const Real densityRate =
                particle.density() * sample.volume() * pair.radialKernelDerivative *
                acousticCoefficients_[pair.fluidIndex].dissipativeVelocityJump(particle.pressure() - wallPressure);
            particle.setDensityRate(particle.densityRate() + densityRate);
            addReaction(candidateBodyForces_, candidateBodyTorques_, sample, -pressureForce - pair.viscousForceOnFluid);
        }
    }

    void SPHWallBoundaryCpu::addDensityHalf(SPHParticleStorage& stage,
                                            std::vector<Vec3>& stagePressureDissipation,
                                            const std::vector<Real>& volumes)
    {
        candidatePressureReactions_.clear();
        for (const WallPair& pair : acousticPairs_)
        {
            auto& particle = stage.host(pair.fluidIndex);
            const auto& sample = wallParticles_->host(pair.wallIndex);
            const Vec3 mirroredDifference = 2 * (particle.velocity() - sample.velocity());
            const Real weightedDerivative = sample.volume() * pair.radialKernelDerivative;
            const Real densityRate =
                particle.density() * weightedDerivative * dot(mirroredDifference, pair.directionFromWallToFluid);
            particle.setDensityRate(particle.densityRate() + densityRate);
            const Vec3 normal = computeSPHWallNormalTowardFluid(sample.normal(), pair.directionFromWallToFluid);
            const Real pressureJump =
                acousticCoefficients_[pair.fluidIndex].dissipativePressureJump(dot(mirroredDifference, normal));
            if (pressureJump != 0)
            {
                const Vec3 dissipation = (volumes[pair.fluidIndex] * weightedDerivative * pressureJump) * normal;
                stagePressureDissipation[pair.fluidIndex] += dissipation;
                candidatePressureReactions_.push_back({pair.wallIndex, -dissipation});
            }
        }
    }

    void SPHWallBoundaryCpu::acceptStep() noexcept
    {
        pressureReactions_.swap(candidatePressureReactions_);
        bodyForces_.swap(candidateBodyForces_);
        bodyTorques_.swap(candidateBodyTorques_);
    }

    void SPHWallBoundaryCpu::addDiagnostics(Real& totalWeight,
                                            Real& weightedCompression,
                                            SPHParticle& particle,
                                            const Vec3& priorForce) const
    {
        // SPHParticle::isValid validates positive reference density; the completed acoustic state has positive density.
        const Real compression = particle.density() / particle.referenceDensity();
        const Real fluidVolume = particle.mass() / particle.density();
        const Vec3 priorAcceleration = particle.inverseMass() * priorForce;
        wallNeighborhood_.visitNeighbors(
            *wallParticles_,
            particle,
            [&](std::size_t, const SPHWallParticle& sample, const Vec3& separation, Real distance)
            {
                const Real weight = sample.volume() * computeSPHKernelValue(distance, particle.smoothingLength());
                totalWeight += weight;
                weightedCompression += weight * compression;
                if (distance == 0)
                {
                    return;
                }
                const Vec3 direction = separation / distance;
                const Real derivative = computeSPHKernelDerivative(distance, particle.smoothingLength());
                particle.setKernelGradientSum(particle.kernelGradientSum() +
                                              (sample.volume() * derivative) * direction);
                const Real wallPressure = computeSPHWallPressure(direction,
                                                                 priorAcceleration,
                                                                 sample.acceleration(),
                                                                 particle.pressure(),
                                                                 particle.density(),
                                                                 distance);
                particle.addForce(computeSPHWallPressureForce(
                    direction, particle.pressure(), wallPressure, derivative, fluidVolume * sample.volume()));
            });
    }

    void SPHWallBoundaryCpu::evaluateEndpointLoads(std::vector<Vec3>& forces,
                                                   std::vector<Vec3>& torques,
                                                   const SPHParticleStorage& fluid,
                                                   const std::vector<Vec3>& fluidPriorForces) const
    {
        forces.assign(bodyMotions_.size(), Vec3{});
        torques.assign(bodyMotions_.size(), Vec3{});
        if (wallParticles_->size() == 0)
        {
            return;
        }

        SPHWallNeighborhood endpointWallNeighborhood;
        const SPHWallNeighborhood* wallNeighborhood = &wallNeighborhood_;
        if (gridNeedsRefresh_)
        {
            endpointWallNeighborhood.rebuild(*wallParticles_, maximumSupportRadius_);
            wallNeighborhood = &endpointWallNeighborhood;
        }

        for (std::size_t fluidIndex = 0; fluidIndex < fluid.size(); ++fluidIndex)
        {
            const auto& particle = fluid.host(fluidIndex);
            // SPHParticle::isValid and accepted acoustic steps guarantee positive fluid density.
            const Real fluidVolume = particle.mass() / particle.density();
            Vec3 priorForce = fluidPriorForces[fluidIndex];
            wallNeighborhood->visitNeighbors(
                *wallParticles_,
                particle,
                [&](std::size_t, const SPHWallParticle& sample, const Vec3&, Real distance)
                {
                    const Real derivative = computeSPHKernelDerivative(distance, particle.smoothingLength());
                    const Vec3 viscosity = computeWallViscosity(particle, sample, derivative, distance, fluidVolume);
                    priorForce += viscosity;
                    addReaction(forces, torques, sample, -viscosity);
                });

            const auto& acoustic = acousticCoefficients_[fluidIndex];
            const Vec3 priorAcceleration = particle.inverseMass() * priorForce;
            wallNeighborhood->visitNeighbors(
                *wallParticles_,
                particle,
                [&](std::size_t, const SPHWallParticle& sample, const Vec3& separation, Real distance)
                {
                    if (distance == 0)
                    {
                        return;
                    }
                    const Vec3 direction = separation / distance;
                    const Real derivative = computeSPHKernelDerivative(distance, particle.smoothingLength());
                    const Real volumeProduct = fluidVolume * sample.volume();
                    const Real wallPressure = computeSPHWallPressure(direction,
                                                                     priorAcceleration,
                                                                     sample.acceleration(),
                                                                     particle.pressure(),
                                                                     particle.density(),
                                                                     distance);
                    const Vec3 pressureForce = computeSPHWallPressureForce(
                        direction, particle.pressure(), wallPressure, derivative, volumeProduct);
                    const Vec3 normal = computeSPHWallNormalTowardFluid(sample.normal(), direction);
                    const Real pressureJump =
                        acoustic.dissipativePressureJump(2 * dot(particle.velocity() - sample.velocity(), normal));
                    const Vec3 dissipation = (volumeProduct * derivative * pressureJump) * normal;
                    addReaction(forces, torques, sample, -pressureForce - dissipation);
                });
        }
    }

    const std::vector<Vec3>& SPHWallBoundaryCpu::bodyForces() const noexcept
    {
        return bodyForces_;
    }

    const std::vector<Vec3>& SPHWallBoundaryCpu::bodyTorques() const noexcept
    {
        return bodyTorques_;
    }

    void SPHWallBoundaryCpu::rebuildWallGrid()
    {
        wallNeighborhood_.rebuild(*wallParticles_, maximumSupportRadius_);
        gridNeedsRefresh_ = false;
    }

    void SPHWallBoundaryCpu::addReaction(std::vector<Vec3>& forces,
                                         std::vector<Vec3>& torques,
                                         const SPHWallParticle& sample,
                                         const Vec3& forceOnWall) const noexcept
    {
        const std::size_t ownerIndex = sample.ownerIndex();
        const Vec3 arm = sample.position() - bodyMotions_[ownerIndex].position;
        forces[ownerIndex] += forceOnWall;
        torques[ownerIndex] += cross(arm, forceOnWall);
    }
} // namespace fundem
