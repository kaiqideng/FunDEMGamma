/// @file sphCouplingCpu.cpp

#include "execution/cpu/SPHWallSampler.h"
#include "geometry/storage/GeometryStorage.h"
#include "geometry/types/myLevelsetGeometry.h"
#include "particle/storage/SPHWallParticleStorage.h"
#include "solver/SPHDEMSolverCpu.h"

#include <cassert>
#include <cmath>
#include <cstddef>

namespace
{
    using namespace fundem;

    constexpr Real k_spacing = 0.02;
    constexpr Real k_timeStep = 0.0001;
    constexpr Real k_gravity = 9.81;
    constexpr Real k_prescribedAcceleration = 40;

    /// Compares two scalars with an absolute floating point tolerance.
    bool isNear(Real value, Real expected, Real tolerance = 1.e-10)
    {
        return std::abs(value - expected) <= tolerance;
    }

    /// Samples the same wall with two independently padded SDF grids.
    void testWallSampling()
    {
        GeometryStorage geometries;
        levelset::BoxWall wall({0.06, 0.40, 0.40});
        wall.buildLevelsetGrid(0.01, 4, true);
        const std::size_t firstIndex = geometries.add(wall);
        wall.buildLevelsetGrid(0.01, 6, true);
        const std::size_t secondIndex = geometries.add(wall);

        const SPHWallSampler sampler;
        SPHWallParticleStorage first;
        SPHWallParticleStorage second;
        sampler.sample(first, geometries, firstIndex, 0, k_spacing);
        sampler.sample(second, geometries, secondIndex, 3, k_spacing);
        assert(first.size() > 0 && first.size() == second.size());
        Real totalVolume = 0;
        for (std::size_t index = 0; index < first.size(); ++index)
        {
            const auto& firstParticle = first.host(index);
            const auto& secondParticle = second.host(index);
            assert(firstParticle.ownerIndex() == 0 && secondParticle.ownerIndex() == 3);
            assert(norm(firstParticle.localPosition() - secondParticle.localPosition()) < 1.e-10);
            assert(norm(firstParticle.localNormal() - secondParticle.localNormal()) < 1.e-8);
            assert(isNear(firstParticle.volume(), secondParticle.volume()));
            totalVolume += firstParticle.volume();
        }
        assert(isNear(totalVolume, 0.06 * 0.40 * 0.40, 0.0002));
    }

    /// Verifies rigid point motion, normal rotation, and owner isolation.
    void testWallKinematics()
    {
        SPHWallParticleStorage walls;
        walls.add(SPHWallParticle({1, 0, 0}, {1, 0, 0}, 1, 0));
        walls.add(SPHWallParticle({3, 2, 1}, {0, 0, 1}, 1, 1));
        const Real halfTurnComponent = std::sqrt(0.5);
        const Quaternion orientation{halfTurnComponent, 0, 0, halfTurnComponent};
        walls.updateKinematics(0, {4, 5, 6}, orientation, {1, 2, 3}, {0, 0, 2}, {0.5, 1, 2}, {0, 0, 3});

        const auto& moving = walls.host(0);
        assert(norm(moving.position() - Vec3{4, 6, 6}) < 1.e-12);
        assert(norm(moving.normal() - Vec3{0, 1, 0}) < 1.e-12);
        assert(norm(moving.velocity() - Vec3{-1, 2, 3}) < 1.e-12);
        assert(norm(moving.acceleration() - Vec3{-2.5, -3, 2}) < 1.e-12);
        assert(norm(walls.host(1).position() - Vec3{3, 2, 1}) < 1.e-12);
    }

    /// Checks that the acoustic update and its wall reaction exchange equal and opposite pair forces.
    void testWallReaction()
    {
        constexpr Real wallVolume = k_spacing * k_spacing * k_spacing;
        SPHWallParticleStorage walls;
        walls.add(SPHWallParticle({0.02, 0, 0}, {0, 0, 1}, wallVolume, 0));
        SPHWallBodyMotion motion;
        motion.position = {-0.02, 0, 0};
        SPHWallBoundaryCpu boundary;
        boundary.setWallParticles(walls);
        boundary.setBodyMotions({motion});

        SPHSolverCpu fluid;
        fluid.setDomain({-0.3, -0.3, -0.3}, {0.3, 0.3, 0.3});
        const Vec3 gravity{0, 0, -k_gravity};
        fluid.setGravity(gravity);
        fluid.setWallBoundary(boundary);
        SPHParameters parameters;
        parameters.spacing = k_spacing;
        parameters.smoothingLength = 1.3 * k_spacing;
        parameters.soundSpeed = 30;
        SPHParticle particle({0, 0, 0.01}, parameters);
        particle.setDensity(1004);
        fluid.addParticle(particle);
        fluid.initialize();

        const Real elapsed = fluid.step(k_timeStep);
        const Vec3 fluidMomentum = particle.mass() * fluid.particles().host(0).velocity();
        const Vec3 gravityMomentum = (particle.mass() * elapsed) * gravity;
        const Vec3 reactionForce = boundary.bodyForces()[0];
        assert(reactionForce.z < 0);
        assert(norm(fluidMomentum - gravityMomentum + elapsed * reactionForce) < 1.e-12);
        assert(isNear(boundary.bodyTorques()[0].y, -0.02 * reactionForce.z));
    }

    /// Models a fixed or free wall receiving load from one pressurized fluid particle.
    class CouplingCase final : public SPHDEMSolverCpu
    {
    public:
        /// Creates a CPU coupling case with the chosen rigid wall mobility.
        CouplingCase(SPHSolverCpu& fluid, bool fixed, bool prescribed = false) noexcept
            : SPHDEMSolverCpu(fluid), fluid_(fluid), fixed_(fixed), prescribed_(prescribed)
        {
        }

        /// Builds the wall geometry, rigid body and pressurized fluid state.
        void configure() override
        {
            setDomain({-0.3, -0.3, -0.3}, {0.3, 0.3, 0.3});
            setGravity({0, 0, -k_gravity});
            setTimeStep(k_timeStep);
            setWallSamplingSpacing(k_spacing);
            const char* output = fixed_ ? "sph-test-fixed-wall" : "sph-test-free-wall";
            setOutputDirectory(prescribed_ ? "sph-test-prescribed-wall" : output);
            addSteps(3);

            ParticleMaterial material;
            material.setDensity(200);
            material.setYoungModulus(1.e7);
            material.setPoissonRatio(0.25);
            const int materialIndex = static_cast<int>(add(material));

            levelset::BoxParticle box({0.12, 0.12, 0.06});
            box.buildLevelsetGrid(0.01, 4, fixed_);
            const int geometryIndex = static_cast<int>(add(box));
            LevelSetParticle wall;
            wall.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, materialIndex);
            if (fixed_)
            {
                wall.setInfiniteMass();
            }
            wall.setPosition({0, 0, -0.03});
            add(wall);

            SPHParameters parameters;
            parameters.spacing = k_spacing;
            parameters.smoothingLength = 1.3 * k_spacing;
            parameters.soundSpeed = 25;
            parameters.dynamicViscosity = 0.001;
            SPHParticle particle({0.03, 0, 0.01}, parameters);
            particle.setDensity(1005);
            fluid_.addParticle(particle);
        }

    private:
        /// Applies an accelerating vertical motion through the original native hook.
        void applyPrescribedMotionCpu(const DEMHostParticleMotion<Sphere>&,
                                      const DEMHostParticleMotion<LevelSetParticle>& levelSetMotion,
                                      std::size_t evaluationStep) override
        {
            if (prescribed_)
            {
                const Real evaluationTime = static_cast<Real>(evaluationStep) * k_timeStep;
                const auto wall = levelSetMotion[0];
                wall.position.z = -0.03 + 0.5 * k_prescribedAcceleration * evaluationTime * evaluationTime;
                wall.velocity.z = k_prescribedAcceleration * evaluationTime;
            }
        }

        SPHSolverCpu& fluid_; ///< Fluid state owned by the test.
        bool fixed_; ///< True if the native wall has infinite mass.
        bool prescribed_; ///< True for the acceleration prescribed in the native hook.
    };

    /// Confirms initial pressure load, lever-arm torque, coupled clocks and native free-body response.
    void testCoupling(bool fixed)
    {
        SPHSolverCpu fluid;
        CouplingCase coupled(fluid, fixed);
        coupled.configure();
        coupled.initialize();
        assert(coupled.levelSetForces().size() == 1);
        assert(coupled.levelSetForces()[0].z < 0);
        assert(coupled.levelSetTorques()[0].y > 0);
        const Real initialPosition = coupled.bodies().host(0).position().z;

        coupled.step();
        assert(isNear(coupled.time(), k_timeStep));
        assert(isNear(fluid.time(), coupled.time()));
        assert(coupled.stepIndex() == 1);
        assert(coupled.levelSetForces()[0].z < 0);
        assert(fluid.particles().host(0).velocity().z > 0);
        if (fixed)
        {
            assert(coupled.bodies().host(0).position().z == initialPosition);
        }
        else
        {
            assert(coupled.bodies().host(0).position().z < initialPosition);
            assert(coupled.bodies().host(0).angularVelocity().y > 0);
        }
        coupled.advanceTo(3 * k_timeStep);
        assert(isNear(coupled.time(), fluid.time()));
        assert(coupled.stepIndex() == 3);
        coupled.finalize();
    }
    /// Verifies that moving-wall acceleration changes the fluid response through the native motion hook.
    void testPrescribedCoupling()
    {
        SPHSolverCpu staticFluid;
        SPHSolverCpu movingFluid;
        CouplingCase staticWall(staticFluid, true);
        CouplingCase movingWall(movingFluid, true, true);
        staticWall.configure();
        movingWall.configure();
        staticWall.initialize();
        movingWall.initialize();
        assert(isNear(staticWall.levelSetForces()[0].z, movingWall.levelSetForces()[0].z));

        staticWall.advanceTo(3 * k_timeStep);
        movingWall.advanceTo(3 * k_timeStep);
        assert(movingWall.bodies().host(0).position().z > -0.03);
        assert(movingWall.levelSetForces()[0].z < staticWall.levelSetForces()[0].z);
        assert(movingFluid.particles().host(0).velocity().z > staticFluid.particles().host(0).velocity().z);
        assert(isNear(movingFluid.time(), movingWall.time()));
        staticWall.finalize();
        movingWall.finalize();
    }

    /// Keeps completed fluid rows readable and allows wall-free stepping after the coupling owner is destroyed.
    void testCoupledLifetime()
    {
        SPHSolverCpu fluid;
        {
            CouplingCase coupled(fluid, true);
            coupled.configure();
            coupled.initialize();
            coupled.step();
            coupled.finalize();
        }

        std::vector<Vec3> forces(1);
        std::vector<Vec3> torques(1);
        fluid.evaluateWallLoads(forces, torques);
        assert(forces.empty() && torques.empty());
        const Real previousTime = fluid.time();
        fluid.step(k_timeStep);
        assert(fluid.time() > previousTime);
    }

} // namespace

/// Checks wall quadrature and force transfer through Gamma's native CPU solver.
int main()
{
    testWallSampling();
    testWallKinematics();
    testWallReaction();
    testCoupling(true);
    testCoupling(false);
    testPrescribedCoupling();
    testCoupledLifetime();
}
