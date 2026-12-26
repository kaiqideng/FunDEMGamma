/// @file levelSetVerletEnvelope.cpp
#include "execution/cpu/contactSearch.h"
#include "execution/cpu/interactionForceAssembly.h"
#include "execution/cpu/updateParticleSpatialGridCellMapping.h"
#include "geometry/types/myLevelsetGeometry.h"

#if FUNDEMGAMMA_HAS_CUDA
#include "../CudaTestStream.h"
#include "execution/gpu/contactSearchKernel.h"
#include "execution/gpu/interactionForceAssemblyKernel.h"
#include "execution/gpu/updateParticleSpatialGridCellMappingKernel.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <vector>

namespace
{
    using namespace fundem;
    using ContactKey = std::tuple<int, int, int>;
    constexpr int k_wall = 1;
    constexpr int k_rotationSteps = 72;
    constexpr Real k_timeStep = 0.01;

    struct StepObservation
    {
        std::map<ContactKey, LevelSetContact> contacts_;
        Vec3 wallTorque_{};
        LevelSetParticleVerletReferencePose particleReferencePose_{};
        LevelSetParticleVerletReferencePose nodeReferencePose_{};
    };

    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    std::vector<StepObservation> observeSweep(bool useEnvelope, bool useDevice)
    {
        GeometryStorage geometries;
        levelset::BoxParticle grain({0.25, 0.25, 0.25});
        grain.setTargetSurfaceSpacing(0.125);
        grain.buildLevelsetGrid(0.125);
        const int grainGeometry = geometries.add(grain);
        // The asymmetric cross-section forces the exact SDF contacts to appear and disappear during pure spin.
        levelset::BoxParticle wall({0.75, 1.25, 0.375});
        wall.setTargetSurfaceSpacing(0.1875);
        wall.buildLevelsetGrid(0.125);
        if (useEnvelope)
        {
            wall.setVerletEnvelopeAxis(LevelSetVerletEnvelopeAxis::X);
        }
        const int wallGeometry = geometries.add(wall);

        ParticleMaterialStorage materials(1);
        materials.host(0).setDensity(1);
        materials.host(0).setYoungModulus(1000);
        LevelSetContactMaterialStorage laws(1);
        auto& law = laws.host(0);
        law.setParticleMaterialIndices(materials, 0, 0);
        law.setNormalStiffnessPerUnitArea(256);
        law.setTangentialStiffnessPerUnitArea(64);
        law.setTangentialFrictionCoefficient(1);

        LevelSetParticleStorage particles(2);
        particles.host(0).setGeometryAndParticleMaterialIndices(geometries, materials, grainGeometry, 0);
        particles.host(0).setPosition({0.4375, 0.42, 0});
        particles.host(k_wall).setGeometryAndParticleMaterialIndices(geometries, materials, wallGeometry, 0);
        particles.host(k_wall).setInfiniteMass();
        particles.host(k_wall).setAngularVelocity(Vec3::unitX());

        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(particles, geometries, {-3, -3, -3}, {3, 3, 3});
        LevelSetInteractionStorage interactions;
        interactions.build(particles, geometries);
        const BondMaterialStorage bondMaterials;

#if FUNDEMGAMMA_HAS_CUDA
        const auto searchAndAssembleDevice = [&](cudaStream_t stream)
        {
            launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles, stream);
            interactions.captureContactHistory(stream);
            const int contactCount =
                useEnvelope
                    ? launchSearchLevelSetParticleVerletContacts(
                          interactions, particles, geometries, levelSetParticleSpatialGrid, {}, {}, 0.06, 0.03, stream)
                    : launchSearchLevelSetLevelSetContacts(
                          interactions, particles, geometries, levelSetParticleSpatialGrid, stream);
            launchAssembleInteractionForces(
                particles, interactions, laws, bondMaterials, k_timeStep, stream);
            interactions.contacts().download(stream);
            particles.download<RigidBody::TorqueField>(stream);
            if (useEnvelope)
            {
                interactions.particleNeighborReferencePoses().download(stream);
                interactions.surfaceNodeNeighborReferencePoses().download(stream);
            }
            return contactCount;
        };
        std::optional<test::CudaTestStream> deviceStream;
        if (useDevice)
        {
            deviceStream.emplace();
            const auto stream = deviceStream->get();
            geometries.upload(stream);
            laws.upload(stream);
            particles.upload(stream);
            levelSetParticleSpatialGrid.upload(stream);
            interactions.upload(stream);
        }
#else
        require(!useDevice, "This test executable lacks CUDA support.");
#endif

        std::vector<StepObservation> observations;
        for (int step = 0; step <= k_rotationSteps + 2; ++step)
        {
            auto& wallParticle = particles.host(k_wall);
            // Start at the narrow orientation so the initial node count is smaller than later in the sweep.
            const Real angle = k_pi / 2 + (2 * k_pi * std::min(step, k_rotationSteps)) / k_rotationSteps;
            const Quaternion spin{std::cos(angle / 2), std::sin(angle / 2), 0, 0};
            const Quaternion tilt = step == k_rotationSteps + 2
                ? Quaternion{std::cos(0.1), 0, std::sin(0.1), 0} : Quaternion{};
            wallParticle.setOrientation(tilt * spin);
            wallParticle.setPosition(step > k_rotationSteps ? Vec3{0.12, 0.05, 0} : Vec3{});
            for (std::size_t row = 0; row < particles.size(); ++row)
            {
                particles.host(row).setForce({});
                particles.host(row).setTorque({});
            }

            int contactCount;
#if FUNDEMGAMMA_HAS_CUDA
            if (deviceStream)
            {
                const auto stream = deviceStream->get();
                particles.upload(stream);
                contactCount = searchAndAssembleDevice(stream);
            }
            else
#endif
            {
                launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, particles);
                interactions.captureContactHistory();
                contactCount =
                    useEnvelope
                        ? launchSearchLevelSetParticleVerletContacts(
                              interactions, particles, geometries, levelSetParticleSpatialGrid, {}, {}, 0.06, 0.03)
                        : launchSearchLevelSetLevelSetContacts(
                              interactions, particles, geometries, levelSetParticleSpatialGrid);
                launchAssembleInteractionForces(particles, interactions, laws, bondMaterials, k_timeStep);
            }
            auto& observation = observations.emplace_back();
            for (int row = 0; row < contactCount; ++row)
            {
                const auto& contact = interactions.contacts().host(row);
                observation.contacts_.emplace(ContactKey{
                    contact.masterParticleIndex(), contact.globalSurfaceNodeIndex(),
                    contact.slaveParticleIndex()}, contact);
            }
            observation.wallTorque_ = particles.host(k_wall).torque();
            if (useEnvelope)
            {
                observation.particleReferencePose_ = interactions.particleNeighborReferencePoses().host(k_wall);
                observation.nodeReferencePose_ = interactions.surfaceNodeNeighborReferencePoses().host(k_wall);
            }
        }
        return observations;
    }

    using SphereContactMap = std::map<int, SphereRelatedContact>;

    std::vector<SphereContactMap> observeSphereWallContacts(bool useEnvelope, bool useDevice)
    {
        GeometryStorage geometries;
        levelset::BoxWall wall({0.5, 1.0, 0.5});
        wall.buildLevelsetGrid(0.0625, 8);
        wall.setVerletEnvelopeAxis(LevelSetVerletEnvelopeAxis::X);
        const int wallGeometry = geometries.add(wall);
        if (useEnvelope)
        {
            geometries.buildSphereContactEnvelopes(0.125);
            const Real narrowAxialMaximum = geometries.geometry(wallGeometry).sphereContactEnvelopeBounds()[3];
            geometries.buildSphereContactEnvelopes(0.1875);
            require(geometries.geometry(wallGeometry).hasSphereContactEnvelope() &&
                    geometries.geometry(wallGeometry).sphereContactEnvelopeBounds()[3] > narrowAxialMaximum,
                    "The sphere envelope did not expand when the largest configured radius increased.");
        }

        ParticleMaterialStorage materials(1);
        auto& material = materials.host(0);
        material.setDensity(1000);
        material.setYoungModulus(10000);
        material.setPoissonRatio(0.25);

        LevelSetParticleStorage walls(1);
        walls.host(0).setGeometryAndParticleMaterialIndices(geometries, materials, wallGeometry, 0);
        walls.host(0).setInfiniteMass();

        SphereStorage spheres(5);
        // These first two spheres sample the positive-SDF side of the axial face.
        spheres.host(0).setPosition({0.40625, 0, 0});
        spheres.host(1).setPosition({0.4375, 0, 0});
        spheres.host(2).setPosition({0.40625, 0, 0});
        spheres.host(3).setPosition({0.125, 0.55, 0});
        spheres.host(4).setPosition({0.8125, 0, 0});
        for (std::size_t i = 0; i < spheres.size(); ++i)
        {
            spheres.host(i).setRadiusAndParticleMaterialIndex(materials, i < 2 ? 0.1875 : 0.125, 0);
        }
        SpatialGridStorage levelSetParticleSpatialGrid;
        levelSetParticleSpatialGrid.build(walls, geometries, {-2, -2, -2}, {2, 2, 2});
        SphereRelatedInteractionStorage interactions;
        interactions.build(spheres);
#if FUNDEMGAMMA_HAS_CUDA
        std::optional<test::CudaTestStream> deviceStream;
        if (useDevice)
        {
            deviceStream.emplace();
            const auto stream = deviceStream->get();
            spheres.upload(stream);
            geometries.upload(stream);
            levelSetParticleSpatialGrid.upload(stream);
            interactions.upload(stream);
        }
#else
        require(!useDevice, "This test executable lacks CUDA support.");
#endif
        std::vector<SphereContactMap> result;
        for (const Real angle : {Real{0}, k_pi / 4, k_pi / 2, k_pi})
        {
            const Quaternion spin{std::cos(angle / 2), std::sin(angle / 2), 0, 0};
            const Quaternion tilt = angle == k_pi
                ? Quaternion{std::cos(0.1), 0, std::sin(0.1), 0} : Quaternion{};
            walls.host(0).setOrientation(tilt * spin);
            int contactCount;
#if FUNDEMGAMMA_HAS_CUDA
            if (deviceStream)
            {
                const auto stream = deviceStream->get();
                walls.upload(stream);
                launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, walls, stream);
                contactCount = launchSearchSphereLevelSetContacts(
                    interactions, spheres, walls, geometries, levelSetParticleSpatialGrid, stream);
                interactions.contacts().download(stream);
            }
            else
#endif
            {
                launchUpdateParticleSpatialGridCellMapping(levelSetParticleSpatialGrid, walls);
                contactCount = launchSearchSphereLevelSetContacts(
                    interactions, spheres, walls, geometries, levelSetParticleSpatialGrid);
            }
            auto& contacts = result.emplace_back();
            for (int row = 0; row < contactCount; ++row)
            {
                const auto& contact = interactions.contacts().host(row);
                require(contact.slaveParticleIndex() == 0 &&
                        contacts.emplace(contact.masterParticleIndex(), contact).second,
                        "The sphere envelope produced duplicate or invalid contact keys.");
            }
        }
        return result;
    }

    void checkSphereContactEnvelope(bool useDevice)
    {
        const auto direct = observeSphereWallContacts(false, useDevice);
        const auto filtered = observeSphereWallContacts(true, useDevice);
        const auto& initial = direct.front();
        require(initial.count(0) == 1 && isNearlyEqual(initial.at(0).overlap(), 0.03125),
                "The positive-only cell must carry a penetrating sphere contact.");
        require(initial.count(1) == 1 && initial.at(1).overlap() == 0,
                "The positive-only cell must include zero-overlap tangency.");
        require(initial.count(2) == 0 && initial.count(4) == 0,
                "The small sphere and the sphere outside the SDF grid must miss.");
        require(initial.count(3) == 1 && direct[2].count(3) == 0,
                "The wall spin must change the transverse sphere contact.");
        for (std::size_t step = 0; step < direct.size(); ++step)
        {
            require(filtered[step].size() == direct[step].size(), "Sphere envelope changed the exact contact count.");
            for (const auto& [owner, contact] : direct[step])
            {
                const auto other = filtered[step].find(owner);
                require(other != filtered[step].end() &&
                        isNearlyEqual(contact.overlap(), other->second.overlap()) &&
                        isNearlyEqual(contact.point(), other->second.point()) &&
                        isNearlyEqual(contact.normal(), other->second.normal()),
                        "Sphere envelope changed a sphere-wall contact.");
            }
        }
    }

    void checkSweep(bool useDevice)
    {
        const auto reference = observeSweep(false, useDevice);
        const auto cached = observeSweep(true, useDevice);
        bool hasContacts = false;
        bool hasNonzeroTorque = false;
        for (std::size_t step = 0; step < reference.size(); ++step)
        {
            const auto& expected = reference[step];
            const auto& actual = cached[step];
            hasContacts |= !expected.contacts_.empty();
            hasNonzeroTorque |= norm(expected.wallTorque_) > 1e-8;
            require(expected.contacts_.size() == actual.contacts_.size(), "Envelope changed the exact contact count.");
            for (const auto& [key, contact] : expected.contacts_)
            {
                const auto found = actual.contacts_.find(key);
                require(found != actual.contacts_.end(), "Envelope dropped an exact node-wall contact.");
                const auto& other = found->second;
                require(isNearlyEqual(contact.overlap(), other.overlap()) &&
                        isNearlyEqual(contact.normal(), other.normal()) &&
                        isNearlyEqual(contact.force(), other.force()) &&
                        isNearlyEqual(contact.tangentialSpringDeformation(), other.tangentialSpringDeformation()),
                        "Envelope changed the exact contact or its friction history.");
            }
            require(isNearlyEqual(expected.wallTorque_, actual.wallTorque_),
                    "Envelope changed the rotating wall torque.");
            if (step <= k_rotationSteps)
            {
                require(actual.particleReferencePose_.orientation_ ==
                                cached.front().particleReferencePose_.orientation_ &&
                            actual.nodeReferencePose_.orientation_ == cached.front().nodeReferencePose_.orientation_,
                        "Pure spin caused one of the candidate tables to rebuild.");
            }
            else if (step == k_rotationSteps + 1)
            {
                require(actual.particleReferencePose_.position_ != cached[step - 1].particleReferencePose_.position_ &&
                        actual.nodeReferencePose_.position_ != cached[step - 1].nodeReferencePose_.position_,
                        "Translation past the buffer did not refresh both candidate tables.");
            }
            else
            {
                require(actual.particleReferencePose_.orientation_ !=
                                cached[step - 1].particleReferencePose_.orientation_ &&
                            actual.nodeReferencePose_.orientation_ != cached[step - 1].nodeReferencePose_.orientation_,
                        "Tilt past the buffer did not refresh both candidate tables.");
            }
        }
        require(hasContacts, "The sweep must produce some contacts.");
        require(reference.front().contacts_.empty(), "The narrow starting orientation must have no contact.");
        require(hasNonzeroTorque, "The sweep must generate a nonzero reaction torque.");
    }
}

int main(int argc, char* argv[])
{
    try
    {
        require(argc == 2, "Usage: levelSetVerletEnvelope cpu|gpu");
        const std::string_view backend = argv[1];
        require(backend == "cpu" || backend == "gpu", "Unknown backend for the envelope test.");
        checkSweep(backend == "gpu");
        checkSphereContactEnvelope(backend == "gpu");
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "Level-set Verlet envelope: %s\n", error.what());
        return 1;
    }
}
