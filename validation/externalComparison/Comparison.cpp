/// @file Comparison.cpp
#include "Comparison.h"

#include "execution/sharedCore/motionFunction.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace fundem::validation
{
    namespace
    {
        /// Appends one Cartesian vector to a CSV row.
        void writeVector(std::ostream& stream, const Vec3& value)
        {
            stream << ',' << value.x << ',' << value.y << ',' << value.z;
        }
    }

    ComparisonSolver::ComparisonSolver(
        std::string_view caseId, const std::filesystem::path& outputDirectory, bool halfStep)
        : caseId_(caseId), outputDirectory_(outputDirectory), refinementFactor_(halfStep ? 2 : 1)
    {
        if (outputDirectory.has_parent_path())
        {
            std::filesystem::create_directories(outputDirectory.parent_path());
        }
        if (!std::filesystem::create_directory(outputDirectory))
        {
            throw std::runtime_error("Choose a new comparison output directory: " + outputDirectory.string());
        }
        trajectory_.open(outputDirectory_ / "trajectory.csv");
        contacts_.open(outputDirectory_ / "contacts.csv");
        comparisons_.open(outputDirectory_ / "comparison.csv");
        if (!trajectory_ || !contacts_ || !comparisons_)
        {
            throw std::runtime_error("Cannot write comparison output tables.");
        }
        trajectory_ << std::setprecision(std::numeric_limits<Real>::max_digits10)
                    << "step,time,id,kind,x,y,z,vx,vy,vz,wx,wy,wz,fx,fy,fz,tx,ty,tz,translational_kinetic_energy\n";
        contacts_ << std::setprecision(std::numeric_limits<Real>::max_digits10)
                  << "step,time,family,master,slave,overlap,normal_force,fx,fy,fz,elastic_energy\n";
        comparisons_ << std::setprecision(std::numeric_limits<Real>::max_digits10)
                     << "step,time,quantity,target,expected,actual,error_kind,error,tolerance,passed\n";
    }

    void ComparisonSolver::configure()
    {
        setExecutionCpu(1);
        setOutputDirectory(outputDirectory_.string());
        settings_ = caseId_.compare(0, 4, "pfc-") == 0
            ? configurePfcCase(*this, caseId_)
            : configureLammpsCase(*this, caseId_);
        setGravity(settings_.gravity_);
        setTimeStep(settings_.timeStep_ / refinementFactor_);
        addSteps(static_cast<std::size_t>(settings_.steps_) * refinementFactor_);
    }

    void ComparisonSolver::writeSummary()
    {
        trajectory_.close();
        contacts_.close();
        comparisons_.close();
        if (!trajectory_ || !contacts_ || !comparisons_)
        {
            throw std::runtime_error("Writing comparison output tables failed.");
        }
        if (stepIndex() != static_cast<std::size_t>(settings_.steps_) * refinementFactor_ ||
            checksEvaluated_ != settings_.checks_.size())
        {
            throw std::runtime_error("The run did not reach the source duration or all source checkpoints.");
        }
        std::ofstream summary(outputDirectory_ / "summary.txt");
        summary << std::setprecision(std::numeric_limits<Real>::max_digits10)
                << "Case: " << caseId_ << '\n'
                << "Family: " << settings_.family_ << '\n'
                << "Historical Beta outcome: " << settings_.historicalOutcome_ << '\n'
                << "Native backend: cpu\n"
                << "Refinement factor: " << refinementFactor_ << '\n'
                << "Time step [s]: " << settings_.timeStep_ / refinementFactor_ << '\n'
                << "Completed steps: " << stepIndex() << '\n'
                << "Completed time [s]: " << time() << '\n'
                << "Configured checks evaluated: " << checksEvaluated_ << '\n'
                << "Configured checks passed: " << checksPassed_ << '\n';
        summary.close();
        if (!summary)
        {
            throw std::runtime_error("Writing comparison summary failed.");
        }
        std::cout << caseId_ << " | " << stepIndex() << " steps | "
                  << checksPassed_ << '/' << checksEvaluated_ << " configured checks passed\n";
    }

    int ComparisonSolver::addParticleMaterial(Real youngModulus, Real poissonRatio, Real restitution, Real density)
    {
        ParticleMaterial material;
        material.setYoungModulus(youngModulus);
        material.setPoissonRatio(poissonRatio);
        material.setDensity(density);
        const int materialIndex = static_cast<int>(add(material));
        materialRestitutions_.push_back(restitution);
        return materialIndex;
    }

    int ComparisonSolver::addSphere(
        const std::string& id, const Vec3& position, const Vec3& velocity, const Vec3& angularVelocity,
        const Quaternion& orientation, int materialIndex, Real radius)
    {
        Sphere sphere;
        sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), radius, materialIndex);
        sphere.setPosition(position);
        sphere.setOrientation(orientation);
        sphere.setVelocity(velocity);
        sphere.setAngularVelocity(angularVelocity);
        const auto index = add(sphere);
        bodies_.push_back({id, true, index, position, velocity});
        return static_cast<int>(index);
    }

    int ComparisonSolver::addWall(
        const std::string& id, const GeometryInput& geometry,
        const Vec3& position, const Vec3& velocity, const Vec3& angularVelocity,
        const Quaternion& orientation, int materialIndex)
    {
        LevelSetParticle wall;
        wall.setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), add(geometry), materialIndex);
        wall.setPosition(position);
        wall.setOrientation(orientation);
        wall.setVelocity(velocity);
        wall.setAngularVelocity(angularVelocity);
        wall.setInfiniteMass();
        const auto index = add(wall);
        bodies_.push_back({id, false, index, position, velocity});
        return static_cast<int>(index);
    }

    void ComparisonSolver::setContactPair(
        const std::array<Real, 4>& stiffness, const std::array<Real, 4>& damping,
        const std::array<Real, 3>& friction, int first, int second,
        bool linearStiffnessEnabled, bool dashpotEnabled)
    {
        LinearContactMaterial pair;
        pair.setParticleMaterialIndices(particleMaterials(), first, second);
        pair.setNormalStiffness(stiffness[0]);
        pair.setSlidingStiffness(stiffness[1]);
        pair.setRollingStiffness(stiffness[2]);
        pair.setTorsionalStiffness(stiffness[3]);
        pair.setNormalDampingCoefficient(damping[0]);
        pair.setSlidingDampingCoefficient(damping[1]);
        pair.setRollingDampingCoefficient(damping[2]);
        pair.setTorsionalDampingCoefficient(damping[3]);
        pair.setSlidingFrictionCoefficient(friction[0]);
        pair.setRollingFrictionCoefficient(friction[1]);
        pair.setTorsionalFrictionCoefficient(friction[2]);
        pair.setStiffnessEnabled(linearStiffnessEnabled);
        pair.setDashpotDampingEnabled(dashpotEnabled);

        // Transfer the source harmonic restitution from the old bulk materials to the Gamma pair.
        const Real firstRestitution = materialRestitutions_.at(first);
        const Real secondRestitution = materialRestitutions_.at(second);
        const Real restitutionSum = firstRestitution + secondRestitution;
        pair.setRestitutionCoefficient(restitutionSum == 0
            ? 0 : 2 * firstRestitution * secondRestitution / restitutionSum);
        add(pair);
    }

    void ComparisonSolver::setDragRate(Real dragRate) noexcept
    {
        dragRate_ = dragRate;
    }

    const RigidBody& ComparisonSolver::particle(const Body& body) const
    {
        if (body.sphere_)
        {
            return spheres().host(body.index_);
        }
        return levelSetParticles().host(body.index_);
    }

    void ComparisonSolver::applyExternalLoadsCpu(
        const DEMParticleStatesHost<Sphere>& sphereStates,
        const DEMParticleStatesHost<LevelSetParticle>&,
        const SphereRelatedInteractionStorage& sphereSphere,
        const SphereRelatedInteractionStorage& sphereLevelSet,
        const LevelSetInteractionStorage&,
        std::size_t evaluationStep)
    {
        if (dragRate_ != 0)
        {
            for (std::size_t row = 0; row < sphereStates.size_; ++row)
            {
                const Real inverseMass = spheres().host(row).inverseMass();
                if (inverseMass > 0)
                {
                    const auto sphere = sphereStates[row];
                    sphere.force_ -= (dragRate_ / inverseMass) * sphere.velocity_;
                }
            }
        }

        const std::size_t sampleStride = caseId_.compare(0, 4, "pfc-") == 0 ? 10 * refinementFactor_ : 1;
        if (evaluationStep % sampleStride != 0)
        {
            return;
        }

        const Real sampleTime = time();
        const Real halfTimeStep = (0.5 * settings_.timeStep_) / refinementFactor_;
        Real translationalEnergy{0};
        Real momentumX{0};
        for (auto& body : bodies_)
        {
            const auto& state = particle(body);
            body.completedVelocity_ = state.velocity();
            body.completedAngularVelocity_ = state.angularVelocity();
            const Real inverseMass = state.inverseMass();
            Real kineticEnergy{0};
            if (inverseMass > 0)
            {
                if (evaluationStep != 0)
                {
                    // The load callback sees the half-step velocities. Finish the kick on the sampled copies.
                    integrateLinearVelocity(
                        body.completedVelocity_, state.force(), settings_.gravity_, inverseMass, halfTimeStep);
                    integrateAngularVelocity(
                        body.completedAngularVelocity_, state.torque(), state.orientation(), state.inertiaTensor(),
                        state.inverseInertiaTensor(), halfTimeStep);
                }
                kineticEnergy = 0.5 * normSquared(body.completedVelocity_) / inverseMass;
                momentumX += body.completedVelocity_.x / inverseMass;
            }
            if (!isFinite(state.position()) || !isFinite(body.completedVelocity_) ||
                !isFinite(body.completedAngularVelocity_) || !isFinite(state.force()) ||
                !isFinite(state.torque()) || !isFinite(kineticEnergy))
            {
                throw std::runtime_error("Non-finite validation state at step " + std::to_string(evaluationStep));
            }
            translationalEnergy += kineticEnergy;
            trajectory_ << evaluationStep << ',' << sampleTime << ',' << body.id_ << ','
                        << (body.sphere_ ? "sphere" : "wall");
            writeVector(trajectory_, state.position());
            writeVector(trajectory_, body.completedVelocity_);
            writeVector(trajectory_, body.completedAngularVelocity_);
            writeVector(trajectory_, state.force());
            writeVector(trajectory_, state.torque());
            trajectory_ << ',' << kineticEnergy << '\n';
        }

        Real normalForce{0};
        Real maximumOverlap{0};
        Real elasticEnergy{0};
        const auto collectContacts = [&](const SphereRelatedInteractionStorage& interactions, const char* family)
        {
            const auto& contacts = interactions.contacts();
            const int activeContactCount = interactions.contactCount();
            for (int row = 0; row < activeContactCount; ++row)
            {
                const auto& contact = contacts.host(row);
                const Real signedLoad = dot(contact.force(), contact.normal());
                const Real energy = contact.normalElasticEnergy() + contact.slidingElasticEnergy() +
                    contact.rollingElasticEnergy() + contact.torsionalElasticEnergy();
                if (!isFinite(signedLoad) || !isFinite(contact.overlap()) || !isFinite(energy))
                {
                    throw std::runtime_error("Non-finite contact observable at step " + std::to_string(evaluationStep));
                }
                normalForce += std::abs(signedLoad);
                maximumOverlap = std::max(maximumOverlap, contact.overlap());
                elasticEnergy += energy;
                contacts_ << evaluationStep << ',' << sampleTime << ',' << family << ','
                          << contact.masterParticleIndex() << ',' << contact.slaveParticleIndex() << ','
                          << contact.overlap() << ',' << signedLoad;
                writeVector(contacts_, contact.force());
                contacts_ << ',' << energy << '\n';
            }
        };
        collectContacts(sphereSphere, "sphere-sphere");
        collectContacts(sphereLevelSet, "sphere-LS");

        for (const auto& check : settings_.checks_)
        {
            if (static_cast<std::size_t>(check.step_) * refinementFactor_ != evaluationStep)
            {
                continue;
            }
            const Real actual = measure(
                check, normalForce, maximumOverlap, translationalEnergy + elasticEnergy, momentumX);
            Real error = std::abs(actual - check.expected_);
            if (check.errorKind_ == "relative")
            {
                if (check.expected_ == 0)
                {
                    throw std::runtime_error("A relative checkpoint requires a nonzero reference.");
                }
                error /= std::abs(check.expected_);
            }
            const bool passed = isFinite(actual) && error <= check.tolerance_;
            ++checksEvaluated_;
            checksPassed_ += passed;
            comparisons_ << evaluationStep << ',' << sampleTime << ',' << check.metric_ << ',' << check.target_ << ','
                         << check.expected_ << ',' << actual << ',' << check.errorKind_ << ',' << error << ','
                         << check.tolerance_ << ',' << (passed ? "true" : "false") << '\n';
        }
    }

    Real ComparisonSolver::measure(
        const Check& check, Real normalForce, Real overlap, Real energy, Real momentumX) const
    {
        if (check.metric_ == "normal_force")
        {
            return normalForce;
        }
        if (check.metric_ == "overlap")
        {
            return overlap;
        }
        if (check.metric_ == "translational_plus_contact_energy")
        {
            return energy;
        }
        if (check.metric_ == "momentum_x")
        {
            return momentumX;
        }

        if (check.metric_ == "restitution")
        {
            std::array<const Body*, 2> movingSpheres{};
            std::size_t count{0};
            for (const auto& body : bodies_)
            {
                if (body.sphere_ && count < movingSpheres.size())
                {
                    movingSpheres[count++] = &body;
                }
            }
            if (count == 0)
            {
                throw std::runtime_error("A restitution checkpoint requires a sphere.");
            }
            const auto& first = *movingSpheres[0];
            if (count == 2)
            {
                const auto& second = *movingSpheres[1];
                const Vec3 normal = normalizedOrZero(second.initialPosition_ - first.initialPosition_);
                const Real approachSpeed = dot(first.initialVelocity_ - second.initialVelocity_, normal);
                if (approachSpeed <= 0)
                {
                    throw std::runtime_error("A restitution checkpoint requires a positive approach speed.");
                }
                return dot(second.completedVelocity_ - first.completedVelocity_, normal) / approachSpeed;
            }
            const Real approachSpeedSquared = normSquared(first.initialVelocity_);
            if (approachSpeedSquared == 0)
            {
                throw std::runtime_error("A wall restitution checkpoint requires a moving sphere.");
            }
            return -dot(first.completedVelocity_, first.initialVelocity_) / approachSpeedSquared;
        }

        const auto target = std::find_if(bodies_.begin(), bodies_.end(), [&](const Body& body)
        {
            return body.id_ == check.target_;
        });
        if (target == bodies_.end())
        {
            throw std::runtime_error("Unknown checkpoint body: " + check.target_);
        }
        if (check.metric_ == "x")
        {
            return particle(*target).position().x;
        }
        if (check.metric_ == "z")
        {
            return particle(*target).position().z;
        }
        if (check.metric_ == "vx")
        {
            return target->completedVelocity_.x;
        }
        if (check.metric_ == "vy")
        {
            return target->completedVelocity_.y;
        }
        if (check.metric_ == "vz")
        {
            return target->completedVelocity_.z;
        }
        if (check.metric_ == "wy")
        {
            return target->completedAngularVelocity_.y;
        }
        if (check.metric_ == "wz")
        {
            return target->completedAngularVelocity_.z;
        }
        throw std::runtime_error("Unknown checkpoint observable: " + check.metric_);
    }
} // namespace fundem::validation

/// Runs one original fixture at its nominal or half time step.
int main(int argc, char** argv)
{
    if (argc != 4 || (std::string_view(argv[2]) != "nominal" && std::string_view(argv[2]) != "half"))
    {
        std::cerr << "Usage: externalComparison CASE_ID nominal|half OUTPUT_DIRECTORY\n";
        return 1;
    }
    try
    {
        fundem::validation::ComparisonSolver solver(argv[1], argv[3], std::string_view(argv[2]) == "half");
        solver.configure();
        solver.run();
        solver.writeSummary();
    }
    catch (const std::exception& error)
    {
        std::cerr << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
    return 0;
}
