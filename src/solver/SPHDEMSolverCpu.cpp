/// @file SPHDEMSolverCpu.cpp
#include "SPHDEMSolverCpu.h"

#include "execution/cpu/SPHWallSampler.h"
#include "execution/sharedCore/motionFunction.h"
#include "math/Quaternion.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fundem
{
    namespace
    {
        /// Applies the same velocity kick as native CPU DEM to a copy of one rigid body.
        /// @param[in,out] body Rigid state with its assembled force and torque.
        /// @param gravity World-coordinate gravitational acceleration [m/s²].
        /// @param timeStep Duration of the kick [s].
        void advanceRigidVelocity(LevelSetParticle& body, const Vec3& gravity, Real timeStep) noexcept
        {
            if (body.inverseMass() == 0)
            {
                return;
            }

            Vec3 velocity = body.velocity();
            Vec3 angularVelocity = body.angularVelocity();
            integrateLinearVelocity(velocity, body.force(), gravity, body.inverseMass(), timeStep);
            integrateAngularVelocity(
                angularVelocity,
                body.torque(),
                body.orientation(),
                body.inertiaTensor(),
                body.inverseInertiaTensor(),
                timeStep);
            body.setVelocity(velocity);
            body.setAngularVelocity(angularVelocity);
        }

        /// Builds the wall owner's world kinematics from its pose, velocities and assembled loads.
        /// @param body Rigid body carrying the current kinematics and the selected force and torque estimate.
        /// @param gravity World-coordinate gravitational acceleration [m/s²].
        /// @param driftTime Duration of the native drift from the supplied pose [s].
        SPHWallBodyMotion computeWallBodyMotion(
            const LevelSetParticle& body,
            const Vec3& gravity,
            Real driftTime = 0) noexcept
        {
            SPHWallBodyMotion motion{};
            motion.position = body.position();
            motion.orientation = body.orientation();
            motion.velocity = body.velocity();
            motion.angularVelocity = body.angularVelocity();
            if (driftTime > 0)
            {
                integratePosition(motion.position, motion.velocity, driftTime);
                integrateOrientation(
                    motion.orientation,
                    motion.angularVelocity,
                    body.inertiaTensor(),
                    body.inverseInertiaTensor(),
                    driftTime);
            }
            if (body.inverseMass() > 0)
            {
                motion.acceleration = gravity + body.inverseMass() * body.force();
                const Vec3 bodyAngularVelocity = inverseRotateUnit(motion.orientation, motion.angularVelocity);
                const Vec3 worldAngularMomentum = rotateUnit(
                    motion.orientation, body.inertiaTensor() * bodyAngularVelocity);
                const Vec3 effectiveTorque = body.torque() - cross(motion.angularVelocity, worldAngularMomentum);
                const Vec3 bodyEffectiveTorque = inverseRotateUnit(motion.orientation, effectiveTorque);
                motion.angularAcceleration = rotateUnit(
                    motion.orientation, body.inverseInertiaTensor() * bodyEffectiveTorque);
            }
            return motion;
        }

        /// Evaluates a cubic curve and its time derivatives from two prescribed endpoint states.
        /// @tparam t_value Vector or quaternion supporting linear combinations.
        /// @param[out] value Interpolated value.
        /// @param[out] velocity Time derivative of the interpolated value.
        /// @param[out] acceleration Second time derivative of the interpolated value.
        /// @param startValue Value at the previous endpoint.
        /// @param endValue Value at the observed endpoint.
        /// @param startVelocity Time derivative at the previous endpoint.
        /// @param endVelocity Time derivative at the observed endpoint.
        /// @param timeFraction Fraction of the interval elapsed.
        /// @param intervalTime Positive time between the endpoints [s].
        template <class t_value>
        void computePrescribedCurve(
            t_value& value,
            t_value& velocity,
            t_value& acceleration,
            const t_value& startValue,
            const t_value& endValue,
            const t_value& startVelocity,
            const t_value& endVelocity,
            Real timeFraction,
            Real intervalTime) noexcept
        {
            const t_value displacement = endValue - startValue;
            const t_value startTangent = intervalTime * startVelocity;
            const t_value endTangent = intervalTime * endVelocity;
            const t_value quadraticCoefficient = 3 * displacement - 2 * startTangent - endTangent;
            const t_value cubicCoefficient = startTangent + endTangent - 2 * displacement;
            value = startValue + timeFraction *
                (startTangent + timeFraction * (quadraticCoefficient + timeFraction * cubicCoefficient));
            // advanceFluidToEndpoint validates a positive interval before using the prescribed curve.
            const Real inverseInterval = 1 / intervalTime;
            velocity = inverseInterval *
                (startTangent + timeFraction * (2 * quadraticCoefficient + 3 * timeFraction * cubicCoefficient));
            acceleration = inverseInterval *
                (inverseInterval * (2 * quadraticCoefficient + 6 * timeFraction * cubicCoefficient));
        }

        /// Converts a world angular velocity to the derivative of a body-to-world orientation.
        /// @param orientation Unit body-to-world orientation.
        /// @param angularVelocity Angular velocity in world coordinates [rad/s].
        Quaternion computeOrientationRate(const Quaternion& orientation, const Vec3& angularVelocity) noexcept
        {
            const Quaternion worldRotationRate{0, angularVelocity.x, angularVelocity.y, angularVelocity.z};
            return 0.5 * (worldRotationRate * orientation);
        }

        /// Interpolates the prescribed poses and computes motion consistent with the interpolated trajectory.
        /// @param start Completed native body at the previous endpoint.
        /// @param endpoint Observed prescribed position, rotation, and velocities at the new endpoint.
        /// @param timeFraction Fraction of the interval elapsed.
        /// @param intervalTime Time between the endpoint samples [s].
        SPHWallBodyMotion computePrescribedMotion(
            const LevelSetParticle& start,
            const SPHWallBodyMotion& endpoint,
            Real timeFraction,
            Real intervalTime)
        {
            SPHWallBodyMotion motion{};
            computePrescribedCurve(
                motion.position, motion.velocity, motion.acceleration, start.position(), endpoint.position,
                start.velocity(), endpoint.velocity, timeFraction, intervalTime);

            // Interpolate equivalent quaternions on the same hemisphere and keep the supplied angular rates.
            const Quaternion endpointOrientation = dot(start.orientation(), endpoint.orientation) < 0
                ? -endpoint.orientation : endpoint.orientation;
            Quaternion rotation;
            Quaternion rotationRate;
            Quaternion rotationAcceleration;
            computePrescribedCurve(
                rotation, rotationRate, rotationAcceleration, start.orientation(), endpointOrientation,
                computeOrientationRate(start.orientation(), start.angularVelocity()),
                computeOrientationRate(endpointOrientation, endpoint.angularVelocity), timeFraction, intervalTime);

            const Real squaredLength = normSquared(rotation);
            if (!(squaredLength > 0 && isFinite(squaredLength)))
            {
                throw std::runtime_error("The prescribed wall rotation is singular between the DEM endpoints.");
            }
            const Real inverseSquaredLength = 1 / squaredLength;
            motion.orientation = rotation / std::sqrt(squaredLength);
            const Quaternion angularRate = rotationRate * conjugate(rotation);
            motion.angularVelocity = (2 * inverseSquaredLength) * Vec3{angularRate.x, angularRate.y, angularRate.z};
            const Quaternion angularAcceleration = rotationAcceleration * conjugate(rotation);
            motion.angularAcceleration =
                (2 * inverseSquaredLength) * Vec3{angularAcceleration.x, angularAcceleration.y, angularAcceleration.z} -
                (2 * inverseSquaredLength * dot(rotation, rotationRate)) * motion.angularVelocity;
            return motion;
        }
    } // namespace

    SPHDEMSolverCpu::SPHDEMSolverCpu(SPHSolverCpu& fluid) noexcept
        : fluid_(fluid)
    {
    }

    SPHDEMSolverCpu::~SPHDEMSolverCpu()
    {
        fluid_.detachWallBoundary(wallBoundary_);
    }

    void SPHDEMSolverCpu::initialize()
    {
        prepareCoupling();
        try
        {
            DEMSolver::initialize();
        }
        catch (...)
        {
            couplingState_ = CouplingState::Interrupted;
            throw;
        }
    }

    void SPHDEMSolverCpu::step()
    {
        if (couplingState_ != CouplingState::Stepping || state() != DEMSolverState::Stepping ||
            stepIndex() >= totalSteps())
        {
            throw std::logic_error("A coupled step requires initialization and a scheduled DEM interval.");
        }

        try
        {
            DEMSolver::step();
        }
        catch (...)
        {
            couplingState_ = CouplingState::Interrupted;
            throw;
        }
    }

    void SPHDEMSolverCpu::advanceTo(Real targetTime)
    {
        if (couplingState_ != CouplingState::Stepping || state() != DEMSolverState::Stepping)
        {
            throw std::logic_error("Advancing the coupled solver requires initialization.");
        }
        if (!isFinite(targetTime) || targetTime < 0)
        {
            throw std::invalid_argument("The coupled endpoint must be finite and nonnegative.");
        }
        if (targetTime == time())
        {
            return;
        }

        // The default DEM interval is positive, and setTimeStep validates any replacement.
        const long double requestedStep = std::round(static_cast<long double>(targetTime) / timeStep_);
        const Real tolerance = std::min(0.25 * timeStep_,
            8 * std::numeric_limits<Real>::epsilon() * std::max(targetTime, timeStep_));
        if (requestedStep >= static_cast<long double>(std::numeric_limits<std::size_t>::max()) ||
            requestedStep < static_cast<long double>(stepIndex()) ||
            requestedStep > static_cast<long double>(totalSteps()) ||
            std::abs(requestedStep * timeStep_ - targetTime) > tolerance)
        {
            throw std::invalid_argument("The coupled endpoint must lie on the remaining scheduled DEM step grid.");
        }

        const auto targetStep = static_cast<std::size_t>(requestedStep);
        while (stepIndex() < targetStep)
        {
            step();
        }
    }

    void SPHDEMSolverCpu::finalize()
    {
        DEMSolver::finalize();
        couplingState_ = CouplingState::Finalized;
    }

    void SPHDEMSolverCpu::run()
    {
        prepareCoupling();
        try
        {
            DEMSolver::run();
        }
        catch (...)
        {
            couplingState_ = CouplingState::Interrupted;
            throw;
        }
        couplingState_ = CouplingState::Finalized;
    }

    const LevelSetParticleStorage& SPHDEMSolverCpu::bodies() const noexcept
    {
        return levelSetParticles();
    }

    const std::vector<Vec3>& SPHDEMSolverCpu::levelSetForces() const noexcept
    {
        return levelSetForces_;
    }

    const std::vector<Vec3>& SPHDEMSolverCpu::levelSetTorques() const noexcept
    {
        return levelSetTorques_;
    }

    void SPHDEMSolverCpu::setDomain(const Vec3& minimum, const Vec3& maximum)
    {
        requireConfiguration();
        fluid_.setDomain(minimum, maximum);
        DEMSolver::setDomain(minimum, maximum);
    }

    void SPHDEMSolverCpu::setGravity(const Vec3& gravity)
    {
        requireConfiguration();
        DEMSolver::setGravity(gravity);
        gravity_ = gravity;
    }

    void SPHDEMSolverCpu::setTimeStep(Real timeStep)
    {
        requireConfiguration();
        DEMSolver::setTimeStep(timeStep);
        timeStep_ = timeStep;
    }

    void SPHDEMSolverCpu::setWallSamplingSpacing(Real spacing)
    {
        requireConfiguration();
        if (!isFinite(spacing) || spacing <= 0)
        {
            throw std::invalid_argument("The SPH wall sampling spacing must be finite and positive.");
        }
        wallSamplingSpacing_ = spacing;
    }

    void SPHDEMSolverCpu::setPeriodicAxes(bool periodicX, bool periodicY, bool periodicZ)
    {
        requireConfiguration();
        if (periodicX || periodicY || periodicZ)
        {
            throw std::invalid_argument("CPU SPH–DEM coupling requires a nonperiodic domain.");
        }
        DEMSolver::setPeriodicAxes(false, false, false);
    }

    void SPHDEMSolverCpu::requireConfiguration() const
    {
        if (couplingState_ != CouplingState::Configuring || state() != DEMSolverState::Configurating)
        {
            throw std::logic_error("Configure the CPU SPH–DEM model before starting its coupled run.");
        }
    }

    void SPHDEMSolverCpu::prepareCoupling()
    {
        requireConfiguration();
        if (stepIndex() >= totalSteps() || fluid_.particles().size() == 0 || fluid_.time() != time())
        {
            throw std::logic_error("SPH–DEM coupling requires synchronized initial states and a nonempty schedule.");
        }

        Real wallSpacing = wallSamplingSpacing_;
        if (wallSpacing == 0)
        {
            wallSpacing = std::numeric_limits<Real>::infinity();
            for (std::size_t particleIndex = 0; particleIndex < fluid_.particles().size(); ++particleIndex)
            {
                wallSpacing = std::min(wallSpacing, fluid_.particles().host(particleIndex).spacing());
            }
        }

        wallParticles_.resizeHost(0);
        const SPHWallSampler wallSampler;
        const std::size_t bodyCount = bodies().size();
        for (std::size_t bodyIndex = 0; bodyIndex < bodyCount; ++bodyIndex)
        {
            const auto geometryIndex = static_cast<std::size_t>(bodies().host(bodyIndex).geometryIndex());
            wallSampler.sample(wallParticles_, geometries(), geometryIndex, bodyIndex, wallSpacing);
        }

        bodyMotions_.resize(bodyCount);
        completedBodies_.resize(bodyCount);
        bodyMotionIntervals_.resize(bodyCount);
        levelSetForces_.assign(bodyCount, Vec3::zero());
        levelSetTorques_.assign(bodyCount, Vec3::zero());
        wallBoundary_.setWallParticles(wallParticles_);
        fluid_.setGravity(gravity_);
        fluid_.setWallBoundary(wallBoundary_);
        couplingState_ = CouplingState::Stepping;
    }

    void SPHDEMSolverCpu::advanceFluidToEndpoint(Real endpointTime)
    {
        const Real endpointInterval = endpointTime - completedTime_;
        if (!(endpointInterval > 0 && isFinite(endpointInterval)) || fluid_.time() != completedTime_)
        {
            throw std::logic_error("The fluid and rigid bodies must start the DEM interval on the same clock.");
        }

        prepareBodyMotionIntervals();
        while (fluid_.time() < endpointTime)
        {
            const Real fluidTime = fluid_.time();
            // The interval check above guarantees a positive time between the two native endpoints.
            const Real timeFraction = (fluidTime - completedTime_) / endpointInterval;
            updateDriftMotions(timeFraction, endpointInterval);
            Real remainingTime = endpointTime - fluidTime;
            if (fluidTime + remainingTime > endpointTime)
            {
                remainingTime = std::nextafter(remainingTime, Real{0});
            }
            fluid_.step(remainingTime);
        }

        if (fluid_.time() != endpointTime)
        {
            throw std::logic_error("The fluid acoustic steps did not reach the native DEM endpoint.");
        }
        updateEndpointMotions(endpointInterval);
    }

    void SPHDEMSolverCpu::prepareBodyMotionIntervals()
    {
        for (std::size_t bodyIndex = 0; bodyIndex < completedBodies_.size(); ++bodyIndex)
        {
            auto& interval = bodyMotionIntervals_[bodyIndex];
            interval.driftStart = completedBodies_[bodyIndex];
            advanceRigidVelocity(interval.driftStart, gravity_, 0.5 * timeStep_);
            const SPHWallBodyMotion planned = computeWallBodyMotion(interval.driftStart, gravity_, timeStep_);

            LevelSetParticle endpointBody = bodies().host(bodyIndex);
            // Use the previous wet force and torque for the explicit endpoint acceleration estimate.
            endpointBody.addForce(levelSetForces_[bodyIndex]);
            endpointBody.setTorque(endpointBody.torque() + levelSetTorques_[bodyIndex]);
            interval.endpoint = computeWallBodyMotion(endpointBody, gravity_);
            const auto& endpoint = interval.endpoint;
            interval.prescribed = planned.position != endpoint.position || planned.velocity != endpoint.velocity ||
                planned.angularVelocity != endpoint.angularVelocity ||
                (planned.orientation != endpoint.orientation && planned.orientation != -endpoint.orientation);
        }
    }

    void SPHDEMSolverCpu::updateDriftMotions(Real timeFraction, Real intervalTime)
    {
        for (std::size_t bodyIndex = 0; bodyIndex < bodyMotionIntervals_.size(); ++bodyIndex)
        {
            const auto& interval = bodyMotionIntervals_[bodyIndex];
            if (interval.prescribed)
            {
                bodyMotions_[bodyIndex] = computePrescribedMotion(
                    completedBodies_[bodyIndex], interval.endpoint, timeFraction, intervalTime);
            }
            else
            {
                // Use the configured native interval even when the difference of the clocks has rounded.
                bodyMotions_[bodyIndex] = computeWallBodyMotion(
                    interval.driftStart, gravity_, timeFraction * timeStep_);
            }
        }
        wallBoundary_.setBodyMotions(bodyMotions_);
    }

    void SPHDEMSolverCpu::updateEndpointMotions(Real intervalTime)
    {
        for (std::size_t bodyIndex = 0; bodyIndex < bodies().size(); ++bodyIndex)
        {
            auto& motion = bodyMotions_[bodyIndex];
            if (!hasInitialLoad_)
            {
                motion = computeWallBodyMotion(bodies().host(bodyIndex), gravity_);
                continue;
            }

            const auto& interval = bodyMotionIntervals_[bodyIndex];
            motion = interval.endpoint;
            if (interval.prescribed)
            {
                const auto prescribed = computePrescribedMotion(
                    completedBodies_[bodyIndex], interval.endpoint, 1, intervalTime);
                motion.acceleration = prescribed.acceleration;
                motion.angularAcceleration = prescribed.angularAcceleration;
            }
        }
        wallBoundary_.setBodyMotions(bodyMotions_);
    }

    void SPHDEMSolverCpu::applyWallLoads(const DEMHostParticleStates<LevelSetParticle>& levelSetStates)
    {
        if (levelSetForces_.size() != levelSetStates.size || levelSetTorques_.size() != levelSetStates.size)
        {
            throw std::logic_error("SPH wall loads do not match the native level-set rows.");
        }

        for (std::size_t bodyIndex = 0; bodyIndex < levelSetStates.size; ++bodyIndex)
        {
            const auto body = levelSetStates[bodyIndex];
            body.force += levelSetForces_[bodyIndex];
            body.torque += levelSetTorques_[bodyIndex];
            completedBodies_[bodyIndex] = bodies().host(bodyIndex);
            if (hasInitialLoad_)
            {
                // Save the same post-kick velocity that native DEM will compute after returning from this callback.
                advanceRigidVelocity(completedBodies_[bodyIndex], gravity_, 0.5 * timeStep_);
            }
        }
    }

    void SPHDEMSolverCpu::applyExternalLoadsCpu(
        const DEMHostParticleStates<Sphere>&,
        const DEMHostParticleStates<LevelSetParticle>& levelSetStates,
        const SphereRelatedInteractionStorage&,
        const SphereRelatedInteractionStorage&,
        const LevelSetInteractionStorage&,
        std::size_t evaluationStep)
    {
        if (couplingState_ != CouplingState::Stepping || levelSetStates.size != completedBodies_.size())
        {
            throw std::logic_error("The native load evaluation requires a prepared CPU SPH–DEM wall model.");
        }

        if (hasInitialLoad_)
        {
            advanceFluidToEndpoint(time());
        }
        else
        {
            if (evaluationStep != 0 || fluid_.time() != time())
            {
                throw std::logic_error("The initial SPH load evaluation requires synchronized initial clocks.");
            }
            updateEndpointMotions(0);
            // The initial native callback can have prescribed the wall pose before we initialize its fluid stencil.
            fluid_.initialize();
        }

        fluid_.evaluateWallLoads(levelSetForces_, levelSetTorques_);
        applyWallLoads(levelSetStates);
        completedTime_ = time();
        hasInitialLoad_ = true;
    }
} // namespace fundem
