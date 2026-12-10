/// @file motionIntegrationCpu.cpp
#include "MotionIntegrationCases.h"

int main()
{
    using namespace fundem;
    const auto step = [](auto& particle, const Vec3& gravity, test::MotionStage stage, Real timeStep)
    {
        test::applyMotionStageHost(particle, gravity, stage, timeStep);
    };
    test::checkPointMassMotion(step);
    test::checkSphereMotion(step);
    test::checkRigidBodyMotion(step);
}
