/// @file sphWallMotionGpu.cu
#include "data/CudaStatus.h"
#include "sph/solver/SPHDEMSolver.h"

namespace fundem::test
{
    namespace
    {
        /// Write the complete kinematics before contact search and coupling.
        __global__ void prescribePlateKernel(DEMParticleMotionDevice<LevelSetParticleStorage> walls, WallMotion motion)
        {
            walls.fieldData<PointMass::PositionField>()[0] = motion.position_;
            walls.fieldData<RigidBody::OrientationField>()[0] = motion.orientation_;
            walls.fieldData<PointMass::VelocityField>()[0] = motion.linearVelocity_;
            walls.fieldData<RigidBody::AngularVelocityField>()[0] = motion.angularVelocity_;
        }

        /// Keep any existing DEM load when applying the test force and torque.
        __global__ void loadPlateKernel(DEMParticleStatesDevice<LevelSetParticleStorage> walls, Vec3 force, Vec3 torque)
        {
            walls.fieldData<PointMass::ForceField>()[0] += force;
            walls.fieldData<RigidBody::TorqueField>()[0] += torque;
        }
    }

    /// Prescribe the first plate on the DEM stream.
    void launchPrescribePlate(const DEMParticleMotionDevice<LevelSetParticleStorage>& walls,
                              const WallMotion& motion,
                              cudaStream_t stream)
    {
        prescribePlateKernel<<<1, 1, 0, stream>>>(walls, motion);
        throwOnCudaError(cudaGetLastError());
    }

    /// Load the first plate on the DEM stream.
    void launchLoadPlate(const DEMParticleStatesDevice<LevelSetParticleStorage>& walls,
                         const Vec3& force,
                         const Vec3& torque,
                         cudaStream_t stream)
    {
        loadPlateKernel<<<1, 1, 0, stream>>>(walls, force, torque);
        throwOnCudaError(cudaGetLastError());
    }
}
