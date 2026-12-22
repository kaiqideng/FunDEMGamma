/// @file SPHDEMSolverGpu.cu
#include "sph/solver/SPHDEMSolver.h"

#include "data/CudaStatus.h"

namespace fundem
{
    namespace
    {
        constexpr unsigned k_threadsPerBlock{128};

        /// Each owner binds a distinct DEM row, so the updates need no atomics.
        __global__ void addWallLoadsKernel(const WallLoad* loads,
                                           const SPHFastStartBinding* bindings,
                                           std::size_t ownerCount,
                                           const Vec3* positions,
                                           Vec3* forces,
                                           Vec3* torques)
        {
            const std::size_t owner = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (owner >= ownerCount)
            {
                return;
            }
            const std::size_t row = bindings[owner].levelSetRow_;
            const auto& load = loads[owner];
            forces[row] += load.force_;
            torques[row] += load.torque_ + cross(load.torqueCenter_ - positions[row], load.force_);
        }

        /// Apply all owner reactions on the DEM stream without staging them on the host.
        void launchAddWallLoads(const DEMParticleStatesDevice<LevelSetParticleStorage>& states,
                                const WallLoad* loads,
                                const SPHFastStartBinding* bindings,
                                std::size_t ownerCount,
                                cudaStream_t stream)
        {
            const auto blockCount = static_cast<unsigned>((ownerCount + k_threadsPerBlock - 1) / k_threadsPerBlock);
            addWallLoadsKernel<<<blockCount, k_threadsPerBlock, 0, stream>>>(
                loads,
                bindings,
                ownerCount,
                states.fieldData<PointMass::PositionField>(),
                states.fieldData<PointMass::ForceField>(),
                states.fieldData<RigidBody::TorqueField>());
            throwOnCudaError(cudaGetLastError());
        }
    } // namespace

    void SPHDEMSolver::applyCouplingGpu(const DEMParticleStatesDevice<SphereStorage>&,
                                        const DEMParticleStatesDevice<LevelSetParticleStorage>& states,
                                        cudaStream_t stream)
    {
        try
        {
            // CK reads the managed particle count on the host. Only the first step after a cold
            // start or restart needs a separate wait to obtain the acoustic limit on WSL.
            const bool needsAcousticLimit = backend_.isInitialized() && acousticLimit_ == 0 &&
                                            time() != previousDEMTime_.value();
            if (needsAcousticLimit)
            {
                throwOnCudaError(cudaStreamSynchronize(stream));
            }
            if (!backend_.isInitialized())
            {
                // Sampling uses the actual step-zero poses after prescribed GPU motion. Only these
                // bound rows are needed on the host and only during initial sampling.
                currentWallMotions_.resize(wallBindings_.size());
                for (std::size_t owner = 0; owner < wallBindings_.size(); ++owner)
                {
                    const auto row = wallBindings_[owner].levelSetRow_;
                    auto& motion = currentWallMotions_[owner];
                    throwOnCudaError(cudaMemcpyAsync(&motion.position_,
                                                     states.fieldData<PointMass::PositionField>() + row,
                                                     sizeof(Vec3),
                                                     cudaMemcpyDeviceToHost,
                                                     stream));
                    throwOnCudaError(cudaMemcpyAsync(&motion.orientation_,
                                                     states.fieldData<RigidBody::OrientationField>() + row,
                                                     sizeof(Quaternion),
                                                     cudaMemcpyDeviceToHost,
                                                     stream));
                    throwOnCudaError(cudaMemcpyAsync(&motion.linearVelocity_,
                                                     states.fieldData<PointMass::VelocityField>() + row,
                                                     sizeof(Vec3),
                                                     cudaMemcpyDeviceToHost,
                                                     stream));
                    throwOnCudaError(cudaMemcpyAsync(&motion.angularVelocity_,
                                                     states.fieldData<RigidBody::AngularVelocityField>() + row,
                                                     sizeof(Vec3),
                                                     cudaMemcpyDeviceToHost,
                                                     stream));
                }
                throwOnCudaError(cudaStreamSynchronize(stream));
                initializeCoupling(time());
            }
            else if (const Real duration = couplingIntervalDuration(time()); duration > 0)
            {
                // SYCL may borrow the new DEM poses only after their CUDA stream is complete.
                if (!needsAcousticLimit)
                {
                    throwOnCudaError(cudaStreamSynchronize(stream));
                }
                if (!wallBindings_.empty())
                {
                    backend_.launchCaptureWallInterval(states.fieldData<PointMass::PositionField>(),
                                                       states.fieldData<RigidBody::OrientationField>(),
                                                       duration);
                }
                advanceFluidTo(time(), duration);
                // The accepted fluid state stays unchanged until the next exchange. Obtain its
                // limit before resuming CUDA so a held-load step never waits just for a reduction.
                if (stepIndex() < totalSteps())
                {
                    acousticLimit_ = backend_.acousticTimeStep();
                }
            }

            // Every DEM step reuses the published device loads until the next completed exchange.
            if (!wallBindings_.empty())
            {
                launchAddWallLoads(
                    states, backend_.deviceWallLoads(), backend_.deviceWallBindings(), wallBindings_.size(), stream);
            }
        }
        catch (...)
        {
            couplingFailed_ = true;
            throw;
        }
    }
} // namespace fundem
