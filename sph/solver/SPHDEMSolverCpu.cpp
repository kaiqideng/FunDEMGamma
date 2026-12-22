/// @file SPHDEMSolverCpu.cpp
#include "sph/solver/SPHDEMSolver.h"

namespace fundem
{
    void SPHDEMSolver::applyCouplingCpu(
        const DEMParticleStatesHost<Sphere>&,
        const DEMParticleStatesHost<LevelSetParticle>& states)
    {
        try
        {
            if (!backend_.isInitialized())
            {
                captureWallInterval(states, 0);
                initializeCoupling(time());
            }
            else if (const Real duration = couplingIntervalDuration(time()); duration > 0)
            {
                captureWallInterval(states, duration);
                advanceFluidTo(time(), duration);
                previousWallMotions_.swap(currentWallMotions_);
            }
            addWallLoadsCpu(states);
        }
        catch (...)
        {
            couplingFailed_ = true;
            throw;
        }
    }

    void SPHDEMSolver::addWallLoadsCpu(const DEMParticleStatesHost<LevelSetParticle>& states) const
    {
        const auto& loads = backend_.wallLoads();
        // The backend starts with no loads and publishes one per configured wall owner.
        for (std::size_t owner = 0; owner < loads.size(); ++owner)
        {
            const auto row = states[wallBindings_[owner].levelSetRow_];
            const auto& load = loads[owner];
            row.force_ += load.force_;
            row.torque_ += load.torque_ + cross(load.torqueCenter_ - row.position_, load.force_);
        }
    }
} // namespace fundem
