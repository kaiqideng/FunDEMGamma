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
            advanceCoupling(states, time());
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
            const auto row = states[wallBindings_[owner].levelSetRow];
            const auto& load = loads[owner];
            row.force += load.force;
            row.torque += load.torque + cross(load.torqueCenter - row.position, load.force);
        }
    }
} // namespace fundem
