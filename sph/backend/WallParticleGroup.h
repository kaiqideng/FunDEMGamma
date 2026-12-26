/// @file WallParticleGroup.h
/// Fixed or moving wall samples and their two native interaction relations.
#pragma once

#include "checkpoint.h"

#include <utility>

namespace fundem::detail
{
    /// Native samples and both interaction directions of one fixed or moving wall group.
    class WallParticleGroup
    {
    public:
        /// Select the same cell-list and neighbor execution policy as the fluid.
        /// @tparam t_policy Native host or device execution policy.
        template <class t_policy>
        WallParticleGroup(t_policy,
                          SPH::SPHSystem& system,
                          SPH::FluidBody& fluid,
                          const SPH::BoundingBoxd& bounds,
                          const std::vector<WallSample>& samples,
                          const std::vector<WallMotion>& motions,
                          std::vector<std::size_t> indices,
                          bool moving,
                          Real smoothingRatio)
            : sampleIndices_(std::move(indices)),
              body_(system, SPH::makeShared<SPH::GeometricShapeBox>(bounds, moving ? "MovingWalls" : "FixedWalls"))
        {
            body_.defineAdaptationRatios(smoothingRatio);
            body_.defineMatterMaterial<SPH::Solid>();
            std::vector<detail::ParticlePositionAndVolume> points;
            points.reserve(sampleIndices_.size());
            for (const auto index : sampleIndices_)
            {
                const auto& sample = samples[index];
                const auto& motion = motions[sample.ownerIndex_];
                const Vec3 position = motion.position_ + rotateUnit(motion.orientation_, sample.localPosition_);
                points.push_back({toSphinxsysVector(position), sample.volume_});
            }
            particles_ = &body_.generateParticles<SPH::BaseParticles, detail::ParticlePositionsAndVolumes>(points);
            position_ = particles_->getVariableDataByName<SPH::Vecd>("Position");
            normal_ = particles_->registerStateVariableData<SPH::Vecd>("NormalDirection");
            velocity_ = particles_->registerStateVariableData<SPH::Vecd>("Velocity");
            acceleration_ = particles_->registerStateVariableData<SPH::Vecd>("Acceleration");
            if (moving)
            {
                updateWallKinematics<true>(samples, motions);
            }
            else
            {
                updateWallKinematics<false>(samples, motions);
            }

            fluidToWall_ = std::make_unique<SPH::Contact<>>(fluid, body_);
            wallToFluid_ = std::make_unique<SPH::Contact<>>(body_, fluid);
            using ContactUpdate = SPH::UpdateRelation<t_policy, SPH::Contact<>>;
            wallCellListUpdate_ = std::make_unique<SPH::UpdateCellLinkedList<t_policy, SPH::RealBody>>(body_);
            updateFluidToWall_ = std::make_unique<ContactUpdate>(*fluidToWall_);
            updateWallToFluid_ = std::make_unique<ContactUpdate>(*wallToFluid_);
        }

        SPH::Contact<>& fluidToWall()
        {
            return *fluidToWall_;
        }
        /// Native wall positions and volumes used for liquid support.
        SPH::BaseParticles& particles()
        {
            return *particles_;
        }
        SPH::Contact<>& wallToFluid()
        {
            return *wallToFluid_;
        }

        void bindForceFields()
        {
            force_ = particles_->registerStateVariableData<SPH::Vecd>("Force");
            forcePrior_ = particles_->getVariableDataByName<SPH::Vecd>("ForcePrior");
        }

        /// Updates native sample geometry and kinematics for a uniformly fixed or moving wall group.
        /// @tparam t_moving Whether to use the owner's velocity and acceleration.
        /// @param samples Original samples addressed by the group's row indices.
        /// @param motions Sampled world kinematics indexed by wall owner.
        /// @param updateGeometry Refresh positions and normals only with the corresponding neighbor lists.
        template <bool t_moving>
        void updateWallKinematics(const std::vector<WallSample>& samples,
                                  const std::vector<WallMotion>& motions,
                                  bool updateGeometry = true)
        {
            SPH::particle_for(CpuExecutionPolicy{},
                              SPH::IndexRange(0, sampleIndices_.size()),
                              [&](std::size_t row)
                              {
                                  const auto& sample = samples[sampleIndices_[row]];
                                  Vec3 position, normal, velocity, acceleration;
                                  transformWallSample(
                                      position, normal, velocity, acceleration, sample, motions[sample.ownerIndex_]);
                                  if (updateGeometry)
                                  {
                                      position_[row] = toSphinxsysVector(position);
                                      normal_[row] = toSphinxsysVector(normal);
                                  }
                                  if constexpr (t_moving)
                                  {
                                      velocity_[row] = toSphinxsysVector(velocity);
                                      acceleration_[row] = toSphinxsysVector(acceleration);
                                  }
                                  else
                                  {
                                      velocity_[row].setZero();
                                      acceleration_[row].setZero();
                                  }
                              });
        }

        /// Rebuilds this wall group's cell list at its configured update frequency.
        void refreshWallCellList()
        {
            wallCellListUpdate_->exec();
        }

        void refreshRelations()
        {
            updateFluidToWall_->exec();
            updateWallToFluid_->exec();
        }

        void accumulateLoads(std::vector<WallLoad>& loads, const std::vector<WallSample>& samples) const
        {
            for (std::size_t row = 0; row < sampleIndices_.size(); ++row)
            {
                auto& load = loads[samples[sampleIndices_[row]].ownerIndex_];
                const SPH::Vecd force = force_[row] + forcePrior_[row];
                const SPH::Vecd arm = position_[row] - toSphinxsysVector(load.torqueCenter_);
                load.force_ += fromSphinxsysVector(force);
                load.torque_ += fromSphinxsysVector(arm.cross(force));
            }
        }

        void captureFastStart(SPHFastStartWallGroup& group, std::size_t fluidCount, bool keepNeighbors) const
        {
            const std::size_t wallCount = sampleIndices_.size();
            group.rows_.resize(wallCount);
            visitWallCheckpointColumns(
                [&](const char* name, auto member)
                {
                    captureCheckpointColumn(group.rows_, *particles_, name, member);
                });
            captureCheckpointRelation(group.fluidToWall_, *fluidToWall_, fluidCount, keepNeighbors);
            captureCheckpointRelation(group.wallToFluid_, *wallToFluid_, wallCount, keepNeighbors);
        }

        /// Restore this group's particle columns and both directions of the saved relation.
        /// @tparam t_policy Native wall execution policy.
        template <class t_policy>
        void restoreFastStart(const SPHFastStartWallGroup& group, t_policy policy)
        {
            visitWallCheckpointColumns(
                [&](const char* name, auto member)
                {
                    restoreCheckpointColumn(*particles_, group.rows_, policy, name, member);
                });
            restoreCheckpointRelation(*fluidToWall_, group.fluidToWall_, policy);
            restoreCheckpointRelation(*wallToFluid_, group.wallToFluid_, policy);
        }

    private:
        std::vector<std::size_t> sampleIndices_;
        SPH::SolidBody body_;
        SPH::BaseParticles* particles_{};
        SPH::Vecd* position_{};
        SPH::Vecd* normal_{};
        SPH::Vecd* velocity_{};
        SPH::Vecd* acceleration_{};
        const SPH::Vecd* force_{};
        const SPH::Vecd* forcePrior_{};
        std::unique_ptr<SPH::Contact<>> fluidToWall_;
        std::unique_ptr<SPH::Contact<>> wallToFluid_;
        std::unique_ptr<SPH::BaseDynamics<void>> wallCellListUpdate_;
        std::unique_ptr<SPH::BaseDynamics<void>> updateFluidToWall_;
        std::unique_ptr<SPH::BaseDynamics<void>> updateWallToFluid_;
    };
} // namespace fundem::detail
