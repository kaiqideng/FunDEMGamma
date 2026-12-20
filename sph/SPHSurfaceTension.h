/// @file SPHSurfaceTension.h
/// Single-liquid continuum surface force on the existing CPU CK neighbor lists.
#pragma once

#include "math/Constants.h"
#include "sph/SPHTypes.h"
#include "sphinxsys.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace fundem::detail
{
    /// Adapts the single-phase CSF idea of Blank et al. (doi:10.1017/jfm.2024.410).
    /// Reconstructs the liquid-air interface once per advection window. No gas particles are required.
    class SPHSurfaceTension
    {
    public:
        /// The backend constructs this operator only for a positive, common surface tension.
        SPHSurfaceTension(SPH::FluidBody& body, SPH::Inner<>& inner, const FluidProperties& properties, bool hasJets)
            : particles_(body.getBaseParticles()), inner_(inner), kernel_(*body.getSPHAdaptation().getKernel()),
              forcePrior_(&particles_, "SurfaceTensionForce"), hasJets_(hasJets),
              surfaceTension_(properties.surfaceTension_), h_(properties.smoothingLength_),
              timeStepLimit_(0.6 *
                             std::sqrt(properties.referenceDensity_ * h_ * h_ * h_ / (k_twoPi * surfaceTension_))),
              positions_(particles_.getVariableDataByName<SPH::Vecd>("Position")),
              volumes_(particles_.getVariableDataByName<SPH::Real>("VolumetricMeasure"))
        {
        }

        /// Upper bound on the explicit capillary update interval [s].
        Real timeStepLimit() const noexcept { return timeStepLimit_; }

        /// Compute the outward color gradient from the missing kernel support at the liquid boundary.
        void computeSurfaceGradient()
        {
            const auto count = particles_.TotalRealParticles();
            gradients_.resize(count);
            touchesBoundary_.assign(count, 0);
            normals_.resize(count);
            curvature_.resize(count);
            smoothedCurvature_.resize(count);
            interfaceGradient_.resize(count);
            if (hasJets_)
            {
                constrained_.assign(count, 0);
            }
            const auto* offsets = inner_.dvParticleOffset()->Data();
            const auto* neighbors = inner_.dvNeighborIndex()->Data();
            SPH::particle_for(SPH::execution::ParallelPolicy{}, SPH::IndexRange(0, count), [&](std::size_t i)
            {
                SPH::Vecd gradient = SPH::Vecd::Zero();
                for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                {
                    const auto j = neighbors[entry];
                    const SPH::Vecd separation = positions_[i] - positions_[j];
                    const Real distance = separation.norm();
                    if (distance > 0)
                    {
                        gradient -= volumes_[j] * kernel_.dW(distance, separation) / distance * separation;
                    }
                }
                gradients_[i] = gradient;
            });
        }

        /// Solid samples fill the truncated support at immersed walls. No adhesion law is implied.
        void addWallSupport(SPH::Contact<>& contact, SPH::BaseParticles& walls)
        {
            const auto* offsets = contact.dvParticleOffset()->Data();
            const auto* neighbors = contact.dvNeighborIndex()->Data();
            const auto* positions = walls.getVariableDataByName<SPH::Vecd>("Position");
            const auto* volumes = walls.getVariableDataByName<SPH::Real>("VolumetricMeasure");
            SPH::particle_for(SPH::execution::ParallelPolicy{}, SPH::IndexRange(0, gradients_.size()), [&](std::size_t i)
            {
                if (offsets[i] != offsets[i + 1])
                {
                    touchesBoundary_[i] = 1;
                }
                for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                {
                    const auto j = neighbors[entry];
                    const SPH::Vecd separation = positions_[i] - positions[j];
                    const Real distance = separation.norm();
                    if (distance > 0)
                    {
                        gradients_[i] -= volumes[j] * kernel_.dW(distance, separation) / distance * separation;
                    }
                }
            });
        }

        /// Keep radial support from prescribed inlet rows without treating the upstream cut as a free cap.
        void constrainInlet(std::size_t firstId, std::size_t count, const SPH::Vecd& direction)
        {
            const auto* sorted = particles_.ParticleSortedIds();
            for (std::size_t id = firstId; id < firstId + count; ++id)
            {
                const auto i = sorted[id];
                constrained_[i] = 1;
                touchesBoundary_[i] = 1;
                gradients_[i] -= direction.dot(gradients_[i]) * direction;
            }
        }

        /// Shepard-average gradients before normalization to suppress lattice noise inside the liquid.
        void computeSurfaceNormal()
        {
            const auto* offsets = inner_.dvParticleOffset()->Data();
            const auto* neighbors = inner_.dvNeighborIndex()->Data();
            const SPH::Vecd zero = SPH::Vecd::Zero();
            const Real selfWeight = kernel_.W(0, zero);
            SPH::particle_for(SPH::execution::ParallelPolicy{}, SPH::IndexRange(0, gradients_.size()), [&](std::size_t i)
            {
                Real weightSum = selfWeight * volumes_[i];
                SPH::Vecd gradient = weightSum * gradients_[i];
                for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                {
                    const auto j = neighbors[entry];
                    const SPH::Vecd separation = positions_[i] - positions_[j];
                    const Real weight = volumes_[j] * kernel_.W(separation.norm(), separation);
                    gradient += weight * gradients_[j];
                    weightSum += weight;
                }
                // The positive self weight keeps the Shepard denominator nonzero.
                interfaceGradient_[i] = gradient / weightSum;
                const Real magnitude = gradient.norm();
                constexpr Real k_minimumGradient = 0.10;
                normals_[i].setZero();
                if (magnitude * h_ > k_minimumGradient * weightSum)
                {
                    normals_[i] = gradient / magnitude;
                }
            });
        }

        /// Estimate the sum of principal curvatures by a weighted tangential fit, then replace the previous force.
        void computeSurfaceTensionForce()
        {
            const auto* offsets = inner_.dvParticleOffset()->Data();
            const auto* neighbors = inner_.dvNeighborIndex()->Data();
            SPH::particle_for(SPH::execution::ParallelPolicy{}, SPH::IndexRange(0, normals_.size()), [&](std::size_t i)
            {
                curvature_[i] = 0;
                const auto& normal = normals_[i];
                if (normal.squaredNorm() > 0 && !(hasJets_ && constrained_[i]))
                {
                    Real normalVariation = 0;
                    Real tangentMoment = 0;
                    for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                    {
                        const auto j = neighbors[entry];
                        const SPH::Vecd separation = positions_[j] - positions_[i];
                        const Real distance = separation.norm();
                        if (distance > 0 && normals_[j].squaredNorm() > 0)
                        {
                            const Real weight = -volumes_[j] * kernel_.dW(distance, separation) / distance;
                            const SPH::Vecd tangent = separation - normal.dot(separation) * normal;
                            tangentMoment += weight * tangent.squaredNorm();
                            normalVariation += weight * (normals_[j] - normal).dot(tangent);
                        }
                    }
                    constexpr Real k_minimumTangentMoment = 1.e-6;
                    if (tangentMoment > k_minimumTangentMoment)
                    {
                        // Two tangent directions in 3D give the weightedCurvature of the principal curvatures.
                        curvature_[i] = 2 * normalVariation / tangentMoment;
                    }
                }
            });
            // Average over the surface band. Weight by area to keep weak interior normals from dominating.
            constexpr int k_curvatureSmoothingPasses = 4;
            for (int pass = 0; pass < k_curvatureSmoothingPasses; ++pass)
            {
                SPH::particle_for(SPH::execution::ParallelPolicy{}, SPH::IndexRange(0, normals_.size()), [&](std::size_t i)
                {
                    Real weightedCurvature = 0;
                    Real totalAreaWeight = 0;
                    if (normals_[i].squaredNorm() > 0)
                    {
                        const SPH::Vecd zero = SPH::Vecd::Zero();
                        totalAreaWeight = kernel_.W(0, zero) * volumes_[i] * gradients_[i].norm();
                        weightedCurvature = totalAreaWeight * curvature_[i];
                        for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                        {
                            const auto j = neighbors[entry];
                            if (normals_[j].squaredNorm() > 0)
                            {
                                const SPH::Vecd separation = positions_[i] - positions_[j];
                                const Real weight = volumes_[j] * kernel_.W(separation.norm(), separation) *
                                                    gradients_[j].norm();
                                weightedCurvature += weight * curvature_[j];
                                totalAreaWeight += weight;
                            }
                        }
                    }
                    smoothedCurvature_[i] = totalAreaWeight > 0 ? weightedCurvature / totalAreaWeight : 0;
                });
                curvature_.swap(smoothedCurvature_);
            }

            auto* forces = forcePrior_.getCurrentForce()->Data();
            SPH::particle_for(SPH::execution::ParallelPolicy{}, SPH::IndexRange(0, normals_.size()), [&](std::size_t i)
            {
                forces[i].setZero();
                if (!hasJets_ || !constrained_[i])
                {
                    // The liquid samples one side of the interface. Use twice the filtered color gradient.
                    // Regularize radii below the kernel scale with a half-h offset (k = 2/R for a sphere).
                    const Real curvature = curvature_[i] / (1 + 0.25 * h_ * std::abs(curvature_[i]));
                    forces[i] = -2 * surfaceTension_ * volumes_[i] * curvature * interfaceGradient_[i];
                }
            });
            balanceFreeSurfaceForces(forces);
            SPH::ForcePriorCK::UpdateKernel update(SPH::execution::ParallelPolicy{}, forcePrior_);
            SPH::particle_for(SPH::execution::ParallelPolicy{}, SPH::IndexRange(0, normals_.size()),
                              [&](std::size_t i) { update.update(i); });
        }

    private:
        /// Cancel the discretization residual on each isolated interface using only normal tractions.
        /// Surfaces meeting a wall or an active inlet may exchange momentum with that boundary.
        void balanceFreeSurfaceForces(SPH::Vecd* forces)
        {
            const auto* offsets = inner_.dvParticleOffset()->Data();
            const auto* neighbors = inner_.dvNeighborIndex()->Data();
            visited_.assign(normals_.size(), 0);
            for (std::size_t seed = 0; seed < normals_.size(); ++seed)
            {
                if (visited_[seed] || normals_[seed].squaredNorm() == 0)
                {
                    continue;
                }
                component_.clear();
                component_.push_back(seed);
                visited_[seed] = 1;
                bool touchesBoundary = false;
                SPH::Vecd residual = SPH::Vecd::Zero();
                SPH::Matd normalMoment = SPH::Matd::Zero();
                for (std::size_t cursor = 0; cursor < component_.size(); ++cursor)
                {
                    const auto i = component_[cursor];
                    touchesBoundary = touchesBoundary || touchesBoundary_[i];
                    const Real area = volumes_[i] * interfaceGradient_[i].norm();
                    residual += forces[i];
                    normalMoment += area * normals_[i] * normals_[i].transpose();
                    for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                    {
                        const auto j = neighbors[entry];
                        if (!visited_[j] && normals_[j].squaredNorm() > 0)
                        {
                            visited_[j] = 1;
                            component_.push_back(j);
                        }
                    }
                }

                // The area-weighted least-squares correction needs three independent normal directions.
                const Real trace = normalMoment.trace();
                if (touchesBoundary || normalMoment.determinant() <= 1.e-9 * trace * trace * trace)
                {
                    continue;
                }
                const SPH::Vecd correction = normalMoment.inverse() * residual;
                for (const auto i : component_)
                {
                    const Real area = volumes_[i] * interfaceGradient_[i].norm();
                    forces[i] -= area * normals_[i].dot(correction) * normals_[i];
                }
            }
        }

        SPH::BaseParticles& particles_;
        SPH::Inner<>& inner_;
        const SPH::Kernel& kernel_;
        SPH::ForcePriorCK forcePrior_;
        bool hasJets_;
        Real surfaceTension_;
        Real h_; ///< Smoothing length [m].
        Real timeStepLimit_;
        const SPH::Vecd* positions_;
        const SPH::Real* volumes_;
        std::vector<SPH::Vecd> gradients_;
        std::vector<SPH::Vecd> normals_;
        std::vector<SPH::Vecd> interfaceGradient_;
        std::vector<Real> curvature_;
        std::vector<Real> smoothedCurvature_;
        std::vector<unsigned char> constrained_;
        std::vector<unsigned char> touchesBoundary_;
        std::vector<unsigned char> visited_;
        std::vector<std::size_t> component_;
    };
} // namespace fundem::detail
