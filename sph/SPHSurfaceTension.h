/// @file SPHSurfaceTension.h
/// Single-liquid continuum surface force on the existing CPU or GPU CK neighbor lists.
#pragma once

#include "math/Constants.h"
#include "sph/SPHTypes.h"
#include "sphinxsys.h"

#include <cmath>
#include <memory>
#include <type_traits>
#include <vector>

namespace fundem::detail
{
    /// Adapts the single-phase CSF idea of Blank et al. (doi:10.1017/jfm.2024.410).
    /// Reconstructs the liquid-air interface once per advection window. No gas particles are required.
    class SPHSurfaceTension
    {
        /// Scratch columns live only on the selected backend. They never enter sorting or checkpoints.
        /// @tparam t_value One scalar or vector per fluid row.
        template <class t_value>
        using Scratch = std::unique_ptr<t_value[], void (*)(t_value*)>;

        /// Reserve the same capacity as the native fluid table, including future jet layers.
        /// @tparam t_value Element type of this temporary column.
        template <class t_value>
        Scratch<t_value> allocateScratch() const
        {
            const auto capacity = particles_.ParticlesBound();
#if FUNDEMGAMMA_SPH_HAS_GPU
            if (gpu_)
            {
                auto* data = SPH::allocateDeviceOnly<t_value>(capacity);
                if (!data)
                {
                    throw std::bad_alloc();
                }
                return {data, SPH::freeDeviceData<t_value>};
            }
#endif
            return {new t_value[capacity], [](t_value* data) { delete[] data; }};
        }

        /// Read the current pointer after native neighbor lists have potentially grown.
        /// @tparam t_value Element type of the native field.
        template <class t_value>
        t_value* field(SPH::DiscreteVariable<t_value>* variable) const
        {
#if FUNDEMGAMMA_SPH_HAS_GPU
            if (gpu_)
            {
                return variable->DelegatedData(SPH::execution::ParallelDevicePolicy{});
            }
#endif
            return variable->Data();
        }

        /// Execute one pass on the native TBB arena or SYCL queue before the next dependent pass.
        /// @tparam t_operation Per-row operation capturing only values and data pointers.
        template <class t_operation>
        void launchRows(std::size_t count, const t_operation& operation) const
        {
#if FUNDEMGAMMA_SPH_HAS_GPU
            if (gpu_)
            {
                SPH::particle_for(SPH::execution::ParallelDevicePolicy{}, SPH::IndexRange(0, count), operation);
                return;
            }
#endif
            SPH::particle_for(SPH::execution::ParallelPolicy{}, SPH::IndexRange(0, count), operation);
        }

        // SPHinXsys uses a virtual KernelWendlandC2 for the fluid. Device code evaluates its
        // analytic 3D polynomial with the native normalization, avoiding a table interpolation.
        /// Return the native weight function, with only its scalar coefficients on the device.
        auto kernelWeight() const
        {
            // The fluid configuration guarantees a positive smoothing length.
            return [kernel = &kernel_, inverseH = 1 / kernel_.SmoothingLength(), factor = kernel_.FactorW3D()]
                   (Real distance, const SPH::Vecd& separation)
            {
#ifdef __SYCL_DEVICE_ONLY__
                const Real q = distance * inverseH;
                const Real halfWidth = 1 - 0.5 * q;
                const Real squared = halfWidth * halfWidth;
                return factor * (squared * squared * (1 + 2 * q));
#else
                return kernel->W(distance, separation);
#endif
            };
        }

        /// Return the matching radial derivative for color gradients and curvature.
        auto kernelDerivative() const
        {
            // The fluid configuration guarantees a positive smoothing length.
            const Real inverseH = 1 / kernel_.SmoothingLength();
            return [kernel = &kernel_, inverseH, factor = inverseH * kernel_.FactorW3D()]
                   (Real distance, const SPH::Vecd& separation)
            {
#ifdef __SYCL_DEVICE_ONLY__
                const Real q = distance * inverseH;
                const Real width = q - 2;
                return factor * (0.625 * (width * width * width) * q);
#else
                return kernel->dW(distance, separation);
#endif
            };
        }

    public:
        /// The backend constructs this operator only for a positive, common surface tension.
        /// @tparam t_policy Native execution policy used by the fluid integrator.
        template <class t_policy>
        SPHSurfaceTension(SPH::FluidBody& body, SPH::Inner<>& inner, const FluidProperties& properties,
                          bool hasJets, t_policy policy)
            : particles_(body.getBaseParticles()), inner_(inner), kernel_(*body.getSPHAdaptation().getKernel()),
              forcePrior_(&particles_, "SurfaceTensionForce"), updatePrior_(policy, forcePrior_),
#if FUNDEMGAMMA_SPH_HAS_GPU
              gpu_(std::is_same_v<t_policy, SPH::execution::ParallelDevicePolicy>),
#endif
              surfaceTension_(properties.surfaceTension_), h_(properties.smoothingLength_),
              timeStepLimit_(0.6 *
                             std::sqrt(properties.referenceDensity_ * h_ * h_ * h_ / (k_twoPi * surfaceTension_))),
              positions_(particles_.getVariableByName<SPH::Vecd>("Position")->DelegatedData(policy)),
              volumes_(particles_.getVariableByName<SPH::Real>("VolumetricMeasure")->DelegatedData(policy)),
              sortedRows_(hasJets ? particles_.getVariableByName<SPH::UnsignedInt>("SortedID")->DelegatedData(policy)
                                  : nullptr)
        {
        }

        /// Upper bound on the explicit capillary update interval [s].
        Real timeStepLimit() const noexcept { return timeStepLimit_; }

        /// Compute the outward color gradient from the missing kernel support at the liquid boundary.
        void computeSurfaceGradient()
        {
            const auto* offsets = field(inner_.dvParticleOffset());
            const auto* neighbors = field(inner_.dvNeighborIndex());
            const auto* positions = positions_;
            const auto* volumes = volumes_;
            auto* gradients = gradients_.get();
            auto* boundary = boundary_.get();
            const auto derivative = kernelDerivative();
            launchRows(particles_.TotalRealParticles(), [=](std::size_t i)
            {
                boundary[i] = 0;
                SPH::Vecd gradient = SPH::Vecd::Zero();
                for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                {
                    const auto j = neighbors[entry];
                    const SPH::Vecd separation = positions[i] - positions[j];
                    const Real distance = separation.norm();
                    if (distance > 0)
                    {
                        gradient -= volumes[j] * derivative(distance, separation) / distance * separation;
                    }
                }
                gradients[i] = gradient;
            });
        }

        /// Solid samples fill the truncated support at immersed walls. No adhesion law is implied.
        void addWallSupport(SPH::Contact<>& contact, SPH::BaseParticles& walls)
        {
            const auto* offsets = field(contact.dvParticleOffset());
            const auto* neighbors = field(contact.dvNeighborIndex());
            const auto* wallPositions = field(walls.getVariableByName<SPH::Vecd>("Position"));
            const auto* wallVolumes = field(walls.getVariableByName<SPH::Real>("VolumetricMeasure"));
            const auto* positions = positions_;
            auto* gradients = gradients_.get();
            auto* boundary = boundary_.get();
            const auto derivative = kernelDerivative();
            launchRows(particles_.TotalRealParticles(), [=](std::size_t i)
            {
                if (offsets[i] != offsets[i + 1])
                {
                    boundary[i] = k_wall;
                }
                for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                {
                    const auto j = neighbors[entry];
                    const SPH::Vecd separation = positions[i] - wallPositions[j];
                    const Real distance = separation.norm();
                    if (distance > 0)
                    {
                        gradients[i] -= wallVolumes[j] * derivative(distance, separation) / distance * separation;
                    }
                }
            });
        }

        /// Keep radial support from prescribed inlet rows without treating the upstream cut as a free cap.
        void constrainInlet(std::size_t firstId, std::size_t count, const SPH::Vecd& direction)
        {
            const auto* sorted = sortedRows_;
            auto* gradients = gradients_.get();
            auto* boundary = boundary_.get();
            launchRows(count, [=](std::size_t index)
            {
                const auto i = sorted[firstId + index];
                boundary[i] = k_inlet;
                gradients[i] -= direction.dot(gradients[i]) * direction;
            });
        }

        /// Shepard-average gradients before normalization to suppress lattice noise inside the liquid.
        void computeSurfaceNormal()
        {
            const auto* offsets = field(inner_.dvParticleOffset());
            const auto* neighbors = field(inner_.dvNeighborIndex());
            const auto* positions = positions_;
            const auto* volumes = volumes_;
            const auto* gradients = gradients_.get();
            auto* normals = normals_.get();
            auto* interfaceGradient = interfaceGradient_.get();
            const auto weight = kernelWeight();
            const Real selfWeight = kernel_.FactorW3D();
            const Real h = h_;
            launchRows(particles_.TotalRealParticles(), [=](std::size_t i)
            {
                Real weightSum = selfWeight * volumes[i];
                SPH::Vecd gradient = weightSum * gradients[i];
                for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                {
                    const auto j = neighbors[entry];
                    const SPH::Vecd separation = positions[i] - positions[j];
                    const Real neighborWeight = volumes[j] * weight(separation.norm(), separation);
                    gradient += neighborWeight * gradients[j];
                    weightSum += neighborWeight;
                }
                // The positive self weight keeps the Shepard denominator nonzero.
                interfaceGradient[i] = gradient / weightSum;
                const Real magnitude = gradient.norm();
                constexpr Real k_minimumGradient = 0.10;
                normals[i].setZero();
                if (magnitude * h > k_minimumGradient * weightSum)
                {
                    normals[i] = gradient / magnitude;
                }
            });
        }

        /// Estimate the sum of principal curvatures by a weighted tangential fit, then replace the previous force.
        void computeSurfaceTensionForce()
        {
            const auto count = particles_.TotalRealParticles();
            const auto* offsets = field(inner_.dvParticleOffset());
            const auto* neighbors = field(inner_.dvNeighborIndex());
            const auto* positions = positions_;
            const auto* volumes = volumes_;
            const auto* gradients = gradients_.get();
            const auto* normals = normals_.get();
            const auto* interfaceGradient = interfaceGradient_.get();
            const auto* boundary = boundary_.get();
            auto* curvature = curvature_.get();
            auto* smoothedCurvature = smoothedCurvature_.get();
            auto* forces = field(forcePrior_.getCurrentForce());
#if FUNDEMGAMMA_SPH_HAS_GPU
            sycl::event lastPass;
#endif
            // Keep the four smoothing passes and force calculation ordered on the device.
            // The two curvature buffers swap on the host, so each pass captures its pointers by value.
            const auto submitPass = [&](const auto& operation)
            {
#if FUNDEMGAMMA_SPH_HAS_GPU
                if (gpu_)
                {
                    auto& queue = SPH::execution::execution_instance.getQueue();
                    lastPass = queue.parallel_for(sycl::range<1>(count), lastPass, [=](sycl::id<1> item)
                    {
                        operation(item[0]);
                    });
                    return;
                }
#endif
                SPH::particle_for(SPH::execution::ParallelPolicy{}, SPH::IndexRange(0, count), operation);
            };
            const auto derivative = kernelDerivative();
            submitPass([=](std::size_t i)
            {
                curvature[i] = 0;
                const auto& normal = normals[i];
                if (normal.squaredNorm() > 0 && boundary[i] != k_inlet)
                {
                    Real normalVariation = 0;
                    Real tangentMoment = 0;
                    for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                    {
                        const auto j = neighbors[entry];
                        const SPH::Vecd separation = positions[j] - positions[i];
                        const Real distance = separation.norm();
                        if (distance > 0 && normals[j].squaredNorm() > 0)
                        {
                            const Real weight = -volumes[j] * derivative(distance, separation) / distance;
                            const SPH::Vecd tangent = separation - normal.dot(separation) * normal;
                            tangentMoment += weight * tangent.squaredNorm();
                            normalVariation += weight * (normals[j] - normal).dot(tangent);
                        }
                    }
                    constexpr Real k_minimumTangentMoment = 1.e-6;
                    if (tangentMoment > k_minimumTangentMoment)
                    {
                        // A surface in 3D has two independent tangent directions.
                        curvature[i] = 2 * normalVariation / tangentMoment;
                    }
                }
            });

            // Average over the surface band. Weight by area to keep weak interior normals from dominating.
            const auto weight = kernelWeight();
            const Real selfWeight = kernel_.FactorW3D();
            constexpr int k_curvatureSmoothingPasses = 4;
            for (int pass = 0; pass < k_curvatureSmoothingPasses; ++pass)
            {
                submitPass([=](std::size_t i)
                {
                    Real weightedCurvature = 0;
                    Real totalAreaWeight = 0;
                    if (normals[i].squaredNorm() > 0)
                    {
                        totalAreaWeight = selfWeight * volumes[i] * gradients[i].norm();
                        weightedCurvature = totalAreaWeight * curvature[i];
                        for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                        {
                            const auto j = neighbors[entry];
                            if (normals[j].squaredNorm() > 0)
                            {
                                const SPH::Vecd separation = positions[i] - positions[j];
                                const Real areaWeight = volumes[j] * weight(separation.norm(), separation) *
                                                        gradients[j].norm();
                                weightedCurvature += areaWeight * curvature[j];
                                totalAreaWeight += areaWeight;
                            }
                        }
                    }
                    smoothedCurvature[i] = totalAreaWeight > 0 ? weightedCurvature / totalAreaWeight : 0;
                });
                std::swap(curvature, smoothedCurvature);
            }

            const Real h = h_;
            const Real surfaceTension = surfaceTension_;
            submitPass([=](std::size_t i)
            {
                forces[i].setZero();
                if (boundary[i] != k_inlet)
                {
                    // The liquid samples one side of the interface. Use twice the filtered color gradient.
                    // Regularize radii below the kernel scale with a half-h offset (k = 2/R for a sphere).
                    const Real regularized = curvature[i] / (1 + 0.25 * h * std::abs(curvature[i]));
                    forces[i] = -2 * surfaceTension * volumes[i] * regularized * interfaceGradient[i];
                }
            });
#if FUNDEMGAMMA_SPH_HAS_GPU
            if (gpu_)
            {
                lastPass.wait_and_throw();
                launchBalanceFreeSurfaceForces(forces);
            }
            else
#endif
            {
                balanceFreeSurfaceForces(forces);
            }
            const auto update = updatePrior_;
            launchRows(count, [=](std::size_t i)
            {
                auto rowUpdate = update;
                rowUpdate.update(i);
            });
        }

    private:
        /// Cancel the discretization residual on each isolated interface using only normal tractions.
        /// Surfaces meeting a wall or an active inlet may exchange momentum with that boundary.
        void balanceFreeSurfaceForces(SPH::Vecd* forces)
        {
            const auto* offsets = inner_.dvParticleOffset()->Data();
            const auto* neighbors = inner_.dvNeighborIndex()->Data();
            visited_.assign(particles_.TotalRealParticles(), 0);
            for (std::size_t seed = 0; seed < particles_.TotalRealParticles(); ++seed)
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
                    touchesBoundary = touchesBoundary || boundary_[i];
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

#if FUNDEMGAMMA_SPH_HAS_GPU
        /// Label each free surface in parallel. The zero label joins all surfaces touching a boundary,
        /// so their rows bypass the residual correction without any host readback.
        void launchBalanceFreeSurfaceForces(SPH::Vecd* forces)
        {
            using Index = SPH::UnsignedInt;
            using AtomicIndex = sycl::atomic_ref<Index, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>;
            const auto count = particles_.TotalRealParticles();
            const auto* offsets = field(inner_.dvParticleOffset());
            const auto* neighbors = field(inner_.dvNeighborIndex());
            const auto* normals = normals_.get();
            const auto* boundary = boundary_.get();
            auto* parents = parents_.get();
            auto* sizes = componentSizes_.get();
            auto* labels = componentLabels_.get();
            auto& queue = SPH::execution::execution_instance.getQueue();
            const auto initialized = queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> item)
            {
                const auto i = item[0];
                parents[i] = boundary[i] ? 0 : static_cast<Index>(i + 1);
                sizes[i] = 0;
            });

            // Each link strictly decreases the label. A competing link must also join the same set.
            const auto linked = queue.parallel_for(sycl::range<1>(count), initialized, [=](sycl::id<1> item)
            {
                const auto i = item[0];
                if (normals[i].squaredNorm() == 0)
                {
                    return;
                }
                const auto root = [=](Index label)
                {
                    while (label != 0)
                    {
                        const Index parent = AtomicIndex(parents[label - 1]).load();
                        if (parent == label)
                        {
                            break;
                        }
                        label = parent;
                    }
                    return label;
                };
                Index first = static_cast<Index>(i + 1);
                for (auto entry = offsets[i]; entry < offsets[i + 1]; ++entry)
                {
                    const auto j = neighbors[entry];
                    if (j >= i || normals[j].squaredNorm() == 0)
                    {
                        continue;
                    }
                    Index second = j + 1;
                    while (true)
                    {
                        first = root(first);
                        second = root(second);
                        if (first == second)
                        {
                            break;
                        }
                        const Index lower = first < second ? first : second;
                        const Index higher = first < second ? second : first;
                        const Index previous = AtomicIndex(parents[higher - 1]).fetch_min(lower);
                        first = lower;
                        if (previous == higher || previous == lower)
                        {
                            break;
                        }
                        // A concurrent union changed the root. Join its former parent to the smaller
                        // label as well, so changing the link cannot disconnect the previous component.
                        second = previous;
                    }
                }
            });

            // Pack each isolated surface into a contiguous range. The parent and size arrays
            // become range offsets and particle indices after their last read, respectively.
            const auto labeled = queue.parallel_for(sycl::range<1>(count), linked, [=](sycl::id<1> item)
            {
                const auto i = item[0];
                Index root = normals[i].squaredNorm() == 0 ? 0 : parents[i];
                while (root != 0 && parents[root - 1] != root)
                {
                    root = parents[root - 1];
                }
                labels[i] = root;
                if (root != 0)
                {
                    AtomicIndex(sizes[root - 1]).fetch_add(1);
                }
            });

            constexpr std::size_t k_groupSize = 128;
            auto* endOffsets = parents;
            const sycl::nd_range<1> scanGroup{k_groupSize, k_groupSize};
            const auto scanned = queue.parallel_for(scanGroup, labeled, [=](sycl::nd_item<1> item)
            {
                sycl::joint_exclusive_scan(item.get_group(), sizes, sizes + count, endOffsets, sycl::plus<Index>{});
            });
            auto* indices = sizes;
            const auto packed = queue.parallel_for(sycl::range<1>(count), scanned, [=](sycl::id<1> item)
            {
                const Index label = labels[item[0]];
                if (label != 0)
                {
                    const Index slot = AtomicIndex(endOffsets[label - 1]).fetch_add(1);
                    indices[slot] = item[0];
                }
            });

            // Each group solves an independent 3 x 3 system. Parallelize both passes over
            // the surface and keep every floating-point reduction inside its own group.
            const auto* volumes = volumes_;
            const auto* interfaceGradient = interfaceGradient_.get();
            const auto groupCount = (count + k_groupSize - 1) / k_groupSize;
            const sycl::nd_range<1> work{groupCount * k_groupSize, k_groupSize};
            queue.parallel_for(work, packed, [=](sycl::nd_item<1> item)
            {
                const auto group = item.get_group();
                const auto lane = item.get_local_linear_id();
                for (auto row = item.get_group_linear_id(); row < count; row += groupCount)
                {
                    const Index begin = row == 0 ? 0 : endOffsets[row - 1];
                    const Index end = endOffsets[row];
                    if (begin == end)
                    {
                        continue;
                    }
                    SPH::Vecd residual = SPH::Vecd::Zero();
                    SPH::Matd normalMoment = SPH::Matd::Zero();
                    for (auto slot = begin + lane; slot < end; slot += k_groupSize)
                    {
                        const Index i = indices[slot];
                        const Real area = volumes[i] * interfaceGradient[i].norm();
                        residual += forces[i];
                        normalMoment += area * normals[i] * normals[i].transpose();
                    }
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        residual[axis] = sycl::reduce_over_group(group, residual[axis], sycl::plus<Real>{});
                        for (int column = 0; column < 3; ++column)
                        {
                            auto& entry = normalMoment(axis, column);
                            entry = sycl::reduce_over_group(group, entry, sycl::plus<Real>{});
                        }
                    }
                    // Require three independent normal directions, just as in the CPU correction.
                    const Real trace = normalMoment.trace();
                    if (normalMoment.determinant() > 1.e-9 * trace * trace * trace)
                    {
                        const SPH::Vecd correction = normalMoment.inverse() * residual;
                        for (auto slot = begin + lane; slot < end; slot += k_groupSize)
                        {
                            const Index i = indices[slot];
                            const Real area = volumes[i] * interfaceGradient[i].norm();
                            forces[i] -= area * normals[i].dot(correction) * normals[i];
                        }
                    }
                }
            }).wait_and_throw();
        }
#endif

        static constexpr unsigned char k_wall = 1;
        static constexpr unsigned char k_inlet = 2;
        SPH::BaseParticles& particles_;
        SPH::Inner<>& inner_;
        const SPH::Kernel& kernel_;
        SPH::ForcePriorCK forcePrior_;
        SPH::ForcePriorCK::UpdateKernel updatePrior_;
#if FUNDEMGAMMA_SPH_HAS_GPU
        const bool gpu_;
#endif
        Real surfaceTension_;
        Real h_; ///< Smoothing length [m].
        Real timeStepLimit_;
        const SPH::Vecd* positions_;
        const SPH::Real* volumes_;
        const SPH::UnsignedInt* sortedRows_;
        Scratch<SPH::Vecd> gradients_ = allocateScratch<SPH::Vecd>();
        Scratch<SPH::Vecd> normals_ = allocateScratch<SPH::Vecd>();
        Scratch<SPH::Vecd> interfaceGradient_ = allocateScratch<SPH::Vecd>();
        Scratch<Real> curvature_ = allocateScratch<Real>();
        Scratch<Real> smoothedCurvature_ = allocateScratch<Real>();
        Scratch<unsigned char> boundary_ = allocateScratch<unsigned char>();
#if FUNDEMGAMMA_SPH_HAS_GPU
        Scratch<SPH::UnsignedInt> parents_ = gpu_ ? allocateScratch<SPH::UnsignedInt>() : Scratch<SPH::UnsignedInt>{nullptr, nullptr};
        Scratch<SPH::UnsignedInt> componentSizes_ = gpu_ ? allocateScratch<SPH::UnsignedInt>() : Scratch<SPH::UnsignedInt>{nullptr, nullptr};
        Scratch<SPH::UnsignedInt> componentLabels_ = gpu_ ? allocateScratch<SPH::UnsignedInt>() : Scratch<SPH::UnsignedInt>{nullptr, nullptr};
#endif
        std::vector<unsigned char> visited_;
        std::vector<std::size_t> component_;
    };
} // namespace fundem::detail
