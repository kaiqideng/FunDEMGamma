/// @file StateOutput.h
#pragma once

#include "data/AnimationOutput.h"
#include "material/storage/BondMaterialStorage.h"
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "math/FixedArray.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <vector>

#if __has_include(<hdf5.h>)
namespace fundem
{
    namespace stateOutputDetail
    {
        /// Writes all of a model or snapshot's files before publishing the directory.
        /// @tparam t_write Callable that writes the files under the temporary directory.
        template <class t_write>
        void writeStateDirectory(const std::filesystem::path& directory, const t_write& write)
        {
            const auto outputDirectory = directory.has_filename() ? directory : directory.parent_path();
            if (!outputDirectory.has_filename() || std::filesystem::exists(outputDirectory))
            {
                throw std::runtime_error("State output requires a new directory: " + directory.string());
            }
            if (outputDirectory.has_parent_path())
            {
                std::filesystem::create_directories(outputDirectory.parent_path());
            }

            auto temporaryDirectory = outputDirectory;
            temporaryDirectory += ".tmp";
            if (!std::filesystem::create_directory(temporaryDirectory))
            {
                throw std::runtime_error("State output directory is already in use: " + temporaryDirectory.string());
            }
            try
            {
                write(temporaryDirectory);
                std::filesystem::rename(temporaryDirectory, outputDirectory);
            }
            catch (...)
            {
                std::error_code error;
                std::filesystem::remove_all(temporaryDirectory, error);
                throw;
            }
        }

        /// Writes one state container file with its schema version, step and time.
        /// @tparam t_write Callable that writes the contents of the HDF5 file.
        template <class t_write>
        void writeStateFile(
            const std::filesystem::path& path,
            const t_write& write,
            std::size_t stepIndex,
            Real time,
            Real timeStep)
        {
            outputDetail::writeFile(path, [&](hid_t file)
            {
                const outputDetail::DataSpace scalar{H5Screate(H5S_SCALAR)};
                constexpr std::int64_t k_schemaVersion = 1;
                const auto outputStepIndex = static_cast<std::uint64_t>(stepIndex);
                const double outputTime = time;
                const double outputTimeStep = timeStep;
                outputDetail::writeAttribute(
                    file, "schema_version", H5T_STD_I64LE, H5T_NATIVE_INT64, &k_schemaVersion, scalar.id());
                outputDetail::writeAttribute(
                    file, "step_index", H5T_STD_U64LE, H5T_NATIVE_UINT64, &outputStepIndex, scalar.id());
                outputDetail::writeAttribute(file, "time", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &outputTime, scalar.id());
                outputDetail::writeAttribute(
                    file, "time_step", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &outputTimeStep, scalar.id());
                write(file);
            });
        }

        /// Writes one stored column in host table row order.
        /// @tparam t_storage Host table providing size() and read-only host(row) access.
        /// @tparam t_read Const member function pointer that reads the stored field.
        template <class t_storage, class t_read>
        void writeStoredColumn(const t_storage& rows, const t_read& getter, hid_t file, const char* name)
        {
            outputDetail::writeColumn(file, name, rows.size(), [&](std::size_t row) -> decltype(auto)
            {
                return (rows.host(row).*getter)();
            });
        }

        /// Writes the geometry metadata and the three packed tables used for LS calculations.
        inline void writeGeometryState(const GeometryStorage& geometries, hid_t file)
        {
            using outputDetail::createGroup;
            using outputDetail::writeArray;
            using outputDetail::writeColumn;

            const std::size_t geometryCount = geometries.size();
            const auto metadata = createGroup(file, "geometries");
            const auto signedDistances = createGroup(file, "signed_distances");
            const auto surfaceNodes = createGroup(file, "surface_nodes");
            const auto surfaceTriangles = createGroup(file, "surface_triangles");
            const auto writeGeometryColumn = [&](const auto& getter, const char* name)
            {
                writeColumn(metadata.id(), name, geometryCount, [&](std::size_t geometryIndex) -> decltype(auto)
                {
                    return (geometries.geometry(geometryIndex).*getter)();
                });
            };

            writeGeometryColumn(&LevelSetGeometry::gridOrigin, "grid_origin");
            writeGeometryColumn(&LevelSetGeometry::gridSpacing, "grid_spacing");
            writeGeometryColumn(&LevelSetGeometry::inverseGridSpacing, "inverse_grid_spacing");
            writeGeometryColumn(&LevelSetGeometry::signedDistanceOffset, "signed_distance_offset");
            writeGeometryColumn(&LevelSetGeometry::surfaceNodeOffset, "surface_node_offset");
            writeGeometryColumn(&LevelSetGeometry::surfaceTriangleOffset, "surface_triangle_offset");
            writeGeometryColumn(&LevelSetGeometry::boundingRadius, "bounding_radius");
            writeGeometryColumn(&LevelSetGeometry::searchBoundingRadius, "search_bounding_radius");
            writeGeometryColumn(&LevelSetGeometry::volume, "volume");
            writeGeometryColumn(&LevelSetGeometry::unitDensityInertiaTensor, "unit_density_inertia_tensor");

            writeColumn(metadata.id(), "signed_distance_count", geometryCount, [&](std::size_t geometryIndex)
            {
                return geometries.signedDistanceCount(geometryIndex);
            });
            writeColumn(metadata.id(), "surface_node_count", geometryCount, [&](std::size_t geometryIndex)
            {
                return geometries.surfaceNodeCount(geometryIndex);
            });
            writeColumn(metadata.id(), "surface_triangle_count", geometryCount, [&](std::size_t geometryIndex)
            {
                return geometries.surfaceTriangleCount(geometryIndex);
            });

            std::vector<std::int64_t> nodeCountsPerAxis;
            nodeCountsPerAxis.reserve(3 * geometryCount);
            for (std::size_t geometryIndex = 0; geometryIndex < geometryCount; ++geometryIndex)
            {
                const auto& counts = geometries.geometry(geometryIndex).gridNodeCountsPerAxis();
                nodeCountsPerAxis.insert(nodeCountsPerAxis.end(), std::begin(counts), std::end(counts));
            }
            writeArray(metadata.id(), "grid_node_counts_per_axis", nodeCountsPerAxis.data(), geometryCount, 3);

            {
                std::vector<double> values;
                for (std::size_t geometryIndex = 0; geometryIndex < geometryCount; ++geometryIndex)
                {
                    const auto* shapeDistances = geometries.signedDistanceData(geometryIndex);
                    const std::size_t sampleCount = geometries.signedDistanceCount(geometryIndex);
                    for (std::size_t sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex)
                    {
                        values.push_back(shapeDistances[sampleIndex].value());
                    }
                }
                writeArray(signedDistances.id(), "value", values.data(), values.size());
            }
            {
                std::vector<double> localPositions;
                std::vector<double> areas;
                for (std::size_t geometryIndex = 0; geometryIndex < geometryCount; ++geometryIndex)
                {
                    const std::size_t nodeCount = geometries.surfaceNodeCount(geometryIndex);
                    for (std::size_t nodeIndex = 0; nodeIndex < nodeCount; ++nodeIndex)
                    {
                        const auto& node = geometries.surfaceNode(geometryIndex, nodeIndex);
                        const auto& position = node.localPosition();
                        localPositions.insert(localPositions.end(), {position.x, position.y, position.z});
                        areas.push_back(node.area());
                    }
                }
                writeArray(surfaceNodes.id(), "local_position", localPositions.data(), areas.size(), 3);
                writeArray(surfaceNodes.id(), "area", areas.data(), areas.size());
            }
            {
                std::vector<std::int64_t> nodeIndices;
                std::size_t totalTriangleCount = 0;
                for (std::size_t geometryIndex = 0; geometryIndex < geometryCount; ++geometryIndex)
                {
                    const std::size_t triangleCount = geometries.surfaceTriangleCount(geometryIndex);
                    for (std::size_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
                    {
                        const auto& indices = geometries.surfaceTriangle(geometryIndex, triangleIndex).nodeIndices();
                        nodeIndices.insert(nodeIndices.end(), std::begin(indices), std::end(indices));
                    }
                    totalTriangleCount += triangleCount;
                }
                writeArray(surfaceTriangles.id(), "node_indices", nodeIndices.data(), totalTriangleCount, 3);
            }
        }

        /// Writes reference geometry, endpoints and stiffness for a bond table.
        inline void writeBondModel(const BondStorage& bonds, hid_t file)
        {
            writeStoredColumn(bonds, &Bond::pairType, file, "pair_type");
            writeStoredColumn(bonds, &Bond::masterParticleIndex, file, "master_particle_index");
            writeStoredColumn(bonds, &Bond::slaveParticleIndex, file, "slave_particle_index");
            writeStoredColumn(bonds, &Bond::isMasterFirstInPairOrder, file, "master_precedes_slave");
            writeStoredColumn(bonds, &Bond::bondMaterialIndex, file, "bond_material_index");
            writeStoredColumn(bonds, &Bond::referenceMidpoint, file, "reference_midpoint");
            writeStoredColumn(bonds, &Bond::referenceNormal, file, "reference_normal");
            writeStoredColumn(bonds, &Bond::referenceLength, file, "reference_length");
            writeStoredColumn(bonds, &Bond::crossSectionArea, file, "cross_section_area");
            writeStoredColumn(bonds, &Bond::masterEndpointLocalPosition, file, "master_endpoint_local_position");
            writeStoredColumn(bonds, &Bond::masterEndpointLocalNormal, file, "master_endpoint_local_normal");
            writeStoredColumn(bonds, &Bond::masterEndpointLocalTangent1, file, "master_endpoint_local_tangent_1");
            writeStoredColumn(bonds, &Bond::masterEndpointLocalTangent2, file, "master_endpoint_local_tangent_2");
            writeStoredColumn(bonds, &Bond::slaveEndpointLocalPosition, file, "slave_endpoint_local_position");
            writeStoredColumn(bonds, &Bond::slaveEndpointLocalNormal, file, "slave_endpoint_local_normal");
            writeStoredColumn(bonds, &Bond::slaveEndpointLocalTangent1, file, "slave_endpoint_local_tangent_1");
            writeStoredColumn(bonds, &Bond::slaveEndpointLocalTangent2, file, "slave_endpoint_local_tangent_2");
            writeStoredColumn(bonds, &Bond::axialStiffness, file, "axial_stiffness");
            writeStoredColumn(bonds, &Bond::shearStiffness, file, "shear_stiffness");
            writeStoredColumn(bonds, &Bond::bendingStiffness, file, "bending_stiffness");
            writeStoredColumn(bonds, &Bond::torsionalStiffness, file, "torsional_stiffness");
        }
    } // namespace stateOutputDetail

    /// Writes the stable tables for one initialization into the supplied model directory.
    /// Supply the synchronized host model before writing any snapshots that refer to it.
    /// @param modelDirectory New directory for the fixed model tables.
    /// @param particleMaterials Physical properties indexed by particle material row.
    /// @param bondMaterials Constitutive properties indexed by bond material row.
    /// @param linearContactMaterials Material pair table for sphere-related contacts.
    /// @param levelSetContactMaterials Material pair table for level-set contacts.
    /// @param geometries Shared LS geometries, including the distance and surface tables.
    /// @param spheres Sphere model fields in particle row order.
    /// @param levelSetParticles LS particle model fields in particle row order.
    /// @param sphereSphereBonds Bonds between two spheres.
    /// @param sphereLevelSetBonds Bonds between a sphere and a level-set particle.
    /// @param levelSetLevelSetBonds Bonds between two level-set particles.
    /// @param minimumBoundary Minimum domain coordinates [m].
    /// @param maximumBoundary Maximum domain coordinates [m].
    /// @param gravity Gravitational acceleration [m/s²].
    /// @param stepIndex Global step at initialization.
    /// @param time Simulation time at initialization [s].
    /// @param timeStep Integration time step [s].
    /// @param periodicAxes Enabled periodic axes in x, y, z order.
    inline void writeModel(
        const std::filesystem::path& modelDirectory,
        const ParticleMaterialStorage& particleMaterials,
        const BondMaterialStorage& bondMaterials,
        const LinearContactMaterialStorage& linearContactMaterials,
        const LevelSetContactMaterialStorage& levelSetContactMaterials,
        const GeometryStorage& geometries,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const BondStorage& sphereSphereBonds,
        const BondStorage& sphereLevelSetBonds,
        const BondStorage& levelSetLevelSetBonds,
        const Vec3& minimumBoundary,
        const Vec3& maximumBoundary,
        const Vec3& gravity,
        std::size_t stepIndex,
        Real time,
        Real timeStep,
        FixedArray<bool, 3> periodicAxes = {})
    {
        using stateOutputDetail::writeBondModel;
        using stateOutputDetail::writeGeometryState;
        using stateOutputDetail::writeStateDirectory;
        using stateOutputDetail::writeStateFile;
        using stateOutputDetail::writeStoredColumn;

        writeStateDirectory(modelDirectory, [&](const std::filesystem::path& directory)
        {
            writeStateFile(directory / "particle_materials.h5", [&](hid_t file)
            {
                writeStoredColumn(particleMaterials, &ParticleMaterial::density, file, "density");
                writeStoredColumn(particleMaterials, &ParticleMaterial::youngModulus, file, "young_modulus");
                writeStoredColumn(particleMaterials, &ParticleMaterial::poissonRatio, file, "poisson_ratio");
            }, stepIndex, time, timeStep);

            writeStateFile(directory / "bond_materials.h5", [&](hid_t file)
            {
                writeStoredColumn(bondMaterials, &BondMaterial::youngModulus, file, "young_modulus");
                writeStoredColumn(bondMaterials, &BondMaterial::poissonRatio, file, "poisson_ratio");
                writeStoredColumn(bondMaterials, &BondMaterial::cohesion, file, "cohesion");
                writeStoredColumn(bondMaterials, &BondMaterial::tensileStrength, file, "tensile_strength");
                writeStoredColumn(bondMaterials, &BondMaterial::internalFrictionCoefficient, file,
                                  "internal_friction_coefficient");
                writeStoredColumn(bondMaterials, &BondMaterial::modeICriticalEnergy, file, "mode_i_critical_energy");
                writeStoredColumn(bondMaterials, &BondMaterial::modeIICriticalEnergy, file, "mode_ii_critical_energy");
                writeStoredColumn(bondMaterials, &BondMaterial::modeMixityExponent, file, "mode_mixity_exponent");
                writeStoredColumn(bondMaterials, &BondMaterial::isFractureEnabled, file, "fracture_enabled");
                writeStoredColumn(bondMaterials, &BondMaterial::isStiffnessSofteningEnabled, file,
                                  "stiffness_softening_enabled");
            }, stepIndex, time, timeStep);

            writeStateFile(directory / "linear_contact_materials.h5", [&](hid_t file)
            {
                using Material = LinearContactMaterial;
                writeStoredColumn(linearContactMaterials, &Material::firstParticleMaterialIndex, file,
                                  "first_particle_material_index");
                writeStoredColumn(linearContactMaterials, &Material::secondParticleMaterialIndex, file,
                                  "second_particle_material_index");
                writeStoredColumn(linearContactMaterials, &Material::normalStiffness, file, "normal_stiffness");
                writeStoredColumn(linearContactMaterials, &Material::slidingStiffness, file, "sliding_stiffness");
                writeStoredColumn(linearContactMaterials, &Material::rollingStiffness, file, "rolling_stiffness");
                writeStoredColumn(linearContactMaterials, &Material::torsionalStiffness, file, "torsional_stiffness");
                writeStoredColumn(linearContactMaterials, &Material::normalDampingCoefficient, file,
                                  "normal_damping_coefficient");
                writeStoredColumn(linearContactMaterials, &Material::slidingDampingCoefficient, file,
                                  "sliding_damping_coefficient");
                writeStoredColumn(linearContactMaterials, &Material::rollingDampingCoefficient, file,
                                  "rolling_damping_coefficient");
                writeStoredColumn(linearContactMaterials, &Material::torsionalDampingCoefficient, file,
                                  "torsional_damping_coefficient");
                writeStoredColumn(linearContactMaterials, &Material::slidingFrictionCoefficient, file,
                                  "sliding_friction_coefficient");
                writeStoredColumn(linearContactMaterials, &Material::rollingFrictionCoefficient, file,
                                  "rolling_friction_coefficient");
                writeStoredColumn(linearContactMaterials, &Material::torsionalFrictionCoefficient, file,
                                  "torsional_friction_coefficient");
                writeStoredColumn(linearContactMaterials, &Material::dissipationCoefficient, file,
                                  "dissipation_coefficient");
                writeStoredColumn(linearContactMaterials, &Material::isStiffnessEnabled, file, "stiffness_enabled");
                writeStoredColumn(linearContactMaterials, &Material::isDashpotDampingEnabled, file,
                                  "dashpot_damping_enabled");
            }, stepIndex, time, timeStep);

            writeStateFile(directory / "level_set_contact_materials.h5", [&](hid_t file)
            {
                using Material = LevelSetContactMaterial;
                writeStoredColumn(levelSetContactMaterials, &Material::firstParticleMaterialIndex, file,
                                  "first_particle_material_index");
                writeStoredColumn(levelSetContactMaterials, &Material::secondParticleMaterialIndex, file,
                                  "second_particle_material_index");
                writeStoredColumn(levelSetContactMaterials, &Material::normalStiffnessPerUnitArea, file,
                                  "normal_stiffness_per_unit_area");
                writeStoredColumn(levelSetContactMaterials, &Material::tangentialStiffnessPerUnitArea, file,
                                  "tangential_stiffness_per_unit_area");
                writeStoredColumn(levelSetContactMaterials, &Material::normalDampingCoefficient, file,
                                  "normal_damping_coefficient");
                writeStoredColumn(levelSetContactMaterials, &Material::tangentialDampingCoefficient, file,
                                  "tangential_damping_coefficient");
                writeStoredColumn(levelSetContactMaterials, &Material::tangentialFrictionCoefficient, file,
                                  "tangential_friction_coefficient");
                writeStoredColumn(levelSetContactMaterials, &Material::dissipationCoefficient, file,
                                  "dissipation_coefficient");
                writeStoredColumn(levelSetContactMaterials, &Material::isDashpotDampingEnabled, file,
                                  "dashpot_damping_enabled");
            }, stepIndex, time, timeStep);

            writeStateFile(directory / "geometries.h5", [&](hid_t file)
            {
                writeGeometryState(geometries, file);
            }, stepIndex, time, timeStep);

            writeStateFile(directory / "spheres.h5", [&](hid_t file)
            {
                writeStoredColumn(spheres, &Sphere::particleMaterialIndex, file, "particle_material_index");
                writeStoredColumn(spheres, &Sphere::radius, file, "radius");
                writeStoredColumn(spheres, &PointMass::inverseMass, file, "inverse_mass");
                writeStoredColumn(spheres, &RigidBody::inertiaTensor, file, "inertia_tensor");
                writeStoredColumn(spheres, &RigidBody::inverseInertiaTensor, file, "inverse_inertia_tensor");
            }, stepIndex, time, timeStep);

            writeStateFile(directory / "level_set_particles.h5", [&](hid_t file)
            {
                writeStoredColumn(levelSetParticles, &LevelSetParticle::particleMaterialIndex, file,
                                  "particle_material_index");
                writeStoredColumn(levelSetParticles, &LevelSetParticle::geometryIndex, file, "geometry_index");
                writeStoredColumn(levelSetParticles, &PointMass::inverseMass, file, "inverse_mass");
                writeStoredColumn(levelSetParticles, &RigidBody::inertiaTensor, file, "inertia_tensor");
                writeStoredColumn(levelSetParticles, &RigidBody::inverseInertiaTensor, file, "inverse_inertia_tensor");
            }, stepIndex, time, timeStep);

            writeStateFile(directory / "sphere_sphere_bonds.h5", [&](hid_t file)
            {
                writeBondModel(sphereSphereBonds, file);
            }, stepIndex, time, timeStep);
            writeStateFile(directory / "sphere_level_set_bonds.h5", [&](hid_t file)
            {
                writeBondModel(sphereLevelSetBonds, file);
            }, stepIndex, time, timeStep);
            writeStateFile(directory / "level_set_level_set_bonds.h5", [&](hid_t file)
            {
                writeBondModel(levelSetLevelSetBonds, file);
            }, stepIndex, time, timeStep);

            writeStateFile(directory / "model.h5", [&](hid_t file)
            {
                using outputDetail::writeColumn;
                writeColumn(file, "minimum_boundary", 1, [&](std::size_t)
                            {
                                return minimumBoundary;
                            });
                writeColumn(file, "maximum_boundary", 1, [&](std::size_t)
                            {
                                return maximumBoundary;
                            });
                if (periodicAxes[0] || periodicAxes[1] || periodicAxes[2])
                {
                    const std::int64_t axisFlags[]{periodicAxes[0], periodicAxes[1], periodicAxes[2]};
                    outputDetail::writeArray(file, "periodic_axes", axisFlags, 1, 3);
                }
                writeColumn(file, "gravity", 1, [&](std::size_t)
                            {
                                return gravity;
                            });
            }, stepIndex, time, timeStep);
        });
    }

    namespace stateOutputDetail
    {
        /// Writes step-dependent kinematics and loads in the same row order as the fixed particle table.
        /// @tparam t_particle Sphere or level-set particle stored in the host table.
        template <class t_particle>
        void writeParticleState(const HostDeviceStorage<t_particle>& particles, hid_t file)
        {
            writeStoredColumn(particles, &PointMass::position, file, "position");
            writeStoredColumn(particles, &RigidBody::orientation, file, "orientation");
            writeStoredColumn(particles, &PointMass::velocity, file, "velocity");
            writeStoredColumn(particles, &RigidBody::angularVelocity, file, "angular_velocity");
            writeStoredColumn(particles, &PointMass::force, file, "force");
            writeStoredColumn(particles, &RigidBody::torque, file, "torque");
        }

        /// Writes the active contact prefix with the spring state needed for the next search.
        /// @tparam t_contact Sphere-related or level-set contact stored in the host table.
        template <class t_contact>
        void writeContactState(const HostDeviceStorage<t_contact>& contacts, hid_t file, int activeContactCount)
        {
            if (activeContactCount < 0 || static_cast<std::size_t>(activeContactCount) > contacts.size())
            {
                throw std::logic_error("State output requires host rows for all active contacts.");
            }
            const auto contactCount = static_cast<std::size_t>(activeContactCount);
            using outputDetail::writeColumn;
            writeColumn(file, "master_particle_index", contactCount,
                        [&](std::size_t row)
                        {
                            return contacts.host(row).masterParticleIndex();
                        });
            writeColumn(file, "slave_particle_index", contactCount,
                        [&](std::size_t row)
                        {
                            return contacts.host(row).slaveParticleIndex();
                        });
            if constexpr (std::is_same_v<t_contact, SphereRelatedContact>)
            {
                writeColumn(file, "sliding_spring_deformation", contactCount,
                            [&](std::size_t row)
                            {
                                return contacts.host(row).slidingSpringDeformation();
                            });
                writeColumn(file, "rolling_spring_deformation", contactCount,
                            [&](std::size_t row)
                            {
                                return contacts.host(row).rollingSpringDeformation();
                            });
                writeColumn(file, "torsional_spring_deformation", contactCount,
                            [&](std::size_t row)
                            {
                                return contacts.host(row).torsionalSpringDeformation();
                            });
            }
            else
            {
                writeColumn(file, "tangential_spring_deformation", contactCount,
                            [&](std::size_t row)
                            {
                                return contacts.host(row).tangentialSpringDeformation();
                            });
            }
        }

        /// Writes the full owner table in contact order, including owners with zero contacts.
        inline void writeContactRanges(const NeighborRangeStorage& ranges, hid_t file)
        {
            writeStoredColumn(ranges, &NeighborRange::count, file, "count");
            writeStoredColumn(ranges, &NeighborRange::endOffset, file, "end_offset");
        }

        /// Writes stored world geometry and damage history in the same row order as the fixed bond table.
        inline void writeBondState(const BondStorage& bonds, hid_t file)
        {
            writeStoredColumn(bonds, &Bond::point, file, "bond_point");
            writeStoredColumn(bonds, &Bond::normal, file, "normal");
            writeStoredColumn(bonds, &Bond::damageFactor, file, "damage_factor");
            writeStoredColumn(bonds, &Bond::hasDamageStarted, file, "damage_started");
            writeStoredColumn(bonds, &Bond::onsetEffectiveStress, file, "onset_effective_stress");
            writeStoredColumn(bonds, &Bond::onsetEffectiveDisplacement, file, "onset_effective_displacement");
            writeStoredColumn(bonds, &Bond::maximumEffectiveDisplacement, file, "maximum_effective_displacement");
            writeStoredColumn(bonds, &Bond::failureEffectiveDisplacement, file, "failure_effective_displacement");
            writeStoredColumn(
                bonds, &Bond::mixedModeCriticalEnergyReleaseRate, file, "mixed_mode_critical_energy_release_rate");
        }
    } // namespace stateOutputDetail

    /// Writes a completed step from synchronized host data into a new step directory.
    /// The caller evaluates loads first when writing step zero and downloads any required GPU fields.
    /// @param relativeModelDirectory Fixed model directory relative to the solver output directory.
    inline void writeStateSnapshot(
        const std::filesystem::path& stepDirectory,
        const std::filesystem::path& relativeModelDirectory,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const SphereRelatedInteractionStorage& sphereSphere,
        const SphereRelatedInteractionStorage& sphereLevelSet,
        const LevelSetInteractionStorage& levelSetLevelSet,
        std::size_t stepIndex,
        Real time,
        Real timeStep)
    {
        using namespace stateOutputDetail;
        writeStateDirectory(stepDirectory, [&](const std::filesystem::path& directory)
        {
            const auto writeContainer = [&](const char* name, const auto& write)
            {
                writeStateFile(directory / name, write, stepIndex, time, timeStep);
            };

            writeContainer("spheres.h5", [&](hid_t file)
                           {
                               writeParticleState(spheres, file);
                           });
            writeContainer("level_set_particles.h5", [&](hid_t file)
                           {
                               writeParticleState(levelSetParticles, file);
                           });

            writeContainer("sphere_sphere_contacts.h5", [&](hid_t file)
            {
                writeContactState(sphereSphere.contacts(), file, sphereSphere.contactCount());
            });
            writeContainer("sphere_level_set_contacts.h5", [&](hid_t file)
            {
                writeContactState(sphereLevelSet.contacts(), file, sphereLevelSet.contactCount());
            });
            writeContainer("level_set_level_set_contacts.h5", [&](hid_t file)
            {
                writeContactState(levelSetLevelSet.contacts(), file, levelSetLevelSet.contactCount());
            });

            writeContainer("sphere_sphere_contact_ranges.h5", [&](hid_t file)
            {
                writeContactRanges(sphereSphere.contactRanges(), file);
            });
            writeContainer("sphere_level_set_contact_ranges.h5", [&](hid_t file)
            {
                writeContactRanges(sphereLevelSet.contactRanges(), file);
            });
            writeContainer("level_set_level_set_contact_ranges.h5", [&](hid_t file)
            {
                writeContactRanges(levelSetLevelSet.nodeContactRanges(), file);
            });

            writeContainer("sphere_sphere_bonds.h5", [&](hid_t file)
                           {
                               writeBondState(sphereSphere.bonds(), file);
                           });
            writeContainer("sphere_level_set_bonds.h5", [&](hid_t file)
            {
                writeBondState(sphereLevelSet.bonds(), file);
            });
            writeContainer("level_set_level_set_bonds.h5", [&](hid_t file)
            {
                writeBondState(levelSetLevelSet.bonds(), file);
            });
            writeContainer("snapshot.h5", [&](hid_t file)
            {
                outputDetail::writeTextAttribute(file, "model_directory", relativeModelDirectory.generic_string());
            });
        });
    }
} // namespace fundem
#endif
