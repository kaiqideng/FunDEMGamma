/// @file FastStart.h
#pragma once

#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "material/storage/BondMaterialStorage.h"
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <hdf5.h>

#include <filesystem>
#include <functional>
#include <string_view>
#include <vector>

namespace fundem
{
    /// Borrows the open file during a fast-start extension callback.
    class FastStartFile
    {
    public:
        explicit FastStartFile(hid_t id) noexcept : id_(id) {}
        hid_t id() const noexcept { return id_; }

    private:
        hid_t id_;
    };

    /// Active contacts and the corresponding native master or node ranges.
    template <class t_contact>
    struct FastStartContactTable
    {
        std::vector<NeighborRange> ranges;
        std::vector<t_contact> rows;
    };

    /// A validated host checkpoint staged before it is installed in the solver.
    struct FastStartData
    {
        Vec3 minimumBoundary{};
        Vec3 maximumBoundary{};
        Vec3 gravity{};
        FixedArray<bool, 3> periodicAxes{};
        std::size_t stepIndex{};
        Real time{};
        Real timeStep{};
        GeometryStorage geometries;
        std::vector<ParticleMaterial> particleMaterials;
        std::vector<BondMaterial> bondMaterials;
        std::vector<LinearContactMaterial> linearContactMaterials;
        std::vector<LevelSetContactMaterial> levelSetContactMaterials;
        std::vector<Sphere> spheres;
        std::vector<LevelSetParticle> levelSetParticles;
        std::vector<Bond> sphereSphereBonds;
        std::vector<Bond> sphereLevelSetBonds;
        std::vector<Bond> levelSetLevelSetBonds;
        FastStartContactTable<SphereRelatedContact> sphereSphereContacts;
        FastStartContactTable<SphereRelatedContact> sphereLevelSetContacts;
        FastStartContactTable<LevelSetContact> levelSetLevelSetContacts;
        std::filesystem::path extensionPath;
    };

    /// Borrows synchronized solver tables for the duration of a checkpoint write.
    struct FastStartOutput
    {
        const GeometryStorage& geometries;
        const ParticleMaterialStorage& particleMaterials;
        const BondMaterialStorage& bondMaterials;
        const LinearContactMaterialStorage& linearContactMaterials;
        const LevelSetContactMaterialStorage& levelSetContactMaterials;
        const SphereStorage& spheres;
        const LevelSetParticleStorage& levelSetParticles;
        const SphereRelatedInteractionStorage& sphereSphere;
        const SphereRelatedInteractionStorage& sphereLevelSet;
        const LevelSetInteractionStorage& levelSetLevelSet;
        Vec3 minimumBoundary;
        Vec3 maximumBoundary;
        Vec3 gravity;
        FixedArray<bool, 3> periodicAxes;
        std::size_t stepIndex;
        Real time;
        Real timeStep;
    };

    /// Finds the valid sibling extension of a split checkpoint, if present.
    /// @param path Main Gamma fast-start archive.
    std::filesystem::path findFastStartExtensionPath(const std::filesystem::path& path);

    /// Reads and validates a checkpoint, then opens its extension for the derived solver.
    /// @param data Staged DEM tables and matched extension path.
    /// @param path Main Gamma fast-start archive.
    /// @param readExtension Reads from the sidecar for split archives or the main file for legacy archives.
    /// @param extensionKind Coupling module identifier, empty for standalone DEM.
    void readFastStartFile(
        FastStartData& data,
        const std::filesystem::path& path,
        const std::function<void(const FastStartFile&, const FastStartData&)>& readExtension,
        std::string_view extensionKind);

    /// Publishes a checkpoint after the optional extension has been written.
    /// @param path Stable path of the main Gamma fast-start archive.
    /// @param output Synchronized DEM tables and time state to write.
    /// @param writeExtension Writes to the sidecar for coupled archives.
    /// @param extensionKind Coupling module identifier, empty for standalone DEM.
    void writeFastStartFile(
        const std::filesystem::path& path,
        const FastStartOutput& output,
        const std::function<void(const FastStartFile&)>& writeExtension,
        std::string_view extensionKind);
} // namespace fundem
