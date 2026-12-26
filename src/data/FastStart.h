/// @file FastStart.h
#pragma once

#include "data/Hdf5IO.h"
#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "material/storage/BondMaterialStorage.h"
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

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
        std::vector<NeighborRange> ranges_;
        std::vector<t_contact> rows_;
    };

    /// A validated host checkpoint staged before it is installed in the solver.
    struct FastStartData
    {
        Vec3 minimumBoundary_{};
        Vec3 maximumBoundary_{};
        Vec3 gravity_{};
        FixedArray<bool, 3> periodicAxes_{};
        std::size_t stepIndex_{};
        Real time_{};
        Real timeStep_{};
        GeometryStorage geometries_;
        std::vector<ParticleMaterial> particleMaterials_;
        std::vector<BondMaterial> bondMaterials_;
        std::vector<LinearContactMaterial> linearContactMaterials_;
        std::vector<LevelSetContactMaterial> levelSetContactMaterials_;
        std::vector<Sphere> spheres_;
        std::vector<LevelSetParticle> levelSetParticles_;
        std::vector<Bond> sphereSphereBonds_;
        std::vector<Bond> sphereLevelSetBonds_;
        std::vector<Bond> levelSetLevelSetBonds_;
        FastStartContactTable<SphereRelatedContact> sphereSphereContacts_;
        FastStartContactTable<SphereRelatedContact> sphereLevelSetContacts_;
        FastStartContactTable<LevelSetContact> levelSetLevelSetContacts_;
        std::filesystem::path extensionPath_;
    };

    /// Borrows synchronized solver tables for the duration of a checkpoint write.
    struct FastStartOutput
    {
        const GeometryStorage& geometries_;
        const ParticleMaterialStorage& particleMaterials_;
        const BondMaterialStorage& bondMaterials_;
        const LinearContactMaterialStorage& linearContactMaterials_;
        const LevelSetContactMaterialStorage& levelSetContactMaterials_;
        const SphereStorage& spheres_;
        const LevelSetParticleStorage& levelSetParticles_;
        const SphereRelatedInteractionStorage& sphereSphere_;
        const SphereRelatedInteractionStorage& sphereLevelSet_;
        const LevelSetInteractionStorage& levelSetLevelSet_;
        Vec3 minimumBoundary_;
        Vec3 maximumBoundary_;
        Vec3 gravity_;
        FixedArray<bool, 3> periodicAxes_;
        std::size_t stepIndex_;
        Real time_;
        Real timeStep_;
    };

    inline constexpr const char* k_fastStartFileName = "restart.fstart";

    /// Clears stale output on first initialization while retaining the input and last published checkpoint.
    void prepareOutputDirectory(
        const std::filesystem::path& outputDirectory,
        const std::filesystem::path& inputArchive,
        const std::filesystem::path& inputExtension);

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
