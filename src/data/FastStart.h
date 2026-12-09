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

    /// History rows and the one-past-end offset of each owner in native row order.
    template <class t_history>
    struct FastStartContactHistory
    {
        std::vector<ContactHistoryRange> ranges;
        std::vector<t_history> rows;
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
        FastStartContactHistory<SphereRelatedContactHistory> sphereSphereHistory;
        FastStartContactHistory<SphereRelatedContactHistory> sphereLevelSetHistory;
        FastStartContactHistory<LevelSetContactHistory> levelSetLevelSetHistory;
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

    /// Reads and validates a checkpoint, then opens its extension for the derived solver.
    void readFastStartFile(
        FastStartData& data,
        const std::filesystem::path& path,
        const std::function<void(const FastStartFile&, const FastStartData&)>& readExtension,
        bool expectsSPH);

    /// Publishes one complete checkpoint, including the derived solver's extension.
    void writeFastStartFile(
        const std::filesystem::path& path,
        const FastStartOutput& output,
        const std::function<void(const FastStartFile&)>& writeExtension,
        bool containsSPH);
} // namespace fundem
