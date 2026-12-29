/// @file AnimationOutput.h
#pragma once

#include "data/AnimationLayout.h"
#include "geometry/storage/GeometryStorage.h"
#include "interaction/storage/LevelSetInteractionStorage.h"
#include "interaction/storage/SphereRelatedInteractionStorage.h"
#include "interaction/types/Contact.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "particle/storage/LevelSetParticleStorage.h"
#include "particle/storage/SphereStorage.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace fundem
{
    /// Selects additional output columns that read fields directly from stored host records.
    /// @tparam t_row Particle, contact or bond type supplying registered member fields.
    template <class t_row>
    class OutputFields
    {
        using Reader = std::variant<
            std::int64_t (*)(const t_row&),
            double (*)(const t_row&),
            const Vec3& (*)(const t_row&),
            const Quaternion& (*)(const t_row&),
            const Mat3& (*)(const t_row&)>;

    public:
        /// Adds a column using a registered member field and a unique dataset name within its output group.
        /// @tparam t_field Field tag that points to a stored member of this row.
        /// @param name Single HDF5 dataset name.
        /// @throws std::invalid_argument If the name is invalid or already used in that output group.
        template <class t_field>
        void add(std::string name)
        {
            if (name.empty() || name == "." || name.find('/') != std::string::npos ||
                name.find('\0') != std::string::npos)
            {
                throw std::invalid_argument("An animation field name must be a single HDF5 dataset name.");
            }
            for (const auto& column : columns_)
            {
                if (column.first == name)
                {
                    throw std::invalid_argument("Duplicate animation field name: " + name);
                }
            }
            constexpr bool k_isContact = std::is_base_of_v<Contact, t_row>;
            constexpr bool k_isBond = std::is_same_v<Bond, t_row>;
            if constexpr (k_isContact || k_isBond)
            {
                const bool isDefaultName = name == "id1" || name == "id2" || name == "normal" ||
                    (k_isContact && (name == "contact_point" || name == "normal_force")) ||
                    (k_isBond && (name == "bond_point" || name == "damage_factor"));
                if (isDefaultName)
                {
                    throw std::invalid_argument("Animation field name is reserved in this output group: " + name);
                }
            }

            using Value = std::decay_t<decltype(std::declval<const t_row&>().*t_field::k_member)>;
            if constexpr (std::is_integral_v<Value> || std::is_enum_v<Value>)
            {
                columns_.emplace_back(std::move(name), +[](const t_row& row)
                {
                    return static_cast<std::int64_t>(row.*t_field::k_member);
                });
            }
            else if constexpr (std::is_floating_point_v<Value>)
            {
                columns_.emplace_back(std::move(name), +[](const t_row& row)
                {
                    return static_cast<double>(row.*t_field::k_member);
                });
            }
            else
            {
                static_assert(std::is_same_v<Value, Vec3> || std::is_same_v<Value, Quaternion> ||
                              std::is_same_v<Value, Mat3>, "This stored member type has no output representation.");
                columns_.emplace_back(std::move(name), +[](const t_row& row) -> const Value&
                {
                    return row.*t_field::k_member;
                });
            }
        }

        /// Reports whether extra columns have been selected.
        bool empty() const noexcept
        {
            return columns_.empty();
        }

        /// Visits each dataset name and typed member reader in registration order.
        /// @tparam t_visitField Callable accepting a dataset name and a reader of a stored row.
        template <class t_visitField>
        void visit(const t_visitField& visitField) const
        {
            for (const auto& column : columns_)
            {
                std::visit([&](const auto& read)
                    {
                        visitField(column.first, read);
                    }, column.second);
            }
        }

    private:
        std::vector<std::pair<std::string, Reader>> columns_;
    };

    /// Selects the additional stored attributes to include in an animation frame.
    class AnimationOutputFields
    {
    public:
        OutputFields<Sphere> spheres_;
        OutputFields<LevelSetParticle> levelSetParticles_;
        OutputFields<SphereRelatedContact> sphereRelatedContacts_;
        OutputFields<LevelSetContact> levelSetContacts_;
        OutputFields<Bond> bonds_;
    };

#if defined(FUNDEMGAMMA_HAS_HDF5)
    /// Writes all shared level-set surface meshes in their geometry frames as a VTKHDF geometry library.
    /// Use geometry.vtkhdf beside the animation frames. A rewritten library retains the geometry row IDs.
    void writeGeometryLibrary(const std::filesystem::path& path, const GeometryStorage& geometries);

    /// Writes one ON-DEM-style animation frame from the current host particle and interaction rows.
    /// Call with synchronized host data and a geometry.vtkhdf library in the same directory for level sets.
    void writeAnimationFrame(
        const std::filesystem::path& path,
        const SphereStorage& spheres,
        const LevelSetParticleStorage& levelSetParticles,
        const SphereRelatedInteractionStorage& sphereSphere,
        const SphereRelatedInteractionStorage& sphereLevelSet,
        const LevelSetInteractionStorage& levelSetLevelSet,
        std::size_t stepIndex,
        Real time,
        Real timeStep,
        const AnimationOutputFields& extraFields = {});
#endif
} // namespace fundem
