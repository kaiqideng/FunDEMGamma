/// @file LevelSetContact.h
#pragma once

#include "Contact.h"
#include "data/DeviceLayout.h"
#include "math/Constants.h"
#include "math/Vec3.h"

namespace fundem
{
    /// Stores the sampling node, tributary area and tangential spring state of one level-set nodal contact.
    class LevelSetContact : public Contact
    {
    public:
        /// Returns the row of the master's sampling node in the GlobalSurfaceNode table, or -1 when unassigned.
        constexpr int globalSurfaceNodeIndex() const noexcept
        {
            return globalSurfaceNodeIndex_;
        }
        /// Returns the tributary area of the master surface node [m²].
        constexpr Real area() const noexcept
        {
            return area_;
        }
        /// Returns the stored tangential spring energy [J].
        constexpr Real tangentialElasticEnergy() const noexcept
        {
            return tangentialElasticEnergy_;
        }
        /// Returns the tangential spring displacement [m].
        constexpr const Vec3& tangentialSpringDeformation() const noexcept
        {
            return tangentialSpringDeformation_;
        }

        /// Sets the row of the master's sampling node in the GlobalSurfaceNode table, or -1 when unassigned.
        void setGlobalSurfaceNodeIndex(int globalSurfaceNodeIndex) noexcept;
        /// Sets the tributary area of the master surface node [m²].
        void setArea(Real area) noexcept;
        /// Sets the stored tangential spring energy [J].
        void setTangentialElasticEnergy(Real tangentialElasticEnergy) noexcept;
        /// Sets the tangential spring displacement [m].
        void setTangentialSpringDeformation(const Vec3& tangentialSpringDeformation) noexcept;

    private:
        int globalSurfaceNodeIndex_{-1};            ///< Row of the master's sampling node in the GlobalSurfaceNode table, or -1 when unassigned.
        Real area_{0};                              ///< Tributary area of the master surface node [m²].
        Real tangentialElasticEnergy_{0};           ///< Stored tangential spring energy [J].
        Vec3 tangentialSpringDeformation_{0, 0, 0}; ///< Tangential spring displacement [m].

    public:
        inline static constexpr auto k_globalSurfaceNodeIndexMember = &LevelSetContact::globalSurfaceNodeIndex_;
        using GlobalSurfaceNodeIndexField = MemberField<&k_globalSurfaceNodeIndexMember>;
        inline static constexpr auto k_areaMember = &LevelSetContact::area_;
        using AreaField = MemberField<&k_areaMember>;
        inline static constexpr auto k_tangentialElasticEnergyMember = &LevelSetContact::tangentialElasticEnergy_;
        using TangentialElasticEnergyField = MemberField<&k_tangentialElasticEnergyMember>;
        inline static constexpr auto k_tangentialSpringDeformationMember = &LevelSetContact::tangentialSpringDeformation_;
        using TangentialSpringDeformationField = MemberField<&k_tangentialSpringDeformationMember>;

        using Layout = Contact::Layout::Append<GlobalSurfaceNodeIndexField, AreaField,
                                               TangentialElasticEnergyField, TangentialSpringDeformationField>;
    };
} // namespace fundem
