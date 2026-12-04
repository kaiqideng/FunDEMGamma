/// @file contactMaterialCpu.cpp
#include "material/storage/LevelSetContactMaterialStorage.h"
#include "material/storage/LinearContactMaterialStorage.h"
#include "material/storage/ParticleMaterialStorage.h"
#include "material/types/LevelSetContactMaterial.h"
#include "material/types/LinearContactMaterial.h"
#include "math/Constants.h"
#include "math/Indexing.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace
{
    using namespace fundem;

    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    template <class t_contactMaterial>
    void checkPair(t_contactMaterial& material)
    {
        require(material.firstParticleMaterialIndex() == -1 && material.secondParticleMaterialIndex() == -1 && !material.isValid(),
                "unassigned particle material pair");
        ParticleMaterialStorage particleMaterials;
        const auto requireRejected = [&](int first, int second)
        {
            const int previousFirst = material.firstParticleMaterialIndex();
            const int previousSecond = material.secondParticleMaterialIndex();
            try
            {
                material.setParticleMaterialIndices(particleMaterials, first, second);
            }
            catch (const std::out_of_range&)
            {
                require(material.firstParticleMaterialIndex() == previousFirst && material.secondParticleMaterialIndex() == previousSecond,
                        "invalid particle material pair preserves both indices");
                return;
            }
            require(false, "invalid particle material index must throw");
        };
        requireRejected(0, 0);
        ParticleMaterial particleMaterial;
        particleMaterial.setDensity(1);
        particleMaterial.setYoungModulus(1);
        particleMaterials.add(particleMaterial);
        particleMaterials.add(particleMaterial);
        material.setParticleMaterialIndices(particleMaterials, 0, 0);
        require(material.firstParticleMaterialIndex() == 0 && material.secondParticleMaterialIndex() == 0 && material.isValid(),
                "contact between particles sharing a particle material");
        material.setParticleMaterialIndices(particleMaterials, 1, 0);
        require(material.firstParticleMaterialIndex() == 0 && material.secondParticleMaterialIndex() == 1 && material.isValid(),
                "symmetric particle material pair at table boundaries");
        requireRejected(-1, 1);
        requireRejected(1, -1);
        requireRejected(2, 0);
        requireRejected(0, 2);
    }

    template <class t_contactMaterial, class t_setter, class t_getter>
    void checkCoefficient(t_contactMaterial& material, t_setter setter, t_getter getter, const char* description)
    {
        for (const Real value : {Real{-1}, std::numeric_limits<Real>::infinity(),
                                 std::numeric_limits<Real>::quiet_NaN(), Real{0}, Real{1.5}})
        {
            (material.*setter)(value);
            const Real storedValue = (material.*getter)();
            const bool storedInput = std::isnan(value) ? std::isnan(storedValue) : storedValue == value;
            require(storedInput && material.isValid() == (std::isfinite(value) && value >= 0), description);
        }
    }

    template <class t_contactMaterial>
    void checkDissipation(t_contactMaterial& material)
    {
        require(material.dissipationCoefficient() == 0, "default contact dissipation");
        checkCoefficient(material, &t_contactMaterial::setDissipationCoefficient,
                         &t_contactMaterial::dissipationCoefficient, "direct contact dissipation");
        require(!material.isDashpotDampingEnabled(), "direct dissipation keeps dashpots disabled");
        material.setDashpotDampingEnabled(true);
        require(material.dissipationCoefficient() == 1.5, "switch preserves overdamped coefficient");
        material.setRestitutionCoefficient(0);
        require(material.dissipationCoefficient() == 1 && material.isValid(), "zero restitution limit");
        material.setRestitutionCoefficient(std::exp(-k_pi));
        require(isNearlyEqual(material.dissipationCoefficient(), std::sqrt(0.5)) && material.isValid(),
                "restitution conversion at exp(-pi)");
        material.setRestitutionCoefficient(1);
        require(material.dissipationCoefficient() == 0 && material.isValid() && material.isDashpotDampingEnabled(),
                "unit restitution gives zero dissipation and preserves dashpot selection");
        for (const Real restitution : {Real{-0.1}, Real{1.1}, std::numeric_limits<Real>::infinity(),
                                       std::numeric_limits<Real>::quiet_NaN()})
        {
            material.setRestitutionCoefficient(restitution);
            require(std::isnan(material.dissipationCoefficient()) && !material.isValid(), "invalid restitution");
        }
        material.setDashpotDampingEnabled(false);
        material.setDissipationCoefficient(0);
        require(material.isValid(), "direct dissipation replaces invalid restitution");
    }

    template <class t_contactStorage>
    void checkMaterialPairAdd()
    {
        ParticleMaterialStorage particleMaterials(4);
        t_contactStorage contacts;
        using ContactMaterial = std::decay_t<decltype(contacts.host(0))>;

        ContactMaterial original;
        original.setParticleMaterialIndices(particleMaterials, 2, 1);
        original.setNormalDampingCoefficient(12);
        original.setDashpotDampingEnabled(true);
        original.setDissipationCoefficient(0.5);
        if constexpr (std::is_same_v<ContactMaterial, LevelSetContactMaterial>)
        {
            original.setNormalStiffnessPerUnitArea(20);
            original.setTangentialStiffnessPerUnitArea(30);
        }
        else
        {
            original.setStiffnessEnabled(true);
            original.setRollingStiffness(40);
        }
        const auto savedIndex = contacts.add(original);
        require(savedIndex == 4 && contacts.size() == 5, "adding (2,1) grows exactly through pair row four");
        require(contacts.host(savedIndex).normalDampingCoefficient() == 12 &&
                contacts.host(savedIndex).isDashpotDampingEnabled(), "configured row is copied immediately");

        const auto checkDefaultPair = [](const t_contactStorage& table, int lowerIndex, int higherIndex)
        {
            const auto& entry = table.host(unorderedPairIndex(lowerIndex, higherIndex));
            require(entry.firstParticleMaterialIndex() == lowerIndex && entry.secondParticleMaterialIndex() == higherIndex &&
                    entry.isValid() && entry.normalDampingCoefficient() == 0 &&
                    entry.dissipationCoefficient() == 0 && !entry.isDashpotDampingEnabled(),
                    "each skipped row binds a valid default pair");
            if constexpr (std::is_same_v<ContactMaterial, LevelSetContactMaterial>)
            {
                require(entry.normalStiffnessPerUnitArea() == 0 && entry.tangentialStiffnessPerUnitArea() == 0,
                        "default LS stiffnesses are zero");
            }
            else
            {
                require(entry.normalStiffness() == 0 && !entry.isStiffnessEnabled(),
                        "default linear stiffness and switch");
            }
        };
        checkDefaultPair(contacts, 0, 0);
        checkDefaultPair(contacts, 0, 1);
        checkDefaultPair(contacts, 1, 1);
        checkDefaultPair(contacts, 0, 2);

        ContactMaterial higherPair = original;
        higherPair.setParticleMaterialIndices(particleMaterials, 1, 3);
        higherPair.setNormalDampingCoefficient(14);
        require(contacts.add(higherPair) == 7 && contacts.size() == 8, "grow from a partial triangular row");
        checkDefaultPair(contacts, 2, 2);
        checkDefaultPair(contacts, 0, 3);
        require(contacts.host(savedIndex).normalDampingCoefficient() == 12, "growth preserves earlier pairs");

        ContactMaterial replacement;
        replacement.setParticleMaterialIndices(particleMaterials, 1, 2);
        replacement.setNormalDampingCoefficient(99);
        require(contacts.add(replacement) == savedIndex && contacts.size() == 8, "reversed pair replaces in place");
        const auto& winner = contacts.host(savedIndex);
        require(winner.isValid() && winner.normalDampingCoefficient() == 99 &&
                !winner.isDashpotDampingEnabled() && winner.dissipationCoefficient() == 0,
                "last add replaces the entire earlier record");
        if constexpr (std::is_same_v<ContactMaterial, LevelSetContactMaterial>)
        {
            require(winner.normalStiffnessPerUnitArea() == 0 && winner.tangentialStiffnessPerUnitArea() == 0,
                    "overwriting replaces both nodal stiffnesses");
        }
        else
        {
            require(winner.rollingStiffness() == 0 && !winner.isStiffnessEnabled(), "overwriting resets stiffness");
        }
        const auto checkRejectedPair = [&](const ContactMaterial& invalidPair)
        {
            try
            {
                contacts.add(invalidPair);
                require(false, "adding an invalid contact material must fail");
            }
            catch (const std::invalid_argument&)
            {
                require(contacts.size() == 8 && contacts.host(savedIndex).normalDampingCoefficient() == 99 &&
                        contacts.host(7).normalDampingCoefficient() == 14, "invalid add preserves the configured rows");
            }
        };
        checkRejectedPair(ContactMaterial{});
        ContactMaterial invalidPair = replacement;
        invalidPair.setNormalDampingCoefficient(-1);
        checkRejectedPair(invalidPair);
        invalidPair.setParticleMaterialIndices(particleMaterials, 3, 3);
        checkRejectedPair(invalidPair);

        contacts.ensureParticleMaterialCount(particleMaterials.size());
        require(contacts.size() == 10 && contacts.host(savedIndex).normalDampingCoefficient() == 99 &&
                contacts.host(7).normalDampingCoefficient() == 14, "covering four particle materials preserves configured pairs");
        checkDefaultPair(contacts, 2, 3);
        checkDefaultPair(contacts, 3, 3);
        contacts.host(9).setNormalDampingCoefficient(19);
        for (const std::size_t particleMaterialCount : {4, 2, 0})
        {
            contacts.ensureParticleMaterialCount(particleMaterialCount);
            require(contacts.size() == 10 && contacts.host(9).normalDampingCoefficient() == 19,
                    "ensuring an equal or smaller particle material count preserves the full table");
        }

        t_contactStorage preallocated(5);
        require(preallocated.size() == 5, "preallocation ends at the requested pair row");
        checkDefaultPair(preallocated, 0, 0);
        checkDefaultPair(preallocated, 1, 2);
        preallocated.host(3).setNormalDampingCoefficient(43);
        preallocated.host(4).setNormalDampingCoefficient(44);
        preallocated.ensureParticleMaterialCount(3);
        require(preallocated.size() == 6 && preallocated.host(3).normalDampingCoefficient() == 43 &&
                preallocated.host(4).normalDampingCoefficient() == 44, "complete the partial table without changing pairs");
        checkDefaultPair(preallocated, 2, 2);
        preallocated.ensureParticleMaterialCount(3);
        preallocated.ensureParticleMaterialCount(2);
        require(preallocated.size() == 6 && preallocated.host(4).normalDampingCoefficient() == 44,
                "repeated or smaller particle material counts preserve an already complete table");

        // A public host reference can be the input even when growing the vector invalidates it.
        t_contactStorage aliased(1);
        aliased.host(0) = higherPair;
        require(aliased.add(aliased.host(0)) == 7 && aliased.host(7).normalDampingCoefficient() == 14,
                "growth retains aliased input properties");
    }

    void checkLinearMaterial()
    {
        using Linear = LinearContactMaterial;
        Linear material;
        require(material.normalStiffness() == 0 && material.slidingStiffness() == 0 &&
                material.rollingStiffness() == 0 && material.torsionalStiffness() == 0, "default linear stiffnesses");
        require(material.normalDampingCoefficient() == 0 && material.slidingDampingCoefficient() == 0 &&
                material.rollingDampingCoefficient() == 0 && material.torsionalDampingCoefficient() == 0,
                "default linear damping");
        require(material.slidingFrictionCoefficient() == 0 && material.rollingFrictionCoefficient() == 0 &&
                material.torsionalFrictionCoefficient() == 0, "default linear friction");
        checkPair(material);
        checkDissipation(material);
        require(!material.isStiffnessEnabled() && !material.isDashpotDampingEnabled(), "default linear switches");
        checkCoefficient(material, &Linear::setNormalStiffness, &Linear::normalStiffness, "normal stiffness");
        checkCoefficient(material, &Linear::setSlidingStiffness, &Linear::slidingStiffness, "sliding stiffness");
        checkCoefficient(material, &Linear::setRollingStiffness, &Linear::rollingStiffness, "rolling stiffness");
        checkCoefficient(material, &Linear::setTorsionalStiffness, &Linear::torsionalStiffness, "torsional stiffness");
        checkCoefficient(material, &Linear::setNormalDampingCoefficient, &Linear::normalDampingCoefficient,
                         "normal damping");
        checkCoefficient(material, &Linear::setSlidingDampingCoefficient, &Linear::slidingDampingCoefficient,
                         "sliding damping");
        checkCoefficient(material, &Linear::setRollingDampingCoefficient, &Linear::rollingDampingCoefficient,
                         "rolling damping");
        checkCoefficient(material, &Linear::setTorsionalDampingCoefficient, &Linear::torsionalDampingCoefficient,
                         "torsional damping");
        checkCoefficient(material, &Linear::setSlidingFrictionCoefficient, &Linear::slidingFrictionCoefficient,
                         "sliding friction");
        checkCoefficient(material, &Linear::setRollingFrictionCoefficient, &Linear::rollingFrictionCoefficient,
                         "rolling friction");
        checkCoefficient(material, &Linear::setTorsionalFrictionCoefficient, &Linear::torsionalFrictionCoefficient,
                         "torsional friction");
        require(!material.isStiffnessEnabled() && !material.isDashpotDampingEnabled(), "editing preserves both switches");
        material.setDashpotDampingEnabled(true);
        require(!material.isStiffnessEnabled() && material.isDashpotDampingEnabled(), "damping only");
        material.setStiffnessEnabled(true);
        require(material.isStiffnessEnabled() && material.isDashpotDampingEnabled(), "both explicit groups active");
        material.setDashpotDampingEnabled(false);
        require(material.isStiffnessEnabled() && !material.isDashpotDampingEnabled() && material.normalDampingCoefficient() == 1.5,
                "stiffness only with saved damping");
        material.setStiffnessEnabled(false);
        require(!material.isStiffnessEnabled() && material.normalStiffness() == 1.5, "saved linear stiffness");
    }

    void checkLevelSetMaterial()
    {
        using Nodal = LevelSetContactMaterial;
        Nodal material;
        require(material.normalDampingCoefficient() == 0 && material.tangentialDampingCoefficient() == 0 &&
                material.tangentialFrictionCoefficient() == 0, "default nodal damping and friction");
        require(material.normalStiffnessPerUnitArea() == 0 && material.tangentialStiffnessPerUnitArea() == 0 &&
                !material.isDashpotDampingEnabled(), "default nodal stiffnesses and dashpot switch");
        checkPair(material);
        checkDissipation(material);
        material.setTangentialStiffnessPerUnitArea(-1);
        require(!material.isValid(), "negative tangential stiffness is invalid");
        material.setTangentialStiffnessPerUnitArea(0);
        checkCoefficient(material, &Nodal::setNormalStiffnessPerUnitArea, &Nodal::normalStiffnessPerUnitArea,
                         "normal stiffness per unit area");
        checkCoefficient(material, &Nodal::setTangentialStiffnessPerUnitArea, &Nodal::tangentialStiffnessPerUnitArea,
                         "tangential stiffness per unit area");
        checkCoefficient(material, &Nodal::setNormalDampingCoefficient, &Nodal::normalDampingCoefficient,
                         "nodal normal damping");
        checkCoefficient(material, &Nodal::setTangentialDampingCoefficient, &Nodal::tangentialDampingCoefficient,
                         "nodal tangential damping");
        checkCoefficient(material, &Nodal::setTangentialFrictionCoefficient, &Nodal::tangentialFrictionCoefficient,
                         "nodal tangential friction");
        require(!material.isDashpotDampingEnabled(), "nodal coefficient edits preserve damping switch");
        material.setDashpotDampingEnabled(true);
        require(material.isDashpotDampingEnabled() && material.isValid(), "nodal damping activated");
        material.setDashpotDampingEnabled(false);
        require(!material.isDashpotDampingEnabled() && material.tangentialDampingCoefficient() == 1.5, "saved nodal damping");
    }
}

int main()
{
    checkLinearMaterial();
    checkLevelSetMaterial();
    checkMaterialPairAdd<LinearContactMaterialStorage>();
    checkMaterialPairAdd<LevelSetContactMaterialStorage>();
}
