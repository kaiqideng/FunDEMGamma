/// @file bondMaterialCpu.cpp
#include "material/storage/BondMaterialStorage.h"
#include "material/types/BondMaterial.h"
#include "math/Constants.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace
{
    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }

    void checkFractureSwitches()
    {
        fundem::BondMaterial material;
        require(!material.isFractureEnabled() && !material.isStiffnessSofteningEnabled(), "initially disabled");
        material.setStiffnessSofteningEnabled(true);
        require(!material.isFractureEnabled() && !material.isStiffnessSofteningEnabled(), "softening requires fracture");
        material.setFractureEnabled(true);
        require(material.isFractureEnabled() && !material.isStiffnessSofteningEnabled(), "fracture only");
        material.setStiffnessSofteningEnabled(true);
        material.setFractureEnabled(true);
        require(material.isFractureEnabled() && material.isStiffnessSofteningEnabled(), "softening stays enabled");
        material.setStiffnessSofteningEnabled(false);
        require(material.isFractureEnabled() && !material.isStiffnessSofteningEnabled(), "turn off softening alone");
        material.setStiffnessSofteningEnabled(true);
        material.setFractureEnabled(false);
        require(!material.isFractureEnabled() && !material.isStiffnessSofteningEnabled(), "turning off fracture clears both");
        material.setFractureEnabled(true);
        require(material.isFractureEnabled() && !material.isStiffnessSofteningEnabled(), "re-enable fracture alone");
    }
}

int main()
{
    checkFractureSwitches();
    using namespace fundem;
    BondMaterial material;
    require(!material.isValid() && material.youngModulus() == 0 && material.poissonRatio() == 0 &&
            material.cohesion() == 0 && material.tensileStrength() == 0 && material.internalFrictionCoefficient() == 0 &&
            material.modeICriticalEnergy() == 0 && material.modeIICriticalEnergy() == 0 &&
            material.modeMixityExponent() == 1.75, "default bond material");

    material.setYoungModulus(3.0e9);
    require(material.isValid(), "zero strengths, fracture energies and friction coefficient");
    material.setFractureEnabled(true);
    material.setCohesion(1);
    require(!material.isValid(), "fracture requires positive tensile strength");
    material.setStiffnessSofteningEnabled(true);
    require(!material.isValid(), "softening requires positive tensile strength");
    material.setTensileStrength(1);
    require(material.isValid(), "positive strengths allow fracture with softening");
    material.setCohesion(0);
    require(!material.isValid(), "fracture requires positive cohesion");
    material.setTensileStrength(0);
    material.setFractureEnabled(false);
    require(material.isValid(), "elastic-only material accepts zero strengths");
    for (const Real ratio : {std::nextafter(Real{-1}, Real{0}), std::nextafter(Real{0.5}, Real{0})})
    {
        material.setPoissonRatio(ratio);
        require(material.poissonRatio() == ratio && material.isValid(), "Poisson ratio just inside its bounds");
    }
    material.setInternalFrictionCoefficient(2);
    require(material.internalFrictionCoefficient() == 2 && isNearlyEqual(material.internalFrictionAngle(), std::atan(2.0)) &&
            material.isValid(), "direct coefficient above one");
    material.setInternalFrictionAngle(k_pi / 4);
    require(isNearlyEqual(material.internalFrictionCoefficient(), 1) && isNearlyEqual(material.internalFrictionAngle(), k_pi / 4),
            "45-degree angle gives unit friction");
    material.setInternalFrictionAngle(0);
    require(material.internalFrictionCoefficient() == 0 && material.isValid(), "zero angle gives zero friction");
    const Real angleBelowLimit = std::nextafter(k_halfPi, Real{0});
    material.setInternalFrictionAngle(angleBelowLimit);
    require(isNearlyEqual(material.internalFrictionCoefficient(), std::tan(angleBelowLimit)) && material.isValid(),
            "angle just below pi/2");

    BondMaterialStorage materials;
    require(materials.add(material) == 0, "first valid material receives row zero");
    BondMaterial invalidMaterial = material;
    invalidMaterial.setFractureEnabled(true);
    try
    {
        materials.add(invalidMaterial);
        require(false, "adding an invalid material must throw");
    }
    catch (const std::invalid_argument&)
    {
        require(materials.size() == 1 && materials.host(0).youngModulus() == material.youngModulus(),
                "rejected material preserves the existing row");
    }
    require(materials.add(material) == 1 && materials.size() == 2, "next valid material receives row one");

    const Real infinity = std::numeric_limits<Real>::infinity();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const auto checkInvalidValues = [&](auto setter, auto getter, std::initializer_list<Real> invalidValues)
    {
        for (const Real value : invalidValues)
        {
            BondMaterial edited = material;
            (edited.*setter)(value);
            const Real storedValue = (edited.*getter)();
            require((std::isnan(value) ? std::isnan(storedValue) : storedValue == value) && !edited.isValid(),
                    "setter preserves invalid input and validation rejects it");
        }
    };
    checkInvalidValues(&BondMaterial::setYoungModulus, &BondMaterial::youngModulus, {0, -1, infinity, nan});
    checkInvalidValues(&BondMaterial::setPoissonRatio, &BondMaterial::poissonRatio, {-1, 0.5, infinity, nan});
    checkInvalidValues(&BondMaterial::setCohesion, &BondMaterial::cohesion, {-1, infinity, nan});
    checkInvalidValues(&BondMaterial::setTensileStrength, &BondMaterial::tensileStrength, {-1, infinity, nan});
    checkInvalidValues(&BondMaterial::setInternalFrictionCoefficient, &BondMaterial::internalFrictionCoefficient,
                       {-0.01, infinity, nan});
    for (const Real angle : {-0.01, k_halfPi, k_pi + k_pi / 4, infinity, nan})
    {
        material.setInternalFrictionAngle(angle);
        require(std::isnan(material.internalFrictionCoefficient()) && !material.isValid(), "angle outside physical range");
    }
    material.setInternalFrictionCoefficient(0.5);
    require(material.isValid(), "direct assignment replaces invalid angle");
    checkInvalidValues(&BondMaterial::setModeICriticalEnergy, &BondMaterial::modeICriticalEnergy, {-1, infinity, nan});
    checkInvalidValues(&BondMaterial::setModeIICriticalEnergy, &BondMaterial::modeIICriticalEnergy, {-1, infinity, nan});
    checkInvalidValues(&BondMaterial::setModeMixityExponent, &BondMaterial::modeMixityExponent, {0, -1, infinity, nan});
}
