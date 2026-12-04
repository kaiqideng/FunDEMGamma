/// @file particleMaterialCpu.cpp
#include "material/storage/ParticleMaterialStorage.h"
#include "material/types/ParticleMaterial.h"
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
}

int main()
{
    using namespace fundem;
    ParticleMaterial particleMaterial;
    require(!particleMaterial.isValid() && particleMaterial.density() == 0 && particleMaterial.youngModulus() == 0 &&
            particleMaterial.poissonRatio() == 0, "unconfigured particle material");

    particleMaterial.setDensity(2500);
    require(!particleMaterial.isValid(), "density alone is insufficient");
    particleMaterial.setYoungModulus(7.0e10);
    require(particleMaterial.isValid(), "zero Poisson ratio is valid");

    for (const Real ratio : {std::nextafter(Real{-1}, Real{0}), std::nextafter(Real{0.5}, Real{0})})
    {
        particleMaterial.setPoissonRatio(ratio);
        require(particleMaterial.poissonRatio() == ratio && particleMaterial.isValid(), "Poisson ratio just inside valid range");
    }

    const ParticleMaterial validParticleMaterial = particleMaterial;
    ParticleMaterialStorage particleMaterials;
    require(particleMaterials.add(particleMaterial) == 0, "first valid particle material receives row zero");
    ParticleMaterial invalidParticleMaterial = particleMaterial;
    invalidParticleMaterial.setDensity(0);
    try
    {
        particleMaterials.add(invalidParticleMaterial);
        require(false, "adding an invalid particle material must throw");
    }
    catch (const std::invalid_argument&)
    {
        require(particleMaterials.size() == 1 && particleMaterials.host(0).density() == particleMaterial.density(),
                "rejected particle material preserves the existing row");
    }
    require(particleMaterials.add(particleMaterial) == 1 && particleMaterials.size() == 2, "next valid particle material receives row one");

    const Real infinity = std::numeric_limits<Real>::infinity();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const auto checkStoredInvalidValue = [&](auto setter, auto getter, Real value)
    {
        ParticleMaterial updated = validParticleMaterial;
        (updated.*setter)(value);
        const Real storedValue = (updated.*getter)();
        require((std::isnan(value) ? std::isnan(storedValue) : storedValue == value) && !updated.isValid(),
                "invalid property is stored and detected by explicit validation");
        (updated.*setter)((validParticleMaterial.*getter)());
        require(updated.isValid(), "corrected property restores validity");
    };

    for (const Real value : {Real{0}, Real{-1}, nan, infinity, -infinity})
    {
        checkStoredInvalidValue(&ParticleMaterial::setDensity, &ParticleMaterial::density, value);
        checkStoredInvalidValue(&ParticleMaterial::setYoungModulus, &ParticleMaterial::youngModulus, value);
    }
    for (const Real value : {Real{-2}, Real{-1}, Real{0.5}, Real{1}, nan, infinity, -infinity})
    {
        checkStoredInvalidValue(&ParticleMaterial::setPoissonRatio, &ParticleMaterial::poissonRatio, value);
    }
}
