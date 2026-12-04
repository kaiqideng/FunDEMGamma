/// @file ParticleMaterial.cpp
#include "ParticleMaterial.h"

#include "math/Constants.h"

namespace fundem
{
    namespace
    {
        /// Checks that a density or modulus is finite and strictly positive.
        bool isFinitePositive(Real value) noexcept
        {
            return isFinite(value) && value > 0;
        }

        /// Checks that Poisson's ratio lies within the open elastic interval (-1, 0.5).
        bool isValidPoissonRatio(Real poissonRatio) noexcept
        {
            return poissonRatio > -1 && poissonRatio < 0.5;
        }
    } // namespace

    bool ParticleMaterial::isValid() const noexcept
    {
        return isFinitePositive(density_) && isFinitePositive(youngModulus_) && isValidPoissonRatio(poissonRatio_);
    }

    void ParticleMaterial::setDensity(Real density) noexcept
    {
        density_ = density;
    }

    void ParticleMaterial::setYoungModulus(Real youngModulus) noexcept
    {
        youngModulus_ = youngModulus;
    }

    void ParticleMaterial::setPoissonRatio(Real poissonRatio) noexcept
    {
        poissonRatio_ = poissonRatio;
    }
} // namespace fundem
