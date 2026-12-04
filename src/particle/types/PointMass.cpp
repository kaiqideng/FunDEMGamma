/// @file PointMass.cpp
#include "PointMass.h"

#include "math/Constants.h"
#include "math/Vec3.h"

#include <cmath>
#include <limits>

namespace fundem
{
    bool PointMass::isValid() const noexcept
    {
        return isFinite(position_) && isFinite(velocity_) && isFinite(force_) &&
            isFinite(inverseMass_) && inverseMass_ >= 0;
    }

    void PointMass::setMass(Real mass) noexcept
    {
        // A zero mass has an infinite reciprocal, which isValid() rejects.
        inverseMass_ = mass == 0 ? std::copysign(std::numeric_limits<Real>::infinity(), mass) : 1 / mass;
    }
} // namespace fundem
