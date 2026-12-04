/// @file SignedDistance.cpp
#include "SignedDistance.h"

#include "math/Constants.h"

namespace fundem
{
    void SignedDistance::setValue(Real value) noexcept
    {
        value_ = value;
    }

    bool SignedDistance::isValid() const noexcept
    {
        return isFinite(value_);
    }
} // namespace fundem
