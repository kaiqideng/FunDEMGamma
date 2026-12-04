/// @file RigidBody.cpp
#include "RigidBody.h"

#include "math/Constants.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace fundem
{
    bool RigidBody::isValid() const noexcept
    {
        if (!PointMass::isValid() || !isNearlyEqual(norm(orientation_), 1) ||
            !isFinite(angularVelocity_) || !isFinite(torque_))
        {
            return false;
        }
        if (inverseMass() == 0)
        {
            return inertiaTensor_ == Mat3::zero() && inverseInertiaTensor_ == Mat3::zero();
        }

        Mat3 expectedInverseInertia;
        if (!isFinite(inverseInertiaTensor_) || !isSymmetricPositiveDefinite(inertiaTensor_) ||
            !tryInverse(expectedInverseInertia, inertiaTensor_))
        {
            return false;
        }
        // Compare relative to each entry so a tiny but nonzero inverse inertia cannot pass as zero.
        for (std::size_t entryIndex = 0; entryIndex < Mat3::size(); ++entryIndex)
        {
            const Real expectedEntry = expectedInverseInertia[entryIndex];
            const Real storedEntry = inverseInertiaTensor_[entryIndex];
            const Real entryMagnitude = std::max(std::abs(expectedEntry), std::abs(storedEntry));
            if (std::abs(storedEntry - expectedEntry) > k_defaultTolerance * entryMagnitude)
            {
                return false;
            }
        }
        return true;
    }

    void RigidBody::setOrientation(const Quaternion& orientation) noexcept
    {
        orientation_ = orientation;
        tryNormalize(orientation_);
    }

    void RigidBody::setMassAndInertia(const Mat3& inertiaTensor, Real mass) noexcept
    {
        PointMass::setMass(mass);
        inertiaTensor_ = inertiaTensor;
        inverseInertiaTensor_ = Mat3::zero();
        tryInverse(inverseInertiaTensor_, inertiaTensor_);
    }

    void RigidBody::setInfiniteMass() noexcept
    {
        PointMass::setInfiniteMass();
        inertiaTensor_ = {};
        inverseInertiaTensor_ = {};
    }
} // namespace fundem
