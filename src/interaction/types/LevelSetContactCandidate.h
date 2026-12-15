/// @file LevelSetContactCandidate.h
#pragma once

#include "geometry/types/LevelSetVerletEnvelope.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

namespace fundem
{
    class LevelSetGeometry;
    class SignedDistance;

    /// Holds the slave state shared by every surface-node query for one level-set particle pair.
    /// Borrows host geometry, SDF samples and orientation only during the contact search.
    class LevelSetContactCandidate
    {
    public:
        Vec3 slavePosition{}; ///< Slave center at its selected world-space image [m].
        const Quaternion* slaveOrientation{}; ///< Local-to-world slave orientation.
        const LevelSetGeometry* slaveGeometry{}; ///< Slave field metadata.
        const SignedDistance* signedDistanceSamples{}; ///< First sample of the slave's contiguous field.
        Real pairEffectiveMass{}; ///< Effective mass of the particle pair before nodal area weighting [kg].
        LevelSetVerletEnvelopeAxis slaveVerletEnvelopeAxis{LevelSetVerletEnvelopeAxis::None}; ///< Cached slave axis.
    };
} // namespace fundem
