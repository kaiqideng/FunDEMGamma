/// @file LevelSetContactCandidate.h
#pragma once

#include "geometry/types/LevelSetVerletEnvelope.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

namespace fundem
{
    class LevelSetGeometry;

    /// Holds the slave state shared by every surface-node query for one level-set particle pair.
    /// Borrows host geometry, SDF samples and orientation only during the contact search.
    class LevelSetContactCandidate
    {
    public:
        Vec3 slavePosition_{}; ///< Slave center at its selected world-space image [m].
        const Quaternion* slaveOrientation_{}; ///< Local-to-world slave orientation.
        const LevelSetGeometry* slaveGeometry_{}; ///< Slave field metadata.
        const Real* signedDistanceSamples_{}; ///< First sample of the slave's contiguous field.
        Real pairEffectiveMass_{}; ///< Effective mass of the particle pair before nodal area weighting [kg].
        LevelSetVerletEnvelopeAxis slaveVerletEnvelopeAxis_{LevelSetVerletEnvelopeAxis::None}; ///< Cached slave axis.
        const unsigned char* sdfCellContactFlags_{}; ///< Candidate cells used while building node neighbors.
    };
} // namespace fundem
