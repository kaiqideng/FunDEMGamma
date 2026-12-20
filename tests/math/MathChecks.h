/// @file MathChecks.h
#pragma once

#include "math/Constants.h"
#include "math/Indexing.h"
#include "math/Mat3.h"
#include "math/Quaternion.h"
#include "math/Vec3.h"

#include <cstdio>
#include <limits>

namespace fundem::test
{
    /// Runs the same numerical boundary cases on the CPU or with host inputs passed to a GPU kernel.
    class MathChecks
    {
    public:
        /// Returns the source line of the first failed check, or zero when all checks pass.
        FUNDEM_MATH_HD int run() const;

    private:
        Real infinity_{std::numeric_limits<Real>::infinity()};
        Real nan_{std::numeric_limits<Real>::quiet_NaN()};
        int gridDimensions_[3]{3, 4, 2};
        int maximumIndex_{std::numeric_limits<int>::max()};
    };

    /// Checks dimensionless values scaled to order one.
    FUNDEM_MATH_HD inline bool isCloseTo(Real actual, Real expected)
    {
        return actual >= expected - 1.0e-12 && actual <= expected + 1.0e-12;
    }

    // Report the failing source line on both the host and the device.
#define FUNDEM_CHECK(...) \
    do \
    { \
        if (!(__VA_ARGS__)) \
        { \
            return __LINE__; \
        } \
    } \
    while (false)

    FUNDEM_MATH_HD inline int MathChecks::run() const
    {
        static_assert(cross(Vec3::unitX(), Vec3::unitY()) == Vec3::unitZ());
        static_assert(Mat3::identity() * Vec3{1, 2, 3} == Vec3{1, 2, 3});
        constexpr Vec3 k_vectorOffset{2, -3, 4};
        constexpr Mat3 diagonalOffset = Mat3::diagonal(k_vectorOffset);
        constexpr Quaternion k_quaternionIncrement{2, -3, 4, -5};
        static_assert((Vec3::unitX() + k_vectorOffset) - k_vectorOffset == Vec3::unitX());
        static_assert((Mat3::identity() + diagonalOffset) - diagonalOffset == Mat3::identity());
        static_assert((Quaternion::identity() + k_quaternionIncrement) - k_quaternionIncrement == Quaternion::identity());

        static_assert(unorderedPairIndex(0, 0) == 0 && unorderedPairIndex(1, 1) == 2);
        constexpr int k_unitGridDimensions[3]{1, 1, 1};
        static_assert(linearGridIndex(k_unitGridDimensions, 0, 0, 0) == 0);
        FUNDEM_CHECK(linearGridIndex(gridDimensions_, 2, 0, 0) == 2);
        FUNDEM_CHECK(linearGridIndex(gridDimensions_, 0, 1, 0) == 3);
        FUNDEM_CHECK(linearGridIndex(gridDimensions_, 0, 0, 1) == 12);
        FUNDEM_CHECK(linearGridIndex(gridDimensions_, 2, 3, 1) == 23);
        FUNDEM_CHECK(linearGridIndex(gridDimensions_, -1, 0, 0) == -1);
        FUNDEM_CHECK(linearGridIndex(gridDimensions_, 3, 0, 0) == -1);
        FUNDEM_CHECK(linearGridIndex(gridDimensions_, 0, 4, 0) == -1);
        FUNDEM_CHECK(linearGridIndex(gridDimensions_, 0, 0, 2) == -1);
        const int emptyGridDimensions[3]{3, 0, 2};
        FUNDEM_CHECK(linearGridIndex(emptyGridDimensions, 0, 0, 0) == -1);
        const int largeGridDimensions[3]{maximumIndex_, maximumIndex_, maximumIndex_};
        FUNDEM_CHECK(linearGridIndex(largeGridDimensions, 0, 1, 0) == maximumIndex_);
        FUNDEM_CHECK(linearGridIndex(largeGridDimensions, 1, 1, 0) == -1);
        FUNDEM_CHECK(linearGridIndex(largeGridDimensions, 0, 0, maximumIndex_ - 1) == -1);

        const int largeSpatialCellCounts[3]{maximumIndex_, maximumIndex_, 2};
        FUNDEM_CHECK(spatialGridCellHash(gridDimensions_, 2, 3, 1) == 23);
        FUNDEM_CHECK(spatialGridCellHash(largeSpatialCellCounts, 1, 1, 0) == 2'147'483'648LL);
        FUNDEM_CHECK(spatialGridCellHash(largeSpatialCellCounts, maximumIndex_ - 1, maximumIndex_ - 1, 1) ==
                     9'223'372'028'264'841'217LL);

        int firstPairIndex = -1;
        int secondPairIndex = -1;
        int expectedPairIndex = 0;
        for (int larger = 0; larger < gridDimensions_[1]; ++larger)
        {
            for (int smaller = 0; smaller <= larger; ++smaller)
            {
                FUNDEM_CHECK(unorderedPairIndex(smaller, larger) == expectedPairIndex);
                FUNDEM_CHECK(unorderedPairIndex(larger, smaller) == expectedPairIndex);
                FUNDEM_CHECK(tryUnorderedPairIndices(firstPairIndex, secondPairIndex, expectedPairIndex));
                FUNDEM_CHECK(firstPairIndex == smaller && secondPairIndex == larger);
                ++expectedPairIndex;
            }
        }
        FUNDEM_CHECK(unorderedPairIndex(-1, maximumIndex_) == -1);
        FUNDEM_CHECK(unorderedPairIndex(maximumIndex_, -1) == -1);
        FUNDEM_CHECK(unorderedPairIndex(0, 65536) == 2'147'516'416LL);
        const auto lastPairIndex = unorderedPairIndex(maximumIndex_, maximumIndex_);
        FUNDEM_CHECK(lastPairIndex == 2'305'843'010'287'435'775LL);
        FUNDEM_CHECK(tryUnorderedPairIndices(firstPairIndex, secondPairIndex,
                                            unorderedPairIndex(0, maximumIndex_)));
        FUNDEM_CHECK(firstPairIndex == 0 && secondPairIndex == maximumIndex_);
        FUNDEM_CHECK(tryUnorderedPairIndices(firstPairIndex, secondPairIndex, lastPairIndex));
        FUNDEM_CHECK(firstPairIndex == maximumIndex_ && secondPairIndex == maximumIndex_);
        FUNDEM_CHECK(!tryUnorderedPairIndices(firstPairIndex, secondPairIndex, lastPairIndex + 1));
        FUNDEM_CHECK(firstPairIndex == maximumIndex_ && secondPairIndex == maximumIndex_);

        FUNDEM_CHECK(isCloseTo(degreesToRadians(180), k_pi) && isCloseTo(radiansToDegrees(k_halfPi), 90));
        FUNDEM_CHECK(isNearlyEqual(infinity_, infinity_) && !isNearlyEqual(infinity_, -infinity_));
        FUNDEM_CHECK(!isNearlyEqual(nan_, nan_) && !isNearlyZero(nan_));
        FUNDEM_CHECK(!isNearlyEqual(1, 1, nan_, 0) && !isNearlyEqual(1, 1, 0, infinity_));
        FUNDEM_CHECK(!isNearlyZero(0, infinity_));
        FUNDEM_CHECK(isNearlyEqual(1, 1.01, 0.02, 0) && !isNearlyEqual(1, 1.01, 0.001, 0));
        Vec3 direction{3, -4, 0};
        FUNDEM_CHECK(tryNormalize(direction));
        FUNDEM_CHECK(isNearlyEqual(direction, {0.6, -0.8, 0}));
        Vec3 shortVector{1e-13, 0, 0};
        FUNDEM_CHECK(!tryNormalize(shortVector) && shortVector.x == 1e-13);
        FUNDEM_CHECK(tryNormalize(shortVector, 0) && isCloseTo(shortVector.x, 1));
        Vec3 zeroVector{};
        FUNDEM_CHECK(!tryNormalize(zeroVector) && zeroVector == Vec3::zero());
        Vec3 nonfiniteVector{infinity_, 1, 2};
        FUNDEM_CHECK(!tryNormalize(nonfiniteVector) && nonfiniteVector.x == infinity_ && nonfiniteVector.y == 1);

        // Relative singularity tolerance is independent of the units used for the matrix.
        const Real matrixScales[]{1, 1e-12};
        for (Real scale : matrixScales)
        {
            const Mat3 matrix{scale, scale, 0, 0, 2 * scale, scale, 0, 0, scale};
            Mat3 inverseMatrix;
            FUNDEM_CHECK(tryInverse(inverseMatrix, matrix));
            FUNDEM_CHECK(isNearlyEqual(matrix * inverseMatrix, Mat3::identity()));
        }
        Mat3 inverseMatrix = Mat3::identity();
        FUNDEM_CHECK(!tryInverse(inverseMatrix, Mat3::diagonal({1, 0, 2})) && inverseMatrix == Mat3::identity());
        FUNDEM_CHECK(!tryInverse(inverseMatrix, Mat3::diagonal({1, 1, 1.0e-14})) && inverseMatrix == Mat3::identity());
        FUNDEM_CHECK(!tryInverse(inverseMatrix, Mat3::diagonal({nan_, 1, 1})) &&
            inverseMatrix == Mat3::identity());

        const Quaternion q{2, -1, 3, 4};
        Quaternion inverseQuaternion;
        FUNDEM_CHECK(tryInverse(inverseQuaternion, q));
        FUNDEM_CHECK(isNearlyEqual(q * inverseQuaternion, Quaternion::identity()));

        Quaternion preservedQuaternion{2, 3, 4, 5};
        FUNDEM_CHECK(!tryInverse(preservedQuaternion, Quaternion::zero()) &&
            preservedQuaternion == Quaternion{2, 3, 4, 5});
        FUNDEM_CHECK(!Quaternion::tryFromAxisAngle(preservedQuaternion, Vec3::zero(), k_halfPi) &&
            preservedQuaternion == Quaternion{2, 3, 4, 5});

        Quaternion initialOrientation{};
        FUNDEM_CHECK(Quaternion::tryFromAxisAngle(initialOrientation, Vec3::unitZ(), k_halfPi));
        FUNDEM_CHECK(isSameRotation(initialOrientation, -initialOrientation));
        Quaternion rotationVectorOrientation{};
        FUNDEM_CHECK(Quaternion::tryFromRotationVector(rotationVectorOrientation, k_halfPi * Vec3::unitZ()) &&
            isSameRotation(rotationVectorOrientation, initialOrientation));
        Vec3 rotatedAxis{};
        Vec3 recoveredAxis{};
        FUNDEM_CHECK(tryRotate(rotatedAxis, initialOrientation, Vec3::unitX()) &&
            isNearlyEqual(rotatedAxis, Vec3::unitY()));
        FUNDEM_CHECK(tryInverseRotate(recoveredAxis, initialOrientation, rotatedAxis) &&
            isNearlyEqual(recoveredAxis, Vec3::unitX()));
        Mat3 rotationMatrix{};
        FUNDEM_CHECK(tryRotationMatrix(rotationMatrix, initialOrientation) &&
            isNearlyEqual(rotationMatrix * Vec3::unitX(), rotatedAxis));

        // The normalized Euler update with |omega| * dt / 2 = 1 is a quarter turn.
        Quaternion worldStepOrientation{};
        Quaternion bodyStepOrientation{};
        FUNDEM_CHECK(tryIntegrateWorldAngularVelocity(worldStepOrientation, initialOrientation, Vec3::unitX(), 2));
        FUNDEM_CHECK(tryIntegrateBodyAngularVelocity(bodyStepOrientation, initialOrientation, Vec3::unitX(), 2));
        FUNDEM_CHECK(tryRotate(rotatedAxis, worldStepOrientation, Vec3::unitX()) &&
            isNearlyEqual(rotatedAxis, Vec3::unitZ()));
        FUNDEM_CHECK(tryRotate(rotatedAxis, bodyStepOrientation, Vec3::unitX()) &&
            isNearlyEqual(rotatedAxis, Vec3::unitY()));
        return 0;
    }

#undef FUNDEM_CHECK

    inline int reportMathResult(int failedLine)
    {
        if (failedLine != 0)
        {
            std::fprintf(stderr, "MathChecks.h:%d failed\n", failedLine);
            return 1;
        }
        return 0;
    }
}
