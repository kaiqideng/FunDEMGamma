/// @file myLevelsetGeometry.h
#pragma once

#include "geometry/types/GeometryInput.h"
#include "geometry/types/SurfaceNode.h"
#include "geometry/types/SurfaceTriangle.h"
#include "math/Constants.h"
#include "math/Vec3.h"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace fundem
{
    /// Builds a sampled GeometryInput from a signed-distance shape and its surface mesh.
    /// Moving shapes use a centroidal frame. Fixed shapes keep their source frame and have zero mass properties.
    class myLevelsetGeometry : public GeometryInput
    {
      public:
        /// Allows a shape to be destroyed through this interface.
        virtual ~myLevelsetGeometry();

        /// Returns the source-frame position of the built geometry origin [m].
        /// Fixed builds return zero because they retain the source frame.
        const Vec3& centroidOffset() const noexcept;

        /// Builds with an integer resolution in the shape's default fixed or movable mode.
        void buildLevelsetGrid(int intervalCountOnLongestAxis);

        /// Builds the SDF grid with the given number of intervals along the longest sampling extent.
        /// Extends the SDF grid by at least two nodes on each side.
        void buildLevelsetGrid(int intervalCountOnLongestAxis, bool isFixed);

        /// Builds at the specified spacing [m] in the shape's default mode with two additional nodes per side.
        void buildLevelsetGrid(Real sdfGridSpacing, int paddingNodeCountPerSide = 2);

        /// Builds a centered grid at the given spacing [m] with an explicit fixed or movable mode.
        void buildLevelsetGrid(Real sdfGridSpacing, int paddingNodeCountPerSide, bool isFixed);

      protected:
        /// Returns whether the shape preserves its source frame and omits mass properties by default.
        virtual bool isFixedByDefault() const noexcept;

        /// Invalidates generated data after a successful change to the native shape.
        void clearBuiltGeometry() noexcept;

        /// Supplies the source-frame box enclosing the surface [m].
        /// Each axis needs positive extent, including for planar shapes.
        virtual void samplingBounds(Vec3& minimumSamplingPosition, Vec3& maximumSamplingPosition) const = 0;

        /// Evaluates the source-frame signed distance [m], negative inside the solid.
        /// On large grids, this override may be called concurrently on the same geometry.
        virtual Real evaluateSignedDistance(const Vec3& position) const = 0;

        /// Generates source-frame surface-node positions [m] and triangle indices into those positions.
        /// Both vectors start empty. The SDF grid spacing is available to choose the surface sampling density.
        /// Leaving the positions empty builds only the SDF grid, without master nodes for LS–LS contact search.
        virtual void sampleSurface(std::vector<Vec3>& surfaceNodePositions,
                                   std::vector<SurfaceTriangle>& surfaceTriangles,
                                   Real sdfGridSpacing) const = 0;

    private:
        /// Samples a validated grid and replaces the previous geometry after all data has been built.
        void buildSampledGeometry(
            const Vec3& minimumSamplingPosition,
            const Vec3& maximumSamplingPosition,
            Real sdfGridSpacing,
            int paddingNodeCountPerSide,
            bool isFixed);

        /// Samples independent SDF grid planes into a pre-sized distance array in sampling order.
        void launchSampleSignedDistances(
            std::vector<Real>& signedDistances,
            const GeometryInput& sdfGrid) const;

        /// Sets the centered sampling grid with an odd node count on each axis and returns its total size.
        static std::size_t configureSdfGrid(
            GeometryInput& input,
            const Vec3& minimumSamplingPosition,
            const Vec3& maximumSamplingPosition,
            Real sdfGridSpacing,
            int paddingNodeCountPerSide);

        /// Smooths the solid fraction over 1.5 SDF grid spacings on each side of the surface for mass integration.
        static Real computeSmoothedSolidFraction(Real distanceInSdfGridSpacings) noexcept;

        /// Integrates volume and inertia at unit density, then shifts the SDF grid to the centroid.
        static void
        integrateMassProperties(Vec3& centroidInSourceFrame, GeometryInput& input, Real inverseSdfGridSpacing);

        /// Shifts surface positions and assigns each triangle's area equally to its three nodes.
        /// A point-only surface uses the area of its enclosing sphere about the geometry origin.
        static std::vector<SurfaceNode> buildSurfaceNodes(
            const std::vector<Vec3>& surfaceNodePositions,
            const std::vector<SurfaceTriangle>& surfaceTriangles,
            const Vec3& centroidInSourceFrame);

        Vec3 centroidOffset_{}; ///< Shift of the geometry origin from the source origin [m].
    };
} // namespace fundem

namespace fundem::levelset
{
    // Imported triangle meshes.

    /// A closed indexed surface with a sampled signed-distance grid.
    /// The mesh is kept in its source frame for repeated builds.
    class TriangleMesh final : public myLevelsetGeometry
    {
      public:
        /// Creates an empty mesh that can be configured with loadOBJ().
        TriangleMesh() noexcept;

        /// Validates an indexed closed surface and orients each connected shell outward.
        TriangleMesh(std::vector<Vec3> positions, std::vector<SurfaceTriangle> triangles);

        /// Loads vertices and faces from an OBJ file. Polygon faces must be convex and planar.
        void loadOBJ(const std::string& fileName);

        /// Refines each source triangle once, sharing edge midpoints and rebuilding the query hierarchy.
        void refineSurfaceMesh();

      private:
        /// Holds one node of the triangle bounding volume hierarchy.
        class BoundingVolumeNode
        {
          public:
            Vec3 minimum_{};                     ///< Minimum corner of the descendant bounds.
            Vec3 maximum_{};                     ///< Maximum corner of the descendant bounds.
            Vec3 areaCentroid_{};                ///< Area-weighted center of the descendant triangles.
            Vec3 areaNormal_{};                  ///< Sum of triangle normals weighted by area.
            Real farFieldDistanceThreshold_{};  ///< Distance above which a branch uses its far-field approximation.
            std::size_t orderedTriangleBegin_{}; ///< First ordered triangle in this node.
            std::size_t triangleCount_{};        ///< Number of triangles in this node and its descendants.
            std::size_t leftChildIndex_{};       ///< Left child, or zero for a leaf.
            std::size_t rightChildIndex_{};      ///< Right child, or zero for a leaf.
        };

        /// Reads one OBJ face, allowing v, v/vt, v//vn and v/vt/vn vertex references.
        static void appendObjFace(
            std::vector<SurfaceTriangle>& triangles,
            std::istringstream& record,
            int vertexCount,
            std::size_t lineNumber);

        /// Finds whether a face contains the directed edge first to second.
        static bool containsDirectedEdge(const SurfaceTriangle& triangle, int first, int second) noexcept;

        /// Reverses a triangle's winding without changing its first vertex.
        static void flipTriangle(SurfaceTriangle& triangle) noexcept;

        /// Validates closed edge incidence and orients each connected shell using its signed volume.
        void orientClosedSurfaceOutward();

        /// Returns the average of the triangle's three source vertices.
        Vec3 computeTriangleCenter(std::size_t triangleIndex) const noexcept;

        /// Partitions an ordered triangle range along its longest axis and returns the new BVH node index.
        std::size_t buildTriangleHierarchyNode(std::size_t orderedTriangleBegin, std::size_t orderedTriangleEnd);

        /// Returns the squared lower distance bound from a point to this node's triangles.
        static Real computeBoundingBoxDistanceSquared(const Vec3& queryPosition,
                                                      const BoundingVolumeNode& hierarchyNode) noexcept;

        /// Searches the closer child first and prunes boxes beyond the best triangle distance.
        Real computeNearestTriangleDistanceSquared(
            const Vec3& queryPosition,
            std::size_t hierarchyNodeIndex,
            Real boxDistanceSquared,
            Real bestDistanceSquared) const noexcept;

        /// Approximates the oriented solid angle of distant triangle clusters using their area-weighted normals.
        Real computeOrientedSolidAngle(const Vec3& queryPosition, std::size_t hierarchyNodeIndex) const noexcept;

        /// Returns the source-frame bounding box of the indexed surface.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Computes unsigned distance to the nearest triangle and applies the winding sign.
        Real evaluateSignedDistance(const Vec3& queryPosition) const override;

        /// Copies native vertices and winding into the generated surface.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const override;

        std::vector<Vec3> positions_{};            ///< Vertices in the source frame before centroid correction.
        std::vector<SurfaceTriangle> triangles_{}; ///< Oriented source connectivity.
        std::vector<std::size_t> orderedTriangleIndices_{};   ///< Triangle indices ordered by the bounding hierarchy.
        std::vector<BoundingVolumeNode> triangleHierarchy_{}; ///< Bounding hierarchy rooted at index zero.
    };

    // Walls and box particles.

    /// Fixed square plane patch. The field is negative on the side opposite its outward normal.
    class PlaneWall final : public myLevelsetGeometry
    {
      public:
        /// Sets the outward normal and the full side length of the square [m].
        PlaneWall(const Vec3& outwardNormal, Real sideLength);

        /// Changes the square and clears data sampled using the previous parameters.
        void setParameter(const Vec3& outwardNormal, Real sideLength);

      private:
        /// Builds the wall with zero mass properties by default.
        bool isFixedByDefault() const noexcept override;

        /// Bounds the square with a finite sampling span normal to the patch.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Returns the oriented distance to the supporting plane.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Generates the oriented surface using shared vertices.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const override;

        Vec3 outwardNormal_{}; ///< Unit normal out of the solid.
        Real sideLength_{};    ///< Square side length [m].
    };

    /// Fixed closed rectangular solid with negative interior distance and eight shared corners.
    class BoxWall : public myLevelsetGeometry
    {
      public:
        /// Creates a box from its full dimensions [m].
        explicit BoxWall(const Vec3& dimensions);

        /// Updates the three positive full dimensions [m].
        void setParameter(const Vec3& dimensions);

        /// Returns the three full box dimensions [m].
        const Vec3& dimensions() const noexcept;

      private:
        /// Builds the wall with zero mass properties by default.
        bool isFixedByDefault() const noexcept override;

        /// Returns the source-frame bounds enclosing the closed surface.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Returns the distance to the boundary with a negative value inside the solid.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Generates the oriented surface using shared vertices.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const override;

        Vec3 dimensions_{}; ///< Full box dimensions [m].
    };

    /// Mobile rectangular solid with a welded grid of nodes on its six faces.
    class BoxParticle final : public BoxWall
    {
      public:
        using BoxWall::BoxWall;

        /// Selects the surface spacing [m] for subsequent builds. The default follows the SDF grid.
        void setTargetSurfaceSpacing(Real targetSurfaceSpacing);

        /// Returns the analytic box area divided among the current surface nodes [m²].
        Real meanSurfaceNodeArea() const noexcept;

      private:
        /// Integrates mass properties for the box particle by default.
        bool isFixedByDefault() const noexcept override;

        /// Generates six face grids with shared edge and corner nodes.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing)
            const override;

        Real targetSurfaceSpacing_{}; ///< Requested face spacing [m], or zero to follow the SDF grid.
    };

    /// Fixed capped circular cylinder with outward-facing triangles and negative interior distance.
    class CylinderWall final : public myLevelsetGeometry
    {
      public:
        /// Creates a cylinder from its rim centers and radius [m].
        CylinderWall(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real radius);

        /// Sets the endpoints and strictly positive radius [m].
        void setParameter(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real radius);

        /// Sets the number of edges on each welded circular rim. The default is 360.
        void setCircumferentialSegments(int circumferentialSegmentCount);

      private:
        /// Builds the wall with zero mass properties by default.
        bool isFixedByDefault() const noexcept override;

        /// Returns the source-frame bounds enclosing the closed surface.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Returns the distance to the boundary with a negative value inside the solid.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Generates the oriented surface using shared vertices.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const override;

        Vec3 bottomCapCenter_{};               ///< Bottom rim center [m].
        Vec3 topCapCenter_{};                  ///< Top rim center [m].
        Vec3 axisDirection_{};                 ///< Unit direction from bottom to top.
        Real axialLength_{};                   ///< Distance between the rim centers [m].
        Real radius_{};                        ///< Rim radius [m].
        int circumferentialSegmentCount_{360}; ///< Number of circumferential segments.
    };

    /// Fixed capped circular frustum. A zero-radius end produces one shared apex.
    class ConeWall final : public myLevelsetGeometry
    {
      public:
        /// Creates a frustum with the supplied rim centers and endpoint radii [m].
        ConeWall(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real bottomRadius, Real topRadius);

        /// Sets the two endpoints and nonnegative radii [m]. At least one rim must have positive size.
        void setParameter(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real bottomRadius, Real topRadius);

        /// Sets the number of edges on each circular rim. The default is 360.
        void setCircumferentialSegments(int circumferentialSegmentCount);

      private:
        /// Builds the wall with zero mass properties by default.
        bool isFixedByDefault() const noexcept override;

        /// Returns the source-frame bounds enclosing the closed surface.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Returns the distance to the boundary with a negative value inside the solid.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Generates the oriented surface using shared vertices.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real) const override;

        Vec3 bottomCapCenter_{};               ///< Bottom rim center [m].
        Vec3 topCapCenter_{};                  ///< Top rim center [m].
        Vec3 axisDirection_{};                 ///< Unit direction from bottom to top.
        Real axialLength_{};                   ///< Axial distance between rim centers [m].
        Real bottomRadius_{};                  ///< Bottom rim radius [m].
        Real topRadius_{};                     ///< Top rim radius [m].
        int circumferentialSegmentCount_{360}; ///< Number of circumferential segments.
    };

    // Convex polyhedra.

    /** Defines a convex level-set shape from a closed triangulated boundary. */
    class ConvexPolyhedron : public myLevelsetGeometry
    {
      public:
        /// Sets the largest surface edge requested for the next grid build.
        void setTargetSurfaceSpacing(Real targetSurfaceSpacing);

      protected:
        /// Stores a closed convex boundary and orients each triangle outward.
        void setPolyhedron(std::vector<Vec3> vertices, std::vector<SurfaceTriangle> triangles);

        /// Builds a regular prism with its axis along local Z.
        void setRegularPrism(Real circumradius, Real height, int sideCount);

        /// Scales the origin-centered vertices of a regular solid and triangulates its facets.
        void setRegularPolyhedron(std::vector<Vec3> vertices, Real circumradius);

        /// Returns the bounds of the configured vertices.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Measures the distance to the nearest triangle and signs it using the outward face planes.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Refines the original surface with shared edge midpoints.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing)
            const override;

      private:
        /// Finds the support planes, merges coplanar vertices, and triangulates each sorted facet.
        static std::vector<SurfaceTriangle> triangulateRegularPolyhedronFacets(const std::vector<Vec3>& vertices);

        std::vector<Vec3> vertices_;               ///< Original boundary vertices.
        std::vector<SurfaceTriangle> triangles_;   ///< Original outward-facing boundary triangles.
        std::vector<Vec3> outwardTriangleNormals_; ///< Outward face normals in triangle order.
        Vec3 minimum_{};                           ///< Minimum original vertex coordinates.
        Vec3 maximum_{};                           ///< Maximum original vertex coordinates.
        Real targetSurfaceSpacing_{0};             ///< Largest requested edge, or zero to use the grid spacing.
    };

    /** Defines a prism with a regular polygon cross section. */
    class RegularPolygonPrism final : public ConvexPolyhedron
    {
      public:
        /// Creates an unconfigured regular polygon prism.
        RegularPolygonPrism() noexcept;

        /// Sets the circumradius, height, and number of sides.
        RegularPolygonPrism(Real circumradius, Real height, int sideCount);

        /// Sets the circumradius, height, and number of sides.
        void setParameter(Real circumradius, Real height, int sideCount);
    };

    /** Defines a regular tetrahedron by its circumradius. */
    class Tetrahedron final : public ConvexPolyhedron
    {
      public:
        /// Creates an unconfigured tetrahedron.
        Tetrahedron() noexcept;

        /// Sets the distance from the center to each vertex.
        explicit Tetrahedron(Real circumradius);

        /// Sets the distance from the center to each vertex.
        void setParameter(Real circumradius);
    };

    /** Defines a regular dodecahedron by its circumradius. */
    class Dodecahedron final : public ConvexPolyhedron
    {
      public:
        /// Creates an unconfigured dodecahedron.
        Dodecahedron() noexcept;

        /// Sets the distance from the center to each vertex.
        explicit Dodecahedron(Real circumradius);

        /// Sets the distance from the center to each vertex.
        void setParameter(Real circumradius);
    };

    /** Defines a regular icosahedron by its circumradius. */
    class Icosahedron final : public ConvexPolyhedron
    {
      public:
        /// Creates an unconfigured icosahedron.
        Icosahedron() noexcept;

        /// Sets the distance from the center to each vertex.
        explicit Icosahedron(Real circumradius);

        /// Sets the distance from the center to each vertex.
        void setParameter(Real circumradius);
    };

    /** Defines a prism with a regular hexagon cross section. */
    class HexagonalPrism final : public ConvexPolyhedron
    {
      public:
        /// Creates an unconfigured hexagonal prism.
        HexagonalPrism() noexcept;

        /// Sets the cross-section circumradius and the prism height.
        HexagonalPrism(Real circumradius, Real height);

        /// Sets the cross-section circumradius and the prism height.
        void setParameter(Real circumradius, Real height);
    };

    /** Defines a prism with an equilateral triangle cross section. */
    class TriangularPrism final : public ConvexPolyhedron
    {
      public:
        /// Creates an unconfigured triangular prism.
        TriangularPrism() noexcept;

        /// Sets the cross-section circumradius and the prism height.
        TriangularPrism(Real circumradius, Real height);

        /// Sets the cross-section circumradius and the prism height.
        void setParameter(Real circumradius, Real height);
    };

    /** Defines an octahedron with one vertex on each signed coordinate axis. */
    class Octahedron final : public ConvexPolyhedron
    {
      public:
        /// Creates an unconfigured octahedron.
        Octahedron() noexcept;

        /// Sets the three distances from the center to the vertices on each axis.
        explicit Octahedron(const Vec3& halfLengths);

        /// Sets the three distances from the center to the vertices on each axis.
        void setParameter(const Vec3& halfLengths);
    };

    /** Defines a rectangular pyramid with its apex centered over the base. */
    class Pyramid final : public ConvexPolyhedron
    {
      public:
        /// Creates an unconfigured pyramid.
        Pyramid() noexcept;

        /// Sets both full base side lengths and the height.
        Pyramid(Real baseSizeX, Real baseSizeY, Real height);

        /// Sets both full base side lengths and the height.
        void setParameter(Real baseSizeX, Real baseSizeY, Real height);
    };

    // Analytic curved solids.

    /// Analytic sphere with exact signed distance and a welded geodesic mesh.
    class Sphere final : public myLevelsetGeometry
    {
      public:
        /// Creates an unconfigured sphere.
        Sphere() noexcept;

        /// Configures a sphere with positive radius [m].
        explicit Sphere(Real radius);

        /// Changes the positive, finite radius.
        void setParameter(Real radius);

        /// Returns the source sphere radius [m].
        Real radius() const noexcept;

        /// Selects an explicit number of geodesic subdivisions for the next grid build.
        void setSurfaceSubdivisionCount(int subdivisionCount = 4);

      private:
        /// Bounds the source sphere before centering the generated data.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Returns the exact signed distance to the sphere.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Scales a welded unit icosphere to the source radius.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing)
            const override;

        Real radius_{0};                  ///< Radius in source sampling coordinates.
        int surfaceSubdivisionCount_{-1}; ///< Negative selects subdivisions from the grid spacing.
    };

    /// Superellipsoid with an approximate signed distance and a projected geodesic surface mesh.
    class Superellipsoid final : public myLevelsetGeometry
    {
      public:
        /// Creates an unconfigured superellipsoid.
        Superellipsoid() noexcept;

        /// Configures the three semi-axes [m] and the equatorial and polar shape exponents.
        Superellipsoid(Real semiAxisX, Real semiAxisY, Real semiAxisZ, Real equatorialExponent, Real polarExponent);

        /// Changes the finite, positive semi-axes and shape exponents.
        void setParameter(Real semiAxisX, Real semiAxisY, Real semiAxisZ, Real equatorialExponent, Real polarExponent);

        /// Selects an explicit number of geodesic subdivisions for the next grid build.
        void setSurfaceSubdivisionCount(int subdivisionCount = 4);

      private:
        /// Bounds the superellipsoid using its three semi-axes.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Evaluates the gradient of the implicit function on its zero surface.
        Vec3 evaluateImplicitSurfaceGradient(const Vec3& position) const noexcept;

        /// Approximates the signed distance by projecting the radial separation onto the outward normal.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Subdivides and projects a welded mesh onto the analytic surface.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing)
            const override;

        Vec3 semiAxes_{};                 ///< Positive semi-axes in source sampling coordinates.
        Real equatorialExponent_{0};      ///< Shape exponent in the XY plane.
        Real polarExponent_{0};           ///< Shape exponent between the poles.
        int surfaceSubdivisionCount_{-1}; ///< Negative selects subdivisions from the grid spacing.
    };

    /// A sphere truncated by the plane z = cutPlaneZ, including its flat circular face.
    class CutSphere final : public myLevelsetGeometry
    {
      public:
        /// Creates an unconfigured cut sphere.
        CutSphere() noexcept;

        /// Sets the sphere radius and the height of the cutting plane from its original center.
        CutSphere(Real radius, Real cutPlaneZ);

        /// Updates the sphere and the plane, which must intersect the sphere away from its poles.
        void setParameter(Real radius, Real cutPlaneZ);

        /// Sets a positive surface spacing to use the next time the level-set grid is built.
        void setTargetSurfaceSpacing(Real targetSurfaceSpacing);

      protected:
        /// Bounds both the spherical portion and the flat face in sampling coordinates.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Returns the signed distance to the retained sphere or the flat disk.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Samples the shell and the disk with a shared rim, including one vertex at each pole.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing)
            const override;

      private:
        Real radius_{0};               ///< Radius of the original sphere.
        Real cutPlaneZ_{0};            ///< Height of the plane that caps the sphere.
        Real cutRimRadius_{0};         ///< Radius of the intersection circle.
        Real targetSurfaceSpacing_{0}; ///< Explicit surface spacing, with zero selecting the grid spacing.
    };

    /// A closed tube around a stadium-shaped centerline in the XY plane.
    class Link final : public myLevelsetGeometry
    {
      public:
        /// Creates an unconfigured link.
        Link() noexcept;

        /// Sets the bend radius, cross-section radius and straight-segment length.
        Link(Real centerlineBendRadius, Real tubeRadius, Real straightSectionLength);

        /// Updates the centerline and tube radii while keeping the hole open.
        void setParameter(Real centerlineBendRadius, Real tubeRadius, Real straightSectionLength);

        /// Sets a positive surface spacing to use the next time the level-set grid is built.
        void setTargetSurfaceSpacing(Real targetSurfaceSpacing);

      protected:
        /// Bounds the complete tube around the planar stadium centerline.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Returns the distance from the stadium centerline minus the tube radius.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Samples both straight sections and both turns with a periodic, welded tube.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing)
            const override;

      private:
        Real centerlineBendRadius_{0};  ///< Radius from the center of either turn to its tube centerline.
        Real straightSectionLength_{0}; ///< Length of each straight centerline section.
        Real tubeRadius_{0};            ///< Radius of the tube cross-section.
        Real targetSurfaceSpacing_{0};  ///< Explicit surface spacing, with zero selecting the grid spacing.
    };

    /// A torus centered at the origin with its circular centerline in the XY plane.
    class Torus final : public myLevelsetGeometry
    {
      public:
        /// Creates an unconfigured torus.
        Torus() noexcept;

        /// Sets the major radius and the tube cross-section radius.
        Torus(Real majorRadius, Real tubeRadius);

        /// Updates the two radii while keeping the central hole open.
        void setParameter(Real majorRadius, Real tubeRadius);

        /// Sets a positive surface spacing to use the next time the level-set grid is built.
        void setTargetSurfaceSpacing(Real targetSurfaceSpacing);

      protected:
        /// Bounds the torus in sampling coordinates.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Returns the exact signed distance to the tube.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Samples the major and minor circles with shared periodic seams.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing)
            const override;

      private:
        Real majorRadius_{0};          ///< Distance from the origin to the tube centerline.
        Real tubeRadius_{0};           ///< Radius of the tube cross-section.
        Real targetSurfaceSpacing_{0}; ///< Explicit surface spacing, with zero selecting the grid spacing.
    };

    /// A cylinder capped by two hemispheres and aligned with the Z axis.
    class Capsule final : public myLevelsetGeometry
    {
      public:
        /// Creates an unconfigured capsule.
        Capsule() noexcept;

        /// Sets the radius and the length of the straight cylinder between the hemispheres.
        Capsule(Real radius, Real cylinderLength);

        /// Updates the radius and cylinder length. A zero cylinder length gives a sphere.
        void setParameter(Real radius, Real cylinderLength);

        /// Sets a positive surface spacing to use the next time the level-set grid is built.
        void setTargetSurfaceSpacing(Real targetSurfaceSpacing);

      protected:
        /// Bounds the cylinder and both hemispheres in sampling coordinates.
        void samplingBounds(Vec3& minimum, Vec3& maximum) const override;

        /// Returns the distance from the axial segment minus the capsule radius.
        Real evaluateSignedDistance(const Vec3& position) const override;

        /// Samples the cylinder and both caps with shared equators and one vertex at each pole.
        void sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing)
            const override;

      private:
        Real radius_{0};               ///< Cylinder and hemisphere radius.
        Real cylinderLength_{0};       ///< Straight length between the hemisphere centers.
        Real targetSurfaceSpacing_{0}; ///< Explicit surface spacing, with zero selecting the grid spacing.
    };

    // Seeded irregular mesh generation.

    /// Generates a seeded, star-shaped triangle mesh with radial offsets from a sphere.
    std::unique_ptr<TriangleMesh> makeRandomShape(
        Real radius,
        Real minimumRadialOffset,
        Real maximumRadialOffset,
        int subdivisionLevel = 3,
        std::uint64_t seed = 0);

    /// Generates a seeded, star-shaped triangle mesh with radial offsets from a superellipsoid.
    std::unique_ptr<TriangleMesh> makeRandomShape(
        const Vec3& semiAxes,
        Real equatorialExponent,
        Real polarExponent,
        Real minimumRadialOffset,
        Real maximumRadialOffset,
        int subdivisionLevel = 3,
        std::uint64_t seed = 0);
} // namespace fundem::levelset
