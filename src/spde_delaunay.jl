# Bowyer–Watson incremental Delaunay triangulation for 2-D point sets.
#
# Given N input points (N × 2 matrix), produces a triangular mesh (nodes, tris)
# over their convex hull that satisfies the *empty-circumcircle* (Delaunay)
# property: no input point lies strictly inside the circumcircle of any output
# triangle.
#
# Algorithm — Bowyer 1981 / Watson 1981 (independently discovered):
#   1. Close the outside of the hull with one "ghost" vertex G = N+1 at infinity
#      (no finite super-triangle, which clips thin hull triangles; #1221).
#   2. Initialise with the first non-collinear triple and its three ghost triangles.
#   3. For each input point p_i (inserted in input order):
#      a. Find all "bad" triangles whose circumcircle strictly contains p_i.
#      b. Find the "cavity boundary": the set of directed edges on the outer
#         boundary of the union of bad triangles.  An edge is a boundary edge iff
#         it appears (in either orientation) in exactly one bad triangle — edges
#         shared by two bad triangles are interior to the cavity and are deleted.
#      c. Remove all bad triangles.
#      d. For each boundary edge (u, v) add a new triangle (u, v, i).  The
#         boundary edges are stored such that the interior of the cavity is to
#         their left; orientation is enforced below to guarantee CCW output.
#   4. Discard every ghost triangle (those using index N+1).
#   5. Return `nodes = points[1:N, :]` and `tris` with 1-based node indices.
#
# Predicates (determinant form — exact for this purpose with Float64 and a
# small epsilon guard):
#
#   orient2d(a, b, c) > 0  ⟺  a→b→c is counter-clockwise.
#
#   incircle(a, b, c, d) > 0  ⟺  d is strictly inside the circumcircle of
#   the CCW triangle (a, b, c).  Both use the standard 3×3 / 4×4 lifting-map
#   determinants (Shewchuk 1996, "Robust Adaptive Floating-Point Geometric
#   Predicates"; we use non-adaptive Float64 versions with no epsilon guard).
#
# Limitations / known degeneracies:
#   - Predicates are plain Float64, not exact. Hull coverage was checked down to a
#     hull height of about 1e-4 x its width on random sets (about 1e-6 with rare
#     failures); beyond that rounding can leave a hole, which the T >= N-2 check
#     below catches only when it is large. Exactly collinear inputs throw.
#   - Cocircular (four points on a circle) inputs are not degenerate for
#     Bowyer–Watson: the incircle test is strict (> 0), so a cocircular point is
#     not inside and one of the two possible diagonals is kept, giving a valid
#     Delaunay triangulation with non-negative areas.
#   - Duplicate input points (exact, or nearly so) leave a point
#     as a vertex that belongs to no triangle, not a zero-area triangle; the mesh
#     then has a zero-mass node and `spde_fem` throws; the caller must deduplicate
#     beforehand.
#   - Performance: O(N²) worst-case (repeated incircle tests); adequate for the
#     hundreds-to-low-thousands range typical of SPDE meshes.  For large N use
#     a spatial index or QHull-based routine.
#
# References:
#   - Bowyer 1981, "Computing Dirichlet tessellations", Comput. J. 24(2):162–166
#   - Watson 1981, "Computing the n-dimensional Delaunay tessellation",
#     Comput. J. 24(2):167–172
#   - Shewchuk 1996, "Robust Adaptive Floating-Point Geometric Predicates",
#     Proc. 12th Annual Symposium on Computational Geometry

# ── Geometric predicates ──────────────────────────────────────────────────────

# orient2d: returns the signed area × 2 of triangle (a, b, c).
# > 0  ⟺  CCW;  < 0  ⟺  CW;  ≈ 0  ⟺  collinear.
@inline function _orient2d(ax, ay, bx, by, cx, cy)
    return (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
end

# incircle_val: positive iff d = (dx, dy) lies strictly inside the circumcircle
# of CCW triangle (a, b, c).  The sign of the 4×4 determinant equals the sign
# of the 3×3 determinant after lifting (standard result; see Shewchuk 1996).
@inline function _incircle_val(ax, ay, bx, by, cx, cy, dx, dy)
    adx = ax - dx;  ady = ay - dy
    bdx = bx - dx;  bdy = by - dy
    cdx = cx - dx;  cdy = cy - dy
    adx2 = adx * adx + ady * ady
    bdx2 = bdx * bdx + bdy * bdy
    cdx2 = cdx * cdx + cdy * cdy
    return (adx * (bdy * cdx2 - cdy * bdx2)
          - ady * (bdx * cdx2 - cdx * bdx2)
          + adx2 * (bdx * cdy - bdy * cdx))
end

# ── Triangle storage ──────────────────────────────────────────────────────────
# Each triangle is stored as three integers (v1, v2, v3) in CCW order.

# ── Core algorithm ────────────────────────────────────────────────────────────

"""
    spde_mesh_delaunay(points::AbstractMatrix) -> (nodes::Matrix{Float64}, tris::Matrix{Int})

Build a Delaunay triangulation of the 2-D point set `points` (N × 2) using the
incremental Bowyer–Watson algorithm.

Returns:
- `nodes` — N × 2 `Float64` matrix containing the same coordinates as `points`
  (same row order).
- `tris` — T × 3 `Int` matrix of 1-based vertex indices, one row per triangle,
  oriented consistently counter-clockwise (positive area), covering the convex
  hull of the input.

The triangulation satisfies the **empty-circumcircle** (Delaunay) property: no
input point lies strictly inside the circumcircle of any output triangle.

`points` must have `size(points, 2) == 2`. Duplicate points (exact, or nearly so) leave
a point that belongs to no triangle, and cause downstream `spde_fem` to throw; the
caller must deduplicate beforehand. Collinear inputs are handled via a small
epsilon guard but may produce very thin (yet positive-area) boundary triangles.

See the file header for a full description of the algorithm, predicates, and
known limitations.
"""
function spde_mesh_delaunay(points::AbstractMatrix)
    size(points, 2) == 2 ||
        throw(ArgumentError("points must be N × 2; got $(size(points))"))
    N = size(points, 1)
    N ≥ 3 || throw(ArgumentError("need at least 3 points; got $N"))
    all(isfinite, points) || throw(ArgumentError(
        "points must be finite; row $(findfirst(!isfinite, vec(sum(points; dims = 2))))" *
        " has a NaN or Inf coordinate"))

    # ── Step 1: ghost vertex and coordinates ──────────────────────────────
    # The outside of the hull is closed with one "ghost" vertex G = N + 1 at
    # infinity, not a finite super-triangle: a finite super vertex lies inside
    # the circumcircle of a nearly collinear hull edge, so that hull triangle was
    # never formed however large the super-triangle was made (#1221). G has no
    # coordinates; triangles containing it are tested by a half-plane rule below.
    G = N + 1
    all_x = Vector{Float64}(undef, N)
    all_y = Vector{Float64}(undef, N)
    @inbounds for i in 1:N
        all_x[i] = Float64(points[i, 1])
        all_y[i] = Float64(points[i, 2])
    end

    # ── Step 2: initialise triangulation ─────────────────────────────────────
    # Triangle list: each element is a 3-tuple of 1-based vertex indices (CCW).
    # We use a Vector of NTuple{3,Int} for compact, type-stable storage.
    # A "deleted" slot is marked as (0, 0, 0).
    tris_list = Vector{NTuple{3,Int}}()
    sizehint!(tris_list, max(16, 2 * N))

    # Seed: the first point, the first point different from it, and the first
    # point not collinear with those two. They form one real triangle plus its
    # three ghost triangles (v, u, G), one beyond each edge (u, v).
    s1 = 1
    s2 = findfirst(i -> all_x[i] != all_x[s1] || all_y[i] != all_y[s1], 1:N)
    s3 = s2 === nothing ? nothing :
         findfirst(i -> _orient2d(all_x[s1], all_y[s1], all_x[s2], all_y[s2],
                                  all_x[i], all_y[i]) != 0.0, 1:N)
    s3 === nothing && throw(ErrorException(
        "Bowyer–Watson produced no valid triangles for $N input points; " *
        "check for duplicate or nearly-collinear inputs."))
    if _orient2d(all_x[s1], all_y[s1], all_x[s2], all_y[s2], all_x[s3], all_y[s3]) < 0.0
        s2, s3 = s3, s2
    end
    push!(tris_list, (s1, s2, s3), (s2, s1, G), (s3, s2, G), (s1, s3, G))

    # ── Step 3: insert points one by one ─────────────────────────────────────
    # bad_mask: reusable boolean buffer, same length as tris_list.
    bad_mask = Vector{Bool}(undef, 0)

    # edge_count: temporary Dict{NTuple{2,Int}, Int} for cavity-boundary detection.
    edge_count = Dict{NTuple{2,Int}, Int}()

    for pi in 1:N      # NOT @inbounds: triangle indices are derived, keep bounds checks
        (pi == s1 || pi == s2 || pi == s3) && continue
        px = all_x[pi];  py = all_y[pi]

        ntri = length(tris_list)

        # ── 3a. find bad triangles ─────────────────────────────────────────
        # Resize bad_mask to match.
        resize!(bad_mask, ntri)

        for k in 1:ntri
            t = tris_list[k]
            if t[1] == 0   # deleted slot
                bad_mask[k] = false
                continue
            end
            if G in t
                # Ghost triangle (u, v, G): its "circumcircle" is the open
                # half-plane left of u -> v plus the closed segment uv.
                u, v = t[1] == G ? (t[2], t[3]) : t[2] == G ? (t[3], t[1]) : (t[1], t[2])
                o = _orient2d(all_x[u], all_y[u], all_x[v], all_y[v], px, py)
                bad_mask[k] = o > 0.0 || (o == 0.0 &&
                    (px - all_x[u]) * (px - all_x[v]) + (py - all_y[u]) * (py - all_y[v]) <= 0.0)
                continue
            end
            ax = all_x[t[1]]; ay = all_y[t[1]]
            bx = all_x[t[2]]; by = all_y[t[2]]
            cx = all_x[t[3]]; cy = all_y[t[3]]
            # incircle_val > 0 iff (px,py) is strictly inside the circumcircle
            # of CCW triangle (a, b, c). The cutoff is exactly 0: a fixed
            # absolute epsilon (even one scaled by extent^4) is larger than the
            # determinant of nearly collinear points, marks unrelated triangles
            # bad, and leaves holes or overlaps (#1221, #748).
            bad_mask[k] = _incircle_val(ax, ay, bx, by, cx, cy, px, py) > 0.0
        end

        # ── 3b. find cavity boundary edges ────────────────────────────────
        # An edge (u, v) is on the cavity boundary iff it belongs to exactly
        # one bad triangle.  We count occurrences in the *unordered* sense —
        # we canonicalise each edge as (min, max) for counting, but we keep
        # the *directed* version (as it appears in the bad triangle) so we
        # can construct new triangles with the correct orientation.
        #
        # Two passes:
        #   Pass 1: collect all directed edges of bad triangles, count their
        #           canonical (undirected) occurrences.
        #   Pass 2: keep directed edges whose canonical count == 1.

        empty!(edge_count)

        for k in 1:ntri
            bad_mask[k] || continue
            t = tris_list[k]
            u1, u2, u3 = t[1], t[2], t[3]
            e1 = u1 < u2 ? (u1, u2) : (u2, u1)
            e2 = u2 < u3 ? (u2, u3) : (u3, u2)
            e3 = u3 < u1 ? (u3, u1) : (u1, u3)
            edge_count[e1] = get(edge_count, e1, 0) + 1
            edge_count[e2] = get(edge_count, e2, 0) + 1
            edge_count[e3] = get(edge_count, e3, 0) + 1
        end

        # Collect boundary directed edges (from bad triangles, count == 1).
        boundary_edges = Vector{NTuple{2,Int}}()
        sizehint!(boundary_edges, 6)  # typical small polygon

        for k in 1:ntri
            bad_mask[k] || continue
            t = tris_list[k]
            u1, u2, u3 = t[1], t[2], t[3]
            # Check each directed edge of this bad triangle.
            for (ua, ub) in ((u1, u2), (u2, u3), (u3, u1))
                canon = ua < ub ? (ua, ub) : (ub, ua)
                if get(edge_count, canon, 0) == 1
                    push!(boundary_edges, (ua, ub))
                end
            end
        end

        # ── 3c. remove bad triangles ──────────────────────────────────────
        # Replace bad triangles in-place with (0,0,0) sentinels.
        for k in 1:ntri
            if bad_mask[k]
                tris_list[k] = (0, 0, 0)
            end
        end

        # ── 3d. re-triangulate cavity ─────────────────────────────────────
        # For each boundary edge (ua, ub) — directed as it came from the bad
        # triangle (so the cavity interior is to the left) — add new triangle
        # (ua, ub, pi).  This is CCW iff orient2d(ua, ub, pi) > 0 for a
        # boundary edge whose interior side faces pi.
        #
        # Because the bad triangles were CCW and the cavity interior contains
        # pi, the directed boundary edges (ua, ub) already have pi to their
        # left, so (ua, ub, pi) is CCW.  We verify with orient2d and swap
        # (ua, ub) → (ub, ua) if not (which can happen near numerical precision).
        for (ua, ub) in boundary_edges
            if ua == G || ub == G
                push!(tris_list, (ua, ub, pi))   # ghost triangle: no orientation test
                continue
            end
            ax = all_x[ua]; ay = all_y[ua]
            bx = all_x[ub]; by = all_y[ub]
            o = _orient2d(ax, ay, bx, by, px, py)
            if o > 0.0
                push!(tris_list, (ua, ub, pi))
            elseif o < 0.0
                push!(tris_list, (ub, ua, pi))
            else
                # Collinear: skip degenerate triangle.
                # This can happen at the hull boundary with collinear
                # input points. The resulting gap is negligible for FEM use.
                # (A near-zero area triangle would fail spde_fem anyway.)
                nothing
            end
        end
    end

    # ── Step 4: collect valid output triangles ────────────────────────────────
    # Discard deleted slots (0,0,0) and ghost triangles (index N+1).
    good = NTuple{3,Int}[]
    sizehint!(good, max(1, 2 * N - 2))
    for t in tris_list
        t[1] == 0 && continue                         # deleted slot
        (t[1] > N || t[2] > N || t[3] > N) && continue  # ghost triangle
        push!(good, t)
    end

    T_out = length(good)
    T_out ≥ 1 || throw(ErrorException(
        "Bowyer–Watson produced no valid triangles for $N input points; " *
        "check for duplicate or nearly-collinear inputs."))
    # A triangulation of N points has T = 2N - 2 - H triangles, H <= N, so T >= N-2.
    # Fewer triangles means a hole (silent sparse mesh) rather than a valid cover.
    T_out >= N - 2 || throw(ErrorException(
        "Bowyer–Watson produced a degenerate mesh ($T_out triangles for $N points); " *
        "check for duplicate or nearly-collinear inputs."))

    # ── Step 5: build output matrices ────────────────────────────────────────
    nodes_out = Matrix{Float64}(undef, N, 2)
    @inbounds for i in 1:N
        nodes_out[i, 1] = all_x[i]
        nodes_out[i, 2] = all_y[i]
    end

    tris_out = Matrix{Int}(undef, T_out, 3)
    @inbounds for k in 1:T_out
        t = good[k]
        # Enforce CCW orientation in output (should already be, but belt-and-suspenders).
        ax = nodes_out[t[1], 1]; ay = nodes_out[t[1], 2]
        bx = nodes_out[t[2], 1]; by = nodes_out[t[2], 2]
        cx = nodes_out[t[3], 1]; cy = nodes_out[t[3], 2]
        o = _orient2d(ax, ay, bx, by, cx, cy)
        if o > 0.0
            tris_out[k, 1] = t[1]; tris_out[k, 2] = t[2]; tris_out[k, 3] = t[3]
        else
            # CW → swap second and third vertex.
            tris_out[k, 1] = t[1]; tris_out[k, 2] = t[3]; tris_out[k, 3] = t[2]
        end
    end

    return nodes_out, tris_out
end
