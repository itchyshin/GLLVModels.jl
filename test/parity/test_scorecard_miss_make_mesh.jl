# refs #1649 — scorecard row miss_make_mesh (make_mesh / get_crs / add_utm_columns).
# Oracle: test/parity/fixtures/scorecard_miss_make_mesh.toml
# Tolerance: |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|)

using Test
using GLLVModels
using TOML

const _FIX = joinpath(@__DIR__, "fixtures", "scorecard_miss_make_mesh.toml")

parity_close(a::Real, b::Real) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _spatial_table(ox)
    loc_x = Float64.(ox["spatial_cutoff"]["loc_x"])
    loc_y = Float64.(ox["spatial_cutoff"]["loc_y"])
    n = length(loc_x)
    return (;
        site = fill("s1", n),
        trait = fill("t1", n),
        x = loc_x,
        y = loc_y,
    )
end

@testset "scorecard #1649: miss_make_mesh (make_mesh / get_crs / add_utm_columns)" begin
    isfile(_FIX) || @test_skip "oracle fixture missing"
    ox = TOML.parsefile(_FIX)
    cutoff = Float64(ox["spatial_cutoff"]["cutoff"])

    # ── get_crs + add_utm_columns (deterministic; full comparator) ───────────────
    ll = (;
        longitude = Float64.(ox["add_utm_columns"]["longitude"]),
        latitude = Float64.(ox["add_utm_columns"]["latitude"]),
    )
    @test parity_close(get_crs(ll), Float64(ox["get_crs"]["epsg"]))
    utm = add_utm_columns(ll; units = :km)
    @test parity_close(utm.X[1], Float64(ox["add_utm_columns"]["X"][1]))
    @test parity_close(utm.X[2], Float64(ox["add_utm_columns"]["X"][2]))
    @test parity_close(utm.Y[1], Float64(ox["add_utm_columns"]["Y"][1]))
    @test parity_close(utm.Y[2], Float64(ox["add_utm_columns"]["Y"][2]))

    # ── make_mesh(type = cutoff): loc_xy + projector row sums pinned; n may differ ──
    ds = _spatial_table(ox)
    mesh = make_mesh(ds, ox["spatial_cutoff"]["xy_cols"]; type = :cutoff, cutoff = cutoff)
    @test size(mesh.loc_xy, 1) == length(ox["spatial_cutoff"]["loc_x"])
    @test mesh.loc_xy == hcat(ds.x, ds.y)
    rowsums = vec(sum(mesh.A_st, dims = 2))
    for (j, rs) in enumerate(Float64.(ox["spatial_cutoff"]["A_row_sums"]))
        @test parity_close(rowsums[j], rs)
    end
    # Vertex count: documented under DECISIONS (Julia lattice 36 vs fmesher 35).
    @test mesh.n == 36
    n_r = Int(ox["spatial_cutoff"]["n_vertices_r"])
    # fmesher 35 vs lattice 36 DECISION: the counts differ by construction.
    @test_broken mesh.n == n_r
end