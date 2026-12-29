# refs #1649 — scorecard row miss_make_mesh (make_mesh / get_crs / add_utm_columns).
# Twin conventions: gllvmTMB R/crs.R and R/mesh.R (WGS84 UTM EPSG 326##/327##,
# km default, predominant zone/hemisphere, barycentric A row sums of 1).
# Mesh vertex counts may differ from fmesher; CRS/UTM quantities are pinned.
# Comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).

using Test
using GLLVModels
using LinearAlgebra
using SparseArrays
using Random
using TOML
using Distributions: Poisson

const _FIX = joinpath(@__DIR__, "..", "parity", "fixtures", "scorecard_miss_make_mesh.toml")

_parity_close(a::Real, b::Real) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _ll(lon, lat)
    return (; longitude = Float64.(lon), latitude = Float64.(lat))
end

function _utm_zone(lon::Real)
    z = Int(floor((float(lon) + 180) / 6) + 1)
    return z == 61 ? 60 : z
end

function _expected_epsg(lon::Real, lat::Real)
    z = _utm_zone(lon)
    return lat >= 0 ? 32600 + z : 32700 + z
end

function _assert_mesh_contract(mesh::GllvmTMBMesh, nobs::Integer)
    @test mesh isa GllvmTMBMesh
    @test size(mesh.loc_xy) == (nobs, 2)
    @test length(mesh.xy_cols) == 2
    @test size(mesh.nodes, 2) == 2
    @test size(mesh.tris, 2) == 3
    @test mesh.n == size(mesh.nodes, 1)
    @test mesh.n >= 4
    @test size(mesh.A_st) == (nobs, mesh.n)
    @test length(mesh.Cdiag) == mesh.n
    @test size(mesh.G) == (mesh.n, mesh.n)
    @test all(isfinite, mesh.loc_xy)
    @test all(isfinite, mesh.nodes)
    @test all(1 .<= mesh.tris .<= mesh.n)
    rowsums = vec(sum(mesh.A_st; dims = 2))
    @test all(rs -> _parity_close(rs, 1.0), rowsums)
    @test all(mesh.Cdiag .> 0)
    @test mesh.G ≈ mesh.G'
    @test maximum(abs, vec(sum(mesh.G; dims = 2))) < 1e-8
    evals_G = eigvals(Symmetric(Matrix(mesh.G)))
    @test minimum(evals_G) >= -1e-8
    K = Symmetric(Matrix(mesh.G) + Diagonal(mesh.Cdiag))
    @test minimum(eigvals(K)) > 0
    return nothing
end

@testset "miss_make_mesh get_crs EPSG zones and hemispheres" begin
    cases = [
        ("lon_minus_180", -180.0, 0.0),
        ("edmonton", -113.5, 53.5),
        ("greenwich_london", -0.1276, 51.5074),
        ("lon_zero", 0.0, 51.5),
        ("tokyo", 139.7, 35.7),
        ("sydney", 151.2, -33.9),
        ("lon_plus_180", 180.0, 0.0),
        ("lon_plus_180_south", 180.0, -41.2865),
        ("antimeridian_west", -179.999, 10.0),
        ("antimeridian_east", 179.999, 10.0),
        ("equator_north_rule", 12.0, 0.0),
        ("just_south_of_equator", 12.0, -1e-10),
        ("quito", -78.4678, -0.1807),
        ("zone_boundary_west", -174.0, 5.0),
        ("zone_boundary_just_west", -174.0000001, 5.0),
    ]
    for (name, lon, lat) in cases
        epsg = get_crs(_ll([lon], [lat]))
        @test epsg isa AbstractFloat
        @test Int(epsg) == _expected_epsg(lon, lat)
        @test 32601 <= Int(epsg) <= 32660 || 32701 <= Int(epsg) <= 32760
        if lat >= 0
            @test 32600 < Int(epsg) < 32700
        else
            @test Int(epsg) > 32700
        end
        @test name isa String
    end

    # Existing gllvmTMB oracle: two BC coastal points, zone 9N.
    isfile(_FIX) || @test_skip "oracle fixture missing"
    ox = TOML.parsefile(_FIX)
    ll = _ll(ox["add_utm_columns"]["longitude"], ox["add_utm_columns"]["latitude"])
    @test _parity_close(get_crs(ll), Float64(ox["get_crs"]["epsg"]))
    @test Int(get_crs(ll)) == 32609

    # Default column names, custom names, integer coordinates, row tables.
    @test Int(get_crs((; longitude = [-130.0, -131.4], latitude = [52.1, 53.4]))) == 32609
    @test Int(get_crs((; lon = [-113.5], lat = [53.5]), ("lon", "lat"))) == 32612
    @test Int(get_crs((; longitude = [-130, -131], latitude = [52, 53]))) == 32609
    rows = [(longitude = -130.0, latitude = 52.1), (longitude = -131.4, latitude = 53.4)]
    @test Int(get_crs(rows)) == 32609

    # Predominant zone / hemisphere, matching gllvmTMB table-majority rule.
    mixed_zone = _ll([-130.0, -131.0, 151.2], [52.1, 53.0, -33.9])
    @test Int(get_crs(mixed_zone)) == 32609
    mixed_south = _ll([151.2, 151.3, -113.5], [-33.9, -34.0, 53.5])
    @test Int(get_crs(mixed_south)) == 32756
    tie_hemi = _ll([10.0, 10.1], [5.0, -5.0])
    # Equal north/south counts: gllvmTMB table order keeps FALSE first, so south.
    @test Int(get_crs(tie_hemi)) == 32732
end

@testset "miss_make_mesh get_crs invalid coordinates" begin
    @test_throws ArgumentError get_crs(_ll([0.0], [90.1]))
    @test_throws ArgumentError get_crs(_ll([0.0], [-90.1]))
    @test_throws ArgumentError get_crs(_ll([180.1], [0.0]))
    @test_throws ArgumentError get_crs(_ll([-180.1], [0.0]))
    @test_throws ArgumentError get_crs(_ll([NaN], [0.0]))
    @test_throws ArgumentError get_crs(_ll([0.0], [NaN]))
    @test_throws ArgumentError get_crs(_ll([Inf], [0.0]))
    @test_throws ArgumentError get_crs(_ll([0.0], [-Inf]))
    @test_throws ArgumentError get_crs(_ll([0.0], [0.0]), ("longitude", "longitude"))
    @test_throws ArgumentError get_crs(_ll([0.0], [0.0]), ("lon", "lat"))
    @test_throws ArgumentError get_crs((; longitude = Float64[], latitude = Float64[]))
    @test_throws ArgumentError get_crs([0.0 0.0])
    @test_throws ArgumentError get_crs((; longitude = [missing], latitude = [0.0]))
    # Boundary values themselves are valid.
    @test Int(get_crs(_ll([-180.0], [90.0]))) == 32601
    @test Int(get_crs(_ll([180.0], [-90.0]))) == 32760
end

@testset "miss_make_mesh add_utm_columns projection" begin
    isfile(_FIX) || @test_skip "oracle fixture missing"
    ox = TOML.parsefile(_FIX)
    ll = _ll(ox["add_utm_columns"]["longitude"], ox["add_utm_columns"]["latitude"])
    utm = add_utm_columns(ll; units = :km)
    @test hasproperty(utm, :X) && hasproperty(utm, :Y)
    @test hasproperty(utm, :longitude) && hasproperty(utm, :latitude)
    @test utm.longitude == ll.longitude
    @test utm.latitude == ll.latitude
    for i in 1:2
        @test _parity_close(utm.X[i], Float64(ox["add_utm_columns"]["X"][i]))
        @test _parity_close(utm.Y[i], Float64(ox["add_utm_columns"]["Y"][i]))
    end

    utm_m = add_utm_columns(ll; units = :m)
    for i in 1:2
        @test _parity_close(utm_m.X[i], 1000 * utm.X[i])
        @test _parity_close(utm_m.Y[i], 1000 * utm.Y[i])
        @test _parity_close(utm_m.X[i], 1000 * Float64(ox["add_utm_columns"]["X"][i]))
        @test _parity_close(utm_m.Y[i], 1000 * Float64(ox["add_utm_columns"]["Y"][i]))
    end

    named = add_utm_columns(ll; utm_names = ("Easting", "Northing"), utm_crs = 32609, units = :km)
    @test hasproperty(named, :Easting) && hasproperty(named, :Northing)
    @test !hasproperty(named, :X)
    @test _parity_close(named.Easting[1], utm.X[1])
    @test _parity_close(named.Northing[1], utm.Y[1])

    # Central meridian: false easting 500 km. Equator: northing 0 in the north.
    cm = add_utm_columns(_ll([-111.0], [53.5]); units = :km)
    @test Int(get_crs(_ll([-111.0], [53.5]))) == 32612
    @test _parity_close(cm.X[1], 500.0)
    eq = add_utm_columns(_ll([-111.0], [0.0]); units = :m)
    @test abs(eq.X[1] - 500_000.0) < 1e-6
    @test abs(eq.Y[1]) < 1e-6

    # Southern hemisphere false northing is 10_000 km.
    @test Int(get_crs(_ll([153.0], [-0.1]))) == 32756
    south_eq = add_utm_columns(_ll([153.0], [0.0]); units = :m, utm_crs = 32756)
    @test abs(south_eq.X[1] - 500_000.0) < 1e-6
    @test abs(south_eq.Y[1] - 10_000_000.0) < 1e-4
    south = add_utm_columns(_ll([151.2093], [-33.8688]); units = :m)
    @test Int(get_crs(_ll([151.2093], [-33.8688]))) == 32756
    @test south.Y[1] > 1_000_000.0
    @test south.Y[1] < 10_000_000.0
    @test 100_000.0 < south.X[1] < 900_000.0

    # Benchmark cities: UTM easting/northing stay inside the zone envelope.
    cities = [
        ("Edmonton", -113.4938, 53.5461, 32612),
        ("Tokyo", 139.6917, 35.6895, 32654),
        ("Sydney", 151.2093, -33.8688, 32756),
        ("London", -0.1276, 51.5074, 32630),
        ("Quito", -78.4678, -0.1807, 32717),
    ]
    for (name, lon, lat, epsg) in cities
        dat = _ll([lon], [lat])
        @test Int(get_crs(dat)) == epsg
        u = add_utm_columns(dat; units = :m)
        @test 100_000.0 < u.X[1] < 900_000.0
        if lat >= 0
            @test 0.0 <= u.Y[1] < 10_000_000.0
        else
            @test 0.0 < u.Y[1] <= 10_000_000.0
        end
        uk = add_utm_columns(dat; units = :km)
        @test _parity_close(uk.X[1], u.X[1] / 1000)
        @test _parity_close(uk.Y[1], u.Y[1] / 1000)
        @test name isa String
    end

    # Explicit utm_crs overrides the inferred zone; custom ll_names work.
    forced = add_utm_columns(_ll([-113.5], [53.5]); utm_crs = 32611, units = :km)
    auto = add_utm_columns(_ll([-113.5], [53.5]); units = :km)
    @test !(_parity_close(forced.X[1], auto.X[1]))
    renamed = add_utm_columns((; lon = [-130.0], lat = [52.1]), ("lon", "lat"); units = :km)
    @test hasproperty(renamed, :X)
end

@testset "miss_make_mesh add_utm_columns validation" begin
    ll = _ll([-130.0], [52.1])
    @test_throws ArgumentError add_utm_columns(ll; units = :miles)
    @test_throws ArgumentError add_utm_columns(ll; ll_crs = 4269)
    @test_throws ArgumentError add_utm_columns(ll; utm_names = ("X", "X"))
    @test_throws ArgumentError add_utm_columns(ll; utm_names = ("X",))
    @test_throws ArgumentError add_utm_columns((; longitude = [-130.0], latitude = [52.1], X = [1.0]))
    @test_throws ArgumentError add_utm_columns(_ll([0.0], [91.0]))
    @test_throws ArgumentError add_utm_columns(_ll([NaN], [0.0]))
    @test_throws ArgumentError add_utm_columns([0.0 0.0])
end

@testset "miss_make_mesh construction and GllvmTMBMesh contract" begin
    isfile(_FIX) || @test_skip "oracle fixture missing"
    ox = TOML.parsefile(_FIX)
    ds = (;
        site = fill("s1", length(ox["spatial_cutoff"]["loc_x"])),
        x = Float64.(ox["spatial_cutoff"]["loc_x"]),
        y = Float64.(ox["spatial_cutoff"]["loc_y"]),
    )
    mesh = make_mesh(ds, ox["spatial_cutoff"]["xy_cols"]; type = :cutoff, cutoff = 0.25)
    _assert_mesh_contract(mesh, size(ds.x, 1))
    @test mesh.xy_cols == ["x", "y"]
    @test mesh.loc_xy == hcat(ds.x, ds.y)
    @test mesh.loc_centers === nothing
    # Documented lattice vs fmesher count: Julia 36, R 35.
    @test mesh.n == 36
    rowsums = vec(sum(mesh.A_st; dims = 2))
    for (j, rs) in enumerate(Float64.(ox["spatial_cutoff"]["A_row_sums"]))
        @test _parity_close(rowsums[j], rs)
    end

    xs = Float64[]; ys = Float64[]
    for i in 1:6, j in 1:6
        push!(xs, (i - 1) / 5)
        push!(ys, (j - 1) / 5)
    end
    cloud = (; X = xs, Y = ys)
    mk = make_mesh(cloud, ("X", "Y"); type = :kmeans, n_knots = 5, seed = 42)
    _assert_mesh_contract(mk, length(xs))
    @test mk.loc_centers isa Matrix{Float64}
    @test size(mk.loc_centers) == (5, 2)
    mk2 = make_mesh(cloud, ("X", "Y"); type = :kmeans, n_knots = 5, seed = 42)
    @test mk2.loc_centers == mk.loc_centers
    @test mk2.nodes == mk.nodes

    ms = make_mesh(cloud, ("X", "Y"); type = :cutoff_search, n_knots = 40)
    _assert_mesh_contract(ms, length(xs))
    @test abs(ms.n - 40) <= 20

    nodes, tris = spde_mesh_grid(hcat(xs, ys); nx = 6, ny = 6)
    mp = make_mesh(cloud, ["X", "Y"]; mesh = (nodes, tris))
    _assert_mesh_contract(mp, length(xs))
    @test mp.nodes == nodes
    @test mp.tris == tris
    @test mp.n == size(nodes, 1)

    labels = string.("point ", eachindex(xs))
    labelled = make_mesh((; cloud..., response = labels), ["X", "Y"];
                         mesh = (nodes, tris), id_col = "response")
    @test labelled.id_col == "response"
    @test labelled.row_labels == labels
    @test labelled.A_st == mp.A_st
    @test mp.row_labels === nothing
    repeated = (; cloud..., response = fill("same", length(xs)))
    @test_throws ArgumentError make_mesh(repeated, ["X", "Y"]; mesh = (nodes, tris), id_col = "response")

    rows = [(X = xs[i], Y = ys[i]) for i in eachindex(xs)]
    mr = make_mesh(rows, ("X", "Y"); cutoff = 0.25)
    _assert_mesh_contract(mr, length(xs))
end

@testset "miss_make_mesh validation and lattice cap" begin
    ds = (; x = [0.0, 1.0, 0.0, 1.0], y = [0.0, 0.0, 1.0, 1.0])
    @test_throws ArgumentError make_mesh(ds, ["x", "y"])
    @test_throws ArgumentError make_mesh(ds, ["x", "y"]; cutoff = -0.1)
    @test_throws ArgumentError make_mesh(ds, ["x", "y"]; cutoff = 0.0)
    @test_throws ArgumentError make_mesh(ds, ["x"]; cutoff = 0.25)
    @test_throws ArgumentError make_mesh(ds, ["x", "z"]; cutoff = 0.25)
    @test_throws ArgumentError make_mesh(ds, ["x", "y"]; type = :kmeans)
    @test_throws ArgumentError make_mesh(ds, ["x", "y"]; type = :cutoff_search)
    @test_throws ArgumentError make_mesh(ds, ["x", "y"]; type = :delaunay, cutoff = 0.25)
    @test_throws ArgumentError make_mesh(ds, ["x", "y"]; cutoff = 0.25, id_col = "site")
    @test_throws ArgumentError make_mesh((; x = [0.0, NaN], y = [0.0, 1.0]), ["x", "y"]; cutoff = 0.25)
    @test_throws ArgumentError make_mesh([0.0 1.0; 1.0 0.0], ["x", "y"]; cutoff = 0.25)
    nodes, tris = spde_mesh_grid(hcat(ds.x, ds.y); nx = 4, ny = 4)
    @test_throws ArgumentError make_mesh(ds, ["x", "y"]; mesh = (nodes, tris), cutoff = 0.25)

    # Tiny cutoff used to allocate an unbounded lattice (OutOfMemoryError).
    err = try
        make_mesh(ds, ["x", "y"]; cutoff = 1e-6)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("too small", sprint(showerror, err))

    # cutoff_search must return a mesh on ordinary unit-square coordinates.
    xs = Float64[]; ys = Float64[]
    for i in 1:5, j in 1:5
        push!(xs, (i - 1) / 4)
        push!(ys, (j - 1) / 4)
    end
    ms = make_mesh((; x = xs, y = ys), ["x", "y"]; type = :cutoff_search, n_knots = 36)
    _assert_mesh_contract(ms, length(xs))
    @test ms.n <= 1_000_000
end

@testset "miss_make_mesh end-to-end SPDE fit compatibility" begin
    rng = MersenneTwister(20261219)
    xs = 0.1 .+ 0.8 .* rand(rng, 16)
    ys = 0.1 .+ 0.8 .* rand(rng, 16)
    mesh = make_mesh((; x = xs, y = ys), ["x", "y"]; cutoff = 0.25)
    _assert_mesh_contract(mesh, 16)

    y = randn(rng, 16)
    fitg = fit_spde_gaussian(y, mesh.nodes, mesh.tris, mesh.loc_xy; iterations = 40)
    @test fitg isa SPDEGaussianFit
    @test isfinite(fitg.loglik)
    @test fitg.κ > 0
    @test fitg.τ > 0
    @test fitg.σ2 > 0

    Y = rand(rng, 0:5, 3, 16)
    fitp = fit_spde_latent_gllvm(Y, mesh.nodes, mesh.tris, mesh.loc_xy;
                                 family = Poisson(), K = 1, iterations = 20)
    @test fitp isa SPDELatentFit
    @test isfinite(fitp.loglik)
    @test fitp.κ > 0
    @test fitp.τ > 0
end

@testset "miss_make_mesh method ambiguities" begin
    # detect_ambiguities accepts modules; restrict the report to the touched names.
    amb = Test.detect_ambiguities(GLLVModels; recursive = false)
    touched = Set(["get_crs", "add_utm_columns", "make_mesh", "GllvmTMBMesh",
                   "_cutoff_lattice_dims", "_grid_mesh_for_cutoff", "_wrap_mesh"])
    hits = filter(amb) do pair
        names = String[]
        for m in pair
            push!(names, String(nameof(m)))
        end
        return any(n -> n in touched, names)
    end
    @test isempty(hits)
    @test isempty(amb)
end
