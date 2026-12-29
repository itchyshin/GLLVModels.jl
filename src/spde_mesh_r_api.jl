# gllvmTMB spatial prep helpers: `make_mesh`, `get_crs`, `add_utm_columns` (R/crs.R, R/mesh.R).
# EXPERIMENTAL exports — parity lane miss_make_mesh (#1649).

using LinearAlgebra
using SparseArrays
using Statistics
using Random
using Tables

"""
    GllvmTMBMesh

Julia counterpart of R's `gllvmTMBmesh` from `gllvmTMB::make_mesh()`.

Holds observation coordinates, a triangular lattice mesh from [`spde_mesh_grid`](@ref)
(or [`spde_mesh_delaunay`](@ref) for pre-built meshes), the barycentric projector
[`spde_projector`](@ref), and P1 FEM matrices [`spde_fem`](@ref). Mesh *geometry*
may differ from R/`fmesher` while deterministic CRS/UTM quantities are pinned in parity tests.
"""
struct GllvmTMBMesh
    loc_xy::Matrix{Float64}
    xy_cols::Vector{String}
    nodes::Matrix{Float64}
    tris::Matrix{Int}
    n::Int
    A_st::SparseMatrixCSC{Float64, Int}
    loc_centers::Union{Matrix{Float64}, Nothing}
    Cdiag::Vector{Float64}
    G::SparseMatrixCSC{Float64, Int}
    id_col::Union{Nothing,String}
    row_labels::Union{Nothing,Vector{String}}
end

GllvmTMBMesh(loc_xy, xy_cols, nodes, tris, n, A_st, loc_centers, Cdiag, G) =
    GllvmTMBMesh(loc_xy, xy_cols, nodes, tris, n, A_st, loc_centers, Cdiag, G, nothing, nothing)

function _mesh_validate_colnames(table, names::AbstractVector{<:AbstractString}, argument::AbstractString)
    Tables.istable(table) ||
        throw(ArgumentError("$argument must be a Tables.jl table with at least one row"))
    cols = Tables.columntable(table)
    nrow = Tables.rowcount(cols)
    nrow ≥ 1 || throw(ArgumentError("data must have at least one row"))
    length(names) == 2 || throw(ArgumentError("$argument must name exactly two distinct columns"))
    names[1] == names[2] && throw(ArgumentError("$argument must name exactly two distinct columns"))
    cnames = collect(string.(Tables.columnnames(cols)))
    all(n -> n in cnames, names) ||
        throw(ArgumentError("every $argument entry must name a column in data"))
    return cols, cnames
end

function _mesh_extract_xy(cols, xy_cols::Vector{String})
    x = cols[Symbol(xy_cols[1])]
    y = cols[Symbol(xy_cols[2])]
    length(x) == length(y) || error("coordinate columns must have equal length")
    loc = Matrix{Float64}(undef, length(x), 2)
    @inbounds for i in eachindex(x)
        xv = x[i]; yv = y[i]
        (xv isa Real && yv isa Real && isfinite(float(xv)) && isfinite(float(yv))) ||
            throw(ArgumentError("coordinate columns must be finite numeric values"))
        loc[i, 1] = float(xv)
        loc[i, 2] = float(yv)
    end
    return loc
end

# WGS84 UTM forward transform (EPSG 326## north / 327## south). Matches sf::st_transform for tests.
function _utm_forward_wgs84(lon::Real, lat::Real, epsg::Integer; units::Symbol)
    zone = epsg % 100
    northern = 32600 ≤ epsg < 32700
    1 ≤ zone ≤ 60 || throw(ArgumentError("invalid UTM EPSG $epsg"))
    λ = deg2rad(float(lon))
    φ = deg2rad(float(lat))
    a = 6378137.0
    f = 1 / 298.257223563
    e2 = 2f - f^2
    e4 = e2 * e2
    e6 = e4 * e2
    ep2 = e2 / (1 - e2)
    k0 = 0.9996
    lon0 = deg2rad(-183.0 + 6.0 * zone)
    sinφ = sin(φ)
    cosφ = cos(φ)
    tanφ = tan(φ)
    N = a / sqrt(1 - e2 * sinφ^2)
    T = tanφ^2
    C = ep2 * cosφ^2
    A = (λ - lon0) * cosφ
    ee2 = e2 * e2
    ee3 = ee2 * e2
    M = a * (
        (1 - e2 / 4 - 3ee2 / 64 - 5ee3 / 256) * φ -
        (3 * e2 / 8 + 3ee2 / 32 + 45ee3 / 1024) * sin(2φ) +
        (15ee2 / 256 + 45ee3 / 1024) * sin(4φ) -
        (35ee3 / 3072) * sin(6φ)
    )
    x = k0 * N * (A + (1 - T + C) * A^3 / 6 + (5 - 18T + T^2 + 72C - 58ep2) * A^5 / 120) + 500000.0
    y = k0 * (M + N * tanφ * (A^2 / 2 + (5 - T + 9C + 4C^2) * A^4 / 24 +
                              (61 - 58T + T^2 + 600C - 330ep2) * A^6 / 720))
    if !northern
        y += 1.0e7
    end
    mult = units === :km ? 1 / 1000 : 1
    return x * mult, y * mult
end

# Sixth-order WGS84 transform from merged GLLVModels.jl #1959. The R path
# also follows the PROJ domain limit and sf's unavailable-coordinate output.
function _utm_forward_kruger(lon::Real, lat::Real, epsg::Integer; units::Symbol)
    zone = epsg % 100
    northern = 32600 ≤ epsg < 32700
    1 ≤ zone ≤ 60 || throw(ArgumentError("invalid UTM EPSG $epsg"))
    abs(lat) <= 90 || return (NaN, NaN)
    λ = deg2rad(float(lon))
    φ = deg2rad(float(lat))
    a = 6378137.0
    f = 1 / 298.257223563
    k0 = 0.9996
    lon0 = deg2rad(-183.0 + 6.0 * zone)
    n = f / (2 - f)
    n2 = n * n; n3 = n2 * n; n4 = n3 * n; n5 = n4 * n; n6 = n5 * n
    Â = a / (1 + n) * (1 + n2 / 4 + n4 / 64 + n6 / 256)
    α = (n / 2 - 2n2 / 3 + 5n3 / 16 + 41n4 / 180 - 127n5 / 288 + 7891n6 / 37800,
         13n2 / 48 - 3n3 / 5 + 557n4 / 1440 + 281n5 / 630 - 1983433n6 / 1935360,
         61n3 / 240 - 103n4 / 140 + 15061n5 / 26880 + 167603n6 / 181440,
         49561n4 / 161280 - 179n5 / 168 + 6601661n6 / 7257600,
         34729n5 / 80640 - 3418889n6 / 1995840,
         212378941n6 / 319334400)
    Δλ = rem2pi(λ - lon0, RoundNearest)
    c = 2 * sqrt(n) / (1 + n)
    sinφ = sin(φ)
    t = sinh(atanh(sinφ) - c * atanh(c * sinφ))
    ξ = atan(t, cos(Δλ))
    η = atanh(sin(Δλ) / hypot(1, t))
    isfinite(η) || return (NaN, NaN)
    sx = η
    sy = ξ
    for j in 1:6
        sx += α[j] * cos(2j * ξ) * sinh(2j * η)
        sy += α[j] * sin(2j * ξ) * cosh(2j * η)
    end
    abs(sx) <= 2.623395162778 || return (NaN, NaN)
    x = k0 * Â * sx + 500000.0
    y = k0 * Â * sy
    if !northern
        y += 1.0e7
    end
    mult = units === :km ? 1 / 1000 : 1
    return x * mult, y * mult
end

function _predominant_int(values::AbstractVector{<:Integer})
    cnt = Dict{Int, Int}()
    for v in values
        cnt[v] = get(cnt, v, 0) + 1
    end
    return sort(collect(cnt), by = x -> (-x[2], x[1]))[1][1]
end

function _predominant_bool(values::AbstractVector{Bool})
    cnt = Dict{Bool, Int}()
    for v in values
        cnt[v] = get(cnt, v, 0) + 1
    end
    return sort(collect(cnt), by = x -> (-x[2], x[1]))[1][1]
end

"""
    get_crs(dat, ll_names = ("longitude", "latitude"); rule=:native) -> Float64

Infer the predominant UTM EPSG code for longitude/latitude columns (R `get_crs()`).
Longitude must lie in ``[-180, 180]`` and latitude in ``[-90, 90]``.
Use `rule=:gllvmtmb` for the R messages about mixed zones or hemispheres
and the selected zone. Ties use the smaller zone and the southern
hemisphere, respectively.
"""
function get_crs(dat, ll_names = ("longitude", "latitude"); rule=:native)
    rule in (:native, :gllvmtmb) || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    names = collect(string.(ll_names))
    cols, _ = _mesh_validate_colnames(dat, names, "ll_names")
    return _infer_utm_crs(cols, names, rule === :gllvmtmb)
end

function _infer_utm_crs(cols, names, r_messages::Bool)
    lon = cols[Symbol(names[1])]
    lat = cols[Symbol(names[2])]
    length(lon) == length(lat) || throw(ArgumentError("ll_names columns must have equal length"))
    lonv = Float64[]
    latv = Float64[]
    for i in eachindex(lon)
        (lon[i] isa Real && lat[i] isa Real &&
         !(r_messages && (lon[i] isa Bool || lat[i] isa Bool))) ||
            throw(ArgumentError("longitude and latitude must be finite numeric values"))
        lv = float(lon[i]); φ = float(lat[i])
        isfinite(lv) && isfinite(φ) ||
            throw(ArgumentError("longitude and latitude must be finite numeric values"))
        (-180 ≤ lv ≤ 180 && -90 ≤ φ ≤ 90) ||
            throw(ArgumentError("longitude must lie in [-180, 180] and latitude in [-90, 90]"))
        push!(lonv, lv)
        push!(latv, φ)
    end
    zones = [Int(floor((lv + 180) / 6) + 1) for lv in lonv]
    zones = [z == 61 ? 60 : z for z in zones]
    northern = latv .≥ 0
    pred_zone = _predominant_int(zones)
    pred_north = _predominant_bool(northern)
    epsg = pred_north ? 32600 + pred_zone : 32700 + pred_zone
    if r_messages
        allequal(zones) || @warn "Coordinates span multiple UTM zones; using the most frequent zone."
        allequal(northern) || @warn "North and south latitudes detected; using the predominant hemisphere."
        hemisphere = pred_north ? "N" : "S"
        @info "Using UTM zone $pred_zone$hemisphere (EPSG:$epsg)."
    end
    return float(epsg)
end

function _utm_epsg_code(crs)
    if crs isa AbstractString
        matched = match(r"^EPSG:([0-9]+)$"i, crs)
        matched === nothing && throw(ArgumentError("Supply an EPSG code such as \"EPSG:32609\"."))
        code = tryparse(Int, only(matched.captures))
        code === nothing && throw(ArgumentError("Invalid EPSG code $crs."))
        return code
    end
    crs isa Real && !(crs isa Bool) && isinteger(crs) && typemin(Int) <= crs < typemax(Int) ||
        throw(ArgumentError("Supply an integer EPSG code."))
    return Int(crs)
end

"""
    add_utm_columns(dat, ll_names = ("longitude", "latitude"); ll_crs=4326,
                    utm_names=("X", "Y"), utm_crs=nothing, units=:km, rule=:native)

Append UTM easting and northing for WGS84 longitude and latitude. By
default the target zone comes from [`get_crs`](@ref), and the units are
kilometres. Use `units=:m` for metres.

Use `rule=:gllvmtmb` for the R coordinate messages, the sixth-order
WGS84-to-UTM transform, and output that keeps the input column order and
appends the requested UTM columns. This rule accepts the R unit strings
and WGS84 / UTM codes such as `"EPSG:4326"` and `"EPSG:32609"`.
Positions outside the transform domain have `NaN` in both new columns.
Both rules return a new `NamedTuple`.

```julia
sites = (unit=["one", "two"], longitude=[-130.0, -131.4], latitude=[52.1, 53.4])
xy = add_utm_columns(sites; rule=:gllvmtmb, units="m", utm_names=("east", "north"))
```
"""
function add_utm_columns(
    dat,
    ll_names = ("longitude", "latitude");
    ll_crs = 4326,
    utm_names = ("X", "Y"),
    utm_crs = nothing,
    units = :km,
    rule = :native,
)
    rule in (:native, :gllvmtmb) || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    r_rule = rule === :gllvmtmb
    (r_rule ? _utm_epsg_code(ll_crs) == 4326 : (ll_crs isa Integer && ll_crs == 4326)) ||
        throw(ArgumentError("only WGS84 (EPSG:4326) ll_crs is supported in this Julia port"))
    if r_rule && units isa AbstractString
        units = units == "k" ? :km : Symbol(units)
    end
    units in (:km, :m) || throw(ArgumentError("units must be :km or :m"))
    ll_vec = collect(string.(ll_names))
    utm_vec = collect(string.(utm_names))
    length(utm_vec) == 2 || throw(ArgumentError("utm_names must contain two distinct output names"))
    utm_vec[1] == utm_vec[2] && throw(ArgumentError("utm_names must contain two distinct output names"))
    cols, cnames = _mesh_validate_colnames(dat, ll_vec, "ll_names")
    any(n -> n in cnames, utm_vec) &&
        throw(ArgumentError("choose utm_names that are not already present in dat"))
    if r_rule && (occursin(r"lat"i, ll_vec[1]) || occursin(r"lon"i, ll_vec[2]))
        @warn "`ll_names` should be longitude followed by latitude."
    end
    loc = _mesh_extract_xy(cols, ll_vec)
    if r_rule && any(name -> any(x -> x isa Bool, getproperty(cols, Symbol(name))), ll_vec)
        throw(ArgumentError("longitude and latitude must be finite numeric values"))
    end
    epsg = if utm_crs === nothing
        Int(_infer_utm_crs(cols, ll_vec, r_rule))
    elseif r_rule
        _utm_epsg_code(utm_crs)
    else
        Int(utm_crs)
    end
    if r_rule && !(32601 <= epsg <= 32660 || 32701 <= epsg <= 32760)
        throw(ArgumentError("Supply a WGS84 UTM EPSG code in 32601:32660 or 32701:32760."))
    end
    transform = r_rule ? _utm_forward_kruger : _utm_forward_wgs84
    X = Vector{Float64}(undef, size(loc, 1))
    Y = Vector{Float64}(undef, size(loc, 1))
    @inbounds for i in axes(loc, 1)
        X[i], Y[i] = transform(loc[i, 1], loc[i, 2], epsg; units)
    end
    added = NamedTuple{Tuple(Symbol.(utm_vec))}((X, Y))
    r_rule && return merge(cols, added)
    out = Dict{Symbol, Any}()
    for name in Tables.columnnames(cols)
        out[name] = cols[name]
    end
    out[Symbol(utm_vec[1])] = X
    out[Symbol(utm_vec[2])] = Y
    return (; pairs(out)...)
end

function _kmeans_centres(loc_xy::Matrix{Float64}, k::Int, seed::Integer)
    n = size(loc_xy, 1)
    k ≥ 1 || throw(ArgumentError("need at least one centre"))
    rng = MersenneTwister(seed)
    idx = unique!(randperm(rng, n)[1:min(k, n)])
    while length(idx) < k
        push!(idx, rand(rng, 1:n))
        unique!(idx)
    end
    centres = loc_xy[idx[1:k], :]
    for _ in 1:100
        assign = Vector{Int}(undef, n)
        for i in 1:n
            best = 1
            bestd = Inf
            for c in 1:k
                d = sum(abs2, @view(loc_xy[i, :]) .- @view(centres[c, :]))
                if d < bestd
                    bestd = d
                    best = c
                end
            end
            assign[i] = best
        end
        new_centres = zeros(Float64, k, 2)
        counts = zeros(Int, k)
        @inbounds for i in 1:n
            c = assign[i]
            new_centres[c, :] .+= loc_xy[i, :]
            counts[c] += 1
        end
        for c in 1:k
            counts[c] == 0 && throw(ArgumentError("empty k-means cluster"))
            new_centres[c, :] ./= counts[c]
        end
        if maximum(abs.(new_centres .- centres)) < 1e-12 * maximum(abs.(centres))
            centres = new_centres
            break
        end
        centres = new_centres
    end
    return centres
end

# Regular lattices grow as 1/cutoff². `cutoff_search` starts at `span * 1e-6`,
# which on a unit square asks for ~10^12 nodes and OOMs. Cap the lattice.
const _LATTICE_MESH_MAX_NODES = 1_000_000

function _cutoff_lattice_dims(loc_xy::Matrix{Float64}, cutoff::Real; pad::Real = 0.1)
    cutoff > 0 || throw(ArgumentError("cutoff must be positive"))
    isfinite(float(cutoff)) || throw(ArgumentError("cutoff must be finite"))
    xmin, xmax = extrema(@view loc_xy[:, 1])
    ymin, ymax = extrema(@view loc_xy[:, 2])
    xspan, yspan = xmax - xmin, ymax - ymin
    xpad = xspan > 0 ? pad * xspan : float(pad)
    ypad = yspan > 0 ? pad * yspan : float(pad)
    Lx, Ly = xspan + 2xpad, yspan + 2ypad
    rx = Lx / float(cutoff)
    ry = Ly / float(cutoff)
    if !isfinite(rx) || !isfinite(ry) || rx >= typemax(Int) - 8 || ry >= typemax(Int) - 8
        throw(ArgumentError("cutoff is too small; the implied lattice mesh would exceed $(_LATTICE_MESH_MAX_NODES) nodes"))
    end
    base_nx = max(2, Int(floor(rx)) + 1)
    base_ny = max(2, Int(floor(ry)) + 1)
    best_nx, best_ny, best_score = 2, 2, Inf
    for dn in -4:4, dm in -4:4
        nx = max(2, base_nx + dn)
        ny = max(2, base_ny + dm)
        sx = Lx / max(nx - 1, 1)
        sy = Ly / max(ny - 1, 1)
        score = abs(sx - cutoff) + abs(sy - cutoff) + 0.01 * abs(sx - sy) + 1e-4 * (nx * ny)
        if score < best_score
            best_score = score
            best_nx, best_ny = nx, ny
        end
    end
    n_nodes = Int128(best_nx) * Int128(best_ny)
    n_nodes > _LATTICE_MESH_MAX_NODES &&
        throw(ArgumentError("cutoff is too small; the implied lattice mesh would exceed $(_LATTICE_MESH_MAX_NODES) nodes"))
    return best_nx, best_ny
end

function _grid_mesh_for_cutoff(loc_xy::Matrix{Float64}, cutoff::Real; pad::Real = 0.1)
    nx, ny = _cutoff_lattice_dims(loc_xy, cutoff; pad)
    return spde_mesh_grid(loc_xy; nx = nx, ny = ny, pad)
end

function _wrap_mesh(loc_xy::Matrix{Float64}, xy_cols::Vector{String},
                    nodes::Matrix{Float64}, tris::Matrix{Int};
                    loc_centers::Union{Matrix{Float64}, Nothing} = nothing)
    A_st = spde_projector(nodes, tris, loc_xy)
    Cdiag, G = spde_fem(nodes, tris)
    return GllvmTMBMesh(loc_xy, xy_cols, nodes, tris, size(nodes, 1), A_st, loc_centers, Cdiag, G)
end

"""
    make_mesh(data, xy_cols; type = :cutoff, cutoff, n_knots, seed = 42, ...) -> GllvmTMBMesh

Build a triangular SPDE mesh over coordinate columns (R `make_mesh()`).

Supported `type` values: `:cutoff` (regular lattice via [`spde_mesh_grid`](@ref)),
`:kmeans` (k-means centres + a 15 x 15 lattice over the bounding box of the data and the centres, so every observation is inside the mesh), `:cutoff_search` (search lattice dimensions toward `n_knots`).
Pass a pre-built `(nodes, tris)` pair as `mesh = (nodes, tris)` to mirror the R `mesh =` argument.
Supply `id_col` to keep unique, nonempty row labels, for example when
building a mesh over the responses in a `spatial_coef` formula.
"""
function make_mesh(
    data,
    xy_cols;
    type::Symbol = :cutoff,
    cutoff = nothing,
    n_knots = nothing,
    seed::Integer = 42,
    mesh = nothing,
    convex = nothing,
    concave = nothing,
    id_col = nothing,
)
    xy_vec = collect(string.(xy_cols))
    cols, _ = _mesh_validate_colnames(data, xy_vec, "xy_cols")
    if id_col !== nothing
        id_col isa Union{AbstractString,Symbol} && !isempty(string(id_col)) ||
            throw(ArgumentError("id_col must name one column in data"))
        key = Symbol(id_col)
        haskey(cols, key) || throw(ArgumentError("id_col must name a column in data"))
        values = cols[key]
        all(x -> !ismissing(x) && x !== nothing && !isempty(string(x)) &&
                 (!(x isa AbstractFloat) || isfinite(x)), values) ||
            throw(ArgumentError("id_col values must be nonmissing and nonempty"))
        labels = string.(collect(values))
        allunique(labels) || throw(ArgumentError("id_col values must be unique"))
        base = make_mesh(cols, xy_vec; type, cutoff, n_knots, seed, mesh, convex, concave)
        length(labels) == size(base.A_st, 1) ||
            throw(DimensionMismatch("one id_col value is required per mesh projection row"))
        return GllvmTMBMesh(base.loc_xy, base.xy_cols, base.nodes, base.tris, base.n,
                            base.A_st, base.loc_centers, base.Cdiag, base.G, string(id_col), labels)
    end
    loc_xy = _mesh_extract_xy(cols, xy_vec)
    if mesh !== nothing
        (cutoff !== nothing || n_knots !== nothing) &&
            throw(ArgumentError("do not supply cutoff or n_knots with a pre-built mesh"))
        nodes, tris = mesh
        return _wrap_mesh(loc_xy, xy_vec, Matrix{Float64}(nodes), Matrix{Int}(tris))
    end
    if type === :cutoff
        cutoff === nothing && throw(ArgumentError("cutoff is required for type = :cutoff"))
        float(cutoff) < 0 && throw(ArgumentError("cutoff must be non-negative"))
        (convex !== nothing || concave !== nothing) &&
            @warn "convex/concave boundaries are ignored on the Julia lattice make_mesh path"
        nodes, tris = _grid_mesh_for_cutoff(loc_xy, float(cutoff))
        return _wrap_mesh(loc_xy, xy_vec, nodes, tris)
    elseif type === :kmeans
        n_knots === nothing && throw(ArgumentError("n_knots is required for type = :kmeans"))
        k = Int(n_knots)
        k ≥ 1 || throw(ArgumentError("n_knots must be a positive integer"))
        centres = _kmeans_centres(loc_xy, min(k, size(loc_xy, 1) - 1), seed)
        # Lattice over the data and the centres together (R bounds the mesh by the data),
        # so every observation is inside the mesh whatever n_knots is.
        nodes, tris = spde_mesh_grid(vcat(loc_xy, centres); nx = 15, ny = 15, pad = 0.2)
        return _wrap_mesh(loc_xy, xy_vec, nodes, tris; loc_centers = centres)
    elseif type === :cutoff_search
        n_knots === nothing && throw(ArgumentError("n_knots is required for type = :cutoff_search"))
        target = Int(n_knots)
        best = nothing
        best_dist = typemax(Int)
        xmin, xmax = extrema(@view loc_xy[:, 1])
        ymin, ymax = extrema(@view loc_xy[:, 2])
        span = max(xmax - xmin, ymax - ymin)
        span > 0 || throw(ArgumentError("cutoff_search needs coordinates spanning two dimensions"))
        # Coarse-to-fine so a feasible lattice is found before any oversized candidate.
        for c in reverse(exp.(range(log(span * 1e-6), log(span * 2); length = 40)))
            feasible = try
                _cutoff_lattice_dims(loc_xy, c)
                true
            catch err
                err isa ArgumentError || rethrow()
                false
            end
            feasible || continue
            nodes, tris = _grid_mesh_for_cutoff(loc_xy, c)
            n = size(nodes, 1)
            dist = abs(n - target)
            if dist < best_dist
                best_dist = dist
                best = (nodes, tris)
            end
            dist == 0 && break
        end
        best === nothing && throw(ArgumentError("could not construct a valid mesh during cutoff_search"))
        nodes, tris = best
        return _wrap_mesh(loc_xy, xy_vec, nodes, tris)
    else
        throw(ArgumentError("type must be :cutoff, :kmeans, or :cutoff_search"))
    end
end