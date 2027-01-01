# REML with one estimated number in the relatedness matrix (internal): spatial range, AR1
# correlation, OU rate. The dense side builds C(ρ) and V from their definitions: it assembles the
# finite element matrices itself and shares no code with src/.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> test/auto/test_gaussian_reml_profile.jl
using Test, GLLVModels, LinearAlgebra, SparseArrays
using StableRNGs, ForwardDiff
import Optim

isdefined(@__MODULE__, :REMLGeneralDense) ||
    include(joinpath(@__DIR__, "..", "gaussian_reml_dense.jl"))

const _RPR = GLLVModels
const _RPD = REMLGeneralDense

# ---- dense C(ρ) ---------------------------------------------------------------------------

# Linear elements: each basis function of a triangle is a + b x + c y, solved for from its corners.
function _rp_fem(nodes, tris, locs)
    n = size(nodes, 1)
    mass, stiff, A = zeros(n), zeros(n, n), zeros(size(locs, 1), n)
    for tri in eachrow(tris)
        T = hcat(ones(3), nodes[tri, :])
        area = abs(det(T)) / 2
        coef = inv(T)                                       # column i: basis function i
        mass[tri] .+= area / 3
        stiff[tri, tri] .+= area .* (coef[2:3, :]' * coef[2:3, :])
        for i in axes(locs, 1)
            w = coef' * [1; locs[i, :]]
            all(>=(-1e-9), w) && iszero(A[i, :]) && (A[i, tri] = w)
        end
    end
    return mass, stiff, A
end
function _rp_matern(nodes, tris, locs; α = 2)
    mass, stiff, A = _rp_fem(nodes, tris, locs)
    return function (ρ)
        K = exp(2ρ) * Diagonal(mass) + stiff
        Q = α == 1 ? K : K * Diagonal(1 ./ mass) * K
        C = A * (Q \ A')
        return (C + C') / 2
    end
end
_rp_series(f, series, time) = ρ -> [series[i] == series[j] ? f(ρ, abs(time[i] - time[j])) : zero(ρ)
    for i in eachindex(series), j in eachindex(series)]
_rp_ar1(series, time) = _rp_series((ρ, g) -> g == 0 ? one(ρ) : tanh(ρ)^Int(g), series, time)
_rp_ou(series, time) = _rp_series((ρ, g) -> exp(-exp(ρ) * g), series, time)

# ---- cases --------------------------------------------------------------------------------

# A data set: the profile object `P`, and the dense design `at(ρ)` of the same model.
function _rp_case(y, X, terms, on, relation, C; resid = ones(Int, length(y)),
        known = zeros(length(y)), shape = nothing)
    P = _RPR._REMLProfile(y, X, [_RPR._REMLTerm(t.name, t.level, t.W; t.K, t.shape) for t in terms],
        on, relation; resid, known, shape)
    at(ρ) = (A = C(ρ); _RPD.design(y, X, [k in on ? merge(t, (; C = A)) : t for (k, t) in
        enumerate(terms)]; resid, known))
    return (; P, at, n = _RPD.npar(at(relation.generic)))
end

# p traits at n levels; `noise` the residual SD; L the loadings, ψ the SDs per trait.
function _rp_data(rng, C, L, ψ, noise)
    n, p = size(C, 1), size(L, 1)
    R = cholesky(Symmetric(C ./ (tr(C) / n) + 1e-10I)).L
    return (R * randn(rng, n, size(L, 2)) * L')' .+ ψ .* (R * randn(rng, n, p))' .+
           noise .* randn(rng, p, n)
end
# `make(level, W)` gives the terms for the cells that are kept.
function _rp_cells(Y, make, on, relation, C; drop = Int[], kw...)
    p, n = size(Y)
    cells = setdiff(1:(p * n), drop)
    trait, level = _RPD.layout(p, n)
    W = _RPD.traitW(trait[cells], p)
    return _rp_case(vec(Y)[cells], Matrix(W'), make(level[cells], W), on, relation, C;
        shape = isempty(drop) ? (p, n) : nothing, kw...)
end

function _rp_space(; n = 30, p = 1, seed = 1, κ = 5.0, α = 2, noise = 0.5, drop = Int[], unit = 1.0,
        make, L = fill(0.8, p, 1), ψ = 0.4, Y = nothing, nx = 7, on = nothing)
    rng = StableRNG(seed)
    locs = unit .* rand(rng, n, 2)
    nodes, tris = spde_mesh_grid(locs; nx, ny = nx)
    C = _rp_matern(nodes, tris, locs; α)
    Y = Y === nothing ? _rp_data(rng, C(log(κ / unit)), L, ψ, noise) : Y(locs)
    t = make([1], ones(p, 1))
    return _rp_cells(Y, make, on === nothing ? eachindex(t) : on,
        _RPR._reml_spde_relation(nodes, tris, locs; α), C; drop)
end
function _rp_time(structure, time, ns; p = 2, seed = 1, ρ = 0.7, noise = 0.5, drop = Int[], make,
        L = fill(0.8, p, 1), ψ = 0.5, Y = nothing, on = nothing, kw...)
    rng = StableRNG(seed)
    series, t = repeat(1:ns; inner = length(time)), repeat(time, ns)
    C = (structure === :ar1 ? _rp_ar1 : _rp_ou)(series, t)
    Y = Y === nothing ? _rp_data(rng, C(ρ), L, ψ, noise) : Y(rng, series, t)
    k = make([1], ones(p, 1))
    return _rp_cells(Y, make, on === nothing ? eachindex(k) : on,
        _RPR._reml_series_relation(structure, series, t), C; drop, kw...)
end

_rp_one(level, W) = [_RPD.term("field", level, W; shape = :common)]
_rp_diag(level, W) = [_RPD.term("field", level, W; shape = :diag)]
_rp_dep(level, W) = [_RPD.term("field", level, W)]
_rp_latent1(level, W) = [_RPD.term("loadings", level, W; K = 1)]
_rp_latent(level, W) = [_RPD.term("loadings", level, W; K = 1), _RPD.term("unique", level, W; shape = :diag)]

const _RP_GAPS = [1, 2, 4, 5, 8]
const _RP_CASES = Dict(
    "space, 1 trait" => () -> _rp_space(; make = _rp_one),
    "space, α = 1" => () -> _rp_space(; make = _rp_one, α = 1, seed = 2, n = 40, noise = 0.3),
    "space, a variance per trait" => () -> _rp_space(; p = 2, n = 25, seed = 5, make = _rp_diag),
    "space, two terms share the range" => () -> _rp_space(; p = 3, n = 30, seed = 2, make = _rp_latent, noise = 0.3),
    "space, missing cells" => () -> _rp_space(; p = 2, n = 25, seed = 5, make = _rp_diag, drop = [3, 8, 9, 20, 41]),
    "AR1" => () -> _rp_time(:ar1, 1:6, 8; make = _rp_dep, seed = 2),
    "AR1, φ < 0, gaps, missing" => () -> _rp_time(:ar1, _RP_GAPS, 10; make = _rp_diag, ρ = -0.9, drop = [2, 7, 30], seed = 2),
    "AR1 and a series intercept" => () -> _rp_time(:ar1, 1:8, 8; p = 1, on = 1:1, seed = 5,
        make = (l, W) -> [_rp_one(l, W); _RPD.term("series", (l .- 1) .÷ 8 .+ 1, W; shape = :common)]),
    "AR1, two terms share φ" => () -> _rp_time(:ar1, 1:6, 9; p = 3, make = _rp_latent, seed = 2, noise = 0.4),
    "OU" => () -> _rp_time(:ou, [0.0, 0.4, 1.0, 2.3, 2.5, 4.0], 8; make = _rp_dep, ρ = -0.4, seed = 2),
)

# ---- dense value, optimum and standard errors ---------------------------------------------

# θ of the package, for C over its scale, as θ for C itself.
function _rp_natural(P, θ, scale)
    θ = copy(θ)
    for (k, c) in zip(P.on, scale)
        θ[_RPR._reml_ranges(P.terms)[k]] ./= sqrt(c)
    end
    return θ
end
_rp_dense(x, K) = _RPD.value(x[1:(end - 1)], K.at(x[end]))

function _rp_best(K, rng; starts = 6)
    R = K.P.relation
    f(x) = R.lower <= x[end] <= R.upper && all(v -> abs(v) < 1e4, x) ? try
        v = _rp_dense(x, K)
        isfinite(v) ? v : oftype(v, Inf)
    catch e
        e isa PosDefException || rethrow()
        oftype(sum(x), Inf)
    end : oftype(sum(x), Inf)
    best = (Inf, zeros(0))
    for j in 1:starts
        ρ = R.generic + (j == 1 ? 0.0 : 1.5 * (rand(rng) - 0.5))
        θ = _RPD.generic(rng, K.at(R.generic))
        θ[1:(end - 1)] ./= sqrt(_RPR._reml_profile_terms(K.P, ρ)[2][1])
        x = [θ; ρ]
        # Each loading in units of its start, as their sizes differ by orders of magnitude.
        u = [abs.(θ[1:(end - 1)]); 1.0; 1.0]
        for _ in 1:3
            o = Optim.optimize(z -> f(u .* z), x ./ u, Optim.NelderMead(),
                Optim.Options(iterations = 3000, g_tol = 1e-12))
            x = u .* Optim.minimizer(o)
        end
        f(x) < best[1] && (best = (f(x), x))
    end
    return best
end

# Covariance of (θ, ρ) from the joint Hessian, and of S (each term, then σ) by the delta method.
function _rp_errors(K, x)
    Σ = inv(ForwardDiff.hessian(z -> _rp_dense(z, K), x))
    D = K.at(x[end])
    sd(f) = (J = ForwardDiff.jacobian(f, x); sqrt.(diag(J * Σ * J')))
    S = [sd(z -> vec(_RPD.term_S(z[1:(end - 1)], D)[k])) for k in eachindex(D.terms)]
    return (; S, σ = only(sd(z -> [exp(z[end - 1])])), ρ = sqrt(Σ[end, end]), Σ)
end
_rp_beta(θ, D) = (V = _RPD.covariance(θ, D); A = D.X' * (Symmetric(V) \ D.X);
    (A \ (D.X' * (Symmetric(V) \ D.y)), inv(A)))

_rp_rel(a, b) = norm(a - b) / norm(b)

@testset "REML with an estimated range, AR1 correlation or OU rate" begin
    fits = Dict(name => (K = f(); (; K, r = _RPR._reml_profile(K.P; spread = 2))) for (name, f) in _RP_CASES)

    @testset "value: $name" for name in sort!(collect(keys(fits)))
        (; K) = fits[name]
        (; P) = K
        R = P.relation
        rng = StableRNG(11)
        for ρ in (R.generic, [R.generic + 3 * (rand(rng) - 0.5) for _ in 1:3]...)
            θ = _RPD.generic(rng, K.at(ρ))
            M, scale = _RPR._reml_profile_model(P, ρ)
            want = _rp_dense([_rp_natural(P, θ, scale); ρ], K)
            @test _RPR._reml_value(θ, M) ≈ want atol = 1e-8 * max(1, abs(want))
            # Complete data are rotated; the value is that of the model as given.
            P.shape === nothing && continue
            # Rotated unless a term without C(ρ) has other eigenvectors.
            @test length(P.on) < length(P.terms) ||
                  all(t -> t.C === nothing && t.factor === nothing, M.terms)
            plain = _RPR._REMLModel(P.y, P.X, _RPR._reml_profile_terms(P, ρ)[1])
            @test _RPR._reml_value(θ, plain) ≈ want atol = 1e-8 * max(1, abs(want))
        end
    end

    @testset "optimum: $name" for name in sort!(collect(keys(fits)))
        (; K, r) = fits[name]
        @test r.converged
        @test r.status in (:interior, :edge)
        x = [_rp_natural(K.P, r.theta, r.scale); r.rho]
        @test _rp_dense(x, K) ≈ r.value atol = 1e-7
        f, _ = _rp_best(K, StableRNG(5))
        @test r.value <= f + 1e-6
        # Most cases are ordinary maxima, which the next set needs.
        r.status === :interior || continue
        @test norm(ForwardDiff.gradient(z -> _rp_dense(z, K), x) .*
                   sqrt.(diag(_rp_errors(K, x).Σ))) < 1e-3
    end

    @testset "standard errors: $name" for name in sort!(collect(keys(fits)))
        (; K, r) = fits[name]
        r.status === :interior || continue
        (; P) = K
        x = [_rp_natural(P, r.theta, r.scale); r.rho]
        want = _rp_errors(K, x)
        se = _RPR._reml_profile_se(r, P)
        @test se.ρ ≈ want.ρ rtol = 1e-4
        @test only(se.σ) ≈ want.σ rtol = 1e-4
        for (k, t) in enumerate(P.terms)
            got = k in P.on ? se.natural[findfirst(==(k), P.on)] : se.S[k]
            on = .!isnan.(got)
            @test on == (t.shape === :lower ? trues(size(on)) : Matrix(I, size(on)...))
            @test _rp_rel(got[on], reshape(want.S[k], size(on))[on]) < 1e-4
        end
        # The mean: b is the change of the dense estimate along the dense profile over ρ.
        H = ForwardDiff.hessian(z -> _rp_dense(z, K), x)
        d = -(H[1:(end - 1), 1:(end - 1)] \ H[1:(end - 1), end])
        h = 1e-3
        up, down = (_rp_beta(x[1:(end - 1)] .+ e .* d, K.at(x[end] + e))[1] for e in (h, -h))
        b = (up - down) ./ 2h
        @test _rp_rel(se.cov_β, _rp_beta(x[1:(end - 1)], K.at(x[end]))[2] + want.ρ^2 * b * b') < 1e-4
    end
    @test count(f -> f.r.status === :interior, collect(values(fits))) >= 9

    @testset "standard errors of a total" begin
        (; K, r) = fits["AR1, two terms share φ"]
        @test r.status === :interior
        x = [_rp_natural(K.P, r.theta, r.scale); r.rho]
        Σ = _rp_errors(K, x).Σ
        J = ForwardDiff.jacobian(z -> vec(sum(_RPD.term_S(z[1:(end - 1)], K.at(r.rho)))), x)
        got = _RPR._reml_profile_total_se(r, K.P, 1:2)
        @test _rp_rel(vec(got), sqrt.(diag(J * Σ * J'))) < 1e-4
    end

    @testset "AI-REML and L-BFGS: $name" for name in ("space, a variance per trait", "space, missing cells",
            "AR1", "OU")
        (; K, r) = fits[name]
        b = _RPR._reml_profile(K.P; spread = 2, algorithm = :lbfgs)
        @test (b.algorithm, r.algorithm) == (:lbfgs, :ai_reml)
        @test b.status === r.status
        @test b.value ≈ r.value atol = 1e-6
        @test b.rho ≈ r.rho atol = 1e-3
    end

    @testset "units" begin
        for name in ("space, a variance per trait", "AR1")
            (; K, r) = fits[name]
            P = K.P
            b = _RPR._reml_profile(_RPR._REMLProfile(1e4 .* P.y, P.X, P.terms, P.on, P.relation; P.shape);
                spread = 2)
            @test b.status === r.status
            @test b.rho ≈ r.rho atol = 1e-4
            @test b.value ≈ r.value + (length(P.y) - size(P.X, 2)) * log(1e4) atol = 1e-5
            @test b.theta[end] ≈ r.theta[end] + log(1e4) atol = 1e-4
            s, t = _RPR._reml_profile_se(b, P), _RPR._reml_profile_se(r, P)
            @test s.ρ ≈ t.ρ rtol = 1e-3
            @test s.β ≈ 1e4 .* t.β rtol = 1e-3
        end
        # Coordinates in other units: κ and S change, the likelihood does not.
        r = fits["space, 1 trait"].r
        for unit in (1e-3, 1e4)
            K = _rp_space(; make = _rp_one, unit)
            b = _RPR._reml_profile(K.P; spread = 2)
            @test b.value ≈ r.value atol = 1e-6
            @test b.rho ≈ r.rho - log(unit) atol = 1e-4
            @test _RPR._reml_profile_se(b, K.P).ρ ≈ _RPR._reml_profile_se(r, fits["space, 1 trait"].K.P).ρ rtol = 1e-3
        end
        (; K, r) = fits["OU"]
        time = [0.0, 0.4, 1.0, 2.3, 2.5, 4.0]
        R = _RPR._reml_series_relation(:ou, repeat(1:8; inner = 6), repeat(365 .* time, 8))
        b = _RPR._reml_profile(_RPR._REMLProfile(K.P.y, K.P.X, K.P.terms, K.P.on, R; K.P.shape); spread = 2)
        @test b.value ≈ r.value atol = 1e-6
        @test b.rho ≈ r.rho - log(365) atol = 1e-4
    end

    @testset "the builders" begin
        series, time = [2, 1, 2, 1, 1, 3], [5, 9, 2, 1, 4, 7]           # any order
        for (s, f) in ((:ar1, _rp_ar1), (:ou, _rp_ou)), ρ in (-1.3, 0.0, 0.8)
            F = _RPR._reml_series_relation(s, series, time).build(ρ)
            @test F * F' ≈ f(series, time)(ρ) atol = 1e-14
        end
        R = _RPR._reml_series_relation(:ar1, [1, 1, 1, 2, 2], [1, 3, 7, 2, 6])
        @test 0 < tanh(R.lower) < 0.01                       # φ and −φ are one model
        @test_throws ArgumentError _RPR._reml_series_relation(:ar1, [1, 1], [1, 1])
        @test_throws ArgumentError _RPR._reml_series_relation(:ar1, [1, 1], [1, 2.5])
        @test_throws ArgumentError _RPR._reml_series_relation(:ou, [1, 2], [1, 2])
        # Only occasions with data count: the gaps 1 and 1 become 2, so φ ≥ 0.
        R = _RPR._reml_series_relation(:ar1, [1, 1, 1, 2, 2], [1, 2, 3, 2, 6]; seen = [1, 3, 4, 5])
        F = R.build(0.7)
        keep = [1, 3, 4, 5]
        @test R.lower > 0 && (F * F')[keep, keep] ≈ _rp_ar1([1, 1, 2, 2], [1, 3, 2, 6])(0.7)
        rng = StableRNG(1)
        locs = rand(rng, 12, 2)
        nodes, tris = spde_mesh_grid(locs; nx = 5, ny = 6)
        for α in (1, 2), ρ in (0.0, 2.0)
            C = _RPR._reml_spde_relation(nodes, tris, locs; α).build(ρ)
            @test C ≈ _rp_matern(nodes, tris, locs; α)(ρ) rtol = 1e-10
        end
    end

    @testset "edges" begin
        board(locs) = [isodd(i) ? 1.0 : -1.0 for i in axes(locs, 1)]
        # Neighbours in time disagree and φ ≥ 0 (even gaps): no field at any φ.
        flip(rng, series, t) = [(isodd(Int(u ÷ 2)) ? 1.0 : -1.0) * (k == 1 ? 1 : 3) + 0.1 * randn(rng)
                                for k in 1:2, u in t]
        K = _rp_time(:ar1, 2:2:12, 6; make = (l, W) -> [_RPD.term("field", l, W; shape = :common)], p = 2,
            Y = (rng, s, t) -> flip(rng, s, t)[[1, 1], :] .+ 0.1 .* randn(rng, 2, length(t)))
        r = _RPR._reml_profile(K.P; spread = 2)
        @test r.status === :edge && r.converged && isnan(r.rho)
        @test r.edges == ["field"] && iszero(r.theta[1])
        se = _RPR._reml_profile_se(r, K.P)
        @test isnan(se.ρ) && isnan(se.S[1][1]) && isfinite(only(se.σ)) && all(isfinite, se.β)
        # The same answer as the model without the field.
        e = K.P.y .- K.P.X * (K.P.X \ K.P.y)
        @test exp(2r.theta[end]) ≈ sum(abs2, e) / (length(e) - 2) rtol = 1e-6

        # With a variance per trait the field at φ = 0 takes up the difference in variance: C is
        # the identity, and the field and the residual are confounded.
        K = _rp_time(:ar1, 2:2:12, 6; make = _rp_diag, Y = flip)
        @test _RPR._reml_profile_check(K.P) === nothing
        r = _RPR._reml_profile(K.P; spread = 2)
        @test r.status === :edge && r.converged && "AR1" in r.edges
        @test r.rho == K.P.relation.lower
        @test isnan(_RPR._reml_profile_se(r, K.P).ρ)
        K = _rp_time(:ou, 1:6, 6; make = _rp_diag,
            Y = (rng, s, t) -> flip(rng, s, 2 .* t))
        r = _RPR._reml_profile(K.P; spread = 2)
        @test r.status === :edge && "OU rate" in r.edges && r.rho == K.P.relation.upper

        # A constant per series, or one that changes sign at every occasion, and a residual that
        # does the opposite.
        for (structure, name, sign_) in ((:ar1, "AR1", 1), (:ar1, "AR1", -1), (:ou, "OU rate", 1))
            K = _rp_time(structure, 1:6, 10; make = _rp_one, p = 1,
                Y = (rng, s, t) -> (b = randn(rng, 10); 
                    permutedims((b[s] .+ 0.3 .* (-1) .^ (s .+ t) .* (1 .+ 0.3 .* randn(rng, length(t)))) .* sign_ .^ t)))
            r = _RPR._reml_profile(K.P; spread = 2)
            @test r.status === :edge && r.converged && r.edges == [name]
            @test r.rho == (structure === :ou || sign_ < 0 ? K.P.relation.lower : K.P.relation.upper)
            se = _RPR._reml_profile_se(r, K.P)
            @test isnan(se.ρ) && isfinite(se.S[1][1])
            f, _ = _rp_best(K, StableRNG(2); starts = 3)
            @test r.value <= f + 1e-6
        end

        # Space: a slope across the domain, and neighbours that disagree.
        K = _rp_space(; n = 40, make = _rp_one,
            Y = locs -> permutedims(3 .* locs[:, 1] .+ 0.2 .* randn(StableRNG(8), 40)))
        r = _RPR._reml_profile(K.P; spread = 2)
        @test r.status === :edge && r.edges == ["range"] && r.rho == K.P.relation.lower
        function grid(κ_end)
            g = [(i, j) for i in 1:6 for j in 1:6]
            locs = Float64[x[c] for x in g, c in 1:2]
            nodes, tris = spde_mesh_grid((1.0, 6.0), (1.0, 6.0); nx = 6, ny = 6)
            Y = [(iseven(sum(x)) ? 1.0 : -1.0) * k for k in (1, κ_end), x in g] .+ 0.1 .* randn(StableRNG(3), 2, 36)
            _rp_cells(Y, _rp_diag, 1:1, _RPR._reml_spde_relation(nodes, tris, locs), _rp_matern(nodes, tris, locs))
        end
        K = grid(3)
        r = _RPR._reml_profile(K.P; spread = 2)
        @test r.status === :edge && "range" in r.edges && r.rho == K.P.relation.upper
    end

    @testset "the fit from scratch changes to a better maximum" begin
        # The points fitted near ρ on the way belong to the old maximum and must not bound the search.
        rng = StableRNG(7)
        S, T, p = 10, 8, 3
        a = zeros(p, S, T)
        for s in 1:S, t in 1:T
            a[:, s, t] .= t == 1 ? randn(rng, p) :
                0.7 .* a[:, s, t - 1] .+ sqrt(1 - 0.49) .* randn(rng, p)
        end
        u = 0.6 .* randn(rng, p, S)
        y = [j + a[j, s, t] + u[j, s] + 0.4 * randn(rng) for s in 1:S for t in 1:T for j in 1:p]
        level, W = repeat(1:(S * T); inner = p), repeat(Matrix(1.0I, p, p), 1, S * T)
        R = GLLVModels._reml_series_relation(:ar1, repeat(1:S; inner = T), repeat(1:T, S))
        P = GLLVModels._REMLProfile(y, Matrix(W'),
            [GLLVModels._REMLTerm("loadings", level, W; K = 1),
             GLLVModels._REMLTerm("unique", level, W; shape = :diag)], 1:2, R; shape = (p, S * T))
        r = GLLVModels._reml_profile(P; spread = 5)
        @test r.converged
        @test r.value < GLLVModels._reml_profile(P).value - 0.1
        for h in (-0.02, 0.02)
            @test GLLVModels._reml_profile_fit(P, r.rho + h, r.theta).f > r.value
        end
    end

    @testset "a field of zero is not followed to a better maximum" begin
        # φ ≥ 0 and the field is zero at the first ρ. Followed from there it stays zero.
        K = _rp_time(:ar1, 2:2:16, 3; p = 1, make = _rp_one, seed = 3, noise = 0.3, ρ = 0.3)
        r = _RPR._reml_profile(K.P)
        g(ρ) = _RPR._reml_ai(_RPR._reml_profile_model(K.P, ρ)[1]; spread = 2).value
        @test r.converged && isfinite(r.rho)
        @test r.value <= minimum(g, range(K.P.relation.lower, K.P.relation.upper; length = 60)) + 1e-6
    end

    @testset "a minimum between two points of the grid" begin
        # An OU process whose log rate is a hollow in ρ, narrow beside the grid and seen there only
        # by the slope. Its bottom is the best log rate.
        K = fits["OU"].K
        best = _RPR._reml_profile(K.P)
        at = 1.25
        rate(ρ) = best.rho + 0.5 + 0.1 * (ρ + 2) - 1.2 * exp(-((ρ - at) / 0.11)^2)
        R = _RPR._REMLRelation("hollow", -2.0, 2.0, 0.0, ρ -> K.P.relation.build(rate(ρ)))
        P = _RPR._REMLProfile(K.P.y, K.P.X, K.P.terms, K.P.on, R; K.P.shape)
        r = _RPR._reml_profile(P)
        @test r.status === :interior && abs(r.rho - at) < 0.25
        @test r.value ≈ best.value atol = 1e-6
    end

    @testset "a small residual: seed $seed" for seed in (3, 30)
        # Single long series: the residual SD goes to zero and its log changes fast with ρ.
        K = _rp_time(:ar1, 1:30, 1; p = 1, make = _rp_one, seed, noise = 0.01, ρ = 2.0)
        r = _RPR._reml_profile(K.P)
        g(ρ) = _RPR._reml_ai(_RPR._reml_profile_model(K.P, ρ)[1]; spread = 2).value
        @test r.converged
        @test r.value <= minimum(g, range(1.0, K.P.relation.upper; length = 20)) + 1e-5
        # The line for log σ is followed for a factor of e at most.
        pt = _RPR._reml_profile_fit(K.P, 1.0, nothing)
        d = _RPR._reml_profile_slopes(K.P, pt)
        far = _RPR._reml_profile_ahead(pt, merge(d, (; dθ = [0.0, -50.0])), 1.5)
        @test far[end] ≈ pt.a.theta[end] - 1 atol = 1e-8
    end

    @testset "the sign of φ" begin
        # Two traits seen at alternate times: φ and −φ, with one loading's sign changed, are one
        # model. Told apart as soon as both are seen at one time.
        alternate = [(i - 1) * 2 + (isodd(i) ? 1 : 2) for i in 1:60]
        make(seed, drop) = _rp_time(:ar1, 1:20, 3; make = _rp_latent1, ρ = atanh(0.8), noise = 0.4, seed, drop)
        for seed in 1:3
            K = make(seed, alternate)
            r = _RPR._reml_profile(K.P; spread = 2)
            @test r.status === :flat && r.edges == ["sign of AR1"] && !r.converged && r.rho > 0.1
            θ = copy(r.theta)
            θ[2] *= -1
            @test _RPR._reml_value(θ, _RPR._reml_profile_model(K.P, -r.rho)[1]) ≈ r.value atol = 1e-6
        end
        K = make(1, alternate[2:end])
        r = _RPR._reml_profile(K.P; spread = 2)
        @test !("sign of AR1" in r.edges)
        # One trait, seen at every second time: φ ≥ 0 though the occasions are one apart.
        K = _rp_time(:ar1, 1:16, 4; p = 1, make = _rp_one, ρ = 1.0, drop = setdiff(1:64, 1:2:64), seed = 2)
        @test K.P.relation.lower > 0
        r = _RPR._reml_profile(K.P)
        @test r.converged && r.rho > 0
    end

    @testset "AR1 with times in large units" begin
        fit(u) = (K = _rp_time(:ar1, u .* (1:8), 10; p = 1, make = _rp_one, seed = 2,
            Y = (rng, s, t) -> _rp_data(rng, _rp_ar1(s, t .÷ u)(0.8), fill(0.8, 1, 1), 0.5, 0.5));
            _RPR._reml_profile_check(K.P); (K.P.relation, _RPR._reml_profile(K.P)))
        _, r1 = fit(1)
        @test r1.status === :interior && r1.rho > 0
        for u in (365, 86400, 86401, 10^6)
            R, r = fit(u)
            @test R.lower < R.generic < R.upper
            @test r.status === :interior
            @test r.value ≈ r1.value atol = 1e-6
            φ = -2exp(-2r.rho) * u                          # u log φ, for φ near 1
            @test φ ≈ log(tanh(r1.rho)) rtol = 1e-2
        end
    end

    @testset "an end reached by more than one fit" begin
        K = fits["AR1"].K
        P, R = K.P, K.P.relation
        pts = [_RPR._reml_profile_fit(P, ρ, nothing) for ρ in (R.lower, 0.0, R.upper)]
        best = pts[3]
        pts = [(merge(p, (; f = best.f + 1)) for p in pts[1:2])...; best; merge(best, (; f = best.f + 1))]
        r = _RPR._reml_profile_verdict(P, best, nothing, pts, pt -> pt)
        @test r.status === :edge && "AR1" in r.edges && r.rho == R.upper
    end

    @testset "complete data, no fixed effects" begin
        K = fits["AR1"].K
        P = _RPR._REMLProfile(K.P.y, zeros(length(K.P.y), 0), K.P.terms, K.P.on, K.P.relation; K.P.shape)
        M, scale = _RPR._reml_profile_model(P, 0.6)
        @test all(t -> t.C === nothing && t.factor === nothing, M.terms)          # rotated
        θ = [0.7, -0.4, 0.5, log(0.6)]
        A = K.at(0.6)
        D = _RPD.design(A.y, zeros(length(A.y), 0), A.terms; A.resid, A.known)
        @test _RPR._reml_value(θ, M) ≈ _RPD.value(_rp_natural(P, θ, scale), D) atol = 1e-8
    end

    @testset "eigenvectors when entries are near the smallest number" begin
        # LAPACK's default method stops with an error at some of these ρ.
        rng = StableRNG(18)
        times = [0.0; cumsum(round.(0.1 .+ 2 .* rand(rng, 11); digits = 1))]
        group = [1:5; rand(rng, 1:5, 19)]
        K = _rp_time(:ou, times, 2; p = 1, on = 1:1, seed = 1,
            make = (l, W) -> [_rp_one(l, W); _RPD.term("group", group[l], W; shape = :common)])
        θ = [0.6, 0.5, log(0.5)]
        bad = 0
        for ρ in range(1.0, K.P.relation.upper; length = 200)
            M, scale = _RPR._reml_profile_model(K.P, ρ)
            f = _RPD.value(_rp_natural(K.P, θ, scale), K.at(ρ))
            abs(_RPR._reml_value(θ, M) - f) < 1e-8 || (bad += 1)
        end
        @test bad == 0
    end

    @testset "two maxima" begin
        # The higher one is narrow and the lower one at an end.
        K = _rp_time(:ar1, _RP_GAPS, 10; make = _rp_diag, ρ = -0.9, drop = [2, 7, 30], seed = 1)
        r = _RPR._reml_profile(K.P; spread = 2)
        g(ρ) = _RPR._reml_ai(_RPR._reml_profile_model(K.P, ρ)[1]; spread = 2).value
        ends = g(K.P.relation.lower)
        @test g(-1.7) > ends + 0.1 && r.value < ends - 0.01         # a ridge between them
        @test r.status === :interior
    end

    @testset "a relation that does not depend on ρ" begin
        K = fits["AR1"].K
        F = K.P.relation.build(0.6)
        P = _RPR._REMLProfile(K.P.y, K.P.X, K.P.terms, K.P.on,
            _RPR._REMLRelation("none", -2.0, 2.0, 0.0, _ -> F); K.P.shape)
        r = _RPR._reml_profile(P)
        @test r.status === :flat && !r.converged
        @test_throws ArgumentError _RPR._reml_profile_se(r, P)
    end

    @testset "a known residual variance" begin
        K0 = fits["AR1"].K.P
        known = fill(0.3, length(K0.y))
        P = _RPR._REMLProfile(K0.y, K0.X, K0.terms, K0.on, K0.relation;
            resid = zeros(Int, length(known)), known, K0.shape)
        r = _RPR._reml_profile(P; spread = 2)
        @test r.converged
        D = _RPD.design(K0.y, K0.X, [_RPD.term("field", K0.terms[1].level, K0.terms[1].W;
            C = _rp_ar1(repeat(1:8; inner = 6), repeat(1:6, 8))(r.rho))]; known, resid = zeros(Int, length(known)))
        V = _RPD.covariance_S(_RPD.term_S(_rp_natural(P, r.theta, r.scale), D), Float64[], D)
        @test _RPD.criterion(V, D) ≈ r.value atol = 1e-7
    end

    @testset "what REML cannot see is refused" begin
        P = fits["AR1"].K.P
        @test _RPR._reml_profile_check(P) === nothing
        twice = _RPR._REMLProfile(P.y, P.X, [P.terms; P.terms], 1:2, P.relation)
        @test_throws ArgumentError _RPR._reml_profile_check(twice)
        @test_throws ArgumentError _RPR._REMLProfile(P.y, P.X, P.terms, Int[], P.relation)
    end
end
