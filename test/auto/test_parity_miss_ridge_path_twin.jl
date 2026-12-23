# Scorecard row miss_ridge_path — numeric twin of gllvmTMB::ridge_path (refs #1649).
# Auto-discovered by test/runtests.jl. Paths are relative to test/auto/.
#
# gllvmTMB convention: `tau` is the loading-ridge SCALE (prior SD), not the
# classical ridge penalty λ. The J1 MAP penalty is `0.5 * ||Λ||² / tau²`, so
# small tau shrinks loadings and `tau = Inf` is plain ML. `tau = 0` is invalid.
using GLLVModels, Test, LinearAlgebra, Random, Statistics, DelimitedFiles, ForwardDiff

const _RIDGE_FIX = joinpath(@__DIR__, "..", "fixtures")
const _ORACLE_TAU = [0.5, 2.0, 8.0, Inf]
const _FIT_KW = (iterations = 500, g_tol = 1e-6, x_tol = 1e-8)

_ridge_parity_close(a::Real, b::Real) =
    abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _ridge_parse_oracle_csv(path::AbstractString)
    lines = readlines(path)
    isempty(lines) && error("empty oracle $path")
    cols = [Symbol(replace(strip(h), "\"" => "")) for h in split(lines[1], ',')]
    rows = NamedTuple[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        vals = strip.(split(line, ','))
        length(vals) == length(cols) || error("oracle column mismatch at: $line")
        nt = NamedTuple{Tuple(cols)}(map(_ridge_parse_oracle_field, vals))
        push!(rows, nt)
    end
    return rows
end

function _ridge_parse_oracle_field(s::AbstractString)
    s == "NA" && return missing
    x = tryparse(Float64, s)
    x === nothing || return x
    return s
end

_ridge_oracle_float(x) = x === missing ? missing : (x isa Real ? Float64(x) : missing)

function _fixture_y()
    y = readdlm(joinpath(_RIDGE_FIX, "ridge_path_gaussian_y_p1.csv"), ',', Float64)
    return y, ["t$i" for i in 1:size(y, 1)]
end

function _sim_y(; seed = 20261216, p = 4, n = 48, K = 1)
    rng = MersenneTwister(seed)
    Λ = reshape(range(0.85; stop = -0.35, length = p * K), p, K)
    Y = Λ * randn(rng, K, n) .+ 0.35 .* randn(rng, p, n)
    return Y
end

function _path_rows(path::GllvmRidgePath, τ)
    findall(i -> path.tau[i] == τ || (isinf(τ) && isinf(path.tau[i])), eachindex(path.tau))
end

function _frobenius_at(y, K, τ)
    fit = fit_gaussian_gllvm(y; K = K, loading_ridge = τ, _FIT_KW...)
    return fit, norm(fit.pars.Λ)
end

@testset "miss_ridge_path return structure matches gllvmTMB columns" begin
    y, traits = _fixture_y()
    path = ridge_path(y; K = 2, tau = _ORACLE_TAU, trait_names = traits, _FIT_KW...)
    @test path isa GllvmRidgePath
    n_rows = length(_ORACLE_TAU) * length(traits)
    @test length(path.tau) == n_rows
    @test length(path.trait) == n_rows
    @test length(path.max_loading) == n_rows
    @test length(path.communality) == n_rows
    @test length(path.logLik_at_map) == n_rows
    @test length(path.convergence) == n_rows
    @test length(path.fit_error) == n_rows
    @test unique(path.tau) == _ORACLE_TAU
    @test all(ismissing, path.fit_error)
    @test all(c -> c === 0, path.convergence)
    @test sprint(show, path) == "GllvmRidgePath($(n_rows) rows, $(length(traits)) traits)"
    # Default trait names are t1..tp, matching the fixture oracle.
    default_names = ridge_path(y; K = 2, tau = [Inf], _FIT_KW...)
    @test default_names.trait == traits
    # Default tau grid matches gllvmTMB: c(0.5, 1, 2, 4, 8, Inf).
    default_grid = ridge_path(_sim_y(); K = 1, iterations = 200, g_tol = 1e-5)
    @test unique(default_grid.tau) == [0.5, 1.0, 2.0, 4.0, 8.0, Inf]
end

@testset "miss_ridge_path vs gllvmTMB oracle fixture" begin
    y, traits = _fixture_y()
    oracle_path = joinpath(_RIDGE_FIX, "ridge_path_miss_ridge_path_oracle.csv")
    isfile(oracle_path) || error("missing oracle $oracle_path")
    oracle = _ridge_parse_oracle_csv(oracle_path)
    jl = ridge_path(y; K = 2, tau = _ORACLE_TAU, trait_names = traits, _FIT_KW...)
    @test length(jl.tau) == length(oracle)
    Δml = 0.0
    Δcm = 0.0
    Δll = 0.0
    for row in oracle
        τ = Float64(row.tau)
        tr = string(row.trait)
        j = findfirst(k -> (jl.tau[k] == τ || (isinf(τ) && isinf(jl.tau[k]))) &&
                           jl.trait[k] == tr, eachindex(jl.tau))
        @test j !== nothing
        rv = _ridge_oracle_float(row.max_loading)
        if rv === missing
            @test ismissing(jl.max_loading[j])
        else
            jvf = Float64(jl.max_loading[j])
            Δml = max(Δml, abs(jvf - rv))
            @test _ridge_parity_close(jvf, rv)
        end
        rv = _ridge_oracle_float(row.communality)
        if rv === missing
            @test ismissing(jl.communality[j])
        else
            jvf = Float64(jl.communality[j])
            Δcm = max(Δcm, abs(jvf - rv))
            @test _ridge_parity_close(jvf, rv)
        end
        rv = _ridge_oracle_float(row.logLik_at_map)
        if rv === missing
            @test ismissing(jl.logLik_at_map[j])
        else
            jvf = Float64(jl.logLik_at_map[j])
            Δll = max(Δll, abs(jvf - rv))
            @test _ridge_parity_close(jvf, rv)
        end
        rc = row.convergence
        jc = jl.convergence[j]
        if rc === missing
            @test ismissing(jc)
        else
            @test jc == Int(rc)
        end
        @test ismissing(jl.fit_error[j])
    end
    @info "miss_ridge_path oracle max |Δ|" max_loading = Δml communality = Δcm logLik_at_map = Δll
end

@testset "miss_ridge_path tau grid, sort, small vs large scale" begin
    y, traits = _fixture_y()
    # Unsorted input, including Inf first: rows follow increasing tau (R #1590).
    path = ridge_path(y; K = 2, tau = [Inf, 8.0, 0.5, 2.0], trait_names = traits, _FIT_KW...)
    @test unique(path.tau) == [0.5, 2.0, 8.0, Inf]
    @test issorted(path.tau)
    # Integer tau is accepted and promoted.
    path_int = ridge_path(y; K = 2, tau = [2, 8], trait_names = traits, _FIT_KW...)
    @test unique(path_int.tau) == [2.0, 8.0]

    # Small tau (strong penalty) vs large tau / Inf (weak / none).
    small = ridge_path(y; K = 2, tau = [0.25], trait_names = traits, _FIT_KW...)
    large = ridge_path(y; K = 2, tau = [8.0], trait_names = traits, _FIT_KW...)
    infp = ridge_path(y; K = 2, tau = [Inf], trait_names = traits, _FIT_KW...)
    @test all(!ismissing, small.max_loading)
    @test mean(Float64.(small.max_loading)) < mean(Float64.(large.max_loading))
    @test mean(Float64.(large.max_loading)) <= mean(Float64.(infp.max_loading)) + 1e-8
    _, n_small = _frobenius_at(y, 2, 0.25)
    _, n_large = _frobenius_at(y, 2, 8.0)
    _, n_inf = _frobenius_at(y, 2, Inf)
    @test n_small < n_large < n_inf + 1e-10
end

@testset "miss_ridge_path shrinkage monotonicity as tau grows" begin
    y, traits = _fixture_y()
    tau = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, Inf]
    path = ridge_path(y; K = 2, tau = tau, trait_names = traits, _FIT_KW...)
    frobs = Float64[]
    mean_ml = Float64[]
    lls = Float64[]
    for τ in tau
        fit, nrm = _frobenius_at(y, 2, τ)
        push!(frobs, nrm)
        rows = _path_rows(path, τ)
        push!(mean_ml, mean(Float64.(path.max_loading[rows])))
        push!(lls, Float64(path.logLik_at_map[rows[1]]))
        # Path diagnostics equal an independent cold refit at the same tau.
        mload = [maximum(abs, @view fit.pars.Λ[t, :]) for t in 1:size(y, 1)]
        @test Float64.(path.max_loading[rows]) ≈ mload atol = 1e-12
        @test all(c -> c == (fit.converged ? 0 : 1), path.convergence[rows])
    end
    # tau is a scale: larger tau = weaker penalty = larger loading norm.
    @test issorted(frobs)
    @test issorted(mean_ml)
    # Unpenalised logLik at the MAP approaches the ML value as tau grows.
    @test issorted(lls)
    ml = fit_gaussian_gllvm(y; K = 2, _FIT_KW...)
    @test _ridge_parity_close(lls[end], ml.logLik)
end

@testset "miss_ridge_path MAP objective and unpenalised logLik" begin
    y, _ = _fixture_y()
    p, K = size(y, 1), 2
    for τ in (0.5, 2.0, 8.0)
        fit = fit_gaussian_gllvm(y; K = K, loading_ridge = τ, _FIT_KW...)
        path = ridge_path(y; K = K, tau = [τ], _FIT_KW...)
        ll = Float64(path.logLik_at_map[1])
        ll_direct = GLLVModels.gaussian_marginal_loglik(y, fit.pars.Λ, fit.pars.σ_eps)
        @test ll ≈ fit.logLik atol = 1e-12
        @test ll ≈ ll_direct atol = 1e-10
        # Penalised MAP objective: unpenalised NLL + 0.5 ||Λ||² / tau².
        θ = fit.pars.θ_packed
        nll = params -> begin
            base = GLLVModels.gaussian_nll_packed(params, y, p, K)
            Λ = GLLVModels.unpack_lambda(@view(params[2:end]), p, K)
            return base + 0.5 * sum(abs2, Λ) / τ^2
        end
        g = ForwardDiff.gradient(nll, θ)
        @test maximum(abs, g) < 1e-4
        # The reported logLik is the UNPENALISED marginal, not -nll_penalised.
        @test abs((-nll(θ)) - ll) > 1e-6
        # Communality on the unique = FALSE J1 route is 1 (oracle pins this).
        @test all(c -> c ≈ 1.0, Float64.(path.communality))
    end
    # Inf is plain ML: same logLik as the default unpenalised fit.
    path_inf = ridge_path(y; K = K, tau = [Inf], _FIT_KW...)
    fit_inf = fit_gaussian_gllvm(y; K = K, loading_ridge = Inf, _FIT_KW...)
    fit_ml = fit_gaussian_gllvm(y; K = K, _FIT_KW...)
    @test path_inf.logLik_at_map[1] ≈ fit_inf.logLik atol = 1e-12
    @test fit_inf.logLik ≈ fit_ml.logLik atol = 1e-10
end

@testset "miss_ridge_path simple one-factor MAP identity" begin
    Y = _sim_y()
    p, K = size(Y, 1), 1
    τ = 0.4
    fit = fit_gaussian_gllvm(Y; K = K, loading_ridge = τ, iterations = 400, g_tol = 1e-6)
    path = ridge_path(Y; K = K, tau = [τ, Inf], iterations = 400, g_tol = 1e-6)
    rows = _path_rows(path, τ)
    @test length(rows) == p
    mload = [maximum(abs, @view fit.pars.Λ[t, :]) for t in 1:p]
    @test Float64.(path.max_loading[rows]) ≈ mload atol = 1e-12
    @test Float64(path.logLik_at_map[rows[1]]) ≈
          GLLVModels.gaussian_marginal_loglik(Y, fit.pars.Λ, fit.pars.σ_eps) atol = 1e-10
    # Stronger penalty (smaller tau) shrinks the loading vector on this design.
    fit_weak = fit_gaussian_gllvm(Y; K = K, loading_ridge = 4.0, iterations = 400, g_tol = 1e-6)
    @test norm(fit.pars.Λ) < norm(fit_weak.pars.Λ)
    inf_rows = _path_rows(path, Inf)
    @test mean(Float64.(path.max_loading[rows])) < mean(Float64.(path.max_loading[inf_rows]))
end

@testset "miss_ridge_path deterministic reproducibility" begin
    y, traits = _fixture_y()
    a = ridge_path(y; K = 2, tau = [0.5, 2.0, Inf], trait_names = traits, _FIT_KW...)
    b = ridge_path(y; K = 2, tau = [0.5, 2.0, Inf], trait_names = traits, _FIT_KW...)
    @test a.tau == b.tau
    @test a.trait == b.trait
    @test isequal(a.max_loading, b.max_loading)
    @test isequal(a.communality, b.communality)
    @test isequal(a.logLik_at_map, b.logLik_at_map)
    @test isequal(a.convergence, b.convergence)
    @test isequal(a.fit_error, b.fit_error)
    # Cold refits: a two-point path equals two independent single-tau paths.
    only_small = ridge_path(y; K = 2, tau = [0.5], trait_names = traits, _FIT_KW...)
    @test isequal(a.max_loading[1:length(traits)], only_small.max_loading)
    @test a.logLik_at_map[1] == only_small.logLik_at_map[1]
end

@testset "miss_ridge_path invalid inputs" begin
    y = _sim_y()
    @test_throws ArgumentError ridge_path(y; K = 1, tau = Float64[])
    @test_throws ArgumentError ridge_path(y; K = 1, tau = [0.0, 1.0])
    @test_throws ArgumentError ridge_path(y; K = 1, tau = [-1.0])
    @test_throws ArgumentError ridge_path(y; K = 1, tau = [NaN])
    # gllvmTMB rejects tau <= 0, which includes -Inf. -Inf must not be treated as ML.
    @test_throws ArgumentError ridge_path(y; K = 1, tau = [-Inf, 2.0])
    @test_throws ArgumentError ridge_path(y; K = 1, tau = [-Inf])
    @test_throws ArgumentError ridge_path(y; K = 1, tau = [1.0], trait_names = ["only-one"])
    @test_throws TypeError ridge_path(y; K = 1, tau = [missing, 1.0])

    # Per-grid-point fitter errors are recorded, matching R's tryCatch rows.
    bad_k = ridge_path(y; K = 0, tau = [1.0, Inf])
    @test all(!ismissing, bad_k.fit_error)
    @test all(ismissing, bad_k.max_loading)
    @test all(ismissing, bad_k.convergence)
    @test occursin("K must lie", bad_k.fit_error[1])

    n_lt_p = ridge_path(randn(MersenneTwister(3), 5, 3); K = 1, tau = [1.0, Inf])
    @test all(!ismissing, n_lt_p.fit_error)
    @test all(ismissing, n_lt_p.max_loading)
    @test occursin("n_sites", n_lt_p.fit_error[1])

    # Finite ridge on a non-J1 route is a caller error, rethrown immediately.
    X = ones(size(y, 1), size(y, 2), 1)
    err = try
        ridge_path(y; K = 1, tau = [1.0], X = X)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("finite loading_ridge", err.msg)
end

@testset "miss_ridge_path detect_ambiguities on touched methods" begin
    # Julia 1.10 `detect_ambiguities` takes modules, not MethodLists.
    amb = detect_ambiguities(GLLVModels; recursive = false)
    ridge_amb = filter(amb) do pair
        any(pair) do m
            occursin("ridge", lowercase(string(m.name))) ||
                occursin("GllvmRidgePath", string(m.sig))
        end
    end
    @test isempty(ridge_amb)
    @test isempty(amb)
end
