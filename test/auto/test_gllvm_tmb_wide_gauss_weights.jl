# gllvm-parity-tag: miss_gllvmTMB_wide
#
# Gaussian observation weights on gllvm_tmb_wide / fit_gaussian_pervar_gllvm.
#
# PROVENANCE
#   R generator : test/fixtures/gen_gllvm_tmb_wide_gauss_weights.R
#   R values    : test/fixtures/gllvm_tmb_wide_gauss_weights.toml
#   gllvmTMB    : 0.9.1 at 79f276a56ed3c2c48fadc38c96e6e0feb514a668
#   R           : 4.3.3. TMB::openmp(1). OPENBLAS_NUM_THREADS=1. OMP_NUM_THREADS=1.
#   Criterion   : -opt$objective (logLik() is undefined for non-unit weights).
#   Posted data : test/fixtures/ns_gauss_p1_data.csv (200 units × 6 traits), the
#                 series named in the 7 Dec 2026 comment on PR #1669.
#   Corrected   : test/fixtures/gllvm_tmb_wide_gauss_weights.csv, seed 1207,
#                 n = 60, p = 6, d = 2.
#   Weights     : w_row[i] = 0.5 + ((i * 7) %% 11) / 10
#                 w_cell[i, j] = 0.5 + ((i * 3 + j * 5) %% 7) / 7
#                 (R `%%`; Julia `%` on these positive integers)
#                 and a scalar 2. Indices are 1-based.
#   nlminb on the posted series and on two of the corrected series stops at
#   code 1 (false convergence) with a free gradient near 1e-4 and a positive
#   definite Hessian. The generator polishes with Newton steps on gllvmTMB's
#   objective. The recorded coefficients, SEs and loglik are that polished
#   point (gradient below 1e-8).
#
# Comparator (scorecard): |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).
# Quantities: loglik, trait intercepts, ΛΛ', sd_B = sqrt(ψ²), the Q7 residual,
# and observed-information SEs of the intercepts, of log(sd_B) (R's
# theta_diag_B) and of the packed loadings (R's theta_rr_B).
using Test
using GLLVModels
using GLLVModels: gllvm_tmb_wide   # internal, not exported
using LinearAlgebra
using TOML
using SHA
using Statistics: std
using Distributions: Normal, Poisson

const _GW_DIR = joinpath(@__DIR__, "..", "fixtures")

_gw_tol(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_gw_rel(a, b) = (d = max(abs(a), abs(b)); d == 0 ? 0.0 : abs(a - b) / d)
_gw_rowmajor(v, nrow, ncol) = permutedims(reshape(Float64.(v), ncol, nrow))

function _gw_load_long(path, traits, n)
    Y = fill(NaN, length(traits), n)
    open(path) do io
        readline(io) == "\"unit\",\"trait\",\"value\"" || error("unexpected header in $path")
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            t = findfirst(==(strip(parts[2], '"')), traits)
            t === nothing && error("unrecognised trait in $path")
            Y[t, parse(Int, strip(parts[1], '"'))] = parse(Float64, parts[3])
        end
    end
    return Y
end

# R's 1-based index formulas. `%` matches `%%` for these positive integers.
_gw_w_row(n) = [0.5 + ((i * 7) % 11) / 10 for i in 1:n]
_gw_w_cell(n, p) = [0.5 + ((i * 3 + j * 5) % 7) / 7 for i in 1:n, j in 1:p]

@testset "weighted Gaussian marginal matches the closed form" begin
    p, n = 4, 20
    Y = [sin(0.3 * t * s) for t in 1:p, s in 1:n]
    Λ = reshape([0.8, -0.4, 0.5, 0.2], p, 1)
    ψ² = [0.4, 0.7, 0.3, 0.9]
    c² = 0.05^2
    β = [0.1, -0.2, 0.3, -0.4]
    X = GLLVModels._trait_intercept_design(p, n)
    ll1 = GLLVModels._pervar_weighted_marginal_loglik(Y, Λ, ψ², ones(p, n), c², X, β)
    ll0 = gaussian_pervar_marginal_loglik(Y, Λ, ψ² .+ c²; X = X, β = β)
    @test ll1 ≈ ll0 atol = 1e-10
    w = 2.5
    llw = GLLVModels._pervar_weighted_marginal_loglik(Y, Λ, ψ², fill(w, p, n), c², X, β)
    llmvn = gaussian_pervar_marginal_loglik(Y, Λ, ψ² .+ c² / w; X = X, β = β)
    corr = n * p * (-0.5 * (w - 1) * log(2π * c²) - 0.5 * log(w))
    @test llw ≈ llmvn + corr atol = 1e-8
end

@testset "gllvm_tmb_wide weights: route and refusals" begin
    p, n = 4, 12
    Y = [0.2 * t + 0.05 * s * (t - 2.5) for t in 1:p, s in 1:n]
    wide = permutedims(Y)
    wv = [0.4 + 0.1 * s for s in 1:n]
    wrapped = gllvm_tmb_wide(wide; d = 1, weights = wv)
    c = max(1e-3 * minimum(std(col) for col in eachcol(wide)), 1e-6)
    direct = fit_gaussian_pervar_gllvm(Y; K = 1, fixed_residual_sd = c, weights = wv)
    @test wrapped.loglik == direct.loglik
    @test wrapped.β == direct.β
    @test wrapped.Λ == direct.Λ
    @test wrapped.ψ² == direct.ψ²
    @test wrapped.fixed_residual_sd == c

    Ysmall = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    @test_throws ArgumentError gllvm_tmb_wide(Ysmall; d = 1, weights = true)
    @test_throws ArgumentError gllvm_tmb_wide(Ysmall; d = 1, weights = -1.0)
    @test_throws ArgumentError gllvm_tmb_wide(Ysmall; d = 1, weights = [1.0, 2.0])
    @test_throws ArgumentError gllvm_tmb_wide(Ysmall; d = 1, weights = ones(3, 3))
    @test_throws ArgumentError gllvm_tmb_wide(Ysmall; d = 1, X = nothing)
    @test_throws ArgumentError gllvm_tmb_wide(Ysmall; family = Poisson())
    @test_throws ArgumentError fit_gaussian_pervar_gllvm(Y; K = 1, weights = 2.0)
    W0 = ones(p, n)
    W0[1, :] .= 0
    @test_throws ArgumentError fit_gaussian_pervar_gllvm(Y; K = 1,
        fixed_residual_sd = 0.1, weights = W0)
    err = try
        fit_gllvm(Y; family = Normal(), K = 1, pervar = true, weights = wv)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("weights are not supported", sprint(showerror, err))
end

@testset "unit weights reproduce the parent Gaussian wide pin" begin
    fxp = joinpath(_GW_DIR, "ns_gauss_w1_p1.toml")
    fx = TOML.parsefile(fxp)
    dp = joinpath(_GW_DIR, fx["data_file"])
    @test bytes2hex(sha256(read(dp))) == fx["data_sha256"]
    traits = String.(fx["trait_names"])
    n = Int(fx["n"])
    p = Int(fx["p"])
    Y = _gw_load_long(dp, traits, n)
    wide = permutedims(Y)
    bare = gllvm_tmb_wide(wide; d = 2)
    scalar = gllvm_tmb_wide(wide; d = 2, weights = 1)
    vector = gllvm_tmb_wide(wide; d = 2, weights = ones(n))
    matrix = gllvm_tmb_wide(wide; d = 2, weights = ones(n, p))
    for other in (scalar, vector, matrix)
        @test other.β == bare.β
        @test other.Λ == bare.Λ
        @test other.ψ² == bare.ψ²
        @test other.φ² == bare.φ²
        @test other.loglik == bare.loglik
        @test other.iterations == bare.iterations
        @test other.converged == bare.converged
        @test other.fixed_residual_sd == bare.fixed_residual_sd
    end
    w = fx["wide"]
    rL = _gw_rowmajor(w["Lambda"], p, 2)
    LL = bare.Λ * bare.Λ'
    rLL = rL * rL'
    @test bare.converged
    @test _gw_tol(bare.loglik, Float64(w["loglik"]))
    @test _gw_tol(bare.fixed_residual_sd, Float64(w["sigma_eps_fixed"]))
    for t in 1:p
        @test _gw_tol(bare.β[t], Float64(w["beta"][t]))
        @test _gw_tol(sqrt(bare.ψ²[t]), Float64(w["sd_B"][t]))
    end
    for j in 1:p, i in 1:p
        @test _gw_tol(LL[i, j], rLL[i, j])
    end
end

function _gw_assert(tag, fit, sec, Ytu, wide_weights)
    p, n = size(Ytu)
    @test fit.converged
    @test sec["pd_hessian"] == true
    @test Float64(sec["polished_gradient_max"]) < 1e-7
    @test sec["q7_matches_unweighted_sd"] == true
    rL = _gw_rowmajor(sec["Lambda"], p, Int(sec["d"]))
    LL = fit.Λ * fit.Λ'
    rLL = rL * rL'
    sdB = sqrt.(fit.ψ²)
    pairs = Tuple{String,Float64,Float64}[]
    push!(pairs, ("loglik", fit.loglik, Float64(sec["loglik"])))
    push!(pairs, ("sigma_eps", fit.fixed_residual_sd, Float64(sec["sigma_eps_fixed"])))
    for t in 1:p
        push!(pairs, ("beta[$t]", fit.β[t], Float64(sec["beta"][t])))
        push!(pairs, ("sd_B[$t]", sdB[t], Float64(sec["sd_B"][t])))
    end
    for j in 1:p, i in 1:p
        push!(pairs, ("LL[$i,$j]", LL[i, j], rLL[i, j]))
    end
    W = if wide_weights isa Real
        fill(Float64(wide_weights), p, n)
    elseif wide_weights isa AbstractVector
        repeat(reshape(Float64.(wide_weights), 1, n), p, 1)
    else
        permutedims(Matrix{Float64}(wide_weights))
    end
    se = GLLVModels._gaussian_pervar_weighted_se(Ytu, fit, W)
    @test se !== nothing
    if se !== nothing
        for t in 1:p
            push!(pairs, ("se_beta[$t]", se.se_beta[t], Float64(sec["se_beta"][t])))
            push!(pairs, ("se_log_sd[$t]", se.se_log_sd[t], Float64(sec["se_log_sd"][t])))
        end
        @test length(se.se_lambda) == length(sec["se_lambda"])
        for k in eachindex(se.se_lambda)
            push!(pairs, ("se_lambda[$k]", se.se_lambda[k], Float64(sec["se_lambda"][k])))
        end
    end
    max_abs = 0.0
    max_rel = 0.0
    worst = ""
    for (name, a, b) in pairs
        da = abs(a - b)
        dr = _gw_rel(a, b)
        da > max_abs && (max_abs = da)
        if dr >= max_rel
            max_rel = dr
            worst = name
        end
        @test _gw_tol(a, b)
    end
    println("GAUSS_WEIGHTS $tag n=$(length(pairs)) max_abs=$(max_abs) max_rel=$(max_rel) worst=$(worst)")
    return nothing
end

@testset "weighted gllvm_tmb_wide vs gllvmTMB main" begin
    fxp = joinpath(_GW_DIR, "gllvm_tmb_wide_gauss_weights.toml")
    fx = TOML.parsefile(fxp)
    @test fx["gllvmtmb_commit"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    @test fx["weight_scalar"] == 2
    cache = Dict{String,Tuple}()
    function wide_of(sec)
        path = sec["data_file"]
        get!(cache, path) do
            traits = String.(sec["trait_names"])
            n = Int(sec["n_units"])
            full = joinpath(_GW_DIR, path)
            @test bytes2hex(sha256(read(full))) == sec["data_sha256"]
            Y = _gw_load_long(full, traits, n)
            (Y, permutedims(Y))
        end
    end
    for tag in ("posted_row", "posted_cell", "sim_row", "sim_cell", "sim_scalar")
        sec = fx[tag]
        Y, wide = wide_of(sec)
        n, p = size(wide)
        ww = if endswith(tag, "scalar")
            Int(fx["weight_scalar"])
        elseif endswith(tag, "row")
            _gw_w_row(n)
        else
            _gw_w_cell(n, p)
        end
        fit = gllvm_tmb_wide(wide; d = Int(sec["d"]), weights = ww)
        _gw_assert(tag, fit, sec, Y, ww)
    end
end
