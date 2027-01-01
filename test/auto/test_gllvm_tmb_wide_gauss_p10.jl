# gllvm-parity-tag: miss_gllvmTMB_wide
#
# A d = 3 (and d = 2) parity pin for gllvmTMB_wide on p = 10 traits, well above
# the Ledermann bound, reproduced with the EXISTING gllvm_tmb_wide(Y; d) — no new
# keyword, export, default or API change.
#
# PR #1694 (DECISIONS item 3) recorded but could NOT assert d = 3 on the 200 x 6
# series: p = 6, K = 3 is the Ledermann equality boundary ((p - K)^2 = p + K = 9),
# where the two largest packed-loading SEs sit just past the relative comparator
# (worst 1.14e-4 vs 1e-4) while every point estimate matches. Here p = 10, K = 3
# gives (p - K)^2 = 49 >> p + K = 13, comfortably above the bound, so every SE is
# well-conditioned and the full d = 3 fit (coefficients, SEs and logLik) is pinned.
#
# PROVENANCE
#   R generator : test/fixtures/gen_gllvm_tmb_wide_gauss_p10.R
#   R values    : test/fixtures/gllvm_tmb_wide_gauss_p10.toml
#   gllvmTMB    : 0.9.1 at 79f276a56ed3c2c48fadc38c96e6e0feb514a668 (main)
#   R           : 4.3.3. TMB::openmp(1). OPENBLAS_NUM_THREADS=1. OMP_NUM_THREADS=1.
#   Data        : test/fixtures/gllvm_tmb_wide_gauss_p10.csv (200 units × 10
#                 traits), simulated set.seed(12103); the generator re-reads the
#                 CSV and fits the re-read matrix, so R and Julia fit the same
#                 responses.
#   Criterion   : -opt$objective at the polished point (free gradient < 1e-8).
#
# Comparator (scorecard): |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).
# Quantities: loglik, the Q7 residual, trait fixed effects (b_fix), sd_B, ΛΛ',
# and observed-information SEs of b_fix, of log(sd_B) (R's theta_diag_B) and of
# the packed loadings (R's theta_rr_B).
using Test
using GLLVModels
using GLLVModels: gllvm_tmb_wide   # internal, not exported
using LinearAlgebra
using TOML
using SHA
using Statistics: std

const _GP10_DIR = joinpath(@__DIR__, "..", "fixtures")

_gp10_tol(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_gp10_rel(a, b) = (m = max(abs(a), abs(b)); m == 0 ? 0.0 : abs(a - b) / m)
_gp10_rowmajor(v, nrow, ncol) = permutedims(reshape(Float64.(v), ncol, nrow))

# Long CSV ("unit","trait","value") -> traits × units matrix.
function _gp10_load(path, traits)
    rows = Tuple{Int,Int,Float64}[]
    open(path) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            t = findfirst(==(strip(parts[2], '"')), traits)
            t === nothing && error("unrecognised trait in $path")
            push!(rows, (parse(Int, strip(parts[1], '"')), t, parse(Float64, parts[3])))
        end
    end
    n = maximum(r[1] for r in rows)
    Y = fill(NaN, length(traits), n)
    for (u, t, v) in rows
        Y[t, u] = v
    end
    all(isfinite, Y) || error("incomplete response matrix in $path")
    return Y
end

function _gp10_data_sha(path)
    bytes = open(read, path)
    return bytes2hex(SHA.sha256(bytes))
end

function _gp10_pairs(fit, se, sec, p, d)
    rL = _gp10_rowmajor(sec["Lambda"], p, d)
    LL = fit.Λ * fit.Λ'
    rLL = rL * rL'
    rβ = Float64.(sec["beta"])
    rsd = Float64.(sec["sd_B"])
    length(fit.β) == length(rβ) ||
        error("$(sec["call"]): β length $(length(fit.β)) != $(length(rβ))")
    pairs = Tuple{String,Float64,Float64}[]
    push!(pairs, ("loglik", fit.loglik, Float64(sec["loglik"])))
    push!(pairs, ("sigma_eps", fit.fixed_residual_sd, Float64(sec["sigma_eps_fixed"])))
    for i in eachindex(fit.β)
        push!(pairs, ("beta[$i]", fit.β[i], rβ[i]))
    end
    sdB = sqrt.(fit.ψ²)
    for i in eachindex(sdB)
        push!(pairs, ("sd_B[$i]", sdB[i], rsd[i]))
    end
    for j in 1:p, i in 1:p
        push!(pairs, ("LL[$i,$j]", LL[i, j], rLL[i, j]))
    end
    rse_beta = Float64.(sec["se_beta"])
    rse_lambda = Float64.(sec["se_lambda"])
    rse_log_sd = Float64.(sec["se_log_sd"])
    length(se.se_beta) == length(rse_beta) || error("$(sec["call"]): se_beta length mismatch")
    length(se.se_lambda) == length(rse_lambda) || error("$(sec["call"]): se_lambda length mismatch")
    length(se.se_log_sd) == length(rse_log_sd) || error("$(sec["call"]): se_log_sd length mismatch")
    for i in eachindex(se.se_beta)
        push!(pairs, ("se_beta[$i]", se.se_beta[i], rse_beta[i]))
    end
    for i in eachindex(se.se_lambda)
        push!(pairs, ("se_lambda[$i]", se.se_lambda[i], rse_lambda[i]))
    end
    for i in eachindex(se.se_log_sd)
        push!(pairs, ("se_log_sd[$i]", se.se_log_sd[i], rse_log_sd[i]))
    end
    return pairs
end

function _gp10_assert(tag, sec, pairs)
    max_abs = 0.0
    max_rel = 0.0
    worst = ""
    for (name, a, b) in pairs
        abs(a - b) > max_abs && (max_abs = abs(a - b))
        r = _gp10_rel(a, b)
        r >= max_rel && (max_rel = r; worst = name)
        @test _gp10_tol(a, b)
    end
    @test sec["pd_hessian"] == true
    @test Float64(sec["polished_gradient_max"]) < 1e-7
    @test sec["q7_matches_unweighted_sd"] == true
    println("WIDE_GAUSS_P10 $tag n=$(length(pairs)) max_abs=$max_abs max_rel=$max_rel worst=$worst")
end

@testset "gllvm_tmb_wide Gaussian d=2,3 on p=10 vs gllvmTMB main" begin
    fx = TOML.parsefile(joinpath(_GP10_DIR, "gllvm_tmb_wide_gauss_p10.toml"))
    @test fx["gllvmtmb_commit"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"

    for tag in ("p10_d2", "p10_d3")
        sec = fx[tag]
        traits = String.(sec["trait_names"])
        p = length(traits)
        d = Int(sec["d"])
        path = joinpath(_GP10_DIR, sec["data_file"])
        @test _gp10_data_sha(path) == sec["data_sha256"]
        Ytu = _gp10_load(path, traits)          # traits × units
        n = size(Ytu, 2)
        @test n == Int(sec["n_units"])
        wide = permutedims(Ytu)                  # units × traits (R layout)
        fit = gllvm_tmb_wide(wide; d = d)
        se = GLLVModels._gaussian_pervar_weighted_se(Ytu, fit, ones(p, n))
        @test se !== nothing
        _gp10_assert(tag, sec, _gp10_pairs(fit, se, sec, p, d))
    end
end
