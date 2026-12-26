# gllvm-parity-tag: cov_gaussian_weights
#
# Row cov_gaussian_weights: weighted Gaussian GLLVM against gllvmTMB, without logLik().
#
# WHAT IS CHECKED, AND WHERE IT RUNS
#   1. Definition (runs everywhere). gllvmTMB 0.8.0 reads `weights` as a likelihood
#      multiplier: the conditional observation log-density is multiplied by the weight
#      and the priors on the latent factors and the unique effects are not. It is not a
#      precision weight. Two checks, both from recorded gllvmTMB output and plain Julia:
#        a. free-sigma fixed-effects fit: gllvmTMB's sigma_eps^2 equals
#           sum(w r^2) / sum(w), not sum(w r^2) / N;
#        b. wide fits: gllvmTMB's -opt$objective equals a closed-form weighted marginal
#           computed here from gllvmTMB's own optimum, including the weight constant.
#      With sigma fixed (the wide route), precision and multiplier weights give the SAME
#      estimates and standard errors and differ only by a constant in the objective, so
#      estimate parity alone cannot tell them apart. Check 1b can.
#      Checks 1a and 1b call no GLLVModels code. They compare gllvmTMB's recorded numbers
#      to arithmetic done in this file. They are evidence about gllvmTMB's weight
#      definition only and would pass even if the Julia package were wrong. On a base
#      without the Julia weighted fit this row is therefore NOT covered: the only Julia-side
#      behaviour pinned is the refusal in check 2, and the Julia comparison is a recorded skip.
#   2. Refusal pin (runs everywhere). On this base, fit_gllvm refuses weights for Normal.
#      This pin is deliberately brittle. It will fail when someone adds weights to the
#      fit_gllvm Normal route. That is the intended signal: update the pin to a parity check
#      for that route, do not delete this file.
#   3. Estimate and SE parity (runs only where the Julia weighted Gaussian wide fit exists,
#      i.e. `gllvm_tmb_wide` accepts `weights`). Compared: loglik (the weighted objective),
#      trait intercepts, Lambda Lambda', sd_B = sqrt(psi^2), and the observed-information
#      SEs of the intercepts, of log(sd_B) and of the packed loadings. Where the fit does
#      not exist the block is a recorded `@test_skip`, not a silent pass. If the fit exists
#      but the weighted SE helper does not (for example after a rename), the test FAILS.
#      Limit: Julia fixes sigma_eps (about 1.4e-3 here), so the weight enters estimates and
#      SEs only through sigma^2 / w, about 1e-5, below the 1e-4 comparator. The estimate and
#      SE rows therefore would likely not catch a Julia fit that ignored the weights in the
#      variance (inference, not measured). Only the loglik line and check 1b see the weight
#      definition. A weighted Julia fit with free or larger sigma would be needed to test
#      weights in estimates; none exists.
#
# PROVENANCE
#   R generator : test/fixtures/parity_cov_gaussian_weights/gen_gauss_weights.R
#   R values    : test/fixtures/parity_cov_gaussian_weights/gauss_weights.toml
#   Data        : gauss_weights_Y.csv, n = 60 units x p = 6 traits (SHA-256 pinned in the toml)
#   gllvmTMB    : 0.8.0, criterion -opt$objective, optimum polished to gradient < 1e-8.
#   gllvmTMB warns that Wald uncertainty is not validated for weighted fits. The SEs here
#   are the observed information of the weighted objective on both sides; they are
#   compared as numbers, not as valid interval widths.
using Test
using GLLVModels
using LinearAlgebra
using TOML
using SHA

const _CGW_DIR = joinpath(@__DIR__, "..", "fixtures", "parity_cov_gaussian_weights")

# Scorecard comparator.
_cgw_tol(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_cgw_rowmajor(v, nrow, ncol) = permutedims(reshape(Float64.(v), ncol, nrow))

function _cgw_load(path)
    lines = filter(!isempty, readlines(path))
    rows = [parse.(Float64, split(l, ",")) for l in lines[2:end]]
    return permutedims(reduce(hcat, rows))   # n x p
end

# Weighted Gaussian wide marginal. Cell likelihood: w * log N(y; eta, sigma^2).
# Integrating the N(0, I) factors and the N(0, sd_B^2) unique effects gives, per unit,
# N(y; beta, Lambda Lambda' + diag(sd_B^2 + sigma^2 / w)) plus the constant
# -(w - 1) / 2 * log(2 pi sigma^2) - log(w) / 2 per cell. A zero weight drops the cell.
# `precision = true` drops that constant: the objective if weights were precision weights.
function _cgw_objective(Y, W, β, Λ, sdB, σ; precision = false)
    n, p = size(Y)
    total = 0.0
    for i in 1:n
        o = findall(>(0), view(W, i, :))
        isempty(o) && continue
        S = Λ[o, :] * Λ[o, :]' + Diagonal(sdB[o] .^ 2 .+ σ^2 ./ W[i, o])
        F = cholesky(Symmetric(S))
        r = Y[i, o] .- β[o]
        total += -0.5 * (length(o) * log(2π) + logdet(F) + dot(r, F \ r))
        if !precision
            for t in o
                w = W[i, t]
                total += -0.5 * (w - 1) * log(2π * σ^2) - 0.5 * log(w)
            end
        end
    end
    return total
end

function _cgw_weights(sec, n, p)
    v = Float64.(sec["weights"])
    sec["kind"] == "cell" && return _cgw_rowmajor(v, n, p)
    sec["kind"] == "row" && return repeat(reshape(v, n, 1), 1, p)
    return fill(v[1], n, p)
end

const _CGW_FX = TOML.parsefile(joinpath(_CGW_DIR, "gauss_weights.toml"))
const _CGW_DATA = joinpath(_CGW_DIR, _CGW_FX["data_file"])
const _CGW_N = Int(_CGW_FX["n"])
const _CGW_P = Int(_CGW_FX["p"])
const _CGW_CASES = ("row_d1", "cell_d2", "scalar_d1")

@testset "fixture integrity" begin
    @test bytes2hex(sha256(read(_CGW_DATA))) == _CGW_FX["data_sha256"]
    Y = _cgw_load(_CGW_DATA)
    @test size(Y) == (_CGW_N, _CGW_P)
    @test _CGW_FX["gllvmtmb_version"] == "0.8.0"
    for tag in _CGW_CASES
        sec = _CGW_FX[tag]
        @test sec["pd_hessian"] == true
        @test Float64(sec["polished_gradient_max"]) < 1e-7
    end
    @test count(==(0.0), _cgw_weights(_CGW_FX["cell_d2"], _CGW_N, _CGW_P)) > 0  # zero-weight cells present
end

@testset "definition: free-sigma fit gives sum(w r^2) / sum(w)" begin
    Y = _cgw_load(_CGW_DATA)
    sec = _CGW_FX["probe_free_sigma"]
    w = Float64.(sec["weights"])
    W = repeat(reshape(w, :, 1), 1, _CGW_P)
    μ = [sum(W[:, j] .* Y[:, j]) / sum(W[:, j]) for j in 1:_CGW_P]
    ssw = sum(W[i, j] * (Y[i, j] - μ[j])^2 for i in 1:_CGW_N, j in 1:_CGW_P)
    s2_mult = ssw / sum(W)
    s2_prec = ssw / (_CGW_N * _CGW_P)
    s2_r = Float64(sec["sigma_eps"])^2
    @test abs(s2_r - s2_mult) / s2_mult < 1e-6
    @test abs(s2_r - s2_prec) / s2_prec > 0.5     # the precision-weight reading is far away
end

@testset "definition: gllvmTMB objective is the weighted marginal ($tag)" for tag in _CGW_CASES
    Y = _cgw_load(_CGW_DATA)
    sec = _CGW_FX[tag]
    d = Int(sec["d"])
    W = _cgw_weights(sec, _CGW_N, _CGW_P)
    β = Float64.(sec["beta"])
    Λ = _cgw_rowmajor(sec["Lambda"], _CGW_P, d)
    sdB = Float64.(sec["sd_B"])
    σ = Float64(sec["sigma_eps_fixed"])
    obj = _cgw_objective(Y, W, β, Λ, sdB, σ)
    @test abs(obj - Float64(sec["loglik"])) <= 1e-7 + 1e-9 * abs(obj)
    # Negative controls: precision weights, and ignoring the weights, are not this objective.
    @test abs(_cgw_objective(Y, W, β, Λ, sdB, σ; precision = true) - Float64(sec["loglik"])) > 1.0
    @test abs(_cgw_objective(Y, ones(_CGW_N, _CGW_P), β, Λ, sdB, σ) - Float64(sec["loglik"])) > 1.0
end

@testset "fit_gllvm refuses Gaussian weights on this base" begin
    Y = permutedims(_cgw_load(_CGW_DATA))
    for w in (2.0, fill(1.5, _CGW_N))
        err = try
            fit_gllvm(Y; family = GLLVModels.Normal(), K = 1, weights = w)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("weights are not supported for family Normal", sprint(showerror, err))
    end
end

function _cgw_parity(tag)
    sec = _CGW_FX[tag]
    Ytu = _cgw_load(_CGW_DATA)               # n x p
    n, p = size(Ytu)
    d = Int(sec["d"])
    W = _cgw_weights(sec, n, p)
    wide_w = sec["kind"] == "cell" ? W : sec["kind"] == "row" ? Float64.(sec["weights"]) : Float64(sec["weights"][1])
    fit = gllvm_tmb_wide(Ytu; d = d, weights = wide_w)
    @test fit.converged
    rL = _cgw_rowmajor(sec["Lambda"], p, d)
    LL = fit.Λ * fit.Λ'
    rLL = rL * rL'
    pairs = Tuple{String,Float64,Float64}[
        ("loglik", fit.loglik, Float64(sec["loglik"])),
        ("sigma_eps", fit.fixed_residual_sd, Float64(sec["sigma_eps_fixed"]))]
    for t in 1:p
        push!(pairs, ("beta[$t]", fit.β[t], Float64(sec["beta"][t])))
        push!(pairs, ("sd_B[$t]", sqrt(fit.ψ²[t]), Float64(sec["sd_B"][t])))
    end
    for j in 1:p, i in 1:p
        push!(pairs, ("LL[$i,$j]", LL[i, j], rLL[i, j]))
    end
    if !isdefined(GLLVModels, :_gaussian_pervar_weighted_se)
        # The weighted fit exists, so the SE helper must too. Fail rather than drop SE rows.
        @test isdefined(GLLVModels, :_gaussian_pervar_weighted_se)
    else
        se = GLLVModels._gaussian_pervar_weighted_se(permutedims(Ytu), fit, permutedims(W))
        @test se !== nothing
        if se !== nothing
            @test length(se.se_lambda) == length(sec["se_lambda"])
            for t in 1:p
                push!(pairs, ("se_beta[$t]", se.se_beta[t], Float64(sec["se_beta"][t])))
                push!(pairs, ("se_log_sd[$t]", se.se_log_sd[t], Float64(sec["se_log_sd"][t])))
            end
            for k in eachindex(se.se_lambda)
                push!(pairs, ("se_lambda[$k]", se.se_lambda[k], Float64(sec["se_lambda"][k])))
            end
        end
    end
    max_abs = 0.0; max_rel = 0.0; worst = ""
    for (name, a, b) in pairs
        da = abs(a - b)
        dr = da / max(abs(a), abs(b), eps())
        max_abs = max(max_abs, da)
        dr >= max_rel && (max_rel = dr; worst = name)
        @test _cgw_tol(a, b)
    end
    println("COV_GAUSSIAN_WEIGHTS $tag n=$(length(pairs)) max_abs=$(max_abs) max_rel=$(max_rel) worst=$(worst)")
    return nothing
end

@testset "weighted Gaussian wide fit vs gllvmTMB 0.8.0 ($tag)" for tag in _CGW_CASES
    if isdefined(GLLVModels, :gllvm_tmb_wide)
        _cgw_parity(tag)
    else
        @test_skip false   # no Julia weighted Gaussian fit on this base
    end
end
