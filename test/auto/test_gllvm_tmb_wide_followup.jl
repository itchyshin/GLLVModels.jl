# gllvm-parity-tag: miss_gllvmTMB_wide
#
# Follow-up pins for the wide-matrix row. Every quantity below is compared with
# gllvmTMB main (0.9.1, 79f276a56ed3c2c48fadc38c96e6e0feb514a668) using
# fixtures recorded by test/fixtures/gen_gllvm_tmb_wide_followup.R. This test
# does not re-fit R. It calls fitters that already exist; `gllvm_tmb_wide`
# itself still accepts only the complete-data Gaussian default.
#
# Comparator (scorecard): |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|), for loglik,
# coefficients, loadings (as ΛΛ'), unique SDs and standard errors. Nothing is
# loosened. A quantity that does not meet it is not asserted: it is printed
# on a `WIDE_FOLLOWUP` line and diagnosed in the PR.
#
# What is pinned, and against which Julia call
#   gaussian_missing   gllvmTMB_wide(Y_na, d = 2)       fit_gaussian_pervar_gllvm(Y with missing)
#   gaussian_df        gllvmTMB_wide(as.data.frame(Y))  gllvm_tmb_wide(matrix)
#   gaussian_reml      traits(..) unique = FALSE, REML  fit_gaussian_reml
#   poisson_wrow/_wcell  weights = per unit / per cell  fit_poisson_gllvm(weights = ...)
#   binomial_trials    binomial weights = trial counts  fit_binomial_gllvm(N = ...)
#   *_se               sdreport standard errors         confint(fit, Y) / confint_speciescov
#   *_unique           latent() default unique = TRUE   loadings-only fitters, but only because
#                                                       R's fitted sd_B sits on its lower bound
# Not compared (recorded in the fixture, diagnosed in the PR): phylo_vcv, and
# the Gaussian standard errors of the loadings.
using Test
using GLLVModels
using GLLVModels: gllvm_tmb_wide   # internal, not exported
using Distributions: Binomial, Poisson
using LinearAlgebra
using TOML
using SHA
using Statistics: std

const _WFU_DIR = joinpath(@__DIR__, "..", "fixtures")

_wfu_tol(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _wfu_rel(a, b)
    den = max(abs(a), abs(b))
    return den == 0 ? 0.0 : abs(a - b) / den
end

# R write.csv long data (unit, trait, value[, x]) -> traits × units matrix (+ x).
function _wfu_load(path::AbstractString, trait_names::Vector{String})
    rows = Tuple{Int,Int,Float64,Float64}[]
    has_x = false
    open(path) do io
        header = readline(io)
        has_x = header == "\"unit\",\"trait\",\"value\",\"x\""
        has_x || header == "\"unit\",\"trait\",\"value\"" || error("unexpected header in $path")
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            t = findfirst(==(strip(parts[2], '"')), trait_names)
            t === nothing && error("unrecognised trait in $path")
            push!(rows, (parse(Int, strip(parts[1], '"')), t, parse(Float64, parts[3]),
                         has_x ? parse(Float64, parts[4]) : NaN))
        end
    end
    n = maximum(r[1] for r in rows)
    Y = fill(NaN, length(trait_names), n)
    x = fill(NaN, n)
    for (unit, trait, value, xv) in rows
        Y[trait, unit] = value
        has_x && (x[unit] = xv)
    end
    all(isfinite, Y) || error("incomplete response matrix in $path")
    return Y, has_x ? x : nothing
end

_wfu_rowmajor(v, nrow, ncol) = permutedims(reshape(Float64.(v), ncol, nrow))

function _wfu_data(sec)
    path = joinpath(_WFU_DIR, sec["data_file"])
    @test bytes2hex(sha256(read(path))) == sec["data_sha256"]
    return _wfu_load(path, String.(sec["trait_names"]))
end

function _wfu_assert(label::AbstractString, pairs)
    max_abs = 0.0
    max_rel = 0.0
    worst = ""
    for (name, a, b) in pairs
        max_abs = max(max_abs, abs(a - b))
        dr = _wfu_rel(a, b)
        if dr >= max_rel
            max_rel = dr
            worst = name
        end
        @test _wfu_tol(a, b)
    end
    groups = String[]
    for prefix in ("loglik", "criterion", "sigma_eps", "beta", "slope", "sd_B", "LL", "se_beta",
                   "se_slope", "se_lambda")
        sub = [p for p in pairs if p[1] == prefix || startswith(p[1], prefix * "[")]
        isempty(sub) && continue
        push!(groups, "$prefix abs=$(maximum(abs(a - b) for (_, a, b) in sub)) " *
                      "rel=$(maximum(_wfu_rel(a, b) for (_, a, b) in sub))")
    end
    println("WIDE_FOLLOWUP $label n=$(length(pairs)) max_abs=$max_abs max_rel=$max_rel " *
            "worst=$worst | $(join(groups, " | "))")
    return max_abs, max_rel, worst
end

function _wfu_ll_pairs(β, Λ, loglik, sec; label = "loglik", slope = nothing, extra = Tuple{String,Float64,Float64}[])
    p = length(sec["trait_names"])
    d = Int(sec["d"])
    LL = Λ * Λ'
    rL = _wfu_rowmajor(sec["Lambda"], p, d)
    rLL = rL * rL'
    pairs = Tuple{String,Float64,Float64}[(label, loglik, Float64(sec["loglik"]))]
    for i in 1:p
        push!(pairs, ("beta[$i]", β[i], Float64(sec["beta"][i])))
    end
    if slope !== nothing
        for i in 1:p
            push!(pairs, ("slope[$i]", slope[i], Float64(sec["slope"][i])))
        end
    end
    for j in 1:p, i in 1:p
        push!(pairs, ("LL[$i,$j]", LL[i, j], rLL[i, j]))
    end
    append!(pairs, extra)
    return pairs
end

# Wald SE of the trait intercepts implied by a fitted Σ (ΛΛ' + diag(ψ²) + c² I)
# and the observed-cell pattern: SE = sqrt(diag((Σ_s E_o' Σ_oo⁻¹ E_o)⁻¹)). For a
# Gaussian fit β̂ is the GLS solution at the fitted Σ, so the β–Σ cross terms of
# the observed information vanish and this is the β block of R's sdreport.
function _wfu_gls_se(Σ::AbstractMatrix, observed::AbstractMatrix{Bool})
    p, n = size(observed)
    M = zeros(p, p)
    for s in 1:n
        o = findall(@view observed[:, s])
        isempty(o) && continue
        M[o, o] .+= inv(cholesky(Symmetric(Σ[o, o])))
    end
    return sqrt.(diag(inv(Symmetric(M))))
end

function _wfu_gauss_pairs(fit, sec; sigma = true)
    p = length(sec["trait_names"])
    d = Int(sec["d"])
    rL = _wfu_rowmajor(sec["Lambda"], p, d)
    LL = fit.Λ * fit.Λ'
    rLL = rL * rL'
    pairs = Tuple{String,Float64,Float64}[("loglik", fit.loglik, Float64(sec["loglik"]))]
    sigma && push!(pairs, ("sigma_eps", fit.fixed_residual_sd, Float64(sec["sigma_eps_fixed"])))
    for i in eachindex(fit.β)
        push!(pairs, ("beta[$i]", fit.β[i], Float64(sec["beta"][i])))
    end
    sdB = sqrt.(fit.ψ²)
    for i in eachindex(sdB)
        push!(pairs, ("sd_B[$i]", sdB[i], Float64(sec["sd_B"][i])))
    end
    for j in 1:p, i in 1:p
        push!(pairs, ("LL[$i,$j]", LL[i, j], rLL[i, j]))
    end
    return pairs
end

function _wfu_se_pairs(ci, sec; p, with_slope)
    pairs = Tuple{String,Float64,Float64}[]
    rse = Float64.(sec["se_b_fix"])
    rlam = Float64.(sec["se_theta_rr"])
    bi = findall(t -> startswith(t, "beta["), ci.term)
    li = findall(t -> startswith(t, "Lambda["), ci.term)
    @test length(bi) == p
    @test length(li) == length(rlam)
    for t in 1:p
        push!(pairs, ("se_beta[$t]", ci.se[bi[t]], rse[t]))
    end
    if with_slope
        si = findall(t -> startswith(t, "B["), ci.term)
        @test length(si) == p
        for t in 1:p
            push!(pairs, ("se_slope[$t]", ci.se[si[t]], rse[p + t]))
        end
    end
    for k in eachindex(rlam)
        push!(pairs, ("se_lambda[$k]", ci.se[li[k]], rlam[k]))
    end
    return pairs
end

const _WFU_FX = TOML.parsefile(joinpath(_WFU_DIR, "gllvm_tmb_wide_followup.toml"))

@testset "wide follow-up fixture provenance" begin
    @test _WFU_FX["gllvmtmb_commit"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    @test _WFU_FX["gllvmtmb_version"] == "0.9.1"
    for name in ("gaussian_missing", "gaussian_df", "gaussian_reml", "poisson_wrow", "poisson_wcell",
                 "binomial_trials", "poisson_se", "poisson_cov_se", "binomial_se", "binomial_cov_se",
                 "poisson_unique", "binomial_unique", "poisson_wide_default", "binomial_wide_default")
        sec = _WFU_FX[name]
        @test sec["pd_hessian"] === true
        @test isfinite(Float64(sec["loglik"]))
    end
    # nlminb stops at "false convergence (8)" only on the missing-cell series, and
    # that fixture is the polished point (free gradient below 1e-7).
    for (name, sec) in _WFU_FX
        sec isa AbstractDict || continue
        name == "gaussian_missing" && continue
        @test sec["nlminb_code"] == 0
    end
    gm = _WFU_FX["gaussian_missing"]
    @test gm["nlminb_code"] == 1
    @test Float64(gm["polished_gradient_max"]) < 1e-7
end

@testset "gaussian_missing: gllvmTMB_wide(Y_na, d = 2) vs fit_gaussian_pervar_gllvm" begin
    sec = _WFU_FX["gaussian_missing"]
    Y, _ = _wfu_data(sec)                      # 6 × 200
    p, n = size(Y)
    @test n == sec["n_units"]
    na = Int.(sec["na_cells"])                 # column-major over the 200 × 6 wide matrix
    wide = permutedims(Y)
    obs_wide = trues(n, p)
    obs_wide[na] .= false
    @test count(obs_wide) == sec["n_observed"]
    Ym = Matrix{Union{Missing,Float64}}(permutedims(wide))
    for k in na
        Ym[cld(k, n), mod1(k, n)] = missing
    end
    # R: sd over the observed stacked responses (stats::sd(na.rm = TRUE)).
    c = max(1e-3 * std(wide[obs_wide]), 1e-6)
    @test _wfu_tol(c, Float64(sec["sigma_eps_fixed"]))
    fit = fit_gaussian_pervar_gllvm(Ym; K = 2, fixed_residual_sd = c)
    @test fit.converged
    pairs = _wfu_gauss_pairs(fit, sec)
    Σ = fit.Λ * fit.Λ' + Diagonal(fit.ψ²) + c^2 * I
    _wfu_assert("gaussian_missing", pairs)

    # Report only, not asserted. With missing cells the β–(Λ, ψ) cross terms of the
    # observed information no longer vanish at the GLS solution, so the
    # expected-information SE below is not R's observed-Hessian SE. Measured
    # difference goes to the PR (DECISIONS).
    se = _wfu_gls_se(Σ, permutedims(obs_wide))
    rse = Float64.(sec["se_beta"])
    println("WIDE_FOLLOWUP gaussian_missing se_beta (report only, not asserted) " *
            "max_abs=$(maximum(abs.(se .- rse))) max_rel=$(maximum(abs.(se .- rse) ./ max.(abs.(se), abs.(rse))))")

    # An explicit mask on the filled matrix is the same fit.
    Yz = replace(Ym, missing => 0.0)
    fitm = fit_gaussian_pervar_gllvm(Matrix{Float64}(Yz); K = 2, mask = permutedims(obs_wide),
                                     fixed_residual_sd = c)
    @test fitm.loglik ≈ fit.loglik rtol = 1e-8
    # gllvm_tmb_wide keeps refusing missing cells: the cells are not silently dropped.
    Wm = Matrix{Union{Missing,Float64}}(wide)
    Wm[na] .= missing
    @test_throws ArgumentError gllvm_tmb_wide(Wm; d = 2)
end

@testset "gaussian_df: gllvmTMB_wide(as.data.frame(Y), d = 2) vs gllvm_tmb_wide" begin
    sec = _WFU_FX["gaussian_df"]
    Y, _ = _wfu_data(sec)
    fit = gllvm_tmb_wide(permutedims(Y); d = 2)
    @test fit.converged
    pairs = _wfu_gauss_pairs(fit, sec)
    c = fit.fixed_residual_sd
    Σ = fit.Λ * fit.Λ' + Diagonal(fit.ψ²) + c^2 * I
    se = _wfu_gls_se(Σ, trues(size(Y)))
    for t in eachindex(se)
        push!(pairs, ("se_beta[$t]", se[t], Float64(sec["se_beta"][t])))
    end
    _wfu_assert("gaussian_df", pairs)
end

@testset "gaussian_reml: traits() unique = FALSE, REML = TRUE vs fit_gaussian_reml" begin
    sec = _WFU_FX["gaussian_reml"]
    Y, _ = _wfu_data(sec)
    p, n = size(Y)
    X = zeros(p, n, p)
    for t in 1:p
        X[t, :, t] .= 1
    end
    fit = fit_gaussian_reml(Y, X; K = 2)
    @test fit.converged
    rL = _wfu_rowmajor(sec["Lambda"], p, 2)
    LL = fit.Λ * fit.Λ'
    pairs = Tuple{String,Float64,Float64}[
        ("loglik", fit.reml_loglik, Float64(sec["loglik"])),
        ("sigma_eps", fit.σ_eps, Float64(sec["sigma_eps"]))]
    for i in 1:p
        push!(pairs, ("beta[$i]", fit.β[i], Float64(sec["beta"][i])))
    end
    for j in 1:p, i in 1:p
        push!(pairs, ("LL[$i,$j]", LL[i, j], (rL * rL')[i, j]))
    end
    _wfu_assert("gaussian_reml", pairs)
end

@testset "weights: Poisson per-unit and per-cell, binomial trial counts" begin
    for (name, kind) in (("poisson_wrow", "unit"), ("poisson_wcell", "cell"))
        sec = _WFU_FX[name]
        Y, _ = _wfu_data(sec)
        p, n = size(Y)
        Yi = Int.(Y)
        @test sec["weights_kind"] == kind
        w = kind == "unit" ? Float64.(sec["weights_row_major"]) :
            permutedims(_wfu_rowmajor(sec["weights_row_major"], n, p))
        kind == "unit" && @test length(w) == n
        fit = fit_poisson_gllvm(Yi; K = 1, weights = w)
        @test fit.converged
        # R reports the weighted criterion as -fit$opt$objective; logLik() is undefined there.
        _wfu_assert(name, _wfu_ll_pairs(fit.β, fit.Λ, fit.loglik, sec; label = "criterion"))
    end

    sec = _WFU_FX["binomial_trials"]
    Y, _ = _wfu_data(sec)
    p, n = size(Y)
    Nm = Int.(permutedims(_wfu_rowmajor(sec["weights_row_major"], n, p)))
    @test all(Y .<= Nm)
    fit = fit_binomial_gllvm(Int.(Y); K = 1, N = Nm)
    @test fit.converged
    _wfu_assert("binomial_trials", _wfu_ll_pairs(fit.β, fit.Λ, fit.loglik, sec))
end

@testset "standard errors: Poisson and binomial, with and without a slope" begin
    for (name, fam) in (("poisson_se", :poisson), ("binomial_se", :binomial))
        sec = _WFU_FX[name]
        Y, _ = _wfu_data(sec)
        Yi = Int.(Y)
        fit = fam === :poisson ? fit_poisson_gllvm(Yi; K = 1) : fit_binomial_gllvm(Yi; K = 1)
        @test fit.converged
        ci = confint(fit, Yi; method = :wald)
        @test ci.pd_hessian
        _wfu_assert(name, vcat(_wfu_ll_pairs(fit.β, fit.Λ, fit.loglik, sec),
                               _wfu_se_pairs(ci, sec; p = size(Y, 1), with_slope = false)))
    end
    for (name, fam) in (("poisson_cov_se", Poisson()), ("binomial_cov_se", Binomial()))
        sec = _WFU_FX[name]
        Y, x = _wfu_data(sec)
        p, n = size(Y)
        Yi = Int.(Y)
        X = reshape(repeat(x', p), p, n, 1)
        fit = fit_gllvm_speciescov(Yi; family = fam, X = X, K = 1)
        @test fit.converged
        ci = confint_speciescov(fit, Yi, X)
        @test ci.pd_hessian
        _wfu_assert(name, vcat(_wfu_ll_pairs(fit.β, fit.Λ, fit.loglik, sec; slope = vec(fit.B)),
                               _wfu_se_pairs(ci, sec; p = p, with_slope = true)))
    end
end

# gllvmTMB_wide(family = poisson()) and latent()'s default unique = TRUE fit a
# per-trait unique variance. On these two datasets R's sd_B ends on its lower
# bound (about 1e-6), so the R model equals the loadings-only one and the same
# loglik is reached. The guard below is what makes the comparison legitimate;
# on data with a real unique variance Julia's loadings-only fit is a different
# model and this pin would not apply.
@testset "unique = TRUE counts at the sd_B boundary vs loadings-only fitters" begin
    for (name, base, fam) in (("poisson_unique", "poisson_se", :poisson),
                              ("poisson_wide_default", "poisson_se", :poisson),
                              ("binomial_unique", "binomial_se", :binomial),
                              ("binomial_wide_default", "binomial_se", :binomial))
        sec = _WFU_FX[name]
        @test maximum(Float64.(sec["sd_B"])) < 1e-4
        bsec = _WFU_FX[base]
        Y, _ = _wfu_data(bsec)
        Yi = Int.(Y)
        fit = fam === :poisson ? fit_poisson_gllvm(Yi; K = 1) : fit_binomial_gllvm(Yi; K = 1)
        @test fit.converged
        p = size(Y, 1)
        rL = _wfu_rowmajor(sec["Lambda"], p, 1)
        LL = fit.Λ * fit.Λ'
        pairs = Tuple{String,Float64,Float64}[("loglik", fit.loglik, Float64(sec["loglik"]))]
        for i in 1:p
            push!(pairs, ("beta[$i]", fit.β[i], Float64(sec["beta"][i])))
        end
        for j in 1:p, i in 1:p
            push!(pairs, ("LL[$i,$j]", LL[i, j], (rL * rL')[i, j]))
        end
        _wfu_assert(name, pairs)
    end
end
