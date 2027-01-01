# gllvm-parity-tag: miss_gllvmTMB_wide
#
# Numeric pin of gllvm_tmb_wide, the Julia wide-matrix front end, against R's
# gllvmTMB_wide(Y, d = 2) on the committed Gaussian fixture.
#
# PROVENANCE
#   R generator : test/fixtures/gen_namespace_gaussian_w1_p1.R
#   R call      : gllvmTMB_wide(Y, d = 2, control = ctl)
#                 Y is 200 units × 6 traits (rownames site1.., colnames t1..t6)
#   R values    : test/fixtures/ns_gauss_w1_p1.toml section [wide]
#   R data      : test/fixtures/ns_gauss_p1_data.csv (long: unit, trait, value)
#   gllvmTMB    : 0.7.1 at 9539352f66f2db2cc26b1c393e67212a359b60c9
#   The generator asserts nlminb convergence 0 and a positive-definite Hessian.
#   Current gllvmTMB main (79f276a56) still builds
#   value ~ 0 + trait + latent(0 + trait | site, d = d) and still fixes
#   sigma_eps by the Q7 rule max(1e-3 * sd(y), 1e-6) (R/fit-multi.R).
#   This test does not re-fit R. It reads those recorded values.
#
# Comparator (scorecard): |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).
# Quantities: loglik, trait intercepts, ΛΛ' (rotation-invariant), unique SDs
# sd_B = sqrt(ψ²), and the Q7 residual. Standard errors are not on
# GaussianPerVarFit, so they are not asserted.
#
# The long CSV is traits-in-rows once loaded (package layout). gllvm_tmb_wide
# takes the transpose, which is the units × traits matrix R was given.
using Test
using GLLVModels
using GLLVModels: gllvm_tmb_wide   # internal, not exported
using Distributions: Binomial, Poisson
using LinearAlgebra
using TOML
using SHA
using Statistics: std

const _WTWP_DIR = joinpath(@__DIR__, "..", "fixtures")

# R's write.csv long data (unit, trait, value) -> traits × units matrix.
function _wtwp_load_long(path::AbstractString, trait_names::Vector{String}, n::Integer)
    Y = fill(NaN, length(trait_names), n)
    open(path) do io
        readline(io) == "\"unit\",\"trait\",\"value\"" || error("unexpected header in $path")
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            t = findfirst(==(strip(parts[2], '"')), trait_names)
            t === nothing && error("unrecognised trait in $path")
            Y[t, parse(Int, strip(parts[1], '"'))] = parse(Float64, parts[3])
        end
    end
    return Y
end

# Row-major vector, as written by the R generator's rowmajor(), back to a matrix.
_wtwp_rowmajor(v, nrow, ncol) = permutedims(reshape(Float64.(v), ncol, nrow))

_wtwp_tol(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _wtwp_rel(a, b)
    den = max(abs(a), abs(b))
    return den == 0 ? 0.0 : abs(a - b) / den
end

@testset "gllvm_tmb_wide refusals" begin
    Y = [1.0 2.0; 3.0 4.0; 5.0 6.0]   # 3 units × 2 traits
    @test_throws ArgumentError gllvm_tmb_wide(Y; d = 0)
    @test_throws ArgumentError gllvm_tmb_wide(Y; d = -1)
    @test_throws ArgumentError gllvm_tmb_wide(Y; d = 1.5)
    @test_throws ArgumentError gllvm_tmb_wide(Y; d = true)
    @test !(:gllvm_tmb_wide in names(GLLVModels))
    @test !(:gllvmTMB_wide in names(GLLVModels))
    @test_throws ArgumentError gllvm_tmb_wide(Y; family = Poisson())
    @test_throws ArgumentError gllvm_tmb_wide(Y; X = nothing)
    @test_throws ArgumentError gllvm_tmb_wide(Y; REML = false)
end

@testset "gllvm_tmb_wide: missing, non-finite, short data" begin
    Ym = Matrix{Union{Missing,Float64}}([1.0 2.0; 3.0 missing; 5.0 6.0])
    @test_throws ArgumentError gllvm_tmb_wide(Ym; d = 1)
    Yn = [1.0 2.0; NaN 4.0; 5.0 6.0]
    @test_throws ArgumentError gllvm_tmb_wide(Yn; d = 1)
    @test_throws ArgumentError gllvm_tmb_wide(reshape([1.0, 2.0], 1, 2); d = 1)  # one unit
end

@testset "gllvm_tmb_wide matches fit_gaussian_pervar_gllvm on the transpose" begin
    # Deterministic traits × units matrix. The wide call passes units × traits.
    p, n = 4, 24
    loads = [0.8, -0.4, 0.6, 0.2]
    scores = [sin(0.3 * s) for s in 1:n]
    Y = loads * scores' .+ 0.2 .* [cos(0.15 * t * s) for t in 1:p, s in 1:n]
    wide = permutedims(Y)
    @test size(wide) == (n, p)
    c = max(1e-3 * minimum(std(col) for col in eachcol(wide)), 1e-6)
    direct = fit_gaussian_pervar_gllvm(Y; K = 1, fixed_residual_sd = c)
    wrapped = gllvm_tmb_wide(wide; d = 1)
    @test wrapped isa GaussianPerVarFit
    # The latent variable explains trait 1 completely (a Heywood case), so its unique
    # variance ends at zero and both routes say not converged (refs #736).
    @test !wrapped.converged && !direct.converged
    @test wrapped.fixed_residual_sd == c
    @test wrapped.loglik == direct.loglik
    @test wrapped.β == direct.β
    @test wrapped.Λ == direct.Λ
    @test wrapped.ψ² == direct.ψ²
end

@testset "gllvm_tmb_wide vs gllvmTMB_wide (Gaussian, d = 2)" begin
    fxp = joinpath(_WTWP_DIR, "ns_gauss_w1_p1.toml")
    fx = TOML.parsefile(fxp)
    @test fx["gllvmtmb_commit"] == "9539352f66f2db2cc26b1c393e67212a359b60c9"
    dp = joinpath(_WTWP_DIR, fx["data_file"])
    @test bytes2hex(sha256(read(dp))) == fx["data_sha256"]
    p, n = Int(fx["p"]), Int(fx["n"])
    Y_traits_units = _wtwp_load_long(dp, String.(fx["trait_names"]), n)
    @test all(isfinite, Y_traits_units)
    wide = permutedims(Y_traits_units)          # units × traits, the matrix R fitted
    @test size(wide) == (n, p)

    w = fx["wide"]
    @test w["call"] == "gllvmTMB_wide(Y, d = 2)"
    @test w["converged"] && w["pd_hessian"]
    r_beta = Float64.(w["beta"])
    r_L = _wtwp_rowmajor(w["Lambda"], p, 2)
    r_sdB = Float64.(w["sd_B"])
    r_ll = Float64(w["loglik"])
    r_c = Float64(w["sigma_eps_fixed"])
    c = max(1e-3 * std(vec(wide)), 1e-6)
    @test isapprox(c, r_c; atol = 1e-15, rtol = 0)

    fit = gllvm_tmb_wide(wide; d = 2)
    @test fit.converged
    @test fit.fixed_residual_sd == c
    LL = fit.Λ * fit.Λ'
    rLL = r_L * r_L'
    sdB = sqrt.(fit.ψ²)

    pairs = Tuple{String,Float64,Float64}[]
    push!(pairs, ("loglik", fit.loglik, r_ll))
    push!(pairs, ("sigma_eps", fit.fixed_residual_sd, r_c))
    for t in 1:p
        push!(pairs, ("beta[$t]", fit.β[t], r_beta[t]))
        push!(pairs, ("sd_B[$t]", sdB[t], r_sdB[t]))
    end
    for j in 1:p, i in 1:p
        push!(pairs, ("LL[$i,$j]", LL[i, j], rLL[i, j]))
    end

    max_abs = 0.0
    max_rel = 0.0
    worst = ""
    for (name, a, b) in pairs
        da = abs(a - b)
        dr = _wtwp_rel(a, b)
        if da > max_abs
            max_abs = da
        end
        if dr >= max_rel
            max_rel = dr
            worst = name
        end
        @test _wtwp_tol(a, b)
    end
    function _group(prefix)
        sub = [p for p in pairs if startswith(p[1], prefix)]
        ga = maximum(abs(a - b) for (_, a, b) in sub)
        gr = maximum(_wtwp_rel(a, b) for (_, a, b) in sub)
        return ga, gr
    end
    parts = ["loglik", "sigma_eps", "beta", "sd_B", "LL"]
    detail = join(["$name abs=$( _group(name)[1] ) rel=$( _group(name)[2] )" for name in parts], " | ")
    println("WIDE_PARITY n=$(length(pairs)) max_abs=$(max_abs) max_rel=$(max_rel) worst=$(worst) | $detail")
end

# Long CSV (unit, trait, value[, x]) -> traits × units matrix, and the unit covariate
# when the file has an x column. x is constant within a unit.
function _wtwp_load_series(path::AbstractString, trait_names::Vector{String})
    header = open(readline, path)
    has_x = header == "\"unit\",\"trait\",\"value\",\"x\""
    header in ("\"unit\",\"trait\",\"value\"", "\"unit\",\"trait\",\"value\",\"x\"") ||
        error("unexpected header in $path")
    rows = Tuple{Int,Int,Float64,Float64}[]
    open(path) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            t = findfirst(==(strip(parts[2], '"')), trait_names)
            t === nothing && error("unrecognised trait in $path")
            x = has_x ? parse(Float64, parts[4]) : NaN
            push!(rows, (parse(Int, strip(parts[1], '"')), t, parse(Float64, parts[3]), x))
        end
    end
    n = maximum(r[1] for r in rows)
    Y = fill(NaN, length(trait_names), n)
    x = has_x ? fill(NaN, n) : Float64[]
    for (unit, trait, value, xv) in rows
        Y[trait, unit] = value
        if has_x
            if isnan(x[unit])
                x[unit] = xv
            elseif x[unit] != xv
                error("covariate x changes within unit $unit in $path")
            end
        end
    end
    all(isfinite, Y) || error("incomplete response matrix in $path")
    has_x && (all(isfinite, x) || error("incomplete covariate in $path"))
    return Y, has_x ? x : nothing
end

# Trait intercepts in columns 1:p and trait-specific slopes on `x` in columns p+1:2p.
# This is the complete-mean design for `0 + trait + (0 + trait):x`.
function _wtwp_intercept_slope_design(x::AbstractVector, p::Integer)
    n = length(x)
    X = zeros(p, n, 2p)
    for t in 1:p
        X[t, :, t] .= 1
        X[t, :, p + t] .= x
    end
    return X
end

function _wtwp_assert(label::AbstractString, pairs)
    max_abs = 0.0
    max_rel = 0.0
    worst = ""
    for (name, a, b) in pairs
        da = abs(a - b)
        dr = _wtwp_rel(a, b)
        da > max_abs && (max_abs = da)
        if dr >= max_rel
            max_rel = dr
            worst = name
        end
        @test _wtwp_tol(a, b)
    end
    groups = String[]
    for prefix in ("loglik", "sigma_eps", "beta", "slope", "sd_B", "LL")
        sub = [p for p in pairs if p[1] == prefix || startswith(p[1], prefix * "[")]
        isempty(sub) && continue
        ga = maximum(abs(a - b) for (_, a, b) in sub)
        gr = maximum(_wtwp_rel(a, b) for (_, a, b) in sub)
        push!(groups, "$prefix abs=$ga rel=$gr")
    end
    detail = join(groups, " | ")
    println("WIDE_PARITY $label n=$(length(pairs)) max_abs=$(max_abs) max_rel=$(max_rel) worst=$(worst) | $detail")
    return max_abs, max_rel, worst
end

function _wtwp_gauss_pairs(fit, sec)
    p = length(sec["trait_names"])
    d = Int(sec["d"])
    rL = _wtwp_rowmajor(sec["Lambda"], p, d)
    LL = fit.Λ * fit.Λ'
    rLL = rL * rL'
    rβ = Float64.(sec["beta"])
    rsd = Float64.(sec["sd_B"])
    length(fit.β) == length(rβ) || error("$(sec["call"]): β length $(length(fit.β)) != $(length(rβ))")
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
    return pairs
end

function _wtwp_count_pairs(β, Λ, loglik, sec; slope = nothing)
    p = length(sec["trait_names"])
    d = Int(sec["d"])
    rL = _wtwp_rowmajor(sec["Lambda"], p, d)
    LL = Λ * Λ'
    rLL = rL * rL'
    rβ = Float64.(sec["beta"])
    pairs = Tuple{String,Float64,Float64}[]
    push!(pairs, ("loglik", loglik, Float64(sec["loglik"])))
    for i in 1:p
        push!(pairs, ("beta[$i]", β[i], rβ[i]))
    end
    if slope !== nothing
        rs = Float64.(sec["slope"])
        for i in 1:p
            push!(pairs, ("slope[$i]", slope[i], rs[i]))
        end
    end
    for j in 1:p, i in 1:p
        push!(pairs, ("LL[$i,$j]", LL[i, j], rLL[i, j]))
    end
    return pairs
end

# gllvmTMB main (0.9.1), not the 0.7.1 fixture above. traits() expands to the
# same stacked model as gllvmTMB_wide. Poisson and binomial are the loadings-only
# model (unique = FALSE): Julia's fitters do not carry latent()'s default
# unique variance, and gllvm_tmb_wide still refuses those arguments.
@testset "gllvmTMB main: wide, traits(), covariates, Poisson, binomial" begin
    fxp = joinpath(_WTWP_DIR, "gllvm_tmb_wide_main.toml")
    fx = TOML.parsefile(fxp)
    @test fx["gllvmtmb_commit"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    @test fx["gllvmtmb_version"] == "0.9.1"

    gw = fx["gaussian_wide"]
    gt = fx["gaussian_traits"]
    @test gw["data_sha256"] == gt["data_sha256"]
    Y6 = _wtwp_load_long(joinpath(_WTWP_DIR, gw["data_file"]), String.(gw["trait_names"]), 200)
    wide6 = permutedims(Y6)
    c6 = max(1e-3 * std(vec(wide6)), 1e-6)
    @test isapprox(c6, Float64(gw["sigma_eps_fixed"]); atol = 1e-15, rtol = 0)
    @test isapprox(c6, Float64(gt["sigma_eps_fixed"]); atol = 1e-15, rtol = 0)
    fit6 = gllvm_tmb_wide(wide6; d = 2)
    @test fit6.converged
    _wtwp_assert("gaussian_wide", _wtwp_gauss_pairs(fit6, gw))
    _wtwp_assert("gaussian_traits", _wtwp_gauss_pairs(fit6, gt))

    gcw = fx["gaussian_cov_wide"]
    gct = fx["gaussian_cov_traits"]
    @test bytes2hex(sha256(read(joinpath(_WTWP_DIR, gcw["data_file"])))) == gcw["data_sha256"]
    Yg, xg = _wtwp_load_series(joinpath(_WTWP_DIR, gcw["data_file"]), String.(gcw["trait_names"]))
    p = size(Yg, 1)
    cg = max(1e-3 * std(vec(Yg)), 1e-6)
    @test isapprox(cg, Float64(gcw["sigma_eps_fixed"]); atol = 1e-15, rtol = 0)
    @test isapprox(cg, Float64(gct["sigma_eps_fixed"]); atol = 1e-15, rtol = 0)
    fitg = fit_gaussian_pervar_gllvm(Yg; K = 1, X = _wtwp_intercept_slope_design(xg, p),
                                     fixed_residual_sd = cg)
    @test fitg.converged
    _wtwp_assert("gaussian_cov_wide", _wtwp_gauss_pairs(fitg, gcw))
    _wtwp_assert("gaussian_cov_traits", _wtwp_gauss_pairs(fitg, gct))

    function _counts(sec)
        path = joinpath(_WTWP_DIR, sec["data_file"])
        @test bytes2hex(sha256(read(path))) == sec["data_sha256"]
        Y, x = _wtwp_load_series(path, String.(sec["trait_names"]))
        all(y -> y == trunc(y) && y >= 0, Y) || error("count series $(sec["call"]) is not nonnegative integers")
        return Int.(Y), x
    end

    Yp, _ = _counts(fx["poisson"])
    fitp = fit_poisson_gllvm(Yp; K = 1)
    @test fitp.converged
    _wtwp_assert("poisson", _wtwp_count_pairs(fitp.β, fitp.Λ, fitp.loglik, fx["poisson"]))

    Ypx, xpx = _counts(fx["poisson_cov"])
    Xp = reshape(repeat(xpx', size(Ypx, 1)), size(Ypx, 1), length(xpx), 1)
    fitpx = fit_gllvm_speciescov(Ypx; family = Poisson(), X = Xp, K = 1)
    @test fitpx.converged
    _wtwp_assert("poisson_cov", _wtwp_count_pairs(fitpx.β, fitpx.Λ, fitpx.loglik, fx["poisson_cov"];
                                                  slope = vec(fitpx.B)))

    Yb, _ = _counts(fx["binomial"])
    all(y -> y == 0 || y == 1, Yb) || error("binomial series is not 0/1")
    fitb = fit_binomial_gllvm(Yb; K = 1)
    @test fitb.converged
    _wtwp_assert("binomial", _wtwp_count_pairs(fitb.β, fitb.Λ, fitb.loglik, fx["binomial"]))

    Ybx, xbx = _counts(fx["binomial_cov"])
    all(y -> y == 0 || y == 1, Ybx) || error("binomial covariate series is not 0/1")
    Xb = reshape(repeat(xbx', size(Ybx, 1)), size(Ybx, 1), length(xbx), 1)
    fitbx = fit_gllvm_speciescov(Ybx; family = Binomial(), X = Xb, K = 1)
    @test fitbx.converged
    _wtwp_assert("binomial_cov", _wtwp_count_pairs(fitbx.β, fitbx.Λ, fitbx.loglik, fx["binomial_cov"];
                                                   slope = vec(fitbx.B)))
end
