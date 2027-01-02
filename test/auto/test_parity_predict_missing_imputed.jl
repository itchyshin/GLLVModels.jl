using GLLVModels, Test, LinearAlgebra, ForwardDiff, Random, Statistics
using DelimitedFiles
using Distributions: Normal, Poisson, quantile
using StatsModels: @formula

# Scorecard row ext_predict_missing_imputed (16 Dec; refs #1649).
# The harness left the row NOT_RUN: it needs a modelled missing predictor
# (impute_model / miss_control / fit_gaussian_mi_fiml). This file is the numeric
# twin of that workflow.
#
# predict_missing(fit, x; y) returns the plug-in conditional Gaussian law of
# the site-level predictor (imputed(fit, x; y) returns the same means),
#   E[x | y_obs], Var(x | y_obs),
# checked against an independent Schur complement of the joint covariance
# (and, for one trait, against the scalar formula). That is not gllvmTMB's
# sdreport random-effect SE. Observed x is left as recorded, with SE 0.
#
# imputed(fit, x; y).std_error adds the uncertainty in the fitted parameters
# and is gllvmTMB's imputed()$std_error. It is pinned against R at the end
# (fixtures in test/fixtures/parity_imputed_se).

const _ATOL = 1e-10

# The covariate coefficients at the exact maximum of the likelihood next to a fit, by Newton
# steps on the function the fitter minimises. The fitter stops when the log-likelihood no
# longer changes in Float64. Near a maximum that leaves the parameters uncertain by about
# sqrt(eps * |logLik|), here a few 1e-8, and where it stops depends on the processor. So two
# fits of one model agree to 1e-8 at the maximum, not at their stopping points. `moved` is
# the largest parameter change and `gradient` the largest slope left.
function _mi_optimum(fit, y, x, Z)
    p, K = size(fit.Λ)
    n, q = size(Z)
    seen = [!ismissing(v) for v in y]
    y0 = [seen[t, s] ? Float64(y[t, s]) : 0.0 for t in 1:p, s in 1:n]
    rows = [findall(view(seen, :, s)) for s in 1:n]
    isobs = [!ismissing(v) for v in x]
    xobs = [isobs[s] ? Float64(x[s]) : 0.0 for s in 1:n]
    nll(θ) = GLLVModels._mi_fiml_nll(θ, y0, xobs, isobs, Z, p, n, K, q, rows)
    start = vcat(fit.a, fit.b_x, fit.μ_x, fit.γ, log(fit.σ_x), log(fit.σ_eps), vec(fit.Λ))
    θ = copy(start)
    for _ in 1:3
        H = Symmetric(ForwardDiff.hessian(nll, θ))
        isposdef(H) || error("the fit is not near a maximum of the likelihood")
        θ -= H \ ForwardDiff.gradient(nll, θ)
    end
    return (γ = θ[(p + 3):(p + 2 + q)], moved = norm(θ - start, Inf),
            gradient = norm(ForwardDiff.gradient(nll, θ), Inf))
end

function _oracle_conditional(fit, y, x, Z, s)
    p = size(y, 1)
    q = length(fit.γ)
    m = q == 0 ? Float64(fit.μ_x) : Float64(fit.μ_x) + dot(Z[s, :], fit.γ)
    xi = x[s]
    if !(ismissing(xi) || (xi isa Real && isnan(xi)))
        return (mean = Float64(xi), var = 0.0)
    end
    o = [t for t in 1:p if !(ismissing(y[t, s]) || (y[t, s] isa Real && isnan(y[t, s])))]
    if isempty(o)
        return (mean = m, var = Float64(fit.σ_x)^2)
    end
    no = length(o)
    Λo = fit.Λ[o, :]
    b = Float64(fit.b_x)
    σx2 = Float64(fit.σ_x)^2
    σe2 = Float64(fit.σ_eps)^2
    # Joint covariance of (y_o, x), built from the structural equation
    # y = a + b x 1 + Λ η + ε, x = m + e, not from the Woodbury kernel.
    Syy = Λo * Λo' + σe2 * I(no) + (b^2 * σx2) * ones(no, no)
    Syx = fill(b * σx2, no)
    yobs = [Float64(y[t, s]) for t in o]
    muy = fit.a[o] .+ b * m
    alpha = Symmetric(Syy) \ (yobs - muy)
    mean = m + dot(Syx, alpha)
    var = σx2 - dot(Syx, Symmetric(Syy) \ Syx)
    return (mean = mean, var = var)
end

# predict_missing refuses x, y, Z that do not give back fit.eblup_x, so a
# hand-built result carries the conditional means of the independent oracle.
_with_eblup(fit, y, x, Z) =
    (; fit..., eblup_x = [_oracle_conditional(fit, y, x, Z, s).mean for s in 1:length(x)])

function _synthetic_fit(; p = 3, σx = 0.7, σe = 0.4, b = 0.8)
    a = p == 1 ? [0.25] : [0.2, -0.4, 0.1][1:p]
    Λ = p == 1 ? reshape([0.5], 1, 1) : [0.6 0.1; -0.2 0.4; 0.3 -0.3][1:p, :]
    return (
        b_x = b, a = a, μ_x = 0.3, γ = [0.5, -0.2],
        σ_x = σx, σ_eps = σe, Λ = Λ,
        eblup_x = zeros(6), kept_sites = 1:6,
        logLik = 0.0, converged = true, n_missing = 3, n_missing_y = 2,
    )
end

function _synthetic_data(fit)
    y = Matrix{Union{Missing, Float64}}(undef, length(fit.a), 6)
    y[:, 1] = [0.4, -0.2, 0.7][1:length(fit.a)]
    y[:, 2] = [1.1, 0.3, -0.5][1:length(fit.a)]
    y[:, 3] = [-0.6, 0.8, 0.2][1:length(fit.a)]
    y[:, 4] = [0.9, missing, -0.4][1:length(fit.a)]
    y[:, 5] .= missing
    y[:, 6] = [missing, 0.2, 1.4][1:length(fit.a)]
    if length(fit.a) == 1
        y[1, 4] = 0.9
        y[1, 6] = 1.4
    end
    x = Vector{Union{Missing, Float64}}([1.2, -0.4, missing, missing, missing, 0.55])
    Z = [0.2 -0.5; 1.0 0.3; -0.7 0.4; 0.6 -0.2; 1.3 0.8; -0.1 0.9]
    return y, x, Z
end

@testset "ext_predict_missing_imputed conditional Gaussian twin" begin
    @testset "scalar one-trait formula" begin
        fit = _synthetic_fit(; p = 1, σx = 0.9, σe = 0.3, b = 1.2)
        fit = (; fit..., μ_x = -0.4, γ = Float64[], a = [0.25], Λ = reshape([0.5], 1, 1),
               eblup_x = zeros(1))
        y = reshape([1.1], 1, 1)
        x = Union{Missing, Float64}[missing]
        fit = _with_eblup(fit, y, x, nothing)
        λ, σe, b, σx, m, a = 0.5, 0.3, 1.2, 0.9, -0.4, 0.25
        Σ = λ^2 + σe^2 + b^2 * σx^2
        mean_hand = m + (b * σx^2) * (1.1 - a - b * m) / Σ
        var_hand = σx^2 - (b * σx^2)^2 / Σ
        pred = predict_missing(fit, x; y = y)
        @test pred.estimate[1] ≈ mean_hand atol = _ATOL
        @test pred.variance[1] ≈ var_hand atol = _ATOL
        @test pred.se[1] ≈ sqrt(var_hand) atol = _ATOL
        @test pred.se[1] > 0
        @test pred.variance[1] < σx^2
        @test pred.lower[1] < pred.estimate[1] < pred.upper[1]
        z = quantile(Normal(), 0.975)
        @test pred.upper[1] - pred.estimate[1] ≈ z * pred.se[1] atol = _ATOL
        @test pred.estimate[1] - pred.lower[1] ≈ z * pred.se[1] atol = _ATOL
    end

    @testset "joint-covariance oracle, observed entries, and intervals" begin
        fit = _synthetic_fit()
        y, x, Z = _synthetic_data(fit)
        fit = _with_eblup(fit, y, x, Z)
        pred = predict_missing(fit, x; y = y, Z = Z)
        n = length(x)
        @test length(pred.index) == n
        @test pred.index == 1:n
        @test length(pred.estimate) == n
        @test length(pred.se) == length(pred.lower) == length(pred.upper) == n
        @test length(pred.variance) == length(pred.observed) == n
        for s in 1:n
            ora = _oracle_conditional(fit, y, x, Z, s)
            @test pred.estimate[s] ≈ ora.mean atol = _ATOL
            @test pred.variance[s] ≈ ora.var atol = _ATOL
            @test pred.se[s] ≈ sqrt(max(ora.var, 0.0)) atol = _ATOL
            @test pred.observed[s] == !(ismissing(x[s]) || isnan(x[s]))
        end
        for s in (1, 2, 6)
            @test pred.observed[s]
            @test pred.estimate[s] === Float64(x[s])
            @test pred.se[s] == 0.0
            @test pred.lower[s] == pred.upper[s] == pred.estimate[s]
        end
        for s in (3, 4, 5)
            @test !pred.observed[s]
            @test isfinite(pred.estimate[s])
            @test pred.se[s] > 0
            @test pred.lower[s] < pred.estimate[s] < pred.upper[s]
        end
        # No observed response: the covariate-model marginal.
        m5 = fit.μ_x + dot(Z[5, :], fit.γ)
        @test pred.estimate[5] ≈ m5 atol = _ATOL
        @test pred.variance[5] ≈ fit.σ_x^2 atol = _ATOL
        # A partially observed response is more precise than the marginal and
        # less precise than a fully observed response.
        @test pred.variance[4] < fit.σ_x^2
        @test pred.variance[3] < pred.variance[4]

        z80 = quantile(Normal(), 0.5 + 0.8 / 2)
        narrow = predict_missing(fit, x; y = y, Z = Z, level = 0.8)
        @test narrow.estimate == pred.estimate
        @test narrow.upper[3] - narrow.estimate[3] ≈ z80 * narrow.se[3] atol = _ATOL
        @test narrow.upper[3] - narrow.lower[3] < pred.upper[3] - pred.lower[3]

        xnan = copy(x)
        xnan[3] = NaN
        pred_nan = predict_missing(fit, xnan; y = y, Z = Z)
        @test pred_nan.estimate ≈ pred.estimate atol = _ATOL
        @test pred_nan.variance ≈ pred.variance atol = _ATOL
        @test pred_nan.observed == pred.observed
    end

    @testset "Monte Carlo check of the conditional law" begin
        rng = MersenneTwister(1216)
        p, nmc = 2, 40_000
        a = [0.2, -0.1]
        b, m, σx, σe = 0.8, 0.3, 0.7, 0.45
        Λ = reshape([0.5, -0.3], p, 1)
        x = m .+ σx .* randn(rng, nmc)
        Y = a .+ b .* x' .+ Λ * randn(rng, 1, nmc) .+ σe .* randn(rng, p, nmc)
        fit = (b_x = b, a = a, μ_x = m, γ = Float64[], σ_x = σx, σ_eps = σe, Λ = Λ,
               eblup_x = zeros(nmc))
        xmiss = Vector{Union{Missing, Float64}}(missing, nmc)
        fit = _with_eblup(fit, Y, xmiss, nothing)
        pred = predict_missing(fit, xmiss; y = Y)
        # Every x is missing, so the returned mean is E[x | y] at the true parameters.
        resid = x .- pred.estimate
        @test abs(mean(resid)) < 0.015
        @test abs(var(resid) - pred.variance[1]) < 0.02
        @test abs(pred.variance[1] - pred.variance[nmc]) < 1e-12
    end

    @testset "ordering does not change the conditional law" begin
        fit = _synthetic_fit()
        y, x, Z = _synthetic_data(fit)
        fit = _with_eblup(fit, y, x, Z)
        pred = predict_missing(fit, x; y = y, Z = Z)
        perm = [4, 1, 6, 2, 5, 3]
        fit_s = (; fit..., eblup_x = fit.eblup_x[perm])
        pred_s = predict_missing(fit_s, x[perm]; y = y[:, perm], Z = Z[perm, :])
        @test pred_s.estimate ≈ pred.estimate[perm] atol = _ATOL
        @test pred_s.se ≈ pred.se[perm] atol = _ATOL
        @test pred_s.variance ≈ pred.variance[perm] atol = _ATOL
        @test pred_s.observed == pred.observed[perm]

        tperm = [3, 1, 2]
        fit_t = (; fit..., a = fit.a[tperm], Λ = fit.Λ[tperm, :])
        pred_t = predict_missing(fit_t, x; y = y[tperm, :], Z = Z)
        @test pred_t.estimate ≈ pred.estimate atol = _ATOL
        @test pred_t.variance ≈ pred.variance atol = _ATOL

        cperm = [2, 1]
        fit_c = (; fit..., γ = fit.γ[cperm])
        pred_c = predict_missing(fit_c, x; y = y, Z = Z[:, cperm])
        @test pred_c.estimate ≈ pred.estimate atol = _ATOL
        @test pred_c.se ≈ pred.se atol = _ATOL

        # A view of the same values is the same prediction.
        buf = Vector{Union{Missing, Float64}}(undef, length(x) + 2)
        buf[2:(length(x) + 1)] = x
        pred_view = predict_missing(fit, view(buf, 2:(length(x) + 1)); y = y, Z = Z)
        @test pred_view.estimate == pred.estimate
        @test pred_view.se == pred.se
    end

    @testset "imputed matches predict_missing and keeps observed values" begin
        fit = _synthetic_fit()
        y, x, Z = _synthetic_data(fit)
        fit = _with_eblup(fit, y, x, Z)
        # Store the conditional means so the no-y table agrees with the oracle
        # on this hand-built result (a real fit's eblup_x is checked below).
        pred = predict_missing(fit, x; y = y, Z = Z)
        fit = (; fit..., eblup_x = pred.estimate)
        bare = imputed(fit, x)
        @test bare.variable == fill(:x, length(x))
        @test bare.level == collect(1:length(x))
        @test bare.estimate == pred.estimate
        @test bare.observed == pred.observed
        @test all(bare.status .== :se_not_computed)
        @test all(isnan, bare.std_error)
        for s in findall(pred.observed)
            @test bare.estimate[s] === Float64(x[s])
        end

        # The standard error needs the information matrix at a maximum of the
        # likelihood of these data. A hand-built result is not one: its logLik
        # (0.0) is not what the data give at its parameters. The filled table
        # is checked on the fitted model below.
        @test_throws ArgumentError imputed(fit, x; y = y, Z = Z)
    end

    @testset "invalid inputs raise ArgumentError" begin
        fit = _synthetic_fit()
        y, x, Z = _synthetic_data(fit)
        fit = _with_eblup(fit, y, x, Z)
        @test predict_missing(fit, x; y = y, Z = Z).observed == .!ismissing.(x)
        @test_throws ArgumentError predict_missing(fit, x)
        @test_throws ArgumentError predict_missing(fit, x; y = y)          # γ needs Z
        @test_throws ArgumentError predict_missing(fit, x[1:end-1]; y = y, Z = Z)
        @test_throws ArgumentError predict_missing(fit, x; y = y[1:2, :], Z = Z)
        @test_throws ArgumentError predict_missing(fit, x; y = y, Z = Z[:, 1:1])
        @test_throws ArgumentError predict_missing(fit, x; y = y, Z = Z, level = 0.0)
        @test_throws ArgumentError predict_missing(fit, x; y = y, Z = Z, level = 1.2)
        xinf = copy(x); xinf[1] = Inf
        @test_throws ArgumentError predict_missing(fit, xinf; y = y, Z = Z)
        Znan = copy(Z); Znan[2, 1] = NaN
        @test_throws ArgumentError predict_missing(fit, x; y = y, Z = Znan)
        @test_throws ArgumentError predict_missing(fit, y)                 # matrix call
        poisson_like = (β = zeros(3), Λ = zeros(3, 1), b_x = 0.2, μ_x = 0.0,
                        σ_x = 1.0, n_missing = 1)
        @test_throws ArgumentError predict_missing(poisson_like, x; y = y)
        @test_throws ArgumentError predict_missing(poisson_like, x)
        @test_throws ArgumentError imputed(poisson_like, x)
        @test_throws ArgumentError predict_missing((converged = true,), x)
        @test_throws ArgumentError imputed(fit, x[1:end-1])
        intercept_only = (; fit..., γ = Float64[])
        @test_throws ArgumentError predict_missing(intercept_only, x; y = y, Z = Z)
        @test_throws ArgumentError impute_model(@formula(x ~ z * w))
        @test_throws ArgumentError impute_model(@formula(x ~ z); family = Poisson())
        @test_throws ArgumentError miss_control(predictor = "impute")
    end

    @testset "no method ambiguity on the touched functions" begin
        for f in (predict_missing, imputed, impute_model, miss_control,
                  GLLVModels.MissControl, GLLVModels.ImputeModel)
            ms = collect(methods(f))
            for i in 1:length(ms), j in (i + 1):length(ms)
                @test !Base.isambiguous(ms[i], ms[j])
            end
        end
    end
end

@testset "ext_predict_missing_imputed fitted impute_model workflow" begin
    rng = MersenneTwister(20261216)
    p, n, K = 3, 40, 1
    z = randn(rng, n)
    w = randn(rng, n)
    xtrue = 0.25 .+ 0.6 .* z .- 0.3 .* w .+ 0.45 .* randn(rng, n)
    Λ = [0.7, -0.4, 0.3]
    a = [0.2, -0.1, 0.15]
    y = a .+ 0.9 .* xtrue' .+ Λ * randn(rng, n)' .+ 0.35 .* randn(rng, p, n)
    x = Vector{Union{Missing, Float64}}(xtrue)
    miss_x = [4, 11, 18, 27, 33, 40]
    x[miss_x] .= missing
    ym = Matrix{Union{Missing, Float64}}(y)
    ym[2, 11] = missing                  # partial response where x is missing
    ym[:, 18] .= missing                 # no response, x missing → covariate mean
    ym[1, 7] = missing                   # partial response where x is observed
    Z = hcat(z, w)

    ctrl = miss_control(response = "include", predictor = "model")
    imp = impute_model(@formula(x ~ z + w))
    @test imp.lhs === :x
    @test imp.rhs == [:z, :w]
    fit = fit_gaussian_mi_fiml(ym, x; K = K, Z = Z, missing = ctrl, impute = imp)
    @test fit.converged
    @test fit.n_missing == length(miss_x)
    @test length(fit.eblup_x) == n

    pred = predict_missing(fit, x; y = ym, Z = Z)
    tab = imputed(fit, x; y = ym, Z = Z)
    bare = imputed(fit, x)
    @test tab.estimate == pred.estimate
    @test tab.observed == pred.observed
    @test tab.level == pred.index
    @test all(tab.variable .== :x)
    @test all(isfinite, tab.estimate)
    @test all(isfinite, tab.std_error)
    @test !any(ismissing, tab.estimate)
    @test !any(isnan, tab.estimate)
    @test !any(isnan, tab.std_error)
    @test bare.estimate ≈ pred.estimate atol = 1e-8
    @test all(isfinite, bare.estimate)
    for s in 1:n
        ora = _oracle_conditional(fit, ym, x, Z, s)
        @test pred.estimate[s] ≈ ora.mean atol = 1e-8
        @test pred.variance[s] ≈ ora.var atol = 1e-8
        @test pred.estimate[s] ≈ fit.eblup_x[s] atol = 1e-8
        if s in miss_x
            @test !pred.observed[s]
            @test pred.se[s] > 0
            @test pred.lower[s] < pred.estimate[s] < pred.upper[s]
            @test tab.status[s] === :conditional
            # the plug-in value plus the uncertainty in the fitted parameters
            @test tab.std_error[s] > pred.se[s]
        else
            @test pred.observed[s]
            @test pred.estimate[s] === Float64(x[s])
            @test bare.estimate[s] === Float64(x[s])
            @test tab.estimate[s] === Float64(x[s])
            @test pred.se[s] == 0.0
            @test tab.status[s] === :observed
            @test tab.std_error[s] == 0.0
        end
    end
    @test pred.variance[18] ≈ fit.σ_x^2 atol = 1e-8
    @test pred.estimate[18] ≈ fit.μ_x + dot(Z[18, :], fit.γ) atol = 1e-8
    @test pred.variance[11] < pred.variance[18]
    @test pred.variance[4] < pred.variance[11]     # site 4 has every trait

    # Formula symbols are labels. The same design under other names matches.
    x_named = copy(x)
    fit_named = fit_gaussian_mi_fiml(ym, x_named; K = K, Z = Z,
        missing = ctrl, impute = impute_model(@formula(humidity ~ rain + temp)))
    @test fit_named.eblup_x ≈ fit.eblup_x atol = 1e-10
    @test fit_named.b_x ≈ fit.b_x atol = 1e-10
    @test fit_named.γ ≈ fit.γ atol = 1e-10
    tab_named = imputed(fit_named, x_named; y = ym, Z = Z)
    @test all(tab_named.variable .== :x)          # lhs is not stored on the fit
    @test tab_named.estimate ≈ tab.estimate atol = 1e-8

    # Column order follows the formula, not the names. Swapping Z's columns and
    # the right-hand side together leaves the imputed predictor in place.
    fit_swap = fit_gaussian_mi_fiml(ym, x; K = K, Z = Z[:, [2, 1]],
        missing = ctrl, impute = impute_model(@formula(x ~ w + z)))
    # The two fits may stop at different points (see `_mi_optimum`), so each is first
    # shown to be next to its maximum, and the maxima are then compared. The bounds of 1e-7
    # are 4 to 9 times the largest values measured (Julia 1.10 and 1.13, OPENBLAS_CORETYPE
    # Haswell, SkylakeX and Prescott): 2.2e-8 moved, 1.2e-8 between the two stopped fits.
    top = _mi_optimum(fit, ym, x, Z)
    top_swap = _mi_optimum(fit_swap, ym, x, Z[:, [2, 1]])
    @test max(top.moved, top_swap.moved) < 1e-7
    @test max(top.gradient, top_swap.gradient) < 1e-9
    @test top_swap.γ ≈ reverse(top.γ) atol = 1e-8
    @test fit_swap.γ ≈ reverse(fit.γ) atol = 1e-7
    @test fit_swap.logLik ≈ fit.logLik atol = 1e-10
    tab_swap = imputed(fit_swap, x; y = ym, Z = Z[:, [2, 1]])
    @test tab_swap.estimate ≈ fit_swap.eblup_x atol = 1e-8
    @test tab_swap.estimate ≈ tab.estimate atol = 1e-7
    # For the same reason the imputed values are compared at one set of parameters: the
    # first fit, with its two coefficients in the swapped order.
    fit_re = (; fit..., γ = reverse(fit.γ))
    @test imputed(fit_re, x; y = ym, Z = Z[:, [2, 1]]).estimate ≈ tab.estimate atol = 1e-12
    @test_throws ArgumentError imputed(fit, x; y = ym, Z = Z[:, [2, 1]])
    @test tab_swap.std_error ≈ tab.std_error atol = 1e-6
    @test tab_named.std_error ≈ tab.std_error atol = 1e-8

    # The fit stores no data, so other data must be refused, not used.
    y_bad = copy(ym); y_bad[1, 4] += 1.0          # a response where x is missing
    @test_throws ArgumentError predict_missing(fit, x; y = y_bad, Z = Z)
    @test_throws ArgumentError imputed(fit, x; y = y_bad, Z = Z)
    Z_bad = copy(Z); Z_bad[27, 2] += 0.5          # a covariate where x is missing
    @test_throws ArgumentError predict_missing(fit, x; y = ym, Z = Z_bad)
    @test_throws ArgumentError imputed(fit, x; y = ym, Z = Z_bad)
    x_bad = copy(x); x_bad[1] += 0.25             # an observed x
    @test_throws ArgumentError predict_missing(fit, x_bad; y = ym, Z = Z)
    x_more = copy(x); x_more[2] = missing         # another missing pattern
    @test_throws ArgumentError predict_missing(fit, x_more; y = ym, Z = Z)
    @test_throws ArgumentError predict_missing(fit, x[n:-1:1]; y = ym[:, n:-1:1], Z = Z[n:-1:1, :])
    # A response where x is observed enters no conditional mean, so
    # predict_missing is unchanged. It does enter the information matrix:
    # imputed needs the fitted likelihood back as well.
    y_obs = copy(ym); y_obs[2, 1] += 1.0
    @test predict_missing(fit, x; y = y_obs, Z = Z).estimate == pred.estimate
    @test_throws ArgumentError imputed(fit, x; y = y_obs, Z = Z)
    @test_throws ArgumentError imputed((; fit..., logLik = fit.logLik + 1.0), x; y = ym, Z = Z)
    @test_throws ArgumentError imputed(Base.structdiff(fit, (logLik = 0.0,)), x; y = ym, Z = Z)
    # The check does not depend on the units of x: with x in millionths the
    # changed response is still refused and the right data are still accepted.
    u = 1e-6
    fit_u = (; fit..., b_x = fit.b_x / u, μ_x = u * fit.μ_x, γ = u .* fit.γ,
             σ_x = u * fit.σ_x, eblup_x = u .* fit.eblup_x)
    @test predict_missing(fit_u, u .* x; y = ym, Z = Z).se ≈ u .* pred.se rtol = 1e-8
    @test_throws ArgumentError predict_missing(fit_u, u .* x; y = y_bad, Z = Z)
    # The same sites in another order, with the fit's stored means reordered, is the same fit.
    perm = n:-1:1
    tab_perm = imputed((; fit..., eblup_x = fit.eblup_x[perm]), x[perm]; y = ym[:, perm], Z = Z[perm, :])
    @test tab_perm.std_error ≈ tab.std_error[perm] atol = 1e-10

    # No positive definite information: a second, all-zero loading column is a
    # saddle of the rank 2 likelihood, with the same logLik and conditional means.
    flat = imputed((; fit..., Λ = hcat(fit.Λ, zeros(p))), x; y = ym, Z = Z)
    @test flat.estimate ≈ tab.estimate atol = 1e-12
    for s in 1:n
        if s in miss_x
            @test isnan(flat.std_error[s])
            @test flat.status[s] === :information_not_pd
        else
            @test flat.std_error[s] == 0.0
            @test flat.status[s] === :observed
        end
    end

    # fit_gllvm_mi has no conditional mode. The call must be an ArgumentError.
    Yp = [rand(MersenneTwister(3), Poisson(exp(0.2 + 0.1 * y[t, s]))) for t in 1:p, s in 1:n]
    poi = fit_gllvm_mi(Poisson(), Yp, x; K = 1, iterations = 3)
    @test !hasproperty(poi, :eblup_x)
    @test_throws ArgumentError predict_missing(poi, x; y = Float64.(y))
    @test_throws ArgumentError predict_missing(poi, Float64.(y))
    @test_throws ArgumentError imputed(poi, x)
end

# imputed(fit, x; y).std_error against gllvmTMB's imputed()$std_error (the x_mis
# entries of sdreport's diag.cov.random). R values and the simulated data come
# from test/fixtures/parity_imputed_se/generate_imputed_se.R (see PROVENANCE.md
# there). Comparator, as for the other fixture pins:
# |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
const _SE_FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_imputed_se")
const _MI_FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_miss_control")

# One site per row. Columns y1.. (or t1..) are responses, x the predictor, any
# other column a covariate of the predictor model, in file order.
function _read_sites(files...)
    names = String[]
    cols = Vector{Any}[]
    for f in files
        raw, hdr = readdlm(f, ',', header = true)
        for j in 1:size(raw, 2)
            push!(names, String(strip(String(hdr[j]), '"')))
            push!(cols, raw[:, j])
        end
    end
    num(v) = v isa Real ? Float64(v) : missing
    isy = [occursin(r"^[yt][0-9]+$", nm) for nm in names]
    isz = [!isy[j] && names[j] != "x" for j in eachindex(names)]
    # Float64 when every response is present, as the fitter expects
    Y = permutedims(hcat([num.(c) for c in cols[isy]]...))
    x = Vector{Union{Missing, Float64}}(num.(cols[findfirst(==("x"), names)]))
    Z = any(isz) ? Matrix{Float64}(hcat([Float64.(c) for c in cols[isz]]...)) : nothing
    return Y, x, Z
end

function _r_values(case)
    tab = readdlm(joinpath(_SE_FIXTURE, case * "_r.csv"), ',', header = true)[1]
    return Dict(String(tab[i, 1]) => Float64(tab[i, 2]) for i in 1:size(tab, 1))
end

_pin_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

@testset "imputed std_error against gllvmTMB" begin
    cases = (
        # the Gaussian mi() fixture of scorecard row miss_miss_control
        (name = "fix", K = 1, files = (joinpath(_MI_FIXTURE, "y_sites.csv"),
                                       joinpath(_MI_FIXTURE, "xz.csv")), n_missing = 8),
        # x ~ z, missing responses, sites with no response at all
        (name = "s1", K = 1, files = (joinpath(_SE_FIXTURE, "s1_data.csv"),), n_missing = 10),
        # x ~ 1, four traits
        (name = "s2", K = 1, files = (joinpath(_SE_FIXTURE, "s2_data.csv"),), n_missing = 9),
        # x ~ z + w, six traits, two latent axes
        (name = "s3", K = 2, files = (joinpath(_SE_FIXTURE, "s3_data.csv"),), n_missing = 16),
    )
    ctrl = miss_control(response = "include", predictor = "model")
    for case in cases
        @testset "$(case.name)" begin
            Y, x, Z = _read_sites(case.files...)
            q = Z === nothing ? 0 : size(Z, 2)
            imp = q == 0 ? impute_model(@formula(x ~ 1)) :
                  q == 1 ? impute_model(@formula(x ~ z)) : impute_model(@formula(x ~ z + w))
            fit = fit_gaussian_mi_fiml(Y, x; K = case.K, Z = Z, missing = ctrl, impute = imp)
            @test fit.converged
            R = _r_values(case.name)
            @test _pin_close(fit.logLik, R["logLik"])
            pred = predict_missing(fit, x; y = Y, Z = Z)
            tab = imputed(fit, x; y = Y, Z = Z)
            miss = findall(ismissing, x)
            @test length(miss) == case.n_missing
            @test count(k -> startswith(k, "std_error."), keys(R)) == case.n_missing
            for s in miss
                @test _pin_close(tab.estimate[s], R["estimate.$s"])
                @test _pin_close(tab.std_error[s], R["std_error.$s"])
                # R's sdreport with the parameters held fixed is the plug-in value
                @test _pin_close(pred.se[s], R["conditional_sd.$s"])
                @test tab.std_error[s] > pred.se[s]
                @test tab.status[s] === :conditional
            end
            for s in setdiff(1:length(x), miss)
                @test tab.std_error[s] == 0.0
                @test tab.status[s] === :observed
            end
            if case.K > 1
                # Λ is fitted up to a rotation. Another rotation of the same fit
                # has the same likelihood and the same standard errors.
                c, sn = cos(0.7), sin(0.7)
                turned = (; fit..., Λ = fit.Λ * [c -sn; sn c])
                @test imputed(turned, x; y = Y, Z = Z).std_error ≈ tab.std_error atol = 1e-8
                # With slightly smaller loadings the curvature along the rotation
                # is negative. It must not enter: without the projection the
                # information is not positive definite and every entry is NaN.
                near = imputed((; fit..., Λ = (1 - 1e-7) .* fit.Λ), x; y = Y, Z = Z)
                @test near.std_error ≈ tab.std_error atol = 1e-6
            end
        end
    end
end
