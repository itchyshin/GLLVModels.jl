using GLLVModels, Test, Random
using Distributions: Binomial, Beta, Gamma, Normal, cdf
const _SA_CI_NA_1214 = GLLVModels.StatsAPI

# `stderror(fit, Y)` / `confint(fit, Y)` / `vcov(fit, Y)` on the Y a Binomial, Beta or Gamma
# fit was made from, when that Y has `missing` cells. The fitters read `missing` as
# unobserved and the Poisson adapter rebuilds that objective, but
#   * BinomialFit refused with the offset-mismatch message ("the objective rebuilt from Y
#     with no offset gives log-likelihood -1.0e12"), with or without `mask`;
#   * BetaGroupedFit and GammaGroupedFit stopped with `MethodError: Float64(::Missing)`.
# The only working call was the completed matrix plus `mask`, which is the reference here
# (and equals gllvmTMB's standard errors to 2e-5 in the lane's sweep).
@testset "confint on a Y with missing cells: Binomial, Beta, Gamma per-trait (f8-25 second pass)" begin
    rng = MersenneTwister(1214)
    p, n = 4, 70
    b = [-0.3, 0.2, 0.5, 0.9]; L = [0.8, -0.6, 0.7, 0.5]
    eta = b .+ L * randn(rng, n)'
    obs = trues(p, n)
    for t in 1:p, s in 1:n
        (7t + 3s) % 8 == 0 && (obs[t, s] = false)
    end
    withmissing(Y) = (Ym = Matrix{Union{Missing, eltype(Y)}}(Y); Ym[.!obs] .= missing; Ym)

    Ntr = rand(rng, 2:9, p, n)
    Ybin = [rand(rng, Binomial(Ntr[t, s], 1 / (1 + exp(-eta[t, s])))) for t in 1:p, s in 1:n]
    Ybern = [rand(rng, Binomial(1, cdf(Normal(), eta[t, s]))) for t in 1:p, s in 1:n]
    mu = 1 ./ (1 .+ exp.(-eta))
    Ybeta = [clamp(rand(rng, Beta(mu[t, s] * 8, (1 - mu[t, s]) * 8)), 1e-6, 1 - 1e-6) for t in 1:p, s in 1:n]
    Ygam = [rand(rng, Gamma(3.0, exp(eta[t, s]) / 3.0)) for t in 1:p, s in 1:n]

    cases = [
        ("BinomialFit, logit, trials N", Ybin, (N = Ntr,),
         Y -> fit_gllvm(Y; family = GLLVModels.Binomial(), K = 1, N = Ntr)),
        ("BinomialFit, probit, binary", Ybern, (;),
         Y -> fit_gllvm(Y; family = GLLVModels.Binomial(), K = 1, link = GLLVModels.ProbitLink())),
        ("BetaGroupedFit", Ybeta, (;),
         Y -> fit_gllvm(Y; family = GLLVModels.Beta(), K = 1)),
        ("GammaGroupedFit", Ygam, (;),
         Y -> GLLVModels.fit_gamma_gllvm_grouped(Y; K = 1, group = collect(1:p))),
    ]
    for (name, Yfull, kw, fitter) in cases
        @testset "$name" begin
            Ym = withmissing(Yfull)
            fit = fitter(Ym)
            @test startswith(name, string(nameof(typeof(fit))))
            # reference: the completed matrix with the observation mask (worked before)
            ref = confint(fit, Yfull; mask = obs, kw...)
            @test ref.pd_hessian && all(isfinite, ref.se)
            # the adapter's objective at the fitted values is the fit's own log-likelihood
            # (`_ci_missing_as_mask` resolves `Y` before the adapter runs, as `confint` does)
            Yo, mo = GLLVModels._ci_missing_as_mask(fit, Ym, nothing)
            ad = GLLVModels._family_ci(fit, Yo; mask = mo, kw...)
            @test -ad.nll(ad.θ) ≈ fit.loglik rtol = 1e-8
            for call in ((; kw...), (; mask = obs, kw...), (; mask = trues(p, n), kw...))
                ci = confint(fit, Ym; call...)
                @test ci.pd_hessian
                @test ci.term == ref.term
                @test isapprox(ci.se, ref.se; rtol = 1e-9)
                @test isapprox(ci.estimate, ref.estimate; rtol = 1e-12)
                @test isapprox(ci.lower, ref.lower; rtol = 1e-9, atol = 1e-12)
                @test isapprox(ci.upper, ref.upper; rtol = 1e-9, atol = 1e-12)
            end
            @test isapprox(_SA_CI_NA_1214.stderror(fit, Ym; kw...), ref.se; rtol = 1e-9)
            V = _SA_CI_NA_1214.vcov(fit, Ym; kw...)
            @test isapprox(sqrt.([V[i, i] for i in axes(V, 1)]), ref.se; rtol = 1e-9)
            # a mask of the wrong shape is still refused with the shape message
            @test_throws ArgumentError confint(fit, Ym; mask = trues(p + 1, n), kw...)
            # the profile route sees the same objective
            pr = confint(fit, Ym; method = :profile, parm = "beta[1]", kw...)
            prr = confint(fit, Yfull; method = :profile, parm = "beta[1]", mask = obs, kw...)
            # (a bound the profile cannot bracket is NaN with status :partial, in both calls)
            @test pr.status == prr.status
            @test isapprox(pr.lower, prr.lower; rtol = 1e-8, nans = true)
            @test isapprox(pr.upper, prr.upper; rtol = 1e-8, nans = true)
        end
    end

    @testset "a complete Y is unchanged" begin
        fit = fit_gllvm(Ybern; family = GLLVModels.Binomial(), K = 1, link = GLLVModels.ProbitLink())
        a = confint(fit, Ybern)
        b2 = confint(fit, Matrix{Union{Missing, Int}}(Ybern))
        @test a.pd_hessian && isequal(a.se, b2.se) && isequal(a.lower, b2.lower)
    end
end
