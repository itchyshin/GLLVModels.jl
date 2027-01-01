# confint / stderror / vcov on a fit made from a `Y` with `missing` cells, for the fit types
# whose interval adapter has a mask route. The fitters read `missing` as unobserved, but the
# adapters were handed `Y` unchanged: the grouped and truncated fits stopped with a raw
# `MissingException` / `MethodError`, and NB2, Exponential and generalised Poisson with the
# offset-mismatch message, while the same call with the cells marked by `mask` worked.
# `_family_confint_setup` now resolves (Y, mask) once, as the fitters do, so the `missing`
# spelling returns exactly what the `mask` spelling returns.
using Test, GLLVModels, Random, Distributions, Logging

@testset "confint with missing cells in Y equals the mask spelling" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 50
    z = randn(rng, n); lam = [0.8, -0.5, 0.6, 0.3]
    eta = 0.3 .+ lam * z'
    Yg = eta .+ 0.5 .* randn(rng, p, n)
    Yc = [rand(rng, NegativeBinomial(3.0, 3 / (3 + exp(e)))) for e in eta]
    Ypos = exp.(Yg)
    Yb = [rand(rng, Binomial(5, 1 / (1 + exp(-e)))) for e in eta]
    Yu = clamp.(1 ./ (1 .+ exp.(-Yg)), 0.01, 0.99)
    Ypz = Ypos .* (rand(rng, p, n) .> 0.3)
    X = randn(rng, p, n, 1)
    Ni = fill(5, p, n); Nf = Float64.(Ni)
    # Overdispersed counts for the beta-binomial fits, from their own rng so the other data do
    # not change. On the binomial `Yb` their phi runs off to the binomial limit: those fits are
    # not converged, and Wald is refused.
    rbb = MersenneTwister(1608)
    Ybb = [(m = 1 / (1 + exp(-e)); rand(rbb, Binomial(5, rand(rbb, Beta(2m, 2 * (1 - m)))))) for e in eta]
    cells = [(2, 3), (1, 7), (4, 20), (3, 11), (2, 40)]
    msk = trues(p, n); for c in cells; msk[c...] = false; end
    wm(Y) = (Z = Matrix{Union{Missing, eltype(Y)}}(Y); for c in cells; Z[c...] = missing; end; Z)
    g = [1, 1, 2, 2]
    BB = GLLVModels.fit_beta_binomial_gllvm_grouped
    BBC = GLLVModels.fit_beta_binomial_gllvm_grouped_cov

    # (label, complete Y, fitter, confint keywords, expected fit type)
    cases = Any[
        ("Binomial", Yb, Y -> fit_gllvm(Y; family = Binomial(), N = Ni, K = 1), (; N = Ni), BinomialFit),
        ("NB2", Yc, Y -> fit_gllvm(Y; family = NegativeBinomial(), K = 1), (;), NBFit),
        ("NB1", Yc, Y -> fit_gllvm(Y; family = NB1(), K = 1), (;), NB1GroupedFit),
        ("GP1", Yc, Y -> GLLVModels.fit_gp1_gllvm(Y; K = 1), (;), GLLVModels.GP1Fit),
        ("Beta", Yu, Y -> fit_gllvm(Y; family = GLLVModels.Beta(), K = 1), (;), BetaGroupedFit),
        ("Gamma", Ypos, Y -> fit_gllvm(Y; family = Gamma(), K = 1), (;), GammaFit),
        ("Exponential", Ypos, Y -> fit_gllvm(Y; family = Exponential(), K = 1), (;), ExponentialFit),
        ("truncated Poisson", Yc .+ 1, Y -> fit_truncated_poisson_gllvm(Y; K = 1), (;), TruncatedPoissonFit),
        ("truncated NB2", Yc .+ 1, Y -> fit_truncated_nbinom2_gllvm(Y; K = 1), (;), TruncatedNegBin2Fit),
        ("truncated NB2 per trait", Yc .+ 1,
         Y -> fit_gllvm(Y; family = TruncatedNegBin2(), K = 1, disp_group = :species), (;),
         TruncatedNegBin2PerTraitFit),
        ("NB2 grouped", Yc, Y -> fit_nb_gllvm_grouped(Y; K = 1, group = g), (;), NBGroupedFit),
        ("NB1 grouped", Yc, Y -> fit_nb1_gllvm_grouped(Y; K = 1, group = g), (;), NB1GroupedFit),
        ("Beta grouped", Yu, Y -> fit_beta_gllvm_grouped(Y; K = 1, group = g), (;), BetaGroupedFit),
        ("Gamma grouped", Ypos, Y -> fit_gamma_gllvm_grouped(Y; K = 1, group = g), (;), GammaGroupedFit),
        ("beta-binomial grouped", Ybb, Y -> BB(Y; K = 1, N = Nf, group = g), (; N = Nf), BetaBinomialGroupedFit),
        ("NB2 grouped, covariate", Yc, Y -> fit_nb_gllvm_grouped_cov(Y; X = X, K = 1), (; X = X), NBGroupedCovFit),
        ("NB1 grouped, covariate", Yc, Y -> fit_nb1_gllvm_grouped_cov(Y; X = X, K = 1), (; X = X), NB1GroupedCovFit),
        ("Beta grouped, covariate", Yu, Y -> fit_beta_gllvm_grouped_cov(Y; X = X, K = 1), (; X = X), BetaGroupedCovFit),
        ("Gamma grouped, covariate", Ypos, Y -> fit_gamma_gllvm_grouped_cov(Y; X = X, K = 1), (; X = X), GammaGroupedCovFit),
        ("beta-binomial grouped, covariate", Ybb, Y -> BBC(Y; X = X, K = 1, N = Nf), (; X = X, N = Nf),
         BetaBinomialGroupedCovFit),
    ]

    with_logger(NullLogger()) do
        for (label, Y0, fitter, kw, T) in cases
            @testset "$label" begin
                Ym = wm(Y0)
                fit = fitter(Ym)
                @test fit isa T
                @test fit.converged
                ref = confint(fit, Y0; mask = msk, kw...)      # the route that already worked
                ci = confint(fit, Ym; kw...)                   # threw on main
                @test isequal(ci.se, ref.se)
                @test isequal(ci.lower, ref.lower)
                @test isequal(ci.upper, ref.upper)
                @test count(isfinite, ci.se) >= length(ci.se) - 3   # a dispersion at its bound may be NaN
                @test isequal(stderror(fit, Ym; kw...), ref.se)
                @test isequal(vcov(fit, Ym; kw...), vcov(fit, Y0; mask = msk, kw...))
                # `missing` cells together with the matching mask: the same intervals
                @test isequal(confint(fit, Ym; mask = msk, kw...).se, ref.se)
                # a mask cannot bring a `missing` cell back: the two are intersected
                @test isequal(confint(fit, Ym; mask = trues(p, n), kw...).se, ref.se)
            end
        end

        @testset "fits with a mask but no missing-capable fitter signature (Tweedie grouped)" begin
            for (fitter, T) in ((Y -> fit_tweedie_gllvm_grouped(Y; K = 1, group = g, mask = msk), TweedieGroupedFit),
                                (Y -> fit_tweedie_gllvm_grouped(Y; K = 1, power = nothing, power_group = :species,
                                                                mask = msk), TweediePerTraitPowerFit))
                fit = fitter(Ypz)
                @test fit isa T
                ref = confint(fit, Ypz; mask = msk)
                ci = confint(fit, wm(Ypz))
                @test isequal(ci.se, ref.se) && isequal(ci.lower, ref.lower)
            end
        end

        @testset "profile and bootstrap routes" begin
            Ym = wm(Yc)
            fit = fit_gllvm(Ym; family = NegativeBinomial(), K = 1)
            a = confint(fit, Ym; method = :profile, parm = "beta[1]")
            b = confint(fit, Yc; mask = msk, method = :profile, parm = "beta[1]")
            @test isequal(a.lower, b.lower) && isequal(a.upper, b.upper)
            a = confint(fit, Ym; method = :bootstrap, n_boot = 6, seed = 3)
            b = confint(fit, Yc; mask = msk, method = :bootstrap, n_boot = 6, seed = 3)
            @test isequal(a.lower, b.lower) && isequal(a.upper, b.upper)
        end

        @testset "refusals and unchanged calls" begin
            Ym = wm(Yc)
            fit = fit_gllvm(Ym; family = NegativeBinomial(), K = 1)
            @test_throws ArgumentError confint(fit, Ym; mask = trues(p, n + 1))
            allmiss = Matrix{Union{Missing, Int}}(missing, p, n)
            @test_throws ArgumentError confint(fit, allmiss)
            # a `Y` without `missing` is handed on as it came
            @test GLLVModels._ci_missing_as_mask(fit, Yc, nothing) === (Yc, nothing)
            @test GLLVModels._ci_missing_as_mask(fit, Yc, msk) === (Yc, msk)
            # fit types outside the list are not touched (Poisson resolves `missing` itself)
            pf = fit_gllvm(wm(Yc); family = Poisson(), K = 1)
            Ymp = wm(Yc)
            @test GLLVModels._ci_missing_as_mask(pf, Ymp, nothing) === (Ymp, nothing)
            @test isequal(confint(pf, Ymp).se, confint(pf, Yc; mask = msk).se)
        end
    end
end
