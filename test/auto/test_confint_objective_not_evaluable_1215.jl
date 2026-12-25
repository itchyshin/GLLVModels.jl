# confint / stderror / vcov when the fit's log-likelihood cannot be evaluated on the data
# given. The adapters return the barrier 1e12 when their marginal throws, so at the fitted
# values the finite-difference Hessian was that of a constant: NaN for every term,
# `pd_hessian = false`, no message. The usual way there was a fit made from a `Y` with
# `missing` cells. The six fit types of the first loop now read those cells as unobserved and
# get intervals (test_confint_missing_cells_no_mask_types_1223.jl checks the numbers), so the
# refusal and its count of `missing` cells are checked on hand-made adapters below.
using Test, GLLVModels, Random, Distributions, Logging

@testset "confint refuses an objective it cannot evaluate" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 50
    z = randn(rng, n); lam = [0.8, -0.5, 0.6, 0.3]
    eta = 0.3 .+ lam * z'
    Yg = eta .+ 0.5 .* randn(rng, p, n)
    Yc = [rand(rng, Poisson(exp(e))) for e in eta]
    Ypos = exp.(Yg)
    Yb = [rand(rng, Binomial(5, 1 / (1 + exp(-e)))) for e in eta]
    # Overdispersed counts for the beta-binomial fit: on the binomial `Yb` its phi runs off to the
    # binomial limit, that fit is not converged, and Wald is refused (#1608).
    rbb = MersenneTwister(1608)
    Ybb = [(m = 1 / (1 + exp(-e)); rand(rbb, Binomial(5, rand(rbb, Beta(2m, 2 * (1 - m)))))) for e in eta]
    Yu = clamp.(1 ./ (1 .+ exp.(-Yg)), 0.01, 0.99)
    Ypz = Ypos .* (rand(rng, p, n) .> 0.3)
    X = randn(rng, p, n, 1)
    Ni = fill(5, p, n); Nf = Float64.(Ni)
    cells = [(2, 3), (1, 7), (4, 20), (3, 11), (2, 40)]
    wm(Y) = (Z = Matrix{Union{Missing, eltype(Y)}}(Y); for c in cells; Z[c...] = missing; end; Z)

    # (label, complete Y, fitter, confint keywords, fit type)
    cases = Any[
        ("covariate fit, Poisson", Yc, Y -> fit_gllvm_cov(Y; X = X, family = Poisson(), K = 1), (; X = X), GllvmCovFit),
        ("covariate fit, Binomial", Yb, Y -> fit_gllvm_cov(Y; X = X, family = Binomial(), N = Ni, K = 1),
         (; X = X, N = Ni), GllvmCovFit),
        ("covariate fit, NB2", Yc, Y -> fit_gllvm_cov(Y; X = X, family = NegativeBinomial(), K = 1), (; X = X), GllvmCovFit),
        ("row effect", Yc, Y -> fit_roweffect_gllvm(Y; family = Poisson(), K = 1), (;), RowEffectFit),
        ("beta-binomial", Ybb, Y -> GLLVModels.fit_beta_binomial_gllvm(Y; K = 1, N = Nf), (; N = Nf), BetaBinomialFit),
        ("Tweedie", Ypz, Y -> fit_tweedie_gllvm(Y; K = 1), (;), TweedieFit),
        ("ordered beta", Yu, Y -> fit_ordered_beta_gllvm(Y; K = 1), (;), OrderedBetaFit),
    ]
    with_logger(NullLogger()) do
        for (label, Y0, fitter, kw, T) in cases
            @testset "$label" begin
                Ym = wm(Y0)
                fit = fitter(Ym)                      # the fitter reads `missing` as unobserved
                @test fit isa T && isfinite(fit.loglik)
                ci = confint(fit, Ym; kw...)          # was: every se NaN, pd_hessian = false
                @test all(isfinite, ci.se[startswith.(ci.term, "beta")])
                @test size(vcov(fit, Ym; kw...)) == (length(ci.term), length(ci.term))
                # an adapter that cannot read the `missing` cells: refused, with their number
                bad = GLLVModels._FamilyCI(zeros(2), x -> 1e12, ["a", "b"], fill(:linear, 2),
                                           r -> zeros(1, 1), y -> zeros(2))
                e = try GLLVModels._ci_require_objective(fit, bad, Ym); nothing catch err; err end
                @test e isa ArgumentError && occursin("5 `missing` cell(s)", e.msg) &&
                      occursin(string(nameof(T)), e.msg)
                # the message offers the bootstrap only where there is one
                @test e isa ArgumentError && occursin("method = :bootstrap still works", e.msg) == (T !== RowEffectFit)
            end
        end
        @testset "bootstrap on data with missing cells still works" begin
            _, Y0, fitter, kw, _ = cases[1]
            Ym = wm(Y0)
            b = confint(fitter(Ym), Ym; method = :bootstrap, n_boot = 12, seed = 1, parm = "beta", kw...)
            @test b.n_converged >= 10
            @test all(isfinite, b.lower) && all(isfinite, b.upper) && all(b.lower .< b.upper)
        end
        @testset "a fit on complete data is unchanged" begin
            for (label, Y0, fitter, kw, T) in cases[[1, 4]]
                fit = fitter(Y0)
                ci = confint(fit, Y0; kw...)
                @test all(isfinite, ci.se) && ci.pd_hessian
            end
        end
        @testset "the check itself" begin
            f = GLLVModels._ci_require_objective
            mk(nll) = GLLVModels._FamilyCI(zeros(2), nll, ["a", "b"], fill(:linear, 2), r -> zeros(1, 1), y -> zeros(2))
            fit = fit_gllvm(Yc; family = Poisson(), K = 1)
            @test f(fit, mk(x -> sum(abs2, x)), Yc) === nothing
            @test_throws ArgumentError f(fit, mk(x -> 1e12), Yc)
            @test_throws ArgumentError f(fit, mk(x -> NaN), Yc)
            @test_throws ArgumentError f(fit, mk(x -> error("no")), Yc)
        end
    end
end
