using GLLVModels, Test, Random
using Distributions: Poisson

# `confint(fit, Y; mask = M)` for fit types whose `_family_ci` adapter cannot use a mask
# must throw an ArgumentError that names the fit type. Before this, the adapters absorbed
# `mask` in `kwargs...` and returned intervals from the full-`Y` objective, which is not
# the objective that produced the masked fit (#775). The complete `Y` without the mask is that
# same wrong objective, so it is refused for a masked fit too (a warning for a continuous
# response); for an unmasked fit those calls work.

@testset "confint refuses a mask the adapter cannot use (#775)" begin
    rng = MersenneTwister(775)
    p, n, K = 4, 40, 1
    mk = trues(p, n); mk[:, 1:10] .= false
    # fit_roweffect_gllvm refuses a site with no observed cell, so its case gets a mask
    # that leaves every site at least one observed cell (what is tested is unchanged)
    mkr = trues(p, n); mkr[1:2, 1:10] .= false

    Yc = Float64.(rand(rng, 0:6, p, n)); Yc[rand(rng, p, n) .< 0.2] .= 0.0
    Yc[.!mk] .= 1e-3
    Nb = fill(5, p, n)
    Yb = rand(rng, 0:5, p, n); Yb[.!mk] .= 0
    Yu = clamp.(rand(rng, p, n), 0.0, 1.0); Yu[1, 1:5] .= 0.0; Yu[2, 1:5] .= 1.0
    Yu[.!mk] .= 0.5
    Yp = rand(rng, 0:5, p, n); Yp[.!mk] .= 0
    X = randn(rng, p, n, 1)
    # Row effects: every site has positive counts. In `Yp` the first ten sites are all zero, their
    # effects run off to -Inf, and the log-likelihood is the same with and without the masked cells.
    Yr = rand(MersenneTwister(776), 1:6, p, n)
    Yo = rand(rng, 1:3, p, n); Yo[1, :] .= rand(rng, 1:3, n)
    # The per-trait covariate ordinal case needs an interior maximum. On the unstructured `Yo`
    # its unmasked fit has a runaway loading (|Λ| = 37.5, gradient 0.5) and is rightly reported
    # as not converged (#1290), so it gets ordinal data with one latent variable.
    ro = MersenneTwister(777)
    eta = [1.0, -0.8, 0.8, 1.0] .* randn(ro, 1, n)
    Yl = [1 + (u > 1 / (1 + exp(1 + e))) + (u > 1 / (1 + exp(e - 1))) for (u, e) in zip(rand(ro, p, n), eta)]

    iters = 120
    cases = [
        ("TweedieFit", mk, m -> fit_tweedie_gllvm(Yc; K = K, mask = m, iterations = iters), Yc, (;)),
        ("BetaBinomialFit", mk, m -> fit_beta_binomial_gllvm(Yb; K = K, N = Nb, mask = m, iterations = iters), Yb, (N = Nb,)),
        ("OrderedBetaFit", mk, m -> fit_ordered_beta_gllvm(Yu; K = K, mask = m, iterations = iters), Yu, (;)),
        ("RowEffectFit", mkr, m -> fit_roweffect_gllvm(Yr; family = Poisson(), K = K, mask = m, iterations = iters), Yr, (;)),
        ("GllvmCovFit", mk, m -> fit_gllvm_cov(Yp; family = Poisson(), X = X, K = K, mask = m, iterations = iters), Yp, (X = X,)),
        ("OrdinalPerTraitCovFit", mk, m -> fit_ordinal_gllvm_pertrait_cov(Yl; X = X, K = K, mask = m, iterations = iters), Yl, (X = X,)),
    ]

    for (name, mfit, fitter, Y, kw) in cases
        @testset "$name" begin
            fit = fitter(mfit)
            @test string(nameof(typeof(fit))) == name
            @test fit.converged
            msg = try
                confint(fit, Y; method = :wald, mask = mfit, kw...)
                nothing
            catch e
                e isa ArgumentError ? sprint(showerror, e) : rethrow()
            end
            @test msg !== nothing
            @test msg !== nothing && occursin(name, msg) && occursin("mask", msg)
            # these six types do read `missing` cells, so the message says what to do instead
            @test msg !== nothing && occursin("Pass a Y with `missing`", msg)
            # a mask of the wrong shape is still refused with the shape message
            @test_throws ArgumentError confint(fit, Y; method = :wald, mask = trues(p + 1, n), kw...)
            # the complete Y does not reproduce the masked fit's log-likelihood
            # (a continuous response could also have been rounded after the fit: a warning)
            if name in ("TweedieFit", "OrderedBetaFit")
                @test_logs (:warn, r"does not reproduce") confint(fit, Y; method = :wald, kw...)
                @test_logs (:warn, r"does not reproduce") confint(fit, Y; method = :wald, mask = trues(p, n), kw...)
            else
                @test_throws ArgumentError confint(fit, Y; method = :wald, kw...)
                @test_throws ArgumentError confint(fit, Y; method = :wald, mask = trues(p, n), kw...)
            end
            # an all-observed mask is the unmasked call
            fit = fitter(nothing)
            @test fit.converged
            @test isequal(confint(fit, Y; method = :wald, mask = trues(p, n), kw...).se,
                          confint(fit, Y; method = :wald, kw...).se)
            # unmasked calls keep working and are deterministic
            a = confint(fit, Y; method = :wald, mask = nothing, kw...)
            b = confint(fit, Y; method = :wald, kw...)
            @test isequal(a.se, b.se) && isequal(a.estimate, b.estimate)
            @test length(b.term) > 0
        end
    end

    # fit types that do use the mask are unaffected
    # (the exponential family needs a strictly positive response, #730, so it gets its own Y)
    Ye = max.(Yc, 0.1)
    fe = fit_exponential_gllvm(Ye; K = K, mask = mk, iterations = iters)
    @test fe.converged
    @test length(confint(fe, Ye; method = :wald, mask = mk).term) > 0
    # ordinal fits now accept the mask (refs the ordinal-ci-mask decision, 15 Dec)
    for fo in (fit_ordinal_gllvm(Yo; K = K, mask = mk, iterations = iters),
               fit_ordinal_gllvm_pertrait(Yo; K = K, mask = mk, iterations = iters))
        @test fo.converged
        ci = confint(fo, Yo; method = :wald, mask = mk)
        @test all(isfinite, ci.se)
    end
end
