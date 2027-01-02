# Bootstrap intervals of a fit made from a `Y` with `missing` cells, for the five fit types with a
# bootstrap that take no `mask` in `confint`: TweedieFit, BetaBinomialFit, OrderedBetaFit,
# GllvmCovFit and OrdinalPerTraitCovFit. Their refits used every simulated cell, also those the
# data do not have, so the intervals were those of a larger data set. The refits now leave the
# same cells out as the fit did.
using Test, GLLVModels, StableRNGs, Logging, Distributions

@testset "bootstrap refits use the observed cells only" begin
    G = GLLVModels
    rng = StableRNG(20261225)
    p, n = 4, 50
    logistic(x) = 1 / (1 + exp(-x))
    X = randn(rng, p, n, 1)
    E = [0.3, -0.2, 0.1, 0.4] .+ [0.8, -0.5, 0.6, 0.4] * randn(rng, 1, n)
    Yp = Float64.([sum(rand(rng, 12) .< logistic(e + 0.4x - 0.5)) for (e, x) in zip(E, X[:, :, 1])])
    Yt = [u < 0.25 ? 0.0 : exp(e + 0.5z) for (u, e, z) in zip(rand(rng, p, n), E, randn(rng, p, n))]
    Yb = [sum(rand(rng, 8) .< logistic(e + 0.9z)) for (e, z) in zip(E, randn(rng, p, n))]
    Yo = [u < 0.12 ? 0.0 : u > 0.88 ? 1.0 : clamp(logistic(e + 0.6z), 0.02, 0.98)
          for (u, e, z) in zip(rand(rng, p, n), E, randn(rng, p, n))]
    N = fill(8, p, n)
    M = trues(p, n); M[1:2, 1:15] .= false; M[3, 20:30] .= false
    gaps(Y, M) = (Z = Matrix{Union{Missing, eltype(Y)}}(Y); Z[.!M] .= missing; Z)
    # Per-trait ordinal has 150 sites: with 50, about half of the bootstrap refits have a runaway
    # loading and are rightly reported as not converged (#1290), so too few are left for an interval.
    no = 3n
    Xo = randn(rng, p, no, 1)
    Eo = [0.3, -0.2, 0.1, 0.4] .+ [0.9, -0.9, 0.9, 0.9] * randn(rng, 1, no)
    Yc = [1 + (l > -0.7) + (l > 0.8) for l in Eo .+ 0.5 .* Xo[:, :, 1] .+ randn(rng, p, no)]
    Mo = repeat(M, 1, 3)

    # (label, Y, fitter, confint keywords, a value of the family for the unobserved cells, mask)
    cases = Any[
        ("Tweedie", Yt, Y -> fit_tweedie_gllvm(Y; K = 1), (;), 3.0, M),
        ("beta-binomial", Yb, Y -> fit_beta_binomial_gllvm(Y; K = 1, N = N), (; N = N), 8, M),
        ("ordered beta", Yo, Y -> fit_ordered_beta_gllvm(Y; K = 1), (;), 1.0, M),
        ("covariate, Poisson", Yp, Y -> fit_gllvm_cov(Y; family = Poisson(), X = X, K = 1), (; X = X), 40.0, M),
        ("covariate, per-trait ordinal", Yc, Y -> fit_ordinal_gllvm_pertrait_cov(Y; X = Xo, K = 1), (; X = Xo), 3, Mo),
    ]
    with_logger(NullLogger()) do
        for (label, Y, fitter, kw, other, M) in cases
            @testset "$label" begin
                Ym = gaps(Y, M)
                fit = fitter(Ym)
                ad = G._family_ci(fit, Ym; kw...)
                draw = ad.simulate(StableRNG(1))
                @test size(draw) == size(Y) && !any(ismissing, draw)
                one = ad.refit(draw)
                # the refit is the fit of the same draw with the same cells missing
                ref = G._family_ci(fitter(gaps(draw, M)), gaps(draw, M); kw...).θ
                @test one !== nothing && one.θ == ref
                # what the draw holds in those cells does not matter
                changed = copy(draw); changed[.!M] .= other
                @test ad.refit(changed).θ == one.θ
                # it was the fit of the complete draw
                @test !isapprox(one.θ, G._family_ci(fitter(draw), draw; kw...).θ; rtol = 1e-3)

                b = confint(fit, Ym; method = :bootstrap, n_boot = 14, seed = 3, parm = "beta", kw...)
                @test b.n_converged >= 10
                @test all(isfinite, b.lower) && all(b.lower .< b.upper)
                # a complete Y does not say which cells the fit left out: refused here too, and a
                # warning for a continuous response, which may have been rounded
                boot(Z) = confint(fit, Z; method = :bootstrap, n_boot = 1, kw...)
                if label in ("Tweedie", "ordered beta")
                    @test_logs (:warn, r"does not reproduce") match_mode = :any boot(Y)
                else
                    @test_throws ArgumentError boot(Y)
                end

                # nothing missing: every cell is used, as before
                full = fitter(Y)
                a0 = G._family_ci(full, Y; kw...)
                d0 = a0.simulate(StableRNG(2))
                @test a0.refit(d0).θ == G._family_ci(fitter(d0), d0; kw...).θ
            end
        end
    end
end
