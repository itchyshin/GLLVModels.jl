# predictive_check(fit, y) with `missing` cells in `y` and no `mask` keyword.
#
# The observed statistic was computed on the whole row: `mean` of a row holding a `missing`
# is `missing`, and `isfinite(missing)` in an `if` stopped the call with
# "TypeError: non-boolean (Missing) used in boolean context". The fitters read `missing` as
# unobserved, so the check does too: it is the call with `mask = observed_mask(y)`.
using Test, Random, GLLVModels, Distributions

@testset "predictive_check reads missing cells as unobserved" begin
    rng = MersenneTwister(1)
    p, n = 4, 40
    eta = 0.3 .+ [0.8, -0.5, 0.6, 0.3] * randn(rng, n)'
    Yg = eta .+ 0.5 .* randn(rng, p, n)
    Yc = [rand(rng, Poisson(exp(e))) for e in eta]
    cells = [(2, 3), (1, 7), (4, 20), (3, 11), (2, 30), (1, 31)]
    withmissing(Y) = (Z = Matrix{Union{Missing, eltype(Y)}}(Y); for c in cells; Z[c...] = missing; end; Z)

    fits = [("Gaussian", Yg, Y -> fit_gllvm(Y; family = Normal(), K = 1)),
            ("Poisson", Yc, Y -> fit_poisson_gllvm(Y; K = 1))]
    @testset "$name" for (name, Y0, fitter) in fits
        Ym = withmissing(Y0)
        msk = observed_mask(Ym)
        fit = fitter(Ym)
        out = predictive_check(fit, Ym; nsim = 30, rng = MersenneTwister(2))
        ref = predictive_check(fit, Y0; nsim = 30, rng = MersenneTwister(2), mask = msk)
        @test out.stat == ref.stat && out.trait == ref.trait
        @test out.observed ≈ ref.observed rtol = 1e-12
        @test out.p_value == ref.p_value
        @test out.sim_mean ≈ ref.sim_mean rtol = 1e-12
        @test all(isfinite, out.observed) && all(isfinite, out.p_value)
        # the observed mean is the mean of the observed cells of each trait
        @test out.observed[1:p] ≈ [sum(Y0[t, i] for i in 1:n if msk[t, i]) / count(msk[t, :]) for t in 1:p] rtol = 1e-12
        # missing cells with a matching mask: same result; a mask that calls a missing cell observed is refused
        @test predictive_check(fit, Ym; nsim = 30, rng = MersenneTwister(2), mask = msk).p_value == ref.p_value
        bad = copy(msk); bad[2, 3] = true
        @test_throws ArgumentError predictive_check(fit, Ym; nsim = 30, mask = bad)
    end

    @testset "complete y is unchanged" begin
        fit = fit_gllvm(Yg; family = Normal(), K = 1)
        a = predictive_check(fit, Yg; nsim = 30, rng = MersenneTwister(2))
        b = predictive_check(fit, Yg; nsim = 30, rng = MersenneTwister(2), mask = trues(p, n))
        @test a.observed ≈ b.observed rtol = 1e-12
        @test a.p_value == b.p_value
        @test_throws DimensionMismatch predictive_check(fit, Yg; nsim = 30, mask = trues(p + 1, n))
    end
end
