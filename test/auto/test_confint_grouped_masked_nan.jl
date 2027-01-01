# `confint` on a grouped-dispersion or per-trait count fit made with a `mask` must not depend
# on the value held in a masked cell. The fitters drop masked cells (`_sanitize_unobserved`),
# so a `Y` with `NaN` there fits; the `confint` adapters for `NBGroupedFit`, `NB1GroupedFit`,
# `NBGroupedCovFit`, `NB1GroupedCovFit`, `BetaBinomialGroupedFit`, `BetaBinomialGroupedCovFit`
# and `TruncatedNegBin2PerTraitFit` ran `round.(Int, Y)` over the whole matrix before the mask
# was applied and threw `InexactError: Int64(NaN)`. Same defect as #730, which fixed the
# zero-truncated Poisson, shared-r zero-truncated NB2 and NB1 adapters only.
#
# The NB2 / NB1 grouped fitters accept a `NaN` at a masked cell, so those cases fit the `NaN`
# matrix itself. The beta-binomial grouped and per-trait zero-truncated NB2 fitters still
# refuse it (their own conversion, outside confint_family.jl), so those cases fit with a valid
# count at the masked cells and only `confint` sees the `NaN`.
using Test
using GLLVModels
using Random
using Distributions: NegativeBinomial, Binomial, Beta

@testset "confint on a masked grouped / per-trait count fit ignores the masked cell's value" begin
    rng = MersenneTwister(1214)
    p, n, K = 4, 60, 1
    lam = [0.8, 0.5, -0.6, 0.7]; b = [0.9, 0.6, 1.1, 0.7]
    x = randn(rng, n); X = reshape(repeat(x', p, 1), p, n, 1)
    Z = randn(rng, n)
    Ynb = [Float64(rand(rng, NegativeBinomial(3.0, 3.0 / (3.0 + exp(b[t] + 0.3 * x[s] + lam[t] * Z[s])))))
           for t in 1:p, s in 1:n]
    # Zero-truncated NB2 draws (redraw until nonzero), from their own rng so the other data do
    # not change. Raising the zeros to 1 instead sends the r of trait 2 to 0 (about 1e-12): that
    # fit is not converged, and Wald is refused.
    rngzt = MersenneTwister(1608)
    function rand_zt(t, s)
        while true
            y = rand(rngzt, NegativeBinomial(3.0, 3.0 / (3.0 + exp(b[t] + 0.3 * x[s] + lam[t] * Z[s]))))
            y > 0 && return Float64(y)
        end
    end
    Yzt = [rand_zt(t, s) for t in 1:p, s in 1:n]
    Ntr = fill(8, p, n)
    Ybb = [Float64(rand(rng, Binomial(8, clamp(rand(rng, Beta(4 * (m = inv(1 + exp(-(0.2 * b[t] + lam[t] * Z[s])))),
                                                           4 * (1 - m))), 1e-9, 1 - 1e-9))))
           for t in 1:p, s in 1:n]
    m = trues(p, n); m[2, 5] = false; m[4, 17] = false; m[1, 33] = false
    cells = ((2, 5), (4, 17), (1, 33))
    withval(Y, v) = (W = copy(Y); for (t, s) in cells; W[t, s] = v; end; W)
    group = [1, 1, 2, 2]

    cases = (
        ("NBGroupedFit", true, Ynb, Y -> fit_nb_gllvm_grouped(Y; K = K, group = group, mask = m), (;)),
        ("NB1GroupedFit", true, Ynb, Y -> fit_nb1_gllvm_grouped(Y; K = K, group = group, mask = m), (;)),
        ("NBGroupedCovFit", true, Ynb, Y -> fit_nb_gllvm_grouped_cov(Y; X = X, K = K, group = group, mask = m), (; X = X)),
        ("NB1GroupedCovFit", true, Ynb, Y -> fit_nb1_gllvm_grouped_cov(Y; X = X, K = K, group = group, mask = m), (; X = X)),
        ("BetaBinomialGroupedFit", false, Ybb,
         Y -> fit_beta_binomial_gllvm_grouped(Y; K = K, N = Ntr, group = group, mask = m), (; N = Ntr)),
        ("BetaBinomialGroupedCovFit", false, Ybb,
         Y -> fit_beta_binomial_gllvm_grouped_cov(Y; X = X, K = K, N = Ntr, group = group, mask = m),
         (; N = Ntr, X = X)),
        ("TruncatedNegBin2PerTraitFit", false, Yzt, Y -> fit_truncated_nbinom2_gllvm_pertrait(Y; K = K, mask = m), (;)),
    )
    for (name, fit_nan, Y, fitter, kw) in cases
        @testset "$name" begin
            Ynan = withval(Y, NaN)
            fit = fitter(fit_nan ? Ynan : withval(Y, 1.0))
            @test string(nameof(typeof(fit))) == name
            @test fit.converged
            ci = confint(fit, Ynan; method = :wald, mask = m, kw...)   # InexactError on main
            @test ci isa NamedTuple
            @test all(isfinite, ci.estimate)
            # the masked cell may hold any value: NaN or any count
            for v in (0.0, 1.0, 5.0)
                @test isequal(confint(fit, withval(Y, v); method = :wald, mask = m, kw...), ci)
            end
            # the covariance route shares the adapter
            @test isequal(vcov(fit, Ynan; mask = m, kw...), vcov(fit, withval(Y, 1.0); mask = m, kw...))
            # a NaN in an OBSERVED cell is still refused, as before
            Ybad = copy(Y); Ybad[3, 7] = NaN
            @test_throws InexactError confint(fit, Ybad; method = :wald, mask = m, kw...)
        end
    end
end
