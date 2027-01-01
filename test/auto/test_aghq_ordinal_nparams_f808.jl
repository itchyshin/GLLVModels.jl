using GLLVModels, Test, Random, Logging

# `OrdinalPerTraitAGHQFit` had no `_nparams` method, so the count fell to the generic fallback
# (intercepts and loadings only) and left out the free cutpoints: 8 where the Laplace fit of
# the same model counts 16 (4 traits, 4 categories, K = 1). The count feeds AIC and BIC
# comparisons (`compare_fits_dep_vs_two_psi`, `select_lv`).
@testset "ordinal AGHQ fit counts its cutpoints" begin
    G = GLLVModels
    quiet(f) = with_logger(f, NullLogger())
    rng = Xoshiro(808); p, n = 4, 80
    z = randn(rng, n); λ = [0.8, -0.5, 0.6, 0.4]
    # four categories on traits 1 to 3, three on trait 4 (unequal cutpoint counts)
    cut(t) = t == 4 ? [-0.4, 0.6] : [-0.6, 0.3, 1.1]
    Y = [1 + count(c -> λ[t] * z[s] + 0.9 * randn(rng) > c, cut(t)) for t in 1:p, s in 1:n]
    @test [maximum(Y[t, :]) for t in 1:p] == [4, 4, 4, 3]

    for K in (1, 2)
        lap = quiet(() -> fit_ordinal_gllvm_pertrait(Y; K = K))
        expected = p + (p * K - div(K * (K - 1), 2)) + sum(lap.C .- 2)
        @test G._nparams(lap) == expected
        for aghq in (1, 5)                      # aghq = 1 wraps the Laplace fit in the same type
            fit = quiet(() -> G.fit_ordinal_gllvm_pertrait_aghq(Y; K = K, aghq = aghq))
            @test fit isa G.OrdinalPerTraitAGHQFit
            @test G._nparams(fit) == expected
            @test G._nparams(fit) == length(fit.theta_packed)
        end
    end
end
