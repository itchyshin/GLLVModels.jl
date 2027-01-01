# Wald intervals of an ordinal fit with an empty category. Its two cutpoints sit almost
# together, so a finite-difference step of the Hessian moves one past the other. The order
# check of `ordinal_marginal_loglik_laplace` (PR 1841) threw there, the interval code read the
# throw as its 1e12 barrier, and every standard error came back NaN with no term named.
using Test, GLLVModels, Random, Distributions

@testset "ordinal Wald intervals with an empty category" begin
    rng = MersenneTwister(1)
    p, n = 4, 90
    η = [0.9, -0.7, 0.5, 0.8] * randn(rng, n)'
    draw = MersenneTwister(11)
    Y = [1 + sum(η[t, s] + rand(draw, Logistic()) .> [-1.2, 0.0, 1.2]) for t in 1:p, s in 1:n]
    others(ci) = [ci.se[i] for i in eachindex(ci.term) if !startswith(ci.term[i], "tau")]

    # Two unseen top categories, kept by the keyword `C`: the unseen cutpoints carry no
    # information, and the loadings must not lose their standard errors with them.
    top = min.(Y, 3)
    seen = confint(fit_ordinal_gllvm(top; K = 1), top)
    for (fitter, m) in ((fit_ordinal_gllvm, 4), (fit_ordinal_gllvm_pertrait, 8))
        ci = confint(fitter(top; K = 1, C = 5), top)
        @test all(isfinite, others(ci))
        @test length(others(ci)) == m
        @test !ci.pd_hessian && !isempty(ci.boundary_terms)
        @test all(startswith("tau"), ci.boundary_terms)
        fitter === fit_ordinal_gllvm && @test others(ci) ≈ others(seen) rtol = 1e-3
    end

    # A category below the top that nobody holds, `C` not given.
    gap = copy(Y); gap[Y .== 2] .= 3
    for fitter in (fit_ordinal_gllvm, fit_ordinal_gllvm_pertrait)
        ci = confint(fitter(gap; K = 1), gap)
        @test all(isfinite, others(ci))
    end

    # The same with a covariate.
    X = reshape(repeat(randn(rng, n)', p), p, n, 1)
    ci = confint(fit_ordinal_gllvm_pertrait_cov(top; X = X, K = 1, C = 5), top; X = X)
    @test all(isfinite, others(ci))

    # Direct calls still refuse decreasing cutpoints.
    Λ = reshape([0.5, 0.4, -0.3, 0.6], 4, 1)
    @test_throws ArgumentError GLLVModels.ordinal_marginal_loglik_laplace(top, Λ, [0.7, -0.5])
end
