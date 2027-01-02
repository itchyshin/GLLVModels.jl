# NB1 per-species fit: a second optimum with the factor on the other species (refs #2353).
#
# The usual start puts nearly all of the factor on one species and stops there; the random
# `n_init` starts can do the same. The fit is then also started with the factor on each other
# species, and the higher log-likelihood is kept.

using GLLVModels, Test, Random, Distributions, LinearAlgebra, StableRNGs

nb1_value(fit, Y) = GLLVModels.nb1_grouped_marginal_loglik_laplace(Y, fit.Λ, fit.β,
    fit.φ[fit.group]; hessian = :observed)

@testset "NB1 per-species fit reaches the higher optimum (#2353)" begin
    r = StableRNG(8)
    n, p = 200, 2
    β = log(2) .+ rand(r, p) .* log(3)
    λ = 0.6 .* randn(r, p)
    z = randn(r, n)
    Y = [rand(r, NegativeBinomial(exp(β[t] + λ[t] * z[i]), 0.5)) for t in 1:p, i in 1:n]

    fit = GLLVModels.fit_nb1_gllvm_grouped(Y; K = 1)
    @test fit.loglik > -875.5        # the single start stops at -876.06
    @test fit.converged
    @test nb1_value(fit, Y) ≈ fit.loglik atol = 1e-6

    # A caller's start is used as given.
    given = GLLVModels.fit_nb1_gllvm_grouped(Y; K = 1, Λ_init = copy(fit.Λ))
    @test given.loglik ≈ fit.loglik atol = 1e-4
end
