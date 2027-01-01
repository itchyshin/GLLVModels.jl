# With a residual SD small beside the loadings, the first line-search step can leave the
# region where the REML criterion can be computed. The search then stopped near its start
# and was reported as converged (#2172).
using Test, GLLVModels, LinearAlgebra, Random

@testset "Gaussian REML with a small residual SD (#2172)" begin
    GM = GLLVModels
    for algorithm in (:lbfgs, :ai_reml), sd in (0.3, 0.1, 0.01), seed in 1:4
        rng = MersenneTwister(300000 + seed)
        X = randn(rng, 8, 120, 3)
        y = 2 .* randn(rng, 8, 2) * randn(rng, 2, 120) .+ sd .* randn(rng, 8, 120)
        fit = fit_gaussian_reml(y, X; K = 2, algorithm)
        @test fit.converged
        @test fit.σ_eps ≈ sd rtol = 0.1

        # The gradient at the answer, relative to the number of observations.
        θ = vcat(GM.pack_lambda(fit.Λ), log(fit.σ_eps))
        g = similar(θ)
        f = GM._gaussian_reml_negloglik_and_grad!(g, y, X, θ, 8, 2)
        @test maximum(abs, g) <= 1e-6 * length(y)
        @test -f ≈ fit.reml_loglik rtol = 1e-9
    end

    # A search cut short is not reported as converged.
    rng = MersenneTwister(300001)
    X = randn(rng, 8, 120, 3)
    y = 2 .* randn(rng, 8, 2) * randn(rng, 2, 120) .+ 0.1 .* randn(rng, 8, 120)
    for algorithm in (:lbfgs, :ai_reml)
        @test !fit_gaussian_reml(y, X; K = 2, algorithm, iterations = 3).converged
    end
end
