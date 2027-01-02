# refs #2326: with as many factors as traits, the residual SD of the shared-residual Gaussian
# model is not identified. This pins what the docstring of `fit_gaussian_gllvm` states.
using GLLVModels, Test, Random, LinearAlgebra, Distributions

@testset "Gaussian K = p: sigma_eps is not identified" begin
    rng = MersenneTwister(2326)
    p, n = 3, 200
    y = [1.0 0 0; 0.5 0.8 0; -0.3 0.4 0.9] * randn(rng, 3, n) .+ 0.7 .* randn(rng, p, n)
    S = Symmetric(y * y' ./ n)          # zero-mean model
    smax = sqrt(eigmin(S))              # largest residual SD that still allows Σ = S
    ll(Λ, σ) = sum(logpdf(MvNormal(zeros(p), Symmetric(Λ * Λ' + σ^2 * I)), y))

    full = fit_gaussian_gllvm(y; K = p)
    less = fit_gaussian_gllvm(y; K = p - 1)
    @test full.converged && less.converged
    @test full.logLik ≈ less.logLik rtol = 1e-8
    @test less.pars.σ_eps ≈ smax rtol = 1e-4
    # Different residual SDs, each with its own loadings, give the fitted log-likelihood.
    for σ in (0.01, 0.5 * smax, 0.9 * smax)
        Λ = Matrix(cholesky(Symmetric(S - σ^2 * I)).L)
        @test ll(Λ, σ) ≈ full.logLik rtol = 1e-8
    end
end
