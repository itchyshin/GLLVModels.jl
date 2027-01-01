# `fit_gaussian_reml` searches by AI-REML unless `algorithm = :lbfgs` is asked for (#2172).
# Standalone: julia --project=. test/auto/test_reml_default_search.jl
using Test, GLLVModels, LinearAlgebra, Random

@testset "Gaussian REML: AI-REML is the default search (#2172)" begin
    rng = MersenneTwister(217230)
    p, n, K = 6, 80, 2
    X = cat(ones(p, n), randn(rng, p, n, 2); dims = 3)
    y = 0.7 .* randn(rng, p, K) * randn(rng, K, n) .+ 0.5 .* randn(rng, p, n) .+ 0.4 .* X[:, :, 2]

    fit = fit_gaussian_reml(y, X; K)
    named = fit_gaussian_reml(y, X; K, algorithm = :ai_reml)
    lbfgs = fit_gaussian_reml(y, X; K, algorithm = :lbfgs)
    @test fit.converged && fit.algorithm === :ai_reml && !fit.fallback_used
    @test fit.reml_loglik == named.reml_loglik && fit.Λ == named.Λ && fit.β == named.β
    @test lbfgs.converged && lbfgs.algorithm === :lbfgs && !lbfgs.fallback_used
    @test fit.reml_loglik ≈ lbfgs.reml_loglik atol = 1e-6
    @test fit.σ_eps ≈ lbfgs.σ_eps rtol = 1e-4
    @test fit.Λ * fit.Λ' ≈ lbfgs.Λ * lbfgs.Λ' rtol = 1e-3

    # Trait intercepts only: the answer is a formula, so the default runs no search. The bridge
    # fits this design and gives the same answer as L-BFGS.
    X1 = zeros(p, n, p)
    for t in 1:p
        X1[t, :, t] .= 1
    end
    closed = fit_gaussian_reml(y, X1; K)
    search = fit_gaussian_reml(y, X1; K, algorithm = :lbfgs)
    @test closed.converged && closed.algorithm === :closed_form
    @test closed.reml_loglik ≈ search.reml_loglik atol = 1e-6
    bridge = bridge_fit(; y, family = "gaussian", d = K, options = Dict{String, Any}("reml" => true))
    @test bridge.converged && bridge.iterations == 0    # the closed form, so not L-BFGS
    @test bridge.loglik ≈ search.reml_loglik atol = 1e-6
    @test bridge.sigma_eps ≈ search.σ_eps rtol = 1e-4

    @test_throws ArgumentError fit_gaussian_reml(y, X; K, algorithm = :newton)
end
