# dof / aic / bic of a Gaussian fit with loadings pinned by `lambda_constraint`
# (lane f8-04-1214).
#
# `_nparams(::GllvmFit)` counted every packed loading, p·K − K(K−1)/2, whether or not
# `lambda_constraint` pinned it. A pinned loading is a constant, not a parameter: the Wald
# routes give it SE 0 (#794) and gllvmTMB's df is the number of free parameters. With p = 6,
# K = 2 and a two-block simple structure the fit reported dof = 12 where the model has 7
# (6 free loadings + σ_eps), so AIC was 10 too high and BIC 5·log(n) too high.
using Test
using Random
using LinearAlgebra
using GLLVModels

@testset "Gaussian dof with lambda_constraint pins" begin
    rng = MersenneTwister(3); p, n, K = 6, 300, 2
    Λ = [1 0; 0.8 0; 0.6 0; 0 1; 0 0.7; 0 0.5]
    y = Λ * randn(rng, K, n) .+ 0.5 .* randn(rng, p, n)
    M = fill(NaN, p, K); M[4:6, 1] .= 0; M[1:3, 2] .= 0

    free = fit_gaussian_gllvm(y; K = K)
    pinned = fit_gaussian_gllvm(y; K = K, lambda_constraint = M)

    # Unconstrained fit: unchanged, p·K − K(K−1)/2 loadings + σ_eps.
    @test dof(free) == p * K - 1 + 1 == 12

    # Constrained fit: 6 free loadings + σ_eps.
    nfree_loadings = count(isnan, M)
    @test nfree_loadings == 6
    @test dof(pinned) == nfree_loadings + 1
    # Independent count: the parameters the Wald table treats as estimated (SE > 0).
    ci = confint(pinned; y = y)
    @test dof(pinned) == count(>(0), ci.se)
    @test count(==(0), ci.se) == length(ci.se) - dof(pinned)

    ll = loglikelihood(pinned)
    @test aic(pinned) ≈ 2 * 7 - 2 * ll
    @test bic(pinned, p * n) ≈ 7 * log(p * n) - 2 * ll

    # A pin to a non-zero constant is not a parameter either.
    M2 = fill(NaN, p, K); M2[1, 1] = 1.0
    one_pin = fit_gaussian_gllvm(y; K = K, lambda_constraint = M2)
    @test dof(one_pin) == dof(free) - 1
    # An all-NaN constraint pins nothing.
    none = fit_gaussian_gllvm(y; K = K, lambda_constraint = fill(NaN, p, K))
    @test dof(none) == dof(free)
end
