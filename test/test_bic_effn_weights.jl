# Shinichi ruling (2026-11-28): nobs counts all cells; BIC uses effective n (weight > 0).
# Twin: gllvmTMB #1905 (BIC leg). refs #1538
using Test
using GLLVModels
using Distributions: Poisson
using Random

@testset "weighted Poisson nobs vs bic effective n (cursor-cloud-1129)" begin
    rng = Xoshiro(1129)
    p, n, K = 4, 11, 1
    Y = [rand(rng, Poisson(2)) for _ in 1:p, _ in 1:n]
    w = ones(n)
    w[1:5] .= 0
  import GLLVModels.StatsAPI: nobs, bic, dof, aic, loglikelihood

    fit = fit_gllvm(Y; family = Poisson(), K = K, weights = w, iterations = 250)
    @test fit.weights !== nothing
    @test nobs(fit, Y) == p * n
    n_eff = count(fit.weights .> 0)
    @test n_eff == p * (n - 5)
    @test bic(fit, Y) ≈ dof(fit) * log(n_eff) - 2 * fit.loglik
    @test bic(fit, n_eff) ≈ bic(fit, Y)
    @test bic(fit) ≈ bic(fit, Y)
    @test_throws ArgumentError loglikelihood(fit)
    @test_throws ArgumentError aic(fit)

    W2 = ones(p, n)
    W2[2, :] .= 2
    fit2 = fit_gllvm(Y; family = Poisson(), K = K, weights = W2, iterations = 250)
    Yd = vcat(Y, Y[2:2, :])
    fit_d = fit_gllvm(Yd; family = Poisson(), K = K, iterations = 250)
    @test nobs(fit2, Y) == p * n
    @test nobs(fit_d, Yd) == (p + 1) * n
    @test dof(fit2) != dof(fit_d)
    @test !isapprox(bic(fit2, Y), bic(fit_d, Yd); rtol = 1e-6)
end