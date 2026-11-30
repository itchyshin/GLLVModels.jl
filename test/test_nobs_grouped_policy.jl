# Maintainer decision 2026-11-28 RULE A (refs #1538, #1553, #1616): nobs counts
# every cell (zero-weight included); BIC uses effective n.
using Test, Random, Distributions
using GLLVModels
import GLLVModels: nobs
using GLLVModels: StatsAPI

@testset "nobs / BIC RULE A — weights and trials (refs #1538, #1553, #1616)" begin
    Random.seed!(1)

    @testset "weighted Poisson: nobs(fit, Y; weights=...) (#1538)" begin
        p, n = 3, 10
        Y = rand(Poisson(2), p, n)
        w = ones(p, n)
        w[:, 1] .= 0
        fit = fit_gllvm(Y; family = Poisson(), K = 1, weights = w, iterations = 200)
        @test StatsAPI.nobs(fit, Y; weights = w) == p * n
        n_eff = count(w .> 0)
        @test StatsAPI.bic(fit, Y; weights = w) ≈
            StatsAPI.dof(fit) * log(n_eff) - 2 * fit.loglik
    end

    @testset "weighted PoissonFit: nobs and bic (#1538, #1616)" begin
        p, n = 4, 20
        Y = [rand(Poisson(3)) for _ in 1:p, _ in 1:n]
        W = 0.5 .+ rand(p, n)
        W[:, 1] .= 0
        fw = fit_gllvm(Y; family = Poisson(), K = 1, weights = W, iterations = 150)
        @test fw.weights !== nothing
        @test StatsAPI.nobs(fw, Y) == p * n
        n_eff = count(W .> 0)
        @test StatsAPI.bic(fw, Y) ≈ StatsAPI.dof(fw) * log(n_eff) - 2 * fw.loglik
        fu = fit_gllvm(Y; family = Poisson(), K = 1, iterations = 150)
        @test fu.weights === nothing
        @test StatsAPI.nobs(fu, Y) == p * n
        @test StatsAPI.bic(fu, Y) ≈
            StatsAPI.dof(fu) * log(p * n) - 2 * StatsAPI.loglikelihood(fu)
    end

    @testset "binomial trials: nobs and bic(fit, Y; N=...) (#1553)" begin
        Random.seed!(1127)
        p, n = 6, 10
        N = fill(10, p, n)
        Y = rand(0:10, p, n)
        fit = fit_gllvm(Y; family = Binomial(), K = 1, N = N, iterations = 100)
        @test StatsAPI.nobs(fit, Y; N = N) == p * n
        n_eff = sum(N)
        @test StatsAPI.bic(fit, Y; N = N) ≈
            StatsAPI.dof(fit) * log(n_eff) - 2 * StatsAPI.loglikelihood(fit)
        Y0 = rand(Bool, p, n)
        fit0 = fit_binomial_gllvm(Y0; K = 1, iterations = 80)
        @test StatsAPI.nobs(fit0, Y0) == p * n
    end
end