using GLLVModels, Test, Random, Distributions
using GLLVModels: StatsAPI

@testset "bic(fit) StatsAPI parity (#1479)" begin
    @testset "PoissonFit — fit-only bic matches bic(fit, Y)" begin
        Random.seed!(42)
        Y = rand(Poisson(2), 4, 30)
        fit = fit_poisson_gllvm(Y; K = 1, iterations = 100)
        @test isfinite(StatsAPI.aic(fit))
        @test isfinite(StatsAPI.bic(fit))
        @test StatsAPI.nobs(fit) == StatsAPI.nobs(fit, Y)
        @test StatsAPI.bic(fit) ≈ StatsAPI.bic(fit, StatsAPI.nobs(fit))
        @test StatsAPI.bic(fit) ≈ StatsAPI.bic(fit, Y)
        @test StatsAPI.bic(fit) ≈
              StatsAPI.dof(fit) * log(StatsAPI.nobs(fit)) - 2 * StatsAPI.loglikelihood(fit)
    end

    @testset "GllvmFit — bic(fit) agrees with bic(fit, Y) (#1569 pattern)" begin
        Random.seed!(1127)
        Y = randn(5, 12)
        fit = fit_gaussian_gllvm(Y; K = 1)
        pn = 5 * 12
        @test StatsAPI.nobs(fit) == pn
        @test StatsAPI.bic(fit) ≈ StatsAPI.bic(fit, Y)
        @test StatsAPI.bic(fit) ≈ StatsAPI.bic(fit, StatsAPI.nobs(fit))
    end

    @testset "GllvmCovFit — bic(fit) without passing Y" begin
        Random.seed!(1479)
        p, n, K = 4, 35, 1
        X = reshape(randn(p, n), p, n, 1)
        x = vec(X[1, :, 1])
        Y = [rand(Poisson(exp(0.1 + 0.3 * x[s]))) for t in 1:p, s in 1:n]
        fit = fit_gllvm_cov(Y; family = Poisson(), X = X, K = K, iterations = 80)
        @test fit.n_sites == n
        @test StatsAPI.nobs(fit) == p * n
        @test StatsAPI.bic(fit) ≈ StatsAPI.bic(fit, Y)
    end

    @testset "bic(fit, n) and bic(fit, Y) overloads unchanged" begin
        Random.seed!(147902)
        Y = rand(Poisson(2), 3, 20)
        fit = fit_poisson_gllvm(Y; K = 1, iterations = 80)
        n_explicit = 99
        @test StatsAPI.bic(fit, n_explicit) ≈
              StatsAPI.dof(fit) * log(n_explicit) - 2 * StatsAPI.loglikelihood(fit)
        @test StatsAPI.bic(fit, Y) ≈
              StatsAPI.dof(fit) * log(StatsAPI.nobs(fit, Y)) - 2 * StatsAPI.loglikelihood(fit)
    end
end