using GLLVModels, Test, Random, Distributions, ForwardDiff, LinearAlgebra

# #1209: a floor of 1e-8 on each cell's weight in the Laplace log-determinant made the
# log-likelihood wrong wherever a cell's observed curvature is negative. The log-determinant
# now uses the raw weight and the floor stays in the mode search only. A fit with such cells
# gives a warning; its `converged` is not changed (owner ruling, 23 December 2026).

@testset "Beta-binomial Laplace weight floor (#1209)" begin

    @testset "issue cell: negative raw weight; mode search still floors" begin
        f(η) = GLLVModels.betabinomial_logp(0, η, 10, 0.5)
        Wraw = -ForwardDiff.derivative(e -> ForwardDiff.derivative(f, e), 2.0)
        _, Wmode = GLLVModels._bb_score_weight(0, 2.0, 10, 0.5)
        @test Wraw < GLLVModels._BB_WEIGHT_FLOOR
        @test Wmode == GLLVModels._BB_WEIGHT_FLOOR
    end

    @testset "seed 118 reproducer: raw-weight Laplace matches package loglik" begin
        lg(x) = 1 / (1 + exp(-x))
        rng = MersenneTwister(118)
        p, n, Ntrials, phit = 15, 150, 20, 6.0
        Lt = 0.8 .* randn(rng, p)
        bt = 0.3 .* randn(rng, p)
        Y = zeros(Int, p, n)
        for i in 1:n
            z = randn(rng)
            for t in 1:p
                μ = lg(bt[t] + Lt[t] * z)
                Y[t, i] = rand(rng, Binomial(Ntrials, rand(rng, Beta(μ * phit, (1 - μ) * phit))))
            end
        end
        Nt = fill(Ntrials, p, n)
        fit = @test_logs (:warn, r"curves upwards in \d+ of 2250 observed cells") match_mode = :any begin
            GLLVModels.fit_beta_binomial_gllvm(Y; K = 1, N = Nt)
        end
        raw_manual = 0.0
        nfloor = 0
        for i in 1:n
            y = Y[:, i]
            z = GLLVModels._beta_binomial_mode(y, fill(Ntrials, p), fit.Λ, fit.β, fit.φ)
            η = fit.β .+ fit.Λ * z
            W = [-ForwardDiff.derivative(e -> ForwardDiff.derivative(u -> GLLVModels.betabinomial_logp(y[t], u,
                    Ntrials, fit.φ), e), η[t]) for t in 1:p]
            nfloor += count(<(GLLVModels._BB_WEIGHT_FLOOR), W)
            ll = sum(GLLVModels.betabinomial_logp(y[t], η[t], Ntrials, fit.φ) for t in 1:p)
            raw_manual += ll - 0.5 * dot(z, z) - 0.5 * logdet(I + fit.Λ' * (W .* fit.Λ))
        end
        pkg = GLLVModels.betabinomial_marginal_loglik_laplace(Y, Nt, fit.Λ, fit.β, fit.φ)
        @test nfloor > 0
        @test fit.loglik ≈ pkg atol = 1e-9
        @test fit.loglik ≈ raw_manual atol = 1e-6
        @test fit.converged                      # a warning, no change of the flag
        @test GLLVModels._bb_negative_weight_cells(Y, Nt, fit.Λ, fit.β, fit.φ) == (nfloor, p * n)
        # The grouped fitter uses the same kernel and gives the same warning.
        grouped = @test_logs (:warn, r"fit_beta_binomial_gllvm_grouped: .*curves upwards") match_mode = :any begin
            GLLVModels.fit_beta_binomial_gllvm_grouped(Y; K = 1, N = Nt, disp_group = ones(Int, p))
        end
        @test grouped.loglik ≈ fit.loglik atol = 1e-3
    end

    @testset "K = 0: no latent variables, floor cannot bind" begin
        lg(x) = 1 / (1 + exp(-x))
        rng = MersenneTwister(1)
        p, n, Ntrials, phit = 6, 80, 20, 6.0
        bt = 0.5 .* randn(rng, p)
        Y = zeros(Int, p, n)
        for i in 1:n, t in 1:p
            μ = lg(bt[t])
            Y[t, i] = rand(rng, Binomial(Ntrials, rand(rng, Beta(μ * phit, (1 - μ) * phit))))
        end
        Nt = fill(Ntrials, p, n)
        fit = GLLVModels.fit_beta_binomial_gllvm(Y; K = 0, N = Nt)
        @test GLLVModels._bb_negative_weight_cells(Y, Nt, fit.Λ, fit.β, fit.φ) == (0, 0)
        @test fit.converged
    end
end
