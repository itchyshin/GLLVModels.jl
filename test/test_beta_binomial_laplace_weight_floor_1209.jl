using GLLVModels, Test, Random, Distributions, ForwardDiff, LinearAlgebra, Logging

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
            GLLVModels.fit_beta_binomial_gllvm_grouped(Y; K = 1, N = Nt, group = ones(Int, p))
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

    # The warning is the only sign of such cells, so every fit gives it, not only the first in a
    # session. A ConsoleLogger obeys `maxlog`; `@test_logs` alone would not show the difference.
    # Bootstrap refits go through the same fitters and stay quiet.
    @testset "every affected fit warns; bootstrap refits do not" begin
        p, n, Ntrials, phit = 4, 40, 20, 3.0
        Nt = fill(Ntrials, p, n)
        X = [isodd(i) ? -1.0 : 1.0 for t in 1:p, i in 1:n, _ in 1:1]
        # No random numbers: the two Julia versions would give different data.
        function affected(shift)
            Λ = [1.0, -0.8, 0.6, 0.9]; β = [0.5, -0.3, 0.2, 0.0]
            Y = zeros(Int, p, n)
            for i in 1:n, t in 1:p
                μ = 1 / (1 + exp(-(β[t] + Λ[t] * quantile(Normal(), (i - 0.5) / n))))
                u = clamp(mod(0.37i * t + 0.21t + shift, 1.0), 0.02, 0.98)
                Y[t, i] = quantile(BetaBinomial(Ntrials, μ * phit, (1 - μ) * phit), u)
            end
            Y[:, n] = [Ntrials, 0, 0, Ntrials]     # the third count is far from its fitted mean
            return Y
        end
        Ys = [affected(0.0), affected(0.5)]
        one = ones(Int, p)
        routes = (
            (Y -> GLLVModels.fit_beta_binomial_gllvm(Y; K = 1, N = Nt), (;)),
            (Y -> GLLVModels.fit_beta_binomial_gllvm_grouped(Y; K = 1, N = Nt, group = one), (;)),
            (Y -> GLLVModels.fit_beta_binomial_gllvm_grouped_cov(Y; X = X, K = 1, N = Nt, group = one),
             (; X = X)))
        for (fitter, extra) in routes
            io = IOBuffer()
            fits = with_logger(() -> map(fitter, Ys), ConsoleLogger(io, Logging.Warn))
            @test length(collect(eachmatch(r"curves upwards in", String(take!(io))))) == 2
            for (f, Y) in zip(fits, Ys)
                ci = GLLVModels._family_ci(f, Y; N = Nt, extra...)
                r = @test_logs min_level = Logging.Warn ci.refit(Y)
                @test r !== nothing && isfinite(r.loglik)
            end
        end
    end
end
