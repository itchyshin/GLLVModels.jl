using GLLVModels, Test, Random, Distributions, Statistics

@testset "simulate(fit)" begin
    @testset "Poisson: shape, type, reproducible" begin
        Random.seed!(210)
        p, K, n = 5, 1, 100
        Y = [rand(Poisson(exp(0.5 + 0.3 * randn()))) for t in 1:p, s in 1:n]
        fit = fit_poisson_gllvm(Y; K = K)
        Ys = simulate(fit, 40; rng = MersenneTwister(1))
        @test size(Ys) == (p, 40)
        @test eltype(Ys) <: Integer && all(Ys .>= 0)
        # fresh seeded rng ⇒ reproducible
        @test simulate(fit, 30; rng = MersenneTwister(7)) == simulate(fit, 30; rng = MersenneTwister(7))
    end

    @testset "Gamma: positive Float" begin
        Random.seed!(211)
        p, K, n = 4, 1, 120
        Y = [rand(Gamma(3.0, exp(0.2) / 3.0)) for t in 1:p, s in 1:n]
        fit = fit_gamma_gllvm(Y; K = K)
        Ys = simulate(fit, 50)
        @test size(Ys) == (p, 50) && eltype(Ys) == Float64 && all(Ys .> 0)
    end

    @testset "covariate fit simulates at X" begin
        Random.seed!(212)
        p, K, n = 5, 1, 150
        temp = randn(n)
        X = zeros(p, n, 1); for s in 1:n, t in 1:p; X[t, s, 1] = temp[s]; end
        Y = [rand(Poisson(exp(0.3 + 0.6 * temp[s]))) for t in 1:p, s in 1:n]
        fit = fit_gllvm_cov(Y; family = Poisson(), X = X, K = K)
        Ys = simulate(fit, X; rng = MersenneTwister(2))
        @test size(Ys) == (p, n) && eltype(Ys) <: Integer && all(Ys .>= 0)
    end

    # G11-F2: a multi-trial BinomialFit must reuse its training N when simulate
    # is called without N. On main this draws Binomial(1, μ) (counts in {0,1}).
    @testset "Binomial multi-trial simulate reuses stored N" begin
        Random.seed!(1212)
        p, n, Ntr = 4, 60, 10
        N = fill(Ntr, p, n)
        Y = fill(5, p, n)
        fit = fit_binomial_gllvm(Y; K = 1, N = N, iterations = 25)
        Ys = simulate(fit, n; rng = MersenneTwister(1212))
        @test size(Ys) == (p, n)
        @test maximum(Ys) > 1
        @test all(0 .<= Ys .<= Ntr)
        # Marginal mean under the fitted latent model, E[N * μ(β + Λz)].
        # Independent of simulate, so a Bernoulli draw (mean near μ, not N*μ) fails.
        rngμ = MersenneTwister(99)
        acc = 0.0
        nrep = 2000
        K = size(fit.Λ, 2)
        for _ in 1:nrep
            η = fit.β .+ fit.Λ * randn(rngμ, K)
            for t in 1:p
                μ = clamp(GLLVModels.linkinv(fit.link, GLLVModels._clamp_eta(η[t])), 1e-12, 1 - 1e-12)
                acc += Ntr * μ
            end
        end
        μbar = acc / (nrep * p)
        @test mean(Ys) ≈ μbar atol = 0.5
        # The count is 10 at every site, so it also holds at another number of sites.
        Yn = simulate(fit, n + 3; rng = MersenneTwister(7))
        @test size(Yn) == (p, n + 3) && maximum(Yn) > 1
        @test Yn == simulate(fit, n + 3; N = fill(Ntr, p, n + 3), rng = MersenneTwister(7))
        # Counts that differ between sites cannot be carried to other sites.
        Nv = copy(N); Nv[1, 1] = 12
        fitv = fit_binomial_gllvm(Y; K = 1, N = Nv, iterations = 5)
        @test_throws ArgumentError simulate(fitv, n + 3)
        Ynew = simulate(fit, n + 3; N = fill(Ntr, p, n + 3), rng = MersenneTwister(7))
        @test size(Ynew) == (p, n + 3) && maximum(Ynew) > 1
        Y1 = simulate(fit, n; N = fill(1, p, n), rng = MersenneTwister(8))
        @test all(0 .<= Y1 .<= 1)
        # Omitted N on a Bernoulli fit still draws {0,1}, including at a new n.
        Yb = [rand() < 0.4 ? 1 : 0 for _ in 1:p, _ in 1:n]
        fitb = fit_binomial_gllvm(Yb; K = 1, iterations = 15)
        Yb2 = simulate(fitb, n + 5; rng = MersenneTwister(9))
        @test all(0 .<= Yb2 .<= 1)
    end
end
