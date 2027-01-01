# Zero-mean Gaussian contract: document + warn, no silent centring (refs #1419, #1434).
# Masked Pearson NaN by design (refs #1415).
using Test, GLLVModels, Random, Statistics, LinearAlgebra, Distributions

_zm1419_reset_unidentified_warnings!() = GLLVModels._reset_unidentified_warnings!()

@testset "zero-mean Gaussian contract (#1419, #1434)" begin
    @testset "large trait means warn on direct zero-mean route" begin
        _zm1419_reset_unidentified_warnings!()
        rng = MersenneTwister(112624)
        p, n = 8, 50
        Y = randn(rng, p, n) .+ 1000.0
        @test_logs (:warn, r"zero-mean") (:warn, r"fit_gllvm\(Y; family = Normal") match_mode = :any min_level = Base.CoreLogging.Warn begin
            fit_gaussian_gllvm(Y; K = 2, iterations = 50)
        end
    end

    @testset "centred data stays silent" begin
        _zm1419_reset_unidentified_warnings!()
        rng = MersenneTwister(112624)
        p, n = 8, 50
        Y = randn(rng, p, n)
        @test_logs min_level = Base.CoreLogging.Warn fit_gaussian_gllvm(Y; K = 2, iterations = 50)
    end

    @testset "explicit X suppresses large-mean warning" begin
        _zm1419_reset_unidentified_warnings!()
        rng = MersenneTwister(112624)
        p, n = 8, 50
        Y = randn(rng, p, n) .+ 1000.0
        X = GLLVModels._trait_intercept_design(p, n)
        @test_logs min_level = Base.CoreLogging.Warn fit_gaussian_gllvm(Y; K = 2, X = X, iterations = 50)
    end

    @testset "dof gap vs fit_gllvm Normal() is 2p at matched logLik (issue repro)" begin
        Random.seed!(1126)
        p, n = 5, 80
        Λt = 0.7 .* randn(p, 3)
        K = 2
        y = Λt[:, 1:K] * randn(K, n) .+ 0.4 .* randn(p, n)
        f0 = fit_gaussian_gllvm(y; K = K, iterations = 120)
        g0 = fit_gllvm(y; family = Normal(), K = K, iterations = 120)
        k_r = p + p * K - div(K * (K - 1), 2) + 1
        @test GLLVModels.dof(f0) == p * K - div(K * (K - 1), 2) + 1
        @test GLLVModels.dof(g0) == k_r
        @test 2 * (GLLVModels.dof(g0) - GLLVModels.dof(f0)) == 2p
    end
end

@testset "masked Gaussian Pearson NaN by design (#1415)" begin
    Random.seed!(42611)
    Y = Matrix{Union{Missing, Float64}}(randn(4, 8))
    Y[1, 2] = missing
    fit = fit_gaussian_gllvm(Y; K = 1, iterations = 100)
    f = fitted(fit, Y)
    p = predict(fit, Y)
    r = residuals(fit, Y, type = :pearson)
    @test isfinite(f[1, 2])
    @test isfinite(p[1, 2])
    @test isnan(r[1, 2])
end

# With a phylogenetic or animal block a species effect is constant across sites, so large
# trait means are the signal being fitted (refs #1444).
@testset "a phylogenetic or animal block is not warned about large trait means" begin
    reset! = GLLVModels._reset_unidentified_warnings!
    rng = MersenneTwister(1444)
    p, n = 5, 40
    S = [i == j ? 1.0 : 0.5 for i in 1:p, j in 1:p]
    Y = 0.3 .* randn(rng, p, n) .+ [6.0, 5.0, -4.0, 7.0, 3.0]
    @test minimum(abs.(vec(mean(Y, dims = 2))) ./ vec(std(Y, dims = 2))) > 3
    calls = (
        () -> fit_gaussian_gllvm(Y; K = 1, K_phy = 1, Σ_phy = S, iterations = 20),
        () -> fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S, iterations = 20),
        () -> fit_animal_latent_gllvm(Y, S, 1; iterations = 20),
        () -> fit_animal_dep_gllvm(Y, S; iterations = 20),
    )
    for f in calls
        reset!()
        logs, _ = Test.collect_test_logs(f; min_level = Base.CoreLogging.Warn)
        @test !any(l -> occursin("zero-mean", string(l.message)), logs)
        # and the once-per-session warning is still available to a fit that needs it
        logs, _ = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
            fit_gaussian_gllvm(Y; K = 1, iterations = 20)
        end
        @test any(l -> occursin("zero-mean", string(l.message)), logs)
    end
end
