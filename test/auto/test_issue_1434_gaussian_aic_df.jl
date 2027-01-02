# Refs #1434: Gaussian zero-mean (`fit_gaussian_gllvm` without `X`) vs
# trait-intercept (`fit_gllvm(Normal())`, explicit one-hot `X`, `@formula(y ~ 1)`)
# parameter count (`dof`), `aic`, and `bic` contract.
using Test, Random, LinearAlgebra, Statistics, Distributions, StatsModels, GLLVModels
using GLLVModels: StatsAPI, dof, aic, bic, loglikelihood

@testset "Gaussian dof/AIC/BIC zero-mean vs trait-intercept contract (Refs #1434)" begin
    @testset "K = 1:3 repro: dof gap is p, ΔAIC = 2p and ΔBIC = p*log(n) at matched logLik" begin
        Random.seed!(1126)
        p, n = 5, 80
        Λt = 0.7 .* randn(p, 3)
        X = zeros(Float64, p, n, p)
        for t in 1:p
            X[t, :, t] .= 1.0
        end

        for K in 1:3
            y = Λt[:, 1:K] * randn(K, n) .+ 0.4 .* randn(p, n)
            f0 = fit_gaussian_gllvm(y; K = K, iterations = 120)
            fX = fit_gaussian_gllvm(y; K = K, X = X, iterations = 120)
            g0 = fit_gllvm(y; family = Normal(), K = K, iterations = 120)

            k_noX = p * K - div(K * (K - 1), 2) + 1
            k_r   = p + k_noX

            @test dof(f0) == GLLVModels._nparams(f0) == k_noX
            @test dof(fX) == GLLVModels._nparams(fX) == k_r
            @test dof(g0) == GLLVModels._nparams(g0) == k_r
            @test dof(g0) - dof(f0) == p

            # Arithmetic consistency of AIC and BIC with dof and loglikelihood.
            @test aic(f0) ≈ 2 * k_noX - 2 * loglikelihood(f0)
            @test aic(g0) ≈ 2 * k_r - 2 * loglikelihood(g0)
            @test bic(f0, y) ≈ k_noX * log(p * n) - 2 * loglikelihood(f0)
            @test bic(g0, y) ≈ k_r * log(p * n) - 2 * loglikelihood(g0)
            @test bic(f0, n) ≈ k_noX * log(n) - 2 * loglikelihood(f0)
            @test bic(g0, n) ≈ k_r * log(n) - 2 * loglikelihood(g0)

            # Explicit one-hot X matches fit_gllvm(Normal()) identically.
            @test loglikelihood(fX) ≈ loglikelihood(g0) atol = 1e-8
            @test aic(fX) ≈ aic(g0) atol = 1e-8
            @test bic(fX, y) ≈ bic(g0, y) atol = 1e-8
            @test bic(fX, n) ≈ bic(g0, n) atol = 1e-8

            # Factoring out 2 * ΔlogLik isolates the exact 2p / p*log(n) penalty gap.
            dll = loglikelihood(g0) - loglikelihood(f0)
            @test (aic(g0) - aic(f0)) + 2 * dll ≈ 2p atol = 1e-10
            @test (bic(g0, y) - bic(f0, y)) + 2 * dll ≈ p * log(p * n) atol = 1e-10
            @test (bic(g0, n) - bic(f0, n)) + 2 * dll ≈ p * log(n) atol = 1e-10

            # On row-centred data, MLE trait intercepts are 0 so logLik matches directly.
            yc = y .- mean(y; dims = 2)
            f0c = fit_gaussian_gllvm(yc; K = K, iterations = 120)
            g0c = fit_gllvm(yc; family = Normal(), K = K, iterations = 120)
            @test loglikelihood(f0c) ≈ loglikelihood(g0c) atol = 1e-6
            @test aic(g0c) - aic(f0c) ≈ 2p atol = 1e-5
            @test bic(g0c, yc) - bic(f0c, yc) ≈ p * log(p * n) atol = 1e-5
            @test bic(g0c, n) - bic(f0c, n) ≈ p * log(n) atol = 1e-5
        end
    end

    @testset "formula routes: @formula(y ~ 0) vs @formula(y ~ 1) on Normal()" begin
        rng = MersenneTwister(1434)
        p, n, K = 5, 80, 2
        y = 0.7 .* randn(rng, p, K) * randn(rng, K, n) .+ 0.4 .* randn(rng, p, n)
        yc = y .- mean(y; dims = 2)
        site_df = (site = collect(1:n),)

        f_zero = gllvm(@formula(y ~ 0), yc, site_df; family = Normal(), K = K, iterations = 120)
        f_int  = gllvm(@formula(y ~ 1), yc, site_df; family = Normal(), K = K, iterations = 120)

        k_noX = p * K - div(K * (K - 1), 2) + 1
        k_r   = p + k_noX

        @test dof(f_zero) == k_noX
        @test dof(f_int) == k_r
        @test loglikelihood(f_zero) ≈ loglikelihood(f_int) atol = 1e-6
        @test aic(f_int) - aic(f_zero) ≈ 2p atol = 1e-5
        @test bic(f_int, yc) - bic(f_zero, yc) ≈ p * log(p * n) atol = 1e-5
    end

    @testset "β_fixed all-true excludes pinned intercepts from dof/AIC" begin
        rng = MersenneTwister(14341)
        p, n, K = 5, 60, 1
        y = 0.6 .* randn(rng, p, K) * randn(rng, K, n) .+ 0.4 .* randn(rng, p, n)
        yc = y .- mean(y; dims = 2)
        X = GLLVModels._trait_intercept_design(p, n)

        f0 = fit_gaussian_gllvm(yc; K = K, iterations = 120)
        ff = fit_gaussian_gllvm(yc; K = K, X = X, β_fixed = trues(p), iterations = 120)
        @test dof(ff) == dof(f0) == p * K - div(K * (K - 1), 2) + 1
        @test aic(ff) ≈ aic(f0) atol = 1e-6
    end

    @testset "non-Gaussian families always count p intercepts in dof" begin
        rng = MersenneTwister(14342)
        p, n, K = 4, 50, 1
        η = 0.4 .+ 0.4 .* randn(rng, p, K) * randn(rng, K, n)
        Yp = [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
        Yb = Int.(rand(rng, p, n) .< inv.(1 .+ exp.(-η)))

        fp = fit_gllvm(Yp; family = Poisson(), K = K)
        fb = fit_gllvm(Yb; family = Binomial(), K = K)
        k_ng = p + p * K - div(K * (K - 1), 2)
        @test dof(fp) == k_ng
        @test dof(fb) == k_ng
    end

    @testset "dof/aic/bic docstrings state the Gaussian zero-mean intercept contract" begin
        dof_doc = string(Base.Docs.doc(dof))
        aic_doc = string(Base.Docs.doc(aic))
        bic_doc = string(Base.Docs.doc(bic))
        @test occursin("zero-mean", dof_doc) && occursin("fit_gaussian_gllvm", dof_doc)
        @test occursin("2p", aic_doc) && occursin("fit_gaussian_gllvm", aic_doc)
        @test occursin("p·log(n)", bic_doc) && occursin("fit_gaussian_gllvm", bic_doc)
    end
end
