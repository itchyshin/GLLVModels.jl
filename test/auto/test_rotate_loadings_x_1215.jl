# rotate_loadings / extract_rotated_loadings_table accept `X` for a fit made with
# fixed effects (Q-F5-2). Scores come from getLV(fit, Y; X = X, rotate = false).
using GLLVModels, Test, Random, LinearAlgebra

@testset "rotate_loadings X keyword (fixed-effect fit)" begin
    Random.seed!(1215)
    p, n, K, q = 5, 120, 2, 2
    X = randn(p, n, q)
    β = [0.7, -0.4]
    Λ_true = 0.7 .* randn(p, K)
    Xβ = [sum(X[t, s, j] * β[j] for j in 1:q) for t in 1:p, s in 1:n]
    y = Xβ .+ Λ_true * randn(K, n) .+ 0.4 .* randn(p, n)
    fit = fit_gaussian_gllvm(y; K = K, X = X)

    @testset "without X the existing error stays" begin
        @test_throws ArgumentError rotate_loadings(fit, y)
        @test_throws ArgumentError extract_rotated_loadings_table(fit, y)
    end

    @testset "with X: loadings, scores, invariance" begin
        S0 = getLV(fit, y; X = X, rotate = false)
        for method in (:varimax, :promax, :none)
            out = rotate_loadings(fit, y; X = X, method = method)
            @test out.Lambda ≈ fit.pars.Λ * out.T atol = 1e-10
            Tinv = method === :promax ? inv(out.T)' : out.T
            @test out.scores ≈ S0 * Tinv atol = 1e-10
            @test out.Lambda * out.scores' ≈ fit.pars.Λ * S0' atol = 1e-8
        end
        out = rotate_loadings(fit, y; X = X)
        @test out.T' * out.T ≈ Matrix(I, K, K) atol = 1e-8
        @test size(out.scores) == (n, K)
    end

    @testset "table wrapper" begin
        rot = rotate_loadings(fit, y; X = X)
        tab = extract_rotated_loadings_table(fit, y; X = X)
        @test tab.loading ≈ vec(rot.Lambda) atol = 1e-12
        tab_std = extract_rotated_loadings_table(fit, y; X = X, loading_scale = :standardized)
        @test length(tab_std.loading) == p * K
    end

    @testset "fit without fixed effects: X = nothing default" begin
        y0 = Λ_true * randn(K, n) .+ 0.4 .* randn(p, n)
        fit0 = fit_gaussian_gllvm(y0; K = K)
        a = rotate_loadings(fit0, y0)
        b = rotate_loadings(fit0, y0; X = nothing)
        @test a.Lambda == b.Lambda
        @test a.scores == b.scores
        @test a.T == b.T
    end
end
