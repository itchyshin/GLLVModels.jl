using GLLVModels, Test, Random
import Distributions

# The grouped kernels took `@inbounds` column views of `mask` and `offset` without a shape
# check. A matrix with fewer columns than `Y` was read past its end and the call returned a
# finite value (on main without bounds checks: -402.44 against -447.00 for a short mask, and
# two different values on two calls for a short offset). A length-1 `β` was broadcast.
@testset "grouped kernels refuse mis-shaped Y, β, mask, offset and X" begin
    rng = MersenneTwister(20261214)
    p, n, K = 4, 24, 1
    Λ = 0.4 .* randn(rng, p, K); β = fill(1.0, p)
    η = β .+ Λ * randn(rng, K, n)
    Yc = [rand(rng, Distributions.Poisson(exp(η[t, i]))) for t in 1:p, i in 1:n]
    Yg = [rand(rng, Distributions.Gamma(3.0, exp(η[t, i]) / 3.0)) for t in 1:p, i in 1:n]
    Yb = [clamp(rand(rng, Distributions.Beta(4.0, 6.0)), 1e-3, 1 - 1e-3) for t in 1:p, i in 1:n]
    d = fill(3.0, p)
    kernels = (
        ("nb_grouped_marginal_loglik_laplace", (Y; kw...) -> nb_grouped_marginal_loglik_laplace(Y, Λ, β, d; kw...), (b; kw...) -> nb_grouped_marginal_loglik_laplace(Yc, Λ, b, d; kw...), Yc),
        ("nb1_grouped_marginal_loglik_laplace", (Y; kw...) -> GLLVModels.nb1_grouped_marginal_loglik_laplace(Y, Λ, β, d; kw...), (b; kw...) -> GLLVModels.nb1_grouped_marginal_loglik_laplace(Yc, Λ, b, d; kw...), Yc),
        ("gamma_grouped_marginal_loglik_laplace", (Y; kw...) -> gamma_grouped_marginal_loglik_laplace(Y, Λ, β, d; kw...), (b; kw...) -> gamma_grouped_marginal_loglik_laplace(Yg, Λ, b, d; kw...), Yg),
        ("beta_grouped_marginal_loglik_laplace", (Y; kw...) -> beta_grouped_marginal_loglik_laplace(Y, Λ, β .- 1.5, d; kw...), (b; kw...) -> beta_grouped_marginal_loglik_laplace(Yb, Λ, b, d; kw...), Yb),
        ("tweedie_grouped_marginal_loglik_laplace (shared power)", (Y; kw...) -> GLLVModels.tweedie_grouped_marginal_loglik_laplace(Y, Λ, β, d, 1.5; kw...), (b; kw...) -> GLLVModels.tweedie_grouped_marginal_loglik_laplace(Yg, Λ, b, d, 1.5; kw...), Yg),
        ("tweedie_grouped_marginal_loglik_laplace (power per trait)", (Y; kw...) -> GLLVModels.tweedie_grouped_marginal_loglik_laplace(Y, Λ, β, d, fill(1.5, p); kw...), (b; kw...) -> GLLVModels.tweedie_grouped_marginal_loglik_laplace(Yg, Λ, b, d, fill(1.5, p); kw...), Yg),
    )
    for (name, fY, fβ, Y) in kernels
        @testset "$name" begin
            ref = fY(Y)
            @test isfinite(ref)
            # well-shaped mask and offset: unchanged value
            @test fY(Y; mask = trues(p, n), offset = zeros(p, n)) == ref
            @test_throws DimensionMismatch fY(Y; mask = trues(p, n - 5))
            @test_throws DimensionMismatch fY(Y; mask = trues(p, n + 5))
            @test_throws DimensionMismatch fY(Y; mask = trues(p - 1, n))
            @test_throws DimensionMismatch fY(Y; offset = zeros(p, n - 5))
            @test_throws DimensionMismatch fY(Y; offset = zeros(p, n + 5))
            @test_throws DimensionMismatch fY(Y[1:(p - 1), :])
            @test_throws DimensionMismatch fY(vcat(Y, Y))
            @test_throws DimensionMismatch fβ([1.0])
            @test_throws DimensionMismatch fβ(fill(1.0, p + 1))
        end
    end

    @testset "getLV on grouped fits" begin
        g = collect(1:p)
        X = randn(rng, p, n, 1)
        fnb = fit_nb_gllvm_grouped(Yc; K = 1, group = g, iterations = 20)
        z = getLV(fnb, Yc)
        @test size(z) == (n, 1)
        @test getLV(fnb, Yc; mask = trues(p, n)) == z
        @test_throws DimensionMismatch getLV(fnb, Yc; mask = trues(p, n - 5))
        @test_throws DimensionMismatch getLV(fnb, Yc; mask = trues(p - 1, n))
        @test_throws DimensionMismatch getLV(fnb, vcat(Yc, Yc))
        @test_throws DimensionMismatch getLV(fnb, Yc[1:(p - 1), :])
        fg = fit_gamma_gllvm_grouped(Yg; K = 1, iterations = 20)
        @test_throws DimensionMismatch getLV(fg, Yg; mask = trues(p, n - 5))
        @test_throws DimensionMismatch getLV(fg, vcat(Yg, Yg))
        fb = fit_beta_gllvm_grouped(Yb; K = 1, iterations = 20)
        @test_throws DimensionMismatch getLV(fb, Yb; mask = trues(p, n - 5))
        @test_throws DimensionMismatch getLV(fb, vcat(Yb, Yb))
        f1 = GLLVModels.fit_nb1_gllvm_grouped(Yc; K = 1, iterations = 20)
        @test_throws DimensionMismatch getLV(f1, Yc; mask = trues(p, n - 5))
        @test_throws DimensionMismatch getLV(f1, vcat(Yc, Yc))

        covfits = ((fit_nb_gllvm_grouped_cov(Yc; X = X, K = 1, iterations = 20, starts = :default), Yc),
                   (fit_gamma_gllvm_grouped_cov(Yg; X = X, K = 1, iterations = 20), Yg),
                   (fit_beta_gllvm_grouped_cov(Yb; X = X, K = 1, iterations = 20), Yb),
                   (GLLVModels.fit_nb1_gllvm_grouped_cov(Yc; X = X, K = 1, iterations = 20), Yc))
        for (fc, Y) in covfits
            @testset "$(nameof(typeof(fc)))" begin
                zc = getLV(fc, Y, X)
                @test size(zc) == (n, 1)
                @test getLV(fc, Y, X; mask = trues(p, n)) == zc
                @test_throws DimensionMismatch getLV(fc, Y, X[:, 1:(n - 5), :])   # fewer units than Y
                @test_throws DimensionMismatch getLV(fc, Y, X[1:(p - 1), :, :])
                @test_throws DimensionMismatch getLV(fc, Y, X; mask = trues(p, n - 5))
                @test_throws DimensionMismatch getLV(fc, vcat(Y, Y), cat(X, X; dims = 1))
            end
        end
    end
end
