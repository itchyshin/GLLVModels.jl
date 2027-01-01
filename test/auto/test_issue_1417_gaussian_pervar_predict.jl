# Issue #1417: predict(fit, Y) on GaussianPerVarFit, including the formula
# pervar route that always builds a design X.
using GLLVModels, Test, Random, Distributions, StatsModels, LinearAlgebra

function i1417_trait_intercept_design(p, n, x = nothing)
    q = x === nothing ? p : p + 1
    X = zeros(p, n, q)
    for t in 1:p
        X[t, :, t] .= 1
    end
    x === nothing || (X[:, :, end] .= reshape(x, 1, n))
    return X
end

function i1417_hand_scores(fit, y, μ, observed)
    return fit.Λ[observed, :]' *
        ((fit.Λ[observed, :] * fit.Λ[observed, :]' + Diagonal(fit.φ²[observed])) \
         (y[observed] .- μ[observed]))
end

@testset "issue 1417: GaussianPerVarFit predict on training Y" begin
    Random.seed!(2002)
    p, K, n = 3, 1, 40
    x = randn(n)
    Y = randn(p, n)

    fit_matrix = fit_gaussian_pervar_gllvm(Y; K = K, iterations = 80)
    P_matrix = predict(fit_matrix, Y)
    @test size(P_matrix) == (p, n) && all(isfinite, P_matrix)
    @test fitted(fit_matrix, Y) ≈ P_matrix
    @test predict(fit_matrix, Y; type = :link) ≈ P_matrix
    Z_matrix = getLV(fit_matrix, Y; rotate = false)
    @test P_matrix ≈ fit_matrix.β .+ fit_matrix.Λ * Z_matrix' atol = 1e-10
    @test Z_matrix ≈ reduce(hcat, [i1417_hand_scores(fit_matrix, Y[:, s], fit_matrix.β, 1:p)
                                   for s in 1:n])' atol = 1e-8

    fit = gllvm(@formula(y ~ 1 + x), Y, (x = x,);
                family = Normal(), K = K, pervar = true, iterations = 80)
    @test fit isa GaussianPerVarFit
    @test fit.has_X
    @test fit.n == n
    X = i1417_trait_intercept_design(p, n, x)
    P = predict(fit, Y)
    @test size(P) == (p, n) && all(isfinite, P)
    @test P ≈ predict(fit, Y; X = X) atol = 1e-10
    @test predict(fit, Y; modes = :training) ≈ P atol = 1e-12
    @test predict(fit, Y; modes = :refit) ≈ P atol = 1e-12
    @test fitted(fit, Y) ≈ P
end

@testset "issue 1417: intercept-only formula and newdata" begin
    Random.seed!(1417)
    p, K, n = 4, 1, 36
    Y = randn(p, n)
    fit1 = gllvm(@formula(y ~ 1), Y, NamedTuple();
                 family = Normal(), K = K, pervar = true, iterations = 80)
    @test fit1.has_X
    P1 = predict(fit1, Y)
    X1 = i1417_trait_intercept_design(p, n)
    @test P1 ≈ predict(fit1, Y; X = X1) atol = 1e-10
    @test P1 ≈ fit1.β .+ fit1.Λ * getLV(fit1, Y; rotate = false)' atol = 1e-10

    x = randn(n)
    Yx = Y .+ reshape(0.4 .* x, 1, n)
    fitx = gllvm(@formula(y ~ 1 + x), Yx, (x = x,);
                 family = Normal(), K = K, pervar = true, iterations = 80)
    n_new = 7
    x_new = randn(n_new)
    Y_new = randn(p, n_new)
    X_new = i1417_trait_intercept_design(p, n_new, x_new)
    @test_throws ArgumentError predict(fitx, Y_new)
    P_new = predict(fitx, Y_new; X = X_new)
    @test size(P_new) == (p, n_new) && all(isfinite, P_new)
    Z_new = getLV(fitx, Y_new; X = X_new, rotate = false)
    μ_new = [sum(X_new[t, s, k] * fitx.β[k] for k in 1:(p + 1)) for t in 1:p, s in 1:n_new]
    @test P_new ≈ μ_new .+ fitx.Λ * Z_new' atol = 1e-10
    @test_throws ArgumentError predict(fitx, Y_new; modes = :training, X = X_new)
    @test_throws ArgumentError predict(fitx, Yx; modes = :fresh)
    @test_throws ArgumentError predict(fitx, Yx; type = :mean)
    @test_throws ArgumentError predict(fitx, Yx; X_lv = zeros(n, 1))
    @test_throws ArgumentError predict(fitx, Yx; offset = 0.0)
    @test_throws DimensionMismatch predict(fitx, Yx; X = X_new)
end

@testset "issue 1417: missing cells and mask" begin
    Random.seed!(77)
    p, K, n = 3, 1, 24
    Y = randn(p, n)
    fit = fit_gaussian_pervar_gllvm(Y; K = K, iterations = 60)
    Ymiss = Matrix{Union{Missing, Float64}}(Y)
    Ymiss[1, 1] = missing
    Pm = predict(fit, Ymiss)
    M = trues(p, n); M[1, 1] = false
    Yhole = copy(Y); Yhole[1, 1] = -999.0
    @test Pm ≈ predict(fit, Yhole; mask = M) atol = 1e-10
    @test all(isfinite, Pm)
    @test_throws ArgumentError predict(fit, Ymiss; mask = trues(p, n))
end
