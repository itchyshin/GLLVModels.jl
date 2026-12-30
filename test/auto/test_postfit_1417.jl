using GLLVModels, Test, Random, LinearAlgebra
@testset "GaussianPerVarFit predict (#1417)" begin
    Random.seed!(2002)
    p, K, n = 3, 1, 40
    Y = randn(p, n)
    fit = fit_gaussian_pervar_gllvm(Y; K = K, iterations = 80)
    P = predict(fit, Y)
    @test size(P) == (p, n) && all(isfinite, P)
    x = randn(n)
    X = zeros(p, n, 2)
    for t in 1:p
        X[t, :, 1] .= 1
        X[t, :, 2] .= x
    end
    fitx = fit_gaussian_pervar_gllvm(Y; K = K, X = X, iterations = 80)
    @test size(predict(fitx, Y; X = X)) == (p, n)

    # Posterior mean written out: E[z | y] = Λ' (ΛΛ' + Ψ)⁻¹ (y - μ) on the observed species.
    hand(f, y, μ, o) = f.Λ[o, :]' * ((f.Λ[o, :] * f.Λ[o, :]' + Diagonal(f.φ²[o])) \ (y[o] .- μ[o]))
    Z = getLV(fit, Y; rotate = false)
    @test Z ≈ reduce(hcat, [hand(fit, Y[:, s], fit.β, 1:p) for s in 1:n])' atol = 1e-8
    @test P ≈ fit.β .+ fit.Λ * Z' atol = 1e-10

    @testset "unobserved cells are left out" begin
        M = trues(p, n); M[1, 1] = false
        Yhole = copy(Y); Yhole[1, 1] = -999.0
        Ymiss = Matrix{Union{Missing, Float64}}(Y); Ymiss[1, 1] = missing
        fitm = fit_gaussian_pervar_gllvm(Yhole; K = K, mask = M, iterations = 80)
        Zm = getLV(fitm, Yhole; mask = M, rotate = false)
        @test Zm[1, :] ≈ hand(fitm, Yhole[:, 1], fitm.β, 2:p) atol = 1e-8
        @test Zm[2, :] ≈ hand(fitm, Y[:, 2], fitm.β, 1:p) atol = 1e-8
        Pm = predict(fitm, Yhole; mask = M)
        @test Pm ≈ fitm.β .+ fitm.Λ * Zm' atol = 1e-10
        @test predict(fitm, Ymiss) ≈ Pm atol = 1e-10
        @test_throws ArgumentError predict(fitm, Ymiss; mask = trues(p, n))
    end

    @testset "training Y reuses stored X; newdata still needs X" begin
        @test predict(fitx, Y) ≈ predict(fitx, Y; X = X) atol = 1e-10
        X3 = cat(X, reshape(repeat(randn(n)', p), p, n, 1); dims = 3)      # q = 3 = p
        fit3 = fit_gaussian_pervar_gllvm(Y; K = K, X = X3, iterations = 80)
        @test length(fit3.β) == p
        @test predict(fit3, Y) ≈ predict(fit3, Y; X = X3) atol = 1e-10
        @test getLV(fit3, Y; rotate = false) ≈ getLV(fit3, Y; X = X3, rotate = false) atol = 1e-10
        Ynew = randn(p, 5)
        @test_throws ArgumentError predict(fit3, Ynew)
        @test_throws ArgumentError getLV(fit3, Ynew)
        μ3 = [sum(X3[t, s, k] * fit3.β[k] for k in 1:3) for t in 1:p, s in 1:n]
        @test getLV(fit3, Y; X = X3, rotate = false)[4, :] ≈ hand(fit3, Y[:, 4], μ3[:, 4], 1:p) atol = 1e-8
    end
end
