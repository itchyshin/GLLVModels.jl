# #865 (siblings of fit_gllvm_cov): the SVD loadings start must be QR-rotated to
# lower-triangular form before pack_lambda, so the start's ΛΛ' equals the SVD's
# rank-K reconstruction for K >= 2 instead of its truncated upper triangle.
using Test, Random, LinearAlgebra, Distributions
using GLLVModels

@testset "SVD loadings start keeps ΛΛ' in family fitters (#865)" begin
    p, n = 8, 60
    for K in (2, 3)
        Random.seed!(865 + K)
        η = 0.3 .+ 0.4 .* (randn(p, K) * randn(K, n))
        function target(Z)                       # rank-K SVD fit of the centred link-scale data
            Zc = Z .- sum(Z; dims = 2) ./ n
            F = svd(Zc)
            L = F.U[:, 1:K] .* (F.S[1:K] ./ sqrt(n))'
            L * L'
        end
        Yt = η .+ randn(p, n)
        Ye = [rand(Exponential(exp(x))) for x in η]
        Yg = [rand(Gamma(2.0, exp(x) / 2)) for x in η]
        cases = (
            ("studentt", () -> fit_studentt_gllvm(Yt; K = K, iterations = 0), Yt),
            ("exponential", () -> fit_exponential_gllvm(Ye; K = K, iterations = 0), log.(max.(Ye, 1e-6))),
            ("gamma", () -> fit_gamma_gllvm(Yg; K = K, iterations = 0), log.(max.(Yg, 1e-6))),
        )
        for (nm, fitf, Z) in cases
            f = fitf()
            @test f.Λ * f.Λ' ≈ target(Z) rtol = 1e-6
        end
    end
end

@testset "SVD start rotates alpha_lv with Λ: predictor Λ alpha_lv' unchanged (#865)" begin
    p, n, q = 8, 60, 2
    for K in (2, 3)
        Random.seed!(8650 + K)
        Λ0 = randn(p, K)
        α0 = randn(q, K)
        L, Q = GLLVModels._lower_triangular_rotation(Λ0)
        @test Q' * Q ≈ Matrix(I, K, K) atol = 1e-12
        @test L ≈ Λ0 * Q atol = 1e-12
        @test GLLVModels._lower_triangular_loadings(Λ0) == L
        α1 = GLLVModels._rotate_alpha_start(Λ0, α0)
        @test maximum(abs.(L * α1' .- Λ0 * α0')) < 1e-10

        # end to end: Poisson X_lv start (iterations = 0 returns the start)
        X = randn(n, q)
        η = 0.3 .+ 0.4 .* (randn(p, K) * (randn(q, K)' * X' .+ 0.5 .* randn(K, n)))
        Y = [rand(Poisson(exp(x))) for x in η]
        Z = [log(Y[t, i] + 0.5) for t in 1:p, i in 1:n]
        Zc = Z .- sum(Z; dims = 2) ./ n
        F = svd(Zc)
        Lraw = F.U[:, 1:K] .* (F.S[1:K] ./ sqrt(n))'
        αraw = X \ (sqrt(n) .* F.V[:, 1:K])
        f = fit_poisson_gllvm(Y; K = K, X_lv = X, iterations = 0)
        @test maximum(abs.(f.Λ * f.alpha_lv' .- Lraw * αraw')) < 1e-10
    end
end
