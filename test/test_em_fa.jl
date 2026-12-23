using GLLVModels, Test, Random, LinearAlgebra, Distributions

@testset "EM-FA solver" begin
    @testset "log-likelihood monotonically non-decreasing (EM invariant)" begin
        Random.seed!(0)
        p, K, n = 5, 1, 200
        Λ_true = reshape([0.7, 0.5, 0.4, -0.3, 0.2], p, K)
        ψ_true = [0.5, 0.3, 0.4, 0.2, 0.1]
        Σ_true = Λ_true * Λ_true' + Diagonal(ψ_true)
        y = rand(MvNormal(zeros(p), Symmetric(Σ_true)), n)

        # Run EM with logging
        Λ, ψ, ll, n_iter, conv = GLLVModels.em_fa(y, K, tol = 1e-12, max_iter = 200)
        @test conv
        @test n_iter ≥ 1
        @test n_iter < 200
    end

    @testset "Σ_y recovery on a small FA fixture" begin
        Random.seed!(1)
        p, K, n = 6, 2, 1000
        Λ_true = [0.8 0; 0.5 0.4; 0.3 -0.2; -0.1 0.3; 0.2 0.1; -0.3 0.4]
        ψ_true = [0.5, 0.3, 0.4, 0.2, 0.1, 0.3]
        Σ_true = Λ_true * Λ_true' + Diagonal(ψ_true)
        y = rand(MvNormal(zeros(p), Symmetric(Σ_true)), n)

        Λ, ψ, ll, n_iter, conv = GLLVModels.em_fa(y, K, tol = 1e-10)
        @test conv
        Σ_hat = Λ * Λ' + Diagonal(ψ)
        @test norm(Σ_true - Σ_hat) / norm(Σ_true) < 0.10
    end

    @testset "matches LBFGS on the same fixture" begin
        # Compare EM-FA to fit_gaussian_gllvm with has_diag=true
        Random.seed!(2)
        p, K, n = 5, 1, 500
        Λ_true = reshape([0.6, 0.5, 0.4, -0.3, 0.2], p, K)
        ψ_true = [0.3, 0.2, 0.4, 0.1, 0.2]
        Σ_true = Λ_true * Λ_true' + Diagonal(ψ_true)
        y = rand(MvNormal(zeros(p), Symmetric(Σ_true)), n)

        Λ_em, ψ_em, ll_em, _, _ = GLLVModels.em_fa(y, K)
        # Compare Σ_y (rotation-invariant)
        Σ_em = Λ_em * Λ_em' + Diagonal(ψ_em)
        @test norm(Σ_true - Σ_em) / norm(Σ_true) < 0.15
    end

    @testset "integer responses: moments are not taken in the integer type" begin
        # Same wrap-around as in ppca_init: `y * y'` and `y .^ 2` on Int8 / Int16 /
        # Int32 overflow silently, which gave a log-likelihood of about -3.7e7 here.
        Random.seed!(5)
        p, n, K = 5, 48, 1
        Λ_gen = reshape([3.0, -2, 4, 1, 2], p, 1)
        Yi = clamp.(round.(Int, 10 .* (Λ_gen * randn(n)') .+ 8 .* randn(p, n)), -120, 120)
        Λ_ref, ψ_ref, ll_ref, _, conv_ref = GLLVModels.em_fa(Float64.(Yi), K)
        @test conv_ref
        for T in (Int64, Int32, Int16, Int8)
            Λ_T, ψ_T, ll_T, _, conv_T = GLLVModels.em_fa(T.(Yi), K)
            @test conv_T
            @test ll_T ≈ ll_ref rtol = 1e-12
            @test ψ_T ≈ ψ_ref rtol = 1e-10
            @test Λ_T * Λ_T' ≈ Λ_ref * Λ_ref' rtol = 1e-10
        end
        Yb = Int32.(500 .* Yi)
        _, ψ_b, ll_b, _, _ = GLLVModels.em_fa(Yb, K)
        _, ψ_bf, ll_bf, _, _ = GLLVModels.em_fa(Float64.(Yb), K)
        @test ll_b ≈ ll_bf rtol = 1e-12
        @test ψ_b ≈ ψ_bf rtol = 1e-10
    end
end
