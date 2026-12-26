using GLLVModels, Test, Random, LinearAlgebra

# fit_coevolution_gaussian and fit_coevolution_blockna depended on the units of the
# response and on the scale of the kernel. Their warm start uses absolute floors (1e-2,
# 0.1) and the objective factorised Σ_T with a throwing Cholesky, so a response in smaller
# units sent the line search to a singular Σ_T: `0.1 .* Y` (and `1000 .* K_star`) ended in
# a raw PosDefException from fit_coevolution_gaussian, and 1e-4 × or 1e5 × the blocks did
# the same in fit_coevolution_blockna. The models are exactly equivariant:
#   Y → cY   gives Λ → cΛ, σ → cσ, logLik → logLik − N log c   (N observed cells),
#   K → sK   gives Λ Λᵀ → Λ Λᵀ / s, σ² → σ² / s, the same logLik.
# Both fitters now work in standardised units and map the estimates back.

@testset "coevolution Gaussian fitters do not depend on units" begin
    decay(p, c) = [exp(-c * abs(i - j)) for i in 1:p, j in 1:p]
    n_H, n_P = 24, 24
    A_H = decay(n_H, 0.4); A_P = decay(n_P, 0.4)
    W = [exp(-abs(i - j) / 3) for i in 1:n_H, j in 1:n_P]
    K = Matrix(make_cross_kernel(A_H, A_P, W; rho = 0.5))
    n = size(K, 1)
    rng = MersenneTwister(4)
    T_H, T_P = 2, 2
    T = T_H + T_P
    Λ = [0.9 0.1; 0.7 -0.3; 0.5 0.6; -0.4 0.8]
    Σ_T = Λ * Λ' + 0.4^2 * I
    Y = cholesky(Symmetric(Σ_T)).L * randn(rng, T, n) * cholesky(Symmetric(K)).U

    @testset "fit_coevolution_gaussian: units of Y" begin
        d = 2
        ref = fit_coevolution_gaussian(Y, K; d = d)
        @test ref.converged
        G0 = ref.Λ * ref.Λ'
        for c in (1e-6, 1e-3, 0.1, 10.0, 1e5)
            f = fit_coevolution_gaussian(c .* Y, K; d = d)      # 0.1 threw PosDefException
            @test f.converged
            @test f.logLik + T * n * log(c) ≈ ref.logLik atol = 1e-6
            @test f.σ / c ≈ ref.σ rtol = 1e-6
            @test (f.Λ * f.Λ') ./ c^2 ≈ G0 rtol = 1e-6
        end
    end

    @testset "fit_coevolution_gaussian: scale of K_star" begin
        d = 2
        ref = fit_coevolution_gaussian(Y, K; d = d)
        for s in (1e-6, 1e3, 1e6)
            f = fit_coevolution_gaussian(Y, s .* K; d = d)      # 1e3 threw PosDefException
            @test f.converged
            @test f.logLik ≈ ref.logLik atol = 1e-6
            @test f.σ^2 * s ≈ ref.σ^2 rtol = 1e-6
            @test (f.Λ * f.Λ') .* s ≈ ref.Λ * ref.Λ' rtol = 1e-6
        end
    end

    @testset "fit_coevolution_blockna: units of the blocks and of the kernel" begin
        d = 1
        A_Hk = K[1:n_H, 1:n_H]; A_Pk = K[(n_H + 1):n, (n_H + 1):n]; K_HP = K[1:n_H, (n_H + 1):n]
        Λ1 = reshape([0.9, 0.7, -0.6, 0.8], T, 1)
        Y1 = cholesky(Symmetric(Λ1 * Λ1' + 0.5^2 * I)).L * randn(rng, T, n) *
             cholesky(Symmetric(K)).U
        Y_HH = Y1[1:T_H, 1:n_H]; Y_PP = Y1[(T_H + 1):T, (n_H + 1):n]
        N = length(Y_HH) + length(Y_PP)
        ref = fit_coevolution_blockna(Y_HH, Y_PP, A_Hk, A_Pk, K_HP; d = d)
        @test ref.converged
        G0 = ref.Λ * ref.Λ'
        for c in (1e-6, 1e-4, 0.1, 10.0, 1e5)                   # 1e-4 and 1e5 threw
            f = fit_coevolution_blockna(c .* Y_HH, c .* Y_PP, A_Hk, A_Pk, K_HP; d = d)
            @test f.converged
            @test f.logLik + N * log(c) ≈ ref.logLik atol = 1e-6
            @test f.σ / c ≈ ref.σ rtol = 1e-5
            @test (f.Λ * f.Λ') ./ c^2 ≈ G0 rtol = 1e-5
        end
        for s in (1e-6, 1e6)
            f = fit_coevolution_blockna(Y_HH, Y_PP, s .* A_Hk, s .* A_Pk, s .* K_HP; d = d)
            @test f.converged
            @test f.logLik ≈ ref.logLik atol = 1e-6
            @test (f.Λ * f.Λ') .* s ≈ G0 rtol = 1e-5
        end
    end

    # Free trait means and standardised units together: Y → c(Y + shift) gives
    # mu → c(mu + shift), and everything else follows c alone.
    @testset "units and trait shifts together" begin
        shift = [100.0, -50.0, 3.0, 7.0]
        A_Hk = K[1:n_H, 1:n_H]; A_Pk = K[(n_H + 1):n, (n_H + 1):n]; K_HP = K[1:n_H, (n_H + 1):n]
        hh(A) = A[1:T_H, 1:n_H]
        pp(A) = A[(T_H + 1):T, (n_H + 1):n]
        N = T_H * n_H + T_P * n_P
        ref = fit_coevolution_gaussian(Y, K; d = 2)
        refb = fit_coevolution_blockna(hh(Y), pp(Y), A_Hk, A_Pk, K_HP; d = 1)
        for c in (1e-3, 1e3)
            Yc = c .* (Y .+ shift)
            f = fit_coevolution_gaussian(Yc, K; d = 2)
            @test f.logLik + T * n * log(c) ≈ ref.logLik atol = 1e-6
            @test f.σ / c ≈ ref.σ rtol = 1e-6
            @test f.mu ./ c ≈ ref.mu .+ shift rtol = 1e-8
            g = fit_coevolution_blockna(hh(Yc), pp(Yc), A_Hk, A_Pk, K_HP; d = 1)
            @test g.logLik + N * log(c) ≈ refb.logLik atol = 1e-5
            @test g.σ / c ≈ refb.σ rtol = 1e-4
            @test g.mu ./ c ≈ refb.mu .+ shift rtol = 1e-6
        end
        # constant within every trait: nothing is left to fit once the means are free
        flat = repeat(shift, 1, n)
        @test_throws ArgumentError fit_coevolution_gaussian(flat, K; d = 1)
        @test_throws ArgumentError fit_coevolution_blockna(hh(flat), pp(flat), A_Hk, A_Pk, K_HP; d = 1)
    end

    @testset "an infeasible trial point is +Inf, not an exception" begin
        V, dv = GLLVModels._coevolution_kron_precompute(K)
        θ = vcat(vec(Λ[:, 1:1]), -400.0)                        # σ² underflows: Σ_T has rank 1
        @test GLLVModels._coevolution_kron_nll(θ, Y, V, dv, T, n, 1) == Inf
        A_Hk = K[1:n_H, 1:n_H]; A_Pk = K[(n_H + 1):n, (n_H + 1):n]; K_HP = K[1:n_H, (n_H + 1):n]
        d_obs = vcat(vec(Y[1:T_H, 1:n_H]), vec(Y[(T_H + 1):T, (n_H + 1):n]))
        @test GLLVModels._coevolution_blockna_nll(θ, d_obs, A_Hk, A_Pk, K_HP, T, T_H, T_P, 1) == Inf
    end

    @testset "an all-zero response is an ArgumentError" begin
        @test_throws ArgumentError fit_coevolution_gaussian(zeros(T, n), K; d = 1)
        A_Hk = K[1:n_H, 1:n_H]; A_Pk = K[(n_H + 1):n, (n_H + 1):n]; K_HP = K[1:n_H, (n_H + 1):n]
        @test_throws ArgumentError fit_coevolution_blockna(zeros(T_H, n_H), zeros(T_P, n_P),
                                                          A_Hk, A_Pk, K_HP; d = 1)
    end
end
