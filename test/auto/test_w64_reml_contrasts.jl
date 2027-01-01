using Test, GLLVModels, LinearAlgebra

@testset "Wave 64 Gaussian REML residual contrasts (#2172)" begin
    p, n, K = 5, 16, 2
    # Orthonormal site contrasts, with exactly specified singular values for Y.
    Q = [sqrt(2 / n) * cospi((s - 0.5) * j / n) for s in 1:n, j in 0:(n - 1)]
    Q[:, 1] ./= sqrt(2)
    U = Matrix(qr([sin(i + 2j) + cos(i * j) for i in 1:p, j in 1:p]).Q)
    Z = hcat(ones(n), Q[:, 2])
    X = zeros(p, n, 2p)
    for t in 1:p
        X[t, :, (2t - 1):(2t)] .= Z
    end
    B = hcat(0.2 .* (1:p), -0.15 .* (1:p))

    @testset "Exact optimum with small residual variance" begin
        ν = n - size(Z, 2)
        for sd in (0.4, 1e-5)
            s² = [3.0, 1.5, 1.5sd^2, sd^2, 0.5sd^2]
            Y = B * Z' + U * Diagonal(sqrt.(ν .* s²)) * Q[:, 3:7]'
            fit = fit_gaussian_reml(Y, X; K = K, algorithm = :ai_reml)
            target = U[:, 1:K] * Diagonal(s²[1:K] .- sd^2) * U[:, 1:K]'
            ll = -0.5ν * (p * (1 + log(2π)) + sum(log, s²[1:K]) + (p - K) * log(sd^2))
            ll -= p * log(sqrt(n))  # flat-prior normalisation, 1/2 log det(X'X)
            @test fit.algorithm === :closed_form && fit.converged
            @test fit.iterations == 0 && !fit.fallback_used
            @test fit.reml_loglik ≈ ll atol = 1e-7 rtol = 0
            @test fit.σ_eps ≈ sd rtol = 1e-8
            @test fit.Λ * fit.Λ' ≈ target rtol = 1e-10
            @test fit.β ≈ vec(B') atol = (sd < 1e-4 ? 5e-5 : 1e-12)
        end
    end

    @testset "Equivalent bases and rank-deficient contrasts" begin
        Y = B * Z' + U * Diagonal([5.0, 3.0, 2.0, 1.5, 1.0]) * Q[:, 3:7]'
        X2 = copy(X)
        A = [2.0 -1.0; 0.0 3.0]
        X2[2, :, 3:4] .= Z * A
        f1 = fit_gaussian_reml(Y, X; K = K, algorithm = :ai_reml)
        permutation = [5, 4, 1, 6, 9, 2, 8, 7, 3, 10]
        f2 = fit_gaussian_reml(Y, X2[:, :, permutation]; K = K, algorithm = :ai_reml)
        @test f1.converged && f2.converged && f2.algorithm === :closed_form
        @test f2.Λ * f2.Λ' ≈ f1.Λ * f1.Λ' rtol = 1e-12
        @test f2.σ_eps ≈ f1.σ_eps rtol = 1e-12
        @test f2.reml_loglik ≈ f1.reml_loglik - logabsdet(A)[1] atol = 1e-11
        β = copy(B)
        β[2, :] .= A \ B[2, :]
        @test f2.β ≈ vec(β')[permutation] atol = 1e-12

        # Exact rank K, with more sites left than latent axes. The optimum
        # would require σ = 0, so a finite starting point is only diagnostic.
        rank_K = B * Z' + U[:, 1:K] * Diagonal([5.0, 3.0]) * Q[:, 3:4]'
        for f in (fit_gaussian_reml(rank_K, X; K = K, algorithm = :ai_reml),
                  fit_gaussian_reml(Y[:, 1:K], zeros(p, K, 0); K = K, algorithm = :ai_reml))
            @test !f.converged && f.iterations == 0 && !f.fallback_used
            @test isfinite(f.reml_loglik) && f.σ_eps > 0
        end
    end

    @testset "No fixed effects: REML reduces to the zero-mean Gaussian fit" begin
        Y = U * Diagonal([5.0, 3.0, 2.0, 1.5, 1.0]) * Q[:, 1:5]'
        f = fit_gaussian_reml(Y, zeros(p, n, 0); K = K, algorithm = :ai_reml)
        @test f.algorithm === :closed_form && f.converged && f.iterations == 0
        @test isempty(f.β)
        @test f.σ_eps^2 ≈ (4.0 + 2.25 + 1.0) / (n * (p - K)) rtol = 1e-12
        @test f.reml_loglik ≈ GLLVModels.gaussian_marginal_loglik(Y, f.Λ, f.σ_eps) atol = 1e-10

        ν = 3
        short_Y = U[:, 1:ν] * Diagonal([5.0, 3.0, 2.0])
        short_fit = fit_gaussian_reml(short_Y, zeros(p, ν, 0); K = K, algorithm = :ai_reml)
        @test short_fit.algorithm === :closed_form && short_fit.converged
        @test short_fit.σ_eps^2 ≈ 4 / (ν * (p - K)) rtol = 1e-12
        @test short_fit.reml_loglik ≈ GLLVModels.gaussian_marginal_loglik(short_Y, short_fit.Λ, short_fit.σ_eps) atol = 1e-10
    end
end
