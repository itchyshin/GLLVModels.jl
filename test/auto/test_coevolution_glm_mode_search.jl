using GLLVModels, Test, Random, LinearAlgebra, Distributions

# coevolution_glm_marginal_loglik found the joint latent mode with an undamped Newton search
# and returned whatever point it had reached after `maxiter` steps. With large loadings the first
# full step from Z = 0 overshoots (eta is clamped at +-30), the search then crawls back about one
# unit per step, and at the default maxiter = 50 it was still far from the mode: the value handed
# back was about -1e14 where the Laplace marginal is about -157. The step is now halved until it
# does not lower the joint log-posterior, and an unconverged search returns -Inf.

@testset "coevolution GLM Laplace mode search is damped and reports non-convergence" begin
    rng = MersenneTwister(11)
    nH, nP = 8, 6
    function rcorr(n)
        X = randn(rng, n, 2n); S = X * X' / (2n); D = Diagonal(1 ./ sqrt.(diag(S)))
        return Matrix(Symmetric(D * S * D))
    end
    A_H = rcorr(nH); A_P = rcorr(nP); W = rand(rng, nH, nP)
    K = make_cross_kernel(A_H, A_P, W; rho = 0.5)
    T, d = 4, 1; n = nH + nP
    Λ = reshape([0.9, 0.7, -0.6, 0.8], T, 1)
    β = [0.5, 1.0, 0.2, 0.8]
    Z = cholesky(Symmetric(K)).L * randn(rng, n, d)
    N1 = ones(T, n)
    counts(scale) = [rand(MersenneTwister(5 + t + 10j),
                          Poisson(exp(clamp(β[t] + scale * dot(Λ[t, :], Z[j, :]), -20, 12))))
                     for t in 1:T, j in 1:n]

    # the joint log-posterior and its gradient, to check a returned point is a mode
    function grad_at(Y, Λb, Ẑ)
        Pspec = inv(cholesky(Symmetric(Matrix(K))))
        g = -(Pspec * Ẑ)                                   # n x d
        for j in 1:n, t in 1:T
            μ = exp(clamp(β[t] + dot(Λb[t, :], Ẑ[j, :]), -30, 30))
            g[j, :] .+= Λb[t, :] .* (Y[t, j] - μ)
        end
        return g
    end

    @testset "large loadings: the default call is at the mode" begin
        Λb = 5.0 .* Λ
        Yb = counts(5.0)
        @test maximum(Yb) > 500                             # the regime that overshoots
        Pspec = inv(cholesky(Symmetric(Matrix(K))))
        Ẑ, cholH, _ = GLLVModels._coevolution_glm_mode(Poisson(), Yb, N1, β, Λb, LogLink(),
                                                       Pspec, nothing, T, n, d)
        @test Ẑ !== nothing
        @test maximum(abs, grad_at(Yb, Λb, Ẑ)) < 1e-5       # a stationary point (was ~1e13)
        ll50 = coevolution_glm_marginal_loglik(Poisson(), Yb, N1, β, Λb, 1.0, K)
        ll2000 = coevolution_glm_marginal_loglik(Poisson(), Yb, N1, β, Λb, 1.0, K; maxiter = 2000)
        @test isfinite(ll50)
        @test ll50 ≈ ll2000 rtol = 1e-9                     # was -1.07e14 against -157.27
        @test -400 < ll50 < -50
    end

    @testset "a search cut short returns -Inf, not the point it stopped at" begin
        Λb = 5.0 .* Λ
        Yb = counts(5.0)
        @test coevolution_glm_marginal_loglik(Poisson(), Yb, N1, β, Λb, 1.0, K; maxiter = 2) == -Inf
        Pspec = inv(cholesky(Symmetric(Matrix(K))))
        Ẑ, _, _ = GLLVModels._coevolution_glm_mode(Poisson(), Yb, N1, β, Λb, LogLink(),
                                                   Pspec, nothing, T, n, d; maxiter = 2)
        @test Ẑ === nothing
    end

    @testset "moderate loadings: value unchanged by the iteration cap" begin
        for scale in (1.0, 2.0, 3.0)
            Λb = scale .* Λ
            Yb = counts(scale)
            ll = coevolution_glm_marginal_loglik(Poisson(), Yb, N1, β, Λb, 1.0, K)
            @test isfinite(ll)
            @test ll ≈ coevolution_glm_marginal_loglik(Poisson(), Yb, N1, β, Λb, 1.0, K;
                                                       maxiter = 2000) rtol = 1e-10
        end
    end

    @testset "Gaussian identity limit is still exact" begin
        # one Newton step solves the linear-Gaussian mode; damping must not disturb it
        σ = 0.7
        Yg = β .+ Λ * Z' .+ σ .* randn(MersenneTwister(3), T, n)
        ll = coevolution_glm_marginal_loglik(Normal(0.0, σ), Yg, N1, β, Λ, 1.0, K;
                                             link = IdentityLink())
        # dense closed form: vec(Y - β) ~ N(0, K ⊗ ΛΛᵀ + σ² I)
        Σ = kron(Matrix(K), Λ * Λ') + σ^2 * I
        r = vec(Yg .- β)
        ref = -0.5 * (length(r) * log(2π) + logdet(Symmetric(Σ)) + dot(r, Symmetric(Σ) \ r))
        @test ll ≈ ref rtol = 1e-9
    end
end
