using GLLVModels, Test, Random, LinearAlgebra, Distributions

# The coevolution GLM (Normal family, identity link) depended on the units of the response.
#   * The mode search and the marginal passed the linear predictor through the plain
#     `_clamp_eta`, which caps it at ±30 whatever the link. Under the identity link η is the
#     mean, so any response beyond 30 was scored against a mean of 30: the Laplace value was
#     not the Gaussian marginal, and `fit_coevolution_glm(100 .* Y, K; family = Normal())`
#     returned converged = true with the loadings collapsed to zero, 32.6 log-likelihood
#     units below the optimum.
#   * The start (Λ0 = 0.1 .* randn, a variance floor of 1e-4) and g_tol are absolute: at
#     1e4 × Y the start sat on the Λ = 0 saddle with a gradient below g_tol (converged = true
#     after 6 iterations, loadings zero), and at 1e-4 × Y the fit did not converge.
# The Normal/identity model is exactly equivariant: Y → cY gives β → cβ, Λ → cΛ, σ² → c²σ²,
# logLik → logLik − N log c.

@testset "coevolution GLM, Normal identity: no ±30 cap, no dependence on units" begin
    decay(p, c) = [exp(-c * abs(i - j)) for i in 1:p, j in 1:p]
    n_H, n_P = 15, 15
    W = [exp(-abs(i - j) / 3) for i in 1:n_H, j in 1:n_P]
    K = Matrix(make_cross_kernel(decay(n_H, 0.4), decay(n_P, 0.4), W; rho = 0.5))
    n = size(K, 1)
    rng = MersenneTwister(3)
    T = 4
    Λ = reshape([0.9, 0.7, -0.6, 0.8], T, 1)
    β = [0.5, -0.2, 0.1, 0.3]
    σ = 0.5
    Z = cholesky(Symmetric(K)).L * randn(rng, n, 1)
    Y = β .+ Λ * Z' .+ σ .* randn(rng, T, n)

    # Dense closed form: vec(Y) ~ N(1_n ⊗ β, K ⊗ ΛΛᵀ + σ² I). The Laplace value is exact here.
    function dense_ll(Ym, βv, Λm, σv)
        C = Symmetric(kron(K, Λm * Λm') + σv^2 * I)
        return logpdf(MvNormal(repeat(βv, n), C), vec(Ym))
    end

    @testset "marginal is the Gaussian marginal beyond ±30" begin
        N1 = ones(T, n)
        for (c, shift) in ((1.0, 0.0), (1.0, 100.0), (100.0, 0.0), (1e3, -5e3))
            Yc = c .* Y .+ shift
            βc = c .* β .+ shift
            got = coevolution_glm_marginal_loglik(Normal(0.0, c * σ), Yc, N1, βc, c .* Λ, 1.0, K;
                                                  link = IdentityLink())
            @test got ≈ dense_ll(Yc, βc, c .* Λ, c * σ) rtol = 1e-9
        end
    end

    @testset "fit does not depend on the units of Y" begin
        Random.seed!(1)
        ref = fit_coevolution_glm(Y, K; family = Normal(), d = 1)
        @test ref.converged
        @test abs((ref.Λ * ref.Λ')[1, 2]) > 0.1                    # loadings not collapsed
        @test ref.loglik ≈ dense_ll(Y, ref.β, ref.Λ, sqrt(ref.dispersion)) rtol = 1e-8
        G0 = ref.Λ * ref.Λ'
        for c in (1e-4, 1e-2, 100.0, 1e4)
            Random.seed!(1)
            f = fit_coevolution_glm(c .* Y, K; family = Normal(), d = 1)
            @test f.converged
            @test f.loglik + T * n * log(c) ≈ ref.loglik atol = 1e-5
            @test (f.Λ * f.Λ') ./ c^2 ≈ G0 rtol = 1e-5
            @test f.β ./ c ≈ ref.β atol = 1e-5
            @test f.dispersion / c^2 ≈ ref.dispersion rtol = 1e-5
            @test f.loglik ≈ dense_ll(c .* Y, f.β, f.Λ, sqrt(f.dispersion)) rtol = 1e-8
        end
    end

    @testset "a large mean is fitted, not capped" begin
        Random.seed!(1)
        ref = fit_coevolution_glm(Y, K; family = Normal(), d = 1)
        Random.seed!(1)
        f = fit_coevolution_glm(Y .+ 250.0, K; family = Normal(), d = 1)
        @test f.converged
        @test f.loglik ≈ ref.loglik atol = 1e-4
        @test f.β ≈ ref.β .+ 250.0 atol = 1e-3
        @test f.Λ * f.Λ' ≈ ref.Λ * ref.Λ' rtol = 1e-3
    end

    @testset "block-NA responses: units over the observed cells" begin
        Ym = Matrix{Union{Missing, Float64}}(Y)
        Ym[1:2, (n_H + 1):n] .= missing                             # hosts' traits on partners
        Ym[3:4, 1:n_H] .= missing
        n_obs = count(!ismissing, Ym)
        Random.seed!(2)
        ref = fit_coevolution_glm(Ym, K; family = Normal(), d = 1)
        c = 1e3
        Yc = Matrix{Union{Missing, Float64}}(c .* Y)
        Yc[ismissing.(Ym)] .= missing
        Random.seed!(2)
        f = fit_coevolution_glm(Yc, K; family = Normal(), d = 1)
        @test f.converged == ref.converged
        @test f.loglik + n_obs * log(c) ≈ ref.loglik atol = 1e-5
        @test (f.Λ * f.Λ') ./ c^2 ≈ ref.Λ * ref.Λ' rtol = 1e-4
    end
end
