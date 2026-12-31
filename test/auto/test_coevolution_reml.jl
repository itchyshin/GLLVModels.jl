# REML for the matrix-normal coevolution model, against a dense restricted likelihood that shares
# no code with the package.
using GLLVModels, LinearAlgebra, Random, Test

function dense_coevolution_reml(Y, K, Σ)
    T, n = size(Y)
    X = kron(ones(n), Matrix(1.0I, T, T))
    F = cholesky(Symmetric(kron(K, Σ)))
    A = cholesky(Symmetric(X' * (F \ X)))
    μ = A \ (X' * (F \ vec(Y)))
    r = vec(Y) - X * μ
    return -(T * (n - 1) * log(2π) + logdet(F) + logdet(A) + dot(r, F \ r)) / 2, μ
end

function coevolution_data(rng, T, n, d)
    A = randn(rng, n, n)
    K = Matrix(Symmetric(A * A' / n + 0.3I))
    Y = (randn(rng, T, d) * randn(rng, d, n) + 0.5 * randn(rng, T, n)) * cholesky(K).U
    return Y .+ 3 .* randn(rng, T), K
end

trait_cov(f) = f.Λ * f.Λ' + f.σ^2 * I

@testset "coevolution REML" begin
    @testset "dense value, ML ratio, units: T=$T n=$n d=$d" for (T, n, d) in ((4, 15, 1), (5, 12, 2), (6, 5, 2), (3, 20, 2))
        Y, K = coevolution_data(Xoshiro(100T + n), T, n, d)
        f = fit_coevolution_gaussian(Y, K; d, reml = true)
        value, μ = dense_coevolution_reml(Y, K, trait_cov(f))
        @test f.converged && f.reml && f.algorithm === :closed_form
        @test f.logLik ≈ value atol = 1e-8
        @test f.mu ≈ μ atol = 1e-8
        # A maximum: no nearby covariance of the same form does better.
        rng = Xoshiro(1)
        for _ in 1:20
            Λ = f.Λ .+ 0.02 .* randn(rng, T, d)
            @test dense_coevolution_reml(Y, K, Λ * Λ' + (f.σ * exp(0.02 * randn(rng)))^2 * I)[1] <= f.logLik + 1e-9
        end
        for c in (1e-6, 1.0, 1e6), a in (:ai_reml, :lbfgs)
            g = fit_coevolution_gaussian(c .* Y, K; d, reml = true, algorithm = a)
            @test g.converged
            @test g.logLik ≈ f.logLik - T * (n - 1) * log(c) atol = 1e-6
            @test trait_cov(g) ./ c^2 ≈ trait_cov(f) rtol = 1e-4
        end
        g = fit_coevolution_gaussian(Y, 7 .* K; d, reml = true)
        @test g.logLik ≈ f.logLik atol = 1e-8
        @test 7 .* trait_cov(g) ≈ trait_cov(f) rtol = 1e-8
    end

    @testset "n / (n - 1) times maximum likelihood" begin
        Y, K = coevolution_data(Xoshiro(7), 5, 30, 2)
        m = fit_coevolution_gaussian(Y, K; d = 2)
        f = fit_coevolution_gaussian(Y, K; d = 2, reml = true)
        @test m.converged
        @test propertynames(m) == (:Λ, :σ, :logLik, :converged, :mu)
        @test trait_cov(f) ≈ (30 / 29) .* trait_cov(m) rtol = 1e-5
        @test f.mu == m.mu
    end

    @testset "profile over kernels" begin
        rng = Xoshiro(3)
        A = Matrix(1.0I, 8, 8); W = rand(rng, 8, 8)
        Y = randn(rng, 4, 16)
        p = profile_cross_rho(A, A, W, (K, ρ) -> fit_coevolution_gaussian(Y, K; d = 1, reml = true);
            rho_grid = [0.0, 0.4, 0.8], keep_fits = true)
        @test all(==(:ok), p.table.status)
        for (i, ρ) in enumerate((0.0, 0.4, 0.8))
            K = make_cross_kernel(A, A, W; rho = ρ)
            @test p.table.logLik[i] ≈ dense_coevolution_reml(Y, K, trait_cov(p.fits[i]))[1] atol = 1e-8
        end
    end

    @testset "refusals" begin
        rng = Xoshiro(5)
        Y, K = coevolution_data(rng, 4, 30, 2)
        reml(Y, K, d; kw...) = fit_coevolution_gaussian(Y, K; d, reml = true, kw...)
        @test_throws "needs d < T" reml(Y, K, 4)
        @test_throws "needs d < T" reml(Y[1:1, :], K, 1)
        @test_throws "fit Y exactly" reml(Y[:, 1:3], K[1:3, 1:3], 2)
        constant = copy(Y); constant[3, :] .= 5; constant[4, :] .= 3
        @test_throws "fit Y exactly" reml(constant, K, 2)
        @test reml(constant, K, 1).converged
        @test_throws "fit Y exactly" reml(Y[[1, 1, 1], :], K, 1)
        for n in 8:2:24
            twin = K[1:n, 1:n]
            twin[n, :] = twin[1, :]; twin[:, n] = twin[:, 1]; twin[n, n] = twin[1, 1]
            @test_throws ArgumentError reml(Y[:, 1:n], twin, 1)
        end
        @test_throws ArgumentError reml(Y, K, 1; algorithm = :newton)
        @test_throws ArgumentError reml(Y, K, 1; g_tol = 1e-4)
        @test_throws ArgumentError fit_coevolution_gaussian(Y, K; d = 1, algorithm = :ai_reml)
        @test_throws ArgumentError reml(replace(Y, Y[1] => missing), K, 1)
    end
end
