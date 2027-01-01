using GLLVModels, Test, Random, LinearAlgebra, Statistics, ForwardDiff, Optim

# Tests for issue #2172: analytic Woodbury value-and-gradient for Gaussian REML
# (`_gaussian_reml_fg!` / `_gaussian_reml_negloglik_and_grad!`) wired into
# `fit_gaussian_reml` via `Optim.only_fg!`.

@testset "Gaussian REML analytic gradient (#2172)" begin

    @testset "matches ForwardDiff across (p, K, q) grid" begin
        rng = MersenneTwister(217201)
        configs = [
            (6,  1, 40, 0), (6,  1, 40, 3),
            (6,  2, 45, 0), (6,  2, 45, 3),
            (6,  3, 50, 0), (6,  3, 50, 3),
            (20, 1, 60, 0), (20, 1, 60, 4),
            (20, 2, 60, 0), (20, 2, 60, 4),
            (20, 3, 60, 0), (20, 3, 60, 4),
            (50, 1, 80, 0), (50, 1, 80, 5),
            (50, 2, 80, 0), (50, 2, 80, 5),
            (50, 3, 80, 0), (50, 3, 80, 5),
        ]
        for (p, K, n, q) in configs
            Λ = tril(0.5 .* randn(rng, p, K))
            σ = 0.4 + 0.8 * rand(rng)
            X = q > 0 ? randn(rng, p, n, q) : zeros(p, n, 0)
            Y = randn(rng, p, n)
            rr = GLLVModels.rr_theta_len(p, K)
            θ = vcat(GLLVModels.pack_lambda(Λ), log(σ))

            nll = t -> -GLLVModels.gaussian_reml_loglik(
                Y, X, GLLVModels.unpack_lambda(t[1:rr], p, K), exp(t[rr + 1]))
            f_ad = nll(θ)
            g_ad = ForwardDiff.gradient(nll, θ)

            g = similar(θ)
            f = GLLVModels._gaussian_reml_negloglik_and_grad!(g, Y, X, θ, p, K)
            @test isapprox(f, f_ad; rtol = 1e-10, atol = 1e-10)
            @test isapprox(g, g_ad; rtol = 1e-10, atol = 1e-10)
        end
    end

    @testset "only_fg! call modes (both, value-only, gradient-only)" begin
        rng = MersenneTwister(217202)
        p, K, n, q = 8, 2, 40, 3
        Λ = tril(0.6 .* randn(rng, p, K))
        σ = 0.7
        X = randn(rng, p, n, q)
        Y = randn(rng, p, n)
        rr = GLLVModels.rr_theta_len(p, K)
        θ = vcat(GLLVModels.pack_lambda(Λ), log(σ))
        X_mat = GLLVModels._pack_reml_design(X, Float64)

        g_both = fill(NaN, length(θ))
        f_both = GLLVModels._gaussian_reml_fg!(0.0, g_both, θ, Y, X_mat, p, K, q)
        f_only = GLLVModels._gaussian_reml_fg!(0.0, nothing, θ, Y, X_mat, p, K, q)
        g_only = fill(NaN, length(θ))
        ret_g  = GLLVModels._gaussian_reml_fg!(nothing, g_only, θ, Y, X_mat, p, K, q)

        @test f_only == f_both
        @test ret_g === nothing
        @test g_only == g_both
    end

    @testset "stress scales, integer inputs, and extreme log_sigma guard" begin
        rng = MersenneTwister(217203)
        p, K, n, q = 10, 2, 50, 2
        X = randn(rng, p, n, q)
        Y = randn(rng, p, n)
        rr = GLLVModels.rr_theta_len(p, K)
        for σ in (0.05, 0.25, 3.0)
            Λ = tril(1.2 .* randn(rng, p, K))
            θ = vcat(GLLVModels.pack_lambda(Λ), log(σ))
            nll = t -> -GLLVModels.gaussian_reml_loglik(
                Y, X, GLLVModels.unpack_lambda(t[1:rr], p, K), exp(t[rr + 1]))
            g_ad = ForwardDiff.gradient(nll, θ)
            g = similar(θ)
            f = GLLVModels._gaussian_reml_negloglik_and_grad!(g, Y, X, θ, p, K)
            @test isapprox(f, nll(θ); rtol = 1e-10, atol = 1e-10)
            @test isapprox(g, g_ad; rtol = 1e-10, atol = 1e-10)
        end

        # Integer data and design arrays promote cleanly and match Float64
        Yi = round.(Int, 2 .* Y)
        Xi = round.(Int, 2 .* X)
        Λi = tril(0.5 .* randn(rng, p, K))
        θi = vcat(GLLVModels.pack_lambda(Λi), log(0.8))
        gi = similar(θi); gf = similar(θi)
        fi = GLLVModels._gaussian_reml_negloglik_and_grad!(gi, Yi, Xi, θi, p, K)
        ff = GLLVModels._gaussian_reml_negloglik_and_grad!(gf, Float64.(Yi), Float64.(Xi), θi, p, K)
        @test isapprox(fi, ff; rtol = 1e-12, atol = 1e-12)
        @test isapprox(gi, gf; rtol = 1e-12, atol = 1e-12)

        # Extreme η (underflow/overflow of σ²) returns Inf / NaN without throwing
        for η_bad in (-1000.0, 1000.0)
            θ_bad = copy(θi); θ_bad[end] = η_bad
            g_bad = zeros(length(θ_bad))
            f_bad = GLLVModels._gaussian_reml_negloglik_and_grad!(g_bad, Y, X, θ_bad, p, K)
            @test f_bad == Inf
            @test all(isnan, g_bad)
        end
    end

    @testset "fit_gaussian_reml convergence, optimality, and ForwardDiff parity" begin
        rng = MersenneTwister(217204)
        for (p, K, n, q) in [(6, 2, 120, 3), (20, 2, 120, 3), (50, 3, 150, 2), (6, 1, 60, 0)]
            Λt = tril(0.6 .* randn(rng, p, K))
            σt = 0.5
            βt = q > 0 ? randn(rng, q) : Float64[]
            X = q > 0 ? randn(rng, p, n, q) : zeros(p, n, 0)
            Y = Matrix{Float64}(undef, p, n)
            for s in 1:n
                μ = q > 0 ? [sum(X[t, s, k] * βt[k] for k in 1:q) for t in 1:p] : zeros(p)
                Y[:, s] = μ .+ Λt * randn(rng, K) .+ σt .* randn(rng, p)
            end

            rfit = fit_gaussian_reml(Y, X; K = K, algorithm = :lbfgs)
            @test rfit.converged
            @test isapprox(rfit.reml_loglik,
                           GLLVModels.gaussian_reml_loglik(Y, X, rfit.Λ, rfit.σ_eps);
                           rtol = 1e-10, atol = 1e-10)
            θ̂ = vcat(GLLVModels.pack_lambda(rfit.Λ), log(rfit.σ_eps))
            ĝ = similar(θ̂)
            GLLVModels._gaussian_reml_negloglik_and_grad!(ĝ, Y, X, θ̂, p, K)
            @test norm(ĝ, Inf) ≤ 1e-4  # main's converged REML fits already stop above 1e-6

            if q > 0
                β_gls, _ = GLLVModels._gaussian_gls(Y, X, rfit.Λ, rfit.σ_eps)
                @test isapprox(rfit.β, β_gls; rtol = 1e-10, atol = 1e-10)
            else
                @test isempty(rfit.β)
            end

            if p == 6 && K == 2 && q == 3
                @test isapprox(rfit.σ_eps, σt; atol = 0.15)
                @test maximum(abs.(rfit.β .- βt)) < 0.3
                @test cor(vec(rfit.Λ * rfit.Λ'), vec(Λt * Λt')) > 0.8

                # Compare against a ForwardDiff L-BFGS fit from the same PPCA warm start
                # (avoiding Λ = 0, which is a saddle point with zero Λ gradient).
                M_ols = zeros(q, q); v_ols = zeros(q)
                for s in 1:n
                    Xs = @view X[:, s, :]
                    M_ols .+= Xs' * Xs
                    v_ols .+= Xs' * @view(Y[:, s])
                end
                β_ols = M_ols \ v_ols
                yres = copy(Y)
                for s in 1:n
                    yres[:, s] .-= @view(X[:, s, :]) * β_ols
                end
                Λ0, σ0 = GLLVModels.ppca_init(yres, K)
                θ0 = vcat(GLLVModels.pack_lambda(Λ0), log(σ0))
                rr = GLLVModels.rr_theta_len(p, K)
                nll = t -> -GLLVModels.gaussian_reml_loglik(
                    Y, X, GLLVModels.unpack_lambda(t[1:rr], p, K), exp(t[rr + 1]))
                ls = Optim.LBFGS(linesearch = Optim.LineSearches.MoreThuente())
                res_ad = Optim.optimize(nll, θ0, ls,
                                        Optim.Options(g_tol = 1e-6, iterations = 500);
                                        autodiff = :forward)
                θ_ad = Optim.minimizer(res_ad)
                Λ_ad = GLLVModels.unpack_lambda(θ_ad[1:rr], p, K)
                σ_ad = exp(θ_ad[rr + 1])
                @test Optim.converged(res_ad)
                @test isapprox(rfit.reml_loglik, -Optim.minimum(res_ad); rtol = 1e-7, atol = 1e-7)
                @test isapprox(rfit.σ_eps, σ_ad; rtol = 1e-4, atol = 1e-4)
                @test isapprox(rfit.Λ * rfit.Λ', Λ_ad * Λ_ad'; rtol = 1e-3, atol = 1e-3)
            end
        end
    end
end
