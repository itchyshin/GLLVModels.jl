using GLLVModels, Test, Random, LinearAlgebra, ForwardDiff

@testset "predictor-informed latent-score mean" begin
    @testset "Gaussian C1 fit reports score components and trait effects" begin
        Random.seed!(7301)
        p, K, n, q_lv = 5, 1, 140, 1
        X_lv = reshape(collect(range(-1.5, 1.5; length = n)), n, q_lv)
        Λ_true = reshape([0.9, 0.6, -0.4, 0.3, 0.2], p, K)
        alpha_true = reshape([1.1], q_lv, K)
        Z_mean = X_lv * alpha_true
        Z_innov = 0.2 .* randn(K, n)
        y = Λ_true * (Z_mean' .+ Z_innov) .+ 0.15 .* randn(p, n)

        fit = fit_gaussian_gllvm(y; K = K, X_lv = X_lv, iterations = 300)
        @test fit.converged
        @test fit.pars.alpha_lv !== nothing
        @test size(fit.pars.alpha_lv) == (q_lv, K)

        Zm = getLV(fit, y; X_lv = X_lv, component = :mean, rotate = false)
        Zi = getLV(fit, y; X_lv = X_lv, component = :innovation, rotate = false)
        Zt = getLV(fit, y; X_lv = X_lv, component = :total, rotate = false)
        @test Zm ≈ X_lv * fit.pars.alpha_lv atol = 1e-10
        @test Zt ≈ Zm .+ Zi atol = 1e-10

        B = extract_lv_effects(fit)
        @test size(B) == (p, q_lv)
        @test B ≈ fit.pars.Λ * fit.pars.alpha_lv' atol = 1e-10
        @test extract_lv_effects(fit; type = :axis_effect) ≈ fit.pars.alpha_lv
        @test lv_effects(fit) ≈ B

        η = predict(fit, y; X_lv = X_lv, type = :link)
        @test η ≈ fit.pars.Λ * Zt' atol = 1e-10
        @test fitted(fit, y; X_lv = X_lv) ≈ η
        @test size(residuals(fit, y; X_lv = X_lv), 1) == p
        @test GLLVModels._nparams(fit) == 1 + GLLVModels.rr_theta_len(p, K) + q_lv * K

        @test_throws ArgumentError getLV(fit, y)
        @test_throws ArgumentError getLV(fit, y; X_lv = X_lv, component = :bad)
        @test_throws ArgumentError extract_lv_effects(fit_gaussian_gllvm(y; K = K))
        @test_throws ArgumentError confint(fit; y = y)
        @test_throws ArgumentError profile_ci(fit, 1; y = y)
        @test_throws ArgumentError bootstrap_ci(fit; y = y, n_boot = 2)
    end

    @testset "explicit NLL is AD-friendly" begin
        Random.seed!(7302)
        p, K, n, q_lv = 4, 1, 30, 2
        y = randn(p, n)
        X_lv = randn(n, q_lv)
        θ0 = [zeros(q_lv * K); 0.0; GLLVModels.init_theta_rr(p, K)]
        nll = θ -> GLLVModels.gaussian_lv_nll_packed(θ, y, p, K;
                                                X_lv = X_lv, q_lv = q_lv)
        g = ForwardDiff.gradient(nll, θ0)
        @test length(g) == length(θ0)
        @test all(isfinite, g)
    end

    @testset "C1 unsupported combinations fail clearly" begin
        y = randn(4, 40)
        X_lv = randn(40, 1)
        @test_throws ArgumentError fit_gaussian_gllvm(y; K = 1, X_lv = X_lv, K_W = 1)
        @test_throws ArgumentError fit_gaussian_gllvm(y; K = 1, X_lv = X_lv, has_diag = true)
        @test_throws ArgumentError fit_gaussian_gllvm(y; K = 1, X_lv = X_lv, K_phy = 1)

        phy = fit_gaussian_gllvm(y; K = 1, X_lv = X_lv, K_phy = 1,
                                 Σ_phy = Matrix(I, 4, 4), iterations = 20)
        @test phy.pars.alpha_lv !== nothing
        @test phy.pars.Λ_phy !== nothing
        @test size(extract_lv_effects(phy)) == (4, 1)
    end

    @testset "non-finite X_lv entries fail up front" begin
        rng = MersenneTwister(7303)
        p, K, n, q_lv = 4, 1, 30, 2
        y = randn(rng, p, n)
        X_lv = randn(rng, n, q_lv)

        X_nan = copy(X_lv)
        X_nan[3, 2] = NaN
        @test_throws ArgumentError fit_gaussian_gllvm(y; K = K, X_lv = X_nan, iterations = 300)
        err_nan = try
            fit_gaussian_gllvm(y; K = K, X_lv = X_nan, iterations = 300)
            nothing
        catch e
            e
        end
        @test err_nan isa ArgumentError
        @test occursin("X_lv[3, 2] = NaN", err_nan.msg)

        X_inf = copy(X_lv)
        X_inf[5, 1] = Inf
        @test_throws ArgumentError fit_gaussian_gllvm(y; K = K, X_lv = X_inf, iterations = 300)
        err_inf = try
            fit_gaussian_gllvm(y; K = K, X_lv = X_inf, iterations = 300)
            nothing
        catch e
            e
        end
        @test err_inf isa ArgumentError
        @test occursin("X_lv[5, 1] = Inf", err_inf.msg)
    end

    @testset "non-finite X_lv entries fail up front on every family (#1638)" begin
        rng = MersenneTwister(7304)
        p, K, n, q_lv = 4, 1, 30, 2
        X_lv = randn(rng, n, q_lv)
        X_nan = copy(X_lv)
        X_nan[3, 2] = NaN
        X_inf = copy(X_lv)
        X_inf[3, 2] = Inf

        y_gauss = randn(rng, p, n)
        y_count = rand(rng, 0:5, p, n)
        y_bin = [isodd(t + s) ? 1 : 0 for t in 1:p, s in 1:n]
        y_beta = clamp.(rand(rng, p, n), 0.05, 0.95)
        y_gamma = 0.5 .+ rand(rng, p, n)
        y_ord = [mod(t + s, 3) + 1 for t in 1:p, s in 1:n]

        fitters = [
            ("gaussian", X -> fit_gaussian_gllvm(y_gauss; K = K, X_lv = X, iterations = 5)),
            ("poisson", X -> fit_poisson_gllvm(y_count; K = K, X_lv = X, iterations = 5)),
            ("binomial", X -> fit_binomial_gllvm(y_bin; K = K, X_lv = X, iterations = 5)),
            ("negbin", X -> fit_nb_gllvm(y_count; K = K, X_lv = X, iterations = 5)),
            ("beta", X -> fit_beta_gllvm(y_beta; K = K, X_lv = X, iterations = 5)),
            ("gamma", X -> fit_gamma_gllvm(y_gamma; K = K, X_lv = X, iterations = 5)),
            ("ordinal", X -> fit_ordinal_gllvm(y_ord; K = K, X_lv = X, iterations = 5)),
        ]

        capture(f) = try
            f()
            nothing
        catch e
            e
        end

        for (name, fitter) in fitters
            @testset "$name" begin
                err_nan = capture(() -> fitter(X_nan))
                @test err_nan isa ArgumentError
                @test err_nan isa ArgumentError && occursin("X_lv[3, 2] = NaN", err_nan.msg)

                err_inf = capture(() -> fitter(X_inf))
                @test err_inf isa ArgumentError
                @test err_inf isa ArgumentError && occursin("X_lv[3, 2] = Inf", err_inf.msg)
            end
        end

        # The shared helper is a no-op on finite input and names the first bad cell.
        @test GLLVModels._check_finite_X_lv(X_lv) === nothing
        @test_throws ArgumentError GLLVModels._check_finite_X_lv(X_nan)
        @test_throws ArgumentError GLLVModels._check_finite_X_lv(X_inf)
    end
end
