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
        display = sprint(show, MIME"text/plain"(), fit)
        @test occursin("X_lv[1]", display)
        @test !occursin("trait_intercept", display)

        # The public family wrapper supplies and labels the trait intercept design.
        fit_intercepts = GLLVModels._fit_gaussian_trait_intercepts(
            y; K = K, X_lv = X_lv, iterations = 300)
        effects = extract_lv_effects(fit_intercepts)
        @test GLLVModels._display_lv_intercept(fit_intercepts) == fit_intercepts.pars.β
        display = sprint(show, MIME"text/plain"(), fit_intercepts)
        @test occursin("trait_intercept  X_lv[1]", display)
        @test extract_lv_effects(fit_intercepts) == effects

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

    # #1638: NaN or Inf in X_lv is refused by name before any fitting. The six single-family
    # fitters are covered in test_covariate_nonfinite.jl; these are the Gaussian fitter and
    # the phylogenetic predictor-informed routes.
    @testset "non-finite X_lv is refused on the Gaussian and phylogenetic routes (#1638)" begin
        G = GLLVModels
        rng = MersenneTwister(7304)
        p, K, n = 4, 1, 30
        X_lv = randn(rng, n, 2)
        phy = G.augmented_phy("((sp1:0.4,sp2:0.4):0.3,(sp3:0.5,sp4:0.5):0.2);")
        yg = randn(rng, p, n); yc = rand(rng, 0:5, p, n); yb = rand(rng, 0:1, p, n)
        yu = clamp.(rand(rng, p, n), 0.05, 0.95); yp = 0.5 .+ rand(rng, p, n)
        yo = [mod(t + s, 3) + 1 for t in 1:p, s in 1:n]
        N1 = ones(Int, p, n); b = zeros(p); L = fill(0.3, p, K); a = fill(0.2, 2, K)
        routes = [
            ("fit_gaussian_gllvm", X -> fit_gaussian_gllvm(yg; K = K, X_lv = X, iterations = 5)),
            ("_fit_phylo_poisson_xlv", X -> G._fit_phylo_poisson_xlv(yc, phy; K = K, X_lv = X, iterations = 1)),
            ("_fit_phylo_binomial_xlv", X -> G._fit_phylo_binomial_xlv(yb, N1, phy; K = K, X_lv = X, iterations = 1)),
            ("_fit_phylo_nb_xlv", X -> G._fit_phylo_nb_xlv(yc, phy; K = K, X_lv = X, iterations = 1)),
            ("_fit_phylo_gamma_xlv", X -> G._fit_phylo_gamma_xlv(yp, phy; K = K, X_lv = X, iterations = 1)),
            ("_fit_phylo_beta_xlv", X -> G._fit_phylo_beta_xlv(yu, phy; K = K, X_lv = X, iterations = 1)),
            ("_fit_phylo_ordinal_xlv", X -> G._fit_phylo_ordinal_xlv(yo, phy; K = K, X_lv = X, iterations = 1)),
            ("_phylo_poisson_xlv_marginal_loglik", X -> G._phylo_poisson_xlv_marginal_loglik(yc, b, L, a, 0.4, phy, X)),
            ("_phylo_binomial_xlv_marginal_loglik", X -> G._phylo_binomial_xlv_marginal_loglik(yb, N1, b, L, a, 0.4, phy, X)),
            ("_phylo_nb_xlv_marginal_loglik", X -> G._phylo_nb_xlv_marginal_loglik(yc, b, L, a, 2.0, 0.4, phy, X)),
            ("_phylo_gamma_xlv_marginal_loglik", X -> G._phylo_gamma_xlv_marginal_loglik(yp, b, L, a, 2.0, 0.4, phy, X)),
            ("_phylo_beta_xlv_marginal_loglik", X -> G._phylo_beta_xlv_marginal_loglik(yu, b, L, a, 2.0, 0.4, phy, X)),
            ("_phylo_ordinal_xlv_marginal_loglik", X -> G._phylo_ordinal_xlv_marginal_loglik(yo, L, a, [-0.5, 0.5], 0.4, phy, X)),
        ]
        for (name, f) in routes, bad in (NaN, Inf)
            X = copy(X_lv); X[3, 2] = bad
            err = try; f(X); nothing; catch e; e; end
            @test err isa ArgumentError
            @test err isa ArgumentError && startswith(err.msg, "$name: X_lv[3, 2] = $bad is not a finite number")
        end
        for (name, f) in routes                 # a finite X_lv still runs
            r = f(X_lv)
            @test r isa Real ? isfinite(r) : r !== nothing
        end
    end
end
