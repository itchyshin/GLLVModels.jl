# refs #780: the Wald routes that do not go through `confint(fit, Y)` refuse a fit that did
# not converge, as `confint` and `vcov` do. Profile and bootstrap intervals are not refused,
# and a bridge call keeps its fit.
using Test, GLLVModels, Random, Distributions, LinearAlgebra

@testset "remaining Wald routes refuse a non-converged fit (refs #780)" begin
    G = GLLVModels
    rng = MersenneTwister(780)
    p, n = 4, 80
    z = randn(rng, n)
    x = randn(rng, n)
    λ = [0.8, 0.6, -0.5, 0.7]
    η = 0.5 .+ λ * z'
    Y = [rand(rng, Poisson(exp(η[t, s] + 0.3x[s]))) for t in 1:p, s in 1:n]
    Yg = η .+ 0.3 .* x' .+ 0.5 .* randn(rng, p, n)
    Yg0 = Yg .- sum(Yg; dims = 2) ./ n
    grp = repeat(1:20, inner = 4)
    refused(f) = @test_throws "did not converge" f()

    @testset "structural models" begin
        X3 = randn(rng, p, n, 2)
        X = reshape(x, n, 1)
        TR = randn(rng, p, 2)
        stop = (; family = Poisson(), K = 1, iterations = 1)

        f = fit_gllvm_speciescov(Y; X = X3, stop...)
        @test !f.converged && !f.size_flagged
        refused(() -> confint_speciescov(f, Y, X3))
        f = fit_fourthcorner_gllvm(Y; Xenv = X, TR = TR, stop...)
        @test !f.converged
        refused(() -> confint_fourthcorner(f, Y, X, TR))
        f = fit_rrr_gllvm(Y; X = X, stop...)
        @test !f.converged
        refused(() -> confint_rrr(f, Y, X))
        f = fit_constrained_gllvm(Y; X = X, stop...)
        @test !f.converged
        refused(() -> confint_constrained(f, Y, X))

        g = fit_rrr_gllvm(Y; X = X, family = Poisson(), K = 1)
        @test g.converged
        @test confint_rrr(g, Y, X).pd_hessian
    end

    @testset "SPDE" begin
        nodes = Float64[(i - 1) % 4 for i in 1:16]
        nodes = hcat(nodes, Float64[(i - 1) ÷ 4 for i in 1:16])
        tris = Matrix{Int}(undef, 18, 3)
        t = 0
        for j in 1:3, i in 1:3
            a = (j - 1) * 4 + i
            tris[t += 1, :] = [a, a + 1, a + 5]
            tris[t += 1, :] = [a, a + 5, a + 4]
        end
        locs = 0.1 .+ 2.8 .* rand(rng, 40, 2)
        Ys = 0.3 .+ λ * sin.(locs[:, 1] .+ locs[:, 2])' .+ 0.4 .* randn(rng, p, 40)
        f = fit_spde_latent_gllvm(Ys, nodes, tris, locs; family = Normal(), K = 1, iterations = 1)
        @test !f.converged
        refused(() -> confint_spde_latent(f, Ys, locs))
        refused(() -> coef_table(f, Ys, locs))
    end

    @testset "latent-variable predictor effects" begin
        Xl = reshape(x .- sum(x) / n, n, 1)
        Yo = [clamp(1 + floor(Int, η[t, s] + 0.5), 1, 3) for t in 1:p, s in 1:n]
        for (Yf, f) in ((Y, fit_poisson_gllvm(Y; K = 1, X_lv = Xl, iterations = 1)),
                        (Yo, fit_ordinal_gllvm(Yo; K = 1, X_lv = Xl, iterations = 1)),
                        (Yg0, fit_gaussian_gllvm(Yg0; K = 1, X_lv = Xl, iterations = 1)))
            @test !f.converged
            refused(() -> confint_lv_effects(f, Yf, Xl))
            boot = confint_lv_effects(f, Yf, Xl; method = :bootstrap, n_boot = 3)
            @test boot.method === :bootstrap
        end
        g = fit_gaussian_gllvm(Yg0; K = 1, X_lv = Xl, iterations = 1)
        refused(() -> confint_lv_effects(g, Yg0, Xl; method = :wald_t_unit))
        @test confint_lv_effects(g, Yg0, Xl; method = :profile,
                                 profile_indices = [1]).method === :profile

        # The bridge helper does not call the interval, and keeps the reason.
        stopped = fit_poisson_gllvm(Y; K = 1, X_lv = Xl, iterations = 1)
        out = G._bridge_lv_wald(() -> error("not reached"), stopped, "wald", 0.95, 1)
        @test out.ci_method == "wald" && isempty(out.ci_lower) && isempty(out.ci_upper)
        @test occursin("did not converge", out.ci_note)
        @test !(:lv_effects_se in keys(out))
    end

    @testset "derived quantities and loadings" begin
        f = fit_gaussian_gllvm(Yg; K = 1, has_diag = true, iterations = 1)
        @test !f.converged
        for parm in ("communality", "icc", "rho[1,2]")
            refused(() -> confint(f, Yg; parm = parm))
        end
        refused(() -> confint(f, Yg; parm = "rho[1,2]", method = :fisher_z))
        refused(() -> correlation_wald_ci(f, 1, 2; y = Yg))
        refused(() -> communality_wald_ci(f, 1; y = Yg))
        refused(() -> raw_loading_wald_ci(f, 1, 1; y = Yg))
        refused(() -> standardized_loading_wald_ci(f, 1, 1; y = Yg))
        refused(() -> loading_ci(f, Yg))
        refused(() -> loading_ci(f, Yg; method = :wald_asym))
        @test length(loading_ci(f, Yg; method = :profile)) == p
        @test confint(f, Yg; parm = "communality[1]", method = :bootstrap,
                      n_boot = 3).method === :bootstrap

        M = fill(NaN, p, 1)
        M[1, 1] = 0.8
        pinned = fit_gaussian_gllvm(Yg0; K = 1, lambda_constraint = M, iterations = 1)
        @test !pinned.converged
        refused(() -> flag_unreliable_loadings(pinned, Yg0))
        refused(() -> raw_loading_wald_ci(pinned, 1, 1; y = Yg0))   # the pinned entry
    end

    @testset "random slopes and repeatability" begin
        Z = hcat(ones(n), x)
        f = G.fit_gaussian_random_slope(Yg, grp, Z; K = 1, iterations = 1)
        @test !f.converged
        refused(() -> slope_sd_ci(f, Yg, grp, Z))
        f = G.fit_per_trait_random_slope_gaussian(Yg, grp, Z; iterations = 1)
        @test !f.converged
        refused(() -> slope_sd_ci(f))
        refused(() -> slope_sd_ci(f, Yg, grp, Z))
        f = fit_twolevel_gaussian(Yg, grp; K_B = 1, K_W = 1, iterations = 1)
        @test !f.converged
        refused(() -> repeatability_wald_ci(f, Yg, grp))
        refused(() -> repeatability_ci(f, Yg, grp))
        @test repeatability_ci(f, Yg, grp; method = :bootstrap, nsim = 3) !== nothing
    end

    @testset "replicated unit fits" begin
        Yu = Yg .+ λ * randn(rng, 20)[grp]' .+ 0.6 .* randn(rng, p, 20)[:, grp]
        # The dep / indep start is already the optimum here; an unreachable tolerance is
        # what leaves them flagged.
        for (fit, kw) in ((G.fit_latent_unique_unit_gaussian, (; iterations = 1)),
                          (fit_dep_gllvm, (; g_tol = 1e-300)),
                          (fit_indep_gllvm, (; g_tol = 1e-300)))
            f = fit(Yu, grp; kw...)
            @test !f.converged
            refused(() -> confint(f))
            refused(() -> vcov(f))
        end
        g = fit_indep_gllvm(Yu, grp)
        @test g.converged
        @test confint(g) ≈ hcat(g.parameters .- quantile(Normal(), 0.975) .* g.stderror,
                                g.parameters .+ quantile(Normal(), 0.975) .* g.stderror)
        @test vcov(g) == g.vcov
    end

    # A size the data cannot estimate is not a refusal when it is the only fault (#2020).
    @testset "flagged NB2 size of a covariate fit" begin
        f = G.ConstrainedOrdinationFit(NegativeBinomial(), zeros(p), zeros(p, 1),
            zeros(1, 1), 1e9, LogLink(), -1.0, false, 5, true)
        @test G._require_converged_for_wald!(f, "t") === nothing
        g = G.ConstrainedOrdinationFit(NegativeBinomial(), zeros(p), zeros(p, 1),
            zeros(1, 1), 1e9, LogLink(), -1.0, false, 5)
        @test_throws "did not converge" G._require_converged_for_wald!(g, "t")
    end
end
