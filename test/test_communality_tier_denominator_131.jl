# Refs #131. Shinichi decision 29 Nov 9:38 AM MT (via Brian), SHINICHI-0938-1129:
# communality(fit) uses R's tier-local denominator; the full per-site variance is
# available as communality(fit; denominator = :site).
using Test
using GLLVModels
using Random

@testset "communality tier-local denominator (#131)" begin
    @testset "no diagonal term: tier-local communality is 1, site-wide is not" begin
        Random.seed!(131)
        p, K, n = 4, 1, 300
        Λ = reshape([0.8, 0.6, 0.4, -0.3], p, K)
        y = Λ * randn(K, n) + 0.4 * randn(p, n)
        fit = fit_gaussian_gllvm(y; K = K)
        tier = GLLVModels.communality(fit)
        site = GLLVModels.communality(fit; denominator = :site)
        @test tier ≈ ones(p) atol = 1e-12                    # R: shared == total at the tier
        @test tier == GLLVModels.extract_communality(fit; level = :unit)
        @test all(site .< tier)                              # sigma_eps^2 > 0 enters only :site
        Σ = GLLVModels.sigma_y_site(fit)
        ΛΛ = fit.pars.Λ * fit.pars.Λ'
        @test site ≈ [ΛΛ[t, t] / Σ[t, t] for t in 1:p] rtol = 1e-12
        @test GLLVModels.extract_communality(fit; level = :total) == site
    end

    @testset "has_diag, K_W == 0: identified total, so tier == site (#701)" begin
        Random.seed!(132)
        p, n = 4, 400
        Λ = reshape([0.9, 0.7, 0.5, -0.4], p, 1)
        y = Λ * randn(1, n) + 0.5 * randn(p, n)
        fit = fit_gaussian_gllvm(y; K = 1, has_diag = true)
        @test GLLVModels.communality(fit) ≈ GLLVModels.communality(fit; denominator = :site) rtol = 1e-12
    end

    @testset "has_diag with a W tier: tier-local excludes W and sigma_eps" begin
        Random.seed!(133)
        p, K_B, K_W = 3, 1, 1
        Λ_B = 0.6 .* randn(p, K_B); Λ_W = 0.4 .* randn(p, K_W)
        σ²_B = 0.1 .+ 0.1 .* rand(p); σ²_W = 0.1 .+ 0.1 .* rand(p)
        nindiv, nobs = 40, 4
        indiv = repeat(1:nindiv, inner = nobs)
        Y = zeros(p, nindiv * nobs)
        col = 0
        for i in 1:nindiv
            b = Λ_B * randn(K_B) .+ sqrt.(σ²_B) .* randn(p)
            for _ in 1:nobs
                col += 1
                Y[:, col] = b .+ Λ_W * randn(K_W) .+ sqrt.(σ²_W) .* randn(p)
            end
        end
        fit = fit_gaussian_gllvm(Y; K = K_B, K_W = K_W, has_diag = true)
        tier = GLLVModels.communality(fit)
        site = GLLVModels.communality(fit; denominator = :site)
        ΛΛ = fit.pars.Λ * fit.pars.Λ'
        @test tier ≈ [ΛΛ[t, t] / (ΛΛ[t, t] + fit.pars.σ²_B[t]) for t in 1:p] rtol = 1e-12
        @test all(tier .>= site .- 1e-12)
        # The packed-θ function agrees with the fit-level value for both denominators, and
        # its default is :site: the interval code and direct callers need a quantity that
        # is not identically 1 on a fit without a diagonal term.
        spec = GLLVModels._derived_spec(fit)
        θ = fit.pars.θ_packed
        @test [GLLVModels._communality_packed(θ, spec, t; denominator = :tier) for t in 1:p] ≈ tier rtol = 1e-10
        @test [GLLVModels._communality_packed(θ, spec, t; denominator = :site) for t in 1:p] ≈ site rtol = 1e-10
        @test [GLLVModels._communality_packed(θ, spec, t) for t in 1:p] ≈ site rtol = 1e-10
        # proportions(:shared) stays on the site denominator so shares still sum to 1.
        @test GLLVModels.proportions(fit; component = :shared) ≈ site rtol = 1e-12
    end

    @testset "the bridge keeps reporting the full per-site fraction" begin
        Random.seed!(135)
        p, n = 4, 200
        Λ = reshape([0.8, 0.6, 0.4, -0.3], p, 1)
        y = Λ * randn(1, n) + 0.4 * randn(p, n)
        X = zeros(p, n, p + 1)                      # intercept dummies and one covariate
        for t in 1:p, s in 1:n
            X[t, s, t] = 1.0
            X[t, s, p + 1] = sin(s)
        end
        X_lv = reshape(cos.(1:n), n, 1)
        routes = (
            (;),
            (; options = Dict("reml" => true)),
            (; X = X),
            (; X_lv = X_lv),
        )
        for kw in routes
            br = GLLVModels.bridge_fit(; y = y, family = "gaussian", d = 1, kw...)
            L = br.loadings
            @test br.communality ≈ [sum(abs2, L[t, :]) / br.Sigma[t, t] for t in 1:p] rtol = 1e-8
            @test all(br.communality .< 1)          # sigma_eps^2 > 0 is in the denominator
        end
    end

    @testset "unknown denominator is refused" begin
        Random.seed!(134)
        y = randn(3, 100)
        fit = fit_gaussian_gllvm(y; K = 1)
        @test_throws ArgumentError GLLVModels.communality(fit; denominator = :bogus)
    end
end
