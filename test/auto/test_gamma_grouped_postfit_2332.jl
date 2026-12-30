# Issue #2332: the formula call `gllvm(@formula(y ~ 1), ...; family = Gamma())` returns a
# `GammaGroupedFit` (one shape per trait), which needs `simulate`, `latent_score_sd` and
# `ordination_uncertainty` as `GammaFit` has them.
using Test
using GLLVModels
using Random
using Distributions
using LinearAlgebra
using SpecialFunctions: trigamma

@testset "GammaGroupedFit post-fit calls (#2332)" begin
    rng = MersenneTwister(4); p, n = 4, 50
    Y = [rand(rng, Gamma(3, exp(0.3t) / 3)) for t = 1:p, i = 1:n]
    d = (x = randn(rng, n),)

    @testset "default formula call" begin
        fit = gllvm(@formula(y ~ 1), Y, d; family = Gamma(), K = 1)
        @test fit isa GLLVModels.GammaGroupedFit
        S = simulate(fit, n; rng = MersenneTwister(1))
        @test size(S) == (p, n)
        @test all(x -> isfinite(x) && x > 0, S)
        u = ordination_uncertainty(fit, Y; n_boot = 20, rng = MersenneTwister(2))
        @test u.scores ≈ getLV(fit, Y)
        @test size(u.se) == (n, 1)
        @test all(x -> isfinite(x) && x > 0, u.se)
        @test all(u.lower .<= u.upper)
        sd = latent_score_sd(fit, Y)
        @test size(sd) == (n, 1)
        @test all(x -> 0 < x < 1, sd)
        @test size(extract_Sigma(fit, Y).Sigma) == (p, p)
        @test size(rotate_loadings(fit, Y).Lambda) == (p, 1)
        @test length(extract_rotated_loadings_table(fit, Y).loading) == p
    end

    β = [0.2, 0.5, -0.1, 0.3]
    Λ = [0.6 0.0; 0.3 0.5; -0.4 0.2; 0.2 -0.3]
    grouped(α, group; offset = nothing) = GLLVModels.GammaGroupedFit(
        β, Λ, α, group, LogLink(), 0.0, true, 0, :observed, falses(length(α)) |> collect, offset)

    @testset "equal shapes agree with GammaFit" begin
        g = grouped(fill(2.5, 4), collect(1:4))
        s = GLLVModels.GammaFit(β, Λ, 2.5, LogLink(), 0.0, true, 0)
        @test simulate(g, 30; rng = MersenneTwister(3)) == simulate(s, 30; rng = MersenneTwister(3))
        Yg = simulate(s, 30; rng = MersenneTwister(5))
        for rot in (true, false)
            @test latent_score_sd(g, Yg; rotate = rot) ≈ latent_score_sd(s, Yg; rotate = rot) rtol = 1e-6
        end
        for part in (:total, :shared)
            @test extract_Sigma(g, Yg; part = part).Sigma ≈ extract_Sigma(s, Yg; part = part).Sigma rtol = 1e-6
        end
        @test extract_Sigma(g, Yg; part = :unique).s ≈ extract_Sigma(s, Yg; part = :unique).s rtol = 1e-6
        @test rotate_loadings(g, Yg).Lambda ≈ rotate_loadings(s, Yg).Lambda
        @test rotate_loadings(g, Yg).scores ≈ rotate_loadings(s, Yg).scores rtol = 1e-6
        tg = extract_rotated_loadings_table(g, Yg; loading_scale = :standardized)
        ts = extract_rotated_loadings_table(s, Yg; loading_scale = :standardized)
        @test tg.loading ≈ ts.loading rtol = 1e-6
        a = ordination_uncertainty(g, Yg; n_boot = 15, rng = MersenneTwister(6))
        b = ordination_uncertainty(s, Yg; n_boot = 15, rng = MersenneTwister(6))
        @test a.se ≈ b.se rtol = 1e-6
    end

    α = [0.7, 3.0, 12.0, 40.0]
    group = [3, 1, 4, 2]
    αt = α[group]

    @testset "each trait uses its own shape" begin
        g = grouped(α, group)
        # simulate: the same stream drawn by hand with trait t's shape
        r = MersenneTwister(7)
        want = Matrix{Float64}(undef, 4, 25)
        for s in 1:25
            η = β .+ Λ * randn(r, 2)
            for t in 1:4
                want[t, s] = rand(r, Gamma(αt[t], exp(η[t]) / αt[t]))
            end
        end
        S = simulate(g, 25; rng = MersenneTwister(7))
        @test S ≈ want
        # extract_Sigma and the standardised loadings use each trait's own shape
        Σ = extract_Sigma(g, S).Sigma
        @test Σ ≈ Λ * Λ' + Diagonal(trigamma.(αt)) rtol = 1e-8
        tab = extract_rotated_loadings_table(g, S; method = :none, sign_anchor = :none,
                                             order_axes = false, loading_scale = :standardized)
        @test tab.loading ≈ vec(Λ ./ sqrt.(diag(Σ))) rtol = 1e-8
        # latent_score_sd: Gamma/log observed curvature is α y / μ at the mode
        Z = getLV(g, S; rotate = false)
        sd = latent_score_sd(g, S; rotate = false)
        for s in 1:25
            μ = exp.(β .+ Λ * Z[s, :])
            A = Λ' * Diagonal(αt .* S[:, s] ./ μ) * Λ + I
            @test sd[s, :] ≈ sqrt.(diag(inv(A))) rtol = 1e-6
        end
    end

    @testset "offset, mask and shape errors" begin
        O = reshape(collect(range(-0.5, 0.5; length = 4 * 20)), 4, 20)
        g = grouped(α, group; offset = O)
        S = simulate(g, 20; rng = MersenneTwister(8))
        @test S == simulate(grouped(α, group), 20; rng = MersenneTwister(8), offset = O)
        @test latent_score_sd(g, S) ≈ latent_score_sd(grouped(α, group), S; offset = O)
        @test_throws ArgumentError simulate(g, 21)
        mask = trues(4, 20); mask[2, 3] = false
        S2 = copy(S); S2[2, 3] = 1e3
        @test latent_score_sd(g, S2; mask = mask) ≈ latent_score_sd(g, S; mask = mask)
        @test_throws DimensionMismatch latent_score_sd(g, S[1:3, :])
        @test_throws DimensionMismatch latent_score_sd(g, S; mask = mask[:, 1:5])
        @test_throws ArgumentError ordination_uncertainty(g, replace(S2, 1e3 => missing); n_boot = 5)
    end
end
