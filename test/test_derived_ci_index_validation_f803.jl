using GLLVModels, Test, Random, LinearAlgebra, Statistics

# Regression: out-of-range trait/axis indices and invalid components must raise
# ArgumentError, not return a pinned zero row or throw a raw BoundsError.
if !isdefined(GLLVModels, :transformed_wald_ci_derived)
    Base.include(GLLVModels, joinpath(@__DIR__, "..", "src", "confint_derived_wald.jl"))
end

@testset "derived CI index validation (f8-03)" begin
    G = GLLVModels
    rng = MersenneTwister(1)
    p, n = 5, 200
    Λ1 = reshape([1.0, 0.8, 0.6, -0.5, 0.4], p, 1)
    y1 = Λ1 * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit1 = fit_gaussian_gllvm(y1; K = 1)

    @testset "K = 1 fit: invalid indices throw ArgumentError" begin
        @test_throws ArgumentError G.raw_loading_wald_ci(fit1, 1, 99; y = y1)
        @test_throws ArgumentError G.raw_loading_wald_ci(fit1, 1, 2; y = y1)
        @test_throws ArgumentError G.raw_loading_wald_ci(fit1, 0, 1; y = y1)
        @test_throws ArgumentError G.raw_loading_wald_ci(fit1, 99, 1; y = y1)
        @test_throws ArgumentError G.raw_loading_wald_ci(fit1, 1, 2; y = y1, component = :Z)
        @test_throws ArgumentError G.raw_loading_wald_ci(fit1, 1, 2; y = y1, component = :W)
        @test_throws ArgumentError G.loading_profile_exploratory(fit1, 1, 99; y = y1)
        @test_throws ArgumentError G.loading_profile_exploratory(fit1, -3, 1; y = y1)
        @test_throws ArgumentError G.loading_profile_exploratory(fit1, 99, 1; y = y1)
        @test_throws ArgumentError G.loading_profile_exploratory(fit1, 1, 2; y = y1, component = :Z)
        @test_throws ArgumentError G.loading_profile_exploratory(fit1, 1, 2; y = y1, component = :W)
        @test_throws ArgumentError G.standardized_loading_wald_ci(fit1, 99, 1; y = y1)
        @test_throws ArgumentError G.standardized_loading_wald_ci(fit1, 1, 99; y = y1)
        @test_throws ArgumentError G.standardized_loading_wald_ci(fit1, 0, 1; y = y1)
        @test_throws ArgumentError G.communality_wald_ci(fit1, 99; y = y1)
        @test_throws ArgumentError G.communality_wald_ci(fit1, 0; y = y1)
        @test_throws ArgumentError G.correlation_wald_ci(fit1, 1, 99; y = y1)
        @test_throws ArgumentError G.correlation_wald_ci(fit1, 0, 2; y = y1)
        @test_throws ArgumentError G.phylo_signal_wald_ci(fit1, 99; y = y1)
        @test_throws ArgumentError G.profile_ci_total_variance(fit1, 99; y = y1)
        @test_throws ArgumentError G.profile_ci_total_variance(fit1, 0; y = y1)
        @test_throws ArgumentError G.profile_ci_phylo_signal(fit1, 99; y = y1)
    end

    @testset "K = 2 fit: valid calls unchanged" begin
        Λ2 = [0.9 0.0; 0.5 0.6; 0.3 -0.4; -0.2 0.5; 0.4 0.3]
        y2 = Λ2 * randn(rng, 2, n) .+ 0.4 .* randn(rng, p, n)
        fit2 = fit_gaussian_gllvm(y2; K = 2)
        w = G.raw_loading_wald_ci(fit2, 1, 2; y = y2)
        @test w.method === :pinned
        @test w.estimate == 0.0 == w.lower == w.upper
        pr = G.loading_profile_exploratory(fit2, 1, 2; y = y2)
        @test pr.method === :pinned
        @test pr.estimate == 0.0 == pr.lower == pr.upper
        r = G.raw_loading_wald_ci(fit2, 3, 2; y = y2)
        @test isfinite(r.lower) && isfinite(r.upper) && r.lower < r.upper
        s = G.standardized_loading_wald_ci(fit2, 3, 2; y = y2)
        @test isfinite(s.lower) && isfinite(s.upper)
        c = G.communality_wald_ci(fit2, 2; y = y2)
        @test isfinite(c.lower) && isfinite(c.upper)
        ρ = G.correlation_wald_ci(fit2, 1, 2; y = y2)
        @test isfinite(ρ.lower) && isfinite(ρ.upper)
    end
end
