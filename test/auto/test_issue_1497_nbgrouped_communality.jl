# Issue #1497: NBGroupedFit lacked communality / extract_communality /
# correlation / extract_correlations (and the shared latent-scale helpers
# sigma_y_site and link_residual). Methods ported from the #1497 half of
# PR #1498; the grouped NB2 `group = 1:p` default from #1958 is unchanged.
using Test, Random, LinearAlgebra
using GLLVModels
using GLLVModels: link_residual, sigma_y_site, communality, correlation
using SpecialFunctions: trigamma

@testset "#1497 NBGroupedFit communality / extract_communality / correlation" begin
    Random.seed!(42)
    p, n = 4, 18
    Y = rand(0:6, p, n)
    fit = fit_nb_gllvm_grouped(Y; K = 1, group = collect(1:p), iterations = 50, g_tol = 1e-4)
    @test fit isa NBGroupedFit
    @test isfinite(fit.loglik)
    @test residuals(fit, Y) isa AbstractMatrix

    lr = link_residual(fit, Y)
    Σ = sigma_y_site(fit, Y)
    comm = communality(fit, Y)
    R = correlation(fit, Y)

    @test length(lr) == p
    @test all(x -> isfinite(x) && x > 0, lr)
    @test lr ≈ [trigamma(max(fit.r_group[fit.group[t]], 1e-12)) for t in 1:p]
    @test Σ ≈ fit.Λ * fit.Λ' + Diagonal(lr)
    @test length(comm) == p
    @test all(x -> isfinite(x) && 0 <= x <= 1, comm)
    @test comm ≈ diag(fit.Λ * fit.Λ') ./ diag(Σ)
    @test extract_communality(fit, Y) ≈ comm
    @test size(R) == (p, p)
    @test all(isfinite, R)
    @test all(t -> R[t, t] ≈ 1.0, 1:p)
    @test extract_correlations(fit, Y) ≈ R
end

# Known-parameter grouped fit: unsorted groups with unequal r, so the per-trait
# lookup r_group[group[t]] is exercised independently of the optimiser.
@testset "#1497 NBGroupedFit link residual uses per-trait NB2 dispersion" begin
    rng = Random.MersenneTwister(1497)
    p, n = 6, 24
    β = [0.4, -0.2, 0.1, 0.3, -0.5, 0.2]
    Λ = reshape([0.7, 0.4, -0.3, 0.5, 0.2, -0.6], p, 1)
    group = [2, 1, 2, 1, 3, 3]
    r_group = [1.5, 4.0, 12.0]
    Z = randn(rng, n)
    η = [β[t] + Λ[t, 1] * Z[s] for t in 1:p, s in 1:n]
    Y = [rand(rng, GLLVModels.Distributions.NegativeBinomial(r_group[group[t]],
              r_group[group[t]] / (r_group[group[t]] + exp(η[t, s])))) for t in 1:p, s in 1:n]
    fit = NBGroupedFit(β, Λ, r_group, group, LogLink(), 0.0, true, 0)
    lr = link_residual(fit, Y)
    @test lr ≈ [trigamma(r_group[group[t]]) for t in 1:p]
    @test sigma_y_site(fit, Y) ≈ Λ * Λ' + Diagonal(lr)
    @test communality(fit, Y) ≈ diag(Λ * Λ') ./ (diag(Λ * Λ') .+ lr)
    R = correlation(fit, Y)
    @test extract_communality(fit, Y) ≈ communality(fit, Y)
    @test extract_correlations(fit, Y) ≈ R
    @test all(t -> R[t, t] ≈ 1.0, 1:p)
end
