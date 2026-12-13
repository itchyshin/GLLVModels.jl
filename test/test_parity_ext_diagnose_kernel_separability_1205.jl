# gllvm-parity-tag: scorecard #1649
# Numeric driver for scorecard row ext_diagnose_kernel_separability.
# R: fixed-kernel Frobenius-style similarity (gllvmTMB kernel-helpers.R).
# Julia: smallest principal angle between Λ_B and Λ_W on a GllvmFit.
# Cross-language quantities are NOT_COMPARABLE (see PR DECISIONS); this file
# pins each engine against its own fixture oracle at scorecard tolerance.

using Test
using GLLVModels
using Random
using TOML
using LinearAlgebra

const _FIXTURE = joinpath(
    @__DIR__, "fixtures", "parity_ext_diagnose_kernel_separability", "fixture.toml")
const _GLLVM_PIN = "c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9"

"""Scorecard comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|)."""
function _scorecard_close(a::Real, b::Real)
    tol = 1e-6 + 1e-4 * max(abs(a), abs(b))
    return abs(a - b) <= tol
end

@testset "ext_diagnose_kernel_separability — R vs Julia driver (refs #1649)" begin
    fx = TOML.parsefile(_FIXTURE)
    @test fx["gllvmtmb_commit"] == _GLLVM_PIN

    @testset "R oracle (fixed kernels)" begin
        @testset "cross_phy_tip" begin
            sec = fx["r"]["cross_phy_tip"]
            @test sec["similarity"] ≈ 0.38461538461538464 rtol = 0 atol = 1e-12
            @test sec["overlap_class"] == "moderate"
            @test sec["recommendation"] == "sensitivity_required"
        end
        @testset "low_rho_vs_tip" begin
            sec = fx["r"]["low_rho_vs_tip"]
            @test sec["similarity"] ≈ 0.83205029433784361 rtol = 0 atol = 1e-12
            @test sec["overlap_class"] == "high"
            @test sec["recommendation"] == "collapse_or_single_covariance"
        end
    end

    @testset "Julia oracle (GllvmFit loading tiers)" begin
        jx = fx["jl"]

        Random.seed!(15)
        p, K, n = 4, 1, 150
        Λ_true = reshape([0.7, 0.5, 0.4, -0.3], p, K)
        y = Λ_true * randn(K, n) .+ 0.5 * randn(p, n)
        fit = fit_gaussian_gllvm(y; K = K)
        r = diagnose_kernel_separability(fit)
        st = jx["single_tier"]
        @test st["separable_missing"] == true
        @test st["min_principal_angle_missing"] == true
        @test r.separable === missing
        @test r.min_principal_angle === missing

        Random.seed!(150)
        p, K, n = 4, 1, 100
        y = 0.5 * randn(p, n)
        fit = fit_gaussian_gllvm(y; K = K, K_W = 1)
        badpars = merge(fit.pars, (Λ = fill(0.2, p, 1), Λ_W = fill(0.2, p, 1)))
        badfit = GllvmFit(fit.model, badpars, fit.logLik, fit.n_iter, fit.converged,
                          fit.optim_result, fit.cputime)
        r = diagnose_kernel_separability(badfit)
        id = jx["identical_column_spaces"]
        @test r.separable == id["separable"]
        @test _scorecard_close(r.min_principal_angle, id["min_principal_angle"])
        @test r.separable === false
        @test r.min_principal_angle == 0.0

        Λ_B = [1.0 0.0; 0.0 1.0; 0.0 0.0; 0.0 0.0]
        Λ_W = [0.0 0.0; 0.0 0.0; 1.0 0.0; 0.0 1.0]
        pars = merge(fit.pars, (Λ = Λ_B, Λ_W = Λ_W))
        orthofit = GllvmFit(fit.model, pars, fit.logLik, fit.n_iter, fit.converged,
                            fit.optim_result, fit.cputime)
        r = diagnose_kernel_separability(orthofit)
        ot = jx["orthogonal_tiers"]
        @test r.separable == ot["separable"]
        @test _scorecard_close(r.min_principal_angle, ot["min_principal_angle"])
        @test r.separable === true
        @test r.min_principal_angle ≈ π / 2
    end

    @testset "NOT_COMPARABLE cross-estimand (documented)" begin
        # R similarity on fixed kernels is not the Julia principal angle on loadings.
        r_sim = fx["r"]["cross_phy_tip"]["similarity"]
        jl_ang = fx["jl"]["orthogonal_tiers"]["min_principal_angle"]
        @test !(_scorecard_close(r_sim, jl_ang))
    end
end