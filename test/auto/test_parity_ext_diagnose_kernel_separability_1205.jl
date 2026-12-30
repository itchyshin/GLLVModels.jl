# gllvm-parity-tag: scorecard #1649, row ext_diagnose_kernel_separability.
# Fixed kernels: the two R pairs are built here with `make_cross_kernel`, and Julia's
# `diagnose_kernel_separability(K1, K2)` is compared with the values gllvmTMB gave.
# Fit method (principal angle between the two loading tiers, Julia only): orthogonal tiers.
# test/test_diagnostics.jl has the missing-tier and identical-tier cases.

using Test
using GLLVModels
using Random
using TOML

@testset "diagnose_kernel_separability: two kernel pairs against gllvmTMB (refs #1649)" begin
    fx = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures",
        "parity_ext_diagnose_kernel_separability", "fixture.toml"))
    @test fx["gllvmtmb_commit"] == "c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9"
    A_H = [1.0 0.0; 0.0 1.0]
    A_P = [1.0 0.0; 0.0 1.0]
    W_phy = [1.0 0.2; 0.2 1.0]
    W_tip = [0.2 1.0; 1.0 0.2]
    K_tip = make_cross_kernel(A_H, A_P, W_tip; rho = 0.5)
    pairs_r = (
        "cross_phy_tip" => (make_cross_kernel(A_H, A_P, W_phy; rho = 0.5), K_tip),
        "low_rho_vs_tip" => (make_cross_kernel(A_H, A_P, ones(2, 2); rho = 0.05), K_tip),
    )
    @testset "$name" for (name, (K1, K2)) in pairs_r
        sec = fx["r"][name]
        got = only(diagnose_kernel_separability(K1, K2).pairs)
        @test got.similarity ≈ sec["similarity"] atol = 1e-12
        @test got.overlap_class == sec["overlap_class"]
        @test got.recommendation == sec["recommendation"]
    end
end

@testset "diagnose_kernel_separability: orthogonal loading tiers of a fit are separable" begin
    p, n = 4, 100
    y = 0.5 * randn(MersenneTwister(150), p, n)
    fit = fit_gaussian_gllvm(y; K = 1, K_W = 1)
    pars = merge(fit.pars, (Λ = [1.0 0.0; 0.0 1.0; 0.0 0.0; 0.0 0.0],
                            Λ_W = [0.0 0.0; 0.0 0.0; 1.0 0.0; 0.0 1.0]))
    orthofit = GllvmFit(fit.model, pars, fit.logLik, fit.n_iter, fit.converged,
                        fit.optim_result, fit.cputime)
    r = diagnose_kernel_separability(orthofit)
    @test r.separable === true
    @test r.min_principal_angle ≈ π / 2
end
