# tools/true_parity/campaign/polish_J.jl is the Julia side of the signed Newton-polish comparison
# (docs/dev-log/decisions/2026-10-21-p1-optimizer-stopping-rule.md). It lives under tools/, so no test loaded
# it, and `polish_cov` stopped running when `GllvmCovFit` gained the `prior_metadata` and `convergence` fields:
# it rebuilt the fit with the old ten-field constructor and threw a MethodError (found on the fungi cell,
# 2026-12-15). This file runs `polish_cov` on a small Binomial + covariate fit so the tool cannot rot unseen.
# A module keeps the tool's helper names (fd_gradient, maxdiff, rowsof, ...) out of Main.
module CampaignPolishCovTest

using GLLVModels, Test, Random, LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "tools", "true_parity", "campaign", "polish_J.jl"))

@testset "campaign polish_cov runs on a GllvmCovFit (Binomial + covariate)" begin
    rng = MersenneTwister(20261215)
    p, n, q, K = 5, 80, 1, 1
    x = randn(rng, n)
    z = randn(rng, n)
    b = [0.2, -0.3, 0.5, 0.0, -0.4]
    L = [0.8, -0.5, 0.6, 0.4, -0.7]
    X = zeros(p, n, q)
    for t in 1:p, s in 1:n
        X[t, s, 1] = x[s]
    end
    Y = [Int(rand(rng) < 1 / (1 + exp(-(b[t] + 0.5 * x[s] + L[t] * z[s])))) for t in 1:p, s in 1:n]

    fit = GLLVModels.fit_gllvm_cov(Y; family = GLLVModels.Binomial(), X = X, K = K)
    @test fit isa GLLVModels.GllvmCovFit

    rec = polish_cov(fit, Y, X)

    # The rebuilt objective is the one the fitter minimised.
    @test rec["objective_reproduces_fit_loglik_abs_diff"] <= 1e-8
    @test rec["analytic_vs_fd_gradient_max_abs_diff_at_start"] <= 1e-5
    # A polish step is only taken when it does not lower the log-likelihood.
    @test rec["logLik"] >= rec["logLik_before"]
    @test rec["logLik_before"] ≈ fit.loglik atol = 1e-8
    @test rec["max_abs_gradient"] <= rec["max_abs_gradient_before"]
    @test rec["criterion_met"]
    @test rec["max_abs_gradient"] < POLISH_GRADIENT_BOUND
    @test rec["hessian_positive_definite"]
    # The compared quantities are those of the final parameter vector.
    @test rec["self_consistency_logLik_abs_diff"] == 0.0
    @test length(rec["beta"]) == p + q
    @test length(rec["LLt"]) == p && all(length(r) == p for r in rec["LLt"])
    @test length(rec["eta"]) == p * n
    @test all(isfinite, rec["eta"])
    θ = rec["theta"]
    @test rec["beta"] == θ[1:(p + q)]
end

end # module
