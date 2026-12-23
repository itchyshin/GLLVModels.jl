using Test, GLLVModels, Random
using Distributions: Poisson, Normal
using LinearAlgebra: Diagonal
using StableRNGs

# gllvmTMB_diagnose scans the implied correlation matrix of Σ_y for |ρ| > corr_tol. A
# non-Gaussian fit carries loadings only, so its Σ_y was taken as ΛΛᵀ, of rank K. At
# K = 1 every pair has |ρ| = 1 exactly: each healthy fit got p(p-1)/2 flags and
# check_gllvmTMB(fit).pass was false.
@testset "gllvmTMB_diagnose: no correlation flags from a loadings-only Σ_y" begin
    rng = StableRNG(20261214)
    p, n = 6, 200
    lam = [0.6, -0.4, 0.5, 0.3, -0.5, 0.4]
    Y = [rand(rng, Poisson(exp(1.0 + lam[t] * z))) for t in 1:p, z in randn(rng, n)]

    fit = fit_gllvm(Y; family = Poisson(), K = 1)
    @test fit.converged
    d = gllvmTMB_diagnose(fit)
    @test !any(f -> startswith(f, "correlation_near_boundary"), d.boundary_flags)
    @test d.pass
    @test check_gllvmTMB(fit).pass
    tbl = fit_diagnostic_table(fit)
    @test tbl.status[findfirst(==("correlation_boundary"), tbl.check)] === :unavailable

    # K = 2: two parallel loading rows are a rank statement as well, not a boundary
    fit2 = fit_gllvm(Y; family = Poisson(), K = 2)
    Λ2 = copy(fit2.Λ)
    Λ2[2, :] .= 2 .* Λ2[1, :]
    par2 = GLLVModels.PoissonFit((f === :Λ ? Λ2 : getfield(fit2, f) for f in fieldnames(GLLVModels.PoissonFit))...)
    @test !any(f -> startswith(f, "correlation_near_boundary"), gllvmTMB_diagnose(par2).boundary_flags)

    # A per-trait-variance Gaussian fit keeps its residual variances in `φ²`, which the scan
    # does not read, so it saw ΛΛᵀ alone as well (10 flags at p = 5 before).
    Yp = lam[1:5] * randn(rng, 1, n) .+ 0.5 .* randn(rng, 5, n)
    fp = fit_gllvm(Yp; family = Normal(), K = 1, pervar = true)
    @test !any(f -> startswith(f, "correlation_near_boundary"), gllvmTMB_diagnose(fp).boundary_flags)
    # ... and the scan now runs on ΛΛᵀ + diag(φ²): the row is a verdict, and a small φ² is flagged.
    ctbl(f) = (t = fit_diagnostic_table(f); t.status[findfirst(==("correlation_boundary"), t.check)])
    @test ctbl(fp) === :pass
    @test GLLVModels._implied_Sigma_y(fp) ≈ fp.Λ * fp.Λ' + Diagonal(fp.φ²)
    tightp = GLLVModels.GaussianPerVarFit(fp.β, fill(3.0, 5, 1), fill(0.01, 5), fp.loglik, fp.converged,
                                          fp.iterations, fill(0.01, 5), 0.0)
    @test length(gllvmTMB_diagnose(tightp).boundary_flags) >= 10
    @test ctbl(tightp) === :fail
    # A fixed residual SD is part of φ² = ψ² + fixed_residual_sd²: with Λ = 1 and φ² = 0.25
    # every correlation is 1 / 1.25 = 0.8. Reading ψ² = 1e-6 alone gave 0.999999 and 10 flags.
    ψ = fill(1e-6, 5)
    fixedp = GLLVModels.GaussianPerVarFit(fp.β, ones(5, 1), ψ .+ 0.25, fp.loglik, fp.converged,
                                          fp.iterations, ψ, 0.5)
    Σf = GLLVModels._implied_Sigma_y(fixedp)
    @test Σf[1, 1] ≈ 1.250001
    @test Σf[1, 2] / Σf[1, 1] ≈ 0.8 atol = 1e-5
    @test !any(f -> startswith(f, "correlation_near_boundary"), gllvmTMB_diagnose(fixedp).boundary_flags)
    @test ctbl(fixedp) === :pass
    @test compare_fits_Sigma_table(fixedp, fixedp).Sigma1 ≈ Σf
    # ψ² at exactly zero still has the fixed residual tier, so the scan runs.
    zerop = GLLVModels.GaussianPerVarFit(fp.β, ones(5, 1), fill(0.25, 5), fp.loglik, fp.converged,
                                         fp.iterations, zeros(5), 0.5)
    @test ctbl(zerop) === :pass

    # A Gaussian fit has a residual tier: the scan still runs and still flags.
    Yg = lam * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    g = fit_gaussian_gllvm(Yg; K = 1)
    @test gllvmTMB_diagnose(g; y = Yg).pass
    tight = GLLVModels.GllvmFit(g.model, merge(g.pars, (Λ = reshape(fill(3.0, p), p, 1), σ_eps = 0.05)),
                                g.logLik, g.n_iter, g.converged, g.optim_result, g.cputime)
    @test any(f -> startswith(f, "correlation_near_boundary"), gllvmTMB_diagnose(tight).boundary_flags)
end
