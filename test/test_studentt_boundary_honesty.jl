using Test, GLLVModels, Random, LinearAlgebra, TOML

# Panel finding 4 (docs/dev-log/core070/parity-panel-2026-09-01.md): a
# Student-t fit whose estimated ν reaches the flat Gaussian-limit boundary
# (ν > 1e6 — the same rule the parity fixture prints but never asserts) must
# say so in its public fit object, symmetric to the R engine's health report.
# The flag is additive: `converged` semantics are unchanged (a converged-flag
# change is a maintainer-gated public-contract change).
@testset "Student-t Gaussian-limit boundary honesty" begin
    rng = MersenneTwister(2026)
    p, n = 2, 80
    Λ_true = reshape([0.6, -0.4], p, 1)
    # Pure Gaussian data: the estimated-ν MLE walks to the ν→∞ boundary.
    Y = Λ_true * randn(rng, 1, n) + 0.5 .* randn(rng, p, n)
    fit = fit_studentt_gllvm(Y; K = 1)   # ν estimated by default
    @test fit.estimated_nu
    @test hasproperty(fit, :nu_boundary)
    νvec = fit.ν isa Real ? [fit.ν] : fit.ν
    if any(>(1e6), νvec)
        @test fit.nu_boundary
        @test occursin("boundary", sprint(show, fit))
    else
        # If the optimizer happens to stop at interior ν, the flag must be false
        # and the data-driven premise is reported rather than silently passed.
        @test !fit.nu_boundary
        @info "boundary not reached on this stream; interior ν" νvec
    end

    # Heavy-tailed data with fixed ν: never flagged.
    ν_true = 4.0
    Yt = Λ_true * randn(rng, 1, n) +
         0.5 .* (randn(rng, p, n) ./ sqrt.(rand(rng, p, n) .* 0 .+ 1)) .+
         0.3 .* randn(rng, p, n)
    fixed = fit_studentt_gllvm(Yt; K = 1, nu = ν_true)
    @test !fixed.estimated_nu
    @test hasproperty(fixed, :nu_boundary) && !fixed.nu_boundary
end

# An estimated ν that runs to the ν → ∞ boundary is restarted from finite ν, so a
# fit does not stop at the Gaussian limit when an interior optimum is higher. Data:
# the stored near-Gaussian parity draw (Julia 1.13.1, seed 73), where the default
# start used to end at ν₁ ≈ 5e9 with logLik −1430.162 while gllvmTMB found the
# interior ν₁ ≈ 17.7 at −1430.097.
@testset "Student-t boundary restart finds the interior ν optimum" begin
    d = TOML.parsefile(joinpath(@__DIR__, "parity", "fixtures", "studentt_neargauss_data.toml"))
    Y = reshape(Float64.(d["Y_column_major"]), d["p"], d["n"])
    f = fit_studentt_gllvm(Y; K = 1, nu = nothing, disp_group = :species,
                           g_tol = 1e-7, iterations = 800)
    @test f.loglik > -1430.10
    @test 10 < f.ν[1] < 30
end

# Scale collapse. With one site and a free intercept per trait, or with a trait that is
# constant and has its own σ, there is no residual for σ to describe: the likelihood
# rises without bound as σ → 0. The optimiser's line search then ends on a zero-length
# step, which Optim reports as converged, and the fit used to come back with
# `converged = true`, σ of 1e-7 to 1e-162 and a log-likelihood in the hundreds or
# thousands. Such a fit now reports `converged = false` and warns; fits with an
# interior optimum are unchanged.
@testset "Student-t scale collapse is not reported as converged" begin
    collapse_warning = r"scale σ ran towards zero"
    Y1 = randn(MersenneTwister(27), 5, 1)                 # one site
    for (K, disp) in ((0, :shared), (1, :shared), (0, :species))
        f = @test_logs (:warn, collapse_warning) match_mode = :any fit_studentt_gllvm(
            Y1; K = K, nu = 4.0, disp_group = disp)
        @test !f.converged
        @test minimum(f.σ) < 1e-6
    end
    # ν estimated, and through the unified entry point.
    f = @test_logs (:warn, collapse_warning) match_mode = :any fit_gllvm(
        Y1; family = StudentTFamily(), K = 0)
    @test !f.converged
    # A constant response matrix (shared σ).
    f = @test_logs (:warn, collapse_warning) match_mode = :any fit_studentt_gllvm(
        fill(0.7, 4, 30); K = 1, nu = 4.0)
    @test !f.converged
    # One constant trait with its own σ: only that trait's scale collapses.
    Yc = randn(MersenneTwister(1), 4, 30)
    Yc[2, :] .= 0.7
    f = @test_logs (:warn, collapse_warning) match_mode = :any fit_studentt_gllvm(
        Yc; K = 1, nu = 4.0, disp_group = :species)
    @test !f.converged
    @test f.σ[2] < 1e-4 && all(>(0.1), f.σ[[1, 3, 4]])

    # Not collapsed: the same constant trait under a shared σ, an ordinary fit with a
    # shared and with a per-trait σ, and two sites (two distinct points per trait bound
    # the Student-t likelihood for ν > 1). No warning, converged, interior σ.
    Yo = randn(MersenneTwister(2), 4, 40)
    for fit in (() -> fit_studentt_gllvm(Yc; K = 1, nu = 4.0),
                () -> fit_studentt_gllvm(Yo; K = 1, nu = 4.0),
                () -> fit_studentt_gllvm(Yo; K = 1, nu = 4.0, disp_group = :species),
                () -> fit_studentt_gllvm(randn(MersenneTwister(5), 4, 2); K = 0, nu = 4.0,
                                         disp_group = :species))
        g = @test_logs fit()
        @test g.converged
        @test isfinite(g.loglik) && minimum(g.σ) > 0.05
    end
end
