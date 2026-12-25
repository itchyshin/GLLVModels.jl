using Test, GLLVModels, Random, LinearAlgebra, TOML
using StableRNGs: StableRNG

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

# Scale collapse. With one site, a constant trait, or a trait in which many responses are
# exactly equal, the likelihood rises without bound as σ → 0. The optimiser's line search
# then ends on a zero-length step, which Optim reports as converged, and the fit used to
# come back with `converged = true`, σ of 1e-6 to 1e-162 and a meaningless log-likelihood.
const _STT_COLLAPSE = r"not at a maximum of the likelihood in the scale"

@testset "Student-t scale collapse is not reported as converged" begin
    collapsed(fit) = @test_logs (:warn, _STT_COLLAPSE) match_mode = :any fit()
    Y1 = randn(MersenneTwister(27), 5, 1)                 # one site
    for (K, disp) in ((0, :shared), (1, :shared), (0, :species))
        f = collapsed(() -> fit_studentt_gllvm(Y1; K = K, nu = 4.0, disp_group = disp))
        @test !f.converged
        @test minimum(f.σ) < 1e-6
    end
    # ν estimated, and through the unified entry point.
    @test !collapsed(() -> fit_gllvm(Y1; family = StudentTFamily(), K = 0)).converged
    # One site in large units: the optimiser stops at σ near 1e6, still not at a maximum.
    @test !collapsed(() -> fit_studentt_gllvm(1e6 .* Y1; K = 0, nu = 4.0)).converged
    # A constant response matrix (shared σ).
    @test !collapsed(() -> fit_studentt_gllvm(fill(0.7, 4, 30); K = 1, nu = 4.0)).converged
    # One constant trait with its own σ: only that trait's scale collapses.
    Yc = randn(MersenneTwister(1), 4, 30)
    Yc[2, :] .= 0.7
    f = @test_logs (:warn, r"of trait 2: ") match_mode = :any fit_studentt_gllvm(
        Yc; K = 1, nu = 4.0, disp_group = :species)
    @test !f.converged
    @test f.σ[2] < 1e-4 && all(>(0.1), f.σ[[1, 3, 4]])
    # 60% of one trait's responses equal, ν estimated. With K = 0 the log-likelihood is higher
    # at σ/e²; with K = 1 it cannot be computed there.
    for (n, K) in ((100, 0), (30, 1))
        r = MersenneTwister(101)
        Yt = randn(r, 4, n)
        Yt[2, randperm(r, n)[1:round(Int, 0.6n)]] .= 0.0
        f = collapsed(() -> fit_studentt_gllvm(Yt; K = K, disp_group = :species))
        @test !f.converged
        @test f.σ[2] < 1e-4 && all(>(0.1), f.σ[[1, 3, 4]])
    end
end

@testset "Student-t ordinary fits are not called collapsed" begin
    # Default call (shared σ, ν estimated) on ordinary data. These fits stop beside a small
    # jump of the :observed objective, where the slope in log σ is large. The t noise is built
    # from normal draws, so that every Julia version sees the same data.
    function ordinary(seed, p, n)
        r = StableRNG(seed)
        β = randn(r, p); Λ = 0.8 .* randn(r, p, 1); σ = exp.(0.5 .* randn(r, p))
        t4 = randn(r, p, n) ./ sqrt.(dropdims(sum(abs2, randn(r, 4, p, n); dims = 1); dims = 1) ./ 4)
        return β .+ Λ * randn(r, 1, n) .+ σ .* t4
    end
    Yc = randn(MersenneTwister(1), 4, 30); Yc[2, :] .= 0.7
    Yo = randn(MersenneTwister(2), 4, 40)
    Yn = copy(Yo); Yn[2, :] .= 0.7 .+ 1e-6 .* Yn[2, :]                   # a small but real σ
    for fit in (() -> fit_studentt_gllvm(ordinary(16, 5, 100); K = 1),
                () -> fit_studentt_gllvm(ordinary(19, 5, 30); K = 1),
                () -> fit_studentt_gllvm(ordinary(32, 5, 30); K = 1),
                () -> fit_studentt_gllvm(Yc; K = 1, nu = 4.0),       # shared σ, one constant trait
                () -> fit_studentt_gllvm(Yo; K = 1, nu = 4.0),
                () -> fit_studentt_gllvm(Yo; K = 1, nu = 4.0, disp_group = :species),
                () -> fit_studentt_gllvm(randn(MersenneTwister(5), 4, 2); K = 0, nu = 4.0,
                                         disp_group = :species))
        g = @test_logs fit()
        @test g.converged
        @test isfinite(g.loglik) && minimum(g.σ) > 0.05
    end
    g = @test_logs fit_studentt_gllvm(Yn; K = 0, nu = 4.0, disp_group = :species)
    @test g.converged && g.σ[2] < 1e-5
end

@testset "Student-t scale collapse rule" begin
    rule(f, lσ, Y, nu) = GLLVModels._studentt_scale_collapse(f, [lσ], 1:1, Y, nu)
    flat(θ) = 5.0                                         # σ/e² is no better
    wall(θ) = θ[1] < -20 ? 1e12 : 5.0                     # σ/e² cannot be computed
    Yo = randn(MersenneTwister(2), 4, 40)
    Yt = copy(Yo); Yt[:, 1:24] .= 0.0                     # 60% equal
    Yout = copy(Yo); Yout[3, 5] = 1e6                     # a gross outlier
    for f in (flat, wall)
        @test rule(f, -20.0, Yt, nothing).trait == 1      # unbounded for ν below 1.5
        @test rule(f, -20.0, Yt, 1.4) !== nothing
        @test rule(f, -20.0, Yt, 1.6) === nothing         # bounded: 0.6 < 1.6 * 0.4
        @test rule(f, -20.0, Yt, fill(1.4, 4)) !== nothing
        @test rule(f, 0.0, Yt, nothing) === nothing       # a maximum beside the ray
        @test rule(f, -20.0, Yo, nothing) === nothing     # small σ, no equal responses
        @test rule(f, 0.0, Yout, nothing) === nothing
        @test rule(f, 0.0, fill(0.7, 4, 30), 4.0) !== nothing
        @test rule(f, 0.0, Yo[:, 1:1], 4.0) !== nothing   # one site
    end
    # Size of the rise that counts, whatever the data.
    @test rule(θ -> θ[1] < 0 ? 4.6 : 5.0, 0.0, Yo, nothing) === nothing
    @test rule(θ -> θ[1] < 0 ? 4.4 : 5.0, 0.0, Yo, nothing).trait == 1
end
