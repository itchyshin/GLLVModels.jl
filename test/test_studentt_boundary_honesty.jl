using Test, GLLVModels, Random, LinearAlgebra, Statistics, TOML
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
const _STT_COLLAPSE = r"did not settle at a maximum of the likelihood in the scale"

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
    # The other σ are not checked: the likelihood has no maximum here, and the stationarity
    # test (refs #505) sends the fit to the rescaled retry, which on Julia 1.13 ends at σ₃ near 74 (the
    # same estimates as without the collapse check).
    @test f.σ[2] < 1e-4
    # 60% of one trait's responses equal, ν estimated. With K = 0 the log-likelihood is higher
    # at σ/e²; with K = 1 it cannot be computed there.
    for (n, K) in ((100, 0), (30, 1))
        r = MersenneTwister(101)
        Yt = randn(r, 4, n)
        Yt[2, randperm(r, n)[1:round(Int, 0.6n)]] .= 0.0
        f = @test_logs (:warn, r"of trait 2: ") match_mode = :any fit_studentt_gllvm(
            Yt; K = K, disp_group = :species)
        @test !f.converged
        # The other σ are not checked: the likelihood has no maximum, and where the search
        # leaves them depends on the CPU (0.02 to 1.4 seen on x86).
        @test f.σ[2] < 1e-4
    end
end

# Many zeros, one σ for all traits and ν estimated (the fitter's default call). The search
# stops at any σ on its way to zero, 1e-3 to 0.3 of the spread here, where σ/e² with all else
# held is no better. The likelihood has no maximum all the same: on a path that fits the zeros
# exactly it passes the fit and keeps rising.
@testset "Student-t with many zeros and a shared scale" begin
    function censored(seed, p, n, cutoff)
        r = StableRNG(seed)
        β = randn(r, p); Λ = 0.8 .* randn(r, p, 1); σ = exp.(0.5 .* randn(r, p))
        t4 = randn(r, p, n) ./ sqrt.(dropdims(sum(abs2, randn(r, 4, p, n); dims = 1); dims = 1) ./ 4)
        Y = β .+ Λ * randn(r, 1, n) .+ σ .* t4
        return max.(0.0, Y .- cutoff(Y))
    end
    share(q) = Y -> [quantile(y, q) for y in eachrow(Y)]
    Y60 = censored(9, 3, 20, share(0.6))
    Y75 = censored(9, 3, 20, share(0.75))
    Yu = 1e-6 .* censored(2, 3, 20, share(0.75))         # the start σ = 1 is far too large
    Ymix = censored(5, 4, 40, Y -> 0.3)                   # unevenly over the traits
    @test mean(iszero, Ymix) < 0.5
    w = argmin(vec(sum(iszero, Ymix; dims = 2)))          # the latent variable carries this trait
    βw = zeros(4); βw[w] = mean(Ymix[w, :])
    Λw = zeros(4, 1); Λw[w, 1] = std(Ymix[w, :])
    for (Y, K, β, Λ) in ((Y60, 1, zeros(3), zeros(3, 1)), (Y75, 1, zeros(3), zeros(3, 1)),
                         (Yu, 0, zeros(3), zeros(3, 1)), (Ymix, 1, βw, Λw))
        f = @test_logs (:warn, _STT_COLLAPSE) match_mode = :any fit_studentt_gllvm(Y; K = K)
        @test !f.converged
        path(σ) = GLLVModels.studentt_marginal_loglik_laplace(Y, Λ, β, σ * maximum(Y); ν = 1.0001)
        @test f.loglik < path(1e-9) < path(1e-12) - 10
    end
    # The warning must not depend on where the search stops, which differs between Julia
    # versions and platforms. A short iteration limit stops it at other points.
    for Y in (Y60, Y75, Ymix), iterations in (5, 10, 20)
        f = @test_logs (:warn, _STT_COLLAPSE) match_mode = :any fit_studentt_gllvm(
            Y; K = 1, iterations = iterations)
        @test !f.converged
    end
    # The same data with a bounded likelihood: 60% zeros and ν = 4.
    g = @test_logs fit_studentt_gllvm(Y60; K = 1, nu = 4.0)
    @test g.converged
    # Bounded and stopped short: not converged, but not called collapsed.
    logs, h = Test.collect_test_logs() do
        fit_studentt_gllvm(Y60; K = 1, nu = 4.0, iterations = 5)
    end
    @test !h.converged
    @test !any(l -> occursin(_STT_COLLAPSE, l.message), logs)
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
    # The first three are not collapsed, but they are not reported as converged either: the
    # stationarity test (refs #505) finds a point nearby that is higher by 0.002 to 0.04, over
    # its threshold of 0.001. Each has a site where the observed curvature is nearly singular
    # (smallest eigenvalue below 0.01), and since #2328 the fit says so and names
    # hessian = :fisher. That is the only warning: they are still not called collapsed.
    for fit in (() -> fit_studentt_gllvm(ordinary(16, 5, 100); K = 1),
                () -> fit_studentt_gllvm(ordinary(19, 5, 30); K = 1),
                () -> fit_studentt_gllvm(ordinary(32, 5, 30); K = 1))
        g = @test_logs (:warn, r"nearly singular.*hessian = :fisher") fit()
        @test !g.converged
        @test isfinite(g.loglik) && minimum(g.σ) > 0.05
    end
    for fit in (() -> fit_studentt_gllvm(Yc; K = 1, nu = 4.0),       # shared σ, one constant trait
                () -> fit_studentt_gllvm(Yo; K = 1, nu = 4.0),
                () -> fit_studentt_gllvm(Yo; K = 1, nu = 4.0, disp_group = :species),
                () -> fit_studentt_gllvm(randn(MersenneTwister(5), 4, 2); K = 0, nu = 4.0,
                                         disp_group = :species))
        g = @test_logs fit()
        @test g.converged
        @test isfinite(g.loglik) && minimum(g.σ) > 0.05
    end
    g = @test_logs fit_studentt_gllvm(Yn; K = 0, nu = 4.0, disp_group = :species)
    @test g.σ[2] < 1e-5           # refused by the stationarity test too (higher by 0.003)
    # Ratings and rounded data (default call). So many responses are equal that the likelihood
    # is unbounded, but the fit is a proper maximum at an ordinary σ and must stay converged.
    rating(seed) = clamp.(round.(ordinary(seed, 5, 80) .+ 3), 1.0, 5.0)
    for (Y, σ, ll) in ((rating(906), 0.770, -530.211), (rating(919), 0.711, -520.810),
                       (round.(ordinary(906, 5, 60)), 0.654, -495.854))
        g = @test_logs fit_studentt_gllvm(Y; K = 1)
        @test g.converged
        @test g.σ ≈ σ atol = 0.001
        @test g.loglik ≈ ll atol = 0.001
        # A point on the unbounded path is higher all the same.
        c = map(GLLVModels._most_common, eachrow(Y))
        w = argmin(vec(sum(Y .== c; dims = 2)))
        Λ = zeros(5, 1); Λ[w, 1] = std(Y[w, :]); c[w] = mean(Y[w, :])
        @test GLLVModels.studentt_marginal_loglik_laplace(Y, Λ, c, 1e-9; ν = 1.0001) > ll + 10
    end
    # Three categories (default call): not converged, the likelihood unbounded by the count
    # of equal responses, and one site nearly singular. Both warnings are given, so the
    # advice to refit with hessian = :fisher is not lost.
    for seed in (5, 7, 15)
        Y = clamp.(round.(0.7 .* ordinary(seed, 4, 40) .+ 2), 1.0, 3.0)
        g = @test_logs (:warn, _STT_COLLAPSE) (:warn, r"nearly singular.*hessian = :fisher") fit_studentt_gllvm(Y; K = 1)
        @test !g.converged
    end
end

@testset "Student-t scale collapse rule" begin
    # K = 0: θ holds four intercepts, log σ and, if it is estimated, log(ν - 1).
    stay(θ) = θ                                           # a search that finds no way back
    rule(f, lσ, Y, nu; search = stay) = GLLVModels._studentt_scale_collapse(
        f, [fill(0.1, 4); lσ; (nu === nothing ? [log(2.0)] : Float64[])], 5:5, Y, nu, 0, search)
    flat(θ) = 5.0                                         # σ/e² is no better
    wall(θ) = θ[5] < -20 ? 1e12 : 5.0                     # σ/e² cannot be computed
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
    @test rule(θ -> θ[5] < 0 ? 4.6 : 5.0, 0.0, Yo, nothing) === nothing
    @test rule(θ -> θ[5] < 0 ? 4.4 : 5.0, 0.0, Yo, nothing).trait == 1
    # The path: intercepts at the most common response, ν near 1 and σ/e² beat the fit.
    path(gain) = θ -> θ[1:4] == zeros(4) && θ[5] == -2 && 1 + exp(θ[6]) < 1.001 ? 5.0 - gain : 5.0
    @test rule(path(0.6), 0.0, Yt, nothing).trait == 1
    @test rule(path(0.4), 0.0, Yt, nothing) === nothing
    @test rule(path(0.6), 0.0, Yo, nothing) === nothing   # no equal responses
    # Every rule but "no variation" starts one more search at σ/√e. A fit to whose σ it returns
    # is a proper maximum; one that ends more than 10% lower is not.
    back(δ) = θ -> (@test θ[5] in (-0.5, -20.5); [θ[1:4]; θ[5] + 0.5 - δ; θ[6:end]])
    for (f, lσ) in ((flat, -20.0), (θ -> θ[5] < -1 ? 4.4 : 5.0, 0.0), (path(0.6), 0.0))
        @test rule(f, lσ, Yt, nothing; search = back(0.05)) === nothing
        @test rule(f, lσ, Yt, nothing; search = back(0.15)).trait == 1
    end
    @test rule(flat, 0.0, fill(0.7, 4, 30), 4.0; search = back(0.0)) !== nothing
    # No search from a point at which the likelihood cannot be computed.
    @test rule(wall, -20.0, Yt, nothing; search = θ -> error("not called")).trait == 1
    # Zeros are 60% of all responses but not the median of the first two traits.
    Ym = copy(Yo); Ym[1:2, 1:16] .= 0.0; Ym[1:2, 17:40] .= 1 .+ abs.(Ym[1:2, 17:40]); Ym[3:4, 1:32] .= 0.0
    @test rule(path(0.6), 0.0, Ym, nothing).trait == 1
    # One σ per trait and K = 1: only trait 2 is moved. θ = [β; Λ; log σ].
    Y2 = copy(Yo); Y2[2, 1:36] .= 0.7
    own(θ) = θ == [0.1, 0.7, 0.1, 0.1, 0.5, 0.0, 0.5, 0.5, 0.0, -2.0, 0.0, 0.0] ? 4.0 : 5.0
    at = [fill(0.1, 4); fill(0.5, 4); zeros(4)]
    @test GLLVModels._studentt_scale_collapse(own, at, 9:12, Y2, 4.0, 1, stay).trait == 2
    # One σ and K = 1: the latent variable can carry trait 1, which has no zeros, so 45% zeros
    # are enough. With K = 0 they are not.
    Y1 = copy(Yo); Y1[2:4, 1:24] .= 0.0
    carry(θ) = θ[2:4] == zeros(3) && θ[6:8] == zeros(3) && θ[9] == -2 &&
               θ[1] ≈ mean(Y1[1, :]) && θ[5] ≈ std(Y1[1, :]; corrected = false) ? 4.0 : 5.0
    @test GLLVModels._studentt_scale_collapse(carry, [fill(0.1, 4); fill(0.5, 4); 0.0], 9:9, Y1, 1.4, 1, stay).trait == 1
    @test rule(θ -> θ[2:4] == zeros(3) && θ[5] == -2 ? 4.0 : 5.0, 0.0, Y1, 1.4) === nothing
    @test GLLVModels._most_common([3.0, 1.0, 0.0, 3.0, -0.0]) == 0.0
end
