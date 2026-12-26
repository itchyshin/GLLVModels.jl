# refs #1675: two repairs of the two-level confirmatory-loading routes.
#
#   1. A pinned two-level fit uses the extra starts of the fit without pins, so a converged
#      fit is never worse than the single start and the extra runs do not depend on the
#      units of the data.
#   2. The two-level Wald step no longer asks a plain positive-definite test of a Hessian
#      that has directions the data do not determine. Exactly flat directions are taken
#      out analytically, a curvature below a fixed cut (this package's own choice, 1e-3
#      in unit-free coordinates) counts as not determined, and a quantity that depends on
#      such a direction gets NaN. A unique variance at zero is found by the likelihood
#      (setting it to exactly zero costs at most 5e-4 of log-likelihood), not by its
#      value, and decisions are taken at the stationary point next to the fit, not where
#      the optimiser happened to stop. No standard errors for: a fit that did not
#      converge or is not next to a stationary point; a level with two or more factors
#      that has an exactly flat direction or a unique variance at zero; on a level with
#      one factor, a quantity whose standard error would be too small because a variance
#      at zero is only weakly held there. A fit made with center = false is judged on its
#      own likelihood.
#
# The simulated data come from StableRNG, so they are the same on every Julia version.
using Test
using GLLVModels
using DelimitedFiles
using LinearAlgebra
using Random
using StableRNGs
import ForwardDiff

const _RW_DIR = joinpath(@__DIR__, "..", "fixtures")

function _rw_small_design(seed; r = 3, p = 4, L = 40)
    rng = StableRNG(seed)
    lb = [0.9, 0.7, 0.5, 0.4]; lw = [0.1, -0.2, -0.25, 0.15]
    sb = [0.01, 0.02, 0.01, 0.01]; sw = [0.3, 0.3, 0.35, 0.5]
    Y = zeros(p, L * r); c = 0
    for i in 1:L
        b = lb .* randn(rng) .+ sqrt.(sb) .* randn(rng, p)
        for _ in 1:r
            c += 1
            Y[:, c] = b .+ lw .* randn(rng) .+ sqrt.(sw) .* randn(rng, p)
        end
    end
    return Y, repeat(1:L, inner = r)
end

# A pinned fit from the default start only: the package's own routine with the further
# starts switched off (`identified = false`).
function _rw_single_start(Y, ind, M_B, M_W)
    p, n = size(Y)
    yf = Y .- sum(Y; dims = 2) ./ n
    L = maximum(ind)
    idx = [findall(==(g), ind) for g in 1:L]
    pins = GLLVModels._twolevel_pin_pairs(p, 1, 1, M_B, M_W)
    return GLLVModels._twolevel_optimize_pinned(yf, idx, p, 1, 1, L, pins;
        σ²_B_init = 0.5, σ²_W_init = 0.5, g_tol = 1e-8, iterations = 1000, center = true, identified = false,
        lambda_constraint = M_B, lambda_constraint_W = M_W).loglik
end

@testset "pinned two-level fit: further starts keep the best optimum" begin
    # (seed, level of the pin) => best log-likelihood over eight starts, measured before the
    # change. From the default start alone the pinned fit stopped 2.16, 4.78, 1.19 and 0.38
    # below it, with converged = true each time.
    best = Dict((125, :W) => -493.66704823, (125, :B) => -520.61568818,
                (195, :W) => -499.26063380, (16, :B) => -537.19127121)
    for ((seed, lev), ll_best) in best
        Y, ind = _rw_small_design(seed)
        M = fill(NaN, 4, 1); M[1, 1] = 0.0
        pin = lev === :W ? (; lambda_constraint_W = M) : (; lambda_constraint = M)
        fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, pin...)
        @test fit.converged
        @test fit.loglik > ll_best - 1e-4
        # never worse than the single start
        M_B = lev === :B ? M : nothing
        M_W = lev === :W ? M : nothing
        @test fit.loglik >= _rw_single_start(Y, ind, M_B, M_W)
        # the same optimum when the data are in other units: log L(cY) = log L(Y) - n p log c
        for c in (10.0, 0.1)
            fc = fit_twolevel_gaussian(c .* Y, ind; K_B = 1, K_W = 1, pin...)
            @test fc.loglik + length(Y) * log(c) > ll_best - 1e-4
            Λc = lev === :W ? fc.Λ_W : fc.Λ_B
            @test Λc[1, 1] == 0.0
        end
        # the pin is held and the reported log-likelihood is that of the returned parameters
        Λ = lev === :W ? fit.Λ_W : fit.Λ_B
        @test Λ[1, 1] == 0.0
        Yc = Y .- sum(Y; dims = 2) ./ size(Y, 2)
        @test isapprox(twolevel_marginal_loglik(Yc, ind, fit.Λ_B, fit.σ²_B, fit.Λ_W, fit.σ²_W),
                       fit.loglik; atol = 1e-6)
    end
end

@testset "two-level Wald: undetermined directions give NaN, not a verdict" begin
    Y = readdlm(joinpath(_RW_DIR, "confirmatory_lambda_retention_extend_1649_Y.csv"), ',', Float64)
    ind = vec(readdlm(
        joinpath(_RW_DIR, "confirmatory_lambda_retention_extend_1649_individual.csv"), ',', Int))
    # K_W = 2 with p = 4 and unique variances: 11 within parameters against 10 covariance
    # entries, so one direction is exactly flat; the between unique variance of trait 2 is 0.
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 2)
    base = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, :unit)
    @test base.hessian_pd
    keep = [1, 3, 4]
    @test all(isfinite, base.se[keep]) && all(>(0.01), base.se[keep])
    # Trait 2 sits on the boundary: its standardised loading is not given a (tiny) standard
    # error, and it is not pinned.
    @test isnan(base.se[2]) && isnan(base.prob[2])
    # The same when the optimiser has driven that variance all the way down: the gradient
    # of the standardised loading is then zero to rounding, and it is still not a number.
    deep = GLLVModels.TwoLevelFit(fit.Λ_B, [i == 2 ? 1e-300 : fit.σ²_B[i] for i in 1:4],
                                  fit.Λ_W, fit.σ²_W, fit.Σ_B, fit.Σ_W, fit.nindiv,
                                  fit.loglik, fit.converged, fit.iterations)
    @test fit.σ²_B[2] < 1e-8
    wd = GLLVModels._slc_twolevel_wald(deep, Y, ind, 0.30, :unit)
    @test wd.hessian_pd
    @test isnan(wd.se[2]) && isnan(wd.prob[2])
    @test isapprox(wd.se[keep], base.se[keep]; rtol = 1e-6)
    # The within loadings are not identified: no standard error at all.
    within = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, :unit_obs)
    @test within.hessian_pd
    @test all(isnan, within.se) && all(isnan, within.prob)
    sug = suggest_lambda_constraint(fit; level = :unit_obs, convention = :wald_retention,
                                    y = Y, individual = ind)
    @test sug.n_pins == 0 && all(isnan, sug.constraint)
    # A relative 1e-12 change of the data changes the last rounding of the fit, not the answer.
    for k in 1:6
        Yk = Y .* (1 .+ 1e-12 .* randn(StableRNG(k), size(Y)))
        fk = fit_twolevel_gaussian(Yk, ind; K_B = 1, K_W = 2)
        wk = GLLVModels._slc_twolevel_wald(fk, Yk, ind, 0.30, :unit)
        @test wk.hessian_pd
        @test isnan.(wk.se) == isnan.(base.se)
        @test isapprox(wk.se[keep], base.se[keep]; rtol = 1e-4)
        wo = GLLVModels._slc_twolevel_wald(fk, Yk, ind, 0.30, :unit_obs)
        @test wo.hessian_pd && all(isnan, wo.se)
    end
end

@testset "two-level Wald: a fit with every direction determined is the plain inverse" begin
    rng = StableRNG(1675)
    p, L, r = 5, 60, 4
    ind = repeat(1:L, inner = r)
    lb = [0.8, 0.6, -0.5, 0.7, 0.4]; lw = [0.5, -0.4, 0.3, 0.4, -0.6]
    B = lb * randn(rng, 1, L) .+ 0.5 .* randn(rng, p, L)
    Y = B[:, ind] .+ lw * randn(rng, 1, L * r) .+ 0.6 .* randn(rng, p, L * r)
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    @test fit.converged
    θ̂ = GLLVModels._slc_twolevel_theta(fit)
    yf, idx = GLLVModels._slc_twolevel_prepared(fit, Y, ind)
    H = ForwardDiff.hessian(θ -> GLLVModels._slc_twolevel_nll(θ, yf, idx, p, 1, 1), θ̂)
    Σθ = Matrix(inv(Symmetric((H .+ H') ./ 2)))
    for level in (:unit, :unit_obs)
        w = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, level)
        @test w.hessian_pd
        J = ForwardDiff.jacobian(
            θ -> vec(GLLVModels._slc_twolevel_rho(θ, p, 1, 1, ones(1, 1), level)), θ̂)
        @test all(isfinite, w.se)
        @test isapprox(vec(w.se), sqrt.(max.(diag(J * Σθ * J'), 0.0)); rtol = 1e-12)
    end
end

@testset "two-level Wald: a saddle is still reported as not a maximum" begin
    # The same fit with the between loadings set to 0 is a stationary point (the gradient in
    # Λ_B vanishes there by symmetry) where adding the factor raises the likelihood.
    rng = StableRNG(1675)
    p, L, r = 5, 60, 4
    ind = repeat(1:L, inner = r)
    lb = [0.8, 0.6, -0.5, 0.7, 0.4]; lw = [0.5, -0.4, 0.3, 0.4, -0.6]
    B = lb * randn(rng, 1, L) .+ 0.5 .* randn(rng, p, L)
    Y = B[:, ind] .+ lw * randn(rng, 1, L * r) .+ 0.6 .* randn(rng, p, L * r)
    M = zeros(p, 1)                                   # every between loading pinned at 0
    f0 = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, lambda_constraint = M)
    saddle = GLLVModels.TwoLevelFit(f0.Λ_B, f0.σ²_B, f0.Λ_W, f0.σ²_W, f0.Σ_B, f0.Σ_W,
                                    f0.nindiv, f0.loglik, f0.converged, f0.iterations)
    w = GLLVModels._slc_twolevel_wald(saddle, Y, ind, 0.30, :unit)
    @test !w.hessian_pd
    @test all(isnan, w.se) && all(isnan, w.prob)
end

# Random loadings with common unique standard deviations `bu` (between) and `wu` (within).
function _rw_random_design(seed; p, K_B, K_W, L, r, bu, wu)
    rng = StableRNG(seed)
    LB = randn(rng, p, K_B) .* 0.7; LW = randn(rng, p, K_W) .* 0.6
    ind = repeat(1:L, inner = r); Y = zeros(p, L * r); c = 0
    for g in 1:L
        zb = LB * randn(rng, K_B) .+ bu .* randn(rng, p)
        for _ in 1:r
            c += 1; Y[:, c] = zb .+ LW * randn(rng, K_W) .+ wu .* randn(rng, p)
        end
    end
    return Y, ind
end

@testset "two-level Wald: a fit at the end of a flat curve gets no standard error" begin
    # p = 2 and K = 1 with unique variances: each tier has 4 parameters for 3 covariance
    # entries, so its loadings lie on an exactly flat curve. On these data the fit stops
    # where the curve ends, at a within unique variance of zero. Given that variance the
    # other loading looks determined, and it used to get a standard error of 0.06 to 0.10
    # while it runs over 0.3 to 0.6 along the curve at the same likelihood.
    for seed in (556, 565, 591)
        Y, ind = _rw_random_design(seed; p = 2, K_B = 1, K_W = 1, L = 40, r = 3, bu = 0.3, wu = 0.4)
        fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
        @test fit.converged
        @test minimum(fit.σ²_W) < 1e-8
        for level in (:unit, :unit_obs)
            w = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, level)
            @test w.hessian_pd
            @test all(isnan, w.se) && all(isnan, w.prob)
            sug = suggest_lambda_constraint(fit; level = level, convention = :wald_retention,
                                            y = Y, individual = ind)
            @test sug.n_pins == 0 && all(isnan, sug.constraint)
        end
        # the curve itself: the same within covariance, hence the same likelihood, with the
        # other standardised loading somewhere else
        v1, v2, c = fit.Σ_W[1, 1], fit.Σ_W[2, 2], fit.Σ_W[1, 2]
        t0 = argmin(fit.σ²_W); o = 3 - t0
        vt, vo = (v1, v2)[t0], (v1, v2)[o]
        u = 0.5 * (vt - c^2 / vo)                    # a unique variance half way along
        lt = sign(fit.Λ_W[t0, 1]) * sqrt(vt - u); lo = c / lt
        ΛW = zeros(2, 1); ΛW[t0, 1] = lt; ΛW[o, 1] = lo
        ψ = zeros(2); ψ[t0] = u; ψ[o] = vo - lo^2
        @test ψ[o] > 0
        Yc = Y .- sum(Y; dims = 2) ./ size(Y, 2)
        @test isapprox(twolevel_marginal_loglik(Yc, ind, fit.Λ_B, fit.σ²_B, ΛW, ψ), fit.loglik;
                       atol = 1e-6)
        @test abs(lo / sqrt(vo) - fit.Λ_W[o, 1] / sqrt(vo)) > 0.05
    end
    # The shape of the R fixture (p = 4, K_B = 1, K_W = 2: 11 within parameters for 10
    # covariance entries). On these data the fit stops at a within unique variance near
    # zero or inside the curve depending on a relative 1e-12 change of the data; the
    # within loadings are not identified either way.
    Y, ind = _rw_random_design(1697; p = 4, K_B = 1, K_W = 2, L = 60, r = 4, bu = 0.3, wu = 0.4)
    for k in 0:6
        Yk = k == 0 ? Y : Y .* (1 .+ 1e-12 .* randn(StableRNG(7000 + k), size(Y)))
        fit = fit_twolevel_gaussian(Yk, ind; K_B = 1, K_W = 2)
        @test fit.converged
        w = GLLVModels._slc_twolevel_wald(fit, Yk, ind, 0.30, :unit_obs)
        @test w.hessian_pd
        @test all(isnan, w.se) && all(isnan, w.prob)
        sug = suggest_lambda_constraint(fit; level = :unit_obs, convention = :wald_retention,
                                        y = Yk, individual = ind)
        @test sug.n_pins == 0 && all(isnan, sug.constraint)
    end
end

@testset "two-level Wald: a fit that did not converge gets no standard errors" begin
    rng = StableRNG(1675)
    p, L, r = 5, 60, 4
    ind = repeat(1:L, inner = r)
    lb = [0.8, 0.6, -0.5, 0.7, 0.4]; lw = [0.5, -0.4, 0.3, 0.4, -0.6]
    B = lb * randn(rng, 1, L) .+ 0.5 .* randn(rng, p, L)
    Y = B[:, ind] .+ lw * randn(rng, 1, L * r) .+ 0.6 .* randn(rng, p, L * r)
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    @test fit.converged
    # the same parameters, reported as not converged
    nc = GLLVModels.TwoLevelFit(fit.Λ_B, fit.σ²_B, fit.Λ_W, fit.σ²_W, fit.Σ_B, fit.Σ_W,
                                fit.nindiv, fit.loglik, false, fit.iterations)
    # and a fit that really stopped early
    early = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, iterations = 3)
    @test !early.converged
    for f in (nc, early), level in (:unit, :unit_obs)
        w = GLLVModels._slc_twolevel_wald(f, Y, ind, 0.30, level)
        @test all(isnan, w.se) && all(isnan, w.prob)
        sug = suggest_lambda_constraint(f; level = level, convention = :wald_retention,
                                        y = Y, individual = ind)
        @test sug.n_pins == 0 && all(isnan, sug.constraint)
        f === nc && @test sug.note == GLLVModels._SLC_WALD_NOT_CONVERGED_NOTE
    end
    @test GLLVModels._slc_twolevel_wald(nc, Y, ind, 0.30, :unit).hessian_pd
    # the converged fit keeps its numbers
    @test all(isfinite, GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, :unit).se)
end

@testset "two-level Wald: a weakly held variance at zero hides no uncertainty" begin
    # p = 4, K_B = 1: the between tier is identified, and on both data sets a between
    # unique variance is at zero. Base data and three copies changed by a relative 1e-12.
    refits(Y) = [k == 0 ? Y : Y .* (1 .+ 1e-12 .* randn(StableRNG(7000 + k), size(Y)))
                 for k in 0:3]
    # (a) The likelihood falls slowly as the variance of trait 2 is raised (slope 0.08
    #     per unit of σ² / d²), and the loading of trait 4 moves with it: its standard
    #     error with that variance held at zero (0.117) is too small, so it gets NaN.
    #     Trait 1, which the variance hardly touches, keeps its number.
    Y, ind = _rw_random_design(1312; p = 4, K_B = 1, K_W = 2, L = 60, r = 4, bu = 0.3, wu = 0.4)
    for Yk in refits(Y)
        fit = fit_twolevel_gaussian(Yk, ind; K_B = 1, K_W = 2)
        @test fit.converged
        @test fit.σ²_B[2] < 1e-6 && fit.σ²_B[3] < 1e-6
        w = GLLVModels._slc_twolevel_wald(fit, Yk, ind, 0.30, :unit)
        @test w.hessian_pd
        @test isnan.(vec(w.se)) == [false, true, true, true]
        @test isnan(w.prob[4])
        @test w.notes == [GLLVModels._SLC_WALD_HIDDEN_NOTE]
        @test isapprox(w.se[1], 0.1787; atol = 1e-3)
    end
    # (b) A firmly held boundary (slope 8.8): the other three loadings keep their numbers.
    Y, ind = _rw_random_design(1697; p = 4, K_B = 1, K_W = 2, L = 60, r = 4, bu = 0.3, wu = 0.4)
    for Yk in refits(Y)
        fit = fit_twolevel_gaussian(Yk, ind; K_B = 1, K_W = 2)
        @test fit.converged
        @test fit.σ²_B[2] < 1e-6
        w = GLLVModels._slc_twolevel_wald(fit, Yk, ind, 0.30, :unit)
        @test w.hessian_pd
        @test isnan.(vec(w.se)) == [false, true, false, false]
        @test isapprox(vec(w.se)[[1, 3, 4]], [0.04973, 0.05674, 0.02848]; atol = 1e-4)
    end
end

@testset "two-level Wald: the limits are fixed, and a fit off its optimum gets a note" begin
    # The cut, the accepted error and the likelihood difference that counts as none are
    # constants of this package, not functions of the leftover gradient (which is
    # rounding).
    @test GLLVModels._SLC_CURVATURE_CUT == 1e-3
    @test GLLVModels._SLC_CURVATURE_REL * GLLVModels._SLC_CURVATURE_CUT == 1e-4
    @test GLLVModels._SLC_LEAK_TOL == 1e-6
    @test GLLVModels._SLC_ZERO_DROP == 5e-4
    rng = StableRNG(1675)
    p, L, r = 5, 60, 4
    ind = repeat(1:L, inner = r)
    lb = [0.8, 0.6, -0.5, 0.7, 0.4]; lw = [0.5, -0.4, 0.3, 0.4, -0.6]
    B = lb * randn(rng, 1, L) .+ 0.5 .* randn(rng, p, L)
    Y = B[:, ind] .+ lw * randn(rng, 1, L * r) .+ 0.6 .* randn(rng, p, L * r)
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    @test fit.converged
    Yc = Y .- sum(Y; dims = 2) ./ size(Y, 2)
    moved(f) = (ΛB = fit.Λ_B .* f;
        GLLVModels.TwoLevelFit(ΛB, fit.σ²_B, fit.Λ_W, fit.σ²_W, fit.Σ_B, fit.Σ_W, fit.nindiv,
            twolevel_marginal_loglik(Yc, ind, ΛB, fit.σ²_B, fit.Λ_W, fit.σ²_W), true,
            fit.iterations))
    # The same fit with the between loadings 0.1 percent larger, reported as converged. Its
    # log-likelihood is 4.5e-5 below the optimum's, which is next to it: the standard
    # errors are those of the stationary point, and ρ is that of the fit as passed.
    near = moved(1.001)
    @test 0 < fit.loglik - near.loglik < GLLVModels._SLC_ZERO_DROP / 5
    # The same with the loadings 5 percent larger: 0.1 below the optimum, so no entry gets
    # a number and the note says why.
    far = moved(1.05)
    @test fit.loglik - far.loglik > 100 * GLLVModels._SLC_ZERO_DROP
    for level in (:unit, :unit_obs)
        good = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, level)
        @test isempty(good.notes) && all(isfinite, good.se)
        w = GLLVModels._slc_twolevel_wald(near, Y, ind, 0.30, level)
        @test w.hessian_pd && isempty(w.notes)
        @test isapprox(w.se, good.se; rtol = 1e-6)
        θn = GLLVModels._slc_twolevel_theta(near)
        @test w.rho == GLLVModels._slc_twolevel_rho(θn, p, 1, 1, ones(1, 1), level)
        w = GLLVModels._slc_twolevel_wald(far, Y, ind, 0.30, level)
        @test w.hessian_pd
        @test all(isnan, w.se) && all(isnan, w.prob)
        @test GLLVModels._SLC_WALD_NOT_STATIONARY_NOTE in w.notes
        sug = suggest_lambda_constraint(far; level = level, convention = :wald_retention,
                                        y = Y, individual = ind)
        @test sug.n_pins == 0 && all(isnan, sug.constraint)
        @test occursin(GLLVModels._SLC_WALD_NOT_STATIONARY_NOTE, sug.note)
    end
end

@testset "two-level Wald: two factors and a variance at zero give NaN for that level" begin
    # p = 6, two factors at each level. The fit has a between unique variance at zero and
    # no within one. Standard errors of the between level computed with that variance held
    # at zero were measured to be several times too small in such fits, so the whole
    # between level is NaN with a note; the within level keeps its numbers. Base data and
    # three copies changed by a relative 1e-12.
    rng = StableRNG(77003)
    p, L, r = 6, 50, 3
    ind = repeat(1:L, inner = r)
    ΛB = 0.5 .* randn(rng, p, 2); ΛW = 0.5 .* randn(rng, p, 2)
    B = ΛB * randn(rng, 2, L) .+ sqrt(0.05) .* randn(rng, p, L)
    Y = B[:, ind] .+ ΛW * randn(rng, 2, L * r) .+ sqrt(0.3) .* randn(rng, p, L * r)
    base_se = nothing; base_pins = nothing
    for k in 0:3
        Yk = k == 0 ? Y : Y .* (1 .+ 1e-12 .* randn(StableRNG(7000 + k), size(Y)))
        fit = fit_twolevel_gaussian(Yk, ind; K_B = 2, K_W = 2)
        @test fit.converged
        tot = diag(fit.Σ_B) .+ diag(fit.Σ_W)
        @test minimum(fit.σ²_B ./ tot) < 1e-6
        @test minimum(fit.σ²_W ./ tot) > 1e-3
        wb = GLLVModels._slc_twolevel_wald(fit, Yk, ind, 0.30, :unit)
        @test wb.hessian_pd
        @test all(isnan, wb.se) && all(isnan, wb.prob)
        @test wb.notes == [GLLVModels._SLC_WALD_BOUNDARY_NOTE]
        sb = suggest_lambda_constraint(fit; level = :unit, convention = :wald_retention,
                                       y = Yk, individual = ind)
        @test sb.n_pins == 0 && all(isnan, sb.constraint)
        @test occursin(GLLVModels._SLC_WALD_BOUNDARY_NOTE, sb.note)
        ww = GLLVModels._slc_twolevel_wald(fit, Yk, ind, 0.30, :unit_obs)
        @test ww.hessian_pd
        @test all(isfinite, ww.se) && all(>(0.01), ww.se)
        @test isempty(ww.notes)
        sw = suggest_lambda_constraint(fit; level = :unit_obs, convention = :wald_retention,
                                       y = Yk, individual = ind)
        @test !occursin(GLLVModels._SLC_WALD_BOUNDARY_NOTE, sw.note)
        if k == 0
            base_se = copy(ww.se); base_pins = sw.n_pins
        else
            @test isapprox(ww.se, base_se; rtol = 1e-4)
            @test sw.n_pins == base_pins
        end
    end
end

@testset "two-level Wald: a fit made with center = false is judged on its own likelihood" begin
    rng = StableRNG(1675)
    p, L, r = 5, 60, 4
    ind = repeat(1:L, inner = r)
    lb = [0.8, 0.6, -0.5, 0.7, 0.4]; lw = [0.5, -0.4, 0.3, 0.4, -0.6]
    B = lb * randn(rng, 1, L) .+ 0.5 .* randn(rng, p, L)
    Y = B[:, ind] .+ lw * randn(rng, 1, L * r) .+ 0.6 .* randn(rng, p, L * r) .+ 0.3
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, center = false)
    @test fit.converged
    θ̂ = GLLVModels._slc_twolevel_theta(fit)
    idx = [findall(==(g), ind) for g in 1:L]
    nll0 = θ -> -GLLVModels._twolevel_loglik(Y, idx, GLLVModels._twolevel_unpack(θ, p, 1, 1)...;
                                             profile_mean = false)
    @test isapprox(-nll0(θ̂), fit.loglik; atol = 1e-8)
    H = ForwardDiff.hessian(nll0, θ̂)
    Σθ = Matrix(inv(Symmetric((H .+ H') ./ 2)))
    for level in (:unit, :unit_obs)
        w = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, level)
        @test w.hessian_pd
        @test w.notes == [GLLVModels._SLC_WALD_UNCENTRED_NOTE]
        @test all(isfinite, w.se)
        J = ForwardDiff.jacobian(
            θ -> vec(GLLVModels._slc_twolevel_rho(θ, p, 1, 1, ones(1, 1), level)), θ̂)
        @test isapprox(vec(w.se), sqrt.(max.(diag(J * Σθ * J'), 0.0)); rtol = 1e-10)
        sug = suggest_lambda_constraint(fit; level = level, convention = :wald_retention,
                                        y = Y, individual = ind)
        @test occursin(GLLVModels._SLC_WALD_UNCENTRED_NOTE, sug.note)
    end
    # the default fit of the same data is judged on the profiled-mean likelihood, no note
    fc = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    @test isempty(GLLVModels._slc_twolevel_wald(fc, Y, ind, 0.30, :unit).notes)
end

@testset "two-level Wald: a variance at zero is found by the likelihood, not by its value" begin
    # The fit of seed 1697 above has the between unique variance of trait 2 at zero. Where
    # exactly the optimiser left it is rounding: with that variance at any share of the
    # trait's variance from 1e-300 to 1e-6 the likelihood is the same to rounding, and so
    # are the pattern and the standard errors.
    Y, ind = _rw_random_design(1697; p = 4, K_B = 1, K_W = 2, L = 60, r = 4, bu = 0.3, wu = 0.4)
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 2)
    @test fit.converged
    tot = fit.Σ_B[2, 2] + fit.Σ_W[2, 2]
    @test fit.σ²_B[2] < 1e-6 * tot
    base = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, :unit)
    @test isnan.(vec(base.se)) == [false, true, false, false]
    for share in (1e-300, 1e-14, 1e-10, 1e-8, 1e-6)
        v = copy(fit.σ²_B); v[2] = share * tot
        f2 = GLLVModels.TwoLevelFit(fit.Λ_B, v, fit.Λ_W, fit.σ²_W, fit.Σ_B, fit.Σ_W, fit.nindiv,
                                    fit.loglik, true, fit.iterations)
        w = GLLVModels._slc_twolevel_wald(f2, Y, ind, 0.30, :unit)
        @test w.hessian_pd && isempty(w.notes)
        @test isnan.(vec(w.se)) == [false, true, false, false]
        @test isapprox(vec(w.se)[[1, 3, 4]], vec(base.se)[[1, 3, 4]]; rtol = 1e-5)
    end
    # The value does not decide: with the between variance of trait 2 at a share of 1e-3,
    # far above rounding, removing it still costs nothing, so it counts as at zero.
    Y2, ind2 = _rw_random_design(1312; p = 4, K_B = 1, K_W = 2, L = 60, r = 4, bu = 0.3, wu = 0.4)
    f = fit_twolevel_gaussian(Y2, ind2; K_B = 1, K_W = 2)
    v = copy(f.σ²_B); v[2] = 1e-3 * (f.Σ_B[2, 2] + f.Σ_W[2, 2])
    f2 = GLLVModels.TwoLevelFit(f.Λ_B, v, f.Λ_W, f.σ²_W, f.Σ_B, f.Σ_W, f.nindiv, f.loglik, true,
                                f.iterations)
    idx = [findall(==(g), ind2) for g in 1:60]
    yf = Y2 .- sum(Y2; dims = 2) ./ size(Y2, 2)
    real_like(ΛB, vB, ΛW, vW) = GLLVModels._twolevel_loglik(yf, idx, ΛB, vB, ΛW, vW)
    θ = GLLVModels._slc_twolevel_theta(f2)
    j2 = GLLVModels.rr_theta_len(4, 1) + 2            # packed position of that variance
    none = (falses(4), falses(4))
    zero_at(like, θ, moves = none) = GLLVModels._slc_twolevel_zero_variances(like, θ, moves, 4, 1, 2)
    @test j2 in zero_at(real_like, θ)[2]
    # And a variance of 1e-9 whose removal has a known cost counts as at zero on one side
    # of the limit of 5e-4 only; one that cannot be removed at all is needed.
    θ = vcat(GLLVModels.pack_lambda(f.Λ_B), log.([1.0, 1e-9, 1.0, 1.0]), GLLVModels.pack_lambda(f.Λ_W), zeros(4))
    costs(c) = (ΛB, vB, ΛW, vW) -> -(vB[2] == 0 ? c : 0.0) - count(==(0), vB[[1, 3, 4]]) - count(==(0), vW)
    @test zero_at(costs(4e-4), θ) == ([j2], [j2])
    @test zero_at(costs(6e-4), θ) == (Int[], Int[])
    @test zero_at((a, vB, b, c) -> vB[2] == 0 ? error("singular") : -count(==(0), vB) - count(==(0), c), θ) ==
          (Int[], Int[])
    # one that moves along a flat direction is held, but not counted as at zero
    @test zero_at(costs(4e-4), θ, ([false, true, false, false], falses(4))) == ([j2], Int[])
end

@testset "two-level Wald: a flat direction on a level with two factors gives NaN for that level" begin
    # The second within factor is pinned to load on traits 4 and 5 only. Two loadings and
    # two unique variances then describe three covariance entries: the within tier has an
    # exactly flat curve, along which the fit can sit anywhere. The varimax rotation of the
    # level is computed from the loadings as fitted, so every rotated loading of the level
    # depends on that position: the whole level is NaN with a note, at every point of the
    # curve, its end (a unique variance at zero) included. The between level does not
    # change.
    rng = StableRNG(4101)
    p, L, r = 5, 60, 4
    ind = repeat(1:L, inner = r)
    ΛB = [0.8, 0.6, -0.5, 0.7, 0.4]
    ΛW = [0.5 0.0; -0.4 0.0; 0.3 0.0; 0.4 0.6; -0.6 0.5]
    B = ΛB * randn(rng, 1, L) .+ 0.5 .* randn(rng, p, L)
    Y = B[:, ind] .+ ΛW * randn(rng, 2, L * r) .+ 0.6 .* randn(rng, p, L * r)
    MW = fill(NaN, p, 2); MW[1:3, 2] .= 0.0
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 2, lambda_constraint_W = MW)
    @test fit.converged
    Yc = Y .- sum(Y; dims = 2) ./ size(Y, 2)
    a, b = fit.Λ_W[4, 2], fit.Λ_W[5, 2]
    s2_end = 1 + fit.σ²_W[4] / a^2        # the curve ends where σ²_W[4] reaches zero
    base_se = nothing
    for share in (0.0, 0.5, 1 - 1e-6, 1 - 1e-10, 1 - 1e-13)
        s2 = 1 + share * (s2_end - 1)
        ΛWn = copy(fit.Λ_W); ΛWn[4, 2] = a * sqrt(s2); ΛWn[5, 2] = b / sqrt(s2)
        ψ = copy(fit.σ²_W); ψ[4] += a^2 * (1 - s2); ψ[5] += b^2 * (1 - 1 / s2)
        ll = twolevel_marginal_loglik(Yc, ind, fit.Λ_B, fit.σ²_B, ΛWn, ψ)
        @test isapprox(ll, fit.loglik; atol = 1e-9)
        f2 = GLLVModels.TwoLevelFit(fit.Λ_B, fit.σ²_B, ΛWn, ψ, fit.Σ_B, fit.Σ_W, fit.nindiv,
                                    ll, true, fit.iterations, nothing, MW)
        ww = GLLVModels._slc_twolevel_wald(f2, Y, ind, 0.30, :unit_obs)
        @test ww.hessian_pd
        @test all(isnan, ww.se) && all(isnan, ww.prob)
        @test ww.notes == [GLLVModels._SLC_WALD_FLAT_NOTE]
        sw = suggest_lambda_constraint(f2; level = :unit_obs, convention = :wald_retention,
                                       y = Y, individual = ind)
        @test occursin(GLLVModels._SLC_WALD_FLAT_NOTE, sw.note)
        wb = GLLVModels._slc_twolevel_wald(f2, Y, ind, 0.30, :unit)
        @test wb.hessian_pd && isempty(wb.notes) && all(isfinite, wb.se)
        base_se === nothing ? (base_se = copy(wb.se)) : (@test isapprox(wb.se, base_se; rtol = 1e-6))
    end
end

@testset "two-level Wald: pins that leave a factor two free loadings, refitted" begin
    # p = 6, two factors at each level, the second within factor pinned to load on traits
    # 5 and 6 only, base data and three copies changed by a relative 1e-12. The optimiser
    # stops at a different point of the flat curve of the within tier each time; the within
    # level is NaN with the note every time (an earlier version gave it eight standard
    # errors in one of the four fits). The between level has a unique variance at zero.
    rng = StableRNG(77009)
    p, L, r = 6, 50, 3
    ind = repeat(1:L, inner = r)
    ΛB = 0.5 .* randn(rng, p, 2); ΛW = 0.5 .* randn(rng, p, 2)
    B = ΛB * randn(rng, 2, L) .+ sqrt(0.05) .* randn(rng, p, L)
    Y = B[:, ind] .+ ΛW * randn(rng, 2, L * r) .+ sqrt(0.3) .* randn(rng, p, L * r)
    MW = fill(NaN, p, 2); MW[1:4, 2] .= 0.0
    MB = fill(NaN, p, 2); MB[1, 2] = 0.0; MB[5:6, 2] .= 0.0
    for k in 0:3
        Yk = k == 0 ? Y : Y .* (1 .+ 1e-12 .* randn(StableRNG(990090 + k), size(Y)))
        fit = fit_twolevel_gaussian(Yk, ind; K_B = 2, K_W = 2, lambda_constraint = MB,
                                    lambda_constraint_W = MW)
        @test fit.converged
        tot = diag(fit.Σ_B) .+ diag(fit.Σ_W)
        @test minimum(fit.σ²_W ./ tot) > 1e-3       # no within variance is near zero
        ww = GLLVModels._slc_twolevel_wald(fit, Yk, ind, 0.30, :unit_obs)
        @test ww.hessian_pd
        @test all(isnan, ww.se) && all(isnan, ww.prob)
        @test ww.notes == [GLLVModels._SLC_WALD_FLAT_NOTE]
        wb = GLLVModels._slc_twolevel_wald(fit, Yk, ind, 0.30, :unit)
        @test wb.hessian_pd
        @test all(isnan, wb.se)
        @test wb.notes == [GLLVModels._SLC_WALD_BOUNDARY_NOTE]
        for level in (:unit, :unit_obs)
            sug = suggest_lambda_constraint(fit; level = level, convention = :wald_retention,
                                            y = Yk, individual = ind)
            @test sug.n_pins == 0
        end
    end
end

@testset "two-level Wald: a weakly determined direction gives NaN and the note" begin
    # p = 5, one factor at each level, 1 to 5 observations per unit. At the stationary
    # point one curvature is 6.9e-4 in unit-free coordinates: below the cut of 1e-3 and
    # far above rounding, a direction the data hold too weakly for a Wald standard error.
    # Every standardised loading of both levels has a part along it, so none gets a
    # number, and the note says why. Base data and three copies changed by a relative
    # 1e-12. The optimiser creeps along such a direction and can need more than the
    # default 1000 iterations before it stops, so the limit is raised here.
    rng = StableRNG(77001)
    p, L = 5, 25
    reps = [rand(rng, 1:5) for _ in 1:L]
    ind = vcat([fill(i, reps[i]) for i in 1:L]...)
    n = length(ind)
    ΛB = 0.6 .* randn(rng, p, 1); ΛW = 0.7 .* randn(rng, p, 1)
    B = ΛB * randn(rng, 1, L) .+ sqrt(0.03) .* randn(rng, p, L)
    Y = B[:, ind] .+ ΛW * randn(rng, 1, n) .+
        sqrt.([0.0, 0.02, 0.3, 0.3, 0.3]) .* randn(rng, p, n)
    for k in 0:3
        Yk = k == 0 ? Y : Y .* (1 .+ 1e-12 .* randn(StableRNG(990010 + k), size(Y)))
        fit = fit_twolevel_gaussian(Yk, ind; K_B = 1, K_W = 1, iterations = 20_000)
        @test fit.converged
        for level in (:unit, :unit_obs)
            w = GLLVModels._slc_twolevel_wald(fit, Yk, ind, 0.30, level)
            @test w.hessian_pd
            @test all(isnan, w.se) && all(isnan, w.prob)
            @test w.notes == [GLLVModels._SLC_WALD_WEAK_NOTE]
            sug = suggest_lambda_constraint(fit; level = level, convention = :wald_retention,
                                            y = Yk, individual = ind)
            @test sug.n_pins == 0 && all(isnan, sug.constraint)
            @test occursin(GLLVModels._SLC_WALD_WEAK_NOTE, sug.note)
        end
    end
end

@testset "two-level Wald: a rule that removes numbers is named in the note" begin
    loadings(rng, p, K) = 0.7 .* (0.5 .+ rand(rng, p, K)) .* rand(rng, (-1.0, 1.0), p, K)
    function data(rng, ind, ΛB, uB, ΛW, uW)
        p, L, n = size(ΛB, 1), maximum(ind), length(ind)
        B = ΛB * randn(rng, size(ΛB, 2), L) .+ sqrt(uB) .* randn(rng, p, L)
        return B[:, ind] .+ ΛW * randn(rng, size(ΛW, 2), n) .+ sqrt(uW) .* randn(rng, p, n)
    end
    note(fit, Y, ind, level) = suggest_lambda_constraint(fit; level = level,
        convention = :wald_retention, y = Y, individual = ind).note
    # (a) A one-factor level whose pins leave two free loadings: one covariance for two
    #     loadings, so those two entries have no standard error; the pinned ones have 0.
    rng = StableRNG(31001); ind = repeat(1:80, inner = 3)
    ΛW = loadings(rng, 5, 1); ΛW[3:5] .= 0
    Y = data(rng, ind, loadings(rng, 5, 1), 0.4, ΛW, 0.5)
    M = fill(NaN, 5, 1); M[3:5, 1] .= 0
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, lambda_constraint_W = M)
    @test fit.converged
    w = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, :unit_obs)
    @test isnan.(vec(w.se)) == [true, true, false, false, false]
    @test w.notes == [GLLVModels._SLC_WALD_FLAT_ENTRY_NOTE]
    @test occursin(GLLVModels._SLC_WALD_FLAT_ENTRY_NOTE, note(fit, Y, ind, :unit_obs))
    # (b) 2 + 2 factors, 40 individuals x 2: a between unique variance at zero also
    #     removes numbers at the within level, and the within note says so.
    rng = StableRNG(170004); ind = repeat(1:40, inner = 2)
    simple(Λ) = (Λ[1:3, 2] .*= 0.1; Λ[4:6, 1] .*= 0.1; Λ)
    ΛB = simple(loadings(rng, 6, 2)); ΛW = simple(loadings(rng, 6, 2))
    Y = data(rng, ind, ΛB, 0.3, ΛW, 0.4)
    fit = fit_twolevel_gaussian(Y, ind; K_B = 2, K_W = 2)
    @test fit.converged
    w = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, :unit_obs)
    @test w.hessian_pd && any(isnan, w.se)
    @test w.notes == [GLLVModels._SLC_WALD_HIDDEN_NOTE]
    @test occursin(GLLVModels._SLC_WALD_HIDDEN_NOTE, note(fit, Y, ind, :unit_obs))
end
