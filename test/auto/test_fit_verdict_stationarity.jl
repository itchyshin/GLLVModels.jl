using GLLVModels, Test, LinearAlgebra, Random, StableRNGs
using Distributions: Gamma, NegativeBinomial, Poisson, TDist
import Optim

# refs #505. One shared rule for `converged`; the maths is in
# docs/dev-log/decisions/convergence-verdict-stationarity.md.
#
# `Optim.converged` is also true when a line search could not move, and `_fit_verdict(res)`
# passes that on. `_fit_verdict(res, objective)` asks one more question at such a stop: can
# the objective still be lowered near the stopping point by more than
# `max(eta, min(kappa * rounding error, 1e-2))`? The decrease that is there does not depend
# on the units of the parameters or of the data, which a gradient does. Finding it can: the
# probes start from a step in the units of the parameter.
#
# The unit cases have a known optimum, so the truth never comes from the code under test,
# and they draw no random numbers. The fitter cases at the end are relations over several
# seeds, never one seed's outcome. Their data come from StableRNGs, so they are the same on
# every Julia version. The seeds were chosen (among 12 to 1200 data sets per fitter)
# so that without the rule the fit stops short and is called converged, on Julia 1.10 and on
# 1.13. Where a search stops can still depend on the platform, so the tests do not ask that
# it does.

# Tolerance of the fitter relations: the `eta` of the rule. It is written out so that those
# tests also run, and fail, on a build without the rule.
const _FVS_TOL = 1e-3

const _FVS_A = [1e10, 1.0, 1e-2]          # curvatures: a stiff, a plain and a flat direction
const _FVS_M = [0.3, -2.0, 5.0]           # the optimum
_fvs_quad(x) = 3000.0 + 0.5 * sum(_FVS_A .* (x .- _FVS_M) .^ 2)
# The point from which a move along coordinate `i` can lower the objective by `D`.
_fvs_at(i, D) = (x = copy(_FVS_M); x[i] += sqrt(2 * D / _FVS_A[i]); x)
_fvs_plain(x) = 10.0 + 0.5 * sum(abs2, x .- [1.0, -2.0, 0.5])

# The parts of an Optim result that the verdict reads, with every field set by hand.
struct _FVSResult
    x::Vector{Float64}
    f::Float64
    converged::Bool
    g_converged::Bool
end
Optim.minimizer(r::_FVSResult) = r.x
Optim.minimum(r::_FVSResult) = r.f
Optim.converged(r::_FVSResult) = r.converged
Optim.g_converged(r::_FVSResult) = r.g_converged
Optim.iterations(r::_FVSResult) = 7

@testset "stationarity: a real optimum keeps its flag, whatever the gradient" begin
    for (i, D) in ((1, 1e-13), (1, 1e-6), (2, 1e-6), (3, 1e-6))
        st = GLLVModels._fit_stationarity(_fvs_quad, _fvs_at(i, D))
        @test st.stationary
        @test st.decrease <= D * (1 + 1e-6) + 1e-9      # it never finds more than is there
        @test st.threshold == GLLVModels._STATIONARITY_ETA
    end
    # In the stiff direction the gradient at these optima is far above any fixed bound:
    # 0.045 at the rounding floor and 141 at 0.0014 standard errors from the optimum.
    @test _FVS_A[1] * (_fvs_at(1, 1e-13)[1] - _FVS_M[1]) > 0.04
    @test _FVS_A[1] * (_fvs_at(1, 1e-6)[1] - _FVS_M[1]) > 100
end

@testset "stationarity: a search that stopped short is caught" begin
    for i in 1:3
        x = _fvs_at(i, 1e-2)
        st = GLLVModels._fit_stationarity(_fvs_quad, x)
        @test !st.stationary
        @test st.decrease > st.threshold
        @test _fvs_quad(st.x_better) < _fvs_quad(x) - st.threshold    # a better point in hand
        full = GLLVModels._fit_stationarity(_fvs_quad, x; full = true)
        @test !full.stationary
        @test 5e-3 < full.decrease <= 1e-2 * (1 + 1e-6) + 1e-9
    end
    # In the flat direction the gradient at that point is 0.014: a bound of 0.02 passes it.
    @test _FVS_A[3] * (_fvs_at(3, 1e-2)[3] - _FVS_M[3]) < 0.02
end

@testset "stationarity: the verdict does not depend on units" begin
    S = [1e-6, 1.0, 1e4]                        # the same parameters in other units
    rescaled(z) = 1e5 + _fvs_quad(S .* z)       # and another additive constant
    for (i, D, verdict) in ((1, 1e-2, false), (3, 1e-2, false), (1, 1e-6, true), (3, 1e-6, true))
        x = _fvs_at(i, D)
        a = GLLVModels._fit_stationarity(_fvs_quad, x)
        b = GLLVModels._fit_stationarity(rescaled, x ./ S)
        @test a.stationary == verdict
        @test b.stationary == verdict
    end
end

@testset "stationarity: a valley across the axes, and a stop next to a failure region" begin
    valley(x) = 5e5 * (x[1] + x[2] - 2)^2 + 0.5 * (x[1] - x[2])^2
    x = [1.05, 0.95]                # on the valley floor, 0.005 above the optimum at (1, 1)
    st = GLLVModels._fit_stationarity(valley, x)
    @test !st.stationary
    @test valley(st.x_better) < valley(x) - st.threshold
    @test GLLVModels._fit_stationarity(valley, [1.0, 1.0]).stationary

    # The objective fails just beyond the stopping point, as in a fitter whose inner solve
    # breaks down. A stop there that is 0.01 above the optimum is still caught.
    stalled = _fvs_at(1, 1e-2)
    wall(x) = x[1] > stalled[1] + 1e-9 ? 1e12 : _fvs_quad(x)
    @test !GLLVModels._fit_stationarity(wall, stalled).stationary
    # The optimum itself, with a failure region or an error next to it, is an optimum.
    near(x) = x[1] > _FVS_M[1] + 1e-7 ? 1e12 : _fvs_quad(x)
    st = GLLVModels._fit_stationarity(near, copy(_FVS_M))
    @test st.stationary && st.decrease == 0
    thrower(x) = x[2] < _FVS_M[2] - 1e-7 ? throw(DomainError(x[2])) : _fvs_quad(x)
    @test GLLVModels._fit_stationarity(thrower, copy(_FVS_M)).stationary
    # At a failure value nothing can be tested.
    st = GLLVModels._fit_stationarity(x -> 1e12, [0.0, 0.0])
    @test !st.stationary && isnan(st.decrease)
    @test !GLLVModels._fit_stationarity(x -> NaN, [0.0, 0.0]).stationary
end

@testset "stationarity: a failure region or a jump right at the stopping point" begin
    # The search stopped with one coordinate off its optimum by one standard error (0.5
    # below is there) and with something next to it that a line search runs into. Going the
    # other way is free, so the stop is not an optimum, however close the obstacle is.
    # At the optimum the same obstacle must not cost the flag.
    for at in (2.0, 20.0), off in (1.0, 0.0)
        m = [at - off, -2.0, 0.5]
        x = [at, -2.0, 0.5]
        bowl(z) = 10.0 + 0.5 * sum(abs2, z .- m)
        for gap in (1e-9, 1e-10, 0.0)                       # a failure region
            wall(z) = z[1] > at + gap ? 1e12 : bowl(z)
            st = GLLVModels._fit_stationarity(wall, x)
            @test st.stationary == (off == 0)
            @test wall(st.x_better) == bowl(x) - st.decrease
        end
        for jump in (1e-3, 0.1, 22.0)                       # a jump
            step(z) = bowl(z) + (z[1] > at ? jump : 0.0)
            st = GLLVModels._fit_stationarity(step, x)
            @test st.stationary == (off == 0)
            @test st.threshold <= GLLVModels._STATIONARITY_MAX_FLOOR
        end
    end
    # The same with twelve parameters, where the joint steps are of no help.
    A = [10.0^(k / 2) for k in 0:11]
    m = [isodd(k) ? 0.5 : -1.5 for k in 1:12]
    x = copy(m); x[4] += 1 / sqrt(A[4])
    many(z) = z[4] > x[4] ? 1e12 : 1000.0 + 0.5 * sum(A .* (z .- m) .^ 2)
    @test !GLLVModels._fit_stationarity(many, x).stationary
end

@testset "stationarity: a rough objective, and a value that is seen once" begin
    # Jumps everywhere, as an inner solve with a loose tolerance leaves them: an optimum
    # keeps its flag.
    opt = [1.0, -2.0, 0.5]
    for size in (1e-6, 1e-3)
        rough(z) = _fvs_plain(z) + size * (sin(1e12 * z[1] + 3e12 * z[2]) + 1) / 2
        @test GLLVModels._fit_stationarity(rough, opt).stationary
    end
    # An optimum whose own value came out too high, so that every other point looks better.
    # The threshold is `kappa` times this roughness, up to its cap.
    for (size, threshold) in ((5e-5, 5e-3), (2e-3, GLLVModels._STATIONARITY_MAX_FLOOR))
        spike(z) = _fvs_plain(z) + (z == opt ? size : 0.0)
        st = GLLVModels._fit_stationarity(spike, opt)
        @test st.stationary
        @test st.threshold ≈ threshold rtol = 1e-6
    end
    # One value that is lower by chance and does not come back is not a better point.
    calls = Ref(0)
    once(z) = (calls[] += 1; calls[] == 9 ? 5.0 : _fvs_plain(z))
    st = GLLVModels._fit_stationarity(once, opt)
    @test calls[] > 9
    @test st.stationary && st.decrease == 0
end

@testset "stationarity: covariates in awkward units" begin
    # Least squares by hand: `p` intercepts and one slope. The slope is still at 0 and the
    # intercepts fit the mean, as when a search stalls early.
    n = 100.0
    # A covariate divided by 1e6: the slope has to move by 5e5.
    small(z) = 300.0 + 0.5 * n * (z[1] - 1)^2 + 0.5 * n * (z[2] * 1e-6 - 0.5)^2
    @test !GLLVModels._fit_stationarity(small, [1.0, 0.0]).stationary
    @test GLLVModels._fit_stationarity(small, [1.0, 5e5]).stationary
    # A covariate that is not centred: calendar years, mean 2010 and SD 6. The slope pulls
    # every intercept along, and no step along one axis shows more than 1e-4 of the decrease.
    for p in (1, 6, 30)
        a = [0.3 * sin(j) for j in 1:p]
        b = 0.05
        year(z) = 200.0 + 0.5 * n * sum((z[j] - a[j] + 2010 * (z[p + 1] - b))^2 for j in 1:p) +
                  0.5 * n * p * 36 * (z[p + 1] - b)^2
        x = vcat(a .+ 2010 * b, 0.0)
        st = GLLVModels._fit_stationarity(year, x)
        @test year(x) - 200 > 4                                 # that much is there
        @test !st.stationary
        @test year(st.x_better) < year(x) - st.threshold
        @test GLLVModels._fit_stationarity(year, vcat(a, b)).stationary
    end
end

@testset "stationarity: small jumps in the objective do not fail a fit" begin
    # A jump of 1e-6 every 1e-7 along one coordinate, as an inner iteration that stops
    # after a different number of steps would give. This is the case where a gradient rule
    # took the flag away from real optima (#502).
    jumpy(x) = _fvs_quad(x) + 1e-6 * iseven(floor(Int, 1e7 * (x[2] - _FVS_M[2]) + 0.5))
    m = copy(_FVS_M)
    e = [0.0, 1.05e-6, 0.0]
    @test abs(jumpy(m .+ e) - jumpy(m .- e)) / 2.1e-6 > 0.1     # a difference gradient there
    st = GLLVModels._fit_stationarity(jumpy, m)
    @test st.stationary
    @test st.decrease <= 1.1e-6
end

@testset "_fit_verdict(res, objective): the contract" begin
    calls = Ref(0)
    counted(x) = (calls[] += 1; _fvs_quad(x))
    opt = copy(_FVS_M)
    far = _fvs_at(1, 1e-2)
    verdict(r) = GLLVModels._fit_verdict(r, counted)
    f(x) = _fvs_quad(x)

    # Optim did not finish, or it met its gradient test: nothing is examined.
    for r in (_FVSResult(far, f(far), false, false), _FVSResult(opt, f(opt), true, true),
              _FVSResult(far, f(far), true, true))
        calls[] = 0
        @test verdict(r) == GLLVModels._fit_verdict(r)
        @test calls[] == 0
    end
    # "No change" at a real optimum stays converged.
    @test verdict(_FVSResult(opt, f(opt), true, false)) == (-f(opt), true, 7)
    near = _fvs_at(1, 1e-6)
    @test verdict(_FVSResult(near, f(near), true, false)) == (-f(near), true, 7)
    # "No change" short of the optimum is not convergence. Only the flag changes.
    r = _FVSResult(far, f(far), true, false)
    @test GLLVModels._fit_verdict(r) == (-f(far), true, 7)         # the one-argument form
    @test verdict(r) == (-f(far), false, 7)
    # The default tolerance is the one the fitter relations below are written for.
    @test GLLVModels._STATIONARITY_ETA == _FVS_TOL
    # The tolerance can be set by the caller.
    @test GLLVModels._fit_verdict(r, counted; eta = 0.1) == (-f(far), true, 7)
    @test GLLVModels._fit_verdict(_FVSResult(near, f(near), true, false), counted;
                                  eta = 1e-8) == (-f(near), false, 7)
    # The failure sentinel is refused as before.
    @test verdict(_FVSResult(opt, 1e12, true, false)) == (-Inf, false, 7)
end

@testset "_fit_verdict(res, objective): real Optim results" begin
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = 1e-6, iterations = 200)

    # A stop on the gradient test costs nothing.
    calls = Ref(0)
    counted(x) = (calls[] += 1; _fvs_plain(x))
    res = Optim.optimize(counted, zeros(3), ls, opts; autodiff = :forward)
    @test Optim.g_converged(res)
    calls[] = 0
    @test GLLVModels._fit_verdict(res, counted) == GLLVModels._fit_verdict(res)
    @test calls[] == 0

    # A failure region right next to the start and a difference gradient: the first search
    # direction is nonsense, the step shrinks to nothing, and Optim reports convergence
    # because `x` did not change. This is how the phylogenetic xlv fitters stall.
    cliff(x) = x[1] > 2.0 ? 1e12 : _fvs_plain(x)        # the optimum, at x1 = 1, is usable
    res = Optim.optimize(cliff, [2.0 - 1e-9, 0.0, 0.0], ls, opts; autodiff = :finite)
    gap = cliff(Optim.minimizer(res)) - 10.0
    @test Optim.converged(res) && !Optim.g_converged(res)      # the defect, as Optim sees it
    @test gap > 0.1
    @test GLLVModels._fit_verdict(res)[2]                      # the one-argument form trusts it
    ll, conv, iters = GLLVModels._fit_verdict(res, cliff)
    @test !conv
    @test (ll, iters) == (GLLVModels._fit_verdict(res)[1], GLLVModels._fit_verdict(res)[3])

    # A gradient tolerance that cannot be reached: the search runs into the rounding floor
    # of a stiff parameter and stops on "no change" at the optimum. That stays converged.
    res = Optim.optimize(_fvs_quad, [0.0, 0.0, 0.0], ls,
                         Optim.Options(g_tol = 1e-14, iterations = 2000); autodiff = :forward)
    gap = _fvs_quad(Optim.minimizer(res)) - 3000.0
    conv = GLLVModels._fit_verdict(res, _fvs_quad)[2]
    eta = GLLVModels._STATIONARITY_ETA
    @test conv == (Optim.converged(res) && (Optim.g_converged(res) || gap <= eta))
    @test !conv || gap <= eta
end

# ---------------------------------------------------------------------------------------
# Fitters that pass their objective to the rule.

@testset "fit_studentt_gllvm: a response in other units" begin
    # Rescaling the response of a location-scale family does not change the model: in units
    # of 1e-4 the maximised log-likelihood moves by exactly n p log(1e-4). A fit in those
    # units that reports converged must therefore have reached the log-likelihood of the
    # fit in natural units. When the rule misses nothing, both are at most `eta` below the
    # same optimum, so they differ by at most `eta`. Without the rule these fits stop 0.4 to
    # 3.3 short.
    for seed in (7, 8, 15, 34, 35)
        rng = StableRNG(seed); p, n = 6, 24
        Z = randn(rng, 1, n); lam = 0.6 .* randn(rng, p, 1)
        eta = (0.4 .+ 0.4 .* randn(rng, p)) .+ lam * Z
        Y = eta .+ 0.5 .* rand(rng, TDist(4.0), p, n)
        natural = fit_studentt_gllvm(Y; K = 1, nu = 4.0)
        scaled = fit_studentt_gllvm(1e-4 .* Y; K = 1, nu = 4.0)
        natural.converged || continue
        @test !scaled.converged ||
              abs(scaled.loglik + n * p * log(1e-4) - natural.loglik) <= _FVS_TOL
    end
end

@testset "fit_rrr_gllvm, fit_fourthcorner_gllvm: a site covariate in other units" begin
    # Multiplying a site covariate by 1e4 does not change the model: the slope divides by
    # 1e4 and the maximised log-likelihood stays the same. Both fitters centre and scale the
    # covariate (#1882). Before that, both searches stopped early in those units and the fits
    # were called converged (comment of 13 Nov 2026 on #505). A fit that reports converged
    # must have reached the log-likelihood of the fit in natural units.
    for seed in 1:4
        rng = StableRNG(seed); p, n = 8, 80
        z = randn(rng, n); lam = 0.6 .+ 0.5 .* rand(rng, p); b = 0.3 .* randn(rng, p)
        x = reshape(randn(rng, n), :, 1); tr = reshape(randn(rng, p), :, 1)
        Y = [rand(rng, Poisson(exp(b[j] + lam[j] * z[i] + 0.8))) for j in 1:p, i in 1:n]
        natural = fit_rrr_gllvm(Y; family = Poisson(), X = x, K = 1)
        scaled = fit_rrr_gllvm(Y; family = Poisson(), X = 1e4 .* x, K = 1)
        @test !(natural.converged && scaled.converged) ||
              abs(scaled.loglik - natural.loglik) <= _FVS_TOL
        natural = fit_fourthcorner_gllvm(Y; family = Poisson(), Xenv = x, TR = tr, K = 1)
        scaled = fit_fourthcorner_gllvm(Y; family = Poisson(), Xenv = 1e4 .* x, TR = tr, K = 1)
        @test !(natural.converged && scaled.converged) ||
              abs(scaled.loglik - natural.loglik) <= _FVS_TOL
    end
end

# A covariate that enters as a site-by-slope term, for the fitters that take `X` as p x n x 1.
_fvs_X(x, p) = repeat(reshape(x, 1, :, 1), p, 1, 1)
# No fit is better than the maximum. So of two fits of one model, in two codings of the
# covariate, the lower one must not report converged.
_fvs_bound(fit, other) = !fit.converged || fit.loglik >= other.loglik - _FVS_TOL

@testset "fit_rrr_gllvm, fit_fourthcorner_gllvm: calendar years as the covariate" begin
    # 2010 + 6x instead of x: the intercepts take up the shift. Before the two fitters centred
    # the covariate (#1882) both searches stopped 2 to 4000 below the optimum here. The slope
    # and the intercepts were then almost collinear, which hides the shortfall from a probe
    # along one coordinate.
    for seed in 1:8
        rng = StableRNG(seed); p, n = 6, 50
        x = randn(rng, n); year = reshape(2010 .+ 6 .* x, :, 1)
        mu = exp.((0.8 .+ 0.4 .* randn(rng, p)) .+ (0.6 .* randn(rng, p)) .* x')
        for (family, Y) in ((Poisson(), [rand(rng, Poisson(m)) for m in mu]),
                            (NegativeBinomial(), [rand(rng, NegativeBinomial(2.0, 2 / (2 + m))) for m in mu]))
            standard = fit_rrr_gllvm(Y; family = family, X = reshape(x, :, 1), K = 1)
            @test _fvs_bound(fit_rrr_gllvm(Y; family = family, X = year, K = 1), standard)
        end
    end
    for seed in 1:3
        rng = StableRNG(seed); p, n = 6, 50
        x = randn(rng, n); year = reshape(2010 .+ 6 .* x, :, 1); tr = randn(rng, p)
        eta = (0.8 .+ 0.4 .* randn(rng, p)) .+ 0.4 .* tr .* x' .+ (0.6 .* randn(rng, p)) .* randn(rng, n)'
        Y = [rand(rng, Poisson(exp(e))) for e in eta]
        fit(X) = fit_fourthcorner_gllvm(Y; family = Poisson(), Xenv = X, TR = reshape(tr, :, 1), K = 1)
        @test _fvs_bound(fit(year), fit(reshape(x, :, 1)))
    end
end

@testset "fit_rrr_gllvm, fit_fourthcorner_gllvm: two covariates that are almost the same" begin
    # x1 and x1 + 1e-5 x2 span the same site scores as x1 and x2, so the maximised
    # log-likelihood is the same. Centring and scaling each column does not remove this
    # collinearity, and both searches still stop short: 2 to 12 below the optimum in the
    # reduced-rank fits, 0.1 to 0.4 in the fourth-corner fits.
    near(x) = hcat(x[:, 1], x[:, 1] .+ 1e-5 .* x[:, 2])
    for seed in (8, 9, 10, 11)
        rng = StableRNG(seed); p, n = 6, 50
        x = randn(rng, n, 2)
        mu = exp.((0.8 .+ 0.4 .* randn(rng, p)) .+ (0.6 .* randn(rng, p)) .* (x * [0.7, 0.7])')
        Y = [rand(rng, Poisson(m)) for m in mu]
        fit(X) = fit_rrr_gllvm(Y; family = Poisson(), X = X, K = 1)
        @test _fvs_bound(fit(near(x)), fit(x))
    end
    for seed in (1, 7, 9, 12)
        rng = StableRNG(seed); p, n = 6, 50
        x = randn(rng, n, 2); tr = randn(rng, p)
        eta = (0.8 .+ 0.4 .* randn(rng, p)) .+ 0.4 .* tr .* (x * [0.7, 0.7])' .+
              (0.6 .* randn(rng, p)) .* randn(rng, n)'
        Y = [rand(rng, Poisson(exp(e))) for e in eta]
        fit(X) = fit_fourthcorner_gllvm(Y; family = Poisson(), Xenv = X, TR = reshape(tr, :, 1), K = 1)
        @test _fvs_bound(fit(near(x)), fit(x))
    end
end

@testset "grouped Gamma, ZIP and NB with a covariate in other units" begin
    # The covariate times 1e5: the slope divides by 1e5. All three searches stop early.
    for seed in 1:2
        rng = StableRNG(seed); p, n = 6, 40
        x = randn(rng, n); z = randn(rng, n); lam = 0.6 .* randn(rng, p); b = 0.4 .* randn(rng, p)
        eta = b .+ 0.4 .* x' .+ lam .* z'
        a = 1.5 .+ 3 .* rand(rng, p)
        Y = [rand(rng, Gamma(a[j], exp(eta[j, i] + 0.4) / a[j])) for j in 1:p, i in 1:n]
        gamma(x) = fit_gamma_gllvm_grouped_cov(Y; X = _fvs_X(x, p), K = 1)
        @test _fvs_bound(gamma(1e5 .* x), gamma(x))
        C = [rand(rng) < 1 / (1 + exp(1.2 - 0.5 * x[i])) ? 0 : rand(rng, Poisson(exp(eta[j, i] + 1))) for j in 1:p, i in 1:n]
        zip(x) = fit_zip_gllvm_cov(C; X = _fvs_X(x, p), K = 1)
        @test _fvs_bound(zip(1e5 .* x), zip(x))
        B = [(m = exp(b[j] + 0.8 + lam[j] * (0.6 * x[i] + z[i])); rand(rng, NegativeBinomial(2.0, 2 / (2 + m)))) for j in 1:p, i in 1:n]
        nb(x) = fit_nb_gllvm(B; K = 1, X_lv = reshape(x, :, 1))
        @test _fvs_bound(nb(1e5 .* x), nb(x))
    end
end

# For the other fitters the rule is asked directly. The objective is written out here from
# the package's marginal log-likelihood, at the estimates that the fitter returned.
function _fvs_by_hand(nll, theta, fit)
    @test nll(theta) ≈ -fit.loglik rtol = 1e-9            # it is the fitter's objective
    return GLLVModels._fit_stationarity(nll, theta).stationary
end
const _FVS_INNER = (maxiter = 100, tol = 1e-9)            # the fitters' inner iterations

@testset "quadratic, grouped Gamma, NB and the Student-t retry: the rule asked by hand" begin
    unpack(v, p, K) = GLLVModels.unpack_lambda(v, p, K)
    pack(L) = GLLVModels.pack_lambda(L)
    # Each of these four groups has fits that stop short on "no change".
    for seed in (4, 6, 22)
        rng = StableRNG(seed); p, n, K, r = 6, 40, 2, 11
        Z = randn(rng, K, n); opt = 1.2 .* randn(rng, p, K); tol = 0.7 .+ 0.6 .* rand(rng, p, K)
        top = 1.2 .+ 0.5 .* randn(rng, p)
        Y = [rand(rng, Poisson(exp(top[j] - sum(((Z[k, i] - opt[j, k]) / tol[j, k])^2 / 2 for k in 1:K))))
             for j in 1:p, i in 1:n]
        fit = fit_quadratic_gllvm(Y; family = Poisson(), K = K)
        nll(t) = -GLLVModels.quadratic_marginal_loglik_laplace(Poisson(), Y, ones(Int, p, n),
            unpack(t[(p + 1):(p + r)], p, K), reshape(t[(p + r + 1):end], p, K), t[1:p],
            GLLVModels.LogLink(); _FVS_INNER...)
        @test _fvs_by_hand(nll, vcat(fit.β, pack(fit.Λ), vec(fit.D)), fit) || !fit.converged
    end
    # The three Gamma cases passed under each of 60 rounding-size changes of the data on both
    # Julia versions. Other seeds did not: there a change can make the search meet its gradient
    # test short of the optimum, and the rule does not look at such a fit.
    for (seed, n, unit) in ((50, 24, 1.0), (243, 40, 1.0), (243, 40, 1e-4))
        rng = StableRNG(seed); p, K, r = 6, 2, 11
        Z = randn(rng, K, n); lam = 0.6 .* randn(rng, p, K); b = 0.4 .+ 0.4 .* randn(rng, p)
        a = 1.5 .+ 3 .* rand(rng, p); mu = exp.(b .+ lam * Z)
        Y = unit .* [rand(rng, Gamma(a[j], mu[j, i] / a[j])) for j in 1:p, i in 1:n]
        fit = fit_gamma_gllvm_grouped(Y; K = K)
        nll(t) = -GLLVModels.gamma_grouped_marginal_loglik_laplace(Y, unpack(t[(p + 1):(p + r)], p, K),
            t[1:p], exp.(t[(p + r + 1):end]); _FVS_INNER...)
        @test _fvs_by_hand(nll, vcat(fit.β, pack(fit.Λ), log.(fit.α)), fit) || !fit.converged
    end
    for seed in (45, 67, 107, 160)
        rng = StableRNG(seed); p, n, K, r = 6, 24, 3, 15
        b = -0.8 .+ 0.4 .* randn(rng, p); lam = 1.1 .* randn(rng, p, K)
        mu = exp.(clamp.(b .+ lam * randn(rng, K, n), -12, 6))
        Y = [rand(rng, NegativeBinomial(0.6, 0.6 / (0.6 + m))) for m in mu]
        fit = fit_nb_gllvm(Y; K = K)
        nll(t) = -GLLVModels.marginal_loglik_laplace(NegativeBinomial(exp(t[end]), 0.5), Y, ones(Int, p, n),
            unpack(t[(p + 1):(p + r)], p, K), t[1:p], GLLVModels.LogLink(); hessian = fit.hessian, _FVS_INNER...)
        @test _fvs_by_hand(nll, vcat(fit.β, pack(fit.Λ), log(fit.r)), fit) || !fit.converged
    end
    # In the last Student-t case the rescaled retry stops short as well, so its flag needs the
    # same test.
    for (seed, K, unit) in ((7, 1, 1e-4), (8, 1, 1e-4), (15, 1, 1e-4), (34, 1, 1e-4), (44, 2, 1.0))
        rng = StableRNG(seed); p, n = 6, 24
        Z = randn(rng, K, n); lam = 0.6 .* randn(rng, p, K); eta = (0.4 .+ 0.4 .* randn(rng, p)) .+ lam * Z
        Y = unit .* (eta .+ 0.5 .* rand(rng, TDist(4.0), p, n))
        fit = fit_studentt_gllvm(Y; K = K, nu = 4.0)
        nll(t) = -GLLVModels.studentt_marginal_loglik_laplace(Y, unpack(t[(p + 1):(end - 1)], p, K), t[1:p],
            exp(t[end]); ν = 4.0, _FVS_INNER...)
        @test _fvs_by_hand(nll, vcat(fit.β, pack(fit.Λ), log(fit.σ)), fit) || !fit.converged
    end
end

@testset "fit_nb_gllvm with X_lv: a real optimum keeps its flag" begin
    # With the predictor in units of 1e3 the search ends on "no change" at the optimum. The
    # rule must be given the objective of this route, which has more parameters.
    for seed in (2, 19, 27, 33)
        rng = StableRNG(seed); p, n = 6, 40
        x = randn(rng, n); z = 0.6 .* x .+ randn(rng, n); lam = 0.6 .* randn(rng, p)
        b = 0.8 .+ 0.4 .* randn(rng, p); X = reshape(1e3 .* x, :, 1)
        Y = [(m = exp(b[j] + lam[j] * z[i]); rand(rng, NegativeBinomial(2.0, 2 / (2 + m)))) for j in 1:p, i in 1:n]
        fit = fit_nb_gllvm(Y; K = 1, X_lv = X, iterations = 500)
        nll(t) = GLLVModels.nb_lv_nll_packed(t, Y, p, 1, GLLVModels.LogLink(); X_lv = X, q_lv = 1,
                                             mask = nothing, offset = nothing, _FVS_INNER...)
        @test !_fvs_by_hand(nll, fit.theta_packed, fit) || fit.converged || fit.iterations >= 500
    end
end

@testset "n_init: a stalled start is not dropped for a converged one at a lower optimum" begin
    # The selection itself, with starts written by hand: (loglik, converged, stalled).
    function pick(starts)
        i = Ref(0)
        fitter(Y; K, stalled, kwargs...) = (s = starts[i[] += 1]; stalled[] = s[3]; (loglik = s[1], converged = s[2], start = i[]))
        return GLLVModels._best_of_starts(fitter, zeros(3, 4), 1, length(starts), (;); reports_stall = true).start
    end
    @test pick([(-10.0, false, true), (-64.0, true, false)]) == 1        # the higher one stays
    @test pick([(-64.0, true, false), (-10.0, false, true)]) == 2
    @test pick([(-10.0, false, true), (-10.0005, true, false)]) == 2     # as good, and converged
    @test pick([(-10.0005, true, false), (-10.0, false, true)]) == 1
    @test pick([(-10.0, false, false), (-64.0, true, false)]) == 2       # not finished: as before
    @test pick([(-10.0, false, false), (-64.0, false, true)]) == 2
    @test pick([(-64.0, true, false), (-10.0, true, false)]) == 2
    # Start 1 is the call without `n_init`, so more starts must not give a lower optimum. When
    # every stalled start is dropped, the NB fits end 19 to 63 lower. The Gamma fits end 2 to 10
    # lower, each on one Julia version only: 20418 (1.10) and 20006 (1.13) with bounds checks
    # forced, as `Pkg.test` does; 20005 (1.10), 20053 and 20109 (1.13) without.
    for seed in (20024, 20086, 20127)
        rng = StableRNG(seed); p, n = 6, 22
        eta = -0.7 .+ 0.4 .* randn(rng, p) .+ randn(rng, p, 3) * randn(rng, 3, n)
        Y = [rand(rng, NegativeBinomial(0.7, 0.7 / (0.7 + exp(clamp(e, -12, 6))))) for e in eta]
        @test fit_nb_gllvm(Y; K = 3, n_init = 4).loglik >= fit_nb_gllvm(Y; K = 3).loglik - _FVS_TOL
    end
    for seed in (20005, 20006, 20053, 20109, 20418)
        rng = StableRNG(seed); p, n = 6, 22
        a = 1.5 .+ 4 .* rand(rng, p)
        eta = 0.4 .* randn(rng, p) .+ 0.7 .* randn(rng, p, 2) * randn(rng, 2, n)
        Y = [rand(rng, Gamma(a[i], exp(eta[i, j]) / a[i])) for i in 1:p, j in 1:n]
        @test fit_gamma_gllvm_grouped(Y; K = 2, n_init = 4).loglik >=
              fit_gamma_gllvm_grouped(Y; K = 2).loglik - _FVS_TOL
    end
end
