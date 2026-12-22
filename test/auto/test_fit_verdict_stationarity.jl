using GLLVModels, Test, LinearAlgebra, Random
using Distributions: Poisson, Beta, Logistic, TDist
import Optim

# refs #505. One shared rule for `converged`; the maths is in
# docs/dev-log/decisions/convergence-verdict-stationarity.md.
#
# `Optim.converged` is also true when a line search could not move, and `_fit_verdict(res)`
# passes that on. `_fit_verdict(res, objective)` asks one more question at such a stop: can
# the objective still be lowered near the stopping point by more than
# `max(eta, kappa * rounding error)`? The answer does not depend on the units of the
# parameters or of the data, which a gradient bound does.
#
# The unit cases have a known optimum, so the truth never comes from the code under test,
# and they draw no random numbers. The fitter cases at the end are relations over several
# seeds, never one seed's outcome: the same seed gives other data on another Julia version.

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
    @test conv == (Optim.converged(res) && (Optim.g_converged(res) || gap <= 1e-4))
    @test !conv || gap <= 1e-4
end

# ---------------------------------------------------------------------------------------
# Fitters that pass their objective to the rule.

@testset "fit_gaussian_gllvm: a covariate in other units (refs #1632)" begin
    # Rescaling a covariate does not change the model, so the maximised log-likelihood
    # cannot change. The fit in natural units stops on its gradient test. A fit with the
    # covariate in units of 1e4 stops on a small change in `x`; when it reports converged
    # it must have reached the same log-likelihood.
    for seed in 1:8
        rng = Xoshiro(seed); p, n = 6, 24
        x = randn(rng, n)
        eta = (0.4 .+ 0.4 .* randn(rng, p)) .+ (0.6 .* randn(rng, p)) * randn(rng, n)' .+ 0.5 .* x'
        Y = eta .+ 0.5 .* randn(rng, p, n)
        X = zeros(p, n, 1); X[:, :, 1] .= x'
        natural = fit_gaussian_gllvm(Y; K = 1, X = X)
        scaled = fit_gaussian_gllvm(Y; K = 1, X = 1e4 .* X)
        natural.converged || continue
        @test !scaled.converged || abs(scaled.logLik - natural.logLik) <= 1e-3
    end
end

@testset "fit_studentt_gllvm: a response in other units" begin
    # The same for the response of a location-scale family: in units of 1e-4 the
    # log-likelihood moves by exactly n p log(1e-4) and nothing else changes.
    for seed in 1:6
        rng = Xoshiro(seed); p, n = 6, 24
        eta = (0.4 .+ 0.4 .* randn(rng, p)) .+ (0.6 .* randn(rng, p)) * randn(rng, n)'
        Y = eta .+ 0.5 .* rand(rng, TDist(4.0), p, n)
        natural = fit_studentt_gllvm(Y; K = 1, nu = 4.0)
        scaled = fit_studentt_gllvm(1e-4 .* Y; K = 1, nu = 4.0)
        natural.converged || continue
        @test !scaled.converged ||
              abs(scaled.loglik + n * p * log(1e-4) - natural.loglik) <= 1e-3
    end
end

# A balanced tree on `p` leaves, and data for the phylogenetic fitters with a predictor
# of the latent scores.
_fvs_newick(l) = length(l) == 1 ? l[1] * ":0.2" :
    "(" * _fvs_newick(l[1:cld(length(l), 2)]) * "," * _fvs_newick(l[(cld(length(l), 2) + 1):end]) * "):0.2"
function _fvs_xlv(rng, p, n, K)
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    Z = X * fill(0.5, 1, K) .+ 0.4 .* randn(rng, n, K)
    return X, 0.3 .* randn(rng, p) .+ (0.4 .* randn(rng, p, K)) * Z'
end
_fvs_guard(f) = theta -> begin
    v = try f(theta) catch; return 1e12 end
    isfinite(v) ? v : 1e12
end
# How far a search that uses no gradient gets below the objective at `theta`.
function _fvs_gain(nll, theta)
    r = Optim.optimize(nll, copy(theta), Optim.NelderMead(), Optim.Options(iterations = 4000))
    return nll(theta) - min(nll(theta), nll(Optim.minimizer(r)))
end

@testset "phylogenetic xlv fitters: converged means no better point nearby (refs #505)" begin
    # These three fitters stall next to the region where their inner search fails: the
    # difference gradient is then of order 1e16, the line search cannot move, and Optim
    # reports convergence. A fit reported converged must not be improvable by 0.1.
    p, n = 6, 40
    phy = GLLVModels.augmented_phy(_fvs_newick(["t$i" for i in 1:p]) * ";")
    logistic(e) = 1 / (1 + exp(-e))
    for seed in 1:3
        rng = Xoshiro(seed)
        X, eta = _fvs_xlv(rng, p, n, 1)
        Yb = [clamp(rand(rng, Beta(logistic(e) * 8, (1 - logistic(e)) * 8)), 1e-4, 1 - 1e-4) for e in eta]
        fit = GLLVModels._fit_phylo_beta_xlv(Yb, phy; K = 1, X_lv = X)
        nll = _fvs_guard(th -> GLLVModels._phylo_beta_xlv_nll_packed(th, Yb, p, 1, phy, X;
                                                                    q_lv = 1, maxiter = 80, tol = 1e-9))
        @test !fit.converged || _fvs_gain(nll, fit.theta_packed) <= 0.1

        Yp = [rand(rng, Poisson(exp(clamp(e, -12, 6)))) for e in eta]
        fit = GLLVModels._fit_phylo_poisson_xlv(Yp, phy; K = 1, X_lv = X)
        nll = _fvs_guard(th -> GLLVModels._phylo_poisson_xlv_nll_packed(th, Yp, p, 1, phy, X;
                                                                       q_lv = 1, maxiter = 80, tol = 1e-9))
        @test !fit.converged || _fvs_gain(nll, fit.theta_packed) <= 0.1

        Yo = [1 + count(c -> e + rand(rng, Logistic()) > c, (-0.8, 0.4, 1.4)) for e in eta]
        fit = GLLVModels._fit_phylo_ordinal_xlv(Yo, phy; K = 1, X_lv = X)
        nll = _fvs_guard(th -> GLLVModels._phylo_ordinal_xlv_nll_packed(th, Yo, p, 1, fit.C, phy, X;
                                                                       q_lv = 1, maxiter = 80, tol = 1e-9))
        @test !fit.converged || _fvs_gain(nll, fit.theta_packed) <= 0.1
    end
end
