using GLLVModels, Test, Random, LinearAlgebra
using Distributions: Binomial, NegativeBinomial, Gamma, Beta
import Optim

# #505 (the #485 class) for the phylogenetic xlv point fitters (binomial, NB2, Gamma).
# `Optim.converged` also fires on a zero-length line-search step, so these fitters used to
# report `converged = true` at finite-difference gradients of order 1-100. The assertions
# are RELATIONS over several seeds, never one seed's outcome: a fit reported converged has
# a small gradient. CI draws different data per Julia version from the same seed, and the
# optimiser path differs between Linux and macOS.

const _XLV_V_TREE = "(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);"

# Central finite-difference gradient (inf-norm) of `f` at `x`.
function _xlv_v_gnorm(f, x; h = 1e-6)
    g = 0.0
    for i in eachindex(x)
        e = zeros(length(x)); e[i] = h
        g = max(g, abs(f(x + e) - f(x - e)) / (2h))
    end
    return g
end

# The rule since D-388, item 22 (refs #1218): at a stop called converged almost nothing is left
# to gain. Checked with a new search from the returned point (fresh memory, no stop on small steps).
function _xlv_v_left(f, theta)
    res = Optim.optimize(x -> (v = f(x); isfinite(v) ? v : 1e12), theta,
        Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3)),
        Optim.Options(g_tol = 1e-7, iterations = 200); autodiff = :finite)
    return f(theta) - Optim.minimum(res)
end

function _xlv_v_data(family, rng, n)
    p = 6
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    beta = family === :gamma ? log.(fill(3.0, p)) .+ 0.2 .* randn(rng, p) : 0.3 .* randn(rng, p)
    Lam = reshape(0.4 .* randn(rng, p), p, 1)
    Z = X * [0.5] .+ 0.4 .* randn(rng, n)
    eta = beta .+ Lam * Z'
    if family === :binomial
        N = fill(20, p, n)
        Y = [rand(rng, Binomial(20, 1 / (1 + exp(-eta[t, s])))) for t in 1:p, s in 1:n]
        return (; Y, N, X, beta)
    elseif family === :nb
        Y = [rand(rng, NegativeBinomial(2.0, 2.0 / (2.0 + exp(eta[t, s])))) for t in 1:p, s in 1:n]
        return (; Y, N = nothing, X, beta)
    else
        Y = [rand(rng, Gamma(2.5, exp(eta[t, s]) / 2.5)) for t in 1:p, s in 1:n]
        return (; Y, N = nothing, X, beta)
    end
end

function _xlv_v_fit(family, d, phy; sigma2_init)
    p = phy.n_leaves
    kw = (; K = 1, X_lv = d.X, beta_init = d.beta, sigma2_phy_init = sigma2_init,
          iterations = 200, g_tol = 1e-6)
    if family === :binomial
        fit = GLLVModels._fit_phylo_binomial_xlv(d.Y, d.N, phy; kw...)
        nll = th -> GLLVModels._phylo_binomial_xlv_nll_packed(th, d.Y, d.N, p, 1, phy, d.X;
                                                              q_lv = 1, maxiter = 80, tol = 1e-9)
    elseif family === :nb
        fit = GLLVModels._fit_phylo_nb_xlv(d.Y, phy; kw...)
        nll = th -> GLLVModels._phylo_nb_xlv_nll_packed(th, d.Y, p, 1, phy, d.X;
                                                        q_lv = 1, maxiter = 80, tol = 1e-9)
    else
        fit = GLLVModels._fit_phylo_gamma_xlv(d.Y, phy; kw...)
        nll = th -> GLLVModels._phylo_gamma_xlv_nll_packed(th, d.Y, p, 1, phy, d.X;
                                                           q_lv = 1, maxiter = 80, tol = 1e-9)
    end
    return fit, nll
end

@testset "phylo xlv fitters: converged implies a small gradient ($family)" for family in
        (:binomial, :nb, :gamma)
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    n_checked = 0
    for seed in 1:6, s2 in (0.5, 1e8)
        d = _xlv_v_data(family, MersenneTwister(1000 * seed), 30)
        fit, nll = _xlv_v_fit(family, d, phy; sigma2_init = s2)
        g = _xlv_v_gnorm(nll, fit.theta_packed)
        n_checked += 1
        # The relations under test: a fit reported converged has a small gradient, and a new
        # search from it finds nothing.
        fit.converged && @test g <= 0.05
        fit.converged && @test _xlv_v_left(nll, fit.theta_packed) <= 1e-4
        @test fit.converged == (fit.stop_reason === :converged)
        @test 1 <= fit.starts <= 3
        # #944: a trial step that overflows r = exp(log_r) gets the sentinel from the
        # objective the fitter hands to Optim, not an ArgumentError that aborts the fit.
        if family === :nb
            th = copy(fit.theta_packed); th[end - 1] = 1000.0
            @test GLLVModels._phylo_nb_xlv_nll_guarded(th, d.Y, phy.n_leaves, 1, phy, d.X;
                                                       q_lv = 1) == 1e12
        end
    end
    @test n_checked == 12
end

@testset "phylo xlv fitter objectives return the 1e12 sentinel instead of throwing (#944)" begin
    # Deterministic: theta is set directly to where an overshooting line-search step lands,
    # rather than relying on the optimiser to step there.
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    p, n, K, q = 6, 30, 1, 1
    Y = [(t + s) % 6 for t in 1:p, s in 1:n]
    N = fill(5, p, n)
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    rr = GLLVModels.rr_theta_len(p, K)
    # NB2 theta = (beta, alpha_lv, Lambda, log_r, log_sigma2_phy); exp(1000) overflows r.
    th_nb = zeros(p + q * K + rr + 2)
    @test GLLVModels._phylo_nb_xlv_nll_guarded(th_nb, Y, p, K, phy, X; q_lv = q) ==
          GLLVModels._phylo_nb_xlv_nll_packed(th_nb, Y, p, K, phy, X; q_lv = q)
    th_nb[end - 1] = 1000.0
    @test GLLVModels._phylo_nb_xlv_nll_guarded(th_nb, Y, p, K, phy, X; q_lv = q) == 1e12
    # Binomial theta = (beta, alpha_lv, Lambda, log_sigma2_phy); no dispersion, so the
    # same overflow is placed on sigma2_phy.
    th_bin = zeros(p + q * K + rr + 1)
    @test GLLVModels._phylo_binomial_xlv_nll_guarded(th_bin, Y, N, p, K, phy, X; q_lv = q) ==
          GLLVModels._phylo_binomial_xlv_nll_packed(th_bin, Y, N, p, K, phy, X; q_lv = q)
    th_bin[end] = 1000.0
    @test GLLVModels._phylo_binomial_xlv_nll_guarded(th_bin, Y, N, p, K, phy, X; q_lv = q) == 1e12
end

@testset "phylo xlv fitters expose a stop_reason" begin
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    d = _xlv_v_data(:binomial, MersenneTwister(1000), 30)
    fit, _ = _xlv_v_fit(:binomial, d, phy; sigma2_init = 0.5)
    @test fit.stop_reason in (:converged, :iteration_limit, :gradient_not_small,
                              :gradient_at_failure_value, :objective_failure, :boundary)
    # Too few steps is said as such, and is not called converged.
    short = GLLVModels._phylo_xlv_one_search(x -> sum(abs2, x .- 1) + sum(abs2, diff(x)) * 1e4,
                                             collect(1.0:6.0), 1e-6, 1)
    @test !short.converged
    @test short.reason === :iteration_limit
end

@testset "_phylo_xlv_one_search: Optim stall on a nonsmooth objective" begin
    # A kink Optim cannot descend: the line search takes a zero-length step with a
    # gradient of magnitude 50. The raw flag may say converged; the verdict must not.
    f = x -> 50.0 * abs(x[1] - 0.3) + 1.0
    v = GLLVModels._phylo_xlv_one_search(f, [5.0], 1e-6, 200)
    @test v.converged ? -v.loglik - 1.0 <= 1e-4 : v.reason === :gradient_not_small
    # An objective sitting at the failure value is reported as its own reason.
    vp = GLLVModels._phylo_xlv_one_search(x -> 1e12, [0.0], 1e-6, 5)
    @test !vp.converged
    @test vp.loglik == -Inf
    @test vp.reason === :objective_failure
end

@testset "phylo xlv Gamma and NB2 mode search flags a maxiter exit (#747)" for family in (:gamma, :nb)
    # A Newton search that runs out of iterations has not found the mode, so it must report
    # a failed search (marginal = -Inf), not a Laplace value that depends on `maxiter`.
    # Relation, not seed outcome: maxiter = 1 cannot reach tol = 1e-9 from the zero start.
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    d = _xlv_v_data(family, MersenneTwister(1000), 30)
    p = phy.n_leaves
    Lam = reshape(fill(0.4, p), p, 1)
    alpha = reshape([0.5], 1, 1)
    marg(; kw...) = family === :gamma ?
        GLLVModels._phylo_gamma_xlv_marginal_loglik(d.Y, d.beta, Lam, alpha, 2.5, 0.5, phy, d.X; kw...) :
        GLLVModels._phylo_nb_xlv_marginal_loglik(d.Y, d.beta, Lam, alpha, 2.0, 0.5, phy, d.X; kw...)
    @test marg() > -Inf
    @test isfinite(marg())
    @test marg(maxiter = 1) == -Inf
end

# A matrix whose element access throws InterruptException, to check the guards rethrow it.
struct _XlvInterruptY <: AbstractMatrix{Int}
    sz::Tuple{Int,Int}
end
Base.size(m::_XlvInterruptY) = m.sz
Base.getindex(::_XlvInterruptY, ::Int, ::Int) = throw(InterruptException())

@testset "phylo xlv NB2, binomial and Gamma guards rethrow InterruptException (#947)" begin
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    p, n, K, q = 6, 30, 1, 1
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    rr = GLLVModels.rr_theta_len(p, K)
    Yi = _XlvInterruptY((p, n))
    Ni = _XlvInterruptY((p, n))
    @test_throws InterruptException GLLVModels._phylo_nb_xlv_nll_guarded(
        zeros(p + q * K + rr + 2), Yi, p, K, phy, X; q_lv = q)
    @test_throws InterruptException GLLVModels._phylo_binomial_xlv_nll_guarded(
        zeros(p + q * K + rr + 1), Yi, Ni, p, K, phy, X; q_lv = q)
    @test_throws InterruptException GLLVModels._phylo_gamma_xlv_nll_guarded(
        zeros(p + q * K + rr + 2), Yi, p, K, phy, X; q_lv = q)
    # The sentinel behaviour for ordinary errors is unchanged.
    Yg = [1.0 + 0.1 * ((t + s) % 6) for t in 1:p, s in 1:n]
    th = zeros(p + q * K + rr + 2); th[end] = 1000.0
    @test GLLVModels._phylo_gamma_xlv_nll_guarded(th, Yg, p, K, phy, X; q_lv = q) == 1e12
end

@testset "phylo poisson xlv: guarded objective returns the sentinel, rethrows Interrupt (#947)" begin
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    p, n, K, q = 6, 30, 1, 1
    Y = [(t + s) % 6 for t in 1:p, s in 1:n]
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    rr = GLLVModels.rr_theta_len(p, K)
    th = zeros(p + q * K + rr + 1)
    @test GLLVModels._phylo_poisson_xlv_nll_guarded(th, Y, p, K, phy, X; q_lv = q) ==
          GLLVModels._phylo_poisson_xlv_nll_packed(th, Y, p, K, phy, X; q_lv = q)
    th[end] = 1000.0
    @test GLLVModels._phylo_poisson_xlv_nll_guarded(th, Y, p, K, phy, X; q_lv = q) == 1e12
    th0 = zeros(p + q * K + rr + 1)
    @test_throws InterruptException GLLVModels._phylo_poisson_xlv_nll_guarded(
        th0, _XlvInterruptY((p, n)), p, K, phy, X; q_lv = q)
end

# The profile helper does not check the shape of Y itself, so its objective must not turn the
# shape error into the sentinel: that gave lr = 0 and covered = true for any target.
@testset "phylo poisson xlv: profile helper refuses a Y of the wrong width (#947)" begin
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    p, n, K, q = 6, 30, 1, 1
    Y = [(t + s) % 6 for t in 1:p, s in 1:n]
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    rr = GLLVModels.rr_theta_len(p, K)
    fit = (Lambda = zeros(p, K), theta_packed = zeros(p + q * K + rr + 1))
    @test_throws ArgumentError GLLVModels._phylo_poisson_xlv_profile_eta_realized(
        fit, Y[:, 1:(n - 1)], phy, X, [1], zeros(p); profile_endpoints = false,
        profile_iterations = 20)
end

@testset "phylo binomial xlv: default start works without beta_init (#943)" begin
    # The default beta start called an undefined `logit`, so a call without `beta_init`
    # threw UndefVarError before the optimiser ran. Only finiteness is asserted: the
    # optimiser path differs across platforms.
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    d = _xlv_v_data(:binomial, MersenneTwister(1000), 30)
    fit = GLLVModels._fit_phylo_binomial_xlv(d.Y, d.N, phy; K = 1, X_lv = d.X,
                                             iterations = 20)
    @test isfinite(fit.loglik)
    @test length(fit.beta) == phy.n_leaves
end

@testset "phylo xlv fitters: several starts leave a lower maximum behind (refs #1218)" begin
    # Two maxima in the direction of alpha_lv; the caller's start is next to the lower one.
    # Layout: (intercept, alpha_lv, loading, log sigma2_phy).
    f = x -> (x[1] - 1)^2 + 0.05 * (x[2]^2 - 4)^2 - 0.3 * x[2] + (x[3] - 0.5)^2 + 0.01 * (x[4] + 1)^2
    start = [0.9, -1.9, 0.5, -1.0]
    lower = GLLVModels._phylo_xlv_one_search(f, start, 1e-8, 200)
    @test lower.converged
    @test lower.theta[2] < 0
    best = GLLVModels._phylo_xlv_search(f, start, (2, 1, [0.0]); g_tol = 1e-8, iterations = 200)
    @test best.converged
    @test best.theta[2] > 0
    @test best.loglik > lower.loglik + 0.5
    @test best.starts == 3
    # An error at the caller's own start is not hidden; an error elsewhere is a failed point.
    @test_throws DomainError GLLVModels._phylo_xlv_search(x -> x[1] > 0 ? throw(DomainError(x[1])) : 0.0,
        [1.0, 0.0, 0.0], (1, 1, [0.0]); g_tol = 1e-8, iterations = 5)
end

@testset "phylo NB2 xlv: a far start no longer ends at a lower maximum (refs #1218)" begin
    # Fixed counts, so the data do not depend on the Julia version. From sigma2_phy = 1e8 the fitter
    # used to stop at -256.949 with `converged = true`; from 0.5 it reached -255.473.
    Y = [
        0 4 2 0 3 1 0 0 1 3 1 9 3 1 1 1 2 14 3 6 1 2 0 0 0 1 0 8 1 1;
        1 0 4 2 0 0 0 2 2 1 1 1 3 1 1 1 6 8 2 0 0 2 2 1 0 5 1 3 1 1;
        0 0 2 0 1 0 1 1 0 0 0 0 0 2 0 0 1 1 3 0 1 2 1 0 3 3 4 1 0 3;
        1 0 0 0 0 2 1 2 3 2 0 0 0 0 0 2 0 0 0 0 0 2 1 1 0 0 0 0 0 0;
        0 2 1 0 0 1 2 0 0 2 1 3 1 0 0 1 1 2 0 0 1 0 0 0 1 1 0 1 1 1;
        0 0 0 1 2 1 2 0 0 3 2 0 0 0 2 0 0 1 0 0 0 0 2 3 1 1 5 2 1 0]
    X = reshape(collect(range(-1.0, 1.0; length = 30)), 30, 1)
    d = (; Y, N = nothing, X, beta = [0.45, 0.21, -0.13, -0.19, 0.02, 0.14])
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    for s2 in (0.5, 1e8)
        fit, _ = _xlv_v_fit(:nb, d, phy; sigma2_init = s2)
        @test fit.loglik > -255.48
    end
end

@testset "phylo xlv fitters: a flat tail counts as converged, a slope does not (refs #1218)" begin
    # `sigma2_phy` running to zero: the objective levels off in the last coordinate.
    gain(f, x) = GLLVModels._phylo_xlv_stop_gain(f, x)
    tol = GLLVModels._PHYLO_XLV_GAIN_TOL
    @test gain(x -> (x[1] - 1)^2 + exp(x[2]), [1.0, -40.0]) <= tol
    # The same with a slope of rounding size and no curvature to divide it by.
    @test gain(x -> (x[1] - 1)^2 + 1e-8 * x[2], [1.0, -40.0]) <= tol
    # A slope that still brings something is not called converged, nor is a point off the minimum.
    @test gain(x -> (x[1] - 1)^2 + 1e-4 * x[2], [1.0, -40.0]) > tol
    @test gain(x -> (x[1] - 1)^2 + exp(x[2]), [1.0, -5.0]) > tol
    @test gain(x -> (x[1] - 1)^2 + exp(x[2]), [1.01, -40.0]) ≈ 1e-4 rtol = 1e-3
end

# The same relations for the Beta fitter, on the data sets of #1816. There it took over the
# verdict of its siblings; here all six fitters share the search of D-388, item 22 (refs #1218).
@testset "phylo xlv Beta fitter: converged implies a small gradient" begin
    phy = GLLVModels.augmented_phy(_XLV_V_TREE)
    p, n = phy.n_leaves, 20
    n_checked = 0
    n_settled = 0
    for seed in 1:6, s2 in (0.5, 1e8)
        rng = MersenneTwister(1000 * seed)
        X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
        beta = 0.3 .* randn(rng, p)
        Lam = reshape(0.4 .* randn(rng, p), p, 1)
        Z = X * [0.5] .+ 0.4 .* randn(rng, n)
        mu = 1 ./ (1 .+ exp.(-(beta .+ Lam * Z')))
        Y = [clamp(rand(rng, Beta(4 * mu[t, s], 4 * (1 - mu[t, s]))), 1e-3, 1 - 1e-3)
             for t in 1:p, s in 1:n]
        fit = GLLVModels._fit_phylo_beta_xlv(Y, phy; K = 1, X_lv = X, beta_init = beta,
                                             sigma2_phy_init = s2)
        nll = th -> GLLVModels._phylo_beta_xlv_nll_packed(th, Y, p, 1, phy, X; q_lv = 1)
        g = _xlv_v_gnorm(nll, fit.theta_packed)
        n_checked += 1
        n_settled += fit.stop_reason in (:converged, :boundary)
        fit.converged && @test g <= 0.05
        fit.converged && @test _xlv_v_left(nll, fit.theta_packed) <= 1e-4
        @test fit.converged == (fit.stop_reason === :converged)
        @test 1 <= fit.starts <= 3
        # The log-likelihood is the objective at the returned parameters.
        isfinite(fit.loglik) && @test isapprox(-fit.loglik, nll(fit.theta_packed); rtol = 1e-10)
    end
    @test n_checked == 12
    # The stall rule must not turn every fit into a failure. These data carry no phylogenetic
    # effect, so sigma2_phy ends at zero, which is reported as `:boundary` and not converged
    # (refs #1749); such a fit has finished its search.
    @test n_settled >= 1
end
