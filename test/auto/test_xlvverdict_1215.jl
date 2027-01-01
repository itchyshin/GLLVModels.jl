using GLLVModels, Test, Random, LinearAlgebra
using Distributions: Poisson, Categorical

# The #505 class: `_fit_phylo_poisson_xlv` and `_fit_phylo_ordinal_xlv` returned the
# raw `_fit_verdict(res)` flag, which also fires on a zero-length line-search step. Then
# Poisson seed 11 and ordinal seed 17, started at sigma2_phy_init = 1e8, reported
# `converged = true` at finite-difference gradients of 6.5 and 5e17. The assertion is the
# relation "converged implies a small gradient", never one seed's outcome, so it holds on
# either Julia version and either optimiser path.

const _XV15_TREE = "(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);"

function _xv15_gnorm(f, x; h = 1e-6)
    g = 0.0
    for i in eachindex(x)
        e = zeros(length(x)); e[i] = h
        g = max(g, abs(f(x + e) - f(x - e)) / (2h))
    end
    return g
end
_xv15_ok(g, nll) = isfinite(g) && g <= max(1e-6, GLLVModels._PHYLO_STALL_RTOL * max(1.0, abs(nll)))

function _xv15_fit(family, seed, s2, phy)
    p, n = phy.n_leaves, 30
    rng = MersenneTwister(1000 * seed)
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    beta = 0.3 .* randn(rng, p)
    Lam = reshape(0.4 .* randn(rng, p), p, 1)
    Z = X * [0.5] .+ 0.4 .* randn(rng, n)
    if family === :poisson
        eta = beta .+ Lam * Z'
        Y = [rand(rng, Poisson(exp(eta[t, s] + 1.0))) for t in 1:p, s in 1:n]
        fit = GLLVModels._fit_phylo_poisson_xlv(Y, phy; K = 1, X_lv = X, beta_init = beta,
                                                sigma2_phy_init = s2, iterations = 200)
        nll = th -> GLLVModels._phylo_poisson_xlv_nll_packed(th, Y, p, 1, phy, X;
                                                             q_lv = 1, maxiter = 80, tol = 1e-9)
    else
        tau = [-1.1, 0.05, 1.25]
        eta = Lam * Z'
        Y = Matrix{Int}(undef, p, n)
        for s in 1:n, t in 1:p
            pr = [GLLVModels._ord_prob(c, eta[t, s], tau, LogitLink()) for c in 1:4]
            Y[t, s] = rand(rng, Categorical(pr ./ sum(pr)))
        end
        fit = GLLVModels._fit_phylo_ordinal_xlv(Y, phy; K = 1, X_lv = X,
                                                sigma2_phy_init = s2, iterations = 200)
        nll = th -> begin
            v = try
                GLLVModels._phylo_ordinal_xlv_nll_packed(th, Y, p, 1, fit.C, phy, X;
                                                         q_lv = 1, maxiter = 80, tol = 1e-9)
            catch
                1e12
            end
            isfinite(v) ? v : 1e12
        end
    end
    return fit, nll
end

@testset "phylo xlv Poisson and ordinal fitters: converged implies a small gradient" begin
    phy = GLLVModels.augmented_phy(_XV15_TREE)
    n_checked = 0
    n_finished = 0
    for (family, seed) in ((:poisson, 11), (:ordinal, 17)), s2 in (1e8, 0.5)
        fit, nll = _xv15_fit(family, seed, s2, phy)
        g = _xv15_gnorm(nll, fit.theta_packed)
        n_checked += 1
        # A good stop with the phylogenetic variance at zero has status :boundary (#1645).
        finished = fit.convergence.optimizer_finished
        n_finished += finished
        fit.converged && @test finished
        finished && @test _xv15_ok(g, -fit.loglik)
        # The verdict changes the flag only: the log-likelihood is the objective at the
        # returned parameters.
        isfinite(fit.loglik) && @test isapprox(-fit.loglik, nll(fit.theta_packed); rtol = 1e-10)
    end
    @test n_checked == 4
    # The stall rule must not turn every fit into a failure.
    @test n_finished >= 1
end
