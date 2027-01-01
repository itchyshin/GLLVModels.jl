# `fit_phylo_latent_poisson_gllvm`: multi-trait Poisson phylogenetic latent-factor
# model, the Julia twin of gllvmTMB's `phylo_latent(species, d = K, unique = FALSE)`
# with `family = poisson()` (scorecard row `str_phylo_latent_poisson`).
#
# Model (traits t = 1..T, observations o with species label sp(o)):
#
#     g_k        ~ N(0, A)   independently over k = 1..K, A the unit-height
#                            (correlation-form) tree covariance over tips
#     eta[t, o]  = beta[t] + sum_k Lambda[t, k] * g_k[sp(o)]
#     Y[t, o]    ~ Poisson(exp(eta[t, o]))
#
# The phylogenetic scale is absorbed by `Lambda` (as in R), so the identified
# summary is the rotation-free trait covariance `Sigma_phy = Lambda * Lambda'`
# (implied covariance `Sigma_phy (x) A`). The fields g_k are integrated out by a
# joint Laplace approximation over the augmented, root-dropped tree nodes with the
# same sparse precision `Q` the Gaussian twin uses (`_phylo_latent_tree_precision`):
#
#     log p(Y) ~= q(g_hat) + (K/2) logdet Q - (1/2) logdet H,
#     q(g)  = -(1/2) sum_k g_k' Q g_k + sum_{t,o} log Pois(Y[t,o]; exp(eta[t,o])),
#     H     = Q (x) I_K + data Fisher blocks (exact: the log link is canonical),
#
# with g stacked node by node (the K fields of a node are adjacent).
#
# v1 scope: Poisson, log link only; no X_lv, no unique term, no covariates, no
# missing cells. This is distinct from the internal S1 proof in
# `phylo_poisson_xlv.jl`, whose phylogenetic term is a per-row random intercept.

using LinearAlgebra
using SparseArrays

"""
    PhyloLatentPoissonFit

Result of [`fit_phylo_latent_poisson_gllvm`](@ref). Fields: `beta` (length-`T`
trait intercepts), `Lambda` (`T x d` lower-triangular loadings, signed diagonal),
`Sigma_phy = Lambda * Lambda'` (rotation- and sign-free), `loglik` (Laplace
marginal), `converged`, `iterations`, `d`, `parameters` (packed
`[beta; pack_lambda(Lambda)]`), `species` (observation labels) and `tip_labels`.
"""
struct PhyloLatentPoissonFit
    beta::Vector{Float64}
    Lambda::Matrix{Float64}
    Sigma_phy::Matrix{Float64}
    loglik::Float64
    converged::Bool
    iterations::Int
    d::Int
    parameters::Vector{Float64}
    species::Vector{String}
    tip_labels::Vector{String}
end

StatsAPI.loglikelihood(fit::PhyloLatentPoissonFit) = fit.loglik
StatsAPI.coef(fit::PhyloLatentPoissonFit) = copy(fit.parameters)
StatsAPI.dof(fit::PhyloLatentPoissonFit) = length(fit.parameters)
# Each trait contributes one count per observation, including repeated tips.
StatsAPI.nobs(fit::PhyloLatentPoissonFit) = length(fit.beta) * length(fit.species)

# Joint log posterior q(g) (up to the constant absorbed by the Laplace formula).
function _plp_logpost(Y, beta, Lambda, QK, node_of_obs, g)
    T, n = size(Y)
    K = size(Lambda, 2)
    q = -0.5 * dot(g, QK * g)
    @inbounds for o in 1:n
        base = (node_of_obs[o] - 1) * K
        for t in 1:T
            eta = beta[t]
            for k in 1:K
                eta += Lambda[t, k] * g[base + k]
            end
            q += _glm_logpdf(Poisson(), exp(_clamp_eta(eta)), 1, Y[t, o])
        end
    end
    return q
end

# Gradient and Hessian of -q... returned as (score of q, Hessian of -q).
function _plp_grad_hessian(Y, beta, Lambda, QK, node_of_obs, g)
    T, n = size(Y)
    K = size(Lambda, 2)
    grad = -(QK * g)
    I_ = Int[]; J_ = Int[]; V_ = Float64[]
    block = zeros(K, K)
    @inbounds for o in 1:n
        base = (node_of_obs[o] - 1) * K
        fill!(block, 0.0)
        for t in 1:T
            eta = beta[t]
            for k in 1:K
                eta += Lambda[t, k] * g[base + k]
            end
            mu = exp(_clamp_eta(eta))
            score = Y[t, o] - mu
            for k in 1:K
                grad[base + k] += Lambda[t, k] * score
                for j in 1:K
                    block[k, j] += mu * Lambda[t, k] * Lambda[t, j]
                end
            end
        end
        for k in 1:K, j in 1:K
            push!(I_, base + k); push!(J_, base + j); push!(V_, block[k, j])
        end
    end
    m = length(g)
    H = QK + sparse(I_, J_, V_, m, m)
    return grad, H
end

function _plp_mode(Y, beta, Lambda, QK, node_of_obs; maxiter::Integer = 100,
        tol::Real = 1e-10)
    m = size(QK, 1)
    g = zeros(Float64, m)
    for _ in 1:maxiter
        grad, H = _plp_grad_hessian(Y, beta, Lambda, QK, node_of_obs, g)
        F = cholesky(Symmetric(H); check = false)
        issuccess(F) || return nothing, nothing
        delta = F \ grad
        all(isfinite, delta) || return nothing, nothing
        q0 = _plp_logpost(Y, beta, Lambda, QK, node_of_obs, g)
        step = 1.0
        accepted = false
        for _half in 1:30
            g_trial = g .+ step .* delta
            q1 = _plp_logpost(Y, beta, Lambda, QK, node_of_obs, g_trial)
            # At the mode a Newton step changes q by less than its rounding error,
            # so a strict q1 >= q0 can reject every halving (refs #1658).
            if isfinite(q1) && q1 >= q0 - 1e-12 * (1 + abs(q0))
                g = g_trial
                accepted = true
                break
            end
            step *= 0.5
        end
        accepted || return nothing, nothing
        if step * maximum(abs, delta) < tol
            _, H = _plp_grad_hessian(Y, beta, Lambda, QK, node_of_obs, g)
            F = cholesky(Symmetric(H); check = false)
            issuccess(F) || return nothing, nothing
            return g, F
        end
    end
    return nothing, nothing   # not at the mode: a Laplace value would depend on maxiter
end

# Laplace marginal log-likelihood at (beta, Lambda). `Q` is the unit-height tree
# precision over the root-dropped augmented nodes; `node_of_obs[o]` is the
# augmented index of observation o's tip.
function _plp_marginal_loglik(Y, beta, Lambda, Q, logdetQ, node_of_obs;
        maxiter::Integer = 100, tol::Real = 1e-10)
    K = size(Lambda, 2)
    QK = kron(Q, sparse(1.0I, K, K))
    g, F = _plp_mode(Y, beta, Lambda, QK, node_of_obs; maxiter = maxiter, tol = tol)
    g === nothing && return -Inf
    q = _plp_logpost(Y, beta, Lambda, QK, node_of_obs, g)
    return q + 0.5 * K * logdetQ - 0.5 * logdet(F)
end

function _plp_unpack(theta::AbstractVector, T::Integer, d::Integer)
    return theta[1:T], unpack_lambda(@view(theta[(T + 1):end]), T, d)
end

# Loadings start taken from the data: rank-d SVD of the centred log species means, rotated
# to the lower-triangular form that `pack_lambda` stores.
function _plp_start_loadings(Y, node_of_obs, d)
    nodes = Base.unique(node_of_obs)
    M = zeros(size(Y, 1), length(nodes))
    for (j, s) in enumerate(nodes)
        obs = findall(==(s), node_of_obs)
        M[:, j] = log.(vec(sum(@view(Y[:, obs]); dims = 2)) ./ length(obs) .+ 0.5)
    end
    M .-= sum(M; dims = 2) ./ length(nodes)
    F = svd(M)
    r = min(d, length(F.S))
    L = zeros(size(Y, 1), d)
    L[:, 1:r] = F.U[:, 1:r] .* transpose(F.S[1:r]) ./ sqrt(length(nodes))
    return pack_lambda(_lower_triangular_loadings(L))
end

"""
    fit_phylo_latent_poisson_gllvm(Y, species; d = nothing, num_lv = nothing, tree,
                                   start = nothing, g_tol = 1e-5, iterations = 400,
                                   newton_maxiter = 100, newton_tol = 1e-10) -> PhyloLatentPoissonFit

Fit the multi-trait Poisson phylogenetic latent-factor model of gllvmTMB's
`phylo_latent(species, d = d, tree = tree, unique = FALSE)` with
`family = poisson()`:

    Y[t, o] ~ Poisson(exp(beta[t] + sum_k Lambda[t, k] * g_k[species(o)])),
    g_k ~ N(0, A) independently over k,

with `A` the unit-height phylogenetic correlation matrix of `tree` (a Newick
string or an `AugmentedPhy`; ultrametric, as for [`fit_phylo_latent_gllvm`](@ref)).
`Y` is traits x observations of non-negative integer counts and `species[o]`
labels observation `o`; species are matched to tips by label. The fields `g_k`
are integrated out by a joint Laplace approximation over the augmented tree
nodes (sparse Cholesky). Only the rotation-free `Sigma_phy = Lambda * Lambda'`
is identified: for `d > 1` the lower-triangular form fixes the rotation, but the
sign of each loading column stays arbitrary. Compare fits on `loglik`, `beta` and
`Sigma_phy`.

Set the latent rank with `d` or `num_lv` (default 1, maximum number of traits `T`).
If supplied together, the two integers must agree. `iterations` is a non-negative
integer, `newton_maxiter` a positive one, and both tolerances must be finite and positive.
`tree` is required. `start` is an optional finite packed vector `[beta; pack_lambda(Lambda)]` of length `T + rr_theta_len(T, d)`
(default: two starts, both with `beta` at the log mean counts, one with `init_theta_rr`
loadings and one with loadings from the log species means; the fit with the higher
`loglik` is returned, which can still be a lower optimum, so on difficult data also try
other values of `start`); `g_tol` (finite, positive) and
`iterations` are the L-BFGS gradient tolerance and iteration cap; `newton_maxiter`
(default 100) and `newton_tol` (default 1e-10) control the inner Newton search for the
field mode. A fit whose inner Newton search fails at some `theta` scores that `theta`
as a very poor value rather than erroring. Observed species must all be tips of `tree`
(`ArgumentError` otherwise); tree tips with no observation are allowed.

This is the Poisson, log-link, no-covariate, no-unique-term v1: it is a separate
function from the Gaussian [`fit_phylo_latent_gllvm`](@ref) (whose signature is
unchanged). Optimisation uses L-BFGS with finite-difference gradients, because
the sparse Cholesky does not accept automatic-differentiation numbers.
"""
function fit_phylo_latent_poisson_gllvm(Y::AbstractMatrix, species::AbstractVector;
        d = nothing, num_lv = nothing, tree = nothing, start = nothing, g_tol = 1e-5,
        iterations = 400, newton_maxiter = 100, newton_tol = 1e-10)
    tree === nothing && throw(ArgumentError(
        "fit_phylo_latent_poisson_gllvm needs tree = (Newick string or AugmentedPhy)."))
    T, n = size(Y)
    T > 0 && n > 0 || throw(ArgumentError("Y must have at least one trait and observation"))
    for (name, rank) in ((:d, d), (:num_lv, num_lv))
        rank === nothing && continue
        rank isa Integer && !(rank isa Bool) && rank >= 1 ||
            throw(ArgumentError("$name must be a positive integer"))
        rank <= T || throw(ArgumentError(
            "$name = $rank exceeds the number of traits ($T); the latent rank must satisfy d <= n_traits."))
    end
    if d !== nothing && num_lv !== nothing && d != num_lv
        throw(ArgumentError("d = $d and num_lv = $num_lv must agree"))
    end
    d = Int(something(d, num_lv, 1))
    length(species) == n || throw(DimensionMismatch(
        "species has length $(length(species)); Y has $n observations (columns)"))
    # `iterations = 0` evaluates the log-likelihood at the start.
    for (name, limit, low) in ((:iterations, iterations, 0), (:newton_maxiter, newton_maxiter, 1))
        limit isa Integer && !(limit isa Bool) && low <= limit <= typemax(Int) ||
            throw(ArgumentError("$name must be an integer of at least $low representable as Int"))
    end
    for (name, tol) in ((:g_tol, g_tol), (:newton_tol, newton_tol))
        tol isa Real && !(tol isa Bool) && 0 < Float64(tol) < Inf ||
            throw(ArgumentError("$name must be finite and positive"))
    end
    if start !== nothing
        start = collect(start)          # a tuple or generator is a start too
        expected = T + rr_theta_len(T, d)
        start isa AbstractVector && length(start) == expected ||
            throw(ArgumentError("start must have length $expected = T + rr_theta_len(T, d)"))
        all(x -> x isa Real && isfinite(Float64(x)), start) ||
            throw(ArgumentError("start must contain only finite real values"))
    end
    for (i, y) in pairs(Y)
        _in_support(:count, y, nothing) && isfinite(Float64(y)) || throw(ArgumentError(
            "Y must contain finite non-negative integer counts, got $y at $i"))
    end
    return _plp_fit(Matrix{Float64}(Y), species, tree, d,
                    isnothing(start) ? nothing : collect(Float64, start),
                    Float64(g_tol), Int(iterations), Int(newton_maxiter), Float64(newton_tol))
end

# Keep the optimiser specialised on normalised inputs only.
function _plp_fit(Yc, species, tree, d, start, g_tol, iterations, newton_maxiter, newton_tol)
    T, n = size(Yc)
    obs_labels = String[string(s) for s in species]
    observed = sort(Base.unique(obs_labels))
    phy, tip_names = _phylo_latent_tree_precision(tree)
    _phylo_latent_coverage(observed, tip_names, observed, "phylo_tree tip labels")
    tip_position = Dict(l => i for (i, l) in enumerate(tip_names))
    node_of_obs = [phy.species_aug_id[tip_position[l]] for l in obs_labels]
    Q = phy.Q
    cholQ = cholesky(Symmetric(Q))
    logdetQ = logdet(cholQ)

    # `Lambda = 0` is always a stationary point and lower optima exist, so the default is
    # two starts: a fixed one and one from the data. The better optimum is kept.
    starts = if start === nothing
        beta0 = [log(max(sum(@view Yc[t, :]) / n + 0.25, 1e-4)) for t in 1:T]
        [vcat(beta0, init_theta_rr(T, d)),
         vcat(beta0, _plp_start_loadings(Yc, node_of_obs, d))]
    else
        [start]
    end

    nll = function (theta)
        beta, Lambda = _plp_unpack(theta, T, d)
        ll = _plp_marginal_loglik(Yc, beta, Lambda, Q, logdetQ, node_of_obs;
                                  maxiter = newton_maxiter, tol = newton_tol)
        return isfinite(ll) ? -ll : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    runs = [Optim.optimize(nll, theta0, ls,
                           Optim.Options(g_tol = g_tol, iterations = iterations);
                           autodiff = :finite) for theta0 in starts]
    res = runs[1]
    for run in runs[2:end]          # a difference under 1e-6 is a tie: keep the first
        Optim.minimum(run) < Optim.minimum(res) - 1e-6 && (res = run)
    end
    theta_hat = collect(Optim.minimizer(res))
    beta_hat, Lambda_hat = _plp_unpack(theta_hat, T, d)
    verdict = _fit_verdict(res)
    Lambda_m = Matrix{Float64}(Lambda_hat)
    return PhyloLatentPoissonFit(collect(Float64, beta_hat), Lambda_m,
        Lambda_m * transpose(Lambda_m), verdict[1], verdict[2], verdict[3], Int(d),
        theta_hat, obs_labels, tip_names)
end
