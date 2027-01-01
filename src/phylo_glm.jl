# Phylogenetic GLLVM for non-Gaussian families — joint Laplace over the augmented
# sparse phylogenetic precision (issue #61, the "make it exist" half).
#
# Model (p species = tree leaves, n sites): a shared intercept α and shared covariate
# coefficients γ, plus a phylogenetic random intercept a_t for each species t,
# correlated across species by the tree (#980):
#
#     u ~ N(0, (Q_cond/σ²_phy)⁻¹)   on the (2p−2) non-root tree nodes
#     a_t = u[leaf_pos[t]]          species effect (S = leaf selector)
#     η_{ts} = α + x_{ts}ᵀγ + a_t   (a_t is shared across all sites s of species t)
#     y_{ts} ~ Family(linkinv(η_{ts}))
#
# Q_cond is `phy.Q_topology` with the root row/col dropped (PD), exactly the sparse
# precision the Gaussian phylo path uses (likelihood_sparse_phy.jl). The marginal is
# a joint Laplace over u — the same sparse-GMRF construction as the SPDE-latent model
# (spde_latent.jl), here with the leaf-selector "projector" and the per-species effect
# shared across sites:
#
#   * mode û by Fisher-scoring Newton, H = Q + Sᵀ diag(W_tot) S  (sparse),
#     W_tot[t] = Σ_s weight_{ts};  score scattered to leaf positions, Σ over sites;
#   * log p(Y) ≈ ℓ(û) − ½ ûᵀQû + ½ logdet Q − ½ logdet H.
#
# This is the WORKING fit (CHOLMOD sparse Cholesky, finite-difference outer gradient,
# like fit_spde_latent_gllvm). The O(p) Takahashi-selected-inverse analytic gradient
# (issue #61's optimisation) and ADEMP/benchmarking remain the runtime-session piece —
# CHOLMOD blocks the ForwardDiff route that made the iid-latent gradients easy.
#
# Verification anchors (no runtime): σ²_phy → 0 reduces to the independent-family
# marginal; and the augmented-state marginal equals the dense Σ_a = σ²_phy·S Q_cond⁻¹ Sᵀ
# joint Laplace (internal nodes marginalised exactly), checked in the tests.

using SparseArrays
using LinearAlgebra

# Leaf positions in the (2p−2)-vector of non-root nodes (root row/col dropped).
function _phylo_leaf_pos(phy::AugmentedPhy)
    p = phy.n_leaves
    leaf_pos = Vector{Int}(undef, p)
    @inbounds for t in 1:p
        lp = phy.leaf_indices[t]
        phy.root_index < lp && (lp -= 1)
        leaf_pos[t] = lp
    end
    return leaf_pos
end

# Q_cond (root-dropped topology precision) and the leaf positions.
function _phylo_qcond(phy::AugmentedPhy)
    keep = filter(i -> i != phy.root_index, 1:phy.n_total)
    Q_cond = phy.Q_topology[keep, keep]
    return Q_cond, _phylo_leaf_pos(phy)
end

# Fisher-scoring mode of u (length n_block) for the phylo random effect, given the
# sparse prior precision Q and leaf positions. Returns (û, cholH) or (nothing, nothing).
# `η0` is the p×n matrix of the fixed part of the linear predictor.
function _phylo_glm_mode(family, Y, N, η0, link, Q, leaf_pos, n_block;
                         maxiter::Integer = 50, tol::Real = 1e-9)
    p, n = size(Y)
    u = zeros(n_block)
    # Log-posterior of u up to a constant, with the clamps the caller applies.
    function logpost(v)
        ηv = _clamp_eta.(Ref(link), η0 .+ view(v, leaf_pos))
        μv = _clamp_mu.(Ref(family), linkinv.(Ref(link), ηv))
        acc = 0.0
        for t in 1:p, s in 1:n
            acc += _glm_logpdf(family, μv[t, s], N[t, s], Y[t, s])
        end
        return acc - 0.5 * dot(v, Q * v)
    end
    f = logpost(u)
    # A full Fisher step from `η0` far below the data overshoots into the η clamp,
    # where the clamped score pulls `u` back by about one unit per iteration: the
    # loop then ends at `maxiter` thousands of units from the mode and the caller
    # returned that point's value (about -5e14) as the Laplace marginal. Halve the
    # step until the log-posterior does not decrease. Full steps are still taken
    # wherever they take the search uphill. A search that already converged gives the
    # same result, but not always by the same steps: a step that went downhill on the
    # way to the mode is now halved.
    damp = isfinite(f)
    local cholH
    for _ in 1:maxiter
        a = u[leaf_pos]                              # length p species effects
        η = _clamp_eta.(Ref(link), η0 .+ a)
        μ = _clamp_mu.(Ref(family), linkinv.(Ref(link), η))
        me = mu_eta.(Ref(link), η)
        s_tot = zeros(p); W_tot = zeros(p)
        @inbounds for t in 1:p, s in 1:n
            s_tot[t] += _glm_score(family, μ[t, s], N[t, s], me[t, s], Y[t, s])
            W_tot[t] += _glm_weight(family, μ[t, s], N[t, s], me[t, s])
        end
        sv = zeros(n_block); sv[leaf_pos] .= s_tot
        grad = sv .- Q * u
        H = Q + sparse(leaf_pos, leaf_pos, W_tot, n_block, n_block)
        try
            cholH = cholesky(Symmetric(H))
        catch caught_err
            caught_err isa InterruptException && rethrow()
            return nothing, nothing
        end
        Δ = cholH \ grad
        all(isfinite, Δ) || return nothing, nothing
        step = 1.0
        if damp
            slack = 1e-10 * (1 + abs(f))
            f_new = logpost(u .+ Δ)
            halvings = 0
            while !(isfinite(f_new) && f_new >= f - slack) && halvings < 60
                step /= 2
                halvings += 1
                f_new = logpost(u .+ step .* Δ)
            end
            (isfinite(f_new) && f_new >= f - slack) || break
            f = f_new
        end
        u .+= step .* Δ
        step * maximum(abs, Δ) < tol && break
    end
    return u, cholH
end

"""
    phylo_glm_marginal_loglik(family, Y, N, β, σ²_phy, phy; offset=nothing, link,
                              maxiter=50, tol=1e-9)

Laplace marginal log-likelihood of a GLM with a phylogenetic random intercept
(`η_{ts} = β_t + offset_{ts} + a_t`, `a ~ N(0, σ²_phy Σ_phy)`), evaluated over the
augmented sparse precision of `phy::AugmentedPhy`. `Y`, `N` are p×n response /
trial-count matrices (p = `phy.n_leaves`), `β` a length-p vector of fixed intercepts,
`offset` an optional p×n matrix added to the linear predictor, `σ²_phy` the
phylogenetic variance, `family` a `Distributions` marker, `link` a `Link`.

The model [`fit_phylo_glm`](@ref) fits has one shared intercept: pass
`fill(α, p)` as `β`, and the covariate part `x_{ts}ᵀγ` as `offset`.

Returns `ℓ(û) − ½ûᵀQû + ½logdet Q − ½logdet H` with `Q = Q_cond/σ²_phy` and the joint
mode `û` over the tree nodes. Sparse CHOLMOD throughout; `-Inf` on a non-SPD step.
"""
function phylo_glm_marginal_loglik(family, Y::AbstractMatrix, N::AbstractMatrix,
        β::AbstractVector, σ²_phy::Real, phy::AugmentedPhy;
        offset::Union{Nothing,AbstractMatrix} = nothing,
        link::Link = default_link(family),
        # Paired with `_phylo_gamma_xlv_marginal_loglik`:
        # `test/test_phylo_gamma_xlv.jl:116` pins the two equal at atol 1e-7, so
        # the two kernels must take the SAME curvature. Both now do — this one
        # via the family default, its partner via the same call. Briefly pinned
        # to `:fisher` while only this side had the contract; unpinned once the
        # partner moved, which is the "they must move together" constraint the
        # audit identified.
        hessian::Symbol = _default_hessian(family, link),
        maxiter::Integer = 50, tol::Real = 1e-9)
    (hessian === :fisher || hessian === :observed) || throw(ArgumentError(
        "hessian must be :fisher or :observed; got :$hessian"))
    p, n = size(Y)
    p == phy.n_leaves || throw(ArgumentError("size(Y,1)=$p must equal phy.n_leaves=$(phy.n_leaves)"))
    # The mode search and the log-likelihood loop read N[t, s] and β[t] under
    # @inbounds, so a short N or β was an out-of-bounds read, not an error.
    size(N) == size(Y) || throw(ArgumentError(
        "N must have the same size as Y $(size(Y)); got $(size(N))"))
    length(β) == p || throw(ArgumentError(
        "length(β)=$(length(β)) must equal the number of species p=$p"))
    (offset === nothing || size(offset) == size(Y)) || throw(ArgumentError(
        "offset must have the same size as Y $(size(Y)); got $(size(offset))"))
    σ²_phy > 0 || return -Inf
    η0 = repeat(float.(β), 1, n)
    offset === nothing || (η0 = η0 .+ offset)
    Q_cond, leaf_pos = _phylo_qcond(phy)
    n_block = size(Q_cond, 1)
    Q = Q_cond ./ float(σ²_phy)
    local cholQ
    try
        cholQ = cholesky(Symmetric(Q))
    catch caught_err
        caught_err isa InterruptException && rethrow()
        return -Inf
    end
    û, cholH = _phylo_glm_mode(family, Y, N, η0, link, Q, leaf_pos, n_block;
                               maxiter = maxiter, tol = tol)
    û === nothing && return -Inf

    a = û[leaf_pos]
    η = _clamp_eta.(Ref(link), η0 .+ a)
    μ = _clamp_mu.(Ref(family), linkinv.(Ref(link), η))
    ℓ = 0.0
    @inbounds for t in 1:p, s in 1:n
        ℓ += _glm_logpdf(family, μ[t, s], N[t, s], Y[t, s])
    end
    quad = 0.5 * dot(û, Q * û)

    # Role separation. `_phylo_glm_mode` returns the Cholesky of the FISHER
    # Hessian from its final Newton step, and that same factorisation was reused
    # for the log-det — one object, two roles, which is the defect this
    # programme exists to fix. The Newton step wants Fisher (SPD by
    # construction); the log-det must be observed to match TMB.
    #
    # On the observed branch, rebuild H = Q + diag(W_obs) at the ALREADY-
    # CONVERGED mode and factorise separately: one extra Cholesky, on that
    # branch only, with the mode search untouched. Same treatment as
    # `coevolution_glm.jl`.
    cholL = cholH
    if hessian === :observed && !_glm_weight_matches_observed(family, link)
        me_h = mu_eta.(Ref(link), η)
        Wobs = zeros(p)
        @inbounds for t in 1:p, s in 1:n
            Wobs[t] += _glm_obs_weight(family, μ[t, s], N[t, s], me_h[t, s], Y[t, s],
                                       link, η[t, s])
        end
        Hobs = Q + sparse(leaf_pos, leaf_pos, Wobs, n_block, n_block)
        # The observed weight may be negative, so H is no longer SPD by
        # construction: fail to -Inf rather than return a meaningless log-det.
        cholL = try
            cholesky(Symmetric(Hobs))
        catch caught_err
            caught_err isa InterruptException && rethrow()
            return -Inf
        end
    end
    return ℓ - quad + 0.5 * logdet(cholQ) - 0.5 * logdet(cholL)
end

# ---------------------------------------------------------------------------
# Fit driver.
# ---------------------------------------------------------------------------

"""
    PhyloGLMFit

Result of [`fit_phylo_glm`](@ref): the species values `β` (length p, the shared
intercept plus each species' estimated tree effect), the phylogenetic variance
`σ²_phy`, the estimated `dispersion` (σ² / r for the dispersion families, `NaN`
otherwise), the `link` and `family`, the maximised Laplace `loglik`, the `converged`
flag, the `iterations`, a `convergence` record, the shared intercept `α` and the
shared covariate coefficients `γ` (empty without `X`).

The tree effect of the species (its conditional mode) is `fit.β .- fit.α`.
`coef(fit)` returns `β`, as before #980; read `γ` from `fit.γ`. `β` does
not include the covariate part: the linear predictor of species `t` at site `s` is
`fit.β[t] + dot(X[t, s, :], fit.γ)`.

When `σ²_phy` ended at zero, `converged` is `false`, `convergence.status` is
`:boundary` and `convergence.boundary_params` is `["σ²_phy"]`; the estimates are kept.
"""
struct PhyloGLMFit
    β::Vector{Float64}
    σ²_phy::Float64
    dispersion::Float64
    link::Link
    family::Any
    loglik::Float64
    converged::Bool
    iterations::Int
    convergence::FitConvergence
    α::Float64
    γ::Vector{Float64}
end

# A record built from the fields it had before #980 has no shared intercept (`α = NaN`)
# and no covariate coefficients.
function PhyloGLMFit(β::AbstractVector, σ²_phy::Real, dispersion::Real,
        link::Link, family, loglik::Real, converged::Bool, iterations::Integer,
        convergence::FitConvergence = _fit_unavailable_convergence(loglik))
    return PhyloGLMFit(Vector{Float64}(β), Float64(σ²_phy), Float64(dispersion),
        link, family, Float64(loglik), converged, Int(iterations), convergence,
        NaN, Float64[])
end

function Base.show(io::IO, f::PhyloGLMFit)
    print(io, "PhyloGLMFit(p=", length(f.β), ", family=", nameof(typeof(f.family)),
          isnan(f.α) ? "" : ", α=$(round(f.α; sigdigits = 4))",
          isempty(f.γ) ? "" : ", γ=$(round.(f.γ; sigdigits = 4))",
          ", σ²_phy=", round(f.σ²_phy; sigdigits = 4),
          isnan(f.dispersion) ? "" : ", dispersion=$(round(f.dispersion; sigdigits = 4))",
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" :
              (f.convergence.status === :boundary ? ", NOT CONVERGED (boundary σ²_phy)" :
                                                    ", NOT CONVERGED"), ")")
end

"""
    fit_phylo_glm(Y, phy; X=nothing, family=Poisson(), link=default_link(family),
                  N=nothing, σ²_phy_init=1.0, g_tol=1e-5, iterations=300,
                  newton_maxiter=50, newton_tol=1e-9) -> PhyloGLMFit

Fit a phylogenetic generalised linear mixed model to a p×n response matrix `Y`
(species × sites, p = `phy.n_leaves`):

    η_{ts} = α + x_{ts}ᵀγ + a_t,     a ~ N(0, σ²_phy Σ_phy)

`α` is one intercept shared by all species, `γ` are covariate coefficients shared by
all species, and `a_t` is the effect of species `t`, correlated across species by the
tree. `X` is an optional `(p, n, q)` covariate array. Do not put a column of ones in
`X`: the intercept is always fitted, and a design that is not of full column rank
with it is refused with an `ArgumentError`.

The fit maximises the augmented-state Laplace marginal
([`phylo_glm_marginal_loglik`](@ref)) by L-BFGS over `α`, `γ`, `σ²_phy` (on the log
scale) and a dispersion parameter for the dispersion families, with a
finite-difference outer gradient (the sparse-Cholesky marginal is not AD-friendly).
The optimiser works on centred and scaled columns of `X` (so `g_tol` applies on that
scale), and `α` and `γ` are reported for `X` as supplied.
The result reports the species values `β = α + â` (see [`PhyloGLMFit`](@ref)).

`gllvmTMB` fits the same model for one response with
`value ~ 1 + x + phylo_indep(0 + trait | species, common = TRUE)`; `σ²_phy` is on the
same scale for a tree of height 1.

Before #980 every species had its own free intercept, which took up the whole species
effect, so `σ²_phy` was almost always estimated at zero.

When the phylogenetic variance ends at zero (a species effect with a standard
deviation below 0.001 at the tips), the estimates are kept, a warning says so, and
`converged` is `false` with `convergence.status = :boundary`.
"""
function fit_phylo_glm(Y::AbstractMatrix, phy::AugmentedPhy; mask = nothing,
        X::Union{Nothing,AbstractArray{<:Real,3}} = nothing,
        family = Poisson(), link::Link = default_link(family),
        N = nothing, σ²_phy_init::Real = 1.0,
        g_tol::Real = 1e-5, iterations::Integer = 300,
        newton_maxiter::Integer = 50, newton_tol::Real = 1e-9)
    _refuse_mask_route("fit_phylo_glm", mask, Y)
    p, n = size(Y)
    family isa Binomial &&
        _validate_binomial_family_trials(family, Y; N = N, caller = "fit_phylo_glm")
    p == phy.n_leaves || throw(ArgumentError("size(Y,1)=$p must equal phy.n_leaves=$(phy.n_leaves)"))
    n >= 1 || throw(ArgumentError("fit_phylo_glm: Y has no site columns"))
    if N !== nothing
        (N isa AbstractMatrix && size(N) == size(Y)) || throw(ArgumentError(
            "fit_phylo_glm: N must be a matrix of the same size as Y $(size(Y)); got " *
            (N isa AbstractArray ? "size $(size(N))" : "a $(typeof(N))")))
    end
    (isfinite(σ²_phy_init) && σ²_phy_init > 0) || throw(ArgumentError(
        "fit_phylo_glm: σ²_phy_init must be finite and positive; got $(σ²_phy_init)"))
    Ntr = N === nothing ? ones(eltype(Y), p, n) : N
    _refuse_identity_link("fit_phylo_glm", family, link)
    _check_family_response_support(family, Y, nothing; caller = "fit_phylo_glm", N = Ntr)
    nd = _spde_disp_len(family)

    q = X === nothing ? 0 : size(X, 3)
    if X !== nothing
        (size(X, 1) == p && size(X, 2) == n) || throw(ArgumentError(
            "fit_phylo_glm: X must be (p, n, q) = ($p, $n, q); got size $(size(X))"))
        all(isfinite, X) || throw(ArgumentError("fit_phylo_glm: X must be finite"))
    end
    Xm = X === nothing ? zeros(p * n, 0) : Matrix{Float64}(reshape(X, p * n, q))
    # Optimise on centred and scaled columns, so that the fit does not depend on the
    # units or origin of X: the finite-difference gradient stalls on raw large values.
    # With one shared intercept this is an exact reparametrisation. A column that is
    # constant to rounding becomes zero, which the rank check refuses.
    Xc, Xs = zeros(q), ones(q)
    for k in 1:q
        x = view(Xm, :, k)
        c = sum(x) / length(x)
        s = norm(x .- c) / sqrt(length(x))
        Xc[k] = c
        s > 1e-12 * maximum(abs, x) ? (Xs[k] = s; x .= (x .- c) ./ s) : (x .= 0)
    end
    D = hcat(ones(p * n), Xm)                          # intercept, then covariates
    rank(D) == q + 1 || throw(ArgumentError(
        "fit_phylo_glm: the columns of X, together with the shared intercept, are not " *
        "linearly independent; drop constant or redundant columns of X"))

    # Warm start: least squares of the link-scale responses on the shared design.
    z = [linkfun(link, _ws_mean(family, Y[t, s], Ntr[t, s])) for t in 1:p, s in 1:n]
    b0 = D \ vec(z)
    θ0 = vcat(b0, log(float(σ²_phy_init)), _spde_disp_init(family, Y))
    zero_β = zeros(p)

    function negll(θ)
        α = θ[1]; σ²_phy = exp(θ[q + 2])
        η0 = reshape(α .+ Xm * θ[2:(q + 1)], p, n)
        fam = _spde_make_family(family, view(θ, (q + 3):(q + 2 + nd)))
        v = try
            -phylo_glm_marginal_loglik(fam, Y, Ntr, zero_β, σ²_phy, phy; offset = η0,
                                       link = link, maxiter = newton_maxiter, tol = newton_tol)
        catch caught_err
            caught_err isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end

    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls,
                         Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    γstd = θ̂[2:(q + 1)]
    ηfix = reshape(θ̂[1] .+ Xm * γstd, p, n)            # α + x'γ
    γ̂ = γstd ./ Xs                                     # back on the scale of X
    α̂ = θ̂[1] - dot(Xc, γ̂)
    σ²_phŷ = exp(θ̂[q + 2])
    θdisp = θ̂[(q + 3):(q + 2 + nd)]
    disp = _spde_disp_value(family, θdisp)
    loglik, conv0, iters = _fit_verdict(res)
    gate = _phylo_zero_variance_verdict("fit_phylo_glm", σ²_phŷ, phy, loglik, conv0,
        Optim.g_residual(res); reference = family isa Normal ? disp : 1.0)

    # Species values: the shared intercept plus the conditional mode of the tree effect.
    Q_cond, leaf_pos = _phylo_qcond(phy)
    û, _ = _phylo_glm_mode(_spde_make_family(family, θdisp), Y, Ntr,
        ηfix, link, Q_cond ./ σ²_phŷ, leaf_pos, size(Q_cond, 1);
        maxiter = newton_maxiter, tol = newton_tol)
    β̂ = û === nothing ? fill(NaN, p) : α̂ .+ û[leaf_pos]
    return PhyloGLMFit(β̂, σ²_phŷ, disp, link, family, loglik, gate.converged,
        iters, gate.convergence, α̂, γ̂)
end
