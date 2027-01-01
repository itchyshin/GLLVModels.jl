# SPDE / Matérn-GMRF spatial field as a *latent variable* inside a (non-Gaussian)
# multi-species GLLVM — the joint-Laplace path over the spatial GMRF.
#
# Where src/spde_fit.jl fits a single Gaussian response as μ + A·u + ε (one field,
# conjugate, closed-form marginal), this module lets the spatial field carry the
# latent variables of a *multi-species* GLLVM under an arbitrary response family.
#
# Model (p species × M sites; mesh with N nodes):
#
#     u_k ~ N(0, Q⁻¹)            k = 1..K   independent Matérn-GMRF fields on nodes
#     z_·k = A · u_k             site scores of field k          (M-vector)
#     η_{ts} = β_t + (Λ z_s)_t   linear predictor                (p × M)
#     y_{ts} ~ Family(linkinv(η_{ts}))
#
# So the K latent variables are *spatially smooth* across sites (gllvm's
# `corLV = "spatial"`), with smoothness/range set by the sparse SPDE precision
# Q(κ, τ) from spde_precision. As Q → I and A → I the fields become i.i.d.
# N(0, I) per site and the model collapses to the ordinary independent-site GLLVM.
#
# Marginal by joint Laplace over the stacked field U = [u_1 … u_K] ∈ ℝ^{N×K}.
# With prior precision P = I_K ⊗ Q and data log-likelihood ℓ_data(U), let
# φ(U) = ℓ_data(U) − ½ Σ_k u_kᵀ Q u_k and Û = argmax φ. Then
#
#     log p(Y) ≈ ℓ_data(Û) − ½ Σ_k û_kᵀ Q û_k + (K/2)·logdet Q − ½·logdet H,
#
# H = −∇²φ(Û) = (I_K ⊗ Q) + data-Hessian, the data-Hessian block (k,k′) being
# Aᵀ diag_s(Σ_t W_{ts} Λ_{tk} Λ_{tk′}) A with Fisher weights W_{ts} ≥ 0. Both Q and
# H are sparse SPD, so a single sparse (CHOLMOD) Cholesky of each gives the solve
# and the log-determinant. This mirrors the phylogenetic sparse-precision path and
# the INLA-style identities used in spde_fit.jl.
#
# The family pieces (_glm_score / _glm_weight / _glm_logpdf / _clamp_mu) are shared
# with the per-site Laplace core (src/families/laplace.jl); a minimal Normal set is
# added here so the conjugate-Gaussian anchor exercises the *same* code path.
#
# References:
#   - Lindgren, Rue & Lindström 2011 (SPDE ↔ Matérn, JRSSB)
#   - Rue & Held 2005 (GMRFs; sparse-precision Gaussian inference)
#   - Tierney & Kadane 1986 (Laplace approximation for marginals)
#   - Niku et al. 2019 (gllvm; spatially-correlated latent variables)

using LinearAlgebra
using SparseArrays

# --- Normal family pieces for the conjugate-Gaussian anchor ----------------
# Gaussian responses normally use the closed-form marginal (likelihood.jl); the
# generic Laplace core has no Normal methods. We add them here (carrying σ in the
# Distributions `Normal(μ, σ)` marker) so the SPDE-latent Gaussian case runs
# through the identical joint-Laplace machinery — and, since the Laplace
# approximation is exact for a conjugate Gaussian, must reproduce
# `spde_gaussian_marginal_loglik` to machine precision.
_clamp_mu(::Normal, μ) = μ
_glm_score(f::Normal, μ, n, me, y) = (y - μ) * me / f.σ^2
_glm_weight(f::Normal, μ, n, me)   = me^2 / f.σ^2
_glm_logpdf(f::Normal, μ, n, y)    = logpdf(Normal(μ, f.σ), y)

# Assemble the sparse Laplace Hessian H = (I_K ⊗ Q) + data-Hessian at the current
# field. `W` is the p×M matrix of Fisher weights, `Λ` p×K, `A` the M×N projector,
# `Q` the N×N precision. Block (k,k′) = Aᵀ diag_s(Σ_t W_{ts}Λ_{tk}Λ_{tk′}) A
# (+ Q on the diagonal blocks).
function _spde_latent_hessian(Q::AbstractMatrix, A::AbstractMatrix,
        Λ::AbstractMatrix, W::AbstractMatrix)
    N = size(A, 2)
    K = size(Λ, 2)
    if K == 1
        ω = vec((Λ[:, 1] .* Λ[:, 1])' * W)          # length-M site weights
        return Q + A' * Diagonal(ω) * A
    end
    # General K: build the K×K grid of N×N sparse blocks, row-major, then hvcat.
    blocks = Vector{Any}(undef, K * K)
    idx = 0
    for k in 1:K, k′ in 1:K
        idx += 1
        ω = vec((Λ[:, k] .* Λ[:, k′])' * W)
        B = A' * Diagonal(ω) * A
        blocks[idx] = k == k′ ? (Q + B) : B
    end
    return hvcat(ntuple(_ -> K, K), blocks...)
end

# The joint-Laplace kernel reads `Ntr[t, s]` under `@inbounds` and broadcasts `β`, `Λ` and
# the Fisher weights against `Y`, so a wrong shape was read past the end of the array (a `p × 1`
# trial-count matrix), silently broadcast to a different model (a length-1 `β`), or stopped
# with an unclear error (a one-row projector). Refuse every shape that is not the one the
# model defines.
function _spde_latent_check_shapes(caller::AbstractString, Y::AbstractMatrix,
        Ntr::AbstractMatrix, Λ::AbstractMatrix, β::AbstractVector,
        A::AbstractMatrix, Q::AbstractMatrix)
    p, M = size(Y)
    size(Ntr) == (p, M) || throw(DimensionMismatch(
        "$caller: the trial-count matrix N must be the size of Y ($p × $M); got $(size(Ntr))"))
    size(Λ, 1) == p || throw(DimensionMismatch(
        "$caller: the loading matrix Λ must have one row per row of Y ($p); got $(size(Λ))"))
    length(β) == p || throw(DimensionMismatch(
        "$caller: the intercept β must have one entry per row of Y ($p); got length $(length(β))"))
    size(A, 1) == M || throw(DimensionMismatch(
        "$caller: the projector A must have one row per column of Y ($M sites); got $(size(A))"))
    Nn = size(A, 2)
    size(Q) == (Nn, Nn) || throw(DimensionMismatch(
        "$caller: the precision Q must be $Nn × $Nn, one row per mesh node (column of A); got $(size(Q))"))
    return nothing
end

# Penalised log-likelihood φ(U) = ℓ_data(U) − ½ Σ_k u_kᵀ Q u_k that the mode search ascends.
function _spde_latent_phi(family, Y::AbstractMatrix, Ntr::AbstractMatrix,
        Λ::AbstractMatrix, β::AbstractVector, link::Link,
        A::AbstractMatrix, Qs::AbstractMatrix, U::AbstractMatrix)
    η = _clamp_eta.(Ref(link), β .+ Λ * (A * U)')
    μ = _clamp_mu.(Ref(family), linkinv.(Ref(link), η))
    ℓ = 0.0
    @inbounds for s in axes(Y, 2), t in axes(Y, 1)
        ℓ += _glm_logpdf(family, μ[t, s], Ntr[t, s], Y[t, s])
    end
    return ℓ - 0.5 * sum(U .* (Qs * U))
end

"""
    _spde_latent_mode(family, Y, Ntr, Λ, β, link, A, Qs; maxiter, tol) -> U::Matrix

Internal helper: run the Fisher-scoring Newton loop to find the joint-Laplace mode
`Û` (N×K) for the stacked GMRF. `Qs` must be a sparse precision matrix. The step is
halved until the penalised log-likelihood `φ(U)` does not decrease, so the iterates
are monotone. Returns the field mode only when the step fell below `tol` within
`maxiter` iterations; returns `nothing` if a non-SPD Hessian is encountered, if no
non-decreasing step exists, or if `maxiter` is exhausted (the mode is not found, so
a Laplace value computed from it would depend on `maxiter`).
"""
function _spde_latent_mode(family, Y::AbstractMatrix, Ntr::AbstractMatrix,
        Λ::AbstractMatrix, β::AbstractVector, link::Link,
        A::AbstractMatrix, Qs::AbstractMatrix;
        maxiter::Integer = 50, tol::Real = 1e-9)
    Nn = size(A, 2)
    K = size(Λ, 2)
    U = zeros(Nn, K)
    φ0 = _spde_latent_phi(family, Y, Ntr, Λ, β, link, A, Qs, U)

    # Fisher-scoring Newton on φ(U) = ℓ_data(U) − ½ Σ_k u_kᵀ Q u_k.
    for _ in 1:maxiter
        Z  = A * U                                   # M×K site scores
        η  = _clamp_eta.(Ref(link), β .+ Λ * Z')                # p×M
        μ  = _clamp_mu.(Ref(family), linkinv.(Ref(link), η))
        me = mu_eta.(Ref(link), η)
        S  = _glm_score.(Ref(family), μ, Ntr, me, Y) # p×M score wrt η
        W  = _glm_weight.(Ref(family), μ, Ntr, me)   # p×M Fisher weight ≥ 0

        Grad = A' * (S' * Λ) - Qs * U                # N×K gradient of φ
        H = _spde_latent_hessian(Qs, A, Λ, W)
        local cholH
        try
            cholH = cholesky(Symmetric(sparse(H)))
        catch err
            err isa PosDefException || rethrow()
            return nothing
        end
        Δ = reshape(cholH \ vec(Grad), Nn, K)
        all(isfinite, Δ) || return nothing
        maxΔ = maximum(abs, Δ)
        if maxΔ < tol                                # full step already below tol
            U .+= Δ
            return U
        end

        # Step halving: accept the first step that does not decrease φ (up to
        # round-off), so the iterates never move away from the mode. When φ is
        # not finite at the current iterate (data impossible under the model,
        # e.g. y > n trials) there is nothing to compare against, so the full
        # step is taken; the marginal is -Inf there anyway.
        step = 1.0
        accepted = false
        for _half in 1:30
            Ut = U .+ step .* Δ
            φ1 = _spde_latent_phi(family, Y, Ntr, Λ, β, link, A, Qs, Ut)
            if !isfinite(φ0) || (isfinite(φ1) && φ1 >= φ0 - 1e-12 * (1 + abs(φ0)))
                U = Ut
                φ0 = φ1
                accepted = true
                break
            end
            step *= 0.5
        end
        accepted || return nothing
        step * maxΔ < tol && return U
    end
    return nothing                                   # maxiter exhausted: not at the mode
end

"""
    spde_latent_marginal_loglik(family, Y, N, Λ, β, link, A, Q;
                                maxiter=50, tol=1e-9) -> Float64

Joint-Laplace marginal log-likelihood of a GLLVM whose `K = size(Λ, 2)` latent
variables are SPDE/Matérn-GMRF spatial fields on a mesh with `N = size(A, 2)`
nodes. `Y` is the p×M response (species × sites), `N` the matching trial-count
matrix (ones for families without trials), `Λ` the p×K loadings, `β` the length-p
intercepts, `link` a `Link`, `A` the M×N sparse projector (`spde_projector`), and
`Q` the N×N sparse SPD precision (`spde_precision`).

Returns `ℓ_data(Û) − ½Σ_k û_kᵀQû_k + (K/2)logdet Q − ½logdet H`, with the field
mode `Û` found by step-halved Fisher-scoring Newton over the stacked GMRF. An
infeasible step (non-SPD `H`) or a mode search that does not reach `tol` within
`maxiter` returns `-Inf`, so the value never depends on the iteration cap.
"""
function spde_latent_marginal_loglik(family, Y::AbstractMatrix, Ntr::AbstractMatrix,
        Λ::AbstractMatrix, β::AbstractVector, link::Link,
        A::AbstractMatrix, Q::AbstractMatrix;
        hessian::Symbol = _default_hessian(family, link),
        maxiter::Integer = 50, tol::Real = 1e-9)
    (hessian === :fisher || hessian === :observed) || throw(ArgumentError(
        "hessian must be :fisher or :observed; got :$hessian"))
    p, M = size(Y)
    K = size(Λ, 2)
    _spde_latent_check_shapes("spde_latent_marginal_loglik", Y, Ntr, Λ, β, A, Q)

    Qs = sparse(Q)
    local cholQ
    try
        cholQ = cholesky(Symmetric(Qs))
    catch err
        _spde_infeasible(err) || rethrow()
        return -Inf
    end

    U = _spde_latent_mode(family, Y, Ntr, Λ, β, link, A, Qs;
                          maxiter = maxiter, tol = tol)
    U === nothing && return -Inf

    # Evaluate the Laplace marginal at the mode Û.
    Z  = A * U
    η  = _clamp_eta.(Ref(link), β .+ Λ * Z')
    μ  = _clamp_mu.(Ref(family), linkinv.(Ref(link), η))
    me = mu_eta.(Ref(link), η)
    # Log-det curvature. This kernel builds its own Hessian and logdet, so the
    # generic core's selector never reached it; a family whose default is
    # `:observed` (Gamma/log) would otherwise disagree with every flipped path.
    # The MODE SEARCH above (`_spde_latent_mode`) stays on Fisher — only this
    # evaluation takes the selector. `confint_spde_latent`
    # (`confint_family.jl:2253`) inherits whatever is computed here for its Wald
    # standard errors, so the choice is user-visible.
    W  = if hessian === :fisher || _glm_weight_matches_observed(family, link)
        _glm_weight.(Ref(family), μ, Ntr, me)
    else
        _glm_obs_weight.(Ref(family), μ, Ntr, me, Y, Ref(link), η)
    end

    ℓ_data = 0.0
    @inbounds for s in 1:M, t in 1:p
        ℓ_data += _glm_logpdf(family, μ[t, s], Ntr[t, s], Y[t, s])
    end

    quad = 0.5 * sum(U .* (Qs * U))                  # ½ Σ_k û_kᵀ Q û_k
    H = _spde_latent_hessian(Qs, A, Λ, W)
    local cholH
    try
        cholH = cholesky(Symmetric(sparse(H)))
    catch err
        _spde_infeasible(err) || rethrow()
        return -Inf
    end

    return ℓ_data - quad + 0.5 * K * logdet(cholQ) - 0.5 * logdet(cholH)
end

# ---------------------------------------------------------------------------
# Fit driver (no-dispersion families: Poisson, Bernoulli/Binomial).
# ---------------------------------------------------------------------------

"""
    SPDELatentFit

Result of [`fit_spde_latent_gllvm`](@ref): intercepts `β` (length p), loadings `Λ`
(p×K), the Matérn inverse-range `κ` and precision-scale `τ`, the estimated
`dispersion` (σ² for Gaussian, `r` for negative binomial; `NaN` for the
no-dispersion families), the `link` and `family`, the maximised joint-Laplace
`loglik`, the optimiser `converged` flag and `iterations`, the mesh (`nodes`,
`tris`) the model was fit on, the trial-count matrix `N` used at fit time
(ones for families without trials), and the SPDE order `α` (1 or 2) the
precision matrix was built with.
"""
struct SPDELatentFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    κ::Float64
    τ::Float64
    dispersion::Float64
    link::Link
    family::Any
    loglik::Float64
    converged::Bool
    iterations::Int
    nodes::Any
    tris::Any
    N::Matrix{Float64}
    α::Int
end

# Pre-α positional construction (trials given, α = 2, the fitter's default).
SPDELatentFit(β, Λ, κ, τ, dispersion, link, family, loglik, converged,
              iterations, nodes, tris, N) =
    SPDELatentFit(β, Λ, κ, τ, dispersion, link, family, loglik, converged,
                  iterations, nodes, tris, N, 2)

# Pre-N positional construction (nobs dummy fits): empty trials, rebuild
# falls back to all-ones. The fitter always stores the matrix it used.
SPDELatentFit(β, Λ, κ, τ, dispersion, link, family, loglik, converged,
              iterations, nodes, tris) =
    SPDELatentFit(β, Λ, κ, τ, dispersion, link, family, loglik, converged,
                  iterations, nodes, tris, ones(Float64, size(Λ, 1), 0), 2)

function Base.show(io::IO, f::SPDELatentFit)
    p, K = size(f.Λ)
    print(io, "SPDELatentFit(p=", p, ", K=", K,
          ", family=", nameof(typeof(f.family)),
          ", κ=", round(f.κ; sigdigits = 4), ", τ=", round(f.τ; sigdigits = 4),
          isnan(f.dispersion) ? "" : ", dispersion=$(round(f.dispersion; sigdigits = 4))",
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_spde_latent_gllvm(Y, nodes, tris, locs; family=Poisson(), K=1,
                          link=default_link(family), α=2, N=nothing,
                          κ_init=nothing, τ_init=nothing,
                          g_tol=1e-5, iterations=300,
                          newton_maxiter=50, newton_tol=1e-9,
                          reml=false, algorithm=nothing) -> SPDELatentFit

Fit a spatially-structured GLLVM whose `K` latent variables are SPDE/Matérn-GMRF
fields, by L-BFGS on [`spde_latent_marginal_loglik`](@ref). `Y` is p×M (species ×
sites) observed at the M rows of `locs`, over the triangular mesh (`nodes`,
`tris`). The FEM matrices and the projector `A` are built once; each evaluation
rebuilds the sparse precision `Q = spde_precision(Cdiag, G, exp(logκ), exp(logτ); α)`.

The parameter vector is `θ = [β; pack_lambda(Λ); log κ; log τ; <log-dispersion>]`.
The trailing dispersion block has length 0 for families with no free nuisance
(Poisson, Bernoulli/Binomial, Gamma, Beta, and the other Laplace families
admitted here): the shape or precision carried by the `family` argument is
**fixed for the fit** (unlike `fit_gllvm`, which estimates Gamma shape and Beta
precision). Only `Normal` (one shared `log σ²`) and `NegativeBinomial` (one
shared `log r`) append a jointly estimated dispersion scalar. Supply trial
counts `N` (p×M) for Binomial. Warm start: empirical link-scale intercepts + an
SVD loadings init;
`κ`, `τ` from `κ_init`, `τ_init`; a family-appropriate dispersion init. When not
given, `κ` starts at `1 / extent` and `τ` at `extent^(α - 1)`, where `extent` is the
largest side of the box around the mesh nodes and `locs`, so the fit does not depend on
the unit of the coordinates.

With `family = Normal()`, `reml = true` maximises the restricted likelihood instead and returns a
[`GaussianREMLTermsFit`](@ref) (`model = :spatial`): `extract_Sigma(fit; level = :spatial)` is
`ΛΛᵀ` for `τ = 1` (the scale is in `Λ`), `sigma_eps` the residual SD and `relation` holds `κ`.
`Y` may then have `missing` cells, or a Boolean `mask`, and `K` is at most the number of traits.
`algorithm` is `:ai_reml` (the default) or `:lbfgs`; `N`, `κ_init`, `τ_init`, `g_tol`,
`newton_maxiter` and `newton_tol` are not used and must be left out.
"""
function fit_spde_latent_gllvm(Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix; mask = nothing,
        family = Poisson(), K::Integer = 1,
        link::Link = default_link(family), α::Integer = 2,
        N = nothing, κ_init::Union{Nothing,Real} = nothing,
        τ_init::Union{Nothing,Real} = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 300,
        newton_maxiter::Integer = 50, newton_tol::Real = 1e-9, reml = false,
        algorithm = nothing)
    reml !== true || family isa Normal || throw(ArgumentError(
        "fit_spde_latent_gllvm: reml = true needs family = Normal(); got " *
        "$(nameof(typeof(family)))."))
    search = _reml_controls("fit_spde_latent_gllvm", reml, algorithm,
        (; N = (N, nothing), κ_init = (κ_init, nothing), τ_init = (τ_init, nothing),
            g_tol = (g_tol, 1e-5), newton_maxiter = (newton_maxiter, 50),
            newton_tol = (newton_tol, 1e-9)))
    if reml
        _refuse_identity_link_reml("fit_spde_latent_gllvm", link)
        1 <= K <= size(Y, 1) || throw(ArgumentError(
            "fit_spde_latent_gllvm: with reml = true K must lie in 1:$(size(Y, 1)); got $K"))
        return _fit_spatial_reml("fit_spde_latent_gllvm", Y, nodes, tris, locs; mask, α,
            K = Int(K), algorithm = search, iterations)
    end
    _refuse_mask_route("fit_spde_latent_gllvm", mask, Y)
    p, M = size(Y)
    family isa Binomial &&
        _validate_binomial_family_trials(family, Y; N = N, caller = "fit_spde_latent_gllvm")
    # K = 0 leaves no spatial field: the Hessian assembly had nothing to build and the
    # call stopped with a raw MethodError.
    K ≥ 1 || throw(ArgumentError(
        "fit_spde_latent_gllvm: K must be at least 1 (the number of spatial latent fields); got K = $K"))
    _spde_check_start_scale("fit_spde_latent_gllvm", "κ_init", κ_init)
    _spde_check_start_scale("fit_spde_latent_gllvm", "τ_init", τ_init)
    rr = rr_theta_len(p, K)

    Cdiag, G = spde_fem(nodes, tris)
    A = spde_projector(nodes, tris, locs)
    _spde_warn_absolute_kappa_tau(nodes, locs, κ_init, τ_init, "fit_spde_latent_gllvm")
    κ0, τ0 = _spde_default_start(nodes, locs, α, κ_init, τ_init)
    # `N` is indexed as `N[t, s]` below: a scalar, a vector or a `p × 1` matrix stopped with a
    # raw BoundsError from the warm start (and was read out of bounds by the kernel).
    (N === nothing || N isa AbstractMatrix) || throw(ArgumentError(
        "fit_spde_latent_gllvm: N must be a $p × $M matrix of trial counts, the size of Y; " *
        "got a $(typeof(N))"))
    (N === nothing || size(N) == (p, M)) || throw(DimensionMismatch(
        "fit_spde_latent_gllvm: the trial-count matrix N must be the size of Y ($p × $M); got $(size(N))"))
    size(locs, 1) == M || throw(DimensionMismatch(
        "fit_spde_latent_gllvm: locs must have one row per column of Y ($M sites); got $(size(locs, 1))"))
    Ntr = N === nothing ? ones(eltype(Y), p, M) : N
    _refuse_identity_link("fit_spde_latent_gllvm", family, link)
    _check_family_response_support_normal(family, Y, nothing;
        caller = "fit_spde_latent_gllvm", N = Ntr)

    # Warm start: empirical link-scale intercepts + SVD loadings (PPCA-like).
    Zemp = [linkfun(link, _ws_mean(family, Y[t, s], Ntr[t, s])) for t in 1:p, s in 1:M]
    _spde_finite_start!(Zemp)
    β0 = vec(sum(Zemp; dims = 2)) ./ M
    Zc = Zemp .- β0
    F = svd(Zc)
    kk = min(K, length(F.S))
    Λ0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λ0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(M))
    end

    nd = _spde_disp_len(family)
    dbase = p + rr + 2                                # index of the last (logτ) slot
    θ0 = vcat(β0, pack_lambda(Λ0), log(κ0), log(τ0),
              _spde_disp_init(family, Y))

    function negll(θ)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        κ = exp(θ[p + rr + 1])
        τ = exp(θ[p + rr + 2])
        fam = _spde_make_family(family, view(θ, (dbase + 1):(dbase + nd)))
        (isfinite(κ) && isfinite(τ) && κ > 0 && τ > 0) || return 1e12
        v = try
            Q = spde_precision(Cdiag, G, κ, τ; α = α)
            -spde_latent_marginal_loglik(fam, Y, Ntr, Λ, β, link, A, Q;
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch err
            _spde_infeasible(err) || rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end

    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls,
                         Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)

    θ̂ = Optim.minimizer(res)
    β̂ = θ̂[1:p]
    Λ̂ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
    κ̂ = exp(θ̂[p + rr + 1])
    τ̂ = exp(θ̂[p + rr + 2])
    disp = _spde_disp_value(family, θ̂[(dbase + 1):(dbase + nd)])

    return SPDELatentFit(β̂, Λ̂, κ̂, τ̂, disp, link, family,
                         _spde_kappa_ridge_verdict(res, θ0, κ̂, nodes, tris, "fit_spde_latent_gllvm")...,
                         nodes, tris, Matrix{Float64}(Ntr), Int(α))
end

# A family without its own `_ws_mean` method starts at the raw response, so a response on
# the boundary of the link (a zero count or amount under the log link: NB1, generalised
# Poisson, Tweedie, censored Poisson) started at -Inf. The intercept start was then -Inf,
# the centred matrix NaN, and the call stopped inside the SVD with "invalid argument #4 to
# LAPACK call". Such a cell now starts at the smallest (for -Inf or NaN) or largest (for
# +Inf) finite link-scale value of its trait, or at 0 when the trait has none. A cell that
# was finite is not touched, so every fit that ran before starts exactly where it did.
function _spde_finite_start!(Z::AbstractMatrix)
    for t in axes(Z, 1)
        row = view(Z, t, :)
        all(isfinite, row) && continue
        lo, hi = Inf, -Inf
        for z in row
            isfinite(z) || continue
            lo = min(lo, z); hi = max(hi, z)
        end
        isfinite(lo) || (lo = 0.0; hi = 0.0)
        for s in eachindex(row)
            isfinite(row[s]) || (row[s] = row[s] == Inf ? hi : lo)
        end
    end
    return Z
end

# Domain-safe empirical mean for the link-scale warm start.
_ws_mean(::Poisson, y, n) = max(float(y) + 0.5, 1e-4)
_ws_mean(::NegativeBinomial, y, n) = max(float(y) + 0.5, 1e-4)
_ws_mean(::Binomial, y, n) = clamp((float(y) + 0.5) / (float(n) + 1.0), 1e-4, 1 - 1e-4)
_ws_mean(::Normal, y, n) = float(y)
_ws_mean(f, y, n) = float(y)

# Dispersion plumbing: how many log-scale dispersion params a family carries, how
# to rebuild the family marker from them, an init, and the reported value (σ² for
# Gaussian, r for NB). No-dispersion families fall through to the zero-param case.
_spde_disp_len(::Normal) = 1
_spde_disp_len(::NegativeBinomial) = 1
_spde_disp_len(f) = 0

_spde_make_family(::Normal, θd) = Normal(0.0, exp(0.5 * θd[1]))         # θd = log σ²
_spde_make_family(::NegativeBinomial, θd) = NegativeBinomial(exp(θd[1]), 0.5)  # θd = log r
_spde_make_family(f, θd) = f

_spde_disp_init(::Normal, Y) = [log(max(0.5 * var(vec(float.(Y))), 1e-4))]
_spde_disp_init(::NegativeBinomial, Y) = [log(10.0)]
_spde_disp_init(f, Y) = Float64[]

_spde_disp_value(::Normal, θd) = exp(θd[1])                              # σ²
_spde_disp_value(::NegativeBinomial, θd) = exp(θd[1])                    # r
_spde_disp_value(f, θd) = NaN
