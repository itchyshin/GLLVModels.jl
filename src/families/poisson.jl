# Poisson family pieces for the generic Laplace core (src/families/laplace.jl).
# y_t ~ Poisson(μ_t), μ = linkinv(link, η) (log link ⇒ μ = exp η). E[y]=μ, Var=μ.
# Score/weight wrt η: with the log link (me = μ) these reduce to (y − μ) and μ.
# Poisson has no trial count, so `n` is ignored.
_clamp_mu(::Poisson, μ) = max(μ, 1e-12)
_glm_score(::Poisson, μ, n, me, y) = (y - μ) / μ * me
# Canonical link: y enters η linearly, so −∂²ℓ/∂η² = μ is y-free and the
# observed curvature coincides with the Fisher weight POINTWISE. This family is
# therefore bit-for-bit unaffected by the log-det curvature selector.
_glm_weight_matches_observed(::Poisson, ::LogLink) = true

_glm_weight(::Poisson, μ, n, me)   = me^2 / μ
_glm_logpdf(::Poisson, μ, n, y)    = logpdf(Poisson(μ), Int(y))

"""
    poisson_marginal_loglik_laplace(Y, Λ, β, link=LogLink(); kwargs...) -> Float64

Total Laplace log-marginal over the `n` sites (columns) of a Poisson GLLVM — a
thin wrapper over the family-generic `marginal_loglik_laplace` with `Poisson()`.
`Y` is the p×n integer count matrix; `Λ` p×K; `β` length-p. Poisson has no trial
counts, so a unit `N` is supplied internally.
"""
poisson_marginal_loglik_laplace(Y::AbstractMatrix,
        Λ::AbstractMatrix, β::AbstractVector, link::Link = LogLink(); kwargs...) =
    marginal_loglik_laplace(Poisson(), Y, ones(Int, size(Y)), Λ, β, link; kwargs...)

# ---------------------------------------------------------------------------
# Fit driver (Poisson slice 2).
# ---------------------------------------------------------------------------

"""
    PoissonFit

Result of [`fit_poisson_gllvm`](@ref): intercepts `β` (length p), loadings `Λ`
(p×K), the `link`, the fitted marginal `loglik`, the optimiser `converged`
flag, and `iterations`. Fits using `X_lv` additionally retain `alpha_lv`, the
raw latent-axis coefficients for the predictor-informed score mean; use
[`extract_lv_effects`](@ref) for the rotation-stable trait-scale product
`Λ * alpha_lv'`. Optional `integration` records requested/actual AGHQ, node
counts, controls, final caches and retained start diagnostics. It is `nothing`
for default Laplace and legacy constructors. AGHQ convergence is with respect
to the frozen-node surrogate, not derivatives through changing adaptation.
`offset` is the p×n training offset a Laplace fit was made with (`nothing` when the
fit had none); [`predict`](@ref) and [`getLV`](@ref) use it by default. An AGHQ fit
leaves `offset === nothing`: its offset is kept in `integration.data.offset`, which
the AGHQ post-fit route uses.
`weights` is the p×n observation-weight matrix a weighted Laplace fit was made with
(`nothing` for an unweighted fit; unobserved cells hold 0). The `loglik` field then
holds the maximised weighted objective (gllvmTMB's `-fit\$opt\$objective`); as gllvmTMB's
`logLik()` does for non-unit weights, `loglikelihood`, `aic` and `bic` refuse such a fit, since
a weighted objective is not an ordinary likelihood. The exception is a fit whose weights are
all exactly 0 or 1: they only choose which cells enter, so these three return values, and
`bic(fit, Y)` counts the weight-1 cells only. [`nobs`](@ref) still counts every observed cell.
`confint` and `latent_score_sd` refuse every weighted fit. [`getLV`](@ref) and
[`predict`](@ref) use the weighted modes on the training data.
`trait_mean_response` is the length-p vector of mean fitted counts at the training data (over
the observed cells), which `extract_Sigma(fit)` uses when `Y` is not passed. It is `nothing`
for AGHQ, variational and hand-built fits.
`variational` is `true` for a fit from [`fit_poisson_gllvm_va`](@ref): its `loglik` is the maximised lower
bound (ELBO) on the marginal log-likelihood, not the log-likelihood itself.
"""
struct PoissonFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    alpha_lv::Union{Nothing, Matrix{Float64}}
    theta_packed::Vector{Float64}
    hessian::Symbol   # Laplace log-det curvature; AGHQ is recorded separately
    integration::Union{Nothing,AGHQFitInfo}
    offset::Union{Nothing,Matrix{Float64}}   # training offset (p×n); `nothing` = none
    weights::Union{Nothing,Matrix{Float64}}  # observation weights (p×n); `nothing` = unweighted
    optimizer_info::Union{Nothing,OptimizerRecord}
    obs_mask::Union{Nothing,Matrix{Bool}}    # training mask; `nothing` = complete response
    trait_mean_response::Union{Nothing,Vector{Float64}}  # per-trait μ̂ for link_residual="auto" without Y
    n_sites::Union{Nothing,Int}              # training site count; `nothing` = not recorded
    variational::Bool   # made by a variational fitter: `loglik` is then a lower bound (ELBO)
end
# Before the `variational` field (15 positional args): not a variational fit.
PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian, integration, offset, weights, optimizer_info, trait_mean_response) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian, integration, offset, weights, optimizer_info, trait_mean_response, nothing, nothing, false)

# Per-trait mean fitted response at the training data, kept on the fit so that
# `extract_Sigma(fit)` works without `Y`. It is a report only: if it cannot be computed the
# fit stores `nothing` and is otherwise unchanged.
function _poisson_trait_mean_response(β, Λ, link, Y, offset, alpha_lv, hessian, weights, mask)
    tmp = PoissonFit(β, Λ, link, 0.0, true, 0, alpha_lv, Float64[], hessian,
                     nothing, offset, weights, nothing, nothing, nothing, nothing, false)
    try
        μ̄ = _trait_mean_fitted(tmp, Integer.(_sanitize_unobserved(Y, mask, 0)); mask = mask)
        return all(isfinite, μ̄) ? μ̄ : nothing
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
end

# The full positional constructor before `trait_mean_response` (13 arguments).
PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian,
           integration, offset, weights, optimizer_info) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed,
               hessian, integration, offset, weights, optimizer_info, nothing, nothing, nothing, false)

# Compat tiers. Positional order: ..., optimizer_info, obs_mask, trait_mean_response,
# n_sites, variational (`variational` stays last: `_mark_variational` relies on it).
PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian,
           integration, offset, weights, optimizer_info, obs_mask::Union{Nothing,AbstractMatrix{Bool}}) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian,
           integration, offset, weights, optimizer_info, obs_mask, nothing, nothing, false)
PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian,
           integration, offset, weights, optimizer_info, obs_mask, trait_mean_response) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian,
           integration, offset, weights, optimizer_info, obs_mask, trait_mean_response, nothing, false)

# The full positional form from before `n_sites` was added.
PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian, integration, offset, weights, optimizer_info, obs_mask, trait_mean_response, variational::Bool) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian, integration, offset, weights, optimizer_info, obs_mask, trait_mean_response, nothing, variational)

# Pre-obs_mask compat tier (12 positional args).
PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian,
           integration, offset, weights) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed,
               hessian, integration, offset, weights, nothing, nothing, nothing, nothing, false)

# Pre-weights compat tier (11 positional args): an unweighted fit.
PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian, integration, offset) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian, integration, offset, nothing, nothing, nothing, nothing, nothing, false)

# Pre-offset compat tier (10 positional args): no stored training offset.
PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian, integration) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian, integration, nothing)

PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, hessian, nothing)

# Positional compatibility constructor (2026-08-28): every pre-existing
# construction site builds a default-curvature fit; the `hessian` field
# records the objective identity so `confint`/bootstrap can rebuild THE
# SAME objective instead of guessing (the audit's confint-consistency class).
PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, alpha_lv, theta_packed, _default_hessian(Poisson(), link))

PoissonFit(β::Vector{Float64}, Λ::Matrix{Float64}, link::Link,
           loglik::Float64, converged::Bool, iterations::Int) =
    PoissonFit(β, Λ, link, loglik, converged, iterations, nothing, Float64[])

function Base.show(io::IO, f::PoissonFit)
    p, K = size(f.Λ)
    print(io, "PoissonFit(p=", p, ", K=", K, ", link=", nameof(typeof(f.link)),
          f.alpha_lv === nothing ? "" : ", X_lv=true",
          f.variational ? ", ELBO=" : ", loglik=", round(f.loglik; sigdigits = 7),
          f.integration===nothing ? "" : ", "*string(f.integration.actual)*"(k="*string(f.integration.k)*")",
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    poisson_lv_nll_packed(params, Y, p, K, link; X_lv, q_lv, kwargs...) -> Real

Negative Laplace log-likelihood for the predictor-informed latent-score Poisson
model. Parameter layout:

- `params[1:p]` = per-trait intercepts `β`;
- next `q_lv * K` entries = `alpha_lv`, reshaped as `q_lv × K`;
- remaining entries = packed reduced-rank loadings `Λ`.

The conditional latent variable is the zero-mean innovation. The predictor mean
enters the Laplace core as the parameter-dependent offset
`Λ * alpha_lv' * X_lv[s, :]` (the same offset trick as the binomial `X_lv` route).
"""
function poisson_lv_nll_packed(params::AbstractVector, Y::AbstractMatrix,
        p::Integer, K::Integer, link::Link;
        X_lv::AbstractMatrix, q_lv::Integer,
        mask = nothing, offset = nothing,
        maxiter::Integer = 100, tol::Real = 1e-9)
    size(Y, 1) == p ||
        throw(ArgumentError("Y first dim ($(size(Y, 1))) must equal p ($p)"))
    n = size(Y, 2)
    size(X_lv, 1) == n ||
        throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n_sites ($n)"))
    size(X_lv, 2) == q_lv ||
        throw(ArgumentError("X_lv second dim ($(size(X_lv, 2))) must equal q_lv ($q_lv)"))
    q_lv > 0 || throw(ArgumentError("q_lv must be positive"))

    rr = rr_theta_len(p, K)
    n_expected = p + q_lv * K + rr
    length(params) == n_expected || throw(ArgumentError(
        "params length ($(length(params))) must equal $n_expected " *
        "(p=$p + alpha_lv=$(q_lv * K) + rr=$rr)"))

    cursor = 0
    β = @view params[(cursor + 1):(cursor + p)]
    cursor += p
    alpha_vec = @view params[(cursor + 1):(cursor + q_lv * K)]
    alpha_lv = reshape(alpha_vec, q_lv, K)
    cursor += q_lv * K
    θ_rr = @view params[(cursor + 1):(cursor + rr)]
    Λ = unpack_lambda(θ_rr, p, K)

    lv_offset = _lv_mean_eta(Λ, X_lv, alpha_lv)
    off = offset === nothing ? lv_offset : offset .+ lv_offset
    return -poisson_marginal_loglik_laplace(Y, Λ, β, link;
                                            mask = mask, offset = off,
                                            maxiter = maxiter, tol = tol)
end

function _check_poisson_laplace_link(link::Link, caller::AbstractString = "fit_poisson_gllvm")
    link isa Union{LogLink, IdentityLink} || throw(ArgumentError(
        "$caller: Poisson Laplace fitters support only LogLink and IdentityLink; " *
        "got $(nameof(typeof(link)))."))
    return nothing
end

# An all-zero response has no finite maximum-likelihood intercept for any species, so the
# point where the optimiser stops is not a converged fit (refs #1422).
function _poisson_degenerate_converged(conv::Bool, Y::AbstractMatrix, mask)
    _all_species_all_zero_counts(Y, mask) && return false
    return conv
end

# Mean positive weight of each trait (row). β_t and the loadings of trait t enter the
# objective only through that trait's weighted cells, so this is the scale of their gradient.
_trait_weight_scale(weights) =
    [mean(filter(>(0), view(weights, t, :))) for t in axes(weights, 1)]

# Outer gradient tolerance of a weighted fit: `g_tol` per unit of weight, for the trait with
# the smallest weights. Optim compares the largest single gradient entry with one number, so
# a tolerance set by the mean over all traits would accept a gradient near 5 on traits of
# weight 1 when the others have weight 1e6.
_weighted_g_tol(g_tol, weights) =
    weights === nothing ? g_tol : g_tol * minimum(_trait_weight_scale(weights))

# The gradient test of the final verdict for a weighted fit: `_nb1_grouped_g_met` with the
# gradient and the objective both taken per unit of weight. Each gradient entry is divided by
# the scale of its own trait and the objective by the mean positive weight, so a constant
# factor on all weights cancels, and heavy traits cannot hide a poor fit of light ones.
# With equal weights of 1 it is the unweighted test. Central differences, one gradient.
function _weighted_g_met(negll, θ, nll, g_tol, weights, K)
    p = size(weights, 1)
    scale = _trait_weight_scale(weights)
    trait = vcat(1:p, pack_lambda(repeat(1:p, 1, K)))      # the trait of each entry of θ
    limit = max(g_tol, g_tol * abs(nll) / mean(filter(>(0), weights)))
    h = 1e-4      # keeps the rounding of a large objective below the limit; truncation is far smaller
    return all(eachindex(θ)) do i
        θp = copy(θ); θp[i] += h
        θm = copy(θ); θm[i] -= h
        abs(negll(θp) - negll(θm)) / (2h) <= limit * scale[trait[i]]
    end
end

"""
    fit_poisson_gllvm(Y; K, link=LogLink(), mask=nothing, …) -> PoissonFit

Fit a Poisson GLLVM by L-BFGS on the Laplace marginal log-likelihood
(`poisson_marginal_loglik_laplace`). `Y` is a p×n integer count matrix
(responses × sites) that may contain `missing` (gllvm-style NA); `K` the latent
dimension. Optimises intercepts `β` and loadings `Λ`. The default analytic
Laplace gradient is used on the plain no-mask/no-offset path, with an internal
finite-difference fallback; masked or offset fits use finite differences. Warm
start = empirical log-mean intercepts + an SVD (PPCA-style) loadings init.

`optimizer` may be `:lbfgs`, `:bfgs`, or a configured `Optim.LBFGS()` /
`Optim.BFGS()` object. Its default, `nothing`, preserves L-BFGS and its
conditional BFGS continuation. An explicit choice runs directly without that
continuation. [`optimizer_info`](@ref) reports the attempts and actual method.

Missing data: pass a `mask` (p×n Bool, `false` = unobserved) or simply include
`missing` entries in `Y` — either way the masked cells are dropped from the
marginal *and* from the warm start, so the fit depends only on the observed cells
(it is invariant to whatever sits in the masked positions).

Offset: pass a p×n `offset` (known additive term in `η = β + offset + Λz`, e.g.
log-exposure/effort/area). It is subtracted from the link-scale warm start so `β`
estimates the offset-free intercept.

Weights: pass `weights` (observation weights, gllvmTMB's `weights`): each observed cell's
conditional log-density is multiplied by its weight, so the fit maximises a weighted
objective (`loglik` reports it). Shapes follow [`fit_gllvm`](@ref): a scalar, a length-`n`
vector (one weight per unit), or a `p×n` matrix (`1×n` / `p×1` stretch). Values must be
finite and non-negative at observed cells; unobserved cells are ignored. With `K = 0` and
a truly duplicated design (stacked rows), constant weights reproduce replicating
observations; with `K ≥ 1` the weights are **not** frequency weights — multiplying every
weight by the same constant does **not** scale `loglik` by that constant. Weighted fits
use the finite-difference gradient and are refused together with `X_lv` or AGHQ.

All-zero data: when every observed count of every species is zero, no intercept has a finite
maximum-likelihood value under the log link (under the identity link the maximum is not unique).
The fit still returns, with a warning and `converged = false`.

`hessian` selects the Laplace log-det curvature only (`:fisher` expected /
`:observed` joint — TMB's choice); the inner mode search is always
Fisher-scored. Default: canonical log link — the two coincide. Omitting it is exactly the pre-kwarg
behaviour.
"""
function _fit_poisson_gllvm_laplace(Y::AbstractMatrix; K::Integer,
        link::Link = LogLink(), mask = nothing, offset = nothing, weights = nothing,
        gradient::Symbol = :analytic,
        hessian::Symbol = _default_hessian(Poisson(), link),
        β_init = nothing, Λ_init = nothing,
        X_lv::Union{Nothing, AbstractMatrix} = nothing,
        alpha_lv_init = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        optimizer = nothing, _warn_zero_columns::Bool = true)
    _check_poisson_laplace_link(link, "fit_poisson_gllvm")
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = mask,
                               caller = "_fit_poisson_gllvm_laplace")
    rr = rr_theta_len(p, K)
    hessian in (:fisher, :observed) || throw(ArgumentError(
        "fit_poisson_gllvm: hessian must be :fisher or :observed; got :$hessian"))
    if X_lv !== nothing && hessian !== _default_hessian(Poisson(), link)
        throw(ArgumentError("fit_poisson_gllvm: a non-default hessian is not yet supported " *
                            "together with X_lv (the packed X_lv objective does not thread it)"))
    end

    # Predictor-informed latent-score mean (Design 73 / gllvmTMB C1): X_lv (n×q_lv)
    # activates joint estimation of alpha_lv via the parameter-dependent offset
    # Λ * alpha_lv' * X_lv[s, :]. Point-estimate route only.
    q_lv = 0
    X_lv_fit = nothing
    if X_lv !== nothing
        K > 0 || throw(ArgumentError("X_lv requires a positive latent dimension K"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n_sites ($n)"))
        q_lv = size(X_lv, 2)
        q_lv > 0 || throw(ArgumentError("X_lv must have at least one predictor column"))
        _check_finite_covariates(X_lv, "fit_poisson_gllvm"; unit = :site, name = "X_lv")
        X_lv_fit = Matrix{Float64}(X_lv)
        if alpha_lv_init !== nothing
            size(alpha_lv_init, 1) == q_lv ||
                throw(ArgumentError(
                    "alpha_lv_init first dim ($(size(alpha_lv_init, 1))) must equal size(X_lv, 2) ($q_lv)"))
            size(alpha_lv_init, 2) == K ||
                throw(ArgumentError(
                    "alpha_lv_init second dim ($(size(alpha_lv_init, 2))) must equal K ($K)"))
        end
    elseif alpha_lv_init !== nothing
        throw(ArgumentError("alpha_lv_init requires X_lv"))
    end

    # NA handling: derive the observation mask (explicit `mask`, else from `missing`)
    # and a sanitized count matrix with a safe placeholder in the masked cells.
    msk = _resolve_obs_mask(mask, Y)
    msk_obs = msk      # mask and `missing` only: a weight-0 cell stays observed for `nobs` (#1598)
    # Observation weights (p×n, 0 at unobserved cells) multiply each cell's conditional
    # log-density, as gllvmTMB's `weights` do. Not threaded through the X_lv objective.
    if weights !== nothing
        X_lv === nothing || throw(ArgumentError(
            "fit_poisson_gllvm: weights are not supported together with X_lv; remove one of them"))
        weights = _normalize_weights(weights, p, n; Y = Y, mask = msk,
                                     caller = "fit_poisson_gllvm")
        # A zero weight drops the cell exactly like `mask`, so fold it into the observation
        # mask: the placeholder at unobserved cells, the warm start and the η-clamp check then
        # treat a zero-weight cell as they treat a masked one, and a trait whose weights are
        # all zero is refused like a trait with no observed cell (its intercept and loadings
        # are not identified; the fit used to keep their start values and report convergence).
        if any(iszero, weights)
            msk = weights .> 0
            for t in 1:p
                any(view(msk, t, :)) || throw(ArgumentError(
                    "fit_poisson_gllvm: trait $t (row $t of `Y`) has no cell with a positive " *
                    "weight: every cell is unobserved or has weight 0, so its parameters are " *
                    "not identified. Drop that trait from `Y` or give it a positive weight."))
            end
        end
    end
    # A zero weight drops the cell exactly like `mask`, so the support check skips it too.
    _check_response_support(:count, Y, weights === nothing ? msk : weights .> 0;
                            caller = "fit_poisson_gllvm")
    _warn_zero_columns && _warn_all_zero_count_columns(
        Y, weights === nothing ? msk : weights .> 0; caller = "fit_poisson_gllvm")
    Yc = Integer.(_sanitize_unobserved(Y, msk, 0))

    # warm start: empirical log-scale intercepts + SVD (PPCA-like) loadings.
    # With an offset (η = β + offset + Λz), subtract it from the link-scale data so
    # β₀/Λ₀ estimate the offset-free part. Masked cells are overwritten with their
    # row's observed mean so neither the intercept nor the SVD sees the placeholder.
    Zemp = [linkfun(link, max(Yc[t, i] + 0.5, 1e-4)) for t in 1:p, i in 1:n]
    offset === nothing || (Zemp .-= offset)
    if msk !== nothing
        @inbounds for t in 1:p
            obs = view(msk, t, :)
            cnt = count(obs)
            rowmean = cnt > 0 ? sum(Zemp[t, i] for i in 1:n if msk[t, i]) / cnt : 0.0
            for i in 1:n
                msk[t, i] || (Zemp[t, i] = rowmean)
            end
        end
    end
    β0 = β_init === nothing ? vec(sum(Zemp; dims = 2)) ./ n :
         _rescue_beta_init(collect(float.(β_init)), Zemp, offset; mask = msk,
                           guarded = _eta_cap_guarded(link), caller = "fit_poisson_gllvm")   # #874
    Zc = Zemp .- β0
    Λ0 = if Λ_init === nothing
        F = svd(Zc)
        kk = min(K, length(F.S))
        L = zeros(p, K)
        @inbounds for j in 1:kk
            L[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
        end
        # #1249: row-mean filling leaves a species group with no shared site contributing
        # nothing to the leading singular vectors, so its start loadings are exactly 0.
        # Under a mask that is a stationary point (its sites' modes stay 0, so the
        # gradient on those loadings is 0) and L-BFGS stops there with converged = true.
        # Give any numerically-zero row a small nonzero first-column loading (always a free entry).
        if msk !== nothing
            scale = max(maximum(abs, L), 0.1)
            @inbounds for t in 1:p
                maximum(abs, view(L, t, :)) <= 1e-8 * scale && K >= 1 && (L[t, 1] = 0.1 * scale)
            end
        end
        L
    else
        collect(float.(Λ_init))
    end

    # alpha_lv warm start: least-squares regression of the initial PPCA scores on X_lv.
    alpha0 = if X_lv_fit === nothing
        nothing
    elseif alpha_lv_init === nothing
        F = svd(Zc)
        kk = min(K, length(F.S))
        scores0 = zeros(Float64, n, K)
        @inbounds for j in 1:kk
            scores0[:, j] = sqrt(n) .* F.V[:, j]
        end
        X_lv_fit \ scores0
    else
        Matrix{Float64}(alpha_lv_init)
    end

    θ0 = vcat(β0, pack_lambda(Λ0))
    N1 = ones(Int, size(Yc))                     # unit trials, hoisted out of the per-eval closure
    # R3 (workspace reuse, core070): one Float64 LaplaceModeWorkspace shared across
    # every site of every `negll` evaluation, instead of `_laplace_mode` allocating
    # its nine buffers fresh per site (543MB churn measured at p=50 — see
    # docs/dev-log/core070/poisson-perf-diagnosis.md). Concrete-only: `negll` is
    # always evaluated at a plain Float64 θ (the analytic gradient below never
    # differentiates through this closure), so this workspace's element type never
    # needs to be a dual.
    ws_negll = LaplaceModeWorkspace(Float64, p, K)
    # R8 (shared mode solve, S6 item 1): `zs`, when given, is threaded straight
    # into `marginal_loglik_laplace`'s per-site `z_precomputed`, so an `fg!` call
    # that already solved the same modes for the gradient path does not make
    # `negll` solve them again — see `fg!` below.
    function negll(θ; zs = nothing)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        _eta_cap_guarded(link) && _eta_above_clamp(β, offset; mask = msk) && return 1e12   # #869: η-clamp plateau
        v = try
            -marginal_loglik_laplace(Poisson(), Yc, N1, Λ, β, link; mask = msk, offset = offset,
                                     weights = weights, hessian = hessian, zs = zs,
                                     maxiter = newton_maxiter, tol = newton_tol, ws = ws_negll)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    outer_optimizer = _optimizer_method(optimizer, ls; route = "fit_poisson_gllvm")
    controls = (g_tol = g_tol, iterations = iterations, show_trace = false)
    stages = OptimizerStage[]
    derivative_route = :finite
    g_tol_fit = _weighted_g_tol(g_tol, weights)
    opts = Optim.Options(g_tol = g_tol_fit, iterations = iterations)
    controls = merge(controls, (optim_options = opts,))
    # Exact gradient (issue #65): the implicit-step ForwardDiff gradient. Valid
    # for the plain Poisson marginal and the masked marginal — the mask is passed
    # through (masked-cell score/weight are zeroed, matching the masked objective;
    # FD-verified in test/test_missing_response.jl). The offset and weights paths still use
    # the finite-difference gradient (the analytic gradient carries neither).
    # A finite-difference fallback also covers any θ where the analytic gradient is
    # non-finite (e.g. a pathological line-search probe).
    # Each branch yields `run_fit(alg, θstart)` and its start, so a non-converged L-BFGS run can
    # be continued with dense BFGS on the same objective (`_bfgs_continuation`, #554).
    run_fit, θstart = if X_lv_fit !== nothing
        derivative_route = :finite
        # Predictor-informed latent-score route: joint (β, alpha_lv, Λ) by finite
        # differences — the offset depends jointly on Λ and alpha_lv.
        θ0_lv = vcat(β0, vec(alpha0), pack_lambda(Λ0))
        negll_lv = θ -> begin
            if _eta_cap_guarded(link)   # #869: the additive η term is offset + the X_lv mean
                Λ_g = unpack_lambda(view(θ, (p + q_lv * K + 1):(p + q_lv * K + rr)), p, K)
                lv_g = _lv_mean_eta(Λ_g, X_lv_fit, reshape(view(θ, (p + 1):(p + q_lv * K)), q_lv, K))
                _eta_above_clamp(view(θ, 1:p), offset === nothing ? lv_g : offset .+ lv_g;
                                 mask = msk) && return 1e12   # #869: η-clamp plateau
            end
            v = try
                poisson_lv_nll_packed(θ, Yc, p, K, link;
                                      X_lv = X_lv_fit, q_lv = q_lv,
                                      mask = msk, offset = offset,
                                      maxiter = newton_maxiter, tol = newton_tol)
            catch e
                e isa InterruptException && rethrow()
                return 1e12
            end
            return isfinite(v) ? v : 1e12
        end
        ((alg, θs) -> Optim.optimize(negll_lv, θs, alg, opts; autodiff = :finite)), θ0_lv
    elseif gradient === :analytic && offset === nothing && weights === nothing && link isa LogLink &&
           (hessian === _default_hessian(Poisson(), link) ||
            _glm_weight_matches_observed(Poisson(), link))
        derivative_route = :analytic
        # `link isa LogLink` is load-bearing: `poisson_laplace_grad` is derived for the log
        # link only, so any other link takes the :finite path below, which differentiates
        # the actual objective (the same guard `fit_binomial_gllvm` has for logit).
        # R4 (only_fg!, core070): a single combined closure so an accepted iterate
        # that needs BOTH the value and the gradient pays for value+gradient in one
        # `Optim.optimize` bookkeeping pass rather than two separate closures the
        # optimizer must call at the same θ. See
        # docs/dev-log/core070/poisson-perf-repair-notes.md for the measured effect.
        #
        # R7 (one GradientConfig per fit, S6 item 2): built ONCE here (not inside
        # `poisson_laplace_grad`, which would otherwise let `ForwardDiff.gradient`
        # allocate a fresh config — seed/partial buffers sized to nθ — on EVERY
        # Optim iteration) and reused across the whole fit. Valid because
        # `PoissonMargClosure`'s TYPE (not the field VALUES) is what the config's
        # tag is keyed on, and that type only depends on `Yc`'s type, `p`/`rr`/`K`,
        # and whether `msk` is `nothing` — all fixed for this fit. Chunk 32
        # measured best of {12, 24, 32} at p=20/50 (bench, see commit body);
        # `poisson_laplace_grad` falls back to an uncached config on any mismatch,
        # so a wrong/stale `_grad_gcfg` here is never unsafe, only non-optimal.
        _grad_chunk = min(32, p + rr)
        _grad_gcfg = try
            _proto_ẑs = [zeros(K) for _ in 1:n]
            _proto_marg = PoissonMargClosure(Yc, p, rr, K, _proto_ẑs, msk, Ref{Any}(nothing))
            ForwardDiff.GradientConfig(_proto_marg, θ0, ForwardDiff.Chunk{_grad_chunk}())
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
        function fg!(F, G, θ)
            # R8 (shared mode solve, S6 item 1): when this call needs BOTH the
            # value and the gradient at θ, solve the per-site Newton mode ONCE
            # here and hand it to both `negll` and `poisson_laplace_grad` — before
            # this change each solved its own copy of the identical fixed point
            # (2 solves/site/iteration whenever Optim asked for F+G together).
            shared_ẑs = nothing
            if G !== nothing
                β = θ[1:p]; Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
                # `poisson_laplace_grad`'s hoist always solves the mode under
                # `LogLink()` (pre-existing; not introduced here — see its
                # docstring); sharing that mode into `negll` is only valid when
                # this fit's own `link` is ALSO `LogLink()`, so a non-default
                # link keeps solving its own (correctly link-aware) mode in
                # `negll`, unaffected by this change.
                if F !== nothing && link isa LogLink
                    Λv = unpack_lambda(pack_lambda(Λ), p, K)  # round-tripped, matches poisson_laplace_grad's convention
                    # The shared mode must stop where `negll`'s own solve would have
                    # stopped: the fit's `newton_maxiter` / `newton_tol`, not
                    # `_laplace_mode`'s defaults, or a caller asking for a tighter
                    # mode would silently get the default one in the value path.
                    shared_ẑs = try
                        _poisson_hoist_zhats(Yc, Λv, float.(β); mask = msk,
                                             maxiter = newton_maxiter, tol = newton_tol)
                    catch e
                        e isa InterruptException && rethrow()
                        nothing
                    end
                end
                gg = try
                    poisson_laplace_grad(Yc, Λ, β; mask = msk, gcfg = _grad_gcfg, ẑs = shared_ẑs)
                catch e
                    e isa InterruptException && rethrow()
                    nothing
                end
                if gg === nothing || !all(isfinite, gg)
                    hh = 1e-6
                    @inbounds for i in eachindex(θ)
                        θp = copy(θ); θp[i] += hh; θm = copy(θ); θm[i] -= hh
                        G[i] = (negll(θp) - negll(θm)) / (2hh)
                    end
                else
                    G .= .-gg                   # ∇(negll) = −∇(marginal)
                end
            end
            if F !== nothing
                return negll(θ; zs = shared_ẑs)
            end
            return nothing
        end
        ((alg, θs) -> Optim.optimize(Optim.only_fg!(fg!), θs, alg, opts)), θ0
    else
        derivative_route = :finite
        ((alg, θs) -> Optim.optimize(negll, θs, alg, opts; autodiff = :finite)), θ0
    end
    initial = run_fit(outer_optimizer, θstart)
    _optimizer_stage!(stages, :primary, outer_optimizer, derivative_route, controls, initial)
    stage_callback = (name, method, result; accepted = true) ->
        _optimizer_stage!(stages, name, method, derivative_route, controls, result; accepted = accepted)
    # #505 / #1482: `Optim.converged` also fires on a zero-length line-search step far from
    # a stationary point; require the scale-aware gradient test used by scalar NB1 and ordinal
    # (`_nb1_grouped_g_met`) on the stage that supplies the retained estimate, including
    # legacy BFGS continuation (#554).
    # A weighted fit takes the same test per unit of weight (`_weighted_g_met`).
    conv_test = r -> Optim.converged(r) && (weights === nothing ? _nb1_grouped_g_met(r, g_tol) :
        _weighted_g_met(negll, Optim.minimizer(r), Optim.minimum(r), g_tol, weights, K))
    θ̂, nll, conv, iters = if optimizer === nothing
        _bfgs_continuation(run_fit, initial; stage_callback = stage_callback, conv_test = conv_test)
    else
        (Optim.minimizer(initial), Optim.minimum(initial), conv_test(initial),
         Optim.iterations(initial))
    end
    actual_optimizer = _last_accepted_optimizer(stages)
    verdict = _fit_verdict(nll, conv, iters)
    if X_lv_fit !== nothing
        cursor = 0
        β̂ = collect(θ̂[(cursor + 1):(cursor + p)])
        cursor += p
        alpha_hat = reshape(collect(θ̂[(cursor + 1):(cursor + q_lv * K)]), q_lv, K)
        cursor += q_lv * K
        Λ̂ = unpack_lambda(@view(θ̂[(cursor + 1):(cursor + rr)]), p, K)
        lv_hat = _lv_mean_eta(Λ̂, X_lv_fit, alpha_hat)
        obs = weights === nothing ? msk : weights .> 0
        verdict = (verdict[1],
                   _zero_lambda_init_verdict(
                       _poisson_degenerate_converged(
                           _eta_cap_verdict(verdict[2], link, β̂, offset === nothing ? lv_hat : offset .+ lv_hat;
                                            mask = msk, caller = "fit_poisson_gllvm"),
                           Y, obs),
                       Λ_init, Λ̂; caller = "fit_poisson_gllvm"),
                   verdict[3])
        _warn_runaway_loadings(Λ̂, "Poisson")
        μ̂_trait = _poisson_trait_mean_response(β̂, Λ̂, link, Y, _stored_offset(offset), alpha_hat, hessian, nothing, msk)
        return PoissonFit(β̂, Λ̂, link, verdict...,
                          alpha_hat, collect(Float64, θ̂), hessian, nothing, _stored_offset(offset), nothing,
                          _optimizer_record(optimizer, stages; controls = controls,
                              derivative = derivative_route, actual = actual_optimizer),
                          _stored_obs_mask(msk_obs),
                          μ̂_trait)
    else
        β̂ = θ̂[1:p]
        Λ̂ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
        obs = weights === nothing ? msk : weights .> 0
        verdict = (verdict[1],
                   _zero_lambda_init_verdict(
                       _poisson_degenerate_converged(
                           _eta_cap_verdict(verdict[2], link, β̂, offset; mask = msk, caller = "fit_poisson_gllvm"),
                           Y, obs),
                       Λ_init, Λ̂; caller = "fit_poisson_gllvm"),
                   verdict[3])
        _warn_runaway_loadings(Λ̂, "Poisson")
        μ̂_trait = _poisson_trait_mean_response(β̂, Λ̂, link, Y, _stored_offset(offset), nothing, hessian, weights, msk)
        return PoissonFit(β̂, Λ̂, link, verdict..., nothing, Float64[], hessian,
                          nothing, _stored_offset(offset), weights,
                          _optimizer_record(optimizer, stages; controls = controls,
                              derivative = derivative_route, actual = actual_optimizer),
                          _stored_obs_mask(msk_obs),
                          μ̂_trait)
    end
end
