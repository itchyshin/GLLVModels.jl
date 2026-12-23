# Optim.jl-driven L-BFGS minimisation of the Gaussian GLLVM marginal
# negative log-likelihood. Matches the R engine's initial values and
# convergence tolerances; the head-to-head benchmark depends on this.
#
# Speed pass (MixedModels.jl-style):
#   - σ²_eps is profiled out analytically. The optimisation parameter
#     vector drops `log_σ_eps`. All other variance components are
#     reparameterised in σ²_eps units (Λ = σ_eps · L, etc.) so that the
#     profile NLL only depends on the rescaled parameters.
#   - At the optimum, σ̂²_eps = Q̃ / (n·p) where Q̃ is the quadratic form
#     computed with the rescaled (σ_eps = 1) covariance.
#   - ForwardDiff stays the AD backend for now. At the parameter counts
#     used by the benchmark grid (< 70 params), ForwardDiff's chunked
#     dual evaluation is competitive with or faster than ReverseDiff
#     for our hot path, which is dominated by p × n matrix ops with
#     cholesky on a small (K × K) matrix. The reverse-mode advantage
#     only kicks in at much larger param counts than this engine sees.

"""
    GllvmModel(p, K; K_W=0, has_diag=false, K_phy=0, has_phy_unique=false)

Immutable spec describing a Gaussian GLLVM. `p` traits, `K` (= K_B)
unit-tier latent factors, plus optional W tier (`K_W`), per-trait
diagonal random effects (`has_diag`), and phylogenetic block
(`K_phy` axes of `Λ_phy` and/or per-trait `σ_phy` when
`has_phy_unique`). The single-tier J1 case is the default
`K_W = 0`, `has_diag = false`, `K_phy = 0`, `has_phy_unique = false`.
"""
struct GllvmModel
    p::Int
    K::Int          # K_B (unit-tier rank); name kept for backward compatibility
    K_W::Int
    has_diag::Bool
    K_phy::Int
    has_phy_unique::Bool
end

GllvmModel(p::Integer, K::Integer) = GllvmModel(Int(p), Int(K), 0, false, 0, false)
GllvmModel(p::Integer, K::Integer, K_W::Integer, has_diag::Bool) =
    GllvmModel(Int(p), Int(K), Int(K_W), has_diag, 0, false)
GllvmModel(p::Integer, K::Integer, K_W::Integer, has_diag::Bool,
           K_phy::Integer, has_phy_unique::Bool) =
    GllvmModel(Int(p), Int(K), Int(K_W), has_diag, Int(K_phy), has_phy_unique)

abstract type AbstractIntegrationInfo end

"""
    GllvmFit

Result of `fit_gaussian_gllvm`. Holds the fitted parameters, the
converged log-likelihood, convergence info, and the raw Optim result.
"""
struct GllvmFit
    model::GllvmModel
    pars::NamedTuple
    logLik::Float64
    n_iter::Int
    converged::Bool
    optim_result
    cputime::Float64
    integration::Union{Nothing,AbstractIntegrationInfo}
    optimizer_info::Union{Nothing,OptimizerRecord}
    convergence::FitConvergence
end
GllvmFit(model, pars, logLik, n_iter, converged, optim_result, cputime,
        integration, optimizer_info) =
    GllvmFit(model, pars, logLik, n_iter, converged, optim_result, cputime,
        integration, optimizer_info, _fit_unavailable_convergence(logLik))
GllvmFit(model,pars,logLik,n_iter,converged,optim_result,cputime)=
    GllvmFit(model,pars,logLik,n_iter,converged,optim_result,cputime,nothing,nothing)
GllvmFit(model,pars,logLik,n_iter,converged,optim_result,cputime,integration)=
    GllvmFit(model,pars,logLik,n_iter,converged,optim_result,cputime,integration,nothing)

function Base.getproperty(f::GllvmFit, name::Symbol)
    name === :convergence && return getfield(f, :convergence)
    if name === :prior_metadata
        pars = getfield(f, :pars)
        return hasproperty(pars, :prior_metadata) ? getproperty(pars, :prior_metadata) : nothing
    end
    name in _GLLVM_CONVERGENCE_PROPERTIES &&
        return getproperty(getfield(f, :convergence), name)
    return getfield(f, name)
end

function Base.propertynames(::GllvmFit, private::Bool = false)
    fields = fieldnames(GllvmFit)
    return (fields..., :prior_metadata, _GLLVM_CONVERGENCE_PROPERTIES...)
end

# Warn once per Julia session per key: refits inside bootstrap and profile
# loops call the fitter many times and must not repeat the message.
const _UNIDENTIFIED_WARNED = Set{Symbol}()

# The check-and-push is under a lock: threaded bootstrap refits (bootstrap_Sigma_r with n_cores > 1) call this
# concurrently, and an unguarded Set both races (double warning) and is not safe to mutate from several tasks.
const _UNIDENTIFIED_LOCK = ReentrantLock()

function _warn_unidentified_once(key::Symbol, msg::AbstractString)
    first = lock(_UNIDENTIFIED_LOCK) do
        key in _UNIDENTIFIED_WARNED && return false
        push!(_UNIDENTIFIED_WARNED, key)
        return true
    end
    first && @warn msg
    return nothing
end

_reset_unidentified_warnings!() = (lock(() -> empty!(_UNIDENTIFIED_WARNED), _UNIDENTIFIED_LOCK); nothing)

# ---- Heywood status (#1284) ------------------------------------------------------------
# A Gaussian fit whose communality reaches 1 for some trait is at a boundary (uniqueness -> 0),
# not an interior optimum, even when Optim's gradient test passes. converged=true is reserved for
# interior optima (BRIAN-1430-1117 / SHINICHI-0545), so such a fit gets converged=false, the
# status (`convergence_status(fit) == :boundary`, kind :heywood in `boundary_params(fit)`) and a
# warning naming the trait(s).
# Names and threshold are provisional (answer pending from Brian); change them here only.
const _HEYWOOD_COMMUNALITY = 0.999

# Traits whose communality (ΛΛ')_tt / ((ΛΛ')_tt + unique_t) exceeds the cut. Only the plain
# shared-σ_eps model is screened (no per-trait B/W variances, no phylogenetic block), where
# unique_t = σ_eps^2 for every trait; other structures return an empty list.
function _heywood_traits_from(pars, model)
    (model.has_diag || model.K_phy > 0 || model.has_phy_unique) && return Int[]
    Λ = pars.Λ
    σ² = pars.σ_eps^2
    shared = vec(sum(abs2, Λ; dims = 2))
    return findall(t -> shared[t] / (shared[t] + σ²) > _HEYWOOD_COMMUNALITY, eachindex(shared))
end

"""
    heywood_traits(fit::GllvmFit) -> Vector{Int}

Indices of traits at a Heywood boundary (communality above $(_HEYWOOD_COMMUNALITY)); empty when none.
"""
heywood_traits(fit::GllvmFit) = _heywood_traits_from(fit.pars, fit.model)

"""
    boundary_params(fit::GllvmFit) -> Vector{NamedTuple{(:name, :kind)}}

Parameters at a boundary, one `(name, kind)` per entry. Heywood traits appear as
`(name = "trait 8", kind = :heywood)`; empty when none (SHINICHI-1753-1118 converged rule).
"""
boundary_params(fit::GllvmFit) =
    [(name = string("trait ", t), kind = :heywood) for t in heywood_traits(fit)]

# Did the optimiser itself finish with a finite log-likelihood? `fit.converged` cannot answer this
# once the Heywood screen has set it to false, so ask the stored Optim result when there is one.
_optimiser_finished(fit::GllvmFit) =
    fit.optim_result isa Optim.OptimizationResults ? _fit_verdict(fit.optim_result)[2] : fit.converged

# Singular / non-PD observed information or a non-finite Wald SE (SHINICHI-1753-1118 `degenerate`).
# "Inflated" SE has no agreed cut yet, so it is not tested here.
_wald_degenerate(pd_hessian::Bool, se) = !pd_hessian || !all(isfinite, se)

"""
    convergence_status(fit::GllvmFit; y = nothing) -> Symbol

First match wins (SHINICHI-1753-1118):

1. `:not_converged`: the optimiser did not finish, or the log-likelihood is not finite.
2. `:boundary`: a parameter is at a boundary, e.g. a Heywood trait with communality at 1
   (see [`boundary_params`](@ref)). Tested before the Hessian, so a boundary fit never reads
   `:degenerate`.
3. `:degenerate`: the observed information is singular or not positive definite, or a Wald SE
   is not finite. A fit does not store its data, so this needs `y` (or a fit with a retained
   data record); without data, or when `confint` does not admit the fit, the Hessian check is
   skipped.
4. `:converged`: otherwise.
"""
function convergence_status(fit::GllvmFit; y::Union{Nothing,AbstractMatrix} = nothing)
    _optimiser_finished(fit) || return :not_converged
    isempty(boundary_params(fit)) || return :boundary
    fit.converged || return :not_converged
    data = y !== nothing ? y :
           (_has_gaussian_record(fit) ? fit.integration.data.responses : nothing)
    if data !== nothing
        ci = try
            confint(fit, data)
        catch e
            e isa ArgumentError || rethrow()
            nothing
        end
        ci !== nothing && _wald_degenerate(ci.pd_hessian, ci.se) && return :degenerate
    end
    return :converged
end

# Apply the Heywood rule at construction time: returns the converged flag to store, and warns.
function _heywood_screen(pars, model, converged::Bool)
    idx = _heywood_traits_from(pars, model)
    isempty(idx) && return converged
    @warn string("Heywood boundary: trait ", join(idx, ", "), " has communality > ",
                 _HEYWOOD_COMMUNALITY, " (its unique variance is ~0 relative to the shared factor); ",
                 "the fit is at a boundary, not an interior optimum, so converged is set to false ",
                 "and convergence_status(fit) is :boundary (kind :heywood in boundary_params(fit)). Traits on very different scales share one ",
                 "σ_eps: standardise or transform the traits, or use pervar = true.")
    return false
end

"""
    fit_gaussian_gllvm(y; K, K_W=0, has_diag=false, K_phy=0,
                       has_phy_unique=false, Σ_phy=nothing, X=nothing,
                       X_lv=nothing,
                       σ_eps_init=1.0, λ_init=nothing, λ_W_init=nothing,
                       λ_phy_init=nothing,
                       σ²_B_init=0.1, σ²_W_init=0.1, σ_phy_init=0.1,
                       β_init=nothing, β_fixed=nothing, alpha_lv_init=nothing,
                       x_tol=1e-8, f_tol=0.0,
                       g_tol=1e-6, iterations=500, optimizer=nothing) -> GllvmFit

L-BFGS minimisation of the closed-form Gaussian marginal NLL via
ForwardDiff gradients. Returns a `GllvmFit` with parameter estimates,
convergence diagnostics, and wall-clock fit time.
Choose an outer method with `optimizer = :lbfgs`, `:bfgs`, `Optim.LBFGS()`, or
`Optim.BFGS()`. `nothing` retains the default L-BFGS method. The fitted object
stores the actual outer attempts; inspect them with [`optimizer_info`](@ref).

Stopping is left to the gradient test (`g_tol`) and the step size (`x_tol`);
the relative objective-change test is off by default (`f_tol = 0.0`, Optim's
own default). A relative `f_tol = 1e-10` stopped iterative fits (phylo-unique,
covariates) with gradients near 3e-3 and Wald SEs up to 0.25% off. Closed-form
single-variance fits take no L-BFGS steps and are unaffected.

Under the hood the optimisation runs on the profile NLL (σ²_eps and
optionally β profiled out analytically, MixedModels.jl-style). The
public API and parameter recovery semantics are unchanged.

J1 behaviour (`K_W = 0`, `has_diag = false`, `X = nothing`,
`K_phy = 0`, `has_phy_unique = false`, `Σ_phy = nothing`) is preserved
unchanged.

Optional extensions:
- J2-A-WD: `K_W::Integer = 0` (W-tier rank), `has_diag::Bool = false`
  (per-trait diagonal RE σ²_B, σ²_W). The W-tier scores are shared by all
  traits of a unit, so `Λ_W` adds the full `Λ_W Λ_Wᵀ` block to the per-unit
  covariance, as in gllvmTMB. With one unit per column of `y`, only
  `Λ Λᵀ + Λ_W Λ_Wᵀ` is identified, not the split between the two tiers
  (likewise only `σ²_B + σ²_W + σ²_eps`). A `K_W > 0` fit reaches the same
  log-likelihood and `sigma_y_site` as a single-tier fit with `K + K_W` axes;
  how `Λ` and `Λ_W` share that covariance depends on the starting values, so
  tier-scoped summaries (`communality`, `proportions`, `extract_Sigma` at
  `level = :unit` / `:unit_obs`, `getLV`) and Wald SEs of single `Λ` / `Λ_W`
  entries should not be interpreted. `fit_gaussian_gllvm` warns once per Julia
  session when `has_diag = true` or `K_W > 0` (a second unidentified fit in
  the same session is silent). To separate between-unit from
  within-unit variation, use `fit_twolevel_gaussian` on repeated
  observations per unit.
- J3 phylogenetic: `K_phy::Integer = 0` (Λ_phy rank),
  `has_phy_unique::Bool = false` (per-trait σ_phy), and
  `Σ_phy::AbstractMatrix` (p × p species covariance, required when
  `K_phy > 0` or `has_phy_unique`).

Optional fixed effects:
- `X::AbstractArray{<:Real, 3}` of shape `(p, n_sites, q)`.
  A zero-column design, or fixing every coefficient to zero, gives the same
  zero-mean model as `X=nothing`.
- `β_init::AbstractVector` of length q (defaults to `zeros(q)`).
- `β_fixed` optionally fixes selected coefficients to zero; pass a Bool vector
  of length q, an integer index vector, or a Dict index=>0.

Optional predictor-informed latent-score mean (C1, ordinary Gaussian unit tier):
- `X_lv::AbstractMatrix` of shape `(n_sites, q_lv)` adds
  `z_total[s, :] = X_lv[s, :] * alpha_lv + z_innovation[s, :]` before the
  unit-tier loadings `Λ` enter the linear predictor.
- `alpha_lv_init::AbstractMatrix` of shape `(q_lv, K)` optionally seeds those
  latent-score predictor coefficients. The fitted `pars.alpha_lv` is
  rotation-dependent; `extract_lv_effects(fit)` returns the rotation-stable
  trait-effect matrix `Λ * alpha_lv'`.
- This C1 path is Gaussian-only. It admits Model A phylogenetic trait-covariance
  blocks (`K_phy > 0` and/or `has_phy_unique`) when `Σ_phy` is supplied, and
  rejects W-tier and diagonal random-effect blocks. Fits that combine fixed
  effects `X` with `X_lv` are point-estimate only for now:
  `confint_lv_effects` currently rejects them until a separate interval
  derivation lands.

The fit's `pars` NamedTuple always contains
`(σ_eps, Λ, β, β_fixed, alpha_lv, Λ_W, σ²_B, σ²_W, Λ_phy, σ_phy, θ_packed)` where
`β_fixed` is a Bool vector, `β` is expanded to the full coefficient length
with fixed entries set to zero, `alpha_lv` is a `q_lv × K` matrix or `nothing`,
and `Λ_W`, `σ²_B`, `σ²_W`, `Λ_phy`, `σ_phy` are `nothing` when the
corresponding flag is off.

Note on `σ_phy` (#136; see the gllvmTMB parity page): `σ_phy` is a signed
parameter of the row model. It enters the likelihood only as the last column
of the augmented phylogenetic loading `Λ_phy_aug = hcat(Λ_phy, σ_phy)`,
through `B = (Λ_phy_aug * Λ_phy_aug') .* Σ_phy`. When `K_phy = 0`, signs are
identified only within each group of rows that `Σ_phy` links by nonzero
entries: inside a group the relative signs set the sign of each cross-trait
entry `B[t, t′]`, but each group's sign can flip on its own without changing
the likelihood. For a tree-derived `Σ_phy` the root's daughter clades are
always separate groups, because `sigma_phy_dense` drops the root edge, so the
global sign anchor pins only the clade that holds the largest `abs(σ_phy)`;
the global flip `σ_phy → -σ_phy` is the sole symmetry only for a supplied
`Σ_phy` that links all rows. The magnitudes `abs.(σ_phy)`
are the per-row scales. When `K_phy ≥ 1`, `σ_phy` is not identified
separately from `Λ_phy`, because rotating it together with a column of
`Λ_phy` leaves the likelihood unchanged; read the implied `B`, and do not
interpret per-entry intervals for `sigma_phy[t]`. With `X_lv`, the fitter
skips both its sign-pattern search and its sign anchor, so it can stop at a
sign pattern that is not the best one. gllvmTMB's `phylo_unique` term (now
spelled `phylo_indep()` on its own, or `phylo_latent(..., unique = TRUE)`
when paired with a latent term) is a different model term: an independent
phylogenetic field for each trait with its own scale
(`exp(log_sd_phy_diag[t])` in the phylo_diag block of gllvmTMB's
`src/gllvmTMB.cpp`, for the paired form). Compare the fitted models
(log-likelihood, implied covariance), not these parameters, and do not expect
them to agree, even in absolute value. The Julia counterparts of those
gllvmTMB terms are `fit_kernel_indep_gllvm` for a standalone `phylo_indep()`
and `fit_phylo_latent_gllvm(...; unique = true)` for the paired form (the
latter a documented extra, not yet a verified twin).
"""
function _fit_gaussian_gllvm_exact(y::AbstractMatrix;
                            K::Integer,
                            K_W::Integer = 0,
                            has_diag::Bool = false,
                            K_phy::Integer = 0,
                            has_phy_unique::Bool = false,
                            Σ_phy::Union{Nothing, AbstractMatrix} = nothing,
                            X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                            X_lv::Union{Nothing, AbstractMatrix} = nothing,
                            σ_eps_init = 1.0,
                            λ_init = nothing,
                            λ_W_init = nothing,
                            λ_phy_init = nothing,
                            σ²_B_init = 0.1,
                            σ²_W_init = 0.1,
                            σ_phy_init = 0.1,
                            β_init = nothing,
                            β_fixed = nothing,
                            alpha_lv_init = nothing,
                            loading_ridge::Real = Inf,
                            x_tol = 1e-8,
                            f_tol = 0.0,
                            g_tol = 1e-6,
                            iterations = 500,
                            optimizer = nothing,
                            _sufficient_stat::Bool = false)
    p, n = size(y)
    τ_ridge = Float64(loading_ridge)
    (isfinite(τ_ridge) && τ_ridge > 0) || isinf(τ_ridge) ||
        throw(ArgumentError("loading_ridge must be positive finite or Inf"))
    default_optimizer = Optim.LBFGS()
    outer_optimizer = _optimizer_method(optimizer, default_optimizer; route = "fit_gaussian_gllvm")
    stages = OptimizerStage[]
    controls = (x_abstol = x_tol, f_reltol = f_tol, g_tol = g_tol,
                iterations = iterations, show_trace = false)
    1 <= K <= p || throw(ArgumentError("K must lie in 1:p (got K = $K, p = $p)"))
    @assert K_W ≥ 0
    @assert K_phy ≥ 0
    n ≥ p || throw(ArgumentError(
        "fit_gaussian_gllvm needs n_sites ≥ p (got n_sites = $n, p = $p). This " *
        "closed-form Gaussian fitter is used by family = Normal() and by " *
        "family = Lognormal(), which fits a Gaussian GLLVM to log(Y). The " *
        "Laplace-fitted families (Poisson, Binomial, NegativeBinomial and the " *
        "rest) accept n_sites < p."))

    if (K_phy > 0 || has_phy_unique) && Σ_phy === nothing
        throw(ArgumentError(
            "Σ_phy is required when K_phy > 0 or has_phy_unique = true"))
    end
    if Σ_phy !== nothing
        size(Σ_phy, 1) == p && size(Σ_phy, 2) == p ||
            throw(ArgumentError(
                "Σ_phy must be p × p; got $(size(Σ_phy)) for p = $p"))
    end

    # Each column of `y` is one unit observed once, so the unit and within-unit
    # tiers are not separately identified (#702, #792). Warn at the point of use.
    has_diag && _warn_unidentified_once(:has_diag,
        "has_diag = true with one observation per unit (each column of Y is one " *
        "unit observed once): the unit-level variances σ²_B and the within-unit " *
        "variances σ²_W enter the likelihood only through σ²_B + σ²_W + σ²_eps, so " *
        "they are not identified. The fit can look converged while its Hessian is " *
        "not positive definite; do not interpret the σ²_B / σ²_W split or their " *
        "standard errors. The total Σ_y and the log-likelihood are unaffected. For " *
        "a between-unit / within-unit decomposition use fit_twolevel_gaussian on " *
        "repeated observations per unit (refs #792). Issued once per Julia session.")
    K_W > 0 && _warn_unidentified_once(:K_W,
        "K_W > 0: the W-tier loadings carry the full cross-trait covariance, so the " *
        "unit (B) and within-unit (W) tiers are not separately identified and the " *
        "split depends on the starting values. Do not interpret tier-scoped " *
        "communality or proportions, extract_Sigma at :unit / :unit_obs, getLV, the " *
        "kernel-separability verdict, or Wald SEs of single Λ / Λ_W entries. The " *
        "total Σ_y and the log-likelihood are unaffected. See the W-tier note in " *
        "?fit_gaussian_gllvm (refs #702). Issued once per Julia session.")

    # Validate X dims if present, then drop fixed-zero columns for the optimiser.
    q_full = 0
    q = 0
    β_fixed_mask = Bool[]
    X_fit = X
    if X !== nothing
        size(X, 1) == p ||
            throw(ArgumentError("X first dim ($(size(X,1))) must equal p ($p)"))
        size(X, 2) == n ||
            throw(ArgumentError("X second dim ($(size(X,2))) must equal n_sites ($n)"))
        q_full = size(X, 3)
        β_fixed_mask = _fixed_zero_mask(β_fixed, q_full, "β_fixed")
        X_fit, _ = _slice_fixed_X(X, β_fixed_mask)
        q = size(X_fit, 3)
        β_init = _fixed_init_free(β_init, β_fixed_mask, "β_init")
    else
        if !(β_fixed === nothing || (β_fixed isa AbstractVector && isempty(β_fixed)))
            throw(ArgumentError("β_fixed requires X"))
        end
    end

    q_lv = 0
    X_lv_fit = X_lv
    if X_lv !== nothing
        K_W == 0 || throw(ArgumentError(
            "X_lv predictor-informed latent scores do not yet support K_W > 0"))
        !has_diag || throw(ArgumentError(
            "X_lv predictor-informed latent scores do not yet support has_diag = true"))
        # Model A: a phylo trait-covariance block (K_phy > 0 and/or has_phy_unique)
        # composes with the X_lv score mean on orthogonal axes — admitted for the
        # Gaussian path. It requires the species covariance Σ_phy.
        (!((K_phy > 0) || has_phy_unique) || Σ_phy !== nothing) || throw(ArgumentError(
            "X_lv with a phylo block (K_phy > 0 or has_phy_unique) requires Σ_phy"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n_sites ($n)"))
        q_lv = size(X_lv, 2)
        q_lv > 0 || throw(ArgumentError("X_lv must have at least one predictor column"))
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

    has_phy_block = (K_phy > 0) || has_phy_unique

    # A finite loading_ridge is gllvmTMB's joint (log σ_eps, Λ) MAP on J1 only.
    # Falling through to the profiled-σ path is not that MAP, so refuse it.
    j1_route = X_lv_fit === nothing && !has_phy_block && K_W == 0 && !has_diag && q == 0
    if isfinite(τ_ridge) && !j1_route
        throw(ArgumentError(
            "finite loading_ridge is only supported on the closed-form Gaussian J1 route " *
            "(no X, no X_lv, no phylogenetic block, K_W = 0, has_diag = false). " *
            "A profiled-σ penalty is not gllvmTMB's MAP."))
    end

    # Build spec for profile NLL
    spec = (q = q, p = Int(p), K_B = Int(K), K_W = Int(K_W),
            has_diag = has_diag, K_phy = Int(K_phy),
            has_phy_unique = has_phy_unique)

    rr_B = rr_theta_len(p, K)
    rr_W = K_W > 0 ? rr_theta_len(p, K_W) : 0
    rr_phy = K_phy > 0 ? rr_theta_len(p, K_phy) : 0

    # ----- Warm-start via PPCA closed-form ML for Λ_B and σ_eps.
    # When the caller did not provide λ_init / σ_eps_init explicitly,
    # use the Tipping & Bishop (1999) closed-form solution as the
    # starting point. This is a multiplicative speedup on top of σ²_eps
    # profile-out: PPCA gives a near-optimal Λ_B for the dominant rank-K
    # piece, so LBFGS converges in a handful of iterations (often 1–5
    # for J1, ~10–20 for J2/J3) instead of 20–50 from the generic init.
    #
    # The PPCA closed form assumes y has zero mean. For the X case we
    # first do an OLS regression to get an initial β̂, then run PPCA on
    # the residuals. The OLS step costs one (q × q) solve and is
    # numerically trivial.
    σ_e₀ = float(σ_eps_init)

    # Default warm-start: only fires when the caller hasn't supplied
    # explicit initial values for Λ_B or σ_eps. This preserves the
    # explicit-init API (tests / experts) while giving the typical
    # caller the PPCA speed-up automatically.
    use_ppca_init = isnothing(λ_init) && (σ_eps_init == 1.0) && K < p
    if use_ppca_init
        # Build "residuals" y_resid for the PPCA: subtract X β̂_OLS if X
        # is provided, else use y directly.
        if X_fit !== nothing && q > 0 && isnothing(β_init)
            # OLS: stack the columns. r_s = y_s - X_s β; minimise sum_s ||r_s||² over β.
            # Build M (q × q) and v (q vec): M = Σ_s X_s' X_s, v = Σ_s X_s' y_s
            M_ols = zeros(Float64, q, q)
            v_ols = zeros(Float64, q)
            for s in 1:n
                Xs = @view X_fit[:, s, :]
                M_ols .+= Xs' * Xs
                v_ols .+= Xs' * @view(y[:, s])
            end
            β_ols = M_ols \ v_ols
            y_resid = similar(y, Float64)
            @inbounds for s in 1:n, t in 1:p
                μ = 0.0
                for k in 1:q
                    μ += X_fit[t, s, k] * β_ols[k]
                end
                y_resid[t, s] = y[t, s] - μ
            end
            Λ_ppca, σ_ppca = ppca_init(y_resid, K)
            σ_e₀ = σ_ppca
            λ_init = Λ_ppca
            if isnothing(β_init)
                β_init = β_ols
            end
        elseif q == 0
            # X === nothing, or X has zero free columns after masking (an
            # all-zero-column X, or every β entry fixed): there is no OLS
            # β̂ to subtract, so PPCA on y directly is the same closed-form
            # warm start as the X === nothing path. Gated on q == 0 rather
            # than X === nothing so a degenerate-but-non-nothing X_fit (a
            # p × n × 0 array from an empty or fully-fixed design) takes
            # the identical warm start as omitting X, instead of silently
            # falling through with no PPCA init at all (default init +
            # σ_eps_init = 1.0), which was the root cause of a ~1e-7
            # divergence in σ_eps / Λ / predict between the two routes
            # despite matching logLik (2026-08-31, S4a).
            Λ_ppca, σ_ppca = ppca_init(y, K)
            σ_e₀ = σ_ppca
            λ_init = Λ_ppca
        end
    end

    # β initial values: only included when β is NOT profiled out (phy path
    # or X-less case). For the non-phy + X case we profile β out via GLS
    # only when the per-evaluation cost is worth it; for q ≤ p we instead
    # keep β in the param vector (cheaper per gradient call at our sizes).
    # The decision: profile β when q ≤ small_threshold. Currently we keep
    # β in the param vector (profile_beta = false) because empirical
    # timing shows it dominates when q is small.
    profile_beta = false  # MixedModels-style β profile-out (off by default)

    do_profile_beta = profile_beta && !has_phy_block && q > 0
    β_in_params = !do_profile_beta && q > 0

    β₀ = if q > 0
        if isnothing(β_init)
            zeros(Float64, q)
        else
            length(β_init) == q ||
                throw(ArgumentError("β_init length ($(length(β_init))) must equal q ($q)"))
            collect(Float64, β_init)
        end
    else
        Float64[]
    end

    # L_B init: if λ_init is on the raw scale, divide by σ_eps_init.
    θ_B₀ = if isnothing(λ_init)
        init_theta_rr(p, K)
    else
        pack_lambda(λ_init ./ σ_e₀)
    end

    θ_W₀ = if K_W > 0
        if isnothing(λ_W_init)
            init_theta_rr(p, K_W)
        else
            pack_lambda(λ_W_init ./ σ_e₀)
        end
    else
        Float64[]
    end

    # C1 predictor-informed latent-score path. We use an explicit Gaussian
    # likelihood instead of the profiled-σ_eps objective because the mean term
    # Λ * alpha_lv' * X_lv depends jointly on Λ and alpha_lv. A separate profile
    # derivation can move this branch onto the fast path later.
    if X_lv_fit !== nothing
        alpha₀ = if alpha_lv_init === nothing
            zeros(Float64, q_lv, K)
        else
            Matrix{Float64}(alpha_lv_init)
        end
        # Model A phylo block init (same packed order as gaussian_lv_nll_packed:
        # σ_phy then θ_rr_phy, appended after Λ_B).
        σ_phy₀ = has_phy_unique ? fill(Float64(σ_phy_init), p) : Float64[]
        θ_phy₀ = K_phy > 0 ? init_theta_rr(p, K_phy) : Float64[]
        params₀ = vcat(β₀, vec(alpha₀), [log(σ_e₀)], θ_B₀, σ_phy₀, θ_phy₀)
        # The explicit (non-profiled) objective carries a free log σ_eps (required
        # because the mean Λ·alpha_lv'·X_lv couples Λ and alpha_lv). With a phylo
        # block the J3 marginal Cholesky can fail when the line search drives
        # σ_eps → 0; return a large finite value there so LBFGS backtracks instead
        # of crashing. AD-safe: a zero-derivative Dual at the rejected point.
        nll = function (params)
            return try
                gaussian_lv_nll_packed(params, y, Int(p), Int(K);
                                       X = X_fit, q = q,
                                       X_lv = X_lv_fit, q_lv = q_lv,
                                       K_phy = Int(K_phy),
                                       has_phy_unique = has_phy_unique,
                                       Σ_phy = Σ_phy)
            catch err
                err isa PosDefException || rethrow(err)
                # _NLL_SENTINEL, not an ad-hoc 1e10: the ad-hoc value sat BELOW
                # the 1e11 screen threshold, so a fit stranded on this penalty
                # plateau would have reported converged=true (the sentinel-escape
                # class, 2026-08-26). Aligned 2026-08-28.
                convert(eltype(params), _NLL_SENTINEL)
            end
        end

        opts = Optim.Options(
            x_abstol = x_tol,
            f_reltol = f_tol,
            g_tol    = g_tol,
            iterations = iterations,
            show_trace = false,
        )
        controls = merge(controls, (optim_options = opts,))

        t0 = time()
        res = Optim.optimize(nll, params₀, outer_optimizer, opts; autodiff = :forward)
        _optimizer_stage!(stages, :primary, outer_optimizer, :forwarddiff, controls, res)
        t1 = time()
        params_hat = Optim.minimizer(res)

        cursor = 0
        β_hat_free = if q > 0
            b = collect(params_hat[(cursor + 1):(cursor + q)])
            cursor += q
            b
        else
            Float64[]
        end
        alpha_hat = reshape(collect(params_hat[(cursor + 1):(cursor + q_lv * K)]),
                            q_lv, K)
        cursor += q_lv * K
        σ_eps_hat = exp(params_hat[cursor + 1])
        cursor += 1
        Λ_hat = unpack_lambda(@view(params_hat[(cursor + 1):(cursor + rr_B)]), p, K)
        cursor += rr_B
        # Model A phylo block (same packed order as gaussian_lv_nll_packed).
        σ_phy_hat = if has_phy_unique
            v = collect(params_hat[(cursor + 1):(cursor + p)]); cursor += p; v
        else
            nothing
        end
        Λ_phy_hat = if K_phy > 0
            rr_phy = rr_theta_len(p, K_phy)
            lp = unpack_lambda(@view(params_hat[(cursor + 1):(cursor + rr_phy)]), p, K_phy)
            cursor += rr_phy
            lp
        else
            nothing
        end
        β_full = X !== nothing ? _expand_fixed_zero(β_hat_free, β_fixed_mask) : β_hat_free

        # Keep the explicit packed vector for reproducibility. Interval engines
        # reject alpha_lv fits until the matching observed-information layout is
        # admitted.
        θ_packed_lv = collect(Float64, params_hat)

        return GllvmFit(
            GllvmModel(Int(p), Int(K), 0, false, Int(K_phy), has_phy_unique),
            (σ_eps = σ_eps_hat,
             Λ = Λ_hat,
             β = β_full,
             β_fixed = collect(Bool, β_fixed_mask),
             alpha_lv = alpha_hat,
             Λ_W = nothing,
             σ²_B = nothing,
             σ²_W = nothing,
             Λ_phy = Λ_phy_hat,
             σ_phy = σ_phy_hat,
             Σ_phy = Σ_phy,
             θ_packed = θ_packed_lv),
            # screened verdict (2026-08-28): a run stranded on the PosDef
            # sentinel plateau must not report converged=true.
            _fit_verdict(res)[1],
            Optim.iterations(res),
            _heywood_screen((σ_eps = σ_eps_hat, Λ = Λ_hat),
                            GllvmModel(Int(p), Int(K), 0, false, Int(K_phy), has_phy_unique),
                            _fit_verdict(res)[2]),
            res,
            t1 - t0,
            nothing,
            _optimizer_record(optimizer, stages; controls = controls, derivative = :forwarddiff,
                              actual = outer_optimizer),
        )
    end

    # J1 loading ridge: match gllvmTMB's joint (log σ_eps, Λ) optimisation with
    # the R-level ridge on Λ. Profiling σ_eps out changes the penalised MAP.
    if isfinite(τ_ridge) && j1_route
        θ_rr₀ = isnothing(λ_init) ? init_theta_rr(p, K) : pack_lambda(λ_init)
        params₀ = vcat(log(σ_e₀), θ_rr₀)
        nll = function (params)
            base = gaussian_nll_packed(params, y, p, K)
            Λ = unpack_lambda(@view(params[2:end]), p, K)
            return base + 0.5 * sum(abs2, Λ) / τ_ridge^2
        end
        opts = Optim.Options(
            x_abstol = x_tol, f_reltol = f_tol, g_tol = g_tol,
            iterations = iterations, show_trace = false)
        controls = merge(controls, (optim_options = opts,))
        t0 = time()
        res = Optim.optimize(nll, params₀, outer_optimizer, opts; autodiff = :forward)
        _optimizer_stage!(stages, :primary, outer_optimizer, :forwarddiff, controls, res)
        t1 = time()
        params_hat = Optim.minimizer(res)
        σ_eps_hat = exp(params_hat[1])
        Λ_hat = unpack_lambda(@view(params_hat[2:end]), p, K)
        logLik = gaussian_marginal_loglik(y, Λ_hat, σ_eps_hat)
        θ_packed = collect(Float64, params_hat)
        _, converged, n_iter = _fit_verdict(res)
        return GllvmFit(
            GllvmModel(Int(p), Int(K), 0, false, 0, false),
            (σ_eps = σ_eps_hat, Λ = Λ_hat, β = Float64[], β_fixed = Bool[],
             alpha_lv = nothing, Λ_W = nothing, σ²_B = nothing, σ²_W = nothing,
             Λ_phy = nothing, σ_phy = nothing, θ_packed = θ_packed),
            logLik, n_iter, converged, res, t1 - t0, nothing,
            _optimizer_record(optimizer, stages; controls = controls,
                derivative = :forwarddiff, actual = outer_optimizer),
        )
    end

    # τ_B, τ_W on log-SD scale: log_τ = 0.5 * log(σ²_init / σ²_eps_init)
    log_τ_B₀ = has_diag ? fill(0.5 * log(σ²_B_init / σ_e₀^2), p) : Float64[]
    log_τ_W₀ = has_diag ? fill(0.5 * log(σ²_W_init / σ_e₀^2), p) : Float64[]

    # ρ_phy on identity (signed) scale: ρ_phy = σ_phy / σ_eps. Signed because
    # σ_phy now uses an identity link — see src/likelihood.jl, src/profile.jl.
    ρ_phy₀ = has_phy_unique ? fill(σ_phy_init / σ_e₀, p) : Float64[]

    θ_phy₀ = if K_phy > 0
        if isnothing(λ_phy_init)
            init_theta_rr(p, K_phy)
        else
            pack_lambda(λ_phy_init ./ σ_e₀)
        end
    else
        Float64[]
    end

    # Assemble profile params0 in the canonical order:
    # [β (if not profiled), log_τ_B, log_τ_W, θ_B, θ_W, ρ_phy, θ_phy]
    params₀ = if β_in_params
        vcat(β₀, log_τ_B₀, log_τ_W₀, θ_B₀, θ_W₀, ρ_phy₀, θ_phy₀)
    else
        vcat(log_τ_B₀, log_τ_W₀, θ_B₀, θ_W₀, ρ_phy₀, θ_phy₀)
    end

    suff_ss = (_sufficient_stat && !has_phy_block && !do_profile_beta) ? _gaussian_suff(y, X_fit, q) : nothing
    nll = params -> gaussian_profile_nll(params, y;
                                          spec = spec, X = X_fit,
                                          Σ_phy = Σ_phy,
                                          profile_beta = do_profile_beta,
                                          suff = suff_ss,
                                          loading_ridge = τ_ridge)

    opts = Optim.Options(
        x_abstol = x_tol,
        f_reltol = f_tol,
        g_tol    = g_tol,
        iterations = iterations,
        show_trace = false,
    )
    controls = merge(controls, (optim_options = opts,))

    t0 = time()
    res = Optim.optimize(nll, params₀, outer_optimizer, opts; autodiff = :forward)
    _optimizer_stage!(stages, :primary, outer_optimizer, :forwarddiff, controls, res)
    t1 = time()

    params_hat = Optim.minimizer(res)

    # Signed-σ_phy: escape sign-pattern basins via greedy single-flip restarts.
    # The identity-link σ_phy lets the optimisation reach any signed value, but
    # LBFGS is a *smooth* optimiser — to move from one sign pattern to another
    # it would have to pass through a saddle where some |σ_phy[t]| ≈ 0, and
    # in practice it gets trapped in the basin of its initial sign pattern.
    # We restore the discrete moves: at each converged point, evaluate the
    # NLL after flipping the sign of each individual σ_phy[t]; if any flip
    # strictly improves, restart LBFGS from the best single flip. Iterate
    # until no single flip helps. Bounded by O(p) outer iterations (each
    # iteration commits one sign change); in practice 0–2 restarts suffice.
    # Without this loop, LBFGS can stall at sign-pattern-local optima that
    # are *not* the global MLE — exactly the seed-17 / signed-MLE pathology
    # the identity link was introduced to fix.
    if has_phy_unique
        q_in_params = β_in_params ? q : 0
        diag_count = has_diag ? 2 * p : 0
        offset_pre_ρ = q_in_params + diag_count + rr_B + rr_W
        ρ_range = (offset_pre_ρ + 1):(offset_pre_ρ + p)
        # If the primary run collapsed ρ_phy to ~0, negating 0 in the sign-flip
        # loop below cannot escape the saddle. Try one restart with signed ρ_phy
        # seeded from the trait means and dampened Λ_B, keeping it only if it
        # strictly lowers the NLL.
        if maximum(abs, params_hat[ρ_range]) < 1e-3
            params_esc = copy(params₀)
            if rr_B > 0
                b_start = q_in_params + diag_count + 1
                params_esc[b_start:(b_start + rr_B - 1)] .*= 0.1
            end
            y_means = vec(mean(y, dims = 2))
            denom = max(σ_e₀, 1e-3)
            for t in 1:p
                sgn = y_means[t] < 0 ? -1.0 : 1.0
                params_esc[ρ_range[t]] = sgn * max(abs(y_means[t]) / denom, 0.5)
            end
            res_esc = Optim.optimize(nll, params_esc, outer_optimizer, opts;
                                     autodiff = :forward)
            accepted_esc = Optim.minimum(res_esc) < Optim.minimum(res) - 1e-8
            _optimizer_stage!(stages, :phy_saddle_escape, outer_optimizer, :forwarddiff,
                              controls, res_esc; accepted = accepted_esc)
            if accepted_esc
                res = res_esc
                params_hat = Optim.minimizer(res)
            end
        end
        max_flip_iters = p + 2  # safety cap
        for _ in 1:max_flip_iters
            nll_current = nll(params_hat)
            best_drop = 0.0
            best_idx  = 0
            for t in 1:p
                trial = copy(params_hat)
                trial[ρ_range[t]] = -trial[ρ_range[t]]
                drop = nll_current - nll(trial)
                if drop > best_drop + 1e-8
                    best_drop = drop
                    best_idx  = t
                end
            end
            best_idx == 0 && break
            # Restart LBFGS from the best single-flipped point.
            params_seed = copy(params_hat)
            params_seed[ρ_range[best_idx]] = -params_seed[ρ_range[best_idx]]
            res_flip = Optim.optimize(nll, params_seed, outer_optimizer, opts;
                                       autodiff = :forward)
            accepted_flip = Optim.minimum(res_flip) < Optim.minimum(res) - 1e-8
            _optimizer_stage!(stages, :sign_flip, outer_optimizer, :forwarddiff, controls,
                              res_flip; accepted = accepted_flip)
            if accepted_flip
                res = res_flip
                params_hat = Optim.minimizer(res)
            else
                break
            end
        end
        t1 = time()  # account for sign-exploration time in cputime
    end

    # Recover user-facing parameters
    rec = profile_recover(params_hat, y;
                          spec = spec, X = X_fit, Σ_phy = Σ_phy,
                          profile_beta = do_profile_beta)
    β_full = if X !== nothing
        _expand_fixed_zero(rec.β, β_fixed_mask)
    else
        rec.β
    end

    # Post-hoc global sign anchor for σ_phy (identity-link, signed).
    # The marginal likelihood is invariant under the joint flip
    # (σ_phy → -σ_phy, φ → -φ) (cross terms
    # B[t,t'] = σ_phy[t]·σ_phy[t']·Σ_phy[t,t'] are bilinear in σ_phy so a
    # *global* sign flip leaves B unchanged). When K_phy = 0 it is the only
    # such symmetry only if Σ_phy links all rows; with zero blocks in Σ_phy
    # (always the case for a tree-derived Σ_phy, whose root edge is dropped)
    # each block can also flip on its own, and this anchor does not pin those.
    # Convention: flip so the largest-magnitude entry has non-negative
    # sign. Estimates are then deterministic up to the flip.
    if has_phy_unique && rec.σ_phy !== nothing
        i_max = argmax(abs.(rec.σ_phy))
        if rec.σ_phy[i_max] < 0
            σ_phy_anchored = -rec.σ_phy
            rec = (logLik = rec.logLik, σ_eps = rec.σ_eps, β = rec.β,
                   Λ_B = rec.Λ_B, Λ_W = rec.Λ_W,
                   σ²_B = rec.σ²_B, σ²_W = rec.σ²_W,
                   Λ_phy = rec.Λ_phy, σ_phy = σ_phy_anchored)
        end
    end

    # Build θ_packed in the *original* (legacy) layout for backward
    # compatibility with consumers that read .pars.θ_packed:
    # [β; log_σ_eps; (log_σ_B; log_σ_W if has_diag);
    #  θ_rr_B; θ_rr_W; (σ_phy if has_phy_unique, identity link); θ_rr_phy]
    legacy_pieces = Any[]
    if q > 0
        push!(legacy_pieces, rec.β)
    end
    push!(legacy_pieces, [log(rec.σ_eps)])
    if has_diag
        push!(legacy_pieces, log.(sqrt.(rec.σ²_B)))
        push!(legacy_pieces, log.(sqrt.(rec.σ²_W)))
    end
    push!(legacy_pieces, pack_lambda(rec.Λ_B))
    if K_W > 0
        push!(legacy_pieces, pack_lambda(rec.Λ_W))
    end
    if has_phy_unique
        # Identity link: store signed σ_phy values directly (no log).
        push!(legacy_pieces, collect(rec.σ_phy))
    end
    if K_phy > 0
        push!(legacy_pieces, pack_lambda(rec.Λ_phy))
    end
    θ_packed_legacy = reduce(vcat, legacy_pieces)

    return GllvmFit(
        GllvmModel(Int(p), Int(K), Int(K_W), has_diag,
                   Int(K_phy), has_phy_unique),
        (σ_eps = rec.σ_eps,
         Λ = rec.Λ_B,
         β = β_full,
         β_fixed = collect(Bool, β_fixed_mask),
         alpha_lv = nothing,
         Λ_W = rec.Λ_W,
         σ²_B = rec.σ²_B,
         σ²_W = rec.σ²_W,
         Λ_phy = rec.Λ_phy,
         σ_phy = rec.σ_phy,
         θ_packed = θ_packed_legacy),
        rec.logLik,
        Optim.iterations(res),
        # screened (2026-08-28), defensively: this legacy path's objective
        # (gaussian_profile_nll) has no catch/sentinel return today, so the
        # screen only guards against a future one; logLik stays the
        # recomputed closed-form value.
        _heywood_screen((σ_eps = rec.σ_eps, Λ = rec.Λ_B),
                        GllvmModel(Int(p), Int(K), Int(K_W), has_diag, Int(K_phy), has_phy_unique),
                        _fit_verdict(res)[2]),
        res,
        t1 - t0,
        nothing,
        _optimizer_record(optimizer, stages; controls = controls, derivative = :forwarddiff,
                          actual = outer_optimizer),
    )
end
