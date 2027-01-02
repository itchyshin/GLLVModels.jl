# Per-trait intercepts for the public Gaussian route.
#
# `fit_gaussian_gllvm(Y; K)` documents `X = nothing` as a zero mean, and the R
# bridge relies on that by centring Y itself. The public entry point
# `fit_gllvm(Y; family = Normal(), K)` must instead estimate one intercept per
# trait, as every other family on that entry point does and as gllvmTMB's
# `value ~ 0 + trait + latent(...)` does. This file supplies that route and the
# tag that lets post-fit helpers apply the intercepts when `X` is omitted.

# X[t, s, t] = 1: one intercept column per trait, identical at every site.
function _trait_intercept_design(p::Integer, n::Integer)
    X = zeros(Float64, p, n, p)
    @inbounds for t in 1:p, s in 1:n
        X[t, s, t] = 1.0
    end
    return X
end

# X[t, s, 1] = 1: one intercept shared by every trait. Phylogenetic fits use
# this, because the phylogenetic effect J_n ⊗ B is constant across sites within
# a species and a free per-species intercept would absorb it.
_common_intercept_design(p::Integer, n::Integer) = ones(Float64, p, n, 1)

_has_trait_intercepts(fit::GllvmFit) =
    get(fit.pars, :mean_design, nothing) === :trait_intercepts

_has_common_intercept(fit::GllvmFit) =
    get(fit.pars, :mean_design, nothing) === :common_intercept

# True when the fit estimated an intercept design without a caller-supplied X.
_has_intercept_design(fit::GllvmFit) = _has_trait_intercepts(fit) || _has_common_intercept(fit)

# The intercept design of such a fit at `n` sites.
_intercept_design(fit::GllvmFit, n::Integer) =
    _has_common_intercept(fit) ? _common_intercept_design(fit.model.p, n) :
                                 _trait_intercept_design(fit.model.p, n)

# The per-trait intercept values (length p) of such a fit.
_intercept_mean(fit::GllvmFit) =
    _has_common_intercept(fit) ? fill(fit.pars.β[1], fit.model.p) : fit.pars.β

# The mean design a post-fit routine should use: the caller's `X` when given,
# else the intercept design for a fit that estimated intercepts (`n` sites),
# else `nothing` (zero mean).
_mean_X(fit::GllvmFit, X, n) =
    X === nothing && n !== nothing && _has_intercept_design(fit) ?
        _intercept_design(fit, n) : X

# Gaussian confint/profile paths rebuild the NLL from stored parameters. When the
# fit estimated coefficients β against an explicit design, the same `X` must be
# supplied (trait-intercept fits record `:mean_design` and are filled by `_mean_X`).
# Coefficients held at zero (`β_fixed`) need no design, and a fit that kept its data
# record reuses the stored design.
function _confint_mean_X(fit::GllvmFit, X, n, caller::AbstractString)
    X = _mean_X(fit, X, n)
    _has_gaussian_record(fit) && return X
    q = fit.pars.β === nothing ? 0 : length(fit.pars.β)
    q_free = count(!, _pars_fixed_mask(fit.pars, :β_fixed, q))
    q_free > 0 && X === nothing && throw(ArgumentError(
        "$caller requires the design matrix `X` used when fitting (pass the same " *
        "`X` as `fit_gaussian_gllvm` / `fit_gllvm`); without it the likelihood cannot be rebuilt"))
    return X
end

# _fit_gaussian_trait_intercepts(Y; K, kwargs...) -> GllvmFit
#
# Gaussian GLLVM with one estimated intercept per trait: the model behind
# `fit_gllvm(Y; family = Normal(), K)` when no `X` is supplied. It calls
# `fit_gaussian_gllvm` with the design `X[t, s, t] = 1`, so the
# intercepts `fit.pars.β` (length `p`) are optimised jointly with `Λ` and `σ_eps`
# and are counted by `nobs`/`aic`/`bic`. With complete data they equal the trait
# means of `Y`.
#
# The fit records `pars.mean_design = :trait_intercepts`, so `getLV`, `predict`,
# `residuals` and `simulate` apply the intercepts when called without `X`.
# Supplying `X` defines the complete mean instead (no intercept is added) and is
# passed through unchanged. `lambda_constraint` still requires a zero-mean fit
# and is passed through unchanged. A phylogenetic fit (`Σ_phy` supplied) gets one
# common intercept instead (`pars.mean_design = :common_intercept`, `β` length 1).
# Reject complete-data intercept fits whose Gaussian profile likelihood is
# unbounded above because the intercept(s) (and rank-K loadings) interpolate Y
# with zero residual variance (e.g. n = 1, all rows constant, or partial
# constant/collinear rows leaving rank(R) ≤ K for K < p or rank(R) < p for K = p).
function _check_gaussian_intercept_variance(Y::AbstractMatrix, K::Integer, common::Bool)
    p, n = size(Y)
    # Out-of-range K and n < p (including n = 1, p > 1) delegate to fit_gaussian_gllvm's
    # canonical K / n_sites ≥ p ArgumentErrors rather than suggesting a zero-mean fit.
    (1 <= K <= p && n >= p) || return nothing
    all(v -> v isa Real && isfinite(v), Y) || return nothing
    if n < 2
        throw(ArgumentError(
            "fit_gllvm(family = Normal()): estimating an intercept requires at least " *
            "2 sites (got n_sites = $n, p = $p); with n_sites = 1 the intercept fits Y " *
            "exactly, leaving zero residual variance and an unbounded likelihood. " *
            "Call fit_gaussian_gllvm(Y; K = $K) for a zero-mean fit."))
    end
    if common
        all(==(Y[1, 1]), Y) || return nothing
        throw(ArgumentError(
            "fit_gllvm(family = Normal()): Y is constant across all traits and sites, " *
            "so the common intercept fits Y exactly, leaving zero residual variance and " *
            "an unbounded likelihood. Call fit_gaussian_gllvm(Y; K = $K) for a zero-mean fit."))
    end
    all_const = all(t -> all(==(Y[t, 1]), @view(Y[t, :])), 1:p)
    if all_const
        throw(ArgumentError(
            "fit_gllvm(family = Normal()): every trait row of Y is constant across sites, " *
            "so per-trait intercepts fit Y exactly, leaving zero residual variance and an " *
            "unbounded likelihood. Drop constant traits or call fit_gaussian_gllvm(Y; K = $K) " *
            "for a zero-mean fit."))
    end
    has_const_row = any(t -> all(==(Y[t, 1]), @view(Y[t, :])), 1:p)
    if has_const_row || (K == p && n == p)
        R = Matrix{Float64}(Y)
        scale = norm(R)
        @inbounds for t in 1:p
            μ = mean(@view(R[t, :]))
            for s in 1:n
                R[t, s] -= μ
            end
        end
        sv = svdvals(R)
        tol = max(p, n) * eps(Float64) * max(sv[1], scale)
        idx = K < p ? Int(K) + 1 : Int(p)
        if sv[idx] <= tol
            throw(ArgumentError(
                "fit_gllvm(family = Normal()): after subtracting per-trait intercepts, " *
                "the residual matrix has rank below $(min(Int(K) + 1, p)) " *
                "(p = $p, n_sites = $n, K = $K), leaving zero residual variance and an " *
                "unbounded Gaussian profile likelihood. Drop constant or collinear traits, " *
                "reduce K, or call fit_gaussian_gllvm(Y; K = $K) for a zero-mean fit."))
        end
    end
    return nothing
end

function _fit_gaussian_trait_intercepts(Y::AbstractMatrix; K::Integer, kwargs...)
    p, n = size(Y)
    # One cell cannot carry a mean as well as the latent variance. An `X` with a non-zero
    # entry is a mean too, so the check comes before the `X` route. An all-zero `X` leaves
    # the zero-mean model and is passed through.
    X_user = get(kwargs, :X, nothing)
    has_mean = X_user === nothing ? get(kwargs, :lambda_constraint, nothing) === nothing :
                                    any(!iszero, X_user)
    if p == 1 && n == 1 && has_mean
        throw(ArgumentError(
            "fit_gllvm(...; family = Normal()) needs at least two sites when p = 1 to estimate " *
            "a mean (trait intercept or `X` coefficient) jointly with latent factors " *
            "(one species × one site is not supported). " *
            "For a single response cell use fit_gaussian_gllvm(Y; K), which fits a zero-mean model " *
            "(refs #1501)."))
    end
    if X_user !== nothing || get(kwargs, :lambda_constraint, nothing) !== nothing
        return fit_gaussian_gllvm(Y; K = K, kwargs...)
    end
    rest = Base.structdiff((; kwargs...), NamedTuple{(:X,)})
    # The phylogenetic effect J_n ⊗ B is constant across sites within a species,
    # so a free per-species intercept would absorb it and drive σ_phy to zero.
    common = get(kwargs, :Σ_phy, nothing) !== nothing
    mask_kw = get(kwargs, :mask, nothing)
    if (mask_kw === nothing || (mask_kw isa AbstractArray{Bool} && size(mask_kw) == (p, n) && all(mask_kw))) &&
       get(kwargs, :offset, nothing) === nothing
        _check_gaussian_intercept_variance(Y, K, common)
    end
    X = common ? _common_intercept_design(p, n) : _trait_intercept_design(p, n)
    fit = fit_gaussian_gllvm(Y; K = K, X = X, rest...)
    pars = merge(fit.pars, (mean_design = common ? :common_intercept : :trait_intercepts,))
    return GllvmFit(fit.model, pars, fit.logLik, fit.n_iter, fit.converged,
                    fit.optim_result, fit.cputime, fit.integration, fit.optimizer_info,
                    fit.convergence)
end
