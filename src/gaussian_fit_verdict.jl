# Verdict on a finished Gaussian fit that sits at a limit of the model, and the public
# accessors that say so (#1284, #1163, #1179). The rule: `converged = true` only at an
# interior optimum. At a limit the estimates and the log-likelihood are kept, `converged` is
# false, and one warning names the parameter.

# Communality above which a trait counts as a Heywood case (approved 25 Dec 2026).
const _HEYWOOD_COMMUNALITY = 0.999

# Phylogenetic standard deviation, relative to the other scales of the model, below which the
# whole phylogenetic block counts as zero.
const _GAUSSIAN_PHY_ZERO_TOL = 1e-4

# Traits whose communality exceeds the cut. Only the shared-σ_eps model is screened (no
# per-trait B/W variances, no phylogenetic block), where the unique variance is σ_eps^2. With
# K = p (`fit_dep_gllvm`) the data fix only ΛΛ' + σ_eps^2 I, so the split means nothing.
function _heywood_traits_from(pars, model::GllvmModel)
    (model.has_diag || model.K_phy > 0 || model.has_phy_unique) && return Int[]
    model.K >= model.p && return Int[]
    shared = vec(sum(abs2, pars.Λ; dims = 2))
    pars.Λ_W === nothing || (shared .+= vec(sum(abs2, pars.Λ_W; dims = 2)))
    σ² = pars.σ_eps^2
    return findall(s -> s / (s + σ²) > _HEYWOOD_COMMUNALITY, shared)
end

# Is the whole phylogenetic block zero? Its standard deviation, with the size of Σ_phy
# included, is compared with the larger of ‖Λ‖ and σ_eps, so the units of the response and of
# the tree do not matter. With `σ_phy` next to `Λ_phy` the two are one block: a rotation moves
# one into the other.
function _gaussian_phy_at_boundary(pars, Σ_phy)
    Σ_phy === nothing && return false
    block = (pars.Λ_phy === nothing ? 0.0 : sum(abs2, pars.Λ_phy)) +
            (pars.σ_phy === nothing ? 0.0 : sum(abs2, pars.σ_phy))
    size_phy = mean(diag(Σ_phy))
    return sqrt(block * max(size_phy, 0.0)) <
           _GAUSSIAN_PHY_ZERO_TOL * max(norm(pars.Λ), Float64(pars.σ_eps))
end

# Positive-definite curvature at a stop, with each parameter scaled by its own curvature. A
# direction that the data do not identify leaves a zero eigenvalue up to rounding.
function _gaussian_curvature_pd(nll, x::AbstractVector)
    H = _fit_objective_hessian(nll, x)
    all(isfinite, H) || return false
    d = diag(H)
    all(>(0), d) || return false
    s = inv.(sqrt.(d))
    return eigmin(Symmetric(s .* H .* s')) > sqrt(eps(Float64))
end

# Verdict of `_fit_gaussian_gllvm_exact` for a fit whose stop was judged by
# `_gaussian_judge_stop!`. The first reason that applies wins: the stop itself, a limit, then
# (with `Λ_phy` only) a curvature that is not positive definite. That Hessian costs about as
# much as the fit, so it is taken for at most `_GAUSSIAN_STOP_GAIN_DENSE_MAX` parameters, as in
# `_gaussian_stop_gain`. `nll` and `x` are the objective and the stop, `blocks` the judging
# coordinates. Returns `(converged, FitConvergence)`.
# `flag_limits = false` is for bootstrap refits: a simulated data set at a limit is a draw like
# any other, so it stays in the bootstrap sample as before.
function _gaussian_limit_verdict(model::GllvmModel, pars, loglik::Real, res, stop_ok::Bool,
        Σ_phy, nll, x, blocks; flag_limits::Bool = true)
    phylo = model.K_phy > 0 || model.has_phy_unique
    flag_limits && (phylo || stop_ok) ||
        return stop_ok, _fit_unavailable_convergence(loglik)
    boundary = !stop_ok ? String[] :
        _gaussian_phy_at_boundary(pars, Σ_phy) ?
            vcat(model.K_phy > 0 ? ["Λ_phy"] : String[],
                 model.has_phy_unique ? ["σ_phy"] : String[]) :
            [string("trait ", t) for t in _heywood_traits_from(pars, model)]
    check_pd = stop_ok && isempty(boundary) && model.K_phy > 0 &&
        length(x) <= _GAUSSIAN_STOP_GAIN_DENSE_MAX
    pd = check_pd &&
        _gaussian_curvature_pd(z -> nll(_gaussian_fit_coords(z, blocks)),
                               _gaussian_judging_coords(x, blocks))
    status = !stop_ok ? :not_converged :
             !isempty(boundary) ? :boundary :
             check_pd && !pd ? :degenerate : :converged
    status === :converged && model.K_phy == 0 &&
        return true, _fit_unavailable_convergence(loglik)
    _warn_gaussian_limit(status, boundary, phylo)
    status in (:boundary, :degenerate) && _gaussian_residual_left(pars) && _note_fit_at_limit()
    gres = Optim.g_residual(res)
    rel = isfinite(gres) ? gres / max(1.0, abs(loglik)) : Inf
    return status === :converged, FitConvergence(status, stop_ok, rel, rel, pd, false,
        Float64(loglik), Float64(loglik), 0.0, pd, String[], :ml, true, boundary)
end

# Is there a residual variance left at all? Responses that `K` latent variables reproduce exactly
# drive the shared σ_eps to zero (up to rounding), and the log-likelihood has no upper bound.
_gaussian_residual_left(pars) =
    pars.σ_eps > 1e-7 * maximum(t -> norm(view(pars.Λ, t, :)), axes(pars.Λ, 1); init = 0.0)

# The refit used by the Gaussian bootstrap routes: a refit at a limit is kept.
_gaussian_bootstrap_refit(y; kwargs...) = fit_gaussian_gllvm(y; kwargs..., _flag_limits = false)

# Start for a `σ_phy` that ended at zero: half the root mean square of `y`, on the scale of
# Σ_phy, so neither the units of `y` nor the height of the tree matters (#1179).
_scaled_sigma_phy_start(y, Σ_phy) =
    0.5 * sqrt(mean(abs2, y)) / sqrt(max(mean(diag(Σ_phy)), floatmin(Float64)))

function _warn_gaussian_limit(status::Symbol, boundary, phylo::Bool)
    if status === :boundary && phylo
        @warn string("fit_gaussian_gllvm: the phylogenetic effect ended at zero (",
            join(boundary, ", "), "), so this is the model without it. The estimates are kept ",
            "and the fit is reported as not converged; convergence_status(fit) is :boundary. ",
            "Try other starting values, or fit without the phylogenetic block.")
    elseif status === :boundary
        @warn string("fit_gaussian_gllvm: Heywood boundary: ", join(boundary, ", "),
            " has communality above ", _HEYWOOD_COMMUNALITY, ", so almost no variance is left ",
            "for the residual. The estimates are kept and the fit is reported as not converged; ",
            "convergence_status(fit) is :boundary. One σ_eps is shared by all traits: put the ",
            "traits on similar scales, or use pervar = true.")
    elseif status === :degenerate
        @warn string("fit_gaussian_gllvm: the curvature at the estimates is not positive ",
            "definite, so some parameters are not identified by these data. The estimates are ",
            "kept and the fit is reported as not converged; convergence_status(fit) is ",
            ":degenerate.")
    end
    return nothing
end

# The Heywood screen for a Gaussian fit that was not finished by `_fit_gaussian_gllvm_exact`
# (masked, offset, AGHQ, `loading_ridge` and `lambda_constraint` fits). Same rule, same warning.
# `log_prior` is the penalty of a fit with a loading ridge.
function _gaussian_heywood_screen(fit::GllvmFit; log_prior::Real = 0.0)
    fit.converged || return fit
    traits = _heywood_traits_from(fit.pars, fit.model)
    isempty(traits) && return fit
    boundary = [string("trait ", t) for t in traits]
    _warn_gaussian_limit(:boundary, boundary, false)
    _gaussian_residual_left(fit.pars) && _note_fit_at_limit()
    penalized = !iszero(log_prior)
    record = FitConvergence(:boundary, true, NaN, NaN, false, penalized, fit.logLik + log_prior,
        fit.logLik, log_prior, false, String[], penalized ? :penalised : :ml, true, boundary)
    return GllvmFit(fit.model, fit.pars, fit.logLik, fit.n_iter, false, fit.optim_result,
        fit.cputime, fit.integration, fit.optimizer_info, record)
end

"""
    heywood_traits(fit::GllvmFit) -> Vector{Int}

Indices of the traits at a Heywood boundary: communality above $(_HEYWOOD_COMMUNALITY) in a
Gaussian fit with one residual variance shared by all traits. Empty when there is none, and
for fits that are not screened: those with per-trait variances, a phylogenetic block, or as
many latent variables as traits.
"""
heywood_traits(fit::GllvmFit) = _heywood_traits_from(fit.pars, fit.model)

"""
    boundary_params(fit::GllvmFit) -> Vector{@NamedTuple{name::String, kind::Symbol}}

Parameters of a Gaussian fit that sit at a limit, one `(name, kind)` for each. A Heywood
trait is `(name = "trait 8", kind = :heywood)`; a phylogenetic block that ended at zero is
`(name = "Λ_phy", kind = :zero_variance)`, and the same for `σ_phy`. Empty when there is none.
"""
function boundary_params(fit::GllvmFit)
    out = [(name = string("trait ", t), kind = :heywood) for t in heywood_traits(fit)]
    for name in fit.convergence.boundary_params
        name in ("Λ_phy", "σ_phy") && push!(out, (name = name, kind = :zero_variance))
    end
    return out
end

"""
    convergence_status(fit::GllvmFit; y = nothing, X = nothing, Σ_phy = nothing) -> Symbol

Why a Gaussian fit is, or is not, reported as converged. The first that applies:

1. `:not_converged`: the search did not finish at an optimum.
2. `:boundary`: a parameter is at a limit; [`boundary_params`](@ref) names it.
3. `:degenerate`: the curvature is not positive definite, so some parameters are not
   identified. Fits with phylogenetic loadings (`K_phy > 0`) and at most 100 parameters are
   checked when they are made.
   Any other fit is checked here when you give the responses `y` that it was made from, or
   when the fit stores them. Give `X` too if the fit was made with covariates, and `Σ_phy` if
   it has a phylogenetic block. Without `y` this check is skipped, and it is always skipped for
   fits with `X_lv`. For a fit with a `loading_ridge` it looks at the likelihood without the ridge.
4. `:converged`.

`fit.converged` is `false` for 1 and 2, and for 3 in a fit that was checked when it was made.

An `ArgumentError` says so when `y`, `X` or `Σ_phy` does not have the size of the data in the
fit, or when `y` is given without the `X` or `Σ_phy` that the fit needs.
"""
function convergence_status(fit::GllvmFit; y::Union{Nothing, AbstractMatrix} = nothing,
        X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        Σ_phy::Union{Nothing, AbstractMatrix} = nothing)
    y === nothing || _check_status_data(fit, y, X, Σ_phy)
    if !fit.converged
        c = fit.convergence
        return c.optimizer_finished && c.status in (:boundary, :degenerate) ? c.status :
               :not_converged
    end
    data = y !== nothing ? y :
           _has_gaussian_record(fit) ? fit.integration.data.responses : nothing
    (data === nothing || _has_lv_predictor(fit)) && return :converged
    ci = confint(fit, data; X = X, Σ_phy = Σ_phy)
    return ci.pd_hessian && all(isfinite, ci.se) ? :converged : :degenerate
end

# The Hessian in `convergence_status` is that of the fitted model only when it gets the data and
# the covariates of the fit.
function _check_status_data(fit::GllvmFit, y, X, Σ_phy)
    p, n = fit.model.p, get(fit.pars, :n_sites, size(y, 2))
    size(y) == (p, n) || throw(ArgumentError(
        "convergence_status: `y` has size $(size(y)), but the fit was made from $p traits " *
        "(rows) and $n sites (columns). Pass the matrix given to the fitter"))
    # The fit stores its own design, or the check is skipped.
    (_has_gaussian_record(fit) || _has_lv_predictor(fit)) && return nothing
    q = fit.pars.β === nothing ? 0 : length(fit.pars.β)
    X === nothing && q > 0 && !_has_intercept_design(fit) && throw(ArgumentError(
        "convergence_status: this fit has covariates, so `y` alone does not give its " *
        "curvature. Pass `X` too, the design array given to the fitter"))
    Σ_phy === nothing && (fit.model.K_phy > 0 || fit.model.has_phy_unique) && throw(ArgumentError(
        "convergence_status: this fit has a phylogenetic block. Pass `Σ_phy` too, the matrix " *
        "given to the fitter"))
    return nothing
end
