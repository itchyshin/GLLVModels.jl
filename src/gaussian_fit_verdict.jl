# Post-fit convergence contract for `fit_gaussian_gllvm` when a phylogenetic
# loading block is present (`K_phy > 0`). Covers #1163 (#505 class): Optim can
# report convergence at `Λ_phy ≈ 0` with the same marginal likelihood as the
# no-phylo-block model while a better interior point exists.

const _GAUSSIAN_NEWTON_SE_TOL = 1e-3
const _GAUSSIAN_LAMBDA_PHY_ZERO_TOL = 1e-6

# Scale-relative boundary rule for Λ_phy: ‖Λ_phy‖ < tol * max(1, ‖Λ‖, σ_eps).
# Shared by the verdict and its tests so the two cannot drift apart.
function _gaussian_lambda_phy_at_boundary(pars::NamedTuple)
    Λ_phy = pars.Λ_phy
    Λ_phy === nothing && return false
    scale = max(1.0, pars.Λ === nothing ? 0.0 : norm(pars.Λ), Float64(pars.σ_eps))
    return norm(Λ_phy) < _GAUSSIAN_LAMBDA_PHY_ZERO_TOL * scale
end

function _gaussian_newton_se_max(fit::GllvmFit, y,
                                 X::Union{Nothing, AbstractArray{<:Real, 3}},
                                 Σ_phy::Union{Nothing, AbstractMatrix})
    θ̂ = fit.pars.θ_packed
    nll = _confint_reconstruct_nll(fit, y, X, Σ_phy)
    g = ForwardDiff.gradient(nll, θ̂)
    all(isfinite, g) || return Inf
    H = try
        ForwardDiff.hessian(nll, θ̂)
    catch err
        err isa InterruptException && rethrow()
        return Inf
    end
    all(isfinite, H) || return Inf
    pins = _lambda_constraint_pinned_theta_indices(fit)
    free = setdiff(1:length(θ̂), pins)
    isempty(free) && return 0.0
    _, se_free, pd = _gaussian_wald_covariance_from_hessian(H[free, free], length(free))
    pd || return Inf
    F = cholesky(Symmetric(H[free, free]); check = true)
    step = F \ g[free]
    m = 0.0
    @inbounds for (r, j) in enumerate(free)
        se = se_free[r]
        (isfinite(se) && se > 0) || return Inf
        m = max(m, abs(step[r]) / se)
    end
    return m
end

#=
    _gaussian_gllvm_convergence_verdict(model, pars, y, X, Σ_phy, res, g_tol)
        -> (converged::Bool, status::Symbol, pd_hessian::Bool)

Shinichi convergence rule for Gaussian GLLVM fits with `K_phy > 0`. Failure
reasons are chosen in order: `:not_converged`, `:boundary`, `:degenerate`
(first match wins). `pd_hessian` is the measured Wald-Hessian positive-definiteness
flag; it is `false` when the verdict returned before the Hessian was evaluated
(`:not_converged` on the gradient check, `:boundary`). On the `X_lv` path it is the
Hessian of the fitter objective (`nll_lv`), since Wald covariance is not admitted there.
=#
function _gaussian_gllvm_convergence_verdict(model::GllvmModel, pars::NamedTuple,
        y::AbstractMatrix, X, Σ_phy, res, g_tol::Real; nll_lv = nothing)
    loglik, _, _ = _fit_verdict(res)
    isfinite(loglik) || return (false, :not_converged, false)
    optim_converged = Optim.converged(res)
    gres = Optim.g_residual(res)
    if !optim_converged || !isfinite(gres) || gres > g_tol
        return (false, :not_converged, false)
    end
    if _gaussian_lambda_phy_at_boundary(pars)
        return (false, :boundary, false)
    end
    fit_stub = GllvmFit(model, pars, loglik, Optim.iterations(res), false, res,
                        0.0, nothing, nothing, _fit_unavailable_convergence(loglik))
    # Wald covariance is not admitted on the X_lv path (confint refuses it), so
    # the SE-based checks cannot run there. Instead require a positive-definite
    # Hessian of the fitter objective (nll_lv) at the optimum: a flat or
    # saddle direction (e.g. unidentified Λ_phy under a near-null Σ_phy) is :degenerate.
    if _has_lv_predictor(fit_stub)
        nll_lv === nothing && return (true, :converged, false)
        θ̂ = fit_stub.pars.θ_packed
        H = try
            ForwardDiff.hessian(nll_lv, θ̂)
        catch err
            err isa InterruptException && rethrow()
            return (false, :degenerate, false)
        end
        _, se_lv, pd_lv = _gaussian_wald_covariance_from_hessian(H, length(θ̂))
        (pd_lv && all(isfinite, se_lv)) || return (false, :degenerate, false)
        return (true, :converged, true)
    end
    _, _, _, _, se_all, pd = _confint_gaussian_wald_covariance(fit_stub, y, X, Σ_phy)
    if !pd || any(!isfinite, se_all)
        return (false, :degenerate, pd)
    end
    newton_max = _gaussian_newton_se_max(fit_stub, y, X, Σ_phy)
    if !isfinite(newton_max) || newton_max > _GAUSSIAN_NEWTON_SE_TOL
        return (false, :not_converged, pd)
    end
    return (true, :converged, pd)
end

#=
    _gaussian_phylo_fit_convergence(status, pd_hessian, loglik, res, pars) -> FitConvergence

Wrap the verdict `status` of `_gaussian_gllvm_convergence_verdict` in the shared
`FitConvergence` record (one verdict path; SHINICHI-1753-1118 fields). Gradient
and Hessian evidence the verdict already used is summarised from the Optim result;
`:boundary` names `Λ_phy`.
=#
function _gaussian_phylo_fit_convergence(status::Symbol, pd::Bool, loglik::Real, res, pars::NamedTuple)
    obj = Float64(-loglik)
    gres = Optim.g_residual(res)
    rel = isfinite(gres) ? gres / max(1.0, abs(obj)) : Inf
    boundary = status === :boundary ? ["Λ_phy"] : String[]
    return FitConvergence(status, Optim.converged(res), rel, rel, pd, false, obj,
        Float64(loglik), 0.0, pd, String[], :ml, true, boundary)
end
