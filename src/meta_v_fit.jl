# Internal ML fit of the gllvmTMB Gaussian known-V marginal.
#
# gllvmTMB (R/fit-multi.R, Laplace / equalto path, not the known_sigma_eps
# exact-pair route) prepares V <- V + diag(1e-8, n) and puts e ~ N(0, V)
# on the linear predictor next to an observation SD sigma = exp(log_sigma_eps).
# The Gaussian integral is exact, so the marginal is
#
#     y ~ N(X β, σ² I + V + 1e-8 I)
#
# under ML (REML = FALSE). meta_V and meta_known_V are markers only; the
# matrix arrives separately, as known_V does in R. This function is not
# exported: a public name is a decision, not part of this pin.

# Same ridge as `V <- V + diag(1e-8, nrow(V))` on the Laplace equalto path.
const _KNOWN_V_LAPLACE_RIDGE = 1e-8

"""
    _fit_gaussian_known_v(y, X, V, marker::MetaVTerm; reml=false, algorithm=nothing)

Internal maximum-likelihood fit of the Gaussian known-sampling-covariance
marginal used by gllvmTMB's `meta_V` / `meta_known_V` + `known_V` route.

`y` is the long response (length `n`). `X` is the fixed-effect design
gllvmTMB stores as `X_fix` (`n × q`, full column rank), typically trait
intercepts from `~ 0 + trait`. `V` is the known sampling covariance
(`n × n`). `marker` is the [`MetaVTerm`](@ref) from [`meta_V`](@ref) or
[`meta_known_V`](@ref); both record `type = "exact"` and select this fit.

The marginal covariance is `σ² I + V + 1e-8 I`. `σ² = exp(2 log_σ)` is
the observation residual variance (`log_sigma_eps` in gllvmTMB). The
`1e-8` diagonal is the Laplace preparation ridge, not a free parameter.
Standard errors are the square roots of the diagonal of the inverse
observed Hessian of the marginal negative log-likelihood in
`(β, log_σ)`. `se_sigma2` is the delta-method standard error
`2 σ² se(log_σ)`.

Not exported. `@formula` does not call this function.

The return is a named tuple with `beta`, `se_beta`, `sigma2`,
`se_log_sigma`, `se_sigma2`, `loglik`, `converged`, and `marker_type`.

When the data show no variation beyond `V`, the best `σ²` is zero, the lower
boundary. The fit counts as there when `σ²` is below `1e-8`, or below `1e-8`
times the smallest eigenvalue of `V` if that is larger. It then warns once and
returns `converged = false` with `se_log_sigma` and `se_sigma2` equal to `NaN`.
Every other number is kept: `beta`, `se_beta`, `sigma2` as the search left it,
and `loglik`.

`reml = true` (experimental) maximises the restricted likelihood instead, by AI-REML or, with
`algorithm = :lbfgs`, by L-BFGS. This likelihood can have several maxima when the
sampling variances differ much, so 60 values of `σ` are tried first. The fields are the same, with
`loglik` the restricted log-likelihood, `se_beta` from generalised least squares at the estimated
`σ²`, and four more: `reml = true`, `status`, `algorithm` and `fallback_used`. With no variation beyond `V`,
`status` is `:boundary`, `sigma2` is exactly zero and every other number is that of the
fixed-effect meta-analysis. The diagonal added to `V` is `1e-8` of each sampling variance, not `1e-8`, so
the units of `y` do not matter.
"""
function _fit_gaussian_known_v(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        V::AbstractMatrix{<:Real}, marker::MetaVTerm; reml::Bool=false,
        algorithm::Union{Nothing,Symbol}=nothing)
    search = _reml_controls("_fit_gaussian_known_v", reml, algorithm)
    marker.type == "exact" || throw(ArgumentError(
        "known-V Gaussian fit supports meta_V type \"exact\" only; got \"$(marker.type)\"."))
    n = length(y)
    n > 0 || throw(ArgumentError("y must contain at least one observation."))
    size(X, 1) == n || throw(ArgumentError(
        "X must have one row per observation (got $(size(X, 1)) rows for length(y) = $(n))."))
    size(V, 1) == n && size(V, 2) == n || throw(ArgumentError(
        "known_V must be n × n (got $(size(V, 1)) × $(size(V, 2)) for n = $(n))."))
    all(isfinite, y) || throw(ArgumentError("y must be finite."))
    all(isfinite, X) || throw(ArgumentError("X must be finite."))
    q = size(X, 2)
    q >= 1 || throw(ArgumentError("X must have at least one column."))
    y64 = collect(Float64, y)
    X64 = Matrix{Float64}(X)
    rank(X64) == q || throw(ArgumentError(
        "X must have full column rank so the trait intercepts (and any extra columns) are identified."))
    Vsym = _symmetric_admit(V, "known_V")
    Vridge = Matrix{Float64}(Vsym)
    for i in 1:n
        Vridge[i, i] += reml ? _known_v_reml_ridge(Vsym, i) : _KNOWN_V_LAPLACE_RIDGE
    end
    Cridge = cholesky(Symmetric(Vridge); check=false)
    issuccess(Cridge) || throw(ArgumentError(reml ? _KNOWN_V_REML_NOT_PD :
        "known_V + $( _KNOWN_V_LAPLACE_RIDGE )*I must be positive definite. " *
        "gllvmTMB adds this diagonal before inverting V on the Laplace equalto path."))
    reml && return _known_v_reml(y64, X64, Vridge, marker, search)
    opt = _known_v_optimize_sigma(y64, X64, Vridge)
    log_sigma = Float64(Optim.minimizer(opt))
    nll, beta = _known_v_profile(log_sigma, y64, X64, Vridge)
    theta = vcat(beta, log_sigma)
    H = ForwardDiff.hessian(th -> _known_v_joint_nll(th, y64, X64, Vridge), theta)
    pd = isposdef(Symmetric(H))
    se = pd ? sqrt.(diag(inv(Symmetric(H)))) : fill(NaN, q + 1)
    sigma2 = exp(2 * log_sigma)
    converged = Optim.converged(opt) && pd && isfinite(nll)
    se_log_sigma = se[q + 1]
    se_sigma2 = pd ? abs(2 * sigma2 * se_log_sigma) : NaN
    # No extra variation: sigma2 is zero for practical purposes, and the search in log_sigma
    # ends at its lower edge or somewhere on the flat stretch before it. The log-scale standard
    # error is then not that of an interior estimate. The cut follows the units of V: where V is
    # large the likelihood is flat to rounding well above 1e-8. In 300 simulated data sets with
    # V about 1e6, none of the 196 fits with a zero optimum fell below 1e-8, and all 196 fall
    # below 1e-8 times the smallest eigenvalue of V.
    if sigma2 < _KNOWN_V_LAPLACE_RIDGE * max(1.0, eigmin(Symmetric(Vridge)))
        converged = false
        se_log_sigma = NaN
        se_sigma2 = NaN
        @warn string("_fit_gaussian_known_v: the heterogeneity variance sigma2 = ",
            round(sigma2; sigdigits = 3), " is at its lower boundary (zero: no variation beyond ",
            "the known V). Returning converged = false, and NaN for the standard error of ",
            "sigma2 only; the estimates, se_beta and loglik are kept.")
    end
    return (
        beta = beta,
        se_beta = se[1:q],
        sigma2 = sigma2,
        se_log_sigma = se_log_sigma,
        se_sigma2 = se_sigma2,
        loglik = -nll,
        converged = converged,
        marker_type = marker.type,
    )
end

# Under REML the diagonal is relative, so that the answer does not depend on the units of y: 1e-8 of
# each sampling variance, or of their mean where one is zero. gllvmTMB adds 1e-8 itself.
_known_v_reml_ridge(V, i) = 1e-8 * (V[i, i] > 0 ? V[i, i] : sum(V[j, j] for j in axes(V, 1)) / size(V, 1))
const _KNOWN_V_REML_NOT_PD = "known_V must be positive definite, or singular only to rounding."

# The rows are rotated by the eigenvectors of each block of V, which leaves independent rows
# with known variances, the same restricted likelihood and only σ to estimate.
function _known_v_reml(y::Vector{Float64}, X::Matrix{Float64}, Vridge::Matrix{Float64}, marker, search)
    y, X, v = copy(y), copy(X), diag(Vridge)
    for idx in _reml_blocks(Vridge)
        length(idx) > 1 || continue
        E = eigen(Symmetric(Vridge[idx, idx]))
        y[idx] = E.vectors' * y[idx]
        X[idx, :] = E.vectors' * X[idx, :]
        v[idx] = E.values
    end
    N, q = size(X)
    M = _REMLModel(y, X, _REMLTerm[]; known = v)
    _reml_check(M)
    s = log(max(norm(y - X * (X \ y)) / sqrt(N), sqrt(minimum(v))))
    grid = range(s - 12, s + 2; length = 60)
    a = _reml_ai(M, [argmin(t -> _reml_value([t], M), grid)]; algorithm = search)
    boundary = a.status === :edge
    # At σ² = 0 the model has no parameters left: evaluate it there.
    st = boundary ? _reml_state(Float64[], _REMLModel(y, X, _REMLTerm[]; known = v, resid = zeros(Int, N))) :
        _reml_state(a.theta, M)
    status = boundary ? :boundary : a.status
    _reml_report("_fit_gaussian_known_v", status, ["sigma2"])
    ok = a.converged && st !== nothing
    σ = boundary ? 0.0 : exp(a.theta[1])
    se_log = ok && !boundary ? _reml_se(a, M).σ[1] / σ : NaN
    return (beta = st === nothing ? fill(NaN, q) : st.β,
        se_beta = ok ? vec(sqrt.(sum(abs2, inv(st.R); dims = 2))) : fill(NaN, q),
        sigma2 = σ^2, se_log_sigma = se_log, se_sigma2 = 2 * σ^2 * se_log,
        loglik = st === nothing ? -Inf : -st.f, converged = status === :interior,
        marker_type = marker.type, reml = true, status = status, algorithm = a.algorithm,
        fallback_used = a.fallback_used)
end

function _known_v_optimize_sigma(y::AbstractVector{Float64}, X::AbstractMatrix{Float64},
        Vridge::AbstractMatrix{Float64})
    objective = ls -> _known_v_profile_nll(ls, y, X, Vridge)
    opt = optimize(objective, -8.0, 3.0, Brent(); rel_tol=1e-12, abs_tol=1e-12)
    ls = Float64(Optim.minimizer(opt))
    if min(abs(ls - -8.0), abs(ls - 3.0)) < 1e-4
        opt = optimize(objective, -12.0, 5.0, Brent(); rel_tol=1e-12, abs_tol=1e-12)
    end
    return opt
end

function _known_v_profile(log_sigma::Real, y::AbstractVector{Float64},
        X::AbstractMatrix{Float64}, Vridge::AbstractMatrix{Float64})
    s2 = exp(2 * Float64(log_sigma))
    n = length(y)
    Σ = copy(Vridge)
    for i in 1:n
        Σ[i, i] += s2
    end
    C = cholesky(Symmetric(Σ); check=false)
    if !issuccess(C)
        return (1e20, fill(NaN, size(X, 2)))
    end
    Sinv_X = C \ X
    beta = (X' * Sinv_X) \ (X' * (C \ y))
    r = y - X * beta
    nll = 0.5 * (n * log(2π) + logdet(C) + dot(r, C \ r))
    return (nll, beta)
end

_known_v_profile_nll(log_sigma, y, X, Vridge) = first(_known_v_profile(log_sigma, y, X, Vridge))

function _known_v_joint_nll(theta::AbstractVector, y::AbstractVector{Float64},
        X::AbstractMatrix{Float64}, Vridge::AbstractMatrix{Float64})
    q = size(X, 2)
    length(theta) == q + 1 || throw(ArgumentError(
        "known-V parameter vector must be [beta; log_sigma] of length $(q + 1)."))
    log_sigma = theta[q + 1]
    s2 = exp(2 * log_sigma)
    n = length(y)
    T = promote_type(eltype(Vridge), typeof(s2))
    Σ = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n
        for i in 1:n
            Σ[i, j] = Vridge[i, j]
        end
        Σ[j, j] += s2
    end
    C = cholesky(Symmetric(Σ))
    r = y - X * view(theta, 1:q)
    # `log(2π)` is a Float64 constant; adding it to Dual logdet/quadratic promotes.
    return 0.5 * (n * log(2π) + logdet(C) + dot(r, C \ r))
end
