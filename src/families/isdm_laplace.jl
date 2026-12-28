# iSDM per-cell Laplace kernel over long rows (docs/design/isdm-port-spec.md
# sections 1.2, 1.3, 3.2).
#
# For long row o with trait t(o), unit (cell) s(o):
#     eta(o) = [X b](o) + offset(o) + Lambda[t(o), :] . z_s,   z_s ~ N(0, I_K)
# count rows (R fid 2):     y ~ Poisson(exp(eta))
# detection rows (fid 1):   y ~ Bernoulli(1 - exp(-exp(eta))), matching the law of
#                           R's gll_dbinom_cloglog (src/gllvmTMB_cloglog.h)
# With latent(..., unique = TRUE) (R's default) eta(o) also carries
# s_B(t(o), s) ~ N(0, exp(theta_diag_B[t])^2); the kernel takes it through the
# augmented loadings [Lambda diag(exp(theta_diag_B))] (see `_isdm_augment`).
# Rows are conditionally independent given z_s, and z is independent across
# cells, so TMB's Laplace approximation over z_B equals a per-cell Laplace with
# the observed curvature of the joint negative log density:
#     L_s = sum_o l_o(zhat) - 1/2 zhat'zhat - 1/2 logdet(A_obs),
#     A_obs = sum_o W_o lambda_t(o) lambda_t(o)' + I_K,  W_o = -d2 l_o / d eta2.
#
# This kernel is a long-table sibling of src/families/mixed.jl: one cell has
# several rows per trait, so the p x n matrix substrate of laplace.jl / mixed.jl
# does not fit. The damped Newton search, implicit derivative and
# log-determinant all use the observed curvature. With K = 0 (no latent()
# term) the cell value is the plain GLM log-likelihood of its rows.

# As in gllvmTMB_cloglog.h, factor λ out of 1-exp(-λ) in the left
# tail. Taking log(-expm1(-λ)) there gives an accurate value but its
# second derivative subtracts two nearly equal terms. The series for
# log(sinh(λ/2)/(λ/2)) keeps the first three derivatives accurate too.
function _isdm_log_cloglog_p(eta)
    eta >= 700 && return zero(eta)
    λ = exp(eta)
    if eta <= -5
        u = λ * λ
        return eta - λ/2 + u * (1/24 - u * (1/2880 - u/181440))
    end
    return λ <= log(2) ? log(-expm1(-λ)) : log1p(-exp(-λ))
end

"""
    _isdm_dbinom_cloglog(y, eta, n = 1)

Binomial(n)-cloglog log-density on the log scale, with the same failure
tail cap as R's `gll_dbinom_cloglog` in `src/gllvmTMB_cloglog.h`.
"""
function _isdm_dbinom_cloglog(y, eta, n = 1)
    y == n && return y * _isdm_log_cloglog_p(eta)
    λ = exp(min(eta, oftype(eta, 700)))
    iszero(y) && return -n * λ
    log_choose = loggamma(n + 1.0) - loggamma(y + 1.0) - loggamma(n - y + 1.0)
    return log_choose + y * _isdm_log_cloglog_p(eta) - (n - y) * λ
end

"""
    _isdm_cloglog_score(y, eta)

First derivative in `eta` of [`_isdm_dbinom_cloglog`](@ref) (ForwardDiff).
"""
_isdm_cloglog_score(y, eta) = ForwardDiff.derivative(e -> _isdm_dbinom_cloglog(y, e), eta)

"""
    _isdm_cloglog_obs_weight(y, eta)

Observed weight `-d2/d eta2` of [`_isdm_dbinom_cloglog`](@ref) itself (nested
ForwardDiff), so the curvature in the Laplace log-determinant is the curvature
of the density actually summed.
"""
_isdm_cloglog_obs_weight(y, eta) =
    -ForwardDiff.derivative(e -> ForwardDiff.derivative(x -> _isdm_dbinom_cloglog(y, x), e), eta)

# E[-ℓ′′] = λ²/(exp(λ)-1). Avoid both the rounded probability at
# saturation and overflow of exp(λ) in the right tail.
function _isdm_cloglog_fisher(eta)
    λ = exp(eta)
    iszero(λ) && return λ
    return λ < 1 ? λ * (λ / expm1(λ)) : exp(2eta - λ) / (-expm1(-λ))
end

# Per-row log-density, score and observed weight, dispatched on R's family id.
_isdm_row_logpdf(fid::Integer, y, eta) =
    fid == 2 ? _poisson_logmass_eta(y, eta) : _isdm_dbinom_cloglog(y, eta)
_isdm_row_score(fid::Integer, y, eta) =
    fid == 2 ? y - exp(eta) : _isdm_cloglog_score(y, eta)
_isdm_row_obs_weight(fid::Integer, y, eta) =
    fid == 2 ? exp(eta) : _isdm_cloglog_obs_weight(y, eta)
_isdm_row_fisher(fid::Integer, eta) =
    fid == 2 ? exp(eta) : _isdm_cloglog_fisher(eta)

# Linear predictor of row o at score z: eta0[o] + Lambda[t(o), :] . z.
@inline function _isdm_eta(eta0o, Λ::AbstractMatrix, t::Integer, z::AbstractVector)
    acc = eta0o
    @inbounds for k in eachindex(z)
        acc += Λ[t, k] * z[k]
    end
    return acc
end

# Cell log-posterior at z (the value the step-halving line search compares).
function _isdm_cell_logpost(y, fid, tr, eta0, Λ, z)
    q = -0.5 * dot(z, z)
    @inbounds for o in eachindex(y)
        q += _isdm_row_logpdf(fid[o], y[o], _isdm_eta(eta0[o], Λ, tr[o], z))
    end
    return q
end

# The mode and the differentiable implicit step must solve the same
# positive-definite system, including the identity from the score prior.
function _isdm_newton_step!(A, g, y, fid, tr, eta0, Λ, z)
    fill!(A, zero(eltype(A)))
    for k in eachindex(z)
        g[k] = -z[k]
        A[k, k] = one(eltype(A))
    end
    @inbounds for o in eachindex(y)
        t = tr[o]
        η = _isdm_eta(eta0[o], Λ, t, z)
        s = _isdm_row_score(fid[o], y[o], η)
        W = _isdm_row_obs_weight(fid[o], y[o], η)
        for k in eachindex(z)
            g[k] += s * Λ[t, k]
            for j in 1:k
                A[j, k] += W * Λ[t, j] * Λ[t, k]
            end
        end
    end
    all(isfinite, A) && all(isfinite, g) || return nothing
    C = cholesky!(Symmetric(A); check = false)
    issuccess(C) && return C \ g
    # At a saturated starting value even one missed detection can
    # overwhelm the identity prior along a shared + unique loading.
    η = [_isdm_eta(eta0[o], Λ, tr[o], z) for o in eachindex(y)]
    W = _isdm_row_obs_weight.(fid, y, η)
    all(>=(0), W) || return nothing
    return _weighted_mode_qr_step(Λ[tr, :], _isdm_row_score.(fid, y, η), W, z)
end

"""
    _isdm_cell_mode(y, fid, tr, eta0, Λ; maxiter = 100, tol = 1e-9, grad_tol = 1e-6,
                    nd_tol = 1e-12, z_init = nothing) -> (z, converged)

Damped Newton search for the conditional mode of one cell. Use observed
curvature even for the proposal. A missed detection at large positive eta
has weight exp(eta) while its expected information is nearly zero. Require
a small undamped step and decrement, then take the final correction to keep
the Laplace log-determinant accurate under parameter perturbations.
"""
function _isdm_cell_mode(y::AbstractVector, fid::AbstractVector, tr::AbstractVector,
        eta0::AbstractVector, Λ::AbstractMatrix;
        maxiter::Integer = 100, tol::Real = 1e-9, grad_tol::Real = 1e-6,
        nd_tol::Real = 1e-12, z_init = nothing)
    K = size(Λ, 2)
    T = promote_type(eltype(Λ), eltype(eta0))
    z = z_init === nothing ? zeros(T, K) : collect(T, z_init)
    length(z) == K || throw(DimensionMismatch("initial score must have length $K"))
    K == 0 && return z, isfinite(_isdm_cell_logpost(y, fid, tr, eta0, Λ, z))
    g = Vector{T}(undef, K)
    A = Matrix{T}(undef, K, K)
    for _ in 1:maxiter
        Δ = _isdm_newton_step!(A, g, y, fid, tr, eta0, Λ, z)
        (Δ === nothing || !all(isfinite, Δ)) && return z, false
        decrement = dot(g, Δ)
        isfinite(decrement) && decrement >= 0 || return z, false
        # Only traits actually observed in this cell constrain the step.
        shift = maximum(t -> abs(dot(view(Λ, t, :), Δ)), tr; init = zero(T))
        if max(norm(Δ, Inf), shift) < tol && decrement < grad_tol
            z .+= Δ
            return z, isfinite(_isdm_cell_logpost(y, fid, tr, eta0, Λ, z))
        end
        # At rounding level comparing log-posteriors can reject the
        # correction. A tiny parameter step can still move a predictor
        # substantially, so check its scale before skipping backtracking.
        if decrement < nd_tol && shift < 1e-3
            z .+= Δ
            continue
        end
        q0 = _isdm_cell_logpost(y, fid, tr, eta0, Λ, z)
        isfinite(q0) || return z, false
        step = 1.0
        accepted = false
        for _half in 1:60
            trial = z .+ step .* Δ
            q1 = _isdm_cell_logpost(y, fid, tr, eta0, Λ, trial)
            if isfinite(q1) && q1 >= q0 && trial != z
                z = trial
                accepted = true
                break
            end
            step *= 0.5
        end
        accepted || return z, false
    end
    return z, false
end

# Keep the 20x iteration budget on retry. A warm start that overflows
# the joint cannot improve on a second attempt, so restart it at zero.
function _isdm_cell_mode_retry(y, fid, tr, eta0, Λ; maxiter::Integer = 100,
        tol::Real = 1e-9, z_init = nothing)
    z, ok = _isdm_cell_mode(y, fid, tr, eta0, Λ; maxiter = maxiter, tol = tol, z_init = z_init)
    ok && return z, true
    if z_init !== nothing && !isfinite(_isdm_cell_logpost(y, fid, tr, eta0, Λ, z_init))
        z_init = nothing
    end
    return _isdm_cell_mode(y, fid, tr, eta0, Λ; maxiter = 20 * maxiter, tol = tol, z_init = z_init)
end

# Laplace value of one cell at a given z (no search): sum_o l_o(z) - z'z/2 -
# logdet(A_obs(z))/2. `-Inf` when A_obs is not positive definite.
function _isdm_cell_value_at(y, fid, tr, eta0, Λ, z)
    K = size(Λ, 2)
    T = promote_type(eltype(Λ), eltype(eta0), eltype(z))
    ℓ = zero(T)
    A = Matrix{T}(undef, K, K)
    fill!(A, zero(T))
    @inbounds for k in 1:K
        A[k, k] = one(T)
    end
    @inbounds for o in eachindex(y)
        t = tr[o]
        η = _isdm_eta(eta0[o], Λ, t, z)
        ℓ += _isdm_row_logpdf(fid[o], y[o], η)
        K == 0 && continue
        W = _isdm_row_obs_weight(fid[o], y[o], η)
        for k in 1:K, j in 1:K
            A[j, k] += W * Λ[t, j] * Λ[t, k]
        end
    end
    K == 0 && return ℓ
    isfinite(ℓ) && all(isfinite, A) || return T(-Inf)
    C = cholesky(Symmetric(A); check = false)
    issuccess(C) || return T(-Inf)
    return ℓ - 0.5 * dot(z, z) - 0.5 * logdet(C)
end

"""
    _isdm_cell_loglik(y, fid, tr, eta0, Λ; maxiter = 100, tol = 1e-9) -> (value, z, converged)

Laplace log-marginal of one cell. A cell whose mode search does not certify a
stationary point returns `-Inf`, so the fitter's failure barrier fires instead
of a silently wrong value.
"""
function _isdm_cell_loglik(y, fid, tr, eta0, Λ; maxiter::Integer = 100, tol::Real = 1e-9,
        z_init = nothing)
    K = size(Λ, 2)
    T = promote_type(eltype(Λ), eltype(eta0))
    if K == 0
        z = zeros(T, 0)
        v = _isdm_cell_value_at(y, fid, tr, eta0, Λ, z)
        return v, z, isfinite(v)
    end
    z, ok = _isdm_cell_mode_retry(y, fid, tr, eta0, Λ; maxiter = maxiter, tol = tol, z_init = z_init)
    ok || return T(-Inf), z, false
    v = _isdm_cell_value_at(y, fid, tr, eta0, Λ, z)
    return v, z, isfinite(v)
end

# The augmented loading matrix of a `unique = TRUE` fit (R's theta_diag_B):
# s_B(t, s) ~ N(0, exp(theta_d[t])^2) enters eta additively with an identity
# loading, so with s_B = diag(exp(theta_d)) u, u ~ N(0, I_p), the model is the
# loadings-only kernel with Lambda_aug = [Lambda diag(exp(theta_d))] and
# z_aug = [z; u] ~ N(0, I_{K+p}). A linear change of variables leaves the
# Laplace approximation unchanged (the Jacobian cancels against the Hessian
# determinant), so this is exactly R's joint Laplace over (z_B, s_B).
function _isdm_augment(Λ::AbstractMatrix, θd::AbstractVector)
    p, K = size(Λ)
    length(θd) == p || throw(DimensionMismatch(
        "theta_diag_B has length $(length(θd)); the table has $p traits."))
    T = promote_type(eltype(Λ), eltype(θd))
    A = zeros(T, p, K + p)
    A[:, 1:K] .= Λ
    @inbounds for t in 1:p
        A[t, K + t] = exp(θd[t])
    end
    return A
end

"""
    isdm_marginal_loglik_laplace(table::IsdmTable, Λ, b; theta_diag_B = nothing,
                                 maxiter = 100, tol = 1e-9) -> Real

Laplace log-marginal of an integrated species-distribution model: the sum over
units (cells) of the per-cell Laplace value, with the observed curvature of the
summed density in the log-determinant (the curvature TMB obtains by automatic
differentiation). `Λ` is the `p x K` loading matrix (`K = 0` for a GLM fit),
`b` the fixed coefficients in the order of `table.X_names`. For a table built
from `latent(..., unique = TRUE)` (R's default), `theta_diag_B` is required: the
length-`p` vector of log standard deviations of the per-trait unit-level unique
effects (gllvmTMB's `theta_diag_B`), integrated jointly with the latent scores.
Returns `-Inf` if any cell's mode search fails.
"""
function isdm_marginal_loglik_laplace(table::IsdmTable, Λ::AbstractMatrix, b::AbstractVector;
        theta_diag_B = nothing, maxiter::Integer = 100, tol::Real = 1e-9)
    size(Λ, 1) == length(table.trait_levels) || throw(DimensionMismatch(
        "Λ has $(size(Λ, 1)) rows; the table has $(length(table.trait_levels)) traits."))
    length(b) == size(table.X, 2) || throw(DimensionMismatch(
        "b has length $(length(b)); the design has $(size(table.X, 2)) columns."))
    if table.unique
        theta_diag_B === nothing && throw(ArgumentError(
            "This table was built from latent(..., unique = TRUE): pass `theta_diag_B`, the " *
            "length-$(length(table.trait_levels)) vector of log standard deviations of the " *
            "per-trait unit-level unique effects."))
        Λ = _isdm_augment(Λ, theta_diag_B)
    else
        theta_diag_B === nothing || throw(ArgumentError(
            "`theta_diag_B` was given, but this table was built without a unique variance " *
            "(latent(..., unique = FALSE) or no latent() term)."))
    end
    eta0 = table.X * b .+ table.offset
    acc = zero(promote_type(eltype(Λ), eltype(b)))
    for rows in table.rows_by_unit
        v, _, _ = _isdm_cell_loglik(view(table.y, rows), view(table.fid, rows),
                                    view(table.trait_id, rows), view(eta0, rows), Λ;
                                    maxiter = maxiter, tol = tol)
        isfinite(v) || return oftype(acc, -Inf)
        acc += v
    end
    return acc
end
