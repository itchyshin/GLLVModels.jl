# Replicated unit-tier Gaussian latent with per-trait unique variances.
#
# gllvmTMB: latent(unit, d = K, unique = TRUE) on a multivariate Gaussian
# response when each unit can contribute more than one observation.
#
# Observation i in unit g(i), trait vector of length p:
#   y_i = μ_i + u_{g(i)} + e_i
#   u_g ~ N(0, Σ_B),   Σ_B = Λ_B Λ_B' + diag(d_B²),   Λ_B is p × K lower-triangular
#   e_i ~ N(0, σ_eps² I_p)
#   μ_i = intercepts + β x_i   (x_i absent when there is no covariate matrix)
#
# Units are independent. Within a unit of size m the stacked covariance is
#   I_m ⊗ (σ_eps² I_p) + J_m ⊗ Σ_B,   J_m = 11'.
# An orthogonal Helmert rotation (the same identity as the two-level marginal)
# block-diagonalises that matrix:
#   logdet = logdet(σ_eps² I + m Σ_B) + (m - 1) p log(σ_eps²)
#   quadratic = m r̄' (σ_eps² I + m Σ_B)⁻¹ r̄ + σ_eps⁻² Σ_i ||r_i - r̄||²
# where r̄ is the trait-wise unit mean of the residuals r_i = y_i - μ_i.
# The first block is the covariance of the contrast √m r̄, which is m times the
# covariance of the unit mean Σ_B + (σ_eps² / m) I. Summing the independent
# units is the exact marginal log-likelihood of the stacked MVN.
#
# Replication (some m_g ≥ 2) separates Σ_B from σ_eps² I. With one row per unit
# only the sum is identified, and the fitter refuses that design.

# Σ_B = Λ Λ' + diag(d²), symmetrised. AD-safe (eltype of Λ and d is preserved).
function _ulu_sigma_B(Λ::AbstractMatrix, d::AbstractVector)
    p = size(Λ, 1)
    T = promote_type(eltype(Λ), eltype(d))
    A = Matrix{T}(Λ * Λ')
    @inbounds for t in 1:p
        A[t, t] += d[t] * d[t]
    end
    return (A + A') ./ 2
end

# Covariance of the Helmert contrast √m r̄: σ² I + m Σ_B.
function _ulu_mean_factor(ΣB::AbstractMatrix, sigma2, m::Integer)
    p = size(ΣB, 1)
    T = promote_type(eltype(ΣB), typeof(sigma2))
    M = Matrix{T}(undef, p, p)
    mm = convert(T, m)
    @inbounds for j in 1:p
        for i in 1:p
            M[i, j] = mm * ΣB[i, j]
        end
        M[j, j] += sigma2
    end
    return (M + M') ./ 2
end

function _ulu_groups(unit::AbstractVector)
    codes, levels = _code_grouping(unit)
    L = length(levels)
    groups = [Int[] for _ in 1:L]
    @inbounds for (i, c) in enumerate(codes)
        push!(groups[c], i)
    end
    return groups
end

# Exact marginal log-likelihood. Returns -Inf when a unit factor is not PD.
# `X` is n_obs × q or `nothing`. `beta` is p × q (q = 0 when X is nothing).
function _ulu_loglik(Y::AbstractMatrix, groups::Vector{Vector{Int}},
        intercepts::AbstractVector, beta::AbstractMatrix, Λ::AbstractMatrix,
        d_B::AbstractVector, sigma_eps, X)
    p = size(Y, 1)
    T = promote_type(eltype(Y), eltype(intercepts), eltype(beta), eltype(Λ),
                     eltype(d_B), typeof(sigma_eps))
    sigma2 = sigma_eps * sigma_eps
    sigma2 > 0 || return convert(T, -Inf)
    ΣB = _ulu_sigma_B(Λ, d_B)
    q = size(beta, 2)
    twopi = convert(T, 2π)
    half = convert(T, 0.5)
    ll = zero(T)
    for idx in groups
        m = length(idx)
        R = Matrix{T}(undef, p, m)
        @inbounds for (j, i) in enumerate(idx)
            for t in 1:p
                mu = intercepts[t]
                for k in 1:q
                    mu += beta[t, k] * X[i, k]
                end
                R[t, j] = Y[t, i] - mu
            end
        end
        rbar = zeros(T, p)
        @inbounds for j in 1:m, t in 1:p
            rbar[t] += R[t, j]
        end
        rbar ./= m
        ss = zero(T)
        @inbounds for j in 1:m, t in 1:p
            dev = R[t, j] - rbar[t]
            ss += dev * dev
        end
        V = _ulu_mean_factor(ΣB, sigma2, m)
        cV = cholesky(Symmetric(V); check = false)
        issuccess(cV) || return convert(T, -Inf)
        quad = m * dot(rbar, cV \ rbar)
        quad < 0 && return convert(T, -Inf)
        logdet_i = logdet(cV) + (m - 1) * p * log(sigma2)
        ll += -half * (m * p * log(twopi) + logdet_i + quad + ss / sigma2)
    end
    return ll
end

# Packed θ:
#   intercepts (p), vec(beta) column-major (p*q), pack_lambda(Λ_B), log(d_B) (p), log(σ_eps)
function _ulu_npar(p::Integer, K::Integer, q::Integer)
    return Int(p) + Int(p) * Int(q) + rr_theta_len(p, K) + Int(p) + 1
end

function _ulu_unpack(θ::AbstractVector, p::Integer, K::Integer, q::Integer)
    c = 0
    intercepts = θ[(c + 1):(c + p)]
    c += p
    T = eltype(θ)
    beta = Matrix{T}(undef, p, q)
    if q > 0
        copyto!(beta, @view θ[(c + 1):(c + p * q)])
        c += p * q
    end
    rr = rr_theta_len(p, K)
    Λ = unpack_lambda(@view(θ[(c + 1):(c + rr)]), p, K)
    c += rr
    d_B = exp.(@view θ[(c + 1):(c + p)])
    c += p
    sigma_eps = exp(θ[c + 1])
    return intercepts, beta, Λ, d_B, sigma_eps
end

function _ulu_check_unit(caller::AbstractString, unit, n::Integer)
    length(unit) == n || throw(ArgumentError(
        "$caller: unit must have length n_obs = $n (got $(length(unit)))."))
    if Missing <: eltype(unit) && any(ismissing, unit)
        throw(ArgumentError("$caller: unit must not contain missing values."))
    end
    if nonmissingtype(eltype(unit)) <: Number && !all(isfinite, unit)
        throw(ArgumentError("$caller: unit must be finite."))
    end
    return nothing
end

function _ulu_check_X(caller::AbstractString, X, n::Integer)
    X === nothing && return 0, nothing
    X isa AbstractVector && throw(ArgumentError(
        "$caller: X must be an n_obs × q matrix (got a vector of length $(length(X)))."))
    X isa AbstractMatrix || throw(ArgumentError(
        "$caller: X must be an n_obs × q matrix or nothing."))
    size(X, 1) == n || throw(ArgumentError(
        "$caller: X must have n_obs = $n rows (got $(size(X, 1)))."))
    q = size(X, 2)
    q >= 1 || throw(ArgumentError("$caller: X must have at least one column."))
    if Missing <: eltype(X) && any(ismissing, X)
        throw(ArgumentError("$caller: X must not contain missing values."))
    end
    all(isfinite, X) || throw(ArgumentError("$caller: X must be finite."))
    return q, X
end

"""
    unit_latent_unique_marginal_loglik(Y, unit, intercepts, Lambda_B, d_B, sigma_eps;
                                        X = nothing, beta = nothing) -> Real

Exact Gaussian marginal log-likelihood of the replicated unit-tier model

```math
y_i = \\mu_i + u_{g(i)} + e_i,\\quad
u_g \\sim N(0, \\Sigma_B),\\quad
e_i \\sim N(0, \\sigma_{\\mathrm{eps}}^2 I),
```

with ``\\Sigma_B = \\Lambda_B \\Lambda_B^\\top + \\mathrm{diag}(d_B^2)`` and
``\\mu_i = \\mathrm{intercepts} + \\beta x_i``.

`Y` is `p × n_obs` (traits by observations). `unit` has length `n_obs`.
`intercepts` has length `p`, `Lambda_B` is `p × K`, `d_B` has length `p`
(per-trait unique SDs), and `sigma_eps` is the observation residual SD.
Pass covariates as `X` (`n_obs × q`) together with `beta` (`p × q`).

The value is the closed-form Helmert within–between log-density, equal to the
dense `(n_obs p) × (n_obs p)` multivariate normal log-density. A non-positive
definite unit factor returns `-Inf`.
"""
function unit_latent_unique_marginal_loglik(Y::AbstractMatrix, unit::AbstractVector,
        intercepts::AbstractVector, Lambda_B::AbstractMatrix, d_B::AbstractVector,
        sigma_eps::Real; X = nothing, beta = nothing)
    caller = "unit_latent_unique_marginal_loglik"
    _refuse_na_response(caller, Y; nan = true)
    p, n = size(Y)
    p >= 1 && n >= 1 || throw(ArgumentError("$caller: Y must have at least one trait and one observation."))
    _ulu_check_unit(caller, unit, n)
    length(intercepts) == p || throw(ArgumentError(
        "$caller: intercepts must have length p = $p (got $(length(intercepts)))."))
    all(isfinite, intercepts) || throw(ArgumentError("$caller: intercepts must be finite."))
    size(Lambda_B, 1) == p || throw(ArgumentError(
        "$caller: Lambda_B must have p = $p rows (got $(size(Lambda_B, 1)))."))
    K = size(Lambda_B, 2)
    0 <= K <= p || throw(ArgumentError(
        "$caller: Lambda_B must be p × K with 0 ≤ K ≤ p (got K = $K, p = $p)."))
    all(isfinite, Lambda_B) || throw(ArgumentError("$caller: Lambda_B must be finite."))
    length(d_B) == p || throw(ArgumentError(
        "$caller: d_B must have length p = $p (got $(length(d_B)))."))
    all(isfinite, d_B) || throw(ArgumentError("$caller: d_B must be finite."))
    isfinite(sigma_eps) && sigma_eps > 0 || throw(ArgumentError(
        "$caller: sigma_eps must be a positive finite SD (got $sigma_eps)."))
    q, Xc = _ulu_check_X(caller, X, n)
    if q == 0
        if beta !== nothing && !(isa(beta, AbstractMatrix) && size(beta, 2) == 0)
            throw(ArgumentError("$caller: omit beta when X is nothing."))
        end
        β = zeros(promote_type(eltype(intercepts), Float64), p, 0)
    else
        beta isa AbstractMatrix || throw(ArgumentError(
            "$caller: beta must be a p × q matrix when X is supplied."))
        size(beta) == (p, q) || throw(ArgumentError(
            "$caller: beta must be $p × $q (got $(size(beta)))."))
        all(isfinite, beta) || throw(ArgumentError("$caller: beta must be finite."))
        β = beta
    end
    groups = _ulu_groups(unit)
    return _ulu_loglik(Y, groups, intercepts, β, Lambda_B, d_B, sigma_eps, Xc)
end

function _ulu_mom(resid::AbstractMatrix, groups::Vector{Vector{Int}})
    p = size(resid, 1)
    G = length(groups)
    means = Matrix{Float64}(undef, p, G)
    ss = 0.0
    df = 0
    invm_sum = 0.0
    for (g, idx) in enumerate(groups)
        m = length(idx)
        R = @view resid[:, idx]
        rbar = vec(sum(R, dims = 2)) ./ m
        means[:, g] .= rbar
        invm_sum += 1 / m
        m == 1 && continue
        @inbounds for j in 1:m, t in 1:p
            dev = R[t, j] - rbar[t]
            ss += dev * dev
        end
        df += (m - 1) * p
    end
    sigma2 = df > 0 ? max(ss / df, 1e-8) : 1.0
    gmean = vec(sum(means, dims = 2)) ./ G
    C = zeros(p, p)
    for g in 1:G
        d = means[:, g] .- gmean
        C .+= d * d'
    end
    C ./= max(G - 1, 1)
    shift = sigma2 * invm_sum / G
    @inbounds for t in 1:p
        C[t, t] = max(C[t, t] - shift, 1e-6)
    end
    return sigma2, (C + C') ./ 2
end

function _ulu_init(Y::AbstractMatrix, X, groups, p::Integer, K::Integer)
    n = size(Y, 2)
    q = X === nothing ? 0 : size(X, 2)
    if q == 0
        intercepts = vec(sum(Y, dims = 2)) ./ n
        beta = zeros(p, 0)
        resid = Y .- intercepts
    else
        A = [ones(n) Matrix{Float64}(X)]
        coefs = A \ transpose(Y)
        intercepts = Vector{Float64}(coefs[1, :])
        beta = Matrix{Float64}(transpose(@view coefs[2:end, :]))
        resid = Y .- transpose(A * coefs)
    end
    sigma2, C = _ulu_mom(resid, groups)
    sigma_eps = sqrt(sigma2)
    ev = eigen(Symmetric(C))
    order = sortperm(ev.values; rev = true)
    λ = max.(ev.values[order][1:K], 0)
    U = ev.vectors[:, order[1:K]]
    d2_floor = [max(C[t, t] * 0.25, 1e-4) for t in 1:p]
    scale = max.(λ .- mean(d2_floor), 1e-4)
    Λ = _lower_triangular_loadings(U .* sqrt.(scale)')
    fitted_diag = diag(Λ * Λ')
    d_B = [sqrt(max(C[t, t] - fitted_diag[t], 1e-4)) for t in 1:p]
    θ = vcat(intercepts, vec(beta), pack_lambda(Λ), log.(d_B), log(sigma_eps))
    if length(θ) != _ulu_npar(p, K, q) || !all(isfinite, θ)
        θ = vcat(intercepts, vec(beta), init_theta_rr(p, K),
                 fill(log(0.5), p), log(max(sigma_eps, 0.5)))
    end
    return θ
end

# Data in standard units, so that the start values and the stopping rule do not depend
# on the units of Y or X, or on the size of the fixed effects: X centred and scaled by
# column, Y replaced by its least-squares residuals on X and divided by one common scale
# c (σ_eps is shared by all traits). The packed parameters map back as θ = A θs + b, and
# the log-likelihood as loglik = loglik_s - n p log(c).
function _ulu_standardise(Y::Matrix{Float64}, X, K::Integer)
    p, n = size(Y)
    q = X === nothing ? 0 : size(X, 2)
    ybar = vec(mean(Y; dims = 2))
    R = Y .- ybar
    if q > 0
        xbar = vec(mean(X; dims = 1))
        xsd = vec(std(X; dims = 1))
        Xs = (X .- xbar') ./ xsd'
        B = permutedims(Xs \ permutedims(R))  # least-squares slopes on Xs, p × q
        R .-= B * Xs'
    end
    c = sqrt(sum(abs2, R) / (n * p))
    c > 0 || (c = 1.0)
    npar = _ulu_npar(p, K, q)
    # Location parameters and loadings scale by c; log(d_B) and log(σ_eps) shift by log(c).
    A = Matrix{Float64}(Diagonal([fill(c, npar - p - 1); ones(p + 1)]))
    b = [ybar; zeros(npar - 2p - 1); fill(log(c), p + 1)]
    q == 0 && return R ./ c, nothing, A, b, c
    b[(p + 1):(p + p * q)] = vec(B ./ xsd')
    b[1:p] .-= B * (xbar ./ xsd)
    for k in 1:q, t in 1:p
        j = p * k + t                       # position of beta[t, k]
        A[j, j] = c / xsd[k]
        A[t, j] = -c * xbar[k] / xsd[k]     # its share of intercept t
    end
    return R ./ c, Xs, A, b, c
end

# Traits whose unique SD is at zero. log(d_B) has no finite bound, so a variance estimate
# of zero shows up as log(d_B) running to -Inf, where the gradient vanishes and the sign of
# the Hessian row is rounding. The test is on the likelihood: d_B[t] = 0 fits as well as
# the value where the optimiser stopped. At an interior optimum it fits worse (a gap of
# 1e-8 there would mean a standard error of 3500 for log(d_B[t])).
function _ulu_zero_unique(nll, θ::AbstractVector, log_d)
    f = nll(θ)
    _nll_failed(f) && return Int[]
    return findall(log_d) do i
        θ0 = copy(θ)
        θ0[i] = -Inf
        nll(θ0) - f <= 1e-8
    end
end

# The gradient in log(d_B[t]) also vanishes at zero when a positive d_B[t] fits better, so
# the optimiser can stop there short of the maximum. Return a better point with such a SD
# moved off zero, or `nothing` when every SD at zero is a maximum in that direction.
function _ulu_leave_zero(nll, θ::AbstractVector, log_d)
    best, f = θ, nll(θ)
    for t in _ulu_zero_unique(nll, θ, log_d), ratio in (0.001, 0.01, 0.1)
        θ1 = copy(best)
        θ1[log_d[t]] = θ1[end] + log(ratio)        # d_B[t] = ratio * σ_eps
        f1 = nll(θ1)
        f1 < f - 1e-8 && ((best, f) = (θ1, f1))
    end
    return best === θ ? nothing : best
end

function _ulu_nll_exact(θ::AbstractVector, Y, groups, p, K, q, X)
    intercepts, beta, Λ, d_B, sigma_eps = _ulu_unpack(θ, p, K, q)
    return -_ulu_loglik(Y, groups, intercepts, beta, Λ, d_B, sigma_eps, X)
end

function _ulu_nll_guarded(θ::AbstractVector, Y, groups, p, K, q, X)
    v = try
        _ulu_nll_exact(θ, Y, groups, p, K, q, X)
    catch caught_err
        caught_err isa InterruptException && rethrow()
        return 1e12
    end
    return isfinite(v) ? v : 1e12
end

function _ulu_optimize(nll, θ0::AbstractVector, p::Integer; g_tol::Real, iterations::Integer)
    ls = Optim.LBFGS(; linesearch = Optim.LineSearches.BackTracking(; order = 3))
    opt = Optim.Options(; g_tol = float(g_tol), iterations = Int(iterations))
    res = Optim.optimize(nll, θ0, ls, opt; autodiff = :forward)
    Optim.converged(res) && return res
    θ1 = Vector{Float64}(Optim.minimizer(res))
    rng = MersenneTwister(20261216)
    n_log = p + 1
    θ1[(end - n_log + 1):end] .+= 0.2 .* randn(rng, n_log)
    res2 = Optim.optimize(nll, θ1, ls, opt; autodiff = :forward)
    a, b = Optim.minimum(res), Optim.minimum(res2)
    return (isfinite(b) && (!isfinite(a) || b < a)) ? res2 : res
end

"""
    UnitLatentUniqueGaussianFit

Maximum-likelihood fit of the replicated unit-tier Gaussian model
[`fit_latent_unique_unit_gaussian`](@ref).

Fields: `intercepts` (length `p`), `beta` (`p × q`, with `q = 0` when `X` was
omitted), `Lambda_B` (`p × K`), `d_B` (per-trait unique SDs), `Psi_B =
diag(d_B²)`, `Sigma_B = Lambda_B Lambda_B' + Psi_B`, `sigma_eps`, `loglik`,
`aic`, `bic`, `converged`, `iterations`, `n_units`, `n_obs`, `K`.

`theta` is the packed maximiser
`[intercepts; vec(beta); pack_lambda(Lambda_B); log(d_B); log(sigma_eps)]`.
`se` and `vcov` are the observed-Hessian standard errors and covariance of
`theta` (both `NaN` when the Hessian is not positive definite). When a unique SD
is estimated at zero, `converged` is `false`, the entries of `se` and `vcov` for
that `log(d_B)` are `NaN`, and the others hold it at zero. `npar` is
`length(theta)`. [`coef`](@ref), [`stderror`](@ref), [`vcov`](@ref), and
[`confint`](@ref) read that packed vector. [`aic`](@ref) and [`bic`](@ref)
use `n = p * n_obs` observed cells.
"""
struct UnitLatentUniqueGaussianFit
    intercepts::Vector{Float64}
    beta::Matrix{Float64}
    Lambda_B::Matrix{Float64}
    d_B::Vector{Float64}
    Psi_B::Matrix{Float64}
    Sigma_B::Matrix{Float64}
    sigma_eps::Float64
    loglik::Float64
    aic::Float64
    bic::Float64
    converged::Bool
    iterations::Int
    se::Vector{Float64}
    vcov::Matrix{Float64}
    theta::Vector{Float64}
    npar::Int
    n_units::Int
    n_obs::Int
    K::Int
end

function Base.show(io::IO, fit::UnitLatentUniqueGaussianFit)
    p = length(fit.intercepts)
    print(io, "UnitLatentUniqueGaussianFit(p=", p, ", K=", fit.K,
          ", n_units=", fit.n_units, ", n_obs=", fit.n_obs,
          ", loglik=", round(fit.loglik; sigdigits = 7),
          fit.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_latent_unique_unit_gaussian(Y, unit; K = nothing, num_lv = nothing, X = nothing,
                                    g_tol = 1e-8, iterations = 1000)
        -> UnitLatentUniqueGaussianFit

Maximum likelihood for the replicated Gaussian model
`latent(unit, d = K, unique = TRUE)`.

`Y` is `p × n_obs`. `unit` (length `n_obs`) assigns each column to a unit.
Specify rank with `K` or `num_lv`. The default is one. If supplied together,
the two ranks must agree. `g_tol` must be finite and positive and `iterations`
must be a positive integer.
`K` satisfies `1 ≤ K < p` and the Ledermann bound `(p - K)² ≥ p + K` (`p = 3` or
`4` allows `K = 1`, `p = 5` allows `K ≤ 2`). Past that bound `Λ_B` and `d_B` are
not separately identified. Optional `X` is an `n_obs × q` covariate matrix
with full column rank, not containing an intercept column (per-trait
intercepts are always free). The mean of column `i` is
`intercepts + beta * X[i, :]`.

The marginal log-likelihood is the exact Helmert decomposition implemented by
[`unit_latent_unique_marginal_loglik`](@ref). Standard errors are the square
roots of the diagonal of the inverse observed Hessian of the negative
log-likelihood at the packed MLE. The optimiser works on standardised `X` and on
the least-squares residuals of `Y` on `X`, divided by one common scale, so the fit
does not depend on the units of `Y` or `X`; `g_tol` applies on that scale.

A unique SD can have its maximum-likelihood estimate at zero, the boundary of
the parameter space. The fit then warns, names the traits, and returns
`converged = false`. The standard error of each such `log(d_B)` is `NaN`; the
other standard errors are computed with those SDs held at zero. Such a fit can be
a local maximum: a different set of unique SDs at zero can have a higher
log-likelihood, so treat the named traits as provisional.

Throws `ArgumentError` when `K` is outside the range above, `unit` or `X` does
not match `n_obs`, `Y` or `X` is non-finite or contains `missing`, fewer than
two distinct units are present, or every unit has a single observation (then
only `Σ_B + σ_eps² I` is identified).
"""
function fit_latent_unique_unit_gaussian(Y::AbstractMatrix, unit::AbstractVector;
        K = nothing, num_lv = nothing, X = nothing, g_tol = 1e-8, iterations = 1000)
    caller = "fit_latent_unique_unit_gaussian"
    for (name, value) in ((:K, K), (:num_lv, num_lv))
        value === nothing && continue
        value isa Integer && !(value isa Bool) || throw(ArgumentError(
            "$caller: $name must be an integer rank, not $(typeof(value))."))
    end
    if K !== nothing && num_lv !== nothing && K != num_lv
        throw(ArgumentError("$caller: K = $K and num_lv = $num_lv disagree."))
    end
    K = something(K, num_lv, 1)
    g_tol isa Real && !(g_tol isa Bool) && isfinite(g_tol) && g_tol > 0 ||
        throw(ArgumentError("$caller: g_tol must be positive and finite."))
    iterations isa Integer && !(iterations isa Bool) && 1 <= iterations <= typemax(Int) ||
        throw(ArgumentError("$caller: iterations must be a positive integer representable as Int."))
    _refuse_na_response(caller, Y; nan = true)
    p, n = size(Y)
    p >= 2 && n >= 2 || throw(ArgumentError(
        "$caller: Y must be p × n_obs with p ≥ 2 and n_obs ≥ 2 (got $p × $n)."))
    1 <= K < p || throw(ArgumentError(
        "$caller: K (num_lv) must satisfy 1 ≤ K < p (got K = $K, p = $p)."))
    K = Int(K)
    _ledermann_pervar_k_admissible(p, K) || throw(ArgumentError(
        "$caller: Λ_B and d_B are not separately identified unless " *
        "(p - K)^2 >= p + K (got K = $K, p = $p)."))
    _ulu_check_unit(caller, unit, n)
    q, Xraw = _ulu_check_X(caller, X, n)
    Yf = Matrix{Float64}(Y)
    Xf = q == 0 ? nothing : Matrix{Float64}(Xraw)
    all(isfinite, Yf) || throw(ArgumentError("$caller: Y must be finite in Float64."))
    if q > 0
        all(isfinite, Xf) || throw(ArgumentError("$caller: X must be finite in Float64."))
        q + 1 <= n || throw(ArgumentError(
            "$caller: X has $q columns plus an intercept, which needs at least $(q + 1) observations (got $n)."))
        # Centred, unit-scale columns, so that the rank does not depend on the units of X.
        # The SD of the centred column is exactly zero when a column is constant. The
        # tolerance allows for the rounding error of X, its means and the singular values.
        Xc = Xf .- mean(Xf; dims = 1)
        sd = std(Xc; dims = 1)
        tol = 100 * q * eps() * sqrt(n) * maximum(maximum(abs, Xf; dims = 1) ./ sd)
        all(>(0), sd) && rank(Xc ./ sd; atol = tol) == q || throw(ArgumentError(
            "$caller: X must have full column rank, and its columns must not repeat the intercept."))
    end
    groups = _ulu_groups(unit)
    L = length(groups)
    L >= 2 || throw(ArgumentError(
        "$caller: unit must contain at least two distinct units (got $L)."))
    counts = [length(g) for g in groups]
    any(>(1), counts) || throw(ArgumentError(
        "$caller: every unit has a single observation, so Σ_B and σ_eps² I are not " *
        "separately identified. latent(unit, d = K, unique = TRUE) needs at least " *
        "one unit with two or more observations."))

    Ys, Xs, A, b, c = _ulu_standardise(Yf, Xf, K)
    θ0 = _ulu_init(Ys, Xs, groups, p, K)
    nll = θ -> _ulu_nll_guarded(θ, Ys, groups, p, K, q, Xs)
    npar = length(θ0)
    log_d = (npar - p):(npar - 1)
    res = _ulu_optimize(nll, θ0, p; g_tol = g_tol, iterations = iterations)
    for _ in 1:p
        θ1 = _ulu_leave_zero(nll, Optim.minimizer(res), log_d)
        θ1 === nothing && break
        res = _ulu_optimize(nll, θ1, p; g_tol = g_tol, iterations = iterations)
    end
    θs = Vector{Float64}(Optim.minimizer(res))
    nll_at = θ -> _ulu_nll_exact(θ, Ys, groups, p, K, q, Xs)
    at_zero = _ulu_zero_unique(nll, θs, log_d)
    loglik, converged, iters = _fit_objective_verdict(res, nll_at;
        boundary_params = ["d_B[$t]" for t in at_zero], boundary_check_available = true)
    isempty(at_zero) || @warn "$caller: the unique SD of trait(s) $(join(at_zero, ", ")) is " *
        "estimated at zero, a boundary. The fit is reported as not converged. The standard " *
        "errors of the other parameters hold it at zero."
    θhat = A * θs .+ b
    loglik -= n * p * log(c)

    intercepts, beta, Λ, d_B, sigma_eps = _ulu_unpack(θhat, p, K, q)
    intercepts = Vector{Float64}(intercepts)
    beta = Matrix{Float64}(beta)
    Λ = Matrix{Float64}(Λ)
    d_B = Vector{Float64}(d_B)
    sigma_eps = Float64(sigma_eps)
    Psi_B = Matrix{Float64}(Diagonal(d_B .^ 2))
    Sigma_B = Matrix{Float64}(_ulu_sigma_B(Λ, d_B))

    # Invert the Hessian without the rows of unique SDs at zero, then map to the units of θhat.
    free = setdiff(1:npar, log_d[at_zero])
    V = fill(NaN, npar, npar)
    se = fill(NaN, npar)
    H = try
        _fit_objective_hessian(nll_at, θs)[free, free]
    catch caught_err
        caught_err isa InterruptException && rethrow()
        nothing
    end
    if H !== nothing && _fit_hessian_pd(H)
        Af = A[free, free]
        Vf = Matrix(Symmetric(Af * inv(Symmetric((H + H') ./ 2)) * Af'))
        if all(isfinite, Vf) && all(>(0), diag(Vf))
            V[free, free] = Vf
            se[free] = sqrt.(diag(Vf))
        else
            converged = false
        end
    else
        converged = false
    end
    n_cells = p * n
    aic = 2 * npar - 2 * loglik
    bic = npar * log(n_cells) - 2 * loglik
    return UnitLatentUniqueGaussianFit(intercepts, beta, Λ, d_B, Psi_B, Sigma_B,
        sigma_eps, Float64(loglik), Float64(aic), Float64(bic), converged, Int(iters),
        se, V, θhat, npar, L, n, Int(K))
end

StatsAPI.coef(fit::UnitLatentUniqueGaussianFit) = copy(fit.theta)
StatsAPI.vcov(fit::UnitLatentUniqueGaussianFit) = copy(fit.vcov)
StatsAPI.stderror(fit::UnitLatentUniqueGaussianFit) = copy(fit.se)
StatsAPI.loglikelihood(fit::UnitLatentUniqueGaussianFit) = fit.loglik
StatsAPI.dof(fit::UnitLatentUniqueGaussianFit) = fit.npar
StatsAPI.nobs(fit::UnitLatentUniqueGaussianFit) = fit.n_obs * length(fit.intercepts)
StatsAPI.aic(fit::UnitLatentUniqueGaussianFit) = fit.aic
StatsAPI.bic(fit::UnitLatentUniqueGaussianFit) = fit.bic

# StatsAPI 1.8 has no isconverged generic. Use its binding if available.
@static if isdefined(StatsAPI, :isconverged)
    import .StatsAPI: isconverged
end
isconverged(fit::UnitLatentUniqueGaussianFit) = fit.converged

function confint(fit::UnitLatentUniqueGaussianFit; level::Real = 0.95)
    isfinite(level) && 0 < level < 1 || throw(ArgumentError(
        "level must be finite and lie in (0, 1); got $level."))
    z = quantile(Normal(), 0.5 + level / 2)
    est = fit.theta
    se = fit.se
    return [est .- z .* se est .+ z .* se]
end
