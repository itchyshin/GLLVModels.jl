# Replicated unit-tier Gaussian dep / indep.
#
# Observation i in unit g(i):
#   y_i = μ_i + u_{g(i)} + e_i,
#   u_g ~ N(0, Σ_B) iid across units,
#   e_i ~ N(0, σ_eps² I_p).
#
# dep:  Σ_B = L L' unstructured, p(p+1)/2 log-Cholesky coordinates.
# indep: Σ_B = Diagonal(σ_B.^2), p log-SD coordinates, exact zero
#        off-diagonals.
#
# The marginal covariance of the m observations in one unit, stacked
# trait-within-observation, is
#   I_m ⊗ (σ_eps² I_p) + (1_m 1_m') ⊗ Σ_B.
# An orthogonal Helmert rotation (determinant ±1) splits that block into
#   z_1 = √m r̄ ~ N(0, σ_eps² I + m Σ_B)
# and m−1 contrasts with covariance σ_eps² I. Therefore
#   logdet(σ_eps² I + m Σ_B) = p log(m) + logdet(Σ_B + (σ_eps² / m) I)
# and the quadratic form in the unit mean is
#   m r̄' (σ_eps² I + m Σ_B)^{-1} r̄.
# The p log(m) term is the Jacobian between r̄ and z_1. Omitting it does
# not equal the dense (m p)-dimensional normal. Cost per evaluation is
# O(n_obs p + n_units p^3).

"""
    UnitTierGaussianFit

EXPERIMENTAL. Gaussian replicated unit-tier fit from [`fit_dep_gllvm`](@ref)`(Y, unit)`
or [`fit_indep_gllvm`](@ref).

`kind` is `:dep` (unstructured `Sigma_B`) or `:indep` (diagonal `Sigma_B`).
`intercepts` is the trait-specific intercept. `beta` is the `p × q`
trait-specific slope for the columns of `X`, and is `p × 0` when `X` was
omitted. `Sigma_B` is the unit-level trait covariance. `sigma_eps` is the
isotropic observation residual standard deviation.

`loglik` is the exact marginal log-likelihood. `aic` is `2k − 2ℓ` and
`bic` is `k log(p · n_obs) − 2ℓ`, with `k = npar` free parameters and
`p · n_obs` the number of response cells ([`nobs`](@ref)).

`parameters`, `parameter_names`, `stderror`, `vcov`, and [`confint`](@ref)
share one packed order: intercepts, column-major `beta`, `log(sigma_eps)`,
then either the log-Cholesky coordinates of `Sigma_B` (`:dep`) or
`log(σ_B)` (`:indep`, standard deviations, so the diagonal of `Sigma_B` is
`exp(2 log(σ_B))`). `converged` is true only when Optim reports convergence,
the gradient infinity-norm is at most the requested `g_tol`, and the observed
Hessian is positive definite with finite positive standard errors.
`gradient_norm` is that infinity-norm at the returned point.
"""
struct UnitTierGaussianFit
    kind::Symbol
    intercepts::Vector{Float64}
    beta::Matrix{Float64}
    Sigma_B::Matrix{Float64}
    sigma_eps::Float64
    loglik::Float64
    aic::Float64
    bic::Float64
    converged::Bool
    parameters::Vector{Float64}
    parameter_names::Vector{String}
    stderror::Vector{Float64}
    vcov::Matrix{Float64}
    gradient_norm::Float64
    hessian_positive_definite::Bool
    npar::Int
    p::Int
    n_obs::Int
    n_units::Int
    iterations::Int
end

function Base.show(io::IO, fit::UnitTierGaussianFit)
    print(io, "UnitTierGaussianFit(", fit.kind,
          ", p=", fit.p,
          ", n_obs=", fit.n_obs,
          ", n_units=", fit.n_units,
          ", σ_eps=", round(fit.sigma_eps; sigdigits = 4),
          ", loglik=", round(fit.loglik; sigdigits = 7),
          fit.converged ? "" : ", NOT CONVERGED", ")")
end

function _unit_tier_npar(p::Integer, q::Integer, kind::Symbol)
    ncov = kind === :dep ? _chol_cov_npar(p) : Int(p)
    return Int(p) + Int(p) * Int(q) + 1 + ncov
end

function _unit_tier_parameter_names(p::Integer, q::Integer, kind::Symbol)
    names = String[]
    for t in 1:p
        push!(names, "intercept[$t]")
    end
    for k in 1:q, t in 1:p
        push!(names, "beta[$t,$k]")
    end
    push!(names, "log_sigma_eps")
    if kind === :dep
        for j in 1:p
            push!(names, "logchol[$j,$j]")
            for i in (j + 1):p
                push!(names, "logchol[$i,$j]")
            end
        end
    else
        for t in 1:p
            push!(names, "log_sigma_B[$t]")
        end
    end
    return names
end

function _unit_tier_pack_logchol(Σ::AbstractMatrix)
    p = size(Σ, 1)
    L = cholesky(Symmetric((Σ .+ Σ') ./ 2)).L
    θ = Vector{Float64}(undef, _chol_cov_npar(p))
    idx = 1
    @inbounds for j in 1:p
        θ[idx] = log(L[j, j])
        idx += 1
        for i in (j + 1):p
            θ[idx] = L[i, j]
            idx += 1
        end
    end
    return θ
end

function _unit_tier_unpack(θ::AbstractVector, p::Integer, q::Integer, kind::Symbol)
    T = eltype(θ)
    npar = _unit_tier_npar(p, q, kind)
    length(θ) == npar || throw(ArgumentError(
        "unit-tier parameter vector has length $(length(θ)); expected $npar."))
    intercepts = θ[1:p]
    beta = Matrix{T}(undef, p, q)
    @inbounds for k in 1:q
        for t in 1:p
            beta[t, k] = θ[p + (k - 1) * p + t]
        end
    end
    σ = exp(θ[p + p * q + 1])
    covθ = @view θ[(p + p * q + 2):end]
    if kind === :dep
        Σ, _ = _unpack_chol_cov(covθ, p)
    else
        Σ = zeros(T, p, p)
        @inbounds for t in 1:p
            Σ[t, t] = exp(2 * covθ[t])
        end
    end
    return intercepts, beta, σ, Σ
end

function _unit_tier_mu(intercepts, beta, X, p::Integer, n::Integer)
    T = promote_type(eltype(intercepts), eltype(beta),
                     X === nothing ? eltype(intercepts) : eltype(X))
    mu = Matrix{T}(undef, p, n)
    @inbounds for i in 1:n
        for t in 1:p
            mu[t, i] = intercepts[t]
        end
    end
    q = size(beta, 2)
    if X !== nothing && q > 0
        @inbounds for i in 1:n
            for k in 1:q
                xik = convert(T, X[i, k])
                for t in 1:p
                    mu[t, i] += beta[t, k] * xik
                end
            end
        end
    end
    return mu
end

# Exact marginal log-likelihood. Returns -Inf when a unit block is not PD.
# `sigma_eps` may be a ForwardDiff dual; callers validate real inputs.
function _unit_tier_marginal_loglik(Y::AbstractMatrix, ind_idx, mu::AbstractMatrix,
                                    Sigma_B::AbstractMatrix, sigma_eps)
    p = size(Y, 1)
    T = promote_type(eltype(Y), eltype(mu), eltype(Sigma_B), typeof(sigma_eps))
    σ = convert(T, sigma_eps)
    σ2 = σ * σ
    (isfinite(σ2) && σ2 > 0) || return convert(T, -Inf)
    Σ = Matrix{T}(undef, p, p)
    @inbounds for j in 1:p
        for i in 1:p
            Σ[i, j] = (Sigma_B[i, j] + Sigma_B[j, i]) / 2
        end
    end
    all(isfinite, Σ) || return convert(T, -Inf)
    twopi = convert(T, 2π)
    half = convert(T, 0.5)
    ll = zero(T)
    for idx in ind_idx
        m = length(idx)
        R = Matrix{T}(undef, p, m)
        @inbounds for (j, col) in enumerate(idx)
            for t in 1:p
                R[t, j] = Y[t, col] - mu[t, col]
            end
        end
        rbar = vec(sum(R; dims = 2)) ./ m
        ss = zero(T)
        @inbounds for j in 1:m
            ss += sum(abs2, R[:, j] .- rbar)
        end
        M = Matrix{T}(undef, p, p)
        @inbounds for j in 1:p
            for i in 1:p
                M[i, j] = m * Σ[i, j]
            end
            M[j, j] += σ2
        end
        cM = cholesky(Symmetric(M); check = false)
        issuccess(cM) || return convert(T, -Inf)
        quad = m * dot(rbar, cM \ rbar)
        (isfinite(quad) && isfinite(ss)) || return convert(T, -Inf)
        ll += -half * (m * p * log(twopi) + logdet(cM) + (m - 1) * p * log(σ2) +
                       quad + ss / σ2)
    end
    return isfinite(ll) ? ll : convert(T, -Inf)
end

function _unit_tier_group_index(unit::AbstractVector, n_obs::Integer, who::AbstractString)
    length(unit) == n_obs || throw(ArgumentError(
        "$who: unit has length $(length(unit)); Y has n_obs = $n_obs columns."))
    if Missing <: eltype(unit) && any(ismissing, unit)
        throw(ArgumentError("$who: unit must not contain missing."))
    end
    codes, _ = _code_grouping(unit)
    n_units = maximum(codes)
    ind_idx = [findall(==(g), codes) for g in 1:n_units]
    return ind_idx, n_units
end

function _unit_tier_as_float_matrix(A, who::AbstractString, what::AbstractString)
    A isa AbstractVecOrMat || throw(ArgumentError(
        "$who: $what must be a real vector or matrix."))
    if Missing <: eltype(A) && any(ismissing, A)
        throw(ArgumentError("$who: $what must not contain missing."))
    end
    M = try
        A isa AbstractVector ? reshape(collect(Float64, A), :, 1) : Matrix{Float64}(A)
    catch
        throw(ArgumentError("$who: $what must be a real vector or matrix."))
    end
    all(isfinite, M) || throw(ArgumentError("$who: $what must be finite."))
    return M
end

function _unit_tier_prepare(Y::AbstractMatrix, unit::AbstractVector, X, who::AbstractString;
                            require_replication::Bool)
    p, n = size(Y)
    p >= 1 || throw(ArgumentError("$who: Y must have at least one trait."))
    n >= 1 || throw(ArgumentError("$who: Y must have at least one observation."))
    _refuse_na_response(who, Y; nan = true)
    Yf = try
        Matrix{Float64}(Y)
    catch
        throw(ArgumentError("$who: Y must be a real matrix."))
    end
    all(isfinite, Yf) || throw(ArgumentError("$who: Y must be finite."))
    ind_idx, n_units = _unit_tier_group_index(unit, n, who)
    if require_replication
        n_units >= 2 || throw(ArgumentError(
            "$who: need at least 2 units to estimate a unit-level covariance; got $n_units."))
        any(idx -> length(idx) >= 2, ind_idx) || throw(ArgumentError(
            "$who: sigma_eps is not identifiable when no unit is observed more than once. " *
            "Every unit has a single observation, so Sigma_B and sigma_eps^2 I enter only " *
            "as their sum. Provide at least one unit with two or more observations."))
    end
    Xf = X
    if X !== nothing
        Xf = _unit_tier_as_float_matrix(X, who, "X")
        size(Xf, 1) == n || throw(ArgumentError(
            "$who: X has $(size(Xf, 1)) rows; Y has n_obs = $n columns."))
        if size(Xf, 2) == 0
            Xf = nothing
        elseif require_replication
            _check_intercept_design_rank(who, Xf)
        end
    end
    return Yf, Xf, ind_idx, n_units
end

"""
    unit_tier_gaussian_loglik(Y, unit, Sigma_B, sigma_eps;
                              intercepts=nothing, beta=nothing, X=nothing) -> Real

EXPERIMENTAL. Exact Gaussian marginal log-likelihood of the replicated unit-tier model
`y_i = μ_i + u_{g(i)} + e_i`, with `u_g ~ N(0, Sigma_B)` iid across units
and `e_i ~ N(0, sigma_eps^2 I_p)`.

`Y` is `p × n_obs`. `unit` has length `n_obs`. `Sigma_B` is `p × p` and is
symmetrised before the factorisation. `sigma_eps` must be finite and positive.

`μ_i = intercepts` when `X` is `nothing` (`intercepts` defaults to zeros).
With an `n_obs × q` design `X`, `beta` is `p × q` and
`μ_i = intercepts + beta * X[i, :]`.

The value matches the dense `vec(Y)` normal log-density of
`I ⊗ (sigma_eps^2 I) + (1 1') ⊗ Sigma_B` on each unit, including units of
size 1. A unit block that is not positive definite evaluates to `-Inf`.
This evaluator does not require two units or within-unit replication; those
identifiability checks belong to the fitters.
"""
function unit_tier_gaussian_loglik(Y::AbstractMatrix, unit::AbstractVector,
                                   Sigma_B::AbstractMatrix, sigma_eps::Real;
                                   intercepts=nothing, beta=nothing, X=nothing)
    who = "unit_tier_gaussian_loglik"
    sigma_eps isa Bool && throw(ArgumentError("$who: sigma_eps must be a positive real."))
    isfinite(sigma_eps) && sigma_eps > 0 || throw(ArgumentError(
        "$who: sigma_eps must be finite and positive."))
    Yf, Xf, ind_idx, _ = _unit_tier_prepare(Y, unit, X, who; require_replication = false)
    p, n = size(Yf)
    size(Sigma_B, 1) == p && size(Sigma_B, 2) == p || throw(ArgumentError(
        "$who: Sigma_B must be $p × $p; got $(size(Sigma_B))."))
    all(isfinite, Sigma_B) || throw(ArgumentError("$who: Sigma_B must be finite."))
    α = intercepts === nothing ? zeros(p) : collect(Float64, intercepts)
    length(α) == p || throw(ArgumentError(
        "$who: intercepts has length $(length(α)); Y has p = $p traits."))
    all(isfinite, α) || throw(ArgumentError("$who: intercepts must be finite."))
    q = Xf === nothing ? 0 : size(Xf, 2)
    B = if q == 0
        beta === nothing || throw(ArgumentError(
            "$who: pass X when beta is supplied."))
        zeros(p, 0)
    else
        beta === nothing && throw(ArgumentError(
            "$who: beta is required when X is supplied."))
        Bb = beta isa AbstractVector ? reshape(collect(Float64, beta), :, 1) :
             Matrix{Float64}(beta)
        size(Bb) == (p, q) || throw(ArgumentError(
            "$who: beta must be $p × $q; got $(size(Bb))."))
        all(isfinite, Bb) || throw(ArgumentError("$who: beta must be finite."))
        Bb
    end
    mu = _unit_tier_mu(α, B, Xf, p, n)
    return _unit_tier_marginal_loglik(Yf, ind_idx, mu, Sigma_B, sigma_eps)
end

function _unit_tier_packed_nll(θ::AbstractVector, Y::AbstractMatrix, ind_idx, kind::Symbol, X)
    p = size(Y, 1)
    q = X === nothing ? 0 : size(X, 2)
    intercepts, beta, σ, Σ = _unit_tier_unpack(θ, p, q, kind)
    mu = _unit_tier_mu(intercepts, beta, X, p, size(Y, 2))
    ll = _unit_tier_marginal_loglik(Y, ind_idx, mu, Σ, σ)
    return isfinite(ll) ? -ll : convert(typeof(ll), Inf)
end

function _unit_tier_mom_start(Y, ind_idx, X, kind::Symbol)
    p, n = size(Y)
    q = X === nothing ? 0 : size(X, 2)
    D = ones(Float64, n, 1 + q)
    if q > 0
        D[:, 2:end] .= X
    end
    intercepts = Vector{Float64}(undef, p)
    beta = Matrix{Float64}(undef, p, q)
    R = Matrix{Float64}(undef, p, n)
    for t in 1:p
        coef = D \ Y[t, :]
        intercepts[t] = coef[1]
        q > 0 && (beta[t, :] .= coef[2:end])
        R[t, :] .= Y[t, :] .- D * coef
    end
    ss = 0.0
    df = 0
    means = Vector{Vector{Float64}}()
    ms = Int[]
    sizehint!(means, length(ind_idx))
    for idx in ind_idx
        m = length(idx)
        cols = R[:, idx]
        rbar = vec(sum(cols; dims = 2)) ./ m
        ss += sum(abs2, cols .- rbar)
        df += (m - 1) * p
        push!(means, rbar)
        push!(ms, m)
    end
    σ2 = df > 0 ? ss / df : max(var(vec(R)), 1e-4)
    σ2 = max(σ2, 1e-6)
    Sb = zeros(p, p)
    for (rbar, m) in zip(means, ms)
        Sb .+= rbar * rbar' .- (σ2 / m) .* Matrix(I, p, p)
    end
    Sb ./= length(ind_idx)
    Sb .= (Sb .+ Sb') ./ 2
    if kind === :indep
        covθ = [log(sqrt(max(Sb[t, t], 1e-6))) for t in 1:p]
    else
        ev = eigen(Symmetric(Sb))
        λ = max.(real.(ev.values), 1e-6)
        Spd = ev.vectors * Diagonal(λ) * ev.vectors'
        Spd .= (Spd .+ Spd') ./ 2
        covθ = _unit_tier_pack_logchol(Spd)
    end
    return vcat(intercepts, vec(beta), log(sqrt(σ2)), covθ)
end

function _unit_tier_identity_start(θmom::Vector{Float64}, p::Integer, q::Integer, kind::Symbol)
    θ = copy(θmom)
    σ = exp(θ[p + p * q + 1])
    σ = clamp(σ, 1e-3, 1e3)
    θ[p + p * q + 1] = log(σ)
    cov = @view θ[(p + p * q + 2):end]
    if kind === :indep
        fill!(cov, log(σ))
    else
        fill!(cov, 0.0)
        idx = 1
        for j in 1:p
            cov[idx] = log(σ)
            idx += 1 + (p - j)
        end
    end
    return θ
end

function _unit_tier_observed_information(nll, θ::Vector{Float64})
    k = length(θ)
    grad = try
        ForwardDiff.gradient(nll, θ)
    catch e
        e isa InterruptException && rethrow()
        fill(NaN, k)
    end
    gnorm = all(isfinite, grad) ? maximum(abs, grad) : Inf
    H = try
        ForwardDiff.hessian(nll, θ)
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    V = fill(NaN, k, k)
    se = fill(NaN, k)
    pd = false
    if H !== nothing && all(isfinite, H)
        Hs = Symmetric((H .+ H') ./ 2)
        min_eig = try
            eigmin(Hs)
        catch e
            e isa InterruptException && rethrow()
            NaN
        end
        pd = isfinite(min_eig) && min_eig > 0
        if pd
            F = cholesky(Hs; check = false)
            if issuccess(F)
                V = Matrix((F \ I(k)))
                V .= (V .+ V') ./ 2
                for i in 1:k
                    se[i] = V[i, i] > 0 ? sqrt(V[i, i]) : NaN
                end
            else
                pd = false
            end
        end
    end
    return gnorm, se, V, pd
end

function _fit_unit_tier_gaussian(Y::AbstractMatrix, unit::AbstractVector, kind::Symbol;
                                X=nothing, family=Normal(),
                                g_tol::Real=1e-6, iterations::Integer=500)
    who = kind === :dep ? "fit_dep_gllvm" : "fit_indep_gllvm"
    family isa Normal || throw(ArgumentError(
        "$who: replicated unit-tier fitting is Gaussian only; got $(nameof(typeof(family)))."))
    isfinite(g_tol) && g_tol > 0 || throw(ArgumentError(
        "$who: g_tol must be finite and positive."))
    iterations >= 1 || throw(ArgumentError(
        "$who: iterations must be at least 1."))
    Yf, Xf, ind_idx, n_units = _unit_tier_prepare(Y, unit, X, who; require_replication = true)
    p, n = size(Yf)
    q = Xf === nothing ? 0 : size(Xf, 2)
    npar = _unit_tier_npar(p, q, kind)
    nll = θ -> _unit_tier_packed_nll(θ, Yf, ind_idx, kind, Xf)
    θ_mom = try
        _unit_tier_mom_start(Yf, ind_idx, Xf, kind)
    catch e
        e isa InterruptException && rethrow()
        θ = zeros(npar)
        θ[1:p] .= vec(mean(Yf; dims = 2))
        θ[p + p * q + 1] = log(0.5)
        if kind === :indep
            θ[(p + p * q + 2):end] .= log(0.5)
        else
            idx = p + p * q + 2
            for j in 1:p
                θ[idx] = log(0.5)
                idx += 1 + (p - j)
            end
        end
        θ
    end
    starts = (θ_mom, _unit_tier_identity_start(θ_mom, p, q, kind))
    options = Optim.Options(g_tol = Float64(g_tol), iterations = Int(iterations))
    best_θ = nothing
    best_val = Inf
    best_iter = 0
    best_optim_converged = false
    for θ0 in starts
        isfinite(nll(θ0)) || continue
        res = try
            Optim.optimize(nll, θ0, Optim.LBFGS(), options; autodiff = :forward)
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
        res === nothing && continue
        θhat = collect(Float64, Optim.minimizer(res))
        val = try
            Float64(nll(θhat))
        catch e
            e isa InterruptException && rethrow()
            Inf
        end
        if isfinite(val) && val < best_val
            best_val = val
            best_θ = θhat
            best_iter = Optim.iterations(res)
            best_optim_converged = Optim.converged(res)
        end
    end
    best_θ === nothing && throw(ArgumentError(
        "$who: did not find a finite optimum."))
    intercepts, beta, σ, Σ = _unit_tier_unpack(best_θ, p, q, kind)
    intercepts = collect(Float64, intercepts)
    beta = Matrix{Float64}(beta)
    Σ = Matrix{Float64}(Σ)
    Σ .= (Σ .+ Σ') ./ 2
    if kind === :indep
        for j in 1:p, i in 1:p
            i == j || (Σ[i, j] = 0.0)
        end
    end
    σ = Float64(σ)
    ll = -best_val
    gnorm, se, V, pd = _unit_tier_observed_information(nll, best_θ)
    se_ok = all(isfinite, se) && all(>(0), se)
    converged = best_optim_converged && isfinite(ll) && isfinite(gnorm) &&
                gnorm <= g_tol && pd && se_ok
    names = _unit_tier_parameter_names(p, q, kind)
    k = npar
    n_cells = p * n
    aic = 2 * k - 2 * ll
    bic = k * log(n_cells) - 2 * ll
    return UnitTierGaussianFit(kind, intercepts, beta, Σ, σ, ll, aic, bic, converged,
                               best_θ, names, se, V, gnorm, pd, k, p, n, n_units, best_iter)
end

"""
    fit_dep_gllvm(Y::AbstractMatrix, unit::AbstractVector; X=nothing,
                  family=Normal(), g_tol=1e-6, iterations=500,
                  reml=false, algorithm=nothing)
        -> UnitTierGaussianFit

!!! warning "Experimental"
    This fitter is experimental: its arguments and return value can change. It was compared
    with gllvmTMB on two small Gaussian data sets (`dep(0 + trait | unit)`); its interval coverage has not
    been studied.

Replicated-data Gaussian **dep** tier, the estimand of `dep(0 + trait | unit)`.

`Y` is `p × n_obs` (traits by observations). `unit` has length `n_obs` and
groups columns into units. Replication may be balanced or unbalanced. At
least two units are required, and at least one unit must contain two or more
observations. Without that repeat, `sigma_eps` is not separable from
`Sigma_B`.

The observation model is `y_i = μ_i + u_{g(i)} + e_i`, with
`u_g ~ N(0, Sigma_B)` iid across units and `e_i ~ N(0, sigma_eps^2 I_p)`.
`Sigma_B = L L'` is unstructured, with `p(p+1)/2` log-Cholesky coordinates
(positive Cholesky diagonal).

`X === nothing` gives trait-specific intercepts, `μ_i = intercepts`. An
`n_obs × q` matrix `X` (or a length-`n_obs` vector) adds trait-specific
slopes: `beta` is `p × q` and `μ_i = intercepts + beta * X[i, :]`. A column
of ones in `X`, or any other column in the intercept span, is an
`ArgumentError`.

The maximised value is [`unit_tier_gaussian_loglik`](@ref). `coef`,
`stderror`, `vcov`, and `confint` use the packed optimizer vector documented
on [`UnitTierGaussianFit`](@ref). `family` other than `Normal()` is rejected.

The one-argument [`fit_dep_gllvm`](@ref)`(Y)` matrix fitter is unchanged.

See also [`fit_indep_gllvm`](@ref).

With `reml = true` (experimental) the variances are estimated by restricted maximum likelihood,
and the result is a [`GaussianREMLModelFit`](@ref). `algorithm` is then `:ai_reml` (the default) or `:lbfgs`.
Missing responses are allowed there. `g_tol` is not used.
"""
function fit_dep_gllvm(Y::AbstractMatrix, unit::AbstractVector; X=nothing,
                       family=Normal(), g_tol::Real=1e-6, iterations::Integer=500,
                       reml::Bool=false, algorithm::Union{Nothing, Symbol}=nothing)
    search = _reml_controls("fit_dep_gllvm", reml, algorithm, (; g_tol = (g_tol, 1e-6)))
    if reml
        family isa Normal || throw(ArgumentError(
            "fit_dep_gllvm: REML is for Gaussian responses only; got $(nameof(typeof(family)))."))
        return _fit_unit_reml("fit_dep_gllvm", :dep, Y, unit; X = X, algorithm = search,
                              iterations = iterations)
    end
    return _fit_unit_tier_gaussian(Y, unit, :dep; X = X, family = family,
                                   g_tol = g_tol, iterations = iterations)
end

"""
    fit_indep_gllvm(Y::AbstractMatrix, unit::AbstractVector; X=nothing,
                    family=Normal(), g_tol=1e-6, iterations=500,
                    reml=false, algorithm=nothing)
        -> UnitTierGaussianFit

!!! warning "Experimental"
    This fitter is experimental: its arguments and return value can change. It was compared
    with gllvmTMB on two small Gaussian data sets (`indep(0 + trait | unit)`); its interval coverage has not
    been studied.

Replicated-data Gaussian **indep** tier, the estimand of
`indep(0 + trait | unit)`.

Same observation model as the two-argument [`fit_dep_gllvm`](@ref), except
`Sigma_B = Diagonal(σ_B.^2)` has `p` free log standard-deviation coordinates
and exact zero off-diagonal covariance. `sigma_eps` is still one shared
isotropic observation residual. Input checks match the dep fitter: at least
two units, at least one repeated unit, finite `Y` and `X`, and a full-rank
intercept-plus-`X` design.

With `reml = true` (experimental) the variances are estimated by restricted maximum likelihood,
and the result is a [`GaussianREMLModelFit`](@ref). `algorithm` is then `:ai_reml` (the default) or `:lbfgs`.
Missing responses are allowed there. `g_tol` is not used.
"""
function fit_indep_gllvm(Y::AbstractMatrix, unit::AbstractVector; X=nothing,
                         family=Normal(), g_tol::Real=1e-6, iterations::Integer=500,
                         reml::Bool=false, algorithm::Union{Nothing, Symbol}=nothing)
    search = _reml_controls("fit_indep_gllvm", reml, algorithm, (; g_tol = (g_tol, 1e-6)))
    if reml
        family isa Normal || throw(ArgumentError(
            "fit_indep_gllvm: REML is for Gaussian responses only; got $(nameof(typeof(family)))."))
        return _fit_unit_reml("fit_indep_gllvm", :indep, Y, unit; X = X, algorithm = search,
                              iterations = iterations)
    end
    return _fit_unit_tier_gaussian(Y, unit, :indep; X = X, family = family,
                                   g_tol = g_tol, iterations = iterations)
end

StatsAPI.coef(fit::UnitTierGaussianFit) = copy(fit.parameters)
StatsAPI.loglikelihood(fit::UnitTierGaussianFit) = fit.loglik
StatsAPI.dof(fit::UnitTierGaussianFit) = fit.npar
StatsAPI.nobs(fit::UnitTierGaussianFit) = fit.p * fit.n_obs
StatsAPI.aic(fit::UnitTierGaussianFit) = fit.aic
StatsAPI.bic(fit::UnitTierGaussianFit) = fit.bic
StatsAPI.vcov(fit::UnitTierGaussianFit) = copy(fit.vcov)
StatsAPI.stderror(fit::UnitTierGaussianFit) = copy(fit.stderror)

"""
    confint(fit::UnitTierGaussianFit; level=0.95) -> Matrix

Wald intervals for the packed parameters of a replicated unit-tier Gaussian
fit. Rows follow `fit.parameter_names` and [`coef`](@ref)`(fit)`. Columns are
`lower` and `upper`. The normal critical value multiplies
[`stderror`](@ref)`(fit)`, which comes from the observed Hessian on the
optimizer scale (`log(sigma_eps)`, log-Cholesky or log standard deviations),
not on the entries of `Sigma_B`.
"""
function StatsAPI.confint(fit::UnitTierGaussianFit; level::Real=0.95)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    z = quantile(Normal(), 0.5 + level / 2)
    est = fit.parameters
    se = fit.stderror
    return [est .- z .* se est .+ z .* se]
end
