# Per-trait diagonal Gaussian random slopes (gllvmTMB `diag_B_slope`).
#
# For trait t and observation i in group g(i), with an n×q design Z,
#
#   y_{t,i} = μ_{t,i} + Σ_k Z[i,k] b_{t,g(i),k} + e_{t,i}
#
#   b_{t,g,k} ~ N(0, σ_{t,k}^2)   independent across traits, groups, and columns
#   e_{t,i}   ~ N(0, σ_eps^2)
#   μ_{t,i}   = intercept_t + X[i, :] · β_t     (X absent ⇒ intercept only)
#
# σ_{t,k} = exp(θ_{t,k}) so the parameter is a log-SD. The marginal covariance
# for trait t in group g is the m_g × m_g block
#
#   V_{t,g} = σ_eps^2 I + Z_g Diagonal(σ_t.^2) Z_g'
#
# and the Gaussian log-likelihood is the sum of those G·p blocks. The
# matrix-determinant lemma reduces each block to a q×q factor
#
#   M = Diagonal(1 ./ σ_t.^2) + Z_g' Z_g / σ_eps^2
#   logdet(V) = logdet(M) + Σ_k log(σ_{t,k}^2) + m_g log(σ_eps^2)
#   r' V^{-1} r = ||r||^2 / σ_eps^2 - (Z_g' r)' M^{-1} (Z_g' r) / σ_eps^4
#
# This is a different estimand from `GaussianRandomSlopeFit`, whose single
# `b_g ~ N(0, Σ_b)` is shared by every trait.

struct _PerTraitRSGroup
    idx::Vector{Int}
    A::Matrix{Float64}    # q × q, Z_g' Z_g
    Zt::Matrix{Float64}   # q × m_g, Z_g'
end

struct _PerTraitRSObjective
    Y::Matrix{Float64}
    groups::Vector{_PerTraitRSGroup}
    X::Matrix{Float64}
    p::Int
    r::Int
    q::Int
end

"""
    PerTraitRandomSlopeFit

EXPERIMENTAL. Gaussian fit with an independent random-effect standard deviation for every
trait and every column of `Z` (`b_{t,g,k} ~ N(0, σ_{t,k}^2)`).

`intercepts` has length `p` (traits). `beta` is `p × r` (`r = 0` when no
fixed-effect design `X` was supplied). `sigma` is the `p × q` matrix of
random-effect SDs, in the same column order as `Z`. `sigma_eps` is the
residual SD shared by traits. `Y` is `p × n` (traits × observations),
`grouping` is the integer group code of each observation, `Z` is `n × q`,
and `X` is `n × r`. `term_names` and `trait_names` label the rows of
[`slope_sd_ci`](@ref).
"""
struct PerTraitRandomSlopeFit
    intercepts::Vector{Float64}
    beta::Matrix{Float64}
    sigma::Matrix{Float64}
    sigma_eps::Float64
    nlevels::Int
    q::Int
    loglik::Float64
    converged::Bool
    iterations::Int
    Y::Matrix{Float64}
    grouping::Vector{Int}
    Z::Matrix{Float64}
    X::Matrix{Float64}
    term_names::Vector{String}
    trait_names::Vector{String}
end

function Base.show(io::IO, f::PerTraitRandomSlopeFit)
    p = length(f.intercepts)
    print(io, "PerTraitRandomSlopeFit(p=", p, ", nlevels=", f.nlevels,
          ", q=", f.q, ", σ_eps=", round(f.sigma_eps; sigdigits = 4),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

function _per_trait_rs_is_ones(col)
    for x in col
        isfinite(x) || return false
        abs(float(x) - 1) <= 1e-12 || return false
    end
    return true
end

function _per_trait_rs_term_names(Z::AbstractMatrix, terms)
    q = size(Z, 2)
    terms === nothing || length(terms) == q ||
        throw(ArgumentError("fit_per_trait_random_slope_gaussian: length(terms) = $(length(terms)) must equal size(Z, 2) = $q"))
    if terms !== nothing
        return String[string(t) for t in terms]
    end
    out = Vector{String}(undef, q)
    for k in 1:q
        if k == 1 && _per_trait_rs_is_ones(@view Z[:, 1])
            out[k] = "intercept"
        elseif q == 2 && k == 2
            out[k] = "slope"
        else
            out[k] = "Z$k"
        end
    end
    return out
end

function _per_trait_rs_trait_names(p::Integer, trait_names)
    trait_names === nothing && return ["trait$t" for t in 1:p]
    length(trait_names) == p ||
        throw(ArgumentError("fit_per_trait_random_slope_gaussian: length(trait_names) = $(length(trait_names)) must equal the number of traits p = $p"))
    return String[string(t) for t in trait_names]
end

function _per_trait_rs_check_finite(caller::AbstractString, name::AbstractString, A::AbstractArray)
    if !all(isfinite, A)
        throw(ArgumentError("$caller does not accept non-finite values in `$name`."))
    end
    return nothing
end

function _per_trait_rs_groups(Z::AbstractMatrix, codes::AbstractVector{Int}, nlevels::Integer)
    q = size(Z, 2)
    groups = Vector{_PerTraitRSGroup}(undef, nlevels)
    for g in 1:nlevels
        idx = findall(==(g), codes)
        isempty(idx) && throw(ArgumentError(
            "fit_per_trait_random_slope_gaussian: group code $g has no observations"))
        Zg = Matrix{Float64}(@view Z[idx, :])
        groups[g] = _PerTraitRSGroup(idx, Zg' * Zg, collect(Zg'))
    end
    return groups
end

# Marginal log-likelihood. `sigma` is p×q of SDs (not variances). Generic in the
# parameter eltype so ForwardDiff can differentiate through the q×q factors.
function _per_trait_rs_loglik(obj::_PerTraitRSObjective, intercepts::AbstractVector,
        beta::AbstractMatrix, sigma::AbstractMatrix, sigma_eps::Real)
    p, r, q = obj.p, obj.r, obj.q
    T = promote_type(eltype(intercepts), eltype(beta), eltype(sigma), typeof(float(sigma_eps)))
    σe = convert(T, sigma_eps)
    σe2 = σe * σe
    ll = zero(T)
    twopi = convert(T, 2π)
    half = convert(T, 0.5)
    @inbounds for t in 1:p
        σ2 = Vector{T}(undef, q)
        for k in 1:q
            s = convert(T, sigma[t, k])
            σ2[k] = s * s
        end
        for g in obj.groups
            m = length(g.idx)
            rvec = Vector{T}(undef, m)
            for (j, i) in enumerate(g.idx)
                μ = convert(T, intercepts[t])
                if r > 0
                    μ += dot(@view(obj.X[i, :]), @view(beta[t, :]))
                end
                rvec[j] = obj.Y[t, i] - μ
            end
            svec = g.Zt * rvec
            M = Matrix{T}(undef, q, q)
            for c in 1:q, a in 1:q
                M[a, c] = g.A[a, c] / σe2
            end
            for k in 1:q
                M[k, k] += inv(σ2[k])
            end
            chol = cholesky(Symmetric(M))
            logdetV = logdet(chol) + sum(log, σ2) + m * log(σe2)
            quad = dot(rvec, rvec) / σe2 - dot(svec, chol \ svec) / (σe2 * σe2)
            ll -= half * (m * log(twopi) + logdetV + quad)
        end
    end
    return ll
end

function _per_trait_rs_nll(θ::AbstractVector, obj::_PerTraitRSObjective)
    p, r, q = obj.p, obj.r, obj.q
    length(θ) == p + p * r + p * q + 1 ||
        throw(DimensionMismatch("packed θ has length $(length(θ)); expected $(p + p * r + p * q + 1)"))
    intercepts = @view θ[1:p]
    beta = reshape(@view(θ[(p + 1):(p + p * r)]), p, r)
    logσ = reshape(@view(θ[(p + p * r + 1):(length(θ) - 1)]), p, q)
    sigma = exp.(logσ)
    sigma_eps = exp(θ[end])
    return -_per_trait_rs_loglik(obj, intercepts, beta, sigma, sigma_eps)
end

function (obj::_PerTraitRSObjective)(θ::AbstractVector)
    v = try
        _per_trait_rs_nll(θ, obj)
    catch
        return 1e12
    end
    return isfinite(v) ? v : 1e12
end

function _per_trait_rs_sigma_index(p::Integer, r::Integer, t::Integer, k::Integer)
    return p + p * r + (k - 1) * p + t
end

# Moment start: OLS fixed effects, then the covariance of within-group
# coefficients on Z. Used only as a warm start; the reported fit is the MLE.
function _per_trait_rs_start(obj::_PerTraitRSObjective)
    p, r, q = obj.p, obj.r, obj.q
    n = size(obj.Y, 2)
    F = r == 0 ? ones(n, 1) : hcat(ones(n), obj.X)
    FtF = F' * F
    for i in axes(FtF, 1)
        FtF[i, i] += 1e-8
    end
    cF = cholesky(Symmetric(FtF))
    intercepts = Vector{Float64}(undef, p)
    beta = zeros(p, r)
    R = Matrix{Float64}(undef, p, n)
    for t in 1:p
        coef = cF \ (F' * vec(@view obj.Y[t, :]))
        intercepts[t] = coef[1]
        r > 0 && (beta[t, :] = coef[2:end])
        for i in 1:n
            R[t, i] = obj.Y[t, i] - dot(@view(F[i, :]), coef)
        end
    end
    L = length(obj.groups)
    coefs = Array{Float64}(undef, p, q, L)
    sse = 0.0
    df = 0
    for (g, grp) in enumerate(obj.groups)
        m = length(grp.idx)
        Gmat = grp.A + 1e-8 * Matrix{Float64}(I, q, q)
        cG = cholesky(Symmetric(Gmat))
        for t in 1:p
            rv = R[t, grp.idx]
            b = cG \ (grp.Zt * rv)
            coefs[t, :, g] = b
            sse += sum(abs2, rv - grp.Zt' * b)
            df += max(m - q, 0)
        end
    end
    sigma = Matrix{Float64}(undef, p, q)
    for t in 1:p, k in 1:q
        v = L > 1 ? var(@view coefs[t, k, :]) : 0.09
        sigma[t, k] = sqrt(max(v, 1e-4))
    end
    σe2 = df > 0 ? sse / df : mean(abs2, R)
    return intercepts, beta, sigma, sqrt(max(σe2, 1e-4))
end

function _per_trait_rs_prepare(caller::AbstractString, Y::AbstractMatrix,
        grouping::AbstractVector, Z::AbstractMatrix,
        X::Union{Nothing, AbstractMatrix}, terms, trait_names)
    _refuse_na_response(caller, Y; nan = true)
    Yf = Matrix{Float64}(Y)
    Zf = Matrix{Float64}(Z)
    _per_trait_rs_check_finite(caller, "Z", Zf)
    p, n = size(Yf)
    q = size(Zf, 2)
    n >= 1 || throw(ArgumentError("$caller: Y must have at least one observation"))
    p >= 1 || throw(ArgumentError("$caller: Y must have at least one trait"))
    q >= 1 || throw(ArgumentError("$caller: Z must have at least one column; got $q"))
    length(grouping) == n || throw(ArgumentError(
        "$caller: length(grouping) = $(length(grouping)) must equal size(Y, 2) = $n"))
    size(Zf, 1) == n || throw(ArgumentError(
        "$caller: size(Z, 1) = $(size(Zf, 1)) must equal size(Y, 2) = $n"))
    if Missing <: eltype(grouping) && any(ismissing, grouping)
        throw(ArgumentError("$caller does not accept `missing` in `grouping`."))
    end
    if X === nothing
        Xf = Matrix{Float64}(undef, n, 0)
    else
        Xf = Matrix{Float64}(X)
        _per_trait_rs_check_finite(caller, "X", Xf)
        size(Xf, 1) == n || throw(ArgumentError(
            "$caller: size(X, 1) = $(size(Xf, 1)) must equal size(Y, 2) = $n"))
    end
    codes, _ = _code_grouping(grouping)
    nlevels = maximum(codes)
    groups = _per_trait_rs_groups(Zf, codes, nlevels)
    obj = _PerTraitRSObjective(Yf, groups, Xf, p, size(Xf, 2), q)
    tnames = _per_trait_rs_term_names(Zf, terms)
    trnames = _per_trait_rs_trait_names(p, trait_names)
    return obj, codes, nlevels, tnames, trnames
end

function per_trait_random_slope_marginal_loglik(Y::AbstractMatrix,
        grouping::AbstractVector, Z::AbstractMatrix,
        intercepts::AbstractVector, sigma::AbstractMatrix, sigma_eps::Real;
        X::Union{Nothing, AbstractMatrix} = nothing,
        beta::Union{Nothing, AbstractMatrix} = nothing)
    obj, _, _, _, _ = _per_trait_rs_prepare(
        "per_trait_random_slope_marginal_loglik", Y, grouping, Z, X, nothing, nothing)
    p, q = obj.p, obj.q
    length(intercepts) == p || throw(ArgumentError(
        "per_trait_random_slope_marginal_loglik: length(intercepts) = $(length(intercepts)) must equal p = $p"))
    size(sigma) == (p, q) || throw(ArgumentError(
        "per_trait_random_slope_marginal_loglik: size(sigma) = $(size(sigma)) must equal ($p, $q)"))
    # Dual numbers are `Real` but must not take this branch: ForwardDiff evaluates
    # the same function, and a comparison throw would hide the derivative.
    if sigma_eps isa AbstractFloat && !(sigma_eps > 0)
        throw(ArgumentError(
            "per_trait_random_slope_marginal_loglik: sigma_eps must be positive; got $sigma_eps"))
    end
    if eltype(sigma) <: AbstractFloat && !all(>(0), sigma)
        throw(ArgumentError(
            "per_trait_random_slope_marginal_loglik: every random-effect SD in sigma must be positive"))
    end
    r = obj.r
    if r == 0
        beta === nothing || size(beta, 2) == 0 || throw(ArgumentError(
            "per_trait_random_slope_marginal_loglik: beta has $(size(beta, 2)) columns but X was not supplied"))
        β = zeros(eltype(intercepts), p, 0)
    else
        beta === nothing && throw(ArgumentError(
            "per_trait_random_slope_marginal_loglik: pass beta (p × $(r)) with X"))
        size(beta) == (p, r) || throw(ArgumentError(
            "per_trait_random_slope_marginal_loglik: size(beta) = $(size(beta)) must equal ($p, $r)"))
        β = beta
    end
    return _per_trait_rs_loglik(obj, intercepts, β, sigma, sigma_eps)
end

"""
    fit_per_trait_random_slope_gaussian(Y, grouping, Z; X=nothing,
        terms=nothing, trait_names=nothing, g_tol=1e-6, iterations=500)
        -> PerTraitRandomSlopeFit

Maximum likelihood for the per-trait diagonal Gaussian random-slope model.

!!! warning "Experimental"
    This fitter is experimental: its arguments and return value can change. It is the
    model of gllvmTMB's diagonal route,
    `unique(0 + trait + (0 + trait):x | unit)`, and was compared with it on Gaussian data.
    gllvmTMB's two other random-slope routes, shared loadings (`latent(...)` with a slope)
    and phylogenetic slopes, have no counterpart here.

`Y` is `p × n` (traits × observations), the same orientation as
[`fit_gaussian_random_slope`](@ref). `grouping` has length `n`. `Z` is the
`n × q` random-effect design (column 1 is the random intercept when it is a
column of ones; further columns are slope covariates). `X` is an optional
`n × r` fixed-effect design with a separate coefficient row per trait, on top
of the per-trait intercept.

Random effects are independent across traits, groups, and columns of `Z`,
with standard deviations `σ_{t,k} = exp(θ_{t,k})`. The residual standard
deviation `σ_eps` is shared by traits. The marginal log-likelihood is the
exact Gaussian likelihood of the `G · p` blocks
`V_{t,g} = σ_eps^2 I + Z_g Diagonal(σ_t.^2) Z_g'`, evaluated with a `q × q`
Woodbury factor. The optimiser is LBFGS on
`[intercepts; vec(beta); vec(log σ); log σ_eps]`.
"""
function fit_per_trait_random_slope_gaussian(Y::AbstractMatrix,
        grouping::AbstractVector, Z::AbstractMatrix;
        X::Union{Nothing, AbstractMatrix} = nothing,
        terms::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
        trait_names::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
        g_tol::Real = 1e-6, iterations::Integer = 500)
    obj, codes, nlevels, tnames, trnames = _per_trait_rs_prepare(
        "fit_per_trait_random_slope_gaussian", Y, grouping, Z, X, terms, trait_names)
    iterations >= 1 || throw(ArgumentError(
        "fit_per_trait_random_slope_gaussian: iterations must be ≥ 1; got $iterations"))
    g_tol > 0 || throw(ArgumentError(
        "fit_per_trait_random_slope_gaussian: g_tol must be positive; got $g_tol"))
    intercepts0, beta0, sigma0, σe0 = _per_trait_rs_start(obj)
    θ0 = Vector{Float64}(undef, obj.p + obj.p * obj.r + obj.p * obj.q + 1)
    θ0[1:obj.p] = intercepts0
    θ0[(obj.p + 1):(obj.p + obj.p * obj.r)] = vec(beta0)
    θ0[(obj.p + obj.p * obj.r + 1):(length(θ0) - 1)] = vec(log.(sigma0))
    θ0[end] = log(σe0)
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(obj, θ0, ls,
        Optim.Options(g_tol = float(g_tol), iterations = Int(iterations)); autodiff = :forward)
    θhat = Optim.minimizer(res)
    nll_hat = try
        _per_trait_rs_nll(θhat, obj)
    catch
        Inf
    end
    ok = isfinite(nll_hat) && !_nll_failed(nll_hat)
    loglik, converged, iters = _fit_verdict(ok ? nll_hat : Inf,
        Optim.converged(res) && ok, Optim.iterations(res))
    p, r, q = obj.p, obj.r, obj.q
    intercepts = Vector{Float64}(θhat[1:p])
    beta = reshape(Vector{Float64}(θhat[(p + 1):(p + p * r)]), p, r)
    sigma = exp.(reshape(Vector{Float64}(θhat[(p + p * r + 1):(length(θhat) - 1)]), p, q))
    sigma_eps = exp(θhat[end])
    return PerTraitRandomSlopeFit(intercepts, beta, sigma, sigma_eps, nlevels, q,
        loglik, converged, iters, obj.Y, codes, Matrix{Float64}(Z), obj.X, tnames, trnames)
end

const _PER_TRAIT_RS_SD_FLOOR = 1e-8

function _per_trait_rs_ci_row(; trait, term, estimate, lower, upper, se_transformed,
        pd_hessian, method)
    return (; trait, term, estimate, lower, upper, se_transformed,
            transform = :log, pd_hessian, method)
end

function _per_trait_rs_failed_rows(fit::PerTraitRandomSlopeFit, scale::Symbol)
    p, q = size(fit.sigma)
    out = Vector{NamedTuple}(undef, p * q)
    i = 1
    for t in 1:p, k in 1:q
        σ = fit.sigma[t, k]
        θ = (isfinite(σ) && σ > 0) ? log(σ) : NaN
        est = scale === :log ? θ : (isfinite(θ) ? exp(θ) : (isfinite(σ) ? σ : NaN))
        out[i] = _per_trait_rs_ci_row(; trait = fit.trait_names[t], term = fit.term_names[k],
            estimate = est, lower = NaN, upper = NaN, se_transformed = NaN,
            pd_hessian = false, method = :failed)
        i += 1
    end
    return out
end

"""
    slope_sd_ci(fit::PerTraitRandomSlopeFit; level=0.95, scale=:sd)
    slope_sd_ci(fit::PerTraitRandomSlopeFit, Y, grouping, Z; level=0.95,
                scale=:sd, X=nothing)
        -> Vector{NamedTuple}

EXPERIMENTAL. Log-SD Wald intervals for the per-trait random-effect standard deviations
of a [`PerTraitRandomSlopeFit`](@ref). These match gllvmTMB's `slope_sd_ci()` for its
diagonal route only, and like those have not been checked for coverage in a full study. One row per `(trait, term)`, in trait order
and, within a trait, in the column order of `Z`. `term` is `"intercept"` for a
leading column of ones and `"slope"` for the second column when `Z` has two
columns, unless `terms` was passed to the fitter.

`scale = :sd` (default) reports `estimate = exp(θ̂)` with bounds
`exp(θ̂ ± z · se(θ̂))`. `scale = :log` reports `θ̂ = log(σ)` and
`θ̂ ± z · se(θ̂)`. `se_transformed` is always the standard error of `θ̂`, and
`transform` is `:log`. `se(θ̂)` is the corresponding diagonal entry of the
inverse observed Hessian of the negative marginal log-likelihood at the fitted
parameters, including the fixed effects and `log σ_eps`.

The one-argument method uses the `Y`, `grouping`, `Z`, and `X` stored on
`fit`. The four-argument method rebuilds that Hessian from the arrays you
pass (the same contract as `slope_sd_ci(::GaussianRandomSlopeFit, ...)`).
Pass `X` when the fit has fixed-effect columns.

A random-effect SD at or below `1e-8`, a non-finite residual SD, or an
observed Hessian that is not positive definite returns finite point estimates
where the SD is positive, with `NaN` bounds, `pd_hessian = false`, and
`method = :failed`.
"""
function slope_sd_ci(fit::PerTraitRandomSlopeFit, Y::AbstractMatrix,
        grouping::AbstractVector, Z::AbstractMatrix;
        level::Real = 0.95, scale::Symbol = :sd,
        X::Union{Nothing, AbstractMatrix} = nothing)
    0 < level < 1 || throw(ArgumentError("slope_sd_ci: level must be in (0, 1); got $level"))
    (scale === :sd || scale === :log) || throw(ArgumentError(
        "slope_sd_ci: scale must be :sd or :log; got :$scale"))
    p = length(fit.intercepts)
    q = fit.q
    n = size(Y, 2)
    size(fit.sigma) == (p, q) || throw(ArgumentError(
        "slope_sd_ci: size(fit.sigma) = $(size(fit.sigma)) must equal ($p, $q)"))
    size(fit.beta, 1) == p || throw(ArgumentError(
        "slope_sd_ci: size(fit.beta, 1) = $(size(fit.beta, 1)) must equal p = $p"))
    length(fit.trait_names) == p || throw(ArgumentError(
        "slope_sd_ci: length(trait_names) = $(length(fit.trait_names)) must equal p = $p"))
    length(fit.term_names) == q || throw(ArgumentError(
        "slope_sd_ci: length(term_names) = $(length(fit.term_names)) must equal q = $q"))
    size(Y, 1) == p || throw(ArgumentError(
        "slope_sd_ci: size(Y, 1) = $(size(Y, 1)) must equal the number of traits p = $p"))
    length(grouping) == n || throw(ArgumentError(
        "slope_sd_ci: length(grouping) = $(length(grouping)) must equal size(Y, 2) = $n"))
    size(Z, 1) == n || throw(ArgumentError(
        "slope_sd_ci: size(Z, 1) = $(size(Z, 1)) must equal size(Y, 2) = $n"))
    size(Z, 2) == q || throw(ArgumentError(
        "slope_sd_ci: size(Z, 2) = $(size(Z, 2)) must equal fit.q = $q"))
    r = size(fit.beta, 2)
    if X === nothing
        r == 0 || throw(ArgumentError(
            "slope_sd_ci: this fit has $r fixed-effect columns; pass X"))
        Xf = Matrix{Float64}(undef, n, 0)
    else
        Xf = Matrix{Float64}(X)
        size(Xf, 1) == n || throw(ArgumentError(
            "slope_sd_ci: size(X, 1) = $(size(Xf, 1)) must equal size(Y, 2) = $n"))
        size(Xf, 2) == r || throw(ArgumentError(
            "slope_sd_ci: size(X, 2) = $(size(Xf, 2)) must equal $(r), the column count of fit.beta"))
        _per_trait_rs_check_finite("slope_sd_ci", "X", Xf)
    end
    Yf = Matrix{Float64}(Y)
    Zf = Matrix{Float64}(Z)
    _per_trait_rs_check_finite("slope_sd_ci", "Y", Yf)
    _per_trait_rs_check_finite("slope_sd_ci", "Z", Zf)
    if Missing <: eltype(grouping) && any(ismissing, grouping)
        throw(ArgumentError("slope_sd_ci does not accept `missing` in `grouping`."))
    end
    codes, _ = _code_grouping(grouping)
    L = maximum(codes)
    L == fit.nlevels || throw(ArgumentError(
        "slope_sd_ci: grouping has $L groups but fit.nlevels = $(fit.nlevels)"))
    collapsed = !isfinite(fit.sigma_eps) || fit.sigma_eps <= _PER_TRAIT_RS_SD_FLOOR ||
        any(s -> !isfinite(s) || s <= _PER_TRAIT_RS_SD_FLOOR, fit.sigma)
    collapsed && return _per_trait_rs_failed_rows(fit, scale)

    obj = _PerTraitRSObjective(Yf, _per_trait_rs_groups(Zf, codes, L), Xf, p, r, q)
    θhat = Vector{Float64}(undef, p + p * r + p * q + 1)
    θhat[1:p] = fit.intercepts
    θhat[(p + 1):(p + p * r)] = vec(fit.beta)
    θhat[(p + p * r + 1):(length(θhat) - 1)] = vec(log.(fit.sigma))
    θhat[end] = log(fit.sigma_eps)
    H = try
        ForwardDiff.hessian(θ -> _per_trait_rs_nll(θ, obj), θhat)
    catch
        return _per_trait_rs_failed_rows(fit, scale)
    end
    Σ, pd = _tw_sigma_from_hessian_matrix(H)
    pd || return _per_trait_rs_failed_rows(fit, scale)

    z = quantile(Normal(), 0.5 + level / 2)
    out = Vector{NamedTuple}(undef, p * q)
    i = 1
    for t in 1:p, k in 1:q
        θ = log(fit.sigma[t, k])
        idx = _per_trait_rs_sigma_index(p, r, t, k)
        varθ = Σ[idx, idx]
        seθ = isfinite(varθ) && varθ >= 0 ? sqrt(varθ) : NaN
        if !isfinite(seθ)
            est = scale === :log ? θ : exp(θ)
            out[i] = _per_trait_rs_ci_row(; trait = fit.trait_names[t],
                term = fit.term_names[k], estimate = est, lower = NaN, upper = NaN,
                se_transformed = NaN, pd_hessian = false, method = :failed)
        else
            lo = θ - z * seθ
            hi = θ + z * seθ
            if scale === :log
                est, lower, upper = θ, lo, hi
            else
                est, lower, upper = exp(θ), exp(lo), exp(hi)
            end
            out[i] = _per_trait_rs_ci_row(; trait = fit.trait_names[t],
                term = fit.term_names[k], estimate = est, lower = lower, upper = upper,
                se_transformed = seθ, pd_hessian = true, method = :transformed_wald)
        end
        i += 1
    end
    return out
end

function slope_sd_ci(fit::PerTraitRandomSlopeFit; level::Real = 0.95, scale::Symbol = :sd)
    X = size(fit.X, 2) == 0 ? nothing : fit.X
    return slope_sd_ci(fit, fit.Y, fit.grouping, fit.Z; level = level, scale = scale, X = X)
end
