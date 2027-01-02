# Per-species (heteroscedastic) Gaussian GLLVM marginal log-likelihood + fit.
#
# This variant places a per-species residual SD φ_j on each trait. It does not
# reproduce R's fixed-residual plus unique-variance decomposition unless the
# fixed residual SD is supplied explicitly.
# GLLVModels.jl's shared-σ Gaussian path (src/likelihood.jl,
# src/fit.jl, src/profile.jl) uses a single σ_eps and is left UNTOUCHED. This file
# adds a parallel per-species variant.
#
# The only change relative to the scalar marginal is the per-trait diagonal of the
# marginal site covariance:
#
#   shared-σ:    M = Λ Λ' + σ_eps² · I_p          (constant diagonal)
#   per-species: M = Λ Λ' + diag(φ²_1, …, φ²_p)   (per-trait diagonal)
#
# Each site has covariance ΛΛ' + diag(φ²). Direct covariance Cholesky is
# deliberate here: subtractive Woodbury solves can lose the quadratic form near
# a zero residual variance. This costs O(p³); EM retains its own fast path.
# Fixed effects use the same complete p×n×q design convention as likelihood.jl.
#
# The shared-σ fit profiles the single σ_eps analytically (src/profile.jl). That
# closed-form profile does NOT generalise to a per-species vector, so the
# per-species fit optimises the variances numerically — expected and fine.

using LinearAlgebra

"""
    gaussian_pervar_marginal_loglik(y, Λ, φ²vec; X=nothing, β=nothing, mask=nothing) -> Real

Gaussian GLLVM marginal log-likelihood with **per-species** (heteroscedastic)
residual variances. `y` is `p × n_sites`, `Λ` is `p × K` unit-tier loadings, and
`φ²vec` is the length-`p` vector of per-species residual **variances** `V_j = φ_j²`
(NOT SDs).

Each site `y_s ~ N(X_s β, M)` with `M = Λ Λ' + diag(φ²vec)`. The marginal is
computed by directly factoring the `p × p` covariance. This avoids subtractive
Woodbury cancellation near a zero residual variance. The factorization costs
O(p³); the intercept-only EM fitter retains its separate fast path.

Fixed effects: pass both `X::Array{<:Real,3}` of shape `(p, n_sites, q)` and
`β::Vector` of length `q`, or neither. When `β`/`X` are omitted the residual is
`y` itself (no centering) — identical to `gaussian_marginal_loglik`'s convention.

Passing a constant variance vector `fill(σ², p)` reproduces the scalar marginal
`gaussian_marginal_loglik(y, Λ, sqrt(σ²); …)` to machine precision.

`mask` (`false` = unobserved) drops those cells: each site contributes the normal
density of its observed subvector, with covariance `Λ[obs,:] Λ[obs,:]' + diag(φ²[obs])`.
`mask = nothing` is the complete-data factorization above.
"""
function gaussian_pervar_marginal_loglik(y::AbstractMatrix, Λ::AbstractMatrix,
                                         φ²vec::AbstractVector;
                                         X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                                         β::Union{Nothing, AbstractVector} = nothing,
                                         mask = nothing)
    # Complete data keeps the factorization below. A mask (including one derived from
    # `missing`) uses the marginal of each site's observed subvector (#1107).
    mask === nothing || return _gaussian_pervar_observed_loglik(y, Λ, φ²vec; X, β, mask)
    p, n = size(y)
    K    = size(Λ, 2)
    length(φ²vec) == p ||
        throw(ArgumentError("φ²vec length ($(length(φ²vec))) must equal p ($p)"))
    # float(...): all-integer arguments must not make T an Int (InexactError below).
    T = float(promote_type(eltype(y), eltype(Λ), eltype(φ²vec)))

    # Residual ε = y - X β if fixed effects supplied (mirrors likelihood.jl).
    if X === nothing && β === nothing
        resid = y
        Tres = T
    else
        (X === nothing || β === nothing) &&
            throw(ArgumentError("Provide both X and β or neither"))
        q = size(X, 3)
        size(X, 1) == p ||
            throw(ArgumentError("X first dim ($(size(X,1))) must equal p ($p)"))
        size(X, 2) == n ||
            throw(ArgumentError("X second dim ($(size(X,2))) must equal n_sites ($n)"))
        length(β) == q ||
            throw(ArgumentError("β length ($(length(β))) must equal size(X, 3) ($q)"))
        Tres = promote_type(T, eltype(X), eltype(β))
        resid = Matrix{Tres}(undef, p, n)
        @inbounds for s in 1:n, t in 1:p
            μ_ts = zero(Tres)
            for k in 1:q
                μ_ts += X[t, s, k] * β[k]
            end
            resid[t, s] = y[t, s] - μ_ts
        end
    end

    # Per-species diagonal: d[t] = φ²_t. This is the ONLY substantive difference
    # from the shared-σ marginal (which uses d[t] = σ_eps² for all t).
    Td = promote_type(T, eltype(φ²vec))
    d  = Vector{Td}(undef, p)
    @inbounds for t in 1:p
        d[t] = convert(Td, φ²vec[t])
    end

    all(v -> isfinite(v) && v > 0, d) ||
        throw(ArgumentError("residual variances must be finite and positive"))
    # Direct covariance factorization remains stable when one diagonal variance
    # approaches zero but the loading contribution keeps the covariance SPD.
    F = cholesky(Symmetric(Λ * Λ' + Diagonal(d)))
    logdet_M = logdet(F)

    # Quadratic form Σ_s r_s' M⁻¹ r_s via covariance solves.
    Minv_r = F \ resid                 # p × n
    quad   = sum(resid .* Minv_r)

    Tout = promote_type(Tres, Td)
    return -convert(Tout, 0.5) * (n * p * log(convert(Tout, 2π)) + n * logdet_M + quad)
end

# Cholesky of Λ[obs,:] Λ[obs,:]' + diag(φ²[obs]): the marginal covariance of one
# site's observed responses. `obs` is a vector of trait indices.
function _pervar_obs_cholesky(Λ, φ², obs)
    Lo = Λ[obs, :]
    M = Lo * Lo'
    @inbounds for i in eachindex(obs)
        M[i, i] += φ²[obs[i]]
    end
    return cholesky(Symmetric(M))
end

# Profiled coefficients for a masked per-species Gaussian: GLS of the observed
# subvector at each site. `obs_by_site[s]` lists the observed traits at site s.
function _pervar_profile_beta(Λ, φ², Y, X, obs_by_site)
    q = size(X, 3)
    T = promote_type(eltype(Λ), eltype(φ²))
    q == 0 && return T[]
    A = zeros(T, q, q)
    b = zeros(T, q)
    for (site, obs) in pairs(obs_by_site)
        isempty(obs) && continue
        F = _pervar_obs_cholesky(Λ, φ², obs)
        Xi = X[obs, site, :]
        yi = Y[obs, site]
        A += Xi' * (F \ Xi)
        b += Xi' * (F \ yi)
    end
    return cholesky(Symmetric(A)) \ b
end

# Marginal log-likelihood of the observed subvectors. `X`/`β` both nothing means
# a zero mean; otherwise the residual is `y - X β` and masked cells are not read.
function _pervar_observed_loglik_sites(y, Λ, φ², X, β, obs_by_site)
    T = promote_type(eltype(Λ), eltype(φ²), eltype(y),
                     β === nothing ? Float64 : eltype(β))
    q = X === nothing ? 0 : size(X, 3)
    acc = zero(T)
    for (site, obs) in pairs(obs_by_site)
        isempty(obs) && continue
        k = length(obs)
        F = _pervar_obs_cholesky(Λ, φ², obs)
        r = Vector{T}(undef, k)
        @inbounds for i in 1:k
            t = obs[i]
            μ = zero(T)
            if q > 0
                for j in 1:q
                    μ += X[t, site, j] * β[j]
                end
            end
            yt = y[t, site]
            ismissing(yt) && throw(ArgumentError(
                "observed Gaussian response ($t, $site) is missing"))
            isfinite(yt) || throw(ArgumentError(
                "observed Gaussian response ($t, $site) must be finite"))
            r[i] = yt - μ
        end
        acc -= convert(T, 0.5) * (k * log(convert(T, 2π)) + logdet(F) + dot(r, F \ r))
    end
    return acc
end

function _gaussian_pervar_observed_loglik(y, Λ, φ²vec; X, β, mask)
    p, n = size(y)
    size(Λ, 1) == p ||
        throw(ArgumentError("Λ first dim ($(size(Λ, 1))) must equal p ($p)"))
    length(φ²vec) == p ||
        throw(ArgumentError("φ²vec length ($(length(φ²vec))) must equal p ($p)"))
    size(mask) == (p, n) || throw(DimensionMismatch(
        "mask size $(size(mask)) must equal size(y) $((p, n))"))
    (X === nothing) == (β === nothing) ||
        throw(ArgumentError("Provide both X and β or neither"))
    if X !== nothing
        size(X, 1) == p ||
            throw(ArgumentError("X first dim ($(size(X, 1))) must equal p ($p)"))
        size(X, 2) == n ||
            throw(ArgumentError("X second dim ($(size(X, 2))) must equal n_sites ($n)"))
        length(β) == size(X, 3) ||
            throw(ArgumentError("β length ($(length(β))) must equal size(X, 3) ($(size(X, 3)))"))
    end
    all(v -> isfinite(v) && v > 0, φ²vec) ||
        throw(ArgumentError("residual variances must be finite and positive"))
    obs_by_site = [findall(view(mask, :, s)) for s in 1:n]
    return _pervar_observed_loglik_sites(y, Λ, φ²vec, X, β, obs_by_site)
end

# `mask === nothing` and no `missing` in `Y` keeps the complete-data path.
# `missing` with no mask derives `observed_mask(Y)` and logs that once (#1107).
# An explicit mask is validated by `_resolve_obs_mask` (a `missing` cell marked
# observed is an ArgumentError). Float64 `Y` does not scan for `missing`.
function _derive_obs_mask(mask, Y; caller::AbstractString)
    if mask !== nothing
        size(mask) == size(Y) || throw(DimensionMismatch(
            "$caller: mask size $(size(mask)) must equal size(Y) $(size(Y))"))
        return _resolve_obs_mask(mask, Y)
    end
    Missing <: eltype(Y) || return nothing
    any(ismissing, Y) || return nothing
    msk = observed_mask(Y)
    _check_every_trait_observed(msk, Y)          # one shared message (#1107 follow-up)
    @info "$caller: derived the observation mask from missing entries in Y" maxlog=1
    return msk
end

"""
    GaussianPerVarFit

Result of [`fit_gaussian_pervar_gllvm`](@ref): the heteroscedastic Gaussian GLLVM
fit with a per-species residual variance.

Fields:
- `β::Vector`    — GLS coefficients (length `q` when `X` is supplied), or
  per-species intercepts (length `p`) when `X=nothing`.
- `Λ::Matrix`    — fitted unit-tier loadings (`p × K`).
- `φ²::Vector`   — total per-species diagonal variances (length `p`).
- `ψ²::Vector`   — estimated unique variances; `φ² = ψ² + fixed_residual_sd²`.
- `fixed_residual_sd` — supplied independent residual SD, zero by default.
- `loglik`       — converged marginal log-likelihood.
- `converged`    — whether the search finished at an optimum inside the model; `false`
  when a unique variance ended at zero.
- `iterations`   — Optim iteration count.
- `integration` — requested/actual AGHQ fallback information, or `nothing` by default.
- `has_X` — whether the fit used a design `X`, so `β` holds its coefficients and not
  the per-species intercepts (the two have the same length when `q == p`).
- `X` — the training design `(p, n, q)`, or `nothing` when the fit used trait
  intercepts only. Training-size [`predict`](@ref) / [`getLV`](@ref) reuse it
  when `X` is omitted.
- `n` — training site count. `0` means a legacy constructor that did not record it.
- `weights` — the `p × n` observation weights of a weighted fit, else `nothing`. With
  weights, `loglik` is the weighted objective and not a log-likelihood, so
  `loglikelihood`, `aic` and `bic` refuse the fit.
"""
struct GaussianPerVarFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    φ²::Vector{Float64}
    loglik::Float64
    converged::Bool
    iterations::Int
    ψ²::Vector{Float64}
    fixed_residual_sd::Float64
    integration::Union{Nothing,AbstractIntegrationInfo}
    has_X::Bool
    X::Union{Nothing,Array{Float64,3}}
    n::Int
    weights::Union{Nothing,Matrix{Float64}}
end

# Preserve construction of the original unconstrained per-variance result.
GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations) =
    GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations, copy(φ²), 0.0)
GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations, ψ², fixed_residual_sd) =
    GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations, ψ², fixed_residual_sd, nothing)
GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations, ψ², fixed_residual_sd, integration) =
    GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations, ψ², fixed_residual_sd, integration,
                      length(β) != size(Λ, 1))
GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations, ψ², fixed_residual_sd, integration,
                  has_X) =
    GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations, ψ², fixed_residual_sd, integration,
                      has_X, nothing, 0)
GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations, ψ², fixed_residual_sd, integration,
                  has_X, X, n) =
    GaussianPerVarFit(β, Λ, φ², loglik, converged, iterations, ψ², fixed_residual_sd, integration,
                      has_X, X, n, nothing)

_pervar_store_X(::Nothing) = nothing
_pervar_store_X(X::AbstractArray{<:Real, 3}) = Array{Float64, 3}(X)

function Base.show(io::IO, fit::GaussianPerVarFit)
    p, K = size(fit.Λ)
    print(io, "GaussianPerVarFit(p=$p, K=$K, loglik=",
          round(fit.loglik; digits = 4),
          ", converged=", fit.converged,
          ", iterations=", fit.iterations)
    if fit.integration !== nothing
        info = fit.integration
        print(io, ", integration=exact Gaussian/Laplace, requested=", info.requested,
              ", reason=", info.reason)
    end
    print(io, ")")
end
Base.summary(fit::GaussianPerVarFit) = sprint(show, fit)

# Unique variances that ended at zero (#736): below 1e-6 of the total variance of the trait, or
# at the floor `eps()` of the EM steps, where a constant trait ends (its total is zero too).
const _PERVAR_ZERO_TOL = 1e-6

function _pervar_zero_variance_traits(fit::GaussianPerVarFit)
    total = vec(sum(abs2, fit.Λ; dims = 2)) .+ fit.φ²
    return findall(@. fit.ψ² < _PERVAR_ZERO_TOL * total || fit.ψ² <= 2 * eps())
end

# Every route of `fit_gaussian_pervar_gllvm` ends here: at a limit the numbers are kept and
# `converged` is false. `Y`, `X` and `msk` (`nothing` when complete) are the data of the fit; they
# tell a trait explained by the latent variables from one with an unbounded log-likelihood.
function _pervar_finish(fit::GaussianPerVarFit, request, controls, Y, X, msk)
    traits = fit.converged ? _pervar_zero_variance_traits(fit) : Int[]
    if !isempty(traits)
        @warn string("fit_gaussian_pervar_gllvm: the unique variance ended at zero for ",
            join((string("trait ", t) for t in traits), ", "), ". The estimates are kept and ",
            "the fit is reported as not converged. A trait with the same value everywhere ",
            "does this", fit.fixed_residual_sd > 0 ? "" :
            ", and its log-likelihood then has no upper limit", "; so does a trait that ",
            "the latent variables explain completely (a Heywood case; try a smaller K).")
        (fit.fixed_residual_sd > 0 || _pervar_zero_bounded(fit, traits, Y, X, msk)) &&
            _note_fit_at_limit()
        fit = GaussianPerVarFit(fit.β, fit.Λ, fit.φ², fit.loglik, false, fit.iterations,
            fit.ψ², fit.fixed_residual_sd, fit.integration, fit.has_X, fit.X, fit.n, fit.weights)
    end
    return _pervar_with_fallback(fit, request, controls)
end

function _pervar_zero_bounded(fit::GaussianPerVarFit, traits, Y, X, msk)
    seen(t, s) = msk === nothing || msk[t, s]
    μ(t, s) = X === nothing ? fit.β[t] : dot(view(X, t, s, :), fit.β)
    n = size(Y, 2)
    R = [seen(t, s) ? Y[t, s] - μ(t, s) : 0.0 for t in traits, s in 1:n]
    size_y = [sqrt(sum(abs2(Y[t, s]) for s in 1:n if seen(t, s); init = 0.0)) for t in traits]
    return _zero_residual_bounded(R, size_y)
end

function _pervar_with_fallback(fit, request, controls)
    request === :off && return fit
    k = request === :auto ? 5 : request
    reason = k == 1 ? :laplace_rule : fit.fixed_residual_sd > 0 ?
        :other_random_blocks : :pervar_aghq_unimplemented
    if k != 1
        detail = reason === :other_random_blocks ?
            "Stage 1a requires a loadings-only block; this model includes trait-specific unique effects" :
            "the plain heteroscedastic Gaussian AGHQ adapter is not implemented"
        @warn "AGHQ request retained exact Gaussian/Laplace" reason=reason requested=request detail=detail
    end
    # No quadrature ran: do not fabricate modes, gradients or adaptation results.
    info = AGHQFitInfo(request, :laplace, 1, k, 1, reason, false, Inf, controls,
        (fixed_residual_sd=fit.fixed_residual_sd,), nothing, AGHQAdaptation[], nothing, "", NaN)
    return GaussianPerVarFit(fit.β, fit.Λ, fit.φ², fit.loglik, fit.converged,
        fit.iterations, fit.ψ², fit.fixed_residual_sd, info, fit.has_X, fit.X, fit.n, fit.weights)
end

_loadings(fit::GaussianPerVarFit) = fit.Λ
# As for a weighted `PoissonFit`: the objective of a weighted fit is not a likelihood.
function _loglik(fit::GaussianPerVarFit)
    fit.weights === nothing || throw(ArgumentError(
        "the log-likelihood is undefined for a fit with observation weights: it maximised a " *
        "weighted objective, not an ordinary likelihood (fit.loglik holds that objective). " *
        "Refit without weights for likelihood-based comparison (loglikelihood, aic, bic)."))
    return fit.loglik
end

# Ledermann (1940) bound for Σ = ΛΛ' + diag(ψ) with one ψ per response.
function _ledermann_pervar_k_admissible(p::Integer, K::Integer)
    (p - K)^2 >= p + K
end

# Free params: requested fixed effects + reduced loadings + residual variances.
function _nparams(fit::GaussianPerVarFit)
    p, K = size(fit.Λ)
    return length(fit.β) + rr_theta_len(p, K) + p
end

# Log-likelihood of the centred data `Yc` under N(0, ΛΛ' + diag(ψ²)), from the QR factor of
# [Λ'; diag(ψ)], so ΛΛ' + diag(ψ²) is never formed. As a unique variance tends to 0, both the
# Woodbury form of `em_fa` and the Cholesky form of `gaussian_pervar_marginal_loglik` can break
# down and report a huge positive number; this form keeps about half the digits more.
function _pervar_stable_loglik(Yc, Λ, ψ²)
    p, n = size(Yc)
    R = UpperTriangular(qr(vcat(Matrix{Float64}(Λ)', Matrix(Diagonal(sqrt.(ψ²))))).R)
    all(!iszero, diag(R)) || return -Inf
    ll = -(n * p * log(2π) + 2n * sum(log ∘ abs, diag(R)) + sum(abs2, R' \ Yc)) / 2
    return isfinite(ll) ? ll : -Inf
end

# The factor-analysis likelihood can have several optima (#736). From the one PPCA start the
# search can stop at a lower one, with a unique variance at zero (30 log-likelihood units below
# the best optimum on MASS::biopsy, K = 2). When the fit ends unconverged or with a unique
# variance at zero, try EM from a few seeded random starts. A restart replaces the fit only if
# `_pervar_stable_loglik` agrees with its log-likelihood and is higher than for the fit. A
# constant trait is left alone: its likelihood has no upper limit. An error in one start (other
# than an interrupt) skips that start, or its polish, so that the fit is never lost.
const _PERVAR_RESTARTS = 5
const _PERVAR_AGREE_TOL = 1e-4   # reported against recomputed log-likelihood

function _pervar_restart(fit::GaussianPerVarFit, Yc, K; em_tol, g_tol, iterations)
    fit.converged && isempty(_pervar_zero_variance_traits(fit)) && return fit
    p, n = size(Yc)
    v = vec(sum(abs2, Yc; dims = 2)) ./ n
    all(>(0), v) || return fit
    starts = Any[]
    for s in 1:_PERVAR_RESTARTS
        start = randn(Random.Xoshiro(736 + s), p, K) .* sqrt.(v ./ K)
        em = try
            em_fa(Yc, K; λ_init = start, ψ_init = v ./ 2, tol = em_tol,
                  max_iter = max(Int(iterations), 2000))
        catch err
            err isa InterruptException && rethrow()
            continue                   # a failed start must not lose the fit
        end
        push!(starts, (stable = _pervar_stable_loglik(Yc, em[1], em[2]), em = em))
    end
    floor_ll = _pervar_stable_loglik(Yc, fit.Λ, fit.ψ²) + 1e-6
    accept(Λ, ψ², ll) = begin
        stable = _pervar_stable_loglik(Yc, Λ, ψ²)
        stable > floor_ll && abs(ll - stable) <= _PERVAR_AGREE_TOL
    end
    # Best recomputed value first; a start that fails the check gives way to the next.
    for (stable, em) in sort!(starts; by = x -> x.stable, rev = true)
        stable > floor_ll || break
        Λ, ψ², ll, iters, conv = em
        if !conv                       # the same L-BFGS polish as for the first start
            # The line search can throw (#736); the EM point of this start is then kept.
            try
                rrlen = rr_theta_len(p, K)
                function nll(θ)
                    L = unpack_lambda(θ[1:rrlen], p, K)
                    d = exp.(θ[(rrlen + 1):end])
                    all(x -> isfinite(x) && x > 0, d) || return oftype(first(θ), Inf)
                    try
                        return -gaussian_pervar_marginal_loglik(Yc, L, d)
                    catch err
                        err isa PosDefException || rethrow()
                        return oftype(first(θ), Inf)
                    end
                end
                R = Matrix{Float64}(qr(Matrix{Float64}(Λ)').R')
                θ0 = vcat(pack_lambda(R), log.(max.(ψ², eps())))
                if isfinite(nll(θ0))
                    res = Optim.optimize(nll, θ0, Optim.LBFGS(),
                        Optim.Options(g_tol = g_tol, iterations = Int(iterations));
                        autodiff = :forward)
                    θ = Optim.minimizer(res)
                    Λp = unpack_lambda(θ[1:rrlen], p, K)
                    ψp = exp.(θ[(rrlen + 1):end])
                    llp = -nll(θ)
                    if llp >= ll && accept(Λp, ψp, llp)
                        Λ, ψ², ll = Λp, ψp, llp
                        _, conv, polish_iters = _fit_verdict(res)
                        iters += polish_iters
                    end
                end
            catch err
                err isa InterruptException && rethrow()
            end
        end
        accept(Λ, ψ², ll) || continue
        return GaussianPerVarFit(fit.β, Matrix{Float64}(Λ), collect(Float64, ψ²), Float64(ll),
            conv, iters, collect(Float64, ψ²), 0.0, nothing, false, nothing, fit.n)
    end
    return fit
end

"""
    fit_gaussian_pervar_gllvm(Y; K, X=nothing, mask=nothing, fixed_residual_sd=0.0,
                             aghq=false, aghq_control=(;), g_tol=1e-5, iterations=1000)
        -> GaussianPerVarFit

Fit a heteroscedastic (per-species variance) Gaussian GLLVM by EM or L-BFGS.

For this per-species residual model (`Σ = Λ Λ' + diag(ψ)` with one ψ per trait),
`K` must satisfy the Ledermann identifiability bound `(p - K)² ≥ p + K` (e.g.
`p = 4` → `K ≤ 1`, `p = 5` → `K ≤ 2`, `p = 10` → `K ≤ 6`). The shared-residual
fitter `fit_gaussian_gllvm` uses one scalar `σ_eps` and a weaker
computational limit (`K < p` for the PPCA warm start only). Inadmissible `K`
here raises `ArgumentError` before optimisation.

`Y` is `p × n_sites`. Optimises `θ = [vec(packed Λ); log φ²_1 … log φ²_p]` with
fixed effects profiled out analytically. With `X=nothing` and complete data, the
`p` trait intercepts are the row means of `Y`, independent of the covariance. An explicit finite,
full-column-rank design `X` of shape `(p, n_sites, q)` defines the complete mean
`X_s * β`; no intercept is added. Its `q` coefficients are profiled by GLS at
each covariance evaluation. A zero-column design specifies a zero mean.

A trait with the same value in every observed cell gives a warning, once per session.
Its residual variance can go to zero, where the log-likelihood has no upper limit, so
`loglik`, `aic` and `bic` of such a fit mean nothing unless `fixed_residual_sd > 0`.

`missing` entries in `Y` derive an observation mask (`false` where `Y` is
`missing`) and emit one `@info` (`maxlog=1`) that the mask was derived. An
explicit `mask` is also accepted and does not emit that notice. Masked cells are
dropped from the marginal (the observed subvector at each site). Intercepts or
`X` coefficients are then the profiled GLS estimates on the observed cells, not
the raw row means, and the fit uses L-BFGS even when `method=:em` (EM needs
complete data). A `missing` cell marked observed is an `ArgumentError`. Every
trait needs at least one observed response.

On that EM route, a fit that ends unconverged or with a unique variance at zero is also
started from 5 random points with fixed seeds. A restart replaces the fit only when a numerically
stable recomputation of its log-likelihood agrees with it and is higher than for the fit. A start
that fails is skipped, and one whose L-BFGS polish fails is judged at its EM point. Such a
fit can still be a local optimum, and the log-likelihood of the first start is not rechecked.

`method=:em` (default) uses EM only for the intercept-only `K < p` case;
explicit designs use L-BFGS, as does `method=:lbfgs`. By default this is
ML profiling, not REML. Rank-deficient or nonfinite designs are rejected.

With `fixed_residual_sd=c > 0`, the covariance is
`Λ*Λ' + Diagonal(ψ² .+ c^2)`, where each unique variance `ψ²` is estimated
on its log scale. The fixed residual is not estimated or counted as a free
parameter. This case always uses L-BFGS, including when `method=:em` is
requested. `fit.ψ²` retains unique variances; `fit.φ²` remains the total
diagonal variance. The default `c=0` retains the original model and EM route.
There is no automatic suppression or data-derived floor: pass the fixed scale
explicitly when matching a reference model. A fixed scale must be finite and
nonnegative, and its square must be representable.

`aghq=1` retains the exact Gaussian/Laplace fit without a warning. Larger node
counts and `true`/`:auto` also retain that fit, with a warning: the fixed-residual
model includes unique effects and is outside Stage 1a's loadings-only domain.
The plain `c=0` heteroscedastic AGHQ adapter is still unimplemented and reports
that distinct reason. No requested quadrature changes the model, adds a ridge,
or runs an adaptation loop. `fit.integration` records requested/actual method,
node counts and reason; `fit.converged` does not depend on it.
By default `aghq=false` keeps `integration=nothing`. Invalid integration controls
are rejected before optimization. The formula `pervar=true` route forwards these
options; this does not establish R bridge or interval parity.

When a unique variance `ψ²` ends at zero (below 1e-6 of the variance of its trait),
the estimates are kept, a warning names the trait, and `converged` is `false`. A
trait that the latent variables explain completely (a Heywood case) does this, and
so does a trait with the same value at every site. This is common in small data sets, and more
so with a latent variable too many: in simulated data without such a trait (6 to 10
traits, 60 or 100 sites, 40 data sets for each of four designs) it happened in 2 to 16 of 40
fits with the true `K` and in 22 to 31 of 40 with one more. [`select_lv`](@ref) still compares
the log-likelihoods of fits that end this way, except for a trait with the same value at every
site.

`weights` follows gllvmTMB's likelihood-multiplier rule (TMB `weights_i`: the
conditional observation log-density is multiplied by the weight; the priors on
the latent factors and the unique effects are not). Shapes match
[`fit_gllvm`](@ref): `nothing`, a non-negative scalar, a length-`n` vector (one
weight per unit), or a `p×n` matrix. `nothing` and weights that are all exactly
1 take the unweighted path above, so the returned fit is the same. Any other
weight needs `fixed_residual_sd > 0`, because that is the SD of the observation
density being multiplied; `fixed_residual_sd = 0` has no separate observation
noise and raises `ArgumentError`. The fit is then L-BFGS on the exact integral
of that weighted density. `fit.loglik` is the weighted marginal. R reports the
same number as the negative of the optimised objective (`logLik()` is undefined
for non-unit weights, and so are `loglikelihood`, `aic` and `bic` here). A zero weight drops that cell. Missing responses and a
partial `mask` are not combined
with non-unit weights.

Warm start: PPCA closed form (Tipping & Bishop 1999) for `Λ` and per-species
residual variances initialised from the per-trait sample variances of `Y`.

The shared-σ `fit_gaussian_gllvm` is untouched; this is a parallel variant.

With `reml = true` (experimental) the variances are estimated by restricted maximum likelihood,
and the result is a [`GaussianREMLModelFit`](@ref). `algorithm` is then `:ai_reml` (the default) or `:lbfgs`.
Missing responses are allowed there. `method`, `em_tol`, `g_tol`,
`aghq` and `weights` are not available there.
"""
function fit_gaussian_pervar_gllvm(Y::AbstractMatrix;
                                   K::Integer,
                                   X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                                   mask = nothing,
                                   fixed_residual_sd::Real = 0.0,
                                   aghq = false,
                                   aghq_control = (;),
                                   method::Symbol = :em,
                                   g_tol::Real = 1e-5,
                                   em_tol::Real = 1e-8,
                                   iterations::Integer = 1000,
                                   weights = nothing,
                                   reml::Bool = false,
                                   algorithm::Union{Nothing, Symbol} = nothing)
    search = _reml_controls("fit_gaussian_pervar_gllvm", reml, algorithm, (;
        method = (method, :em), em_tol = (em_tol, 1e-8), g_tol = (g_tol, 1e-5),
        aghq = (aghq, false), aghq_control = (aghq_control, (;)), weights = (weights, nothing)))
    p, n = size(Y)
    K >= 1 || throw(ArgumentError(
        "fit_gaussian_pervar_gllvm: K must be at least 1 (got K = $K); this fitter has " *
        "no model without a latent variable."))
    _ledermann_pervar_k_admissible(p, K) || throw(ArgumentError(
        "fit_gaussian_pervar_gllvm: per-species residual variances require the " *
        "Ledermann bound (p - K)^2 >= p + K for identifiable Λ and ψ; got p=$p, " *
        "K=$K. The shared-σ fitter fit_gaussian_gllvm uses a different condition."))
    n >= 2 || throw(ArgumentError(
        "fit_gaussian_pervar_gllvm: per-species variances need at least 2 sites " *
        "(got n_sites = $n): one response per species leaves nothing to estimate a variance from."))
    method in (:em, :lbfgs) || throw(ArgumentError("method must be :em or :lbfgs"))
    c = Float64(fixed_residual_sd)
    c² = c^2
    isfinite(c) && c >= 0 && isfinite(c²) && (c == 0 || c² > 0) ||
        throw(ArgumentError("fixed_residual_sd must be finite and nonnegative with a representable square"))
    reml && return _fit_pervar_reml(Y; K = K, X = X, mask = mask, c = c,
        algorithm = search, iterations = iterations)
    request = _aghq_request(aghq)
    integration_controls = _aghq_controls(aghq_control)
    # nothing and exact ones stay on the path below, so the fit is unchanged.
    W = _pervar_nonunit_weights(weights, p, n)
    if W !== nothing
        return _fit_gaussian_pervar_weighted(Y, W; K = K, X = X, mask = mask,
            c = c, c² = c², request = request,
            integration_controls = integration_controls,
            g_tol = g_tol, iterations = iterations)
    end

    # #1107: derive a mask from `missing` before the Float64 copy. An all-true
    # mask (or none) stays on the complete-data path below.
    msk = _derive_obs_mask(mask, Y; caller = "fit_gaussian_pervar_gllvm")
    # Observed NaN/Inf is refused by cell. `missing` stays the mask route (#1107, #1147).
    _check_response_support(:finite, Y, msk; caller = "fit_gaussian_pervar_gllvm")
    _warn_constant_traits!(:pervar_constant_trait, Y, msk, nothing; caller = "fit_gaussian_pervar_gllvm",
        consequence = "They show nothing about how the traits vary together." * (c > 0 ? "" :
            " When the value is 0, or each trait has an intercept (the default), their own residual variance " *
            "can go to zero, where the log-likelihood has no upper limit. Do not use loglik, aic or bic of " *
            "such a fit even when converged = true; the estimates for the other traits can be wrong too."))
    if msk !== nothing && any(iszero, msk)
        return _fit_gaussian_pervar_masked(Y, msk; K = K, X = X, c = c, c² = c²,
            request = request, integration_controls = integration_controls,
            g_tol = g_tol, iterations = iterations)
    end

    Yf = Matrix{Float64}(Y)
    all(isfinite, Yf) || throw(ArgumentError("Y must contain only finite responses"))
    Xf = if X === nothing
        nothing
    else
        size(X, 1) == p && size(X, 2) == n ||
            throw(DimensionMismatch("X must have shape (p=$p, n=$n, q)"))
        all(isfinite, X) || throw(ArgumentError("X must contain only finite values"))
        design = Array{Float64,3}(X)
        A = reshape(design, p*n, size(design, 3))
        rank(A) == size(A, 2) || throw(ArgumentError("X must have full column rank"))
        design
    end

    # OLS residuals provide a mean-shift-equivariant covariance warm start.
    # GLS coefficients for a requested design are recomputed inside nll.
    μ0 = vec(sum(Yf, dims = 2)) ./ n           # length p
    Yc = if Xf === nothing
        Yf .- reshape(μ0, p, 1)
    elseif size(Xf, 3) == 0
        copy(Yf)
    else
        A = reshape(Xf, p*n, size(Xf, 3))
        Yf .- reshape(A * (A \ vec(Yf)), p, n)
    end

    # ----- Warm starts.
    # Λ via PPCA on the centred data (requires K < p); otherwise fall back to
    # the default lower-triangular init.
    Λ0 = if K < p
        Λp, _ = ppca_init(Yc, K)
        Λp
    else
        unpack_lambda(init_theta_rr(p, K), p, K)
    end
    θ_Λ0 = pack_lambda(Λ0)
    rrlen = rr_theta_len(p, K)

    # Per-species variance init: per-species sample variance of the centred data,
    # floored away from zero. Use a fraction so it does not absorb the loadings.
    col_var = vec(sum(abs2, Yc, dims = 2)) ./ max(n - 1, 1)   # length p
    φ²_0 = max.(0.5 .* col_var .- c², 1e-3)
    logφ²_0 = log.(φ²_0)

    params0 = vcat(θ_Λ0, logφ²_0)

    # Fast path: closed-form EM for factor analysis (Rubin & Thayer 1982, `em_fa`)
    # on the IDENTICAL Λ Λ' + diag(φ²) model. No inner AD — reaches the same ML
    # optimum 1–2 orders of magnitude faster than the L-BFGS + ForwardDiff path.
    # Requires the FA regime K < p and no fixed effects; otherwise fall through to
    # L-BFGS. The per-species intercept is the profiled row means (β = μ0), so
    # EM runs on the centred residual `Yc`.
    em_polish = nothing
    if method === :em && K < p && X === nothing && c == 0
        Λ_em, φ²_em, ll_em, nit_em, conv_em =
            em_fa(Yc, K; λ_init = Λ0, ψ_init = φ²_0, tol = em_tol,
                  max_iter = max(Int(iterations), 2000))
        fit = GaussianPerVarFit(
            collect(Float64, μ0),
            Matrix{Float64}(Λ_em),
            collect(Float64, φ²_em),
            Float64(ll_em),
            conv_em,
            nit_em,
            collect(Float64, φ²_em),
            0.0,
            nothing,
            false,
            nothing,
            n,
        )
        restart = f -> _pervar_restart(f, Yc, K; em_tol = em_tol, g_tol = g_tol,
                                       iterations = iterations)
        conv_em && return _pervar_finish(restart(fit), request, integration_controls, Yf, Xf, nothing)
        # EM converges only linearly as a unique variance tends to 0 (a Heywood
        # case), so it can exhaust its budget short of the optimum (#736). Polish
        # from the EM point with L-BFGS on the log-variance scale, where the
        # gradient vanishes at the ψ² → 0 boundary; keep the EM fit if the polish
        # cannot start or does not improve it.
        em_polish = (fit = fit, iterations = nit_em, ll = Float64(ll_em), restart = restart)
        Q = qr(Matrix{Float64}(Λ_em)')
        params0 = vcat(pack_lambda(Matrix{Float64}(Q.R') ),
                       log.(max.(collect(Float64, φ²_em), eps())))
    end

    # Exact ML GLS, using the same direct covariance factorization as the
    # likelihood. Do not subtract nearly equal Woodbury terms near a boundary.
    function profile_coefficients(Λ, φ²)
        q = size(Xf, 3)
        T = promote_type(eltype(Λ), eltype(φ²))
        q == 0 && return T[]
        C = cholesky(Symmetric(Λ * Λ' + Diagonal(φ²)))
        A = zeros(T, q, q)
        b = zeros(T, q)
        for site in 1:n
            Xi = @view Xf[:, site, :]
            A .+= Xi' * (C \ Xi)
            b .+= Xi' * (C \ view(Yf, :, site))
        end
        return cholesky(Symmetric(A)) \ b
    end
    rejected_covariances = Ref(0)
    function nll(params)
        θ_Λ   = @view params[1:rrlen]
        logφ² = @view params[(rrlen + 1):(rrlen + p)]
        Λ     = unpack_lambda(θ_Λ, p, K)
        ψ²    = exp.(logφ²)
        all(v -> isfinite(v) && v > 0, ψ²) || return oftype(first(params), Inf)
        φ²    = ψ² .+ c²
        all(isfinite, φ²) || return oftype(first(params), Inf)
        try
            if Xf === nothing
                return -gaussian_pervar_marginal_loglik(Yc, Λ, φ²)
            end
            β = profile_coefficients(Λ, φ²)
            return -gaussian_pervar_marginal_loglik(Yf, Λ, φ²; X = Xf, β = β)
        catch err
            err isa PosDefException || rethrow()
            rejected_covariances[] += 1
            return oftype(first(params), Inf)
        end
    end

    if em_polish !== nothing && !isfinite(nll(params0))
        return _pervar_finish(em_polish.fit, request, integration_controls, Yf, Xf, nothing)
    end
    opts = Optim.Options(g_tol = g_tol, iterations = Int(iterations),
                         show_trace = false)
    res = Optim.optimize(nll, params0, Optim.LBFGS(), opts; autodiff = :forward)

    params_hat = Optim.minimizer(res)
    θ_Λ_hat   = params_hat[1:rrlen]
    logφ²_hat = params_hat[(rrlen + 1):(rrlen + p)]
    Λ_hat     = unpack_lambda(θ_Λ_hat, p, K)
    ψ²_hat    = exp.(logφ²_hat)
    φ²_hat    = ψ²_hat .+ c²

    β_hat = Xf === nothing ? μ0 : profile_coefficients(Λ_hat, φ²_hat)

    _, conv, iters = _fit_verdict(res)
    ll = -nll(params_hat)  # report the likelihood at the returned coordinates
    if em_polish !== nothing
        iters += em_polish.iterations
        if !(ll >= em_polish.ll)   # the polish must not lose ground (also catches NaN)
            return _pervar_finish(em_polish.restart(em_polish.fit), request,
                                  integration_controls, Yf, Xf, nothing)
        end
    end
    conv = conv && isfinite(ll)
    if rejected_covariances[] > 0
        @warn "Rejected numerically unfactorizable covariance evaluations; no ridge was added" count=rejected_covariances[]
    end

    fit = GaussianPerVarFit(
        collect(Float64, β_hat),
        Matrix{Float64}(Λ_hat),
        collect(Float64, φ²_hat),
        Float64(ll),
        conv,
        iters,
        collect(Float64, ψ²_hat),
        c,
        nothing,
        X !== nothing,
        _pervar_store_X(X),
        n,
    )
    em_polish === nothing || (fit = em_polish.restart(fit))
    return _pervar_finish(fit, request, integration_controls, Yf, Xf, nothing)
end

# Coefficients and convergence verdict at the point where the masked search ended.
# Which point that is depends on rounding, so the two end states handled here are kept
# apart from the search and tested on their own (test/test_fix_1107.jl).
function _pervar_masked_endpoint(Λ, ψ², c², Yf, design, msk, obs_by_site, conv, rescued)
    φ² = ψ² .+ c²
    β = try
        _pervar_profile_beta(Λ, φ², Yf, design, obs_by_site)
    catch err
        err isa PosDefException || rethrow()
        ncell = [count(@view msk[t, :]) for t in axes(msk, 1)]
        throw(ArgumentError(
            "fit_gaussian_pervar_gllvm: the search ended at a covariance that cannot be " *
            "factorised. Trait $(argmin(ncell)) is observed at only $(minimum(ncell)) site(s); " *
            "drop such a trait, use a smaller K, or pass `fixed_residual_sd`"))
    end
    # A rescued search has been where a unique variance underflows. If it ended with one that is
    # zero to working precision, it is at a boundary, not at a maximum it can vouch for. With a
    # fixed residual ψ² = 0 is an ordinary value.
    if rescued && c² == 0 && any(ψ² .< 1e-8 .* (vec(sum(abs2, Λ; dims = 2)) .+ ψ²))
        conv = false
        @warn "fit_gaussian_pervar_gllvm: a unique variance ψ² ran to zero (smallest ψ² = $(minimum(ψ²))). A trait seen at very few sites may leave no residual for its variance to describe. The fit is reported as not converged."
    end
    return β, conv
end

# Incomplete responses: L-BFGS on the observed-subvector marginal. EM (`em_fa`)
# needs a complete scatter, so `method=:em` uses this path too. Placeholders in
# `Yf` sit only where `msk` is false and are never read.
function _fit_gaussian_pervar_masked(Y, msk; K, X, c, c², request,
        integration_controls, g_tol, iterations)
    p, n = size(Y)
    for t in 1:p
        any(@view msk[t, :]) || throw(ArgumentError(
            "fit_gaussian_pervar_gllvm: trait $t has no observed responses"))
    end
    Yf = zeros(Float64, p, n)
    @inbounds for s in 1:n, t in 1:p
        msk[t, s] || continue
        y = Y[t, s]
        ismissing(y) && throw(ArgumentError(
            "fit_gaussian_pervar_gllvm: mask marks ($t, $s) observed where Y is missing"))
        y isa Real && isfinite(y) || throw(ArgumentError(
            "fit_gaussian_pervar_gllvm: observed response ($t, $s) must be finite"))
        Yf[t, s] = Float64(y)
    end
    Xf = if X === nothing
        nothing
    else
        size(X, 1) == p && size(X, 2) == n ||
            throw(DimensionMismatch("X must have shape (p=$p, n=$n, q)"))
        all(isfinite, X) || throw(ArgumentError("X must contain only finite values"))
        design = Array{Float64,3}(X)
        A = reshape(design, p * n, size(design, 3))
        rank(A) == size(A, 2) || throw(ArgumentError("X must have full column rank"))
        design
    end
    # Warm-start means: observed row means. The fit itself profiles them by GLS.
    β0 = Vector{Float64}(undef, p)
    Yfilled = copy(Yf)
    @inbounds for t in 1:p
        cols = findall(@view msk[t, :])
        β0[t] = sum(@view Yf[t, cols]) / length(cols)
        for s in 1:n
            msk[t, s] || (Yfilled[t, s] = β0[t])
        end
    end
    design = Xf === nothing ? _trait_intercept_design(p, n) : Xf
    Yc = if Xf === nothing
        Yfilled .- reshape(β0, p, 1)
    elseif size(Xf, 3) == 0
        copy(Yfilled)
    else
        A = reshape(Xf, p * n, size(Xf, 3))
        Yfilled .- reshape(A * (A \ vec(Yfilled)), p, n)
    end
    Λ0, _ = ppca_init(Yc, K)
    col_var = Vector{Float64}(undef, p)
    @inbounds for t in 1:p
        cols = findall(@view msk[t, :])
        col_var[t] = sum(abs2, Yc[t, s] for s in cols) / max(length(cols) - 1, 1)
    end
    φ²_0 = max.(0.5 .* col_var .- c², 1e-3)
    rrlen = rr_theta_len(p, K)
    params0 = vcat(pack_lambda(Λ0), log.(φ²_0))
    obs_by_site = [findall(@view msk[:, s]) for s in 1:n]
    rejected_covariances = Ref(0)
    function nll(params)
        θ_Λ = @view params[1:rrlen]
        logφ² = @view params[(rrlen + 1):(rrlen + p)]
        Λ = unpack_lambda(θ_Λ, p, K)
        ψ² = exp.(logφ²)
        all(v -> isfinite(v) && v > 0, ψ²) || return oftype(first(params), Inf)
        φ² = ψ² .+ c²
        all(isfinite, φ²) || return oftype(first(params), Inf)
        try
            β = _pervar_profile_beta(Λ, φ², Yf, design, obs_by_site)
            return -_pervar_observed_loglik_sites(Yf, Λ, φ², design, β, obs_by_site)
        catch err
            err isa PosDefException || rethrow()
            rejected_covariances[] += 1
            return oftype(first(params), Inf)
        end
    end
    opts = Optim.Options(g_tol = g_tol, iterations = Int(iterations), show_trace = false)
    # Optim's default Hager-Zhang line search asserts that every trial value is finite,
    # and `nll` is `Inf` where a unique variance has underflowed to zero or the covariance
    # does not factor, so a trait with one to three observed cells ended the fit in a raw
    # `AssertionError`. Fits that run keep their numbers: the plain search goes first, and
    # only after that error is it run again with a finite barrier, which the line search
    # can back off from. `_fit_verdict` knows the sentinel, and the reported
    # log-likelihood below still comes from `nll` itself.
    nll_barrier(params) = (v = nll(params); isfinite(v) ? v : oftype(v, _NLL_SENTINEL))
    rescued = false
    res = try
        Optim.optimize(nll, params0, Optim.LBFGS(), opts; autodiff = :forward)
    catch err
        err isa AssertionError || rethrow()
        rescued = true
        Optim.optimize(nll_barrier, params0, Optim.LBFGS(), opts; autodiff = :forward)
    end
    params_hat = Optim.minimizer(res)
    θ_Λ_hat = params_hat[1:rrlen]
    logφ²_hat = params_hat[(rrlen + 1):(rrlen + p)]
    Λ_hat = unpack_lambda(θ_Λ_hat, p, K)
    ψ²_hat = exp.(logφ²_hat)
    φ²_hat = ψ²_hat .+ c²
    _, conv, iters = _fit_verdict(res)
    ll = -nll(params_hat)
    β_hat, conv = _pervar_masked_endpoint(Λ_hat, ψ²_hat, c², Yf, design, msk,
                                          obs_by_site, conv && isfinite(ll), rescued)
    if rejected_covariances[] > 0
        @warn "Rejected numerically unfactorizable covariance evaluations; no ridge was added" count=rejected_covariances[]
    end
    fit = GaussianPerVarFit(
        collect(Float64, β_hat),
        Matrix{Float64}(Λ_hat),
        collect(Float64, φ²_hat),
        Float64(ll),
        conv,
        iters,
        collect(Float64, ψ²_hat),
        c,
        nothing,
        X !== nothing,
        _pervar_store_X(X),
        size(Y, 2),
    )
    return _pervar_finish(fit, request, integration_controls, Yf, Xf, msk)
end

# Exact ones (scalar, per-unit vector, or a matrix that broadcasts to ones) stay
# on the unweighted path. Anything else is a p×n matrix, or an error.
_pervar_weight_is_one(w) = w isa Real && !(w isa Bool) && isfinite(w) && Float64(w) == 1.0

function _pervar_weights_all_one(weights, p, n)
    weights isa Bool && return false
    if weights isa Real
        return _pervar_weight_is_one(weights)
    elseif weights isa AbstractVector
        return length(weights) == n && all(_pervar_weight_is_one, weights)
    elseif weights isa AbstractMatrix
        r, c = size(weights)
        ok = (r == p && c == n) || (r == 1 && c == n) || (r == p && c == 1) ||
             (r == 1 && c == 1)
        return ok && all(_pervar_weight_is_one, weights)
    else
        return false
    end
end

function _pervar_nonunit_weights(weights, p, n)
    weights === nothing && return nothing
    weights isa Bool && throw(ArgumentError(
        "fit_gaussian_pervar_gllvm: weights must be numeric; got Bool."))
    _pervar_weights_all_one(weights, p, n) && return nothing
    return _normalize_weights(weights, p, n; caller = "fit_gaussian_pervar_gllvm")
end

# One site of the weighted Gaussian marginal. The observation density is
# Normal(η, c²), multiplied by the weight; the N(0, ψ²) unique effect and the
# N(0, I) factor are not. `nrm` does not depend on the residual, `τ` is the
# marginal precision after the unique effect is integrated, and `F` factors
# I + Λ' diag(τ) Λ.
function _pervar_weighted_site(Λ, ψ², wcol, c²)
    p, K = size(Λ)
    T = promote_type(eltype(Λ), eltype(ψ²), eltype(wcol), typeof(c²))
    τ = Vector{T}(undef, p)
    nrm = zero(T)
    log2π = log(convert(T, 2π))
    @inbounds for t in 1:p
        w = convert(T, wcol[t])
        if w == 0
            τ[t] = zero(T)
            continue
        end
        v = c² + w * ψ²[t]
        τ[t] = w / v
        nrm -= convert(T, 0.5) * (w * log2π + (w - 1) * log(c²) + log(v))
    end
    H = Matrix{T}(I, K, K)
    @inbounds for t in 1:p
        τt = τ[t]
        iszero(τt) && continue
        for a in 1:K
            λa = Λ[t, a]
            for b in 1:K
                H[a, b] += τt * λa * Λ[t, b]
            end
        end
    end
    return τ, nrm, cholesky(Symmetric(H))
end

function _pervar_apply_precision(Λ, τ, F, r)
    tr = τ .* r
    return tr .- τ .* (Λ * (F \ (Λ' * tr)))
end

function _pervar_weighted_quad(Λ, τ, F, e)
    te = τ .* e
    z = Λ' * te
    return dot(e, te) - dot(z, F \ z)
end

function _pervar_weighted_marginal_loglik(Y, Λ, ψ², W, c², X, β)
    p, n = size(Y)
    q = size(X, 3)
    T = promote_type(eltype(Λ), eltype(ψ²), eltype(Y), eltype(β))
    acc = zero(T)
    for s in 1:n
        τ, nrm, F = _pervar_weighted_site(Λ, ψ², view(W, :, s), c²)
        e = Vector{T}(undef, p)
        @inbounds for t in 1:p
            μ = zero(T)
            for j in 1:q
                μ += X[t, s, j] * β[j]
            end
            e[t] = Y[t, s] - μ
        end
        acc += nrm - convert(T, 0.5) * logdet(F) - convert(T, 0.5) *
               _pervar_weighted_quad(Λ, τ, F, e)
    end
    return acc
end

function _pervar_weighted_profile_beta(Λ, ψ², Y, W, c², X)
    q = size(X, 3)
    T = promote_type(eltype(Λ), eltype(ψ²))
    q == 0 && return T[]
    p, n = size(Y)
    A = zeros(T, q, q)
    b = zeros(T, q)
    for s in 1:n
        τ, _, F = _pervar_weighted_site(Λ, ψ², view(W, :, s), c²)
        Xi = X[:, s, :]
        PXi = Matrix{T}(undef, p, q)
        for j in 1:q
            PXi[:, j] = _pervar_apply_precision(Λ, τ, F, view(Xi, :, j))
        end
        A += Xi' * PXi
        b += Xi' * _pervar_apply_precision(Λ, τ, F, Y[:, s])
    end
    return cholesky(Symmetric(A)) \ b
end

# Non-unit observation weights. `W` is p×n, finite and non-negative, and not
# all ones. The marginal is the exact integral of weight × Normal(y; η, c²)
# against the unit factor prior and the N(0, ψ²) unique-effect prior.
function _fit_gaussian_pervar_weighted(Y, W; K, X, mask, c, c², request,
        integration_controls, g_tol, iterations)
    c > 0 || throw(ArgumentError(
        "fit_gaussian_pervar_gllvm: observation weights need fixed_residual_sd > 0. " *
        "The weight multiplies the Gaussian observation density at that SD, and the " *
        "priors on the latent factors and the unique effects are not weighted. " *
        "fixed_residual_sd = 0 has no separate observation density."))
    p, n = size(Y)
    size(W) == (p, n) || throw(DimensionMismatch(
        "fit_gaussian_pervar_gllvm: weights size $(size(W)) must equal size(Y) $((p, n))"))
    if mask !== nothing
        msk = _derive_obs_mask(mask, Y; caller = "fit_gaussian_pervar_gllvm")
        if msk !== nothing && any(iszero, msk)
            throw(ArgumentError(
                "fit_gaussian_pervar_gllvm: non-unit weights are not combined with a " *
                "partial observation mask"))
        end
    elseif Missing <: eltype(Y) && any(ismissing, Y)
        throw(ArgumentError(
            "fit_gaussian_pervar_gllvm: non-unit weights with missing responses are not supported"))
    end
    Yf = Matrix{Float64}(Y)
    all(isfinite, Yf) || throw(ArgumentError("Y must contain only finite responses"))
    for t in 1:p
        sum(@view W[t, :]) > 0 || throw(ArgumentError(
            "fit_gaussian_pervar_gllvm: trait $t has no positive weight"))
    end
    # Same warning as the unweighted fit (#1568); `c > 0` here, so only its first sentence applies.
    _warn_constant_traits!(:pervar_constant_trait, Yf, W .> 0, nothing;
        caller = "fit_gaussian_pervar_gllvm",
        consequence = "They show nothing about how the traits vary together.")
    Xf = if X === nothing
        _trait_intercept_design(p, n)
    else
        size(X, 1) == p && size(X, 2) == n ||
            throw(DimensionMismatch("X must have shape (p=$p, n=$n, q)"))
        all(isfinite, X) || throw(ArgumentError("X must contain only finite values"))
        design = Array{Float64,3}(X)
        A = reshape(design, p * n, size(design, 3))
        rank(A) == size(A, 2) || throw(ArgumentError("X must have full column rank"))
        design
    end
    β0 = Vector{Float64}(undef, p)
    @inbounds for t in 1:p
        sw = sum(@view W[t, :])
        β0[t] = sum(W[t, s] * Yf[t, s] for s in 1:n) / sw
    end
    Yc = if X === nothing
        Yf .- reshape(β0, p, 1)
    elseif size(Xf, 3) == 0
        copy(Yf)
    else
        A = reshape(Xf, p * n, size(Xf, 3))
        Yf .- reshape(A * (A \ vec(Yf)), p, n)
    end
    Λ0 = if K < p
        Λp, _ = ppca_init(Yc, K)
        Λp
    else
        unpack_lambda(init_theta_rr(p, K), p, K)
    end
    rrlen = rr_theta_len(p, K)
    col_var = Vector{Float64}(undef, p)
    @inbounds for t in 1:p
        sw = sum(@view W[t, :])
        col_var[t] = sum(W[t, s] * Yc[t, s]^2 for s in 1:n) / max(sw - 1, 1)
    end
    ψ0 = max.(0.5 .* col_var .- c², 1e-3)
    params0 = vcat(pack_lambda(Λ0), log.(ψ0))
    rejected_covariances = Ref(0)
    function nll(params)
        θ_Λ = @view params[1:rrlen]
        logψ² = @view params[(rrlen + 1):(rrlen + p)]
        Λ = unpack_lambda(θ_Λ, p, K)
        ψ² = exp.(logψ²)
        all(v -> isfinite(v) && v > 0, ψ²) || return oftype(first(params), Inf)
        try
            β = _pervar_weighted_profile_beta(Λ, ψ², Yf, W, c², Xf)
            return -_pervar_weighted_marginal_loglik(Yf, Λ, ψ², W, c², Xf, β)
        catch err
            err isa PosDefException || rethrow()
            rejected_covariances[] += 1
            return oftype(first(params), Inf)
        end
    end
    opts = Optim.Options(g_tol = g_tol, iterations = Int(iterations), show_trace = false)
    res = Optim.optimize(nll, params0, Optim.LBFGS(), opts; autodiff = :forward)
    params_hat = Optim.minimizer(res)
    Λ_hat = unpack_lambda(params_hat[1:rrlen], p, K)
    ψ²_hat = exp.(params_hat[(rrlen + 1):(rrlen + p)])
    β_hat = _pervar_weighted_profile_beta(Λ_hat, ψ²_hat, Yf, W, c², Xf)
    _, conv, iters = _fit_verdict(res)
    ll = -nll(params_hat)
    conv = conv && isfinite(ll)
    if rejected_covariances[] > 0
        @warn "Rejected numerically unfactorizable covariance evaluations; no ridge was added" count=rejected_covariances[]
    end
    fit = GaussianPerVarFit(
        collect(Float64, β_hat),
        Matrix{Float64}(Λ_hat),
        collect(Float64, ψ²_hat .+ c²),
        Float64(ll),
        conv,
        iters,
        collect(Float64, ψ²_hat),
        c,
        nothing,
        X !== nothing,
        _pervar_store_X(X),
        size(Y, 2),
        Matrix{Float64}(W),
    )
    return _pervar_finish(fit, request, integration_controls, Yf, Xf, W .> 0)
end

# Observed-information standard errors of a weighted per-variance Gaussian fit.
# The parameter is (β, packed Λ, log ψ²). `se_log_sd` is the delta-method SE of
# log(sd) = log(ψ²) / 2, which is gllvmTMB's `theta_diag_B`. Returns `nothing`
# when the Hessian is not positive definite.
function _gaussian_pervar_weighted_se(Y::AbstractMatrix, fit::GaussianPerVarFit,
        W::AbstractMatrix; X::Union{Nothing,AbstractArray{<:Real,3}} = nothing)
    p, n = size(Y)
    K = size(fit.Λ, 2)
    size(W) == (p, n) || throw(DimensionMismatch(
        "weights size $(size(W)) must equal size(Y) $((p, n))"))
    c² = fit.fixed_residual_sd^2
    Xf = X === nothing ? _trait_intercept_design(p, n) : Array{Float64,3}(X)
    q = size(Xf, 3)
    rrlen = rr_theta_len(p, K)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(fit.ψ²))
    Yf = Matrix{Float64}(Y)
    function nll(params)
        β = params[1:q]
        Λ = unpack_lambda(params[(q + 1):(q + rrlen)], p, K)
        ψ² = exp.(params[(q + rrlen + 1):(q + rrlen + p)])
        return -_pervar_weighted_marginal_loglik(Yf, Λ, ψ², W, c², Xf, β)
    end
    H = ForwardDiff.hessian(nll, θ)
    F = try
        cholesky(Symmetric(H))
    catch err
        err isa PosDefException && return nothing
        rethrow()
    end
    se = sqrt.(diag(F \ Matrix{Float64}(I, length(θ), length(θ))))
    se_log_psi2 = se[(q + rrlen + 1):(q + rrlen + p)]
    return (se_beta = se[1:q], se_lambda = se[(q + 1):(q + rrlen)],
            se_log_sd = se_log_psi2 ./ 2)
end
