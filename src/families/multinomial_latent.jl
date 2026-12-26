# Unordered categorical response with one shared latent factor (d = 1, Laplace).
#
# Twin: gllvmTMB `family = multinomial()` with
# `latent(0 + trait | unit, d = 1, unique = FALSE)`.
# Identity of the softmax stays docs/dev-log/decisions/2026-08-18-multinomial-identity.md:
# η₁ ≡ 0, and each non-baseline category carries its own contrast. This slice
# adds the K−1 contrast loadings that note deferred. One latent draw is shared
# by every observation with the same `site` id (the twin's unit). There is no
# residual dispersion on the contrasts (twin maps that diagonal off).
#
# EXPERIMENTAL. `fit_multinomial_gllvm` and `fit_gllvm(..., family=Multinomial())`
# still refuse `K` / `num_lv`. This is a separate fitter.

"""
    MultinomialLatentFit

EXPERIMENTAL result of [`fit_multinomial_gllvm_latent`](@ref).

`β` is the length-`(K−1)` vector of baseline-category intercepts (category 1
pinned at `η₁ ≡ 0`). `λ` is the length-`(K−1)` vector of loadings on one
standard-normal site factor, oriented so the first nonzero entry is ≥ 0
(a global sign flip of `λ` does not change the Laplace likelihood).
`marginal` is `:Laplace`. `theta_packed` is `[β; λ]`.
`coef(fit)` returns a copy of the fixed intercepts. `dof(fit)` counts both
intercepts and loadings. `nobs(fit)` and `bic(fit)` count categorical draws,
including repeats within sites. `GLLVModels.isconverged(fit)` reads `converged`.
"""
struct MultinomialLatentFit
    β::Vector{Float64}
    λ::Vector{Float64}
    n_categories::Int
    n_sites::Int
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    theta_packed::Vector{Float64}
    marginal::Symbol
    n_obs::Union{Nothing, Int}
end

# Older positional constructors have no record of the number of draws.
MultinomialLatentFit(β, λ, nc, ns, link, ll, conv, it, θ, marginal) =
    MultinomialLatentFit(β, λ, nc, ns, link, ll, conv, it, θ, marginal, nothing)

StatsAPI.coef(f::MultinomialLatentFit) = copy(f.β)
StatsAPI.dof(f::MultinomialLatentFit) = length(f.β) + length(f.λ)
isconverged(f::MultinomialLatentFit) = f.converged

function StatsAPI.loglikelihood(f::MultinomialLatentFit)
    _warn_ic_not_converged!(f)
    return f.loglik
end

function StatsAPI.nobs(f::MultinomialLatentFit)
    isnothing(f.n_obs) && throw(ArgumentError(
        "MultinomialLatentFit: observation count unavailable, use bic(fit, n)"))
    return f.n_obs
end

StatsAPI.aic(f::MultinomialLatentFit) = 2 * dof(f) - 2 * loglikelihood(f)
StatsAPI.bic(f::MultinomialLatentFit) = bic(f, nobs(f))
function StatsAPI.bic(f::MultinomialLatentFit, n::Integer)
    n > 0 || throw(ArgumentError("MultinomialLatentFit: n must be positive"))
    return dof(f) * log(n) - 2 * loglikelihood(f)
end

function Base.show(io::IO, f::MultinomialLatentFit)
    print(io, "MultinomialLatentFit(K=", f.n_categories,
          ", sites=", f.n_sites, ", d=1, ", f.marginal,
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

function _mn_latent_integer(x, name)
    x isa Real && isinteger(x) && typemin(Int) <= x <= typemax(Int) ||
        throw(ArgumentError("multinomial latent: $name must be a finite integer, got $x"))
    return Int(x)
end

function _mn_latent_response(y, n_categories)
    nc = isnothing(n_categories) ? nothing : _mn_latent_integer(n_categories, "n_categories")
    return _multinomial_int_y(y, nc)
end

function _mn_latent_groups(site::AbstractVector, n::Integer)
    length(site) == n || throw(DimensionMismatch(
        "multinomial latent: site length $(length(site)) ≠ number of observations $n"))
    order = Int[]
    groups = Dict{Int, Vector{Int}}()
    for (i, id) in enumerate(site)
        # Site IDs are labels, so zero and negative integers are valid.
        s = _mn_latent_integer(id, "site")
        g = get(groups, s, nothing)
        if g === nothing
            g = Int[]
            groups[s] = g
            push!(order, s)
        end
        push!(g, i)
    end
    return [groups[s] for s in order]
end

# Joint Laplace marginal for one site. Observations in `idxs` share one
# u ~ N(0, 1). g(u) = Σ log softmax(y | β + λ u) − ½u² is strictly concave
# (g'' ≤ −1), so Newton with step halving reaches the unique mode. The reported
# value is g(û) − ½log(−g''(û)), the same 1-D Laplace TMB uses (the Gaussian
# (2π)^{-1/2} and the √(2π) from the integral cancel).
function _mn_latent_group_loglik(y::AbstractVector{Int}, idxs, β::AbstractVector,
        λ::AbstractVector)
    nfree = length(β)
    K = nfree + 1
    T = promote_type(eltype(β), eltype(λ), Float64)
    λf1 = zero(T)
    u = zero(T)
    η = Vector{T}(undef, K)
    function eval_at(uu)
        gp = -uu
        curv = one(T)
        ll = -T(0.5) * uu * uu
        @inbounds for i in idxs
            η[1] = λf1
            for k in 1:nfree
                η[k + 1] = β[k] + λ[k] * uu
            end
            lse = _multinomial_logsumexp(η)
            m1 = λf1
            m2 = λf1
            for k in 2:K
                pk = exp(η[k] - lse)
                lk = λ[k - 1]
                m1 += pk * lk
                m2 += pk * lk * lk
            end
            # baseline probability mass still contributes to the mean of λ (λ₁ = 0)
            p1 = exp(η[1] - lse)
            m1 += p1 * λf1
            yi = y[i]
            gp += (yi == 1 ? λf1 : λ[yi - 1]) - m1
            curv += m2 - m1 * m1
            ll += η[yi] - lse
        end
        return ll, gp, curv
    end
    # Newton with step halving: the full step can overshoot when loadings are large.
    for _ in 1:100
        ll0, gp, curv = eval_at(u)
        step = gp / curv
        for _ in 1:40
            first(eval_at(u + step)) >= ll0 - 1e-10 && break
            step /= 2
        end
        u += step
        abs(step) < 1e-10 && break
    end
    ll, _, curv = eval_at(u)
    return ll - T(0.5) * log(curv)
end

"""
    multinomial_latent_marginal_loglik(y, site, β, λ; n_categories=nothing) -> Real

EXPERIMENTAL: Laplace marginal log-likelihood of one unordered categorical trait with a
single standard-normal factor shared inside each `site`. `β` and `λ` each
have length `K−1` (contrasts against category 1).
"""
function multinomial_latent_marginal_loglik(y::AbstractVector, site::AbstractVector,
        β::AbstractVector, λ::AbstractVector; n_categories = nothing)
    yi, K = _mn_latent_response(y, n_categories)
    nfree = K - 1
    length(β) == nfree || throw(DimensionMismatch(
        "multinomial latent: β length $(length(β)) ≠ K-1 = $nfree"))
    length(λ) == nfree || throw(DimensionMismatch(
        "multinomial latent: λ length $(length(λ)) ≠ K-1 = $nfree"))
    groups = _mn_latent_groups(site, length(yi))
    acc = zero(promote_type(eltype(β), eltype(λ), Float64))
    for idxs in groups
        acc += _mn_latent_group_loglik(yi, idxs, β, λ)
    end
    return acc
end

function _mn_latent_orient!(λ::AbstractVector)
    s = zero(eltype(λ))
    for v in λ
        if v != 0
            s = v
            break
        end
    end
    if s < 0
        λ .*= -1
    end
    return λ
end

"""
    fit_multinomial_gllvm_latent(y; site, n_categories=nothing, K=1, num_lv=nothing, d=nothing, …) -> MultinomialLatentFit

EXPERIMENTAL. Fit one unordered categorical response (twin `multinomial()`,
family id 16) with one latent factor, Laplace marginal.

`y` holds integer category codes in `{1, …, K}`, `K ≥ 3`. `site` is an integer
id per observation: observations that share a site share one `u ~ N(0, 1)`.
At least one site must have two or more observations; otherwise the loadings
cannot be estimated and the call throws an `ArgumentError`.
That is the twin formula

```
gllvmTMB(y ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
         family = multinomial(), unit = "unit")
```

with category 1 as the baseline (`η₁ ≡ 0`). Free parameters are the `K−1`
intercepts and the `K−1` contrast loadings. No covariate slopes and no
residual contrast variance in this slice. `K`, `num_lv` and the R alias `d`
specify latent rank and must be 1. Every category, including the baseline,
must occur in the training data. Site labels can be any signed integers.

The returned loadings are oriented so the first nonzero loading is ≥ 0.
[`fit_multinomial_gllvm`](@ref) is unchanged and still refuses a latent dimension.

```julia
y = [1, 2, 3, 2, 1, 3, 1, 2, 3, 1, 2, 3]
site = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
fit = fit_multinomial_gllvm_latent(y; site = site)
```
"""
function fit_multinomial_gllvm_latent(y::AbstractVector; site::AbstractVector,
        n_categories = nothing, K = 1, num_lv = nothing, d = nothing,
        link::Link = LogitLink(),
        g_tol::Real = 1e-8, iterations::Integer = 400)
    rank = _mn_latent_integer(K, "K")
    for (name, value) in (("num_lv", num_lv), ("d", d))
        isnothing(value) && continue
        requested = _mn_latent_integer(value, name)
        rank != 1 && requested != rank && throw(ArgumentError(
            "fit_multinomial_gllvm_latent: latent rank $rank and $name=$requested disagree"))
        rank = requested
    end
    rank == 1 || throw(ArgumentError(
        "fit_multinomial_gllvm_latent: this slice is one latent factor (got K=$rank)"))
    link isa LogitLink || throw(ArgumentError(
        "fit_multinomial_gllvm_latent: only LogitLink is supported (twin multinomial)"))
    yi, ncat = _mn_latent_response(y, n_categories)
    nfree = ncat - 1
    ncat <= length(yi) || throw(ArgumentError(
        "fit_multinomial_gllvm_latent: more categories than observations"))
    counts = zeros(Int, ncat)
    for v in yi
        counts[v] += 1
    end
    counts[1] > 0 || throw(ArgumentError(
        "fit_multinomial_gllvm_latent: baseline category 1 is unobserved"))
    for k in 2:ncat
        counts[k] > 0 || throw(ArgumentError(
            "fit_multinomial_gllvm_latent: non-baseline category $k is unobserved"))
    end
    groups = _mn_latent_groups(site, length(yi))
    any(g -> length(g) > 1, groups) || throw(ArgumentError(
        "fit_multinomial_gllvm_latent: every site has one observation, so the loadings " *
        "cannot be estimated; at least some sites need two or more"))
    β0 = _multinomial_β_init(yi, ncat)
    λ0 = fill(0.25, nfree)
    θ0 = vcat(β0, λ0)
    function negll(θ)
        β = @view θ[1:nfree]
        λ = @view θ[(nfree + 1):(2 * nfree)]
        v = try
            -multinomial_latent_marginal_loglik(yi, site, β, λ; n_categories = ncat)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    res = Optim.optimize(negll, θ0, ls, opts; autodiff = :forward)
    θ̂ = collect(Float64, Optim.minimizer(res))
    β̂ = θ̂[1:nfree]
    λ̂ = θ̂[(nfree + 1):end]
    _mn_latent_orient!(λ̂)
    θ̂ = vcat(β̂, λ̂)
    ll, conv, iters = _fit_verdict(Optim.minimum(res), Optim.converged(res),
                                   Optim.iterations(res))
    # Recompute the oriented likelihood. A sign flip does not change it;
    # a sentinel failure stays -Inf via `_fit_verdict`.
    if isfinite(ll)
        ll = Float64(multinomial_latent_marginal_loglik(yi, site, β̂, λ̂;
                                                        n_categories = ncat))
    end
    return MultinomialLatentFit(β̂, λ̂, ncat, length(groups), LogitLink(),
                                ll, conv, iters, θ̂, :Laplace, length(yi))
end
