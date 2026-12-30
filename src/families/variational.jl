# Gaussian-variational (VA / EVA-style) marginal for the non-Gaussian GLLVM.
#
# Companion to families/laplace.jl. Where Laplace plugs in the posterior mode and a
# Hessian curvature, VA fits a Gaussian posterior q(z_s) = N(m_s, diag(v_s)) per
# site against the evidence lower bound (ELBO) — a guaranteed lower bound on the
# true log-marginal, and gllvm's default estimator (more stable than Laplace on the
# dispersion/multimodal cells documented in ROADMAP).
#
# Under q the linear predictor is Gaussian: η_ts ~ N(μ_ts, σ²_ts) with
#   μ_ts = β_t + (Λ m_s)_t,   σ²_ts = Σ_k Λ_tk² v_sk.
# Per site,
#   ELBO_s = Σ_t E_q[log p(y_ts | η_ts)] − KL_s,
#   KL_s   = ½ Σ_k (v_sk + m_sk² − 1 − log v_sk).
# For the Poisson/log family the expectation is closed-form (η ~ N(μ,σ²) ⇒
# E_q[e^η] = e^{μ+σ²/2}):
#   E_q[log p] = Σ_t [ y_t μ_t − e^{μ_t+σ²_t/2} − log Γ(y_t+1) ].
#
# This file implements the Poisson VA marginal (increment 1). The variational
# params are profiled per site by coordinate ascent: a Newton step on m (the ELBO
# is concave in m), then the exact stationary update for v,
#   v_k = 1 / (1 + Σ_t Λ_tk² λ_t),   λ_t = e^{μ_t+σ²_t/2},
# which keeps v ∈ (0, 1] (posterior variance ≤ the unit prior). As Λ→0 the solver
# returns m=0, v=1 and the ELBO reduces EXACTLY to the independent-Poisson loglik.

# The seven VA fitters return the fit types of the Laplace fitters. The last field of those
# types, `variational`, records that `loglik` holds the ELBO; the display labels it and
# `aic` / `bic` warn on it (refs #1193).
_mark_variational(fit::T) where {T} =
    T((getfield(fit, i) for i in 1:(fieldcount(T) - 1))..., true)

"""
    _gauss_hermite(G) -> (x, w)

`G`-point Gauss–Hermite nodes `x` and weights `w` (for the weight `e^{-t²}`, so
`∫ e^{-t²} f(t) dt ≈ Σ_j w_j f(x_j)` and `Σ_j w_j = √π`) via the Golub–Welsch
algorithm: the nodes are the eigenvalues of the symmetric tridiagonal Jacobi matrix
with zero diagonal and off-diagonals `√(j/2)`, and the weights are `√π` times the
squared first components of the corresponding eigenvectors. Shared by the
non-conjugate VA families (Binomial, NB) for their `E_q` quadrature.
"""
function _gauss_hermite(G::Integer)
    G ≥ 1 || throw(ArgumentError("_gauss_hermite: need G ≥ 1, got $G"))
    G == 1 && return ([0.0], [sqrt(π)])
    off = [sqrt(j / 2) for j in 1:(G - 1)]
    E = eigen(SymTridiagonal(zeros(G), off))
    return (E.values, sqrt(π) .* (E.vectors[1, :] .^ 2))
end

# The VA objectives take `Y` untyped, so `missing` reached them as a TypeError, MethodError or
# InexactError and a NaN gave a NaN value without a word. The same check serves
# `confint(...; objective = :va)`. NaN is not a missing-value marker in this package, so a missing
# or NaN cell that the objective would read (observed under `mask`) is refused, first cell named.
function _va_check_response(caller::AbstractString, Y::AbstractMatrix, mask = nothing)
    bad = 0
    first_bad = (0, 0)
    for i in axes(Y, 2), t in axes(Y, 1)
        (mask === nothing || mask[t, i]) || continue
        y = Y[t, i]
        if ismissing(y) || (y isa AbstractFloat && isnan(y))
            bad += 1
            bad == 1 && (first_bad = (t, i))
        end
    end
    bad == 0 && return nothing
    t, i = first_bad
    throw(ArgumentError("$caller: Y[$t, $i] = $(Y[t, i]) is a missing or NaN response " *
        "($bad such cell(s) in total). Remove or impute them, or mark them unobserved with " *
        "`mask` where the route takes one (NaN is not a missing-value marker)."))
end

# Missing responses on the VA fitters (#1108). The mask rule is the Laplace one:
# `_resolve_obs_mask` / `_sanitize_unobserved` in laplace.jl and response_support.jl,
# which the Gaussian missing-data path (#1107) also uses. This file only calls them.
function _va_check_mask(mask, Y)
    mask === nothing && return nothing
    size(mask) == size(Y) || throw(DimensionMismatch(
        "mask is $(size(mask)); Y is $(size(Y))"))
    return mask
end

# Fitter entry only (not the marginal-likelihood functions): the same shape check, plus the
# shared "every trait has an observed cell" refusal (`_check_every_trait_observed`, laplace.jl).
function _va_check_fit_mask(mask, Y)
    _va_check_mask(mask, Y)
    _check_every_trait_observed(mask, Y)
    return mask
end

# Entry check of the starting-value keywords of the VA fitters that take them. `Λ_init` must be
# p x K and `β_init` length p and finite. A wrong shape used to be packed anyway (a p x 2
# `Λ_init` at K = 1 shifted the packed vector so a loading was read as log φ), and a NaN
# `β_init` reached LAPACK. Each message names the keyword. The Beta `φ_init` is checked by
# `_check_dispersion_init`.
function _va_check_start(caller::AbstractString, p::Integer, K::Integer;
        β_init = nothing, Λ_init = nothing)
    if β_init !== nothing
        length(β_init) == p || throw(DimensionMismatch(
            "$caller: β_init has length $(length(β_init)); expected p = $p"))
        all(isfinite, β_init) || throw(ArgumentError(
            "$caller: β_init must be finite; got a non-finite entry"))
    end
    if Λ_init !== nothing
        size(Λ_init) == (p, K) || throw(DimensionMismatch(
            "$caller: Λ_init has size $(size(Λ_init)); expected (p, K) = ($p, $K)"))
    end
    return nothing
end

function _va_concrete_response(Y::AbstractMatrix, mask, placeholder)
    Yc = _sanitize_unobserved(Y, mask, placeholder)
    if Missing <: eltype(Yc)
        Yc = convert(Matrix{nonmissingtype(eltype(Yc))}, Yc)
    end
    return Yc
end

# Derive the mask from `missing` and say so once per session. A fully observed
# `Union{Missing,T}` matrix yields `mask === nothing` and no message.
function _va_materialize_derived(Y::AbstractMatrix, placeholder, caller::AbstractString)
    msk = _resolve_obs_mask(nothing, Y)
    if msk !== nothing
        @info "$caller derived an observation mask from `missing` cells in `Y`; unobserved cells are dropped from the ELBO" maxlog=1
    end
    return _va_concrete_response(Y, msk, placeholder), msk
end

function _va_materialize_explicit(Y::AbstractMatrix, placeholder, mask)
    msk = _resolve_obs_mask(mask, Y)
    _va_check_mask(msk, Y)
    return _va_concrete_response(Y, msk, placeholder), msk
end

# Step-control merit for `_va_site_poisson`: the site ELBO at (m, v) without the
# `loggamma(y + 1)` constant. The rate is NOT capped at `_ETA_CLAMP` here (only at 700,
# so it stays finite): with the cap at 30 the value is flat in the rate above it, and a
# step back out of that region would look like a loss. This function is jointly concave
# in (m, v), so an update that does not lower it moves toward the one optimum.
function _va_poisson_merit(y::AbstractVector, Λ::AbstractMatrix, Λ2::AbstractMatrix,
        β::AbstractVector, m::AbstractVector, v::AbstractVector, obs)
    σ2 = Λ2 * v
    μ  = β .+ Λ * m
    q = 0.0
    @inbounds for t in eachindex(μ)
        (obs === nothing || obs[t]) || continue
        q += y[t] * μ[t] - exp(min(μ[t] + 0.5 * σ2[t], 700.0))
    end
    return q - 0.5 * sum(v .+ m .^ 2 .- 1.0 .- log.(v))
end

# The fixed-point update of v at a given m (λ at the current v), as in the loop below.
function _va_poisson_v_update(Λ::AbstractMatrix, Λ2::AbstractMatrix, β::AbstractVector,
        m::AbstractVector, v::AbstractVector, obs)
    σ2 = Λ2 * v
    μ  = β .+ Λ * m
    λ  = exp.(_clamp_eta.(μ .+ 0.5 .* σ2))
    if obs !== nothing
        @inbounds for t in eachindex(λ)
            obs[t] || (λ[t] = 0)
        end
    end
    return 1.0 ./ (1.0 .+ (Λ2' * λ))
end

# Per-site Poisson ELBO at the profiled variational optimum (m_s, v_s).
# `obs === nothing` keeps every cell. Otherwise `obs` is a length-p observation
# indicator for this site; unobserved cells drop out of the Newton step and the ELBO.
#
# Step control. The Newton step on m and the fixed-point update of v are first taken
# as they are. If that pair lowers the ELBO (`_va_poisson_merit`), the step on m is
# halved until the ELBO does not fall, and v is then moved toward its update only as
# far as the ELBO does not fall. Without this a large count with a large loading sent
# m far past the mode in one step (rate at the cap, e^30); each later step came back
# by about one unit of η, the iteration cap ended the search, and the value returned
# was of order -1e9 to -1e14 where the ELBO is of order -10. A pair of updates that
# does not lower the ELBO is used unchanged, so those sites keep their iterates.
function _va_site_poisson(y::AbstractVector, Λ::AbstractMatrix, Λ2::AbstractMatrix,
        β::AbstractVector; maxiter::Integer = 100, tol::Real = 1e-9, obs = nothing)
    p, K = size(Λ)
    m = zeros(K)
    v = ones(K)
    q = _va_poisson_merit(y, Λ, Λ2, β, m, v, obs)
    for _ in 1:maxiter
        σ2 = Λ2 * v
        μ  = β .+ Λ * m
        λ  = exp.(_clamp_eta.(μ .+ 0.5 .* σ2))
        # Newton step on m: gradient Λ'(y−λ)−m, negative Hessian Λ'diag(λ)Λ + I.
        # Unobserved cells contribute neither residual nor curvature (λ = 0 there).
        if obs === nothing
            g  = Λ' * (y .- λ) .- m
            A  = Symmetric(Λ' * (λ .* Λ) + I)
        else
            @inbounds for t in 1:p
                obs[t] || (λ[t] = 0)
            end
            resid = zeros(Float64, p)
            @inbounds for t in 1:p
                obs[t] && (resid[t] = y[t] - λ[t])
            end
            g = Λ' * resid .- m
            A = Symmetric(Λ' * (λ .* Λ) + I)
        end
        Δ  = _safe_solve(A, g)
        (Δ === nothing || !all(isfinite, Δ)) && break
        # Newton step on m, then the stationary update for v at the new m.
        mnew = m .+ Δ
        vnew = _va_poisson_v_update(Λ, Λ2, β, mnew, v, obs)
        qnew = _va_poisson_merit(y, Λ, Λ2, β, mnew, vnew, obs)
        slack = 1e-10 * (1 + abs(q))          # rounding level, not a real loss
        if !(isfinite(qnew) && qnew >= q - slack)
            # The pair lowered the ELBO: halve the step on m at the current v.
            step = 1.0
            accepted = false
            qm = q
            for _half in 1:40
                mtry = m .+ step .* Δ
                qm = _va_poisson_merit(y, Λ, Λ2, β, mtry, v, obs)
                if isfinite(qm) && qm >= q - slack
                    mnew = mtry
                    accepted = true
                    break
                end
                step *= 0.5
            end
            if accepted
                # Move v toward its update (geometric steps) while the ELBO holds.
                vnew = _va_poisson_v_update(Λ, Λ2, β, mnew, v, obs)
                qnew = qm
                kept = false
                for _damp in 1:40
                    qv = _va_poisson_merit(y, Λ, Λ2, β, mnew, vnew, obs)
                    if isfinite(qv) && qv >= qm - slack
                        qnew = qv
                        kept = true
                        break
                    end
                    vnew = sqrt.(v .* vnew)
                end
                kept || (vnew = v)
            end
            # No acceptable step (the direction is not an ascent one, which can
            # happen with the rate at the cap): keep the plain pair, as before.
        end
        dm = maximum(abs, mnew .- m; init = 0.0)
        dv = maximum(abs, vnew .- v; init = 0.0)
        m  = mnew
        v  = vnew
        q  = qnew
        (dm < tol && dv < tol) && break
    end
    σ2 = Λ2 * v
    μ  = β .+ Λ * m
    λ  = exp.(_clamp_eta.(μ .+ 0.5 .* σ2))
    if obs !== nothing
        @inbounds for t in 1:p
            obs[t] || (λ[t] = 0)
        end
    end
    ℓ = 0.0
    @inbounds for t in 1:p
        (obs === nothing || obs[t]) || continue
        ℓ += y[t] * μ[t] - λ[t] - loggamma(y[t] + 1)
    end
    kl = 0.5 * sum(v .+ m .^ 2 .- 1.0 .- log.(v))
    return ℓ - kl
end

"""
    poisson_marginal_loglik_va(Y, Λ, β; maxiter=100, tol=1e-9, mask=nothing) -> Float64

Gaussian-variational (VA) log-marginal lower bound (ELBO) over the `n` sites
(columns) of a Poisson GLLVM with log link — `Y` the p×n integer count matrix, `Λ`
p×K, `β` length-p. The per-site variational posterior `q(z_s)=N(m_s, diag(v_s))` is
profiled out by coordinate ascent. The returned value is a **lower bound** on the
true log-marginal (≤ it for any `q`); as `Λ→0` it equals the independent-Poisson
loglik exactly. Companion to [`poisson_marginal_loglik_laplace`](@ref).

`mask` is a `p×n` observation indicator (`true` = kept). `nothing` keeps every
cell. Unobserved cells are omitted from the ELBO; put a finite placeholder in
`Y` there (the fitter does this for `missing`).
"""
function poisson_marginal_loglik_va(Y::AbstractMatrix, Λ::AbstractMatrix,
        β::AbstractVector; maxiter::Integer = 100, tol::Real = 1e-9, mask = nothing)
    size(Λ, 1) == size(Y, 1) == length(β) ||
        throw(DimensionMismatch("Λ, Y, β must share p = $(size(Y,1)) rows"))
    _va_check_mask(mask, Y)
    _va_check_response("poisson_marginal_loglik_va", Y, mask)
    _check_response_support(:count, Y, mask; caller = "poisson_marginal_loglik_va")
    Λ2 = Λ .^ 2
    acc = 0.0
    @inbounds for s in axes(Y, 2)
        obs = mask === nothing ? nothing : view(mask, :, s)
        acc += _va_site_poisson(view(Y, :, s), Λ, Λ2, β; maxiter = maxiter, tol = tol,
                                obs = obs)
    end
    return acc
end

# The VA (ELBO) objectives are closed-form / Gauss-Hermite expressions written for ONE
# link each (logit for Beta and Binomial, log for the rest) and carry no `link` argument.
# The fitters keep a `link` keyword for signature parity with the Laplace fitters, but any
# other link used to be accepted and silently ignored: the fit optimised the canonical-link
# ELBO, then stored the requested link on the result. Refuse it instead.
function _va_require_canonical_link(fname::AbstractString, link::Link, canonical::Link)
    typeof(link) === typeof(canonical) || throw(ArgumentError(
        "$fname: the variational (ELBO) objective is derived for the " *
        "$(nameof(typeof(canonical))) only; got link = $(nameof(typeof(link))). " *
        "Use the Laplace fitter for other links, or omit `link`."))
    return nothing
end

"""
    fit_poisson_gllvm_va(Y; K, β_init=nothing, Λ_init=nothing, …) -> PoissonFit

Fit a Poisson GLLVM by maximising the **variational** lower bound
([`poisson_marginal_loglik_va`](@ref)) over `[β; vec(Λ)]` with L-BFGS — the VA
counterpart of [`fit_poisson_gllvm`](@ref) (which maximises the Laplace marginal).
Same warm start (empirical log-mean intercepts + SVD loadings) and finite-difference
gradient. The returned `PoissonFit`'s `loglik` field holds the maximised ELBO (a
lower bound on the true log-marginal), not the log-likelihood. Use it to compare
fits of the same model to the same data (for example from different starts); it is
usually a little below the Laplace `loglik`. [`aic`](@ref) and [`bic`](@ref) warn on
such a fit.

The posterior is a Gaussian with a diagonal covariance per site. R `gllvm`'s default
(`control.va = list(Lambda.struc = "unstructured")`) is a full covariance, so with
`K ≥ 2` this fit matches `gllvm(...; method = "VA")` only when `gllvm` is given
`Lambda.struc = "diagonal"`; at `K = 1` the two coincide. The other `fit_*_gllvm_va`
drivers use the same posterior form.

A `Y` that contains `missing` is fitted, not rejected: the observation mask is
derived from those cells (a one-time `@info`) and unobserved cells are dropped
from the ELBO, the same NA rule as [`fit_poisson_gllvm`](@ref). Pass `mask` to
drop additional cells. A `missing` cell cannot be marked observed.

A `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds only real numbers is
narrowed to its concrete type first. Such a matrix may not hold `missing`: the rule above needs the
element type `Union{Missing,Int}` (or another integer type). Any other cell that is not a number (a
`String`, `nothing`) is an `ArgumentError` naming the cell.
"""
function fit_poisson_gllvm_va(Y::AbstractMatrix{<:Integer}; K::Integer,
        β_init = nothing, Λ_init = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        maxiter::Integer = 100, tol::Real = 1e-9, mask = nothing)
    p, n = size(Y)
    _va_check_fit_mask(mask, Y)
    _check_response_support(:count, Y, mask; caller = "fit_poisson_gllvm_va")
    _va_check_start("fit_poisson_gllvm_va", p, K; β_init = β_init, Λ_init = Λ_init)
    rr = rr_theta_len(p, K)
    link = LogLink()

    Zemp = [linkfun(link, max(Y[t, i] + 0.5, 1e-4)) for t in 1:p, i in 1:n]
    mask === nothing || _mask_warmstart!(Zemp, mask)
    # Start values are taken to Float64: `float.(x)` keeps a Float32 start as Float32, and
    # with no Float64 dispersion entry in θ0 the whole optimisation then ran in Float32.
    β0 = β_init === nothing ? vec(sum(Zemp; dims = 2)) ./ n : collect(Float64, β_init)
    Λ0 = if Λ_init === nothing
        Zc = Zemp .- β0
        F = svd(Zc); kk = min(K, length(F.S))
        L = zeros(p, K)
        @inbounds for j in 1:kk
            L[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
        end
        L
    else
        collect(Float64, Λ_init)
    end

    θ0 = vcat(β0, pack_lambda(Λ0))
    function negelbo(θ)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        v = try
            -poisson_marginal_loglik_va(Y, Λ, β; maxiter = maxiter, tol = tol, mask = mask)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negelbo, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    β̂ = θ̂[1:p]
    Λ̂ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
    return _with_n_sites(_mark_variational(PoissonFit(β̂, Λ̂, link, _fit_verdict(res)...)), Y; mask=mask)
end

function fit_poisson_gllvm_va(Y::AbstractMatrix{<:Union{Missing,Integer}};
        mask = nothing, kwargs...)
    if mask === nothing
        Yc, msk = _va_materialize_derived(Y, 0, "fit_poisson_gllvm_va")
    else
        Yc, msk = _va_materialize_explicit(Y, 0, mask)
    end
    return fit_poisson_gllvm_va(Yc; mask = msk, kwargs...)
end

