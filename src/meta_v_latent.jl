# Internal ML fit of the gllvmTMB Gaussian latent-factor + known-V marginal.
#
# gllvmTMB 0.8.0:
#     value ~ 0 + trait + latent(0 + trait | unit, d = d[, unique = FALSE]) + meta_V(V = V)
#     known_V = V, family = gaussian(), REML = FALSE
# Long rows i carry trait t_i and unit u_i. The Gaussian integral over the
# unit scores is exact, so the marginal is
#     y ~ N(X β, Σ),
#     Σ_ij = (Λ Λ' + Ψ)[t_i, t_j] 1{u_i = u_j} + V_ij + 1e-8 δ_ij + σ² δ_ij
# with Λ (T × d) lower triangular and Ψ = diag(ψ) only when unique = true
# (the default of gllvmTMB 0.8.0 `latent()`). V gets the same 1e-8 Laplace ridge as
# `_fit_gaussian_known_v`.
#
# σ² rule (gllvmTMB R/fit-multi.R, "auto-suppress sigma_eps"): when
# unique = true and every (unit, trait) cell holds one row, ψ and σ² are not
# separately identified. gllvmTMB then fixes σ = max(1e-3 sd(y), 1e-6) and
# lets ψ absorb the row-level residual. This fit applies the same rule.
# Otherwise σ is estimated. Not exported.

"""
    _fit_gaussian_known_v_latent(y, X, trait, unit, V, marker::MetaVTerm;
                                 d=1, unique=true, reml=false, algorithm=nothing)

Internal maximum-likelihood fit of a Gaussian latent-factor model with a
known sampling covariance `V`, matching gllvmTMB's
`latent(0 + trait | unit, d = d, unique = unique) + meta_V(V = V)` with
`known_V = V`.

`y` is the long response (length `n`), `X` the `n × q` fixed-effect design
(full column rank), `trait` and `unit` integer codes `1:T` and `1:U` per row,
and `V` the `n × n` known covariance. The marginal covariance is
`(ΛΛ' + Ψ)[trait, trait] ∘ 1{unit = unit} + V + 1e-8 I + σ² I`. `Λ` is
`T × d` lower triangular; `Ψ = diag(ψ)` is present only when `unique = true`.
When `unique = true` and no `(unit, trait)` cell is replicated, `σ` is
fixed at `max(1e-3 sd(y), 1e-6)` as gllvmTMB does, and `ψ` absorbs the
residual. `β` is profiled by generalised least squares; standard errors
come from the inverse observed Hessian of the joint negative
log-likelihood.

Only `LLt = ΛΛ'`, `psi` and `sigma2` are identified. Each column of the
returned `Lambda` has an arbitrary sign (and, for `d > 1`, the lower-triangular
rotation is only one of many), so compare `LLt`, not `Lambda`.

No identifiability check is made on `d`. When the free covariance parameters
exceed what the data identify (for example `T = 3`, `d = 3`, `unique = true`:
nine parameters for six covariance entries), the Hessian is singular and the
fit returns `converged = false` with `NaN` standard errors; that is expected.
gllvmTMB's behaviour in that case has not been checked.

Not exported. `@formula` does not call this function. Returns a named
tuple with `beta`, `se_beta`, `Lambda`, `LLt`, `psi`, `sigma2`,
`sigma_estimated`, `loglik`, `converged`, and `marker_type`.

`reml = true` (experimental) maximises the restricted likelihood instead, by AI-REML or, with
`algorithm = :lbfgs`, by L-BFGS, from several starts. The result has the same fields, with `loglik` the
restricted log-likelihood, and also `se_LLt_psi` (standard errors of `ΛΛ' + Ψ`), `reml = true`,
`status`, `boundary`, `algorithm` and `fallback_used`. It differs in two ways. `σ` is also fixed when `d = T`,
`unique = false` and no cell is replicated: `ΛΛ'` is then any covariance between the traits, as in a
bivariate meta-analysis, and takes up the residual. And a model whose parts cannot be separated
is refused, for example two traits with the defaults `d = 1, unique = true`; use `d = 2,
unique = false`. The diagonal added to `V` is `1e-8` of each sampling variance and the fixed `σ` is
always `1e-3 sd(y)`, so the units of `y` do not matter. The fixed `σ` depends on `sd(y)`, so put traits with very different means or
units on a common scale first.
"""
function _fit_gaussian_known_v_latent(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        trait::AbstractVector{<:Integer}, unit::AbstractVector{<:Integer},
        V::AbstractMatrix{<:Real}, marker::MetaVTerm; d::Integer=1, unique::Bool=true,
        reml::Bool=false, algorithm::Union{Nothing,Symbol}=nothing)
    search = _reml_controls("_fit_gaussian_known_v_latent", reml, algorithm)
    n, q = _known_v_checks(y, X, V, marker)
    length(trait) == n && length(unit) == n || throw(ArgumentError(
        "trait and unit must have one entry per observation."))
    all(>=(1), trait) && all(>=(1), unit) || throw(ArgumentError(
        "trait and unit must be one-based integer codes."))
    T = maximum(trait)
    sort!(Base.unique(trait)) == collect(1:T) || throw(ArgumentError(
        "every trait code 1:$(T) must appear at least once."))
    1 <= d <= T || throw(ArgumentError("latent rank d must be in 1:$(T); got $(d)."))
    y64 = collect(Float64, y)
    X64 = Matrix{Float64}(X)
    rank(X64) == q || throw(ArgumentError(
        "X must have full column rank so the trait intercepts (and any extra columns) are identified."))
    Vridge = Matrix{Float64}(_symmetric_admit(V, "known_V"))
    for i in 1:n
        Vridge[i, i] += reml ? _known_v_reml_ridge(V, i) : _KNOWN_V_LAPLACE_RIDGE
    end
    _chol_pd(Vridge) === nothing && throw(ArgumentError(reml ? _KNOWN_V_REML_NOT_PD :
        "known_V + $( _KNOWN_V_LAPLACE_RIDGE )*I must be positive definite. " *
        "gllvmTMB adds this diagonal before inverting V on the Laplace equalto path."))
    tr = collect(Int, trait)
    un = collect(Int, unit)
    single_cells = allunique(zip(un, tr))
    sigma_estimated = !(unique && single_cells)
    sigma_fixed = max(1e-3 * std(y64), 1e-6)
    reml && return _known_v_latent_reml(y64, X64, tr, un, Vridge, marker, search; T, d=Int(d), unique,
        sigma_fixed = !(single_cells && (unique || d == T)) ? nothing :
            std(y64) > 0 ? 1e-3 * std(y64) : 1e-6)
    spec = (n=n, T=T, d=Int(d), unique=unique, sigma_estimated=sigma_estimated,
        sigma_fixed=sigma_fixed, trait=tr, same=[un[i] == un[j] for i in 1:n, j in 1:n])

    theta0 = _kvl_start(y64, X64, tr, un, spec)
    objective = th -> _kvl_profile(th, y64, X64, Vridge, spec)[1]
    opt = optimize(objective, theta0, LBFGS(),
        Optim.Options(g_tol=1e-9, iterations=2000, x_abstol=1e-14, f_abstol=1e-14);
        autodiff=:forward)
    opt = optimize(objective, collect(Float64, Optim.minimizer(opt)), NewtonTrustRegion(),
        Optim.Options(g_tol=1e-10, iterations=200); autodiff=:forward)
    theta = collect(Float64, Optim.minimizer(opt))
    nll, beta = _kvl_profile(theta, y64, X64, Vridge, spec)
    full = vcat(beta, theta)
    H = ForwardDiff.hessian(th -> _kvl_joint_nll(th, y64, X64, Vridge, spec), full)
    pd = all(isfinite, H) && isposdef(Symmetric(H))
    se = pd ? sqrt.(diag(inv(Symmetric(H)))) : fill(NaN, length(full))
    Lambda, psi, s2 = _kvl_unpack(theta, spec)
    return (
        beta = beta,
        se_beta = se[1:q],
        Lambda = Lambda,
        LLt = Lambda * Lambda',
        psi = psi,
        sigma2 = s2,
        sigma_estimated = sigma_estimated,
        loglik = -nll,
        converged = Optim.converged(opt) && pd && isfinite(nll),
        marker_type = marker.type,
    )
end

function _known_v_latent_reml(y, X, trait, unit, Vridge, marker, search; T::Int, d::Int,
        unique::Bool, sigma_fixed::Union{Nothing,Float64})
    caller = "_fit_gaussian_known_v_latent"
    N, q = size(X)
    W = [Float64(trait[i] == t) for t in 1:T, i in 1:N]
    level = _code_grouping(unit)[1]
    terms = [_REMLTerm("between units: loadings", level, W; K = d)]
    unique && push!(terms, _REMLTerm("between units: per trait", level, W; shape = :diag))
    fixed = sigma_fixed !== nothing
    known = fixed ? Vridge + sigma_fixed^2 * I : Vridge
    M = _REMLModel(y, X, terms; known, resid = fill(fixed ? 0 : 1, N))
    try
        _reml_check(M)
    catch e
        e isa ArgumentError && unique || rethrow()
        throw(ArgumentError("$caller: " * e.msg * " With unique = true, try a smaller d, or " *
            "d = $T with unique = false for an unrestricted covariance between the traits."))
    end
    a = _reml_ai(M; algorithm = search, spread = _REML_SLOPE_SPREAD)
    st = _reml_state(a.theta, M)
    r = _reml_ranges(terms)
    L = unpack_lambda(a.theta[r[1]], T, d)
    L = L .* [L[c, c] < 0 ? -1.0 : 1.0 for c in 1:d]'
    psi = unique ? a.theta[r[2]] .^ 2 : zeros(T)
    boundary = String[]
    if a.status === :edge
        lost = _reml_rank_lost(L)
        lost > 0 && push!(boundary, "LLt (rank $(d - lost) of $d)")
        append!(boundary, "psi[$t]" for t in 1:T if unique && psi[t] == 0)
        !fixed && !(length(a.theta) in a.inner.v.free) && push!(boundary, "sigma2")
    end
    status = a.status === :edge ? :boundary : a.status
    _reml_report(caller, status, boundary)
    return (beta = st === nothing ? fill(NaN, q) : st.β,
        se_beta = a.converged ? _reml_se(a, M).β : fill(NaN, q),
        Lambda = L, LLt = L * L', psi = psi,
        sigma2 = fixed ? sigma_fixed^2 : "sigma2" in boundary ? 0.0 : exp(2 * a.theta[end]),
        sigma_estimated = !fixed, loglik = -a.value, converged = status === :interior,
        marker_type = marker.type,
        se_LLt_psi = a.converged ? _reml_total_se(a, M, eachindex(terms), zeros(Int, T)) : fill(NaN, T, T),
        reml = true, status = status, boundary = boundary, algorithm = a.algorithm,
        fallback_used = a.fallback_used)
end

_kvl_nlam(T, d) = sum(T - j + 1 for j in 1:d)

# theta = [lower-triangular Λ by column; ψ sd (T, if unique); log σ (if estimated)].
# ψ = sd², so a ψ on the zero boundary is an interior point of theta.
function _kvl_unpack(theta::AbstractVector, spec)
    T, d = spec.T, spec.d
    E = eltype(theta)
    Lambda = zeros(E, T, d)
    k = 0
    for j in 1:d, i in j:T
        k += 1
        Lambda[i, j] = theta[k]
    end
    psi = zeros(E, T)
    if spec.unique
        for t in 1:T
            k += 1
            psi[t] = theta[k]^2
        end
    end
    s2 = spec.sigma_estimated ? exp(2 * theta[k + 1]) : E(spec.sigma_fixed^2)
    return Lambda, psi, s2
end

function _kvl_sigma(theta::AbstractVector, Vridge::AbstractMatrix{Float64}, spec)
    Lambda, psi, s2 = _kvl_unpack(theta, spec)
    SB = Lambda * Lambda' + Diagonal(psi)
    n, tr = spec.n, spec.trait
    Σ = Matrix{eltype(theta)}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        Σ[i, j] = Vridge[i, j] + (spec.same[i, j] ? SB[tr[i], tr[j]] : zero(eltype(theta)))
    end
    @inbounds for i in 1:n
        Σ[i, i] += s2
    end
    return Σ
end

function _kvl_profile(theta::AbstractVector, y::AbstractVector{Float64},
        X::AbstractMatrix{Float64}, Vridge::AbstractMatrix{Float64}, spec)
    C = _chol_pd(_kvl_sigma(theta, Vridge, spec))
    E = eltype(theta)
    C === nothing && return (E(1e20), fill(NaN, size(X, 2)))
    beta = (X' * (C \ X)) \ (X' * (C \ y))
    r = y - X * beta
    nll = 0.5 * (spec.n * log(2π) + logdet(C) + dot(r, C \ r))
    return (nll, _peel_float.(beta))
end

function _kvl_joint_nll(full::AbstractVector, y::AbstractVector{Float64},
        X::AbstractMatrix{Float64}, Vridge::AbstractMatrix{Float64}, spec)
    q = size(X, 2)
    C = _chol_pd(_kvl_sigma(view(full, q+1:length(full)), Vridge, spec))
    # A non-PD Σ at the optimum gives a NaN Hessian, hence NaN SEs and converged = false.
    C === nothing && return eltype(full)(NaN)
    r = y - X * view(full, 1:q)
    return 0.5 * (spec.n * log(2π) + logdet(C) + dot(r, C \ r))
end

# Start: OLS residuals laid out unit × trait (missing cells as 0), top-d
# eigenvectors of their covariance rotated to lower-triangular form.
function _kvl_start(y, X, tr, un, spec)
    T, d = spec.T, spec.d
    r = y - X * (X \ y)
    U = maximum(un)
    W = zeros(U, T)
    for i in eachindex(r)
        W[un[i], tr[i]] = r[i]
    end
    S = Symmetric(W' * W / max(U - 1, 1))
    ev = eigen(S)
    idx = sortperm(ev.values; rev=true)[1:d]
    L0 = ev.vectors[:, idx] * Diagonal(sqrt.(max.(ev.values[idx], 1e-4)) .* 0.7)
    Lt = Matrix(qr(L0').R)'          # L0 L0' = Lt Lt', Lt lower trapezoidal (T × d)
    theta = Float64[Lt[i, j] for j in 1:d for i in j:T]
    vr = max(var(r), 1e-4)
    spec.unique && append!(theta, fill(sqrt(0.2 * vr), T))
    spec.sigma_estimated && push!(theta, log(sqrt(0.3 * vr)))
    return theta
end
