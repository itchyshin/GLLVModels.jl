# Internal known-V fits that are not the Gaussian σ² marginal.
#
# Poisson (gllvmTMB Laplace / equalto, family poisson, log link):
#     η = X β + e,   y ~ Poisson(exp(η)),   e ~ N(0, V + 1e-8 I)
# The 1e-8 diagonal is the same preparation as `_fit_gaussian_known_v`.
# The Laplace marginal integrates e. σ is not a Poisson parameter.
#
# Exact pair (gllvmTMB `known_sigma_eps == 0`):
# two rank-1 `kernel_latent` tiers with `unique = TRUE`, observation SD
# fixed at 0, and optional unridged `known_V` added on the observed cells.
# gllvmTMB refuses `known_sigma_eps == 0` unless both kernel tiers are
# present, and it does not add the Laplace ridge to `V` on this route.
# The marginal is Gaussian with
#     Σ_ij = Σ_r Σ^{(r)}_{t_i t_j} K^{(r)}_{u_i u_j}  [+ V_ij]
#     Σ^{(r)} = λ^{(r)} λ^{(r)ᵀ} + diag(ψ^{(r)})
# Rank 1 only. Nothing here is exported.

function _peel_float(x)::Float64
    v = x
    while v isa ForwardDiff.Dual
        v = ForwardDiff.value(v)
    end
    return Float64(v)
end

function _chol_pd(S::AbstractMatrix)
    try
        C = cholesky(Symmetric(S); check=false)
        return issuccess(C) ? C : nothing
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
end

function _known_v_checks(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        V::AbstractMatrix{<:Real}, marker::MetaVTerm)
    marker.type == "exact" || throw(ArgumentError(
        "known-V fit supports meta_V type \"exact\" only; got \"$(marker.type)\"."))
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
    return n, q
end

"""
    _fit_poisson_known_v(y, X, V, marker::MetaVTerm)

Internal Laplace ML fit of a Poisson log-link model with known covariance
`V` on the linear predictor.

`η = X β + e`, `y ~ Poisson(exp(η))`, `e ~ N(0, V + 1e-8 I)`. `marker` is
a [`MetaVTerm`](@ref) from [`meta_V`](@ref) or [`meta_known_V`](@ref).
Counts must be finite and integer-valued. Standard errors are the square
roots of the diagonal of the inverse observed Hessian of the Laplace
negative log-likelihood in `β`.

Not exported. `@formula` does not call this function. The return has
`beta`, `se_beta`, `loglik`, `converged`, and `marker_type`.
"""
function _fit_poisson_known_v(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        V::AbstractMatrix{<:Real}, marker::MetaVTerm)
    n, q = _known_v_checks(y, X, V, marker)
    all(yi -> isinteger(yi) && yi >= 0, y) || throw(ArgumentError(
        "Poisson known-V responses must be finite non-negative integers."))
    y64 = collect(Float64, y)
    X64 = Matrix{Float64}(X)
    rank(X64) == q || throw(ArgumentError(
        "X must have full column rank so the trait intercepts (and any extra columns) are identified."))
    Vsym = _symmetric_admit(V, "known_V")
    Vridge = Matrix{Float64}(Vsym)
    for i in 1:n
        Vridge[i, i] += _KNOWN_V_LAPLACE_RIDGE
    end
    Cridge = _chol_pd(Vridge)
    Cridge === nothing && throw(ArgumentError(
        "known_V + $( _KNOWN_V_LAPLACE_RIDGE )*I must be positive definite. " *
        "gllvmTMB adds this diagonal before inverting V on the Laplace equalto path."))
    Vinv = Matrix{Float64}(inv(Cridge))
    logdetV = logdet(Cridge)
    # gllvmTMB starts Poisson fixed effects at lm.fit(X, log(y + 0.5)).
    beta0 = X64 \ log.(y64 .+ 0.5)
    all(isfinite, beta0) || throw(ArgumentError(
        "Poisson known-V starting values are not finite."))
    objective = beta -> _poisson_known_v_nll(beta, y64, X64, Vinv, logdetV)
    opt = optimize(objective, beta0, LBFGS(),
        Optim.Options(g_tol=1e-8, iterations=200, x_abstol=1e-12, f_abstol=1e-14);
        autodiff=:forward)
    beta = collect(Float64, Optim.minimizer(opt))
    nll = objective(beta)
    H = ForwardDiff.hessian(objective, beta)
    pd = isposdef(Symmetric(H))
    se = pd ? sqrt.(diag(inv(Symmetric(H)))) : fill(NaN, q)
    return (
        beta = beta,
        se_beta = se,
        loglik = -nll,
        converged = Optim.converged(opt) && pd && isfinite(nll),
        marker_type = marker.type,
    )
end

function _poisson_known_v_nll(beta::AbstractVector, y::AbstractVector{Float64},
        X::AbstractMatrix{Float64}, Vinv::AbstractMatrix{Float64}, logdetV::Float64)
    e, mu, C, ok = _poisson_known_v_mode(beta, y, X, Vinv)
    ok || return eltype(beta)(1e20)
    eta = X * beta .+ e
    pois = zero(eltype(beta))
    @inbounds for i in eachindex(y)
        pois += y[i] * eta[i] - mu[i] - loggamma(y[i] + 1)
    end
    quad = dot(e, Vinv * e)
    return -pois + eltype(beta)(0.5 * logdetV) + 0.5 * quad + 0.5 * logdet(C)
end

function _poisson_known_v_mode(beta::AbstractVector, y::AbstractVector{Float64},
        X::AbstractMatrix{Float64}, Vinv::AbstractMatrix{Float64})
    n = length(y)
    T = eltype(beta)
    local e
    if T === Float64
        e = zeros(Float64, n)
        e, mu, C, ok = _poisson_newton!(e, beta, y, X, Vinv; maxiter=40, tol=1e-12)
        return (e, mu, C, ok)
    end
    beta64 = _peel_float.(beta)
    e64, _, _, ok64 = _poisson_known_v_mode(beta64, y, X, Vinv)
    ok64 || return (zeros(T, n), zeros(T, n), nothing, false)
    # Constant seed (no partials). Further Newton steps in `T` carry the
    # implicit derivative of the mode, including the second derivative that
    # the observed Hessian needs. A single step is only first-order exact.
    e = e64 .+ zero(T)
    e, mu, C, ok = _poisson_newton!(e, beta, y, X, Vinv; maxiter=8, tol=0.0)
    return (e, mu, C, ok)
end

function _poisson_newton!(e::AbstractVector, beta::AbstractVector,
        y::AbstractVector{Float64}, X::AbstractMatrix{Float64},
        Vinv::AbstractMatrix{Float64}; maxiter::Int, tol::Float64)
    n = length(e)
    T = eltype(e)
    local mu
    local C
    ok = false
    for _ in 1:maxiter
        eta = X * beta .+ e
        mu = exp.(eta)
        if !all(isfinite, _peel_float.(mu))
            return (e, mu, nothing, false)
        end
        g = Vinv * e .- (y .- mu)
        Hmat = Matrix{T}(undef, n, n)
        @inbounds for j in 1:n
            for i in 1:n
                Hmat[i, j] = Vinv[i, j]
            end
            Hmat[j, j] += mu[j]
        end
        C = _chol_pd(Hmat)
        C === nothing && return (e, mu, nothing, false)
        step = -(C \ g)
        damping = 1.0
        if T === Float64
            largest_increase = maximum(step)
            if largest_increase > 1.0
                # Along the Newton direction, Poisson curvature grows at most
                # as exp(t * largest_increase). Integrating this bound gives
                # a decreasing step at t = log1p(largest_increase) / largest_increase.
                damping = log1p(largest_increase) / largest_increase
            end
        end
        e .+= damping .* step
        if tol > 0 && _peel_float(sqrt(sum(abs2, step))) < tol
            ok = true
            break
        end
    end
    eta = X * beta .+ e
    mu = exp.(eta)
    if !all(isfinite, _peel_float.(mu))
        return (e, mu, nothing, false)
    end
    Hmat = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n
        for i in 1:n
            Hmat[i, j] = Vinv[i, j]
        end
        Hmat[j, j] += mu[j]
    end
    C = _chol_pd(Hmat)
    C === nothing && return (e, mu, nothing, false)
    # Float64 path may stop early. Dual path always runs `maxiter` steps
    # (`tol == 0`) so the tape length does not depend on the step size.
    finished = tol == 0 || ok
    return (e, mu, C, finished && all(isfinite, _peel_float.(e)))
end

"""
    _exact_pair_marginal_nll(beta, theta, psi, y, X, unit_id, trait_id, K_phy, K_tip, V)

Negative log-likelihood of gllvmTMB's `known_sigma_eps == 0` paired-kernel
Gaussian marginal. `theta` and `psi` are concatenated phy-then-tip vectors,
each of length `n_trait` (rank 1). `unit_id` and `trait_id` are 1-based
indexes into the kernels and the trait covariances. `V` is the unridged
known covariance on these observed rows, or `nothing`.

Not exported.
"""
function _exact_pair_marginal_nll(beta::AbstractVector, theta::AbstractVector,
        psi::AbstractVector, y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        unit_id::AbstractVector{<:Integer}, trait_id::AbstractVector{<:Integer},
        K_phy::AbstractMatrix{<:Real}, K_tip::AbstractMatrix{<:Real},
        V::Union{Nothing,AbstractMatrix{<:Real}})
    n_trait = length(psi) ÷ 2
    (length(psi) == 2 * n_trait && length(theta) == 2 * n_trait && n_trait >= 1) ||
        throw(ArgumentError(
            "exact-pair theta and psi must each have length 2 * n_trait (rank 1, two kernels)."))
    if any(p -> _peel_float(p) < 0, psi)
        return eltype(beta)(1e20)
    end
    theta1 = view(theta, 1:n_trait)
    theta2 = view(theta, n_trait + 1:2n_trait)
    psi1 = view(psi, 1:n_trait)
    psi2 = view(psi, n_trait + 1:2n_trait)
    S1 = _kernel_trait_sigma(theta1, psi1)
    S2 = _kernel_trait_sigma(theta2, psi2)
    Σ = _exact_pair_covariance(unit_id, trait_id, S1, S2, K_phy, K_tip, V)
    C = _chol_pd(Σ)
    C === nothing && return eltype(beta)(1e20)
    resid = y .- X * beta
    n = length(y)
    return eltype(beta)(0.5) * (n * log(2π) + logdet(C) + dot(resid, C \ resid))
end

function _kernel_trait_sigma(theta::AbstractVector, psi::AbstractVector)
    Σ = theta * transpose(theta)
    @inbounds for i in eachindex(psi)
        Σ[i, i] += psi[i]
    end
    return Σ
end

function _exact_pair_covariance(unit_id, trait_id, S1, S2, K1, K2, V)
    n = length(unit_id)
    T = promote_type(eltype(S1), eltype(K1), V === nothing ? Float64 : eltype(V))
    Σ = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n
        uj = unit_id[j]
        tj = trait_id[j]
        for i in 1:n
            ui = unit_id[i]
            ti = trait_id[i]
            vij = S1[ti, tj] * K1[ui, uj] + S2[ti, tj] * K2[ui, uj]
            if V !== nothing
                vij += V[i, j]
            end
            Σ[i, j] = vij
        end
    end
    return Σ
end

function _exact_pair_layout(y, X, unit_id, trait_id, K_phy, K_tip, V)
    n = length(y)
    n > 0 || throw(ArgumentError("y must contain at least one observation."))
    size(X, 1) == n || throw(ArgumentError(
        "X must have one row per observation (got $(size(X, 1)) rows for length(y) = $(n))."))
    length(unit_id) == n && length(trait_id) == n || throw(ArgumentError(
        "unit_id and trait_id must have one entry per observation."))
    all(isfinite, y) || throw(ArgumentError("y must be finite."))
    all(isfinite, X) || throw(ArgumentError("X must be finite."))
    q = size(X, 2)
    q >= 1 || throw(ArgumentError("X must have at least one column."))
    size(K_phy) == size(K_tip) || throw(ArgumentError(
        "the two exact-pair kernels must have the same shape."))
    n_unit = size(K_phy, 1)
    size(K_phy, 2) == n_unit || throw(ArgumentError("exact-pair kernels must be square."))
    n_unit >= 1 || throw(ArgumentError("exact-pair kernels must be non-empty."))
    all(isfinite, K_phy) && all(isfinite, K_tip) || throw(ArgumentError(
        "exact-pair kernels must be finite."))
    maximum(abs, K_phy - transpose(K_phy)) <= 1e-8 || throw(ArgumentError(
        "the phy kernel must be symmetric."))
    maximum(abs, K_tip - transpose(K_tip)) <= 1e-8 || throw(ArgumentError(
        "the tip kernel must be symmetric."))
    all(u -> 1 <= u <= n_unit, unit_id) || throw(ArgumentError(
        "unit_id entries must lie in 1:n_unit."))
    n_trait = maximum(trait_id)
    n_trait >= 1 || throw(ArgumentError("trait_id must be positive."))
    all(t -> 1 <= t <= n_trait, trait_id) || throw(ArgumentError(
        "trait_id entries must lie in 1:n_trait."))
    seen = Set{Tuple{Int,Int}}()
    for i in 1:n
        key = (Int(unit_id[i]), Int(trait_id[i]))
        key in seen && throw(ArgumentError(
            "the exact marginal Gaussian route requires at most one observation per unit-trait cell."))
        push!(seen, key)
    end
    if V !== nothing
        size(V, 1) == n && size(V, 2) == n || throw(ArgumentError(
            "known_V must be n × n on the observed records (got $(size(V, 1)) × $(size(V, 2)))."))
        all(isfinite, V) || throw(ArgumentError("known_V must be finite."))
        maximum(abs, V - transpose(V)) <= 1e-8 || throw(ArgumentError(
            "known_V must be symmetric for the exact Gaussian route."))
        vals = eigvals(Symmetric(Matrix{Float64}(V)))
        tol = 1e-10 * max(1.0, maximum(abs, diag(V)))
        minimum(vals) < -tol && throw(ArgumentError(
            "known_V must be positive semidefinite for the exact Gaussian route."))
    end
    X64 = Matrix{Float64}(X)
    rank(X64) == q || throw(ArgumentError(
        "X must have full column rank so the trait intercepts (and any extra columns) are identified."))
    return n, q, n_trait, X64, collect(Float64, y)
end

"""
    _fit_gaussian_exact_pair(y, X, unit_id, trait_id, K_phy, K_tip, V, marker::MetaVTerm)
    _fit_gaussian_exact_pair(y, X, unit_id, trait_id, K_phy, K_tip)

Internal ML fit of gllvmTMB's `known_sigma_eps == 0` exact paired-kernel
route. The observation SD is fixed at 0 and is not estimated. Each kernel
is rank 1. `ψ` is the per-trait unique variance on that kernel (phy then
tip). When `V` and `marker` are supplied, `V` is added without the Laplace
`1e-8` ridge.

Not exported. The return has `beta`, `se_beta`, `theta`, `se_theta`,
`psi`, `se_psi`, `sigma_eps` (always 0), `loglik`, `converged`, and
`marker_type`.
"""
function _fit_gaussian_exact_pair(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        unit_id::AbstractVector{<:Integer}, trait_id::AbstractVector{<:Integer},
        K_phy::AbstractMatrix{<:Real}, K_tip::AbstractMatrix{<:Real},
        V::AbstractMatrix{<:Real}, marker::MetaVTerm)
    marker.type == "exact" || throw(ArgumentError(
        "exact-pair known-V fit supports meta_V type \"exact\" only; got \"$(marker.type)\"."))
    return _fit_gaussian_exact_pair(y, X, unit_id, trait_id, K_phy, K_tip, V)
end

function _fit_gaussian_exact_pair(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        unit_id::AbstractVector{<:Integer}, trait_id::AbstractVector{<:Integer},
        K_phy::AbstractMatrix{<:Real}, K_tip::AbstractMatrix{<:Real},
        V::Union{Nothing,AbstractMatrix{<:Real}}=nothing)
    n, q, n_trait, X64, y64 = _exact_pair_layout(y, X, unit_id, trait_id, K_phy, K_tip, V)
    K1 = Matrix{Float64}(K_phy)
    K2 = Matrix{Float64}(K_tip)
    V64 = V === nothing ? nothing : Matrix{Float64}(V)
    uid = Int[Int(u) for u in unit_id]
    tid = Int[Int(t) for t in trait_id]
    # gllvmTMB: b_fix from lm.fit(X, y); each rank-1 loading starts at
    # (0.5, 0, …); each Psi variance starts at 0.1.
    beta0 = X64 \ y64
    theta0 = zeros(2 * n_trait)
    theta0[1] = 0.5
    theta0[n_trait + 1] = 0.5
    logpsi0 = fill(log(0.1), 2 * n_trait)
    raw0 = vcat(beta0, theta0, logpsi0)
    objective = function (raw)
        beta = view(raw, 1:q)
        theta = view(raw, q + 1:q + 2n_trait)
        psi = exp.(view(raw, q + 2n_trait + 1:length(raw)))
        return _exact_pair_marginal_nll(beta, theta, psi, y64, X64, uid, tid, K1, K2, V64)
    end
    opt = optimize(objective, raw0, LBFGS(),
        Optim.Options(g_tol=1e-8, iterations=400, x_abstol=1e-12, f_abstol=1e-14);
        autodiff=:forward)
    raw = collect(Float64, Optim.minimizer(opt))
    beta = raw[1:q]
    theta = raw[q + 1:q + 2n_trait]
    psi = exp.(raw[q + 2n_trait + 1:end])
    natural = vcat(beta, theta, psi)
    nll_natural = p -> _exact_pair_marginal_nll(
        view(p, 1:q), view(p, q + 1:q + 2n_trait), view(p, q + 2n_trait + 1:length(p)),
        y64, X64, uid, tid, K1, K2, V64)
    nll = nll_natural(natural)
    H = ForwardDiff.hessian(nll_natural, natural)
    pd = isposdef(Symmetric(H))
    se = pd ? sqrt.(diag(inv(Symmetric(H)))) : fill(NaN, length(natural))
    marker_type = V64 === nothing ? "exact" : "exact"
    return (
        beta = beta,
        se_beta = se[1:q],
        theta = theta,
        se_theta = se[q + 1:q + 2n_trait],
        psi = psi,
        se_psi = se[q + 2n_trait + 1:end],
        sigma_eps = 0.0,
        loglik = -nll,
        converged = Optim.converged(opt) && pd && isfinite(nll) && all(psi .> 0),
        marker_type = marker_type,
    )
end
