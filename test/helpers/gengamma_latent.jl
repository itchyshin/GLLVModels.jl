# Unexported latent-variable checks for scorecard row miss_family_gengamma.
#
# REFERENCE-FORMULA. gllvmTMB has no gengamma density (FAM-19, constructor
# only), and fit_gllvm still refuses gengamma(). Nothing here is exported.
#
# Model (log link). Site i has latent z ∈ ℝᴷ, z ~ Normal(0, I). Trait t has
#   η_t = β_t + Λ_t · z,   y_t | z ~ Prentice gengamma(μ = exp(η_t), σ_t, Q_t).
# Λ is p × K lower triangular (entries above the diagonal are zero), and the
# sign of each column is fixed by a non-negative diagonal.
#
# Laplace marginal. For the log link the log-density depends on η only
# through w = Q (log y − η − c) / σ, and
#   ∂η   log f = −(1 − exp(w)) / (Q σ)
#   ∂²η  log f = −exp(w) / σ²
# (for |Q| < 1e-8 the lognormal limit gives z/σ and −1/σ²). The negative
# Hessian of the site log-joint in z is A = I + Λ' D Λ with
# D = diag(exp(w_t) / σ_t²), which is positive definite, so the log-joint is
# strictly concave in z and has one mode. The site marginal is
#   log ∫ exp(Σ_t log f_t) N(z; 0, I) dz ≈ Σ_t log f_t(ẑ) − ½ ẑ'ẑ − ½ log|A|.
#
# Gauss–Hermite for K ≥ 2 is the tensor product of the K = 1 rule in
# gengamma_extensions.jl. It is a different integration rule from Laplace
# and must not be compared with it.

# Value, ∂η, ∂²η of log f at the log-link predictor η. NaN value when
# the cell is outside the density's domain.
function _gengamma_eta_derivs(y::Real, η::Real, σ::Real, Q::Real)
    (y > 0 && σ > 0 && isfinite(η)) || return (NaN, NaN, NaN)
    (1 + σ * Q > 0) || return (NaN, NaN, NaN)
    if abs(Q) < _GENGAMMA_Q0
        z = (log(y) - η + σ^2 / 2) / σ
        lp = gengamma_logpdf(y, exp(η), σ, Q)
        return (lp, z / σ, -inv(σ^2))
    end
    lp = gengamma_logpdf(y, exp(η), σ, Q)
    k = inv(Q^2)
    c = -loggamma(k + σ / Q) + loggamma(k) + log(k) * (σ / Q)
    w = Q * (log(y) - η - c) / σ
    ew = exp(w)
    return (lp, -(1 - ew) / (Q * σ), -ew / σ^2)
end

function _gengamma_laplace_site(y::AbstractVector{<:Real}, Λ::AbstractMatrix{<:Real},
        β::AbstractVector{<:Real}, σ::AbstractVector{<:Real}, Q::AbstractVector{<:Real};
        maxit::Integer = 100, tol::Real = 1e-12)
    p, K = size(Λ)
    z = zeros(Float64, K)
    # log-joint, gradient, and A = -Hessian at z; NaN value if outside domain
    function joint(z)
        s = -0.5 * dot(z, z)
        g = -copy(z)
        A = Matrix{Float64}(I, K, K)
        @inbounds for t in 1:p
            η = β[t] + dot(@view(Λ[t, :]), z)
            lp, d1, d2 = _gengamma_eta_derivs(y[t], η, σ[t], Q[t])
            isfinite(lp) && isfinite(d1) && isfinite(d2) || return (NaN, g, A)
            s += lp
            for a in 1:K
                g[a] += Λ[t, a] * d1
                for b in 1:K
                    A[a, b] -= Λ[t, a] * Λ[t, b] * d2
                end
            end
        end
        return (s, g, A)
    end
    h, g, A = joint(z)
    isfinite(h) || return NaN
    for _ in 1:maxit
        F = cholesky(Symmetric(A); check = false)
        issuccess(F) || return NaN
        step = F \ g
        t = 1.0
        accepted = false
        for _ in 1:60
            zn = z .+ t .* step
            hn, gn, An = joint(zn)
            if isfinite(hn) && hn >= h - 1e-14 * abs(h)
                z, h, g, A = zn, hn, gn, An
                accepted = true
                break
            end
            t /= 2
        end
        accepted || break
        maximum(abs, t .* step) <= tol * (1 + maximum(abs, z)) && break
    end
    F = cholesky(Symmetric(A); check = false)
    issuccess(F) || return NaN
    return h - 0.5 * logdet(F)
end

function _gengamma_lv_args(Y, Λ, β, σ, Q, name)
    p, n = size(Y)
    (p >= 1 && n >= 1) || throw(ArgumentError(
        "$name: Y must have at least one trait and one site"))
    Λm = Λ isa AbstractVector ? reshape(collect(Float64.(Λ)), :, 1) : Matrix{Float64}(Λ)
    size(Λm, 1) == p || throw(DimensionMismatch("$name: Λ must have $p rows"))
    return (Λm, _gengamma_per_trait(β, p, "β"), _gengamma_per_trait(σ, p, "σ"),
            _gengamma_per_trait(Q, p, "Q"))
end

function _gengamma_marginal_loglik_laplace(Y::AbstractMatrix{<:Real}, Λ, β, σ, Q)
    Λm, βv, σv, Qv = _gengamma_lv_args(Y, Λ, β, σ, Q, "_gengamma_marginal_loglik_laplace")
    p, n = size(Y)
    s = 0.0
    y = Vector{Float64}(undef, p)
    for i in 1:n
        @inbounds for t in 1:p
            y[t] = Y[t, i]
        end
        lp = _gengamma_laplace_site(y, Λm, βv, σv, Qv)
        isfinite(lp) || return oftype(s, NaN)
        s += lp
    end
    return s
end

# Tensor-product Gauss–Hermite over K latent dimensions.
function _gengamma_marginal_loglik_gh_k(Y::AbstractMatrix{<:Real}, Λ, β, σ, Q;
        nquad::Integer = 15)
    Λm, βv, σv, Qv = _gengamma_lv_args(Y, Λ, β, σ, Q, "_gengamma_marginal_loglik_gh_k")
    p, n = size(Y)
    K = size(Λm, 2)
    z1, logw1 = _gh_normal_rule(nquad)
    nn = nquad^K
    nodes = Matrix{Float64}(undef, K, nn)
    logw = zeros(Float64, nn)
    for idx in 0:(nn - 1)
        r = idx
        for k in 1:K
            j = r % nquad + 1
            r ÷= nquad
            nodes[k, idx + 1] = z1[j]
            logw[idx + 1] += logw1[j]
        end
    end
    s = 0.0
    acc = Vector{Float64}(undef, nn)
    for i in 1:n
        for m in 1:nn
            a = logw[m]
            for t in 1:p
                η = βv[t]
                for k in 1:K
                    η += Λm[t, k] * nodes[k, m]
                end
                lp = gengamma_logpdf(Y[t, i], exp(η), σv[t], Qv[t])
                isfinite(lp) || return NaN
                a += lp
            end
            acc[m] = a
        end
        s += _logsumexp(acc)
    end
    return s
end

# Packing. θ = [β; free Λ (column-major, lower triangle); log σ; Q unless fixed]
_gengamma_nfree_lambda(p::Integer, K::Integer) = p * K - K * (K - 1) ÷ 2

function _gengamma_unpack_latent(θ::AbstractVector, p::Integer, K::Integer, fixed_Q)
    β = θ[1:p]
    nl = _gengamma_nfree_lambda(p, K)
    Λ = zeros(eltype(θ), p, K)
    pos = p
    for k in 1:K, t in k:p
        pos += 1
        Λ[t, k] = θ[pos]
    end
    pos = p + nl
    σ = exp.(θ[(pos + 1):(pos + p)])
    pos += p
    Q = fixed_Q === nothing ? θ[(pos + 1):(pos + p)] :
        _gengamma_per_trait(fixed_Q, p, "fixed_Q")
    return (β = β, Λ = Λ, σ = σ, Q = Q)
end

function _gengamma_latent_start(Y, K; fixed_Q)
    p = size(Y, 1)
    β0 = log.(vec(mean(Y; dims = 2)))
    λ0 = Float64[]
    for k in 1:K, t in k:p
        push!(λ0, t == k ? 0.4 : 0.1)
    end
    θ0 = vcat(β0, λ0, fill(log(0.5), p))
    fixed_Q === nothing && append!(θ0, fill(0.5, p))
    return θ0
end

function _gengamma_latent_negll(Y, K, fixed_Q)
    p = size(Y, 1)
    return function (θ)
        u = _gengamma_unpack_latent(θ, p, K, fixed_Q)
        ll = _gengamma_marginal_loglik_laplace(Y, u.Λ, u.β, u.σ, u.Q)
        return isfinite(ll) ? -ll : _NLL_SENTINEL
    end
end

# Laplace fit, finite-difference gradients (the Newton inner loop is not
# differentiated). `fixed_Q` pins Q at known values; that removes the flat
# (σ, Q) ridge that a free-Q fit can sit on.
function _fit_gengamma_latent_laplace(Y::AbstractMatrix{<:Real}, K::Integer;
        fixed_Q = nothing, g_tol::Real = 1e-6, iterations::Integer = 500)
    p, n = size(Y)
    (p >= 1 && n >= 1 && K >= 1) || throw(ArgumentError(
        "_fit_gengamma_latent_laplace: need p, n, K >= 1"))
    all(yi -> yi > 0 && isfinite(yi), Y) || throw(ArgumentError(
        "_fit_gengamma_latent_laplace: responses must be finite and positive"))
    negll = _gengamma_latent_negll(Y, K, fixed_Q)
    θ0 = _gengamma_latent_start(Y, K; fixed_Q = fixed_Q)
    res = Optim.optimize(negll, θ0, Optim.BFGS(),
        Optim.Options(g_tol = g_tol, iterations = iterations,
                      x_abstol = 1e-12, f_reltol = 1e-14);
        autodiff = :finite)
    θ̂ = copy(Optim.minimizer(res))
    u = _gengamma_unpack_latent(θ̂, p, K, fixed_Q)
    on_edge = any(t -> !(1 + u.σ[t] * u.Q[t] > 1e-4), 1:p)
    ll, conv, it = _fit_objective_verdict(res, negll;
        relative_gradient_tol = g_tol,
        boundary_check_available = true,
        boundary_params = on_edge ? String["Q"] : String[])
    # Fix each column's sign by a non-negative diagonal loading.
    Λ̂ = copy(u.Λ)
    for k in 1:K
        Λ̂[k, k] < 0 && (Λ̂[:, k] .*= -1)
    end
    return (β = collect(u.β), Λ = Λ̂, σ = collect(u.σ), Q = collect(u.Q),
            loglik = ll, converged = conv, iterations = it, K = K,
            θ = θ̂, fixed_Q = fixed_Q !== nothing)
end

# Richardson-extrapolated central-difference Hessian. Same stencil as the R
# generator, so Julia and R differ only by arithmetic.
function _gengamma_fd_hessian(f, θ::AbstractVector{<:Real}; h::Real = 1e-3)
    m = length(θ)
    function stencil(hh)
        H = zeros(Float64, m, m)
        f0 = f(θ)
        for a in 1:m
            ea = zeros(m); ea[a] = hh
            H[a, a] = (f(θ .+ ea) - 2 * f0 + f(θ .- ea)) / hh^2
            for b in (a + 1):m
                eb = zeros(m); eb[b] = hh
                v = (f(θ .+ ea .+ eb) - f(θ .+ ea .- eb) -
                     f(θ .- ea .+ eb) + f(θ .- ea .- eb)) / (4hh^2)
                H[a, b] = v
                H[b, a] = v
            end
        end
        return H
    end
    H1 = stencil(h)
    H2 = stencil(h / 2)
    return (4 .* H2 .- H1) ./ 3
end

_gengamma_wald_se(H::AbstractMatrix) = sqrt.(diag(inv(Symmetric(H))))

# Wald SEs of one independent trait on θ = (η, log σ, Q), by automatic
# differentiation of the exact negative log-likelihood.
function _gengamma_independent_trait_negll(y::AbstractVector{<:Real}, θ::AbstractVector)
    s = zero(eltype(θ))
    σ = exp(θ[2])
    μ = exp(θ[1])
    for yi in y
        s += gengamma_logpdf(yi, μ, σ, θ[3])
    end
    return -s
end

function _gengamma_independent_se(y::AbstractVector{<:Real}, θ::AbstractVector{<:Real})
    H = ForwardDiff.hessian(t -> _gengamma_independent_trait_negll(y, t), collect(Float64.(θ)))
    return _gengamma_wald_se(H)
end
