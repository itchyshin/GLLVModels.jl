# Restricted maximum likelihood (REML) for the Gaussian GLLVM.
#
# REML estimates the variance components after integrating out the fixed effects β
# under a flat prior, removing the downward bias ML has in the variance components
# from estimating β. For y_i ~ N(X_i β, Σ_y(θ_v)):
#
#   ℓ_REML(θ_v) = ℓ_ML(β̂_GLS(θ_v), θ_v) + (q/2)·log(2π) − ½·logdet(M),
#   M  = Σ_i X_iᵀ Σ_y⁻¹ X_i  (q×q),   β̂_GLS = M⁻¹ Σ_i X_iᵀ Σ_y⁻¹ y_i.
#
# The Σ_y⁻¹ solves reuse the SAME Woodbury factorisation as the marginal
# (Σ_y = Λ_B Λ_Bᵀ + Λ_W Λ_Wᵀ + diag(d_total)); ℓ_ML at β̂ reuses `gaussian_marginal_loglik`
# UNCHANGED. AD-clean (ForwardDiff flows through the Cholesky / solves), and by the
# envelope theorem the gradient through β̂ is correct (∂ℓ_ML/∂β = 0 at β̂_GLS).
#
# Scope: the non-phylogenetic Gaussian path (Λ_B + diagonal, optional Λ_W / σ²_B /
# σ²_W) with fixed effects X. REML is for the GAUSSIAN family only (maintainer
# directive); non-Gaussian fits stay ML.

# Per-trait diagonal d_total[t] = σ_eps² + σ²_B[t] + σ²_W[t]. The W tier is
# not part of it: Λ_W enters with its full Λ_W Λ_W' block (issue #135).
function _gaussian_d_total(p::Integer, σ²::Real, T::Type, σ²_B, σ²_W)
    d = fill(convert(T, σ²), p)
    σ²_B !== nothing && (d .+= σ²_B)
    σ²_W !== nothing && (d .+= σ²_W)
    return d
end

"""
    _gaussian_gls(y, X, Λ_B, σ_eps; Λ_W, σ²_B, σ²_W) -> (β̂, logdet_M)

GLS fixed-effect estimate `β̂ = M⁻¹ Σ_i X_iᵀ Σ_y⁻¹ y_i` and `logdet(M)` with
`M = Σ_i X_iᵀ Σ_y⁻¹ X_i`, using the non-phylo Woodbury solve for `Σ_y⁻¹`. `X` is
`p×n×q`. AD-friendly.
"""
function _gaussian_gls(y::AbstractMatrix, X::AbstractArray{<:Real, 3},
        Λ_B::AbstractMatrix, σ_eps::Real;
        Λ_W = nothing, σ²_B = nothing, σ²_W = nothing)
    p, n = size(y); q = size(X, 3)
    T = promote_type(eltype(y), eltype(Λ_B), eltype(X), typeof(σ_eps^2))
    d_total = _gaussian_d_total(p, σ_eps^2, T, σ²_B, σ²_W)
    d_inv = one(T) ./ d_total
    # Λ = hcat(Λ_B, Λ_W): the W tier carries its full cross-trait block (issue #135).
    Λ_U = Λ_W === nothing ? Λ_B : hcat(Λ_B, Λ_W)
    DinvΛ = d_inv .* Λ_U
    cA = cholesky(Symmetric(I + Λ_U' * DinvΛ))            # K×K Woodbury core
    # Σ_y⁻¹ V = D⁻¹V − D⁻¹Λ (I + Λ'D⁻¹Λ)⁻¹ Λ'D⁻¹V
    Sinv = V -> begin
        DV = d_inv .* V
        DV .- DinvΛ * (cA \ (Λ_U' * DV))
    end
    M = zeros(T, q, q)
    vrhs = zeros(T, q)
    @inbounds for i in 1:n
        Xi = Matrix{T}(@view X[:, i, :])                 # p×q
        SXi = Sinv(Xi)                                    # p×q
        M .+= Xi' * SXi
        vrhs .+= Xi' * Sinv(Vector{T}(@view y[:, i]))     # q
    end
    cM = cholesky(Symmetric(M))
    return cM \ vrhs, logdet(cM)
end

"""
    gaussian_reml_loglik(y, X, Λ_B, σ_eps; Λ_W, σ²_B, σ²_W) -> Real

REML log-likelihood of the variance components for a Gaussian GLLVM with fixed
effects `X` (`p×n×q`): the ML marginal at the GLS `β̂` plus the restricted-likelihood
adjustment `(q/2)log(2π) − ½logdet(Σ_i X_iᵀΣ_y⁻¹X_i)`. Reuses
[`gaussian_marginal_loglik`](@ref) for the ML part. Non-phylo path only.
"""
function gaussian_reml_loglik(y::AbstractMatrix, X::AbstractArray{<:Real, 3},
        Λ_B::AbstractMatrix, σ_eps::Real;
        Λ_W = nothing, σ²_B = nothing, σ²_W = nothing)
    q = size(X, 3)
    β̂, logdet_M = _gaussian_gls(y, X, Λ_B, σ_eps; Λ_W = Λ_W, σ²_B = σ²_B, σ²_W = σ²_W)
    ll_ml = gaussian_marginal_loglik(y, Λ_B, σ_eps; X = X, β = β̂,
                                     Λ_W = Λ_W, σ²_B = σ²_B, σ²_W = σ²_W)
    T = typeof(ll_ml)
    return ll_ml + convert(T, q / 2) * log(convert(T, 2π)) - convert(T, 0.5) * logdet_M
end

# ---------------------------------------------------------------------------
# Focused REML fit driver (J1/J2-A: Λ_B + σ_eps + fixed effects X).
# ---------------------------------------------------------------------------

"""
    GaussianREMLFit

Result of [`fit_gaussian_reml`](@ref): GLS fixed effects `β` (length q), loadings `Λ`
(p×K), residual SD `σ_eps`, the maximised `reml_loglik` (REML criterion), `converged`,
`iterations`.
"""
struct GaussianREMLFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    σ_eps::Float64
    reml_loglik::Float64
    converged::Bool
    iterations::Int
end

function Base.show(io::IO, f::GaussianREMLFit)
    p, K = size(f.Λ)
    print(io, "GaussianREMLFit(p=", p, ", K=", K, ", q=", length(f.β),
          ", σ_eps=", round(f.σ_eps; sigdigits = 4),
          ", reml_loglik=", round(f.reml_loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_gaussian_reml(y, X; K, g_tol=1e-6, iterations=500) -> GaussianREMLFit

Fit a Gaussian GLLVM by REML over `[vec(Λ); log σ_eps]` (the fixed effects `β` are
profiled out via GLS each step, so they are not optimised parameters). `y` is `p×n`;
`X` the `p×n×q` fixed-effect design (include an intercept column to REML-adjust for
trait means). Warm start = OLS `β` → PPCA on the residuals. MoreThuente line search.
"""
function fit_gaussian_reml(y::AbstractMatrix, X::AbstractArray{<:Real, 3}; mask = nothing, K::Integer,
        g_tol::Real = 1e-6, iterations::Integer = 500)
    _refuse_mask_route("fit_gaussian_reml", mask)
    _refuse_missing_gaussian_reml("fit_gaussian_reml", y)
    p, n = size(y)
    K ≥ 1 || throw(ArgumentError("K must be ≥ 1; got $K"))
    K < p || throw(ArgumentError("need K < p; got K=$K, p=$p"))
    size(X, 1) == p && size(X, 2) == n || throw(DimensionMismatch("X must be p×n×q"))
    q = size(X, 3)
    rr = rr_theta_len(p, K)

    # warm start: OLS β, PPCA on residuals
    M_ols = zeros(q, q); v_ols = zeros(q)
    @inbounds for s in 1:n
        Xs = @view X[:, s, :]
        M_ols .+= Xs' * Xs
        v_ols .+= Xs' * @view(y[:, s])
    end
    β_ols = M_ols \ v_ols
    yres = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        μ = 0.0
        for k in 1:q
            μ += X[t, s, k] * β_ols[k]
        end
        yres[t, s] = y[t, s] - μ
    end
    Λ0, σ0 = ppca_init(yres, K)
    θ0 = vcat(pack_lambda(Λ0), log(σ0))

    nll = θ -> -gaussian_reml_loglik(y, X, unpack_lambda(θ[1:rr], p, K), exp(θ[rr + 1]))
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.MoreThuente())
    res = Optim.optimize(nll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations); autodiff = :forward)
    θ̂ = Optim.minimizer(res)
    Λ̂ = unpack_lambda(θ̂[1:rr], p, K)
    σ̂ = exp(θ̂[rr + 1])
    β̂, _ = _gaussian_gls(y, X, Λ̂, σ̂)
    rll, conv, iters = _fit_verdict(res)
    if conv && _log_scale_collapsed(nll, θ̂, rr + 1, p * n; floor = 1e-6 * std(vec(y)))
        @warn "fit_gaussian_reml: the residual scale σ_eps ran towards zero (σ_eps = $(σ̂)) and the REML log-likelihood was still rising when the optimiser stopped. The responses leave no residual for σ_eps to describe (for example one site), so the likelihood has no maximum and the reported reml_loglik is not one. The fit is reported as not converged."
        conv = false
    end
    return GaussianREMLFit(collect(Float64, β̂), Λ̂, σ̂, rll, conv, iters)
end

# Is a fit sitting on the scale → 0 ray rather than at a stationary point? Central
# difference of the fitter's own objective in log scale `θ̂[i]` (i in `iσ`), every other
# parameter held at the estimate. For a cell with standardised residual z the Gaussian or
# log-normal conditional gives ∂(−log f)/∂ log σ = 1 − z²: one when the residual is zero,
# so a scale collapsing onto reproduced responses scores about its number of cells
# (`ncell`, one count per index of `iσ`, or one count for all), while the scores of a
# real optimum are zero. Half a unit per cell separates the two with a wide margin. A
# neighbour the objective cannot evaluate leaves that scale alone. The score is not
# readable once the scale is at the edge of what the objective can represent (it is zero
# when the objective returns its failure plateau, and arbitrary when the scale and the
# loadings collapse together, as REML does at one site), so a scale below `floor` counts as
# collapsed without it. A scale at or above `gate` is not read at all: the extra objective
# calls are skipped, which keeps the fit's own warm-start state untouched on ordinary fits.
function _log_scale_collapsed(negll, θ̂::AbstractVector, iσ, ncell; h::Real = 1e-4, floor::Real = 0.0,
                              gate::Real = Inf)
    for (m, i) in enumerate(iσ)
        exp(θ̂[i]) < floor && return true
        exp(θ̂[i]) >= gate && continue
        θp = copy(θ̂); θp[i] += h
        θm = copy(θ̂); θm[i] -= h
        fp = negll(θp); fm = negll(θm)
        (isfinite(fp) && isfinite(fm)) || continue
        (fp - fm) / (2h) > 0.5 * (ncell isa Integer ? ncell : ncell[m]) && return true
    end
    return false
end
