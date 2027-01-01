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
    # float(...): all-integer arguments must not make T an Int (InexactError below).
    T = float(promote_type(eltype(y), eltype(Λ_B), eltype(X), typeof(σ_eps^2)))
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

`algorithm` is the search that produced the result: `:lbfgs`, `:ai_reml` or `:closed_form`.
`fallback_used` is `true` when `:ai_reml` was requested but L-BFGS had to finish the fit.
"""
struct GaussianREMLFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    σ_eps::Float64
    reml_loglik::Float64
    converged::Bool
    iterations::Int
    algorithm::Symbol
    fallback_used::Bool
end

GaussianREMLFit(β, Λ, σ_eps, reml_loglik, converged, iterations) =
    GaussianREMLFit(β, Λ, σ_eps, reml_loglik, converged, iterations, :lbfgs, false)

function Base.show(io::IO, f::GaussianREMLFit)
    p, K = size(f.Λ)
    print(io, "GaussianREMLFit(p=", p, ", K=", K, ", q=", length(f.β),
          ", σ_eps=", round(f.σ_eps; sigdigits = 4),
          ", reml_loglik=", round(f.reml_loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

# ---------------------------------------------------------------------------
# Analytic Woodbury value & gradient for the non-phylo Gaussian REML fit
# (issue #2172).
#
# With Σ = Λ Λᵀ + σ² I_p (σ = exp(η), σ² = exp(2η)),
#      M = Σ_i X_iᵀ Σ⁻¹ X_i,  β̂ = M⁻¹ Σ_i X_iᵀ Σ⁻¹ y_i,  r_i = y_i − X_i β̂:
#
#   f(Λ, η) = −ℓ_REML = ½ [(np − q) log(2π) + n log|Σ| + log|M| + Σ_i r_iᵀ Σ⁻¹ r_i].
#
# By the envelope theorem (∂/∂β [Σ_i r_iᵀ Σ⁻¹ r_i] = 0 at β̂_GLS), the
# differential with respect to a symmetric dΣ is
#
#   df = tr(G_Σ dΣ),   G_Σ = ½ (n Σ⁻¹ − H − U Uᵀ),
#
# where U = Σ⁻¹ R (p×n) and H = Σ_i (Σ⁻¹ X_i) M⁻¹ (Σ⁻¹ X_i)ᵀ = Σ_i W_iᵀ W_i
# with W_i = L_M⁻¹ P_iᵀ (P_i = Σ⁻¹ X_i, M = L_M L_Mᵀ). Chaining through
# dΣ = (dΛ) Λᵀ + Λ (dΛ)ᵀ + 2 σ² I_p dη gives
#
#   G_Λ = 2 G_Σ Λ = n Q − U (Rᵀ Q) − Σ_i W_iᵀ (L_M⁻¹ X_iᵀ Q),   Q = Σ⁻¹ Λ = σ⁻² Λ A_K⁻¹,
#   g_η = 2 σ² tr(G_Σ) = n ((p − K) + tr(A_K⁻¹)) − σ² (‖W‖_F² + ‖U‖_F²),
#
# where A_K = I_K + σ⁻² Λᵀ Λ = U_Aᵀ U_A so tr(A_K⁻¹) = ‖U_A⁻¹‖_F².
# Every term is evaluated in Woodbury form without forming a p×p Σ or H.
# ---------------------------------------------------------------------------

function _pack_reml_design(X::AbstractArray{<:Real, 3}, ::Type{T}) where {T <: AbstractFloat}
    p, n, q = size(X)
    X_mat = Matrix{T}(undef, p, q * n)
    @inbounds for i in 1:n
        offset = (i - 1) * q
        for k in 1:q, t in 1:p
            X_mat[t, offset + k] = convert(T, X[t, i, k])
        end
    end
    return X_mat
end

function _gaussian_reml_fg!(F, G, θ::AbstractVector, y::AbstractMatrix,
        X_mat::AbstractMatrix, p::Int, K::Int, q::Int)
    rr = rr_theta_len(p, K)
    T = float(promote_type(eltype(y), eltype(X_mat), eltype(θ)))
    n = size(y, 2)
    η = convert(T, θ[rr + 1])
    σ² = exp(convert(T, 2) * η)
    d_inv = exp(convert(T, -2) * η)
    if !isfinite(η) || !isfinite(σ²) || σ² == zero(T) || !isfinite(d_inv) || d_inv == zero(T)
        G !== nothing && fill!(G, convert(eltype(G), NaN))
        return F === nothing ? nothing : convert(T, Inf)
    end

    θΛ = @view θ[1:rr]
    Λ = unpack_lambda(eltype(θΛ) === T ? θΛ : Vector{T}(θΛ), p, K)
    DinvΛ = d_inv .* Λ                                    # p×K
    A_K = Matrix{T}(I, K, K)
    mul!(A_K, Λ', DinvΛ, one(T), one(T))                  # K×K
    if !all(isfinite, A_K)
        G !== nothing && fill!(G, convert(eltype(G), NaN))
        return F === nothing ? nothing : convert(T, Inf)
    end
    cA = cholesky(Symmetric(A_K); check = false)
    if !issuccess(cA)
        G !== nothing && fill!(G, convert(eltype(G), NaN))
        return F === nothing ? nothing : convert(T, Inf)
    end

    yT = eltype(y) === T ? y : Matrix{T}(y)
    XT = eltype(X_mat) === T ? X_mat : Matrix{T}(X_mat)

    if q > 0
        DinvX = d_inv .* XT                               # p×(q*n)
        P = DinvX .- DinvΛ * (cA \ (Λ' * DinvX))          # Σ⁻¹ X, p×(q*n)
        M = zeros(T, q, q)
        vrhs = zeros(T, q)
        @inbounds for i in 1:n
            cols = ((i - 1) * q + 1):(i * q)
            Xi = @view XT[:, cols]
            Pi = @view P[:, cols]
            mul!(M, Xi', Pi, one(T), one(T))
            mul!(vrhs, Pi', @view(yT[:, i]), one(T), one(T))
        end
        if !all(isfinite, M)
            G !== nothing && fill!(G, convert(eltype(G), NaN))
            return F === nothing ? nothing : convert(T, Inf)
        end
        cM = cholesky(Symmetric(M); check = false)
        if !issuccess(cM)
            G !== nothing && fill!(G, convert(eltype(G), NaN))
            return F === nothing ? nothing : convert(T, Inf)
        end
        logdet_M = logdet(cM)
        β̂ = cM \ vrhs
        R = copy(yT)
        @inbounds for i in 1:n
            cols = ((i - 1) * q + 1):(i * q)
            mul!(@view(R[:, i]), @view(XT[:, cols]), β̂, -one(T), one(T))
        end
    else
        P = XT
        cM = nothing
        logdet_M = zero(T)
        R = yT
    end

    DinvR = d_inv .* R                                    # p×n
    U = DinvR .- DinvΛ * (cA \ (Λ' * DinvR))              # Σ⁻¹ R, p×n

    f = nothing
    if F !== nothing
        logdet_Σ = convert(T, 2 * p) * η + logdet(cA)
        quad = dot(R, U)
        f = convert(T, 0.5) * (convert(T, n * p - q) * log(convert(T, 2π)) +
                               convert(T, n) * logdet_Σ + logdet_M + quad)
    end

    if G !== nothing
        UA_inv = cA.U \ Matrix{T}(I, K, K)
        tr_Ainv = sum(abs2, UA_inv)
        Q = Matrix{T}(transpose(cA \ Matrix{T}(transpose(DinvΛ)))) # Σ⁻¹ Λ, p×K

        GΛ = convert(T, n) .* Q
        mul!(GΛ, U, R' * Q, -one(T), one(T))
        tr_UUt = sum(abs2, U)

        tr_H = zero(T)
        if q > 0
            W_buf = Matrix{T}(undef, q, p)
            XtQ = Matrix{T}(undef, q, K)
            c_buf = Matrix{T}(undef, q, K)
            @inbounds for i in 1:n
                cols = ((i - 1) * q + 1):(i * q)
                Xi = @view XT[:, cols]
                Pi = @view P[:, cols]
                transpose!(W_buf, Pi)
                ldiv!(cM.L, W_buf)
                tr_H += sum(abs2, W_buf)
                mul!(XtQ, Xi', Q)
                copyto!(c_buf, XtQ)
                ldiv!(cM.L, c_buf)
                mul!(GΛ, W_buf', c_buf, -one(T), one(T))
            end
        end

        g_eta = convert(T, n) * (convert(T, p - K) + tr_Ainv) - σ² * (tr_H + tr_UUt)
        @inbounds for k in 1:K
            G[k] = GΛ[k, k]
        end
        @inbounds for k in 1:K
            for i in (k + 1):p
                G[_lower_index(p, K, i, k)] = GΛ[i, k]
            end
        end
        G[rr + 1] = g_eta
    end

    return f
end

function _gaussian_reml_negloglik_and_grad!(G::AbstractVector, y::AbstractMatrix,
        X::AbstractArray{<:Real, 3}, θ::AbstractVector, p::Integer, K::Integer)
    T = float(promote_type(eltype(y), eltype(X), eltype(θ)))
    X_mat = _pack_reml_design(X, T)
    return _gaussian_reml_fg!(zero(T), G, θ, y, X_mat, Int(p), Int(K), size(X, 3))
end

"""
    fit_gaussian_reml(y, X; K, algorithm=:ai_reml, g_tol=1e-6, iterations=500) -> GaussianREMLFit

Fit a Gaussian GLLVM by REML over `[vec(Λ); log σ_eps]` (the fixed effects `β` are
profiled out via GLS each step, so they are not optimised parameters). `y` is `p×n`;
`X` the `p×n×q` fixed-effect design (include an intercept column to REML-adjust for
trait means). Warm start = OLS `β` → PPCA on the residuals.

`algorithm` chooses how the REML criterion is maximised, not what is estimated. Both searches
find a local maximum; with few sites there can be several.

- `:ai_reml` (default): average-information REML. Steps use the average of the observed and expected
  information. If every trait has its own coefficients for the same site-level design (for
  example trait intercepts only), the optimum has a closed form and no search is run. If the
  search cannot finish, L-BFGS takes over and `fallback_used` records it; if that fails too,
  or the likelihood has no maximum, `converged` is `false`, and `reml_loglik` can then be
  `-Inf` and `β` `NaN`. `iterations` limits both searches together, with at most 100 AI-REML
  steps; the closed form ignores it. `g_tol` applies only to the fallback. Convergence means a
  predicted gain in log-likelihood of at most `1e-9` (`1e-14` times the log-likelihood if that
  is larger) at a point that is not a saddle. Traits on very different scales (a factor of 1000
  or more) are slow and may not converge.
- `:lbfgs`: L-BFGS with a HagerZhang line search and the analytic gradient.
"""
function fit_gaussian_reml(y::AbstractMatrix, X::AbstractArray{<:Real, 3}; mask = nothing, K::Integer,
        algorithm::Symbol = :ai_reml, g_tol::Real = 1e-6, iterations::Integer = 500)
    algorithm in (:lbfgs, :ai_reml) || throw(ArgumentError(
        "fit_gaussian_reml: algorithm must be :lbfgs or :ai_reml; got :$algorithm"))
    _refuse_mask_route("fit_gaussian_reml", mask)
    y = _complete_response("fit_gaussian_reml", y)
    p, n = size(y)
    K ≥ 1 || throw(ArgumentError("K must be ≥ 1; got $K"))
    K < p || throw(ArgumentError("need K < p; got K=$K, p=$p"))
    size(X, 1) == p && size(X, 2) == n || throw(DimensionMismatch("X must be p×n×q"))
    q = size(X, 3)
    # Design checks. A column that is constant twice over, duplicated or a combination
    # of the others makes `Σ XᵀV⁻¹X` singular: the OLS start then threw a raw
    # `SingularException`, or the REML term `log det(Σ XᵀV⁻¹X)` a raw `PosDefException`.
    # With as many coefficients as responses there are no error contrasts left: the
    # restricted likelihood is the constant 0 and the fit reported it as converged.
    all(isfinite, X) || throw(ArgumentError(
        "fit_gaussian_reml: X must contain only finite values"))
    q < p * n || throw(ArgumentError(
        "fit_gaussian_reml: REML needs more responses than fixed-effect coefficients " *
        "(got q = $q coefficients for p*n = $(p * n) responses), so no error contrasts are left."))
    if q > 0
        design_rank = rank(reshape(Array{Float64, 3}(X), p * n, q))
        design_rank == q || throw(ArgumentError(
            "fit_gaussian_reml: X must have full column rank (its $q columns have rank " *
            "$design_rank); drop the constant, duplicated or collinear column(s)."))
    end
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
    if algorithm === :ai_reml
        # Unit residual scale, so damping and tolerances do not depend on the units of y.
        s = sqrt(sum(abs2, yres) / length(yres))
        (isfinite(s) && s > 0) || (s = 1.0)
        Λs, σs = ppca_init(yres ./ s, K)
        a = _aireml_fit(Matrix{Float64}(y) ./ s, X, _pack_reml_design(X, Float64), Int(K),
            vcat(pack_lambda(Λs), log(σs)); g_tol = g_tol, iterations = iterations)
        Λ̂ = unpack_lambda(a.θ[1:rr], p, K) .* s
        σ̂ = exp(a.θ[rr + 1]) * s
        ok = a.converged
        β̂ = try
            collect(Float64, _gaussian_gls(y, X, Λ̂, σ̂)[1])
        catch e
            e isa PosDefException || rethrow()
            ok = false
            fill(NaN, q)
        end
        return GaussianREMLFit(β̂, Λ̂, σ̂, -a.f - (p * n - q) * log(s), ok, a.steps, a.algorithm, a.fallback_used)
    end
    Λ0, σ0 = ppca_init(yres, K)
    θ0 = vcat(pack_lambda(Λ0), log(σ0))

    y_f = y isa Matrix{Float64} ? y : Matrix{Float64}(y)
    X_mat = _pack_reml_design(X, Float64)
    fg!(F, G, θ) = _gaussian_reml_fg!(F, G, θ, y_f, X_mat, p, K, q)
    # HagerZhang: MoreThuente's unscaled first step can leave the region where the criterion
    # is finite; it then returned to the start, and "no change" was reported as converged.
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.HagerZhang())
    nll(θ) = fg!(0.0, nothing, θ)
    θ̂, verdict = try
        res = Optim.optimize(Optim.only_fg!(fg!), θ0, ls,
                             Optim.Options(g_tol = g_tol, iterations = iterations))
        Optim.minimizer(res), _fit_verdict(res, nll)
    catch e
        # The line search asserts finite values, which an unbounded criterion breaks.
        e isa InterruptException && rethrow()
        θ0, _fit_verdict(nll(θ0), false, 0)
    end
    Λ̂ = unpack_lambda(θ̂[1:rr], p, K)
    σ̂ = exp(θ̂[rr + 1])
    β̂, _ = _gaussian_gls(y, X, Λ̂, σ̂)
    rll, conv, iters = verdict
    if conv && _log_scale_collapsed(nll, θ̂, rr + 1, p * n; floor = 1e-6 * std(vec(y)))
        @warn "fit_gaussian_reml: the residual scale σ_eps ran towards zero (σ_eps = $(σ̂)) and the REML log-likelihood was still rising when the optimiser stopped. The responses leave no residual for σ_eps to describe (for example one site), so the likelihood has no maximum and the reported reml_loglik is not one. The fit is reported as not converged."
        conv = false
    end
    return GaussianREMLFit(collect(Float64, β̂), Λ̂, σ̂, rll, conv, iters)
end

# Is the `:lbfgs` search on the σ → 0 ray rather than at a stationary point? On that ray
# ∂(−log f)/∂ log σ is about one per cell, and it is zero at a real optimum; half a unit per
# cell (`ncell` cells) is the cut. The score is not readable once σ is at the edge of what
# the objective can represent, so σ below `floor` counts as collapsed without it. A
# neighbour the objective cannot evaluate leaves the verdict alone.
function _log_scale_collapsed(negll, θ̂::AbstractVector, i::Integer, ncell::Integer;
                              h::Real = 1e-4, floor::Real = 0.0)
    exp(θ̂[i]) < floor && return true
    θp = copy(θ̂); θp[i] += h
    θm = copy(θ̂); θm[i] -= h
    fp = negll(θp); fm = negll(θm)
    (isfinite(fp) && isfinite(fm)) || return false
    return (fp - fm) / (2h) > 0.5 * ncell
end
