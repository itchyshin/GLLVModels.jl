# Average-information search for the Gaussian REML fit (issue #2172).
#
# Same criterion as `fit_gaussian_reml`'s L-BFGS route, a different search. With
# Σ = ΛΛᵀ + σ²I, σ = exp(η), θ = (packed Λ, η), Σ_i = ∂Σ/∂θ_i, U = Σ⁻¹R and f = −ℓ_REML:
#
#   G_Σ   = ½(nΣ⁻¹ − H − UUᵀ),  H = Σ_s P_s M⁻¹ P_sᵀ,  P_s = Σ⁻¹X_s
#   AI_ij = ½[tr(Σ_i UUᵀ Σ_j Σ⁻¹) − c_iᵀM⁻¹c_j],       c_i = Σ_s P_sᵀ Σ_i u_s
#   E_ij  = ½[n tr(Σ⁻¹Σ_iΣ⁻¹Σ_j) − 2tr(HΣ_iΣ⁻¹Σ_j) + tr(M⁻¹M_iM⁻¹M_j)]
#   T_ij  = tr(G_Σ ∂²Σ/∂θ_i∂θ_j)
#
# and ∇²f = 2AI − E + T. Σ is not linear in θ, so the average of observed and expected
# information is AI + ½T, not AI. That average is the step matrix; AI alone is slow for
# loadings. E, which is never negative, replaces it where it is not positive definite, and
# serves the convergence test; ∇²f recognises a saddle.
#
# W_s = P_s L_M⁻ᵀ (M = L_M L_Mᵀ) turns every M⁻¹ into a plain cross-product.

struct _AIREMLProblem
    y::Matrix{Float64}
    X_mat::Matrix{Float64}          # p×(q·n), site blocks of q columns
    p::Int
    n::Int
    q::Int
    K::Int
    rows::Vector{Int}               # packed loading t is Λ[rows[t], cols[t]]
    cols::Vector{Int}
end

function _AIREMLProblem(y::Matrix{Float64}, X_mat::Matrix{Float64}, K::Int, q::Int)
    p, n = size(y)
    r = rr_theta_len(p, K)
    rows = zeros(Int, r)
    cols = zeros(Int, r)
    for k in 1:K
        rows[k] = cols[k] = k
        for i in (k + 1):p
            t = _lower_index(p, K, i, k)
            rows[t] = i
            cols[t] = k
        end
    end
    return _AIREMLProblem(y, X_mat, p, n, q, K, rows, cols)
end

struct _AIREMLState
    θ::Vector{Float64}
    f::Float64
    Λ::Matrix{Float64}
    σ²::Float64
    Σinv::Matrix{Float64}
    U::Matrix{Float64}
    W::Array{Float64, 3}            # p×n×q
end

# One Cholesky of the K×K core and one of M per point; `nothing` when θ is not usable.
function _aireml_state(θ::Vector{Float64}, d::_AIREMLProblem)
    p, n, q, K = d.p, d.n, d.q, d.K
    η = θ[end]
    σ² = exp(2η)
    d_inv = exp(-2η)
    (all(isfinite, θ) && 0 < σ² < Inf && 0 < d_inv < Inf) || return nothing
    Λ = unpack_lambda(θ[1:(end - 1)], p, K)
    A_K = Matrix{Float64}(I, K, K)
    mul!(A_K, Λ', Λ, d_inv, 1.0)
    all(isfinite, A_K) || return nothing
    cA = cholesky(Symmetric(A_K); check = false)
    issuccess(cA) || return nothing
    F = d_inv .* (Λ / cA.U)                                   # Σ⁻¹ = σ⁻²I − FFᵀ
    logdet_M = 0.0
    R = copy(d.y)
    P = zeros(p, 0)
    if q > 0
        P = d_inv .* d.X_mat
        mul!(P, F, F' * d.X_mat, -1.0, 1.0)
        M = zeros(q, q)
        v = zeros(q)
        for s in 1:n
            c = ((s - 1) * q + 1):(s * q)
            mul!(M, view(d.X_mat, :, c)', view(P, :, c), 1.0, 1.0)
            mul!(v, view(P, :, c)', view(d.y, :, s), 1.0, 1.0)
        end
        all(isfinite, M) || return nothing
        cM = cholesky(Symmetric(M); check = false)
        issuccess(cM) || return nothing
        logdet_M = logdet(cM)
        β = cM \ v
        for s in 1:n
            c = ((s - 1) * q + 1):(s * q)
            mul!(view(R, :, s), view(d.X_mat, :, c), β, -1.0, 1.0)
            rdiv!(view(P, :, c), cM.U)
        end
    end
    U = d_inv .* R
    mul!(U, F, F' * R, -1.0, 1.0)
    f = 0.5 * ((n * p - q) * log(2π) + n * (2p * η + logdet(cA)) + logdet_M + dot(R, U))
    isfinite(f) || return nothing
    Σinv = Matrix{Float64}(I, p, p) .* d_inv
    mul!(Σinv, F, F', -1.0, 1.0)
    W = permutedims(reshape(P, p, q, n), (1, 3, 2))
    return _AIREMLState(θ, f, Λ, σ², Σinv, U, W)
end

# A_ij = tr(Σ_i V Σ_j Σ⁻¹) for symmetric V.
function _aireml_gram(V::Matrix{Float64}, st::_AIREMLState, d::_AIREMLProblem)
    Λ, S, σ² = st.Λ, st.Σinv, st.σ²
    B = V * Λ
    Q = S * Λ
    ΛVΛ = Λ' * B
    ΛSΛ = Λ' * Q
    h = S * B .+ V * Q
    r = length(d.rows)
    A = Matrix{Float64}(undef, r + 1, r + 1)
    @inbounds for j in 1:r
        b, l = d.rows[j], d.cols[j]
        for i in j:r
            a, k = d.rows[i], d.cols[i]
            A[i, j] = A[j, i] = B[b, k] * Q[a, l] + ΛVΛ[k, l] * S[a, b] +
                                V[a, b] * ΛSΛ[k, l] + B[a, l] * Q[b, k]
        end
        A[r + 1, j] = A[j, r + 1] = 2σ² * h[b, l]
    end
    A[r + 1, r + 1] = 4σ²^2 * dot(V, S)
    return A
end

# Gradient, AI, ½T, and the pieces E needs.
function _aireml_information(st::_AIREMLState, d::_AIREMLProblem)
    n, q, σ² = d.n, d.q, st.σ²
    r = length(d.rows)
    UUt = st.U * st.U'
    Wm = reshape(st.W, d.p, n * q)
    H = Wm * Wm'
    G_Σ = 0.5 .* (n .* st.Σinv .- H .- UUt)
    GΛ = 2 .* (G_Σ * st.Λ)
    g = Vector{Float64}(undef, r + 1)
    for i in 1:r
        g[i] = GΛ[d.rows[i], d.cols[i]]
    end
    g[r + 1] = 2σ² * tr(G_Σ)
    AI = _aireml_gram(UUt, st, d)
    if q > 0
        UΛ = st.U' * st.Λ
        C = Matrix{Float64}(undef, q, r + 1)
        for j in 1:q
            Wj = view(st.W, :, :, j)
            Z = Wj * UΛ
            mul!(Z, st.U, Wj' * st.Λ, 1.0, 1.0)
            for i in 1:r
                C[j, i] = Z[d.rows[i], d.cols[i]]
            end
            C[j, r + 1] = 2σ² * dot(Wj, st.U)
        end
        mul!(AI, C', C, -1.0, 1.0)
    end
    AI .*= 0.5
    halfT = zeros(r + 1, r + 1)
    @inbounds for j in 1:r, i in 1:r
        d.cols[i] == d.cols[j] && (halfT[i, j] = G_Σ[d.rows[i], d.rows[j]])
    end
    halfT[r + 1, r + 1] = 2σ² * tr(G_Σ)
    return (; g, AI, halfT, G_Σ, H)
end

function _aireml_expected(st::_AIREMLState, H::Matrix{Float64}, d::_AIREMLProblem)
    q, σ² = d.q, st.σ²
    r = length(d.rows)
    E = _aireml_gram(0.5 * d.n .* st.Σinv .- H, st, d)
    q == 0 && return E
    WΛ = [view(st.W, :, :, j)' * st.Λ for j in 1:q]
    D = Matrix{Float64}(undef, (q * (q + 1)) ÷ 2, r + 1)      # L_M⁻¹ M_i L_M⁻ᵀ, lower half
    row = 0
    for m in 1:q, j in m:q
        row += 1
        w = j == m ? 1.0 : sqrt(2.0)
        Z = view(st.W, :, :, j) * WΛ[m]
        mul!(Z, view(st.W, :, :, m), WΛ[j], 1.0, 1.0)
        for i in 1:r
            D[row, i] = w * Z[d.rows[i], d.cols[i]]
        end
        D[row, r + 1] = w * 2σ² * dot(view(st.W, :, :, j), view(st.W, :, :, m))
    end
    return mul!(E, D', D, 0.5, 1.0)
end

function _aireml_damped_cholesky(A::Matrix{Float64}, μ::Float64)
    δ = abs.(diag(A))
    B = copy(A)
    floor_ = 1e-8 * maximum(δ)
    for i in eachindex(δ)
        B[i, i] += μ * δ[i] + floor_
    end
    return cholesky(Symmetric(B); check = false)
end

_aireml_tol(f::Real) = max(1e-9, 1e-14 * abs(f))
_aireml_not_worse(fnew::Real, f::Real) = fnew <= f + 1e-12 * (1 + abs(f))

# Is this point a (local) maximum of the restricted likelihood? The same test for every search.
# Returns (status, θ): :ok, :not_yet, or :escape with a better point to restart from.
function _aireml_verdict(st::_AIREMLState, d::_AIREMLProblem, inf = _aireml_information(st, d))
    E = _aireml_expected(st, inf.H, d)
    cE = _aireml_damped_cholesky(E, 1e-8)
    issuccess(cE) || return :not_yet, st.θ
    0.5 * dot(inf.g, cE \ inf.g) <= _aireml_tol(st.f) || return :not_yet, st.θ
    sv = svd(st.Λ)
    if st.σ² <= 1e-6
        # Is σ determined at all? Cut it tenfold with Σ unchanged along the latent axes. With ν
        # residual contrasts left for σ, a maximum loses about 47ν log-likelihood units; when
        # the likelihood only levels off as σ → 0 there is no maximum and it loses almost none.
        Λlow = sv.U .* sqrt.(sv.S .^ 2 .+ 0.99 * st.σ²)'
        θlow = vcat(pack_lambda(_lower_triangular_loadings(Λlow * sv.Vt)), st.θ[end] - log(10))
        low = _aireml_state(θlow, d)
        low !== nothing && low.f <= st.f + 1 && return :not_yet, st.θ
    end
    lost = findall(sv.S .^ 2 .<= 1e-8 * st.σ²)
    if !isempty(lost)
        # The gradient of a zero column is zero whatever the data say; G_Σ decides. Here
        # tr(G_Σ) = 0 (the log σ equation), so G_Σ has a negative eigenvalue, and the column
        # can improve the fit, unless G_Σ = 0: an exact tie, and then this is the maximum.
        e = eigen(Symmetric(inf.G_Σ))
        e.values[1] >= -1e-7 * d.n / st.σ² && return :ok, st.θ
        for c in (1.0, 0.3, 0.1, 0.03, 0.01, 1e-3)
            Λnew = sv.U .* sv.S'
            Λnew[:, lost[1]] .= c * sqrt(st.σ²) .* e.vectors[:, 1]
            θnew = vcat(pack_lambda(_lower_triangular_loadings(Λnew)), st.θ[end])
            new = _aireml_state(θnew, d)
            new !== nothing && new.f < st.f && return :escape, θnew
        end
        return :not_yet, st.θ
    end
    obs = 2 .* (inf.AI .+ inf.halfT) .- E
    scale = sqrt.(max.(diag(E), 1e-8 * maximum(diag(E))))
    obs ./= scale .* scale'
    issuccess(cholesky(Symmetric(obs + 1e-7I); check = false)) && return :ok, st.θ
    v = eigen(Symmetric(obs), 1:1).vectors[:, 1] ./ scale
    for c in (1.0, 0.3, 0.1, 0.03, 0.01), s in (1, -1)
        θnew = st.θ .+ (s * c * sqrt(d.n)) .* v
        new = _aireml_state(θnew, d)
        new !== nothing && new.f < st.f && return :escape, θnew
    end
    return :not_yet, st.θ
end

# Damped Newton on AI + ½T. status is :ok or :failed.
function _aireml_search(θ0::Vector{Float64}, d::_AIREMLProblem; max_steps::Integer = 100)
    st = _aireml_state(θ0, d)
    st === nothing && return (; θ = θ0, f = Inf, steps = 0, status = :failed)
    μ = 1e-4
    steps = 0
    escapes = 0
    while steps < max_steps
        steps += 1
        inf = _aireml_information(st, d)
        A = inf.AI .+ inf.halfT
        issuccess(_aireml_damped_cholesky(A, μ)) || (A = _aireml_expected(st, inf.H, d))
        new = nothing
        gain = Inf
        while μ < 1e12
            c = _aireml_damped_cholesky(A, μ)
            if issuccess(c)
                step = c \ inf.g
                gain = 0.5 * dot(inf.g, step)
                trial = _aireml_state(st.θ .- step, d)
                if trial !== nothing && _aireml_not_worse(trial.f, st.f)
                    new = trial
                    break
                end
            end
            μ = max(10μ, 1e-4)
        end
        stuck = new === nothing
        if !stuck
            st = new
            μ = max(μ / 10, 1e-10)
        end
        if stuck || (gain <= 1e-6 && μ <= 1e-2)
            status, θ = _aireml_verdict(st, d)
            status === :ok && return (; θ, f = st.f, steps, status)
            if status === :escape && escapes < 5
                escapes += 1
                st = _aireml_state(θ, d)
                μ = 1e-4
            elseif stuck
                break
            end
        end
    end
    return (; θ = st.θ, f = st.f, steps, status = :failed)
end

# Collect a common site-design QR and, for the exact shortcut, the log volume
# of the stacked fixed-effect design. The loose check only screens candidate
# designs. To use the shortcut, compare spans in orthonormal coordinates so
# even a small, nearly collinear column cannot hide a different direction.
function _common_site_design(X::AbstractArray{<:Real, 3}; exact::Bool)
    p, n, q = size(X)
    (q > 0 && q % p == 0) || return nothing
    r = q ÷ p
    owner = [Int[] for _ in 1:p]
    for j in 1:q
        t = findall(t -> any(!iszero, view(X, t, :, j)), 1:p)
        length(t) == 1 || return nothing
        push!(owner[t[1]], j)
    end
    all(o -> length(o) == r, owner) || return nothing
    Z = Matrix{Float64}(X[1, :, owner[1]])
    site_qr = qr(Z)
    log_volume = sum(log ∘ abs, diag(site_qr.R))
    first_volume = log_volume
    for t in 2:p
        Zt = Matrix{Float64}(X[t, :, owner[t]])
        if Zt == Z
            log_volume += first_volume
        elseif exact
            F = qr!(Zt)
            Qt = Matrix(F.Q)
            lmul!(site_qr.Q', Qt)
            norm(view(Qt, (r + 1):n, :)) <= 32eps(Float64) * sqrt(r) || return nothing
            log_volume += sum(log ∘ abs, diag(F.R))
        else
            lmul!(site_qr.Q', Zt)
            norm(view(Zt, (r + 1):n, :)) <= 1e-10 * norm(Zt) || return nothing
        end
    end
    return (; r, site_qr, log_volume)
end

function _common_site_design_rank(X::AbstractArray{<:Real, 3})
    design = _common_site_design(X; exact = false)
    return design === nothing ? 0 : design.r
end

# On a common site span, the ν = n - r orthogonal error contrasts are iid
# N(0, Σ). The flat-prior REML criterion adds log_volume to their NLL for
# the actual fixed-effect parameterisation, including different bases by trait.
function _aireml_contrast_fit(y::Matrix{Float64}, X::AbstractArray{<:Real, 3},
        K::Int, θ0::Vector{Float64})
    p, n = size(y)
    log_volume = 0.0
    Y = y
    if size(X, 3) > 0
        design = _common_site_design(X; exact = true)
        design === nothing && return nothing
        Y = Matrix(transpose(view(design.site_qr.Q' * Matrix(y'), (design.r + 1):n, :)))
        log_volume = design.log_volume
    end
    ν = size(Y, 2)
    F = svd(Y)
    # A rank at most K leaves no positive maximiser for σ². Ignore trailing
    # singular values at the rounding scale of the original data projection.
    resolution = max(p, n) * eps(Float64) * max(F.S[1], norm(y) / sqrt(p))
    if ν <= K || F.S[K + 1] <= resolution
        Λ0 = unpack_lambda(view(θ0, 1:(length(θ0) - 1)), p, K)
        f = log_volume - gaussian_marginal_loglik(Y, Λ0, exp(θ0[end]))
        return (; θ = θ0, f, steps = 0, algorithm = :closed_form, fallback_used = false,
                converged = false)
    end
    # SVD of the contrasts avoids squaring their condition number. The
    # unexplained eigenvalues include p - ν zeros when there are fewer sites
    # than traits. At the optimum the quadratic term is ν * p.
    σ² = sum(abs2, view(F.S, (K + 1):length(F.S))) / (ν * (p - K))
    axes = max.(view(F.S, 1:K) .^ 2 ./ ν, σ²)
    Λ = rotate_to_lower_triangular(view(F.U, :, 1:K) .* sqrt.(axes .- σ²)')
    logdet_Σ = sum(log, axes) + (p - K) * log(σ²)
    f = log_volume + 0.5ν * (p * (1 + log(2π)) + logdet_Σ)
    isfinite(f) || return nothing
    θ = vcat(pack_lambda(Λ), log(σ²) / 2)
    return (; θ, f, steps = 0, algorithm = :closed_form, fallback_used = false,
            converged = true)
end

# `y` and `θ0` are on the unit residual scale. Returns θ and what produced it.
function _aireml_fit(y::Matrix{Float64}, X::AbstractArray{<:Real, 3}, X_mat::Matrix{Float64},
        K::Int, θ0::Vector{Float64}; g_tol::Real, iterations::Integer,
        max_steps::Integer = 100, closed_form::Bool = true)
    p, n = size(y)
    q = size(X, 3)
    if closed_form
        exact_fit = _aireml_contrast_fit(y, X, K, θ0)
        exact_fit !== nothing && return exact_fit
    end
    d = _AIREMLProblem(y, X_mat, K, q)
    a = _aireml_search(θ0, d; max_steps = min(max_steps, iterations))
    if a.status === :ok
        return (; a.θ, a.f, a.steps, algorithm = :ai_reml, fallback_used = false,
                converged = true)
    end
    # HagerZhang: MoreThuente's unscaled first step can jump away, return to the start
    # and be reported as converged.
    fg!(F, G, θ) = _gaussian_reml_fg!(F, G, θ, y, X_mat, p, K, q)
    res = try
        Optim.optimize(Optim.only_fg!(fg!), a.θ,
            Optim.LBFGS(linesearch = Optim.LineSearches.HagerZhang()),
            Optim.Options(g_tol = g_tol, iterations = max(iterations - a.steps, 0)))
    catch e
        # The line search asserts finite values, which an unbounded likelihood breaks.
        e isa InterruptException && rethrow()
        return (; a.θ, a.f, a.steps, algorithm = :ai_reml, fallback_used = true,
                converged = false)
    end
    θ = Optim.minimizer(res)
    st = _aireml_state(θ, d)
    ok = st !== nothing && _aireml_verdict(st, d)[1] === :ok
    return (; θ, f = Optim.minimum(res), steps = a.steps + Optim.iterations(res),
            algorithm = :lbfgs, fallback_used = true, converged = ok)
end
