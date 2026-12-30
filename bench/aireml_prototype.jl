# Throwaway prototype for issue #2172: three curvature matrices for Gaussian REML.
# Not package code. Sigma = Lambda Lambda' + s2 I; theta = (packed Lambda, log s).
# All matrices refer to the NEGATIVE restricted log-likelihood.
using GLLVModels, LinearAlgebra, Random, Optim
const GM = GLLVModels

struct RemlData
    y::Matrix{Float64}
    X::Array{Float64, 3}
    Xmat::Matrix{Float64}
    p::Int; n::Int; q::Int; K::Int
end
function RemlData(y, X, K)
    p, n, q = size(X)
    return RemlData(y, X, GM._pack_reml_design(X, Float64), p, n, q, K)
end

# (row, column) of each packed loading, in packing order.
function packed_index(p, K)
    rows = Vector{Int}(undef, GM.rr_theta_len(p, K)); cols = similar(rows)
    for k in 1:K
        rows[k] = k; cols[k] = k
        for i in (k + 1):p
            t = GM._lower_index(p, K, i, k); rows[t] = i; cols[t] = k
        end
    end
    return rows, cols
end

# tr(Sigma_i V Sigma_j Sinv) for every pair, V symmetric.
function gram(V, S, L, s2, rows, cols)
    B = V * L; Q = S * L
    LVL = L' * B; LSL = L' * Q
    VQ = V * Q; SB = S * B
    r = length(rows)
    A = Matrix{Float64}(undef, r + 1, r + 1)
    @inbounds for j in 1:r
        b, l = rows[j], cols[j]
        @simd for i in 1:r
            a, k = rows[i], cols[i]
            A[i, j] = B[b, k] * Q[a, l] + LVL[k, l] * S[a, b] +
                      V[a, b] * LSL[k, l] + B[a, l] * Q[b, k]
        end
    end
    @inbounds for i in 1:r
        A[i, r + 1] = A[r + 1, i] = 2s2 * (SB[rows[i], cols[i]] + VQ[rows[i], cols[i]])
    end
    A[r + 1, r + 1] = 4s2^2 * dot(V, S)
    return A
end

function pieces(theta, d::RemlData)
    p, n, q, K = d.p, d.n, d.q, d.K
    r = GM.rr_theta_len(p, K)
    L = GM.unpack_lambda(theta[1:r], p, K); s2 = exp(2theta[r + 1])
    cA = cholesky(Symmetric(I + (L' * L) ./ s2))
    S = Matrix(I / s2, p, p) .- (L * (cA \ L')) ./ s2^2
    S = (S .+ S') ./ 2
    P = S * d.Xmat
    M = zeros(q, q); v = zeros(q)
    for i in 1:n
        c = ((i - 1) * q + 1):(i * q)
        mul!(M, view(d.Xmat, :, c)', view(P, :, c), 1.0, 1.0)
        mul!(v, view(P, :, c)', view(d.y, :, i), 1.0, 1.0)
    end
    Minv = q > 0 ? inv(cholesky(Symmetric(M))) : zeros(0, 0)
    beta = Minv * v
    R = copy(d.y)
    for i in 1:n
        R[:, i] .-= view(d.Xmat, :, ((i - 1) * q + 1):(i * q)) * beta
    end
    U = S * R
    Pj = [P[:, j:q:end] for j in 1:q]            # p x n for each coefficient
    H = zeros(p, p)
    for j in 1:q, m in 1:q
        mul!(H, Pj[j], Pj[m]', Minv[j, m], 1.0)
    end
    return (; L, s2, S, U, Pj, Minv, H = (H .+ H') ./ 2, UU = U * U')
end

"All matrices at theta: ai, expected, T (score term), aihalf."
function curvatures(theta, d::RemlData; which = :all)
    rows, cols = packed_index(d.p, d.K); r = length(rows)
    z = pieces(theta, d); (; L, s2, S, U, Pj, Minv, H, UU) = z
    G = 0.5 .* (d.n .* S .- H .- UU)
    PL = [Pt' * L for Pt in Pj]                   # n x K
    out = Dict{Symbol, Matrix{Float64}}()
    if which in (:all, :ai, :aihalf)
        A = 0.5 .* gram(UU, S, L, s2, rows, cols)
        if d.q > 0
            UL = U' * L
            C = Matrix{Float64}(undef, d.q, r + 1)
            for j in 1:d.q
                W = Pj[j] * UL .+ U * PL[j]
                for i in 1:r
                    C[j, i] = W[rows[i], cols[i]]
                end
                C[j, r + 1] = 2s2 * dot(Pj[j], U)
            end
            A .-= 0.5 .* (C' * Minv * C)
        end
        out[:ai] = A
        T = zeros(r + 1, r + 1)
        for j in 1:r, i in 1:r
            cols[i] == cols[j] && (T[i, j] = 2G[rows[i], rows[j]])
        end
        T[r + 1, r + 1] = 4s2 * tr(G)
        out[:T] = T
        out[:aihalf] = A .+ 0.5 .* T
    end
    if which in (:all, :expected)
        E = gram(0.5 * d.n .* S .- H, S, L, s2, rows, cols)
        if d.q > 0
            q = d.q
            F = Matrix{Float64}(undef, q * q, r + 1)   # vec(M_i)
            for m in 1:q, j in 1:q
                W = Pj[j] * PL[m] .+ Pj[m] * PL[j]
                row = (m - 1) * q + j
                for i in 1:r
                    F[row, i] = W[rows[i], cols[i]]
                end
                F[row, r + 1] = 2s2 * dot(Pj[j], Pj[m])
            end
            E .+= 0.5 .* (F' * (kron(Minv, Minv) * F))
        end
        out[:expected] = (E .+ E') ./ 2
    end
    return out
end

fg(theta, g, d) = GM._gaussian_reml_fg!(0.0, g, theta, d.y, d.Xmat, d.p, d.K, d.q)
fonly(theta, d) = GM._gaussian_reml_fg!(0.0, nothing, theta, d.y, d.Xmat, d.p, d.K, d.q)

"Half g' E^-1 g with a small floor: predicted remaining gain, same test for every search."
function predicted_gain(theta, d)
    g = similar(theta); fg(theta, g, d)
    E = curvatures(theta, d; which = :expected)[:expected]
    dE = diag(E); fl = 1e-8 * maximum(dE)
    return 0.5 * dot(g, cholesky(Symmetric(E + Diagonal(1e-8 .* dE .+ fl))) \ g)
end

"Damped Newton with the chosen curvature. Returns theta, f, steps, tries, status."
function newton(theta0, d, kind; tol = 1e-6, maxit = 200, mu0 = 1e-4)
    theta = copy(theta0); g = similar(theta)
    f = fg(theta, g, d); mu = mu0; tries = 0
    for it in 1:maxit
        C = curvatures(theta, d; which = kind)[kind]
        dg = abs.(diag(C)); fl = 1e-8 * maximum(dg)
        accepted = false; gain = NaN
        while mu < 1e12
            tries += 1
            ch = cholesky(Symmetric(C + Diagonal(mu .* dg .+ fl)); check = false)
            if !issuccess(ch)
                mu = max(10mu, 1e-4); continue
            end
            step = ch \ g; gain = 0.5 * dot(g, step)
            new = theta .- step; fnew = fonly(new, d)
            if isfinite(fnew) && fnew <= f + 1e-12 * (1 + abs(f))
                theta = new; accepted = true; mu = max(mu / 10, 1e-10); break
            end
            mu = max(10mu, 1e-4)
        end
        accepted || return (; theta, f, steps = it, tries, status = :no_rise)
        f = fg(theta, g, d)
        gain <= tol && mu <= 1e-2 && return (; theta, f, steps = it, tries, status = :ok)
    end
    return (; theta, f, steps = maxit, tries, status = :cap)
end

function lbfgs(theta0, d; g_tol = 1e-6, iterations = 500)
    fg!(F, G, t) = GM._gaussian_reml_fg!(F, G, t, d.y, d.Xmat, d.p, d.K, d.q)
    res = Optim.optimize(Optim.only_fg!(fg!), theta0,
        Optim.LBFGS(linesearch = Optim.LineSearches.MoreThuente()),
        Optim.Options(g_tol = g_tol, iterations = iterations))
    return (; theta = Optim.minimizer(res), f = Optim.minimum(res),
            steps = Optim.iterations(res), tries = Optim.f_calls(res),
            status = Optim.converged(res) ? :ok : :not_converged)
end

"signal: loading SD (0.6 strong, 0.2 weak); X varies over sites AND traits unless shared."
function simulate(rng, p, n, K, q, signal; shared_design = false)
    L = signal .* randn(rng, p, K)
    if shared_design                              # trait intercepts only
        X = zeros(p, n, p)
        for t in 1:p
            X[t, :, t] .= 1.0
        end
    else
        X = randn(rng, p, n, q); q > 0 && (X[:, :, 1] .= 1.0)
    end
    qq = size(X, 3); beta = 0.3 .* randn(rng, qq)
    y = L * randn(rng, K, n) .+ randn(rng, p, n)
    for j in 1:qq
        y .+= X[:, :, j] .* beta[j]
    end
    return y, X
end

function usual_start(d::RemlData)
    b = zeros(0)
    if d.q > 0
        XX = zeros(d.q, d.q); v = zeros(d.q)
        for i in 1:d.n
            Xi = view(d.Xmat, :, ((i - 1) * d.q + 1):(i * d.q))
            XX .+= Xi' * Xi; v .+= Xi' * view(d.y, :, i)
        end
        b = XX \ v
    end
    R = copy(d.y)
    for i in 1:d.n
        R[:, i] .-= view(d.Xmat, :, ((i - 1) * d.q + 1):(i * d.q)) * b
    end
    L, s = GM.ppca_init(R, d.K)
    return vcat(GM.pack_lambda(L), log(s))
end
poor_start(rng, d::RemlData) =
    vcat(0.3 .* randn(rng, GM.rr_theta_len(d.p, d.K)), log(sqrt(sum(abs2, d.y) / length(d.y))))
