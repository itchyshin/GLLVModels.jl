# AI-REML search for the general Gaussian REML model (issue #2172). Internal; nothing here is
# exported.
#
# f = `_reml_value`, P = V⁻¹ − V⁻¹X(XᵀV⁻¹X)⁻¹XᵀV⁻¹, α = Py, V_i = ∂V/∂θ_i:
#
#   AI_ij = ½ αᵀV_i P V_j α            (never negative definite; one solve per parameter)
#   T_ij  = ½ [tr(P V_ij) − αᵀV_ij α]  (from `dS`, the full derivative by each term's S)
#   E_ij  = ½ tr(P V_i P V_j)          (expected information; never formed)
#
# and ∇²f = 2AI − E + T. AI and E estimate the same thing, so the step matrix is AI + T. Near
# a zero loading or SD, AI and E vanish and AI + T is exact. (The average of the observed and
# expected information, AI + ½T, is half the curvature there: a step overshoots zero to the
# mirror point, again and again.) Negative eigenvalues are turned positive, so each step goes
# downhill, and a step is kept only if f does not rise.
#
# The search ends on the observed Hessian, taken by central differences of the exact
# gradient: it recognises a saddle, and it gives the standard errors. At a zero loading or SD
# the slope is zero whatever the data say, so there the sign of `dS` decides.

# V_i α for every parameter, N×npar.
function _reml_working(st, M::_REMLModel)
    N, npar = length(M.y), _reml_npar(M)
    J = zeros(N, npar)
    ranges = _reml_ranges(M.terms)
    for (k, t) in enumerate(M.terms)
        m = size(t.W, 1)
        U = reshape(M.Zt[k]' * st.α, m, :)
        L = Matrix(st.Ls[k])
        B = zeros(length(U), length(ranges[k]))
        if t.shape === :lower
            UL = U' * L
            p = 0
            for c in 1:t.K, i in c:m
                p = i == c ? c : _lower_index(m, t.K, i, c)
                b = reshape(view(B, :, p), m, :)
                mul!(b, view(L, :, c), view(U, i, :)')
                b[i, :] .+= view(UL, :, c)
            end
        elseif t.shape === :diag
            for i in 1:m
                reshape(view(B, :, i), m, :)[i, :] .= 2L[i, i] .* view(U, i, :)
            end
        else
            B[:, 1] .= 2L[1, 1] .* vec(U)
        end
        J[:, ranges[k]] .= M.Zt[k] * B
    end
    for g in 1:M.nresid
        J[:, npar - M.nresid + g] .= 2st.σ²[g] .* (M.resid .== g) .* st.α
    end
    return J
end

# AI at an evaluated point.
function _reml_average_information(st, M::_REMLModel)
    J = _reml_working(st, M)
    Jd = J ./ st.d
    v = _reml_bsolve(st.c, _reml_fsolve(st.c, Matrix(st.Mm' * Jd)))
    A = vcat((J .- st.Mm * v) ./ sqrt.(st.d), v)            # AᵀA = JᵀV⁻¹J
    AI = A' * A
    if size(M.X, 2) > 0
        C = ((st.E ./ sqrt.(st.d)) / st.R)' * J
        mul!(AI, C', C, -1.0, 1.0)
    end
    return Matrix(Symmetric(AI ./ 2))
end

# T from the gradient and `dS`.
function _reml_T(G::AbstractVector, dS, M::_REMLModel)
    npar = _reml_npar(M)
    T = zeros(npar, npar)
    for (t, r, D) in zip(M.terms, _reml_ranges(M.terms), dS)
        m = size(t.W, 1)
        if t.shape === :lower
            at(i, c) = r[i == c ? c : _lower_index(m, t.K, i, c)]
            for c in 1:t.K, j in c:m, i in c:m
                T[at(i, c), at(j, c)] = 2D[i, j]
            end
        elseif t.shape === :diag
            for i in 1:m
                T[r[i], r[i]] = 2D[i, i]
            end
        else
            T[r[1], r[1]] = 2tr(D)
        end
    end
    for p in (npar - M.nresid + 1):npar
        T[p, p] = 2G[p]
    end
    return T
end

# One accepted point: state, gradient and dS.
function _reml_point(θ::Vector{Float64}, M::_REMLModel, st = _reml_state(θ, M))
    st === nothing && return nothing
    g = zeros(length(θ))
    dS = Matrix{Float64}[]
    _reml_grad!(g, st, M, dS)
    all(isfinite, g) || return nothing
    # Rounding in f grows with the condition number of H, about the largest ratio of a cell's
    # random-effect variance to its residual variance.
    ratio = maximum(_reml_row_ss(st.Mm) ./ st.d; init = 1.0)
    tol = max(1e-9, 1e-13 * abs(st.f), 1e-15 * ratio)
    return (; θ, st, f = st.f, g, dS, tol)
end

# A = V diag(λ) Vᵀ in units where its diagonal is about 1.
function _reml_scaled_eigen(A::Matrix{Float64}, size_::Vector{Float64})
    s = sqrt.(max.(size_, 1e-10 * maximum(size_; init = 0.0), floatmin()))
    return eigen(Symmetric(A ./ (s .* s'))), s
end

#    _reml_observed(pt, M, free = eachindex(pt.θ)) -> Matrix
#
# ∇²f for the parameters `free`, by central differences of the exact gradient.
function _reml_observed(pt, M::_REMLModel, free = eachindex(pt.θ))
    npar = length(pt.θ)
    H = zeros(length(free), length(free))
    o = npar - M.nresid
    gp, gm = zeros(npar), zeros(npar)
    # The step is small against the distance over which f changes, also for a tiny loading.
    curve = diag(_reml_average_information(pt.st, M)) .+ abs.(diag(_reml_T(pt.g, pt.dS, M)))
    for (j, p) in enumerate(free)
        h = 1e-4 * (p > o ? 1.0 : max(abs(pt.θ[p]), 0.1))
        p > o || (h = min(h, 1e-2 / sqrt(max(curve[p], floatmin()))))
        θ = copy(pt.θ)
        θ[p] += h
        up = _reml_value_grad!(gp, θ, M)
        θ[p] -= 2h
        (isfinite(up) && isfinite(_reml_value_grad!(gm, θ, M))) || return fill(NaN, size(H))
        H[:, j] .= (gp[free] .- gm[free]) ./ 2h
    end
    return (H .+ H') ./ 2
end

# A rotation of L in which every row adds at most one new column: L[i, c] = 0 for c beyond the
# rank of the first i rows. S = LLᵀ is unchanged.
function _reml_echelon(A::Matrix{Float64})
    L = copy(A)
    m, K = size(L)
    tiny = 1e-12 * max(1.0, norm(A))
    c = 1
    for i in 1:m
        c <= K || break
        v = L[i, c:K]
        if norm(v) <= tiny
            L[i, c:K] .= 0
            continue
        end
        L[:, c:K] = L[:, c:K] * Matrix(qr(reshape(v, :, 1)).Q * Matrix(1.0I, length(v), length(v)))
        L[i, c] < 0 && (L[:, c] .*= -1)
        L[i, (c + 1):K] .= 0
        c += 1
    end
    L[:, c:K] .= 0
    return L
end

# The point with every SD of term k (y has SD about 1) below 1e-3 at exactly zero, in every
# direction of a loading matrix; one at a time, and only while f is no worse.
function _reml_snap(pt, M::_REMLModel, k::Int)
    t, r = M.terms[k], _reml_ranges(M.terms)[k]
    small = 1e-3
    function try_(x)
        x == pt.θ[r] && return true
        θ = copy(pt.θ)
        θ[r] .= x
        st = _reml_state(θ, M)
        (st !== nothing && st.f <= pt.f + pt.tol) || return false
        new = _reml_point(θ, M, st)
        new === nothing && return false
        pt = new
        return true
    end
    if t.shape === :lower
        F = svd(Matrix(pt.st.Ls[k]))
        S = copy(F.S)
        for j in length(S):-1:1
            S[j] < small || break
            S[j] = 0
            try_(pack_lambda(_reml_echelon(F.U .* S'))) || break
        end
        for i in axes(F.U, 1)
            L = Matrix(pt.st.Ls[k])
            norm(view(L, i, :)) < small || continue
            L[i, :] .= 0
            try_(pack_lambda(_reml_echelon(L)))
        end
    else
        for j in eachindex(r)
            0 < abs(pt.θ[r[j]]) < small || continue
            x = pt.θ[r]
            x[j] = 0
            try_(x)
        end
    end
    return pt
end

# Entries of an echelon-form L that are held at zero: lost columns (`dS` judges those), and
# entries that would only rotate the columns, S unchanged. Row i can use the columns that the
# rows before it use, and one more; if it is the first to use a column, no more than that one.
function _reml_beyond_rank(L::Matrix{Float64})
    m, K = size(L)
    out = falses(m, K)
    c = 0
    for i in 1:m
        first_use = c < K && L[i, c + 1] != 0
        first_use && (c += 1)
        for j in (c + (first_use ? 1 : 2)):min(i, K)
            out[i, j] = L[i, j] == 0
        end
    end
    for j in 1:K
        all(iszero, view(L, :, j)) && (out[j:m, j] .= true)
    end
    return out
end

# The variance directions of term k that are zero and that lower f when opened, by `dS`:
# pairs of (SD -> θ) and the slope of f by the variance.
function _reml_openings(pt, M::_REMLModel, k::Int)
    t, r = M.terms[k], _reml_ranges(M.terms)[k]
    D = pt.dS[k]
    out = Tuple{Function, Float64}[]
    if t.shape === :lower
        F = svd(Matrix(pt.st.Ls[k]))
        F.S[end] <= 1e-9 || return out
        e = eigen(Symmetric(D))
        e.values[1] < 0 || return out
        push!(out, (function (sd)
            A = F.U .* F.S'
            A[:, end] .= sd .* e.vectors[:, 1]
            θ = copy(pt.θ)
            θ[r] .= pack_lambda(_reml_echelon(A))
            return θ
        end, e.values[1]))
    else
        for j in findall(==(0), pt.θ[r])
            slope = t.shape === :diag ? D[j, j] : tr(D)
            slope < 0 && push!(out, (sd -> (θ = copy(pt.θ); θ[r[j]] = sd; θ), slope))
        end
        sort!(out; by = last)
    end
    return out
end

# Residual SDs are judged against the size of y in their own group (log scale, `u`). One that
# ends at zero is held at 1e-4 of that, or lower if it got there: far below it, f is too inexact
# for the other parameters to converge. The value of f is then above its limit at zero by half
# the slope, so by at most 5e-5, or 5e-7 per observation if that is more.
const _REML_FLOOR = log(1e-4)

# Has residual group g no effect left? Its slope is σ² tr(P_gg) − σ² |α_g|². At σ = 0 each part
# vanishes; at an ordinary optimum, however small σ is, they are large and cancel.
function _reml_gone(pt, g::Int, M::_REMLModel)
    small = 1e-4 * max(1, length(M.y) / 100)
    abs(pt.g[end - M.nresid + g]) <= small || return false
    return pt.st.σ²[g] * sum(abs2, view(pt.st.α, M.resid .== g)) <= small
end

# Is residual group g held at zero?
_reml_held(pt, g::Int, M::_REMLModel, u) =
    pt.θ[end - M.nresid + g] <= u[g] + _REML_FLOOR && _reml_gone(pt, g, M)

# Moves each residual SD without effect to the floor, if f is no worse there.
function _reml_to_floor(pt, M::_REMLModel, u, slack::Real)
    for g in 1:M.nresid
        p = length(pt.θ) - M.nresid + g
        pt.θ[p] != u[g] + _REML_FLOOR && _reml_gone(pt, g, M) || continue
        θ = copy(pt.θ)
        θ[p] = u[g] + _REML_FLOOR
        st = _reml_state(θ, M)
        st !== nothing && st.f <= pt.f + slack * pt.tol || continue
        new = _reml_point(θ, M, st)
        new === nothing || (pt = new)
    end
    return pt
end

# The lowest of the points `f(c)`, if one is lower than `pt` by more than the tolerance.
function _reml_try(f, cs, pt, M::_REMLModel)
    best = nothing
    for c in cs
        st = _reml_state(f(c), M)
        st !== nothing && st.f < pt.f - pt.tol &&
            (best === nothing || st.f < best[2].f) && (best = (f(c), st))
    end
    return best === nothing ? nothing : _reml_point(best[1], M, best[2])
end

# Is this a (local) minimum of f? Returns (status, point, H, free, edges); status is
# `:interior`, `:edge` (a minimum with some variance at zero), `:moved` (a better point was
# found), `:not_yet`, or `:no_maximum` (f still falls at the smallest residual SD that can be
# computed: the likelihood is unbounded, or its maximum is out of reach). `free` are the
# parameters that are not held at zero. With `quick` the observed Hessian is not taken: H is `NaN`
# and the point may be a saddle.
function _reml_verdict(pt, M::_REMLModel, u; quick::Bool = false)
    fail(status, p = pt) = (; status, pt = p, H = zeros(0, 0), free = Int[], edges = String[])
    for k in eachindex(M.terms)
        pt = _reml_snap(pt, M, k)
    end
    pt = _reml_to_floor(pt, M, u, 1)
    sds = (0.5, 0.2, 0.05, 0.01, 2e-3)
    npar = length(pt.θ)
    edges = String[]
    held = falses(npar)
    ranges = _reml_ranges(M.terms)
    for (k, t) in enumerate(M.terms)
        for (open_, slope) in _reml_openings(pt, M, k)
            new = _reml_try(open_, sds, pt, M)
            sd = sds[end] / 4
            # A negative slope means that some SD is better, however small.
            while new === nothing && -slope * sd^2 > pt.tol
                new = _reml_try(open_, (sd,), pt, M)
                sd /= 4
            end
            new === nothing || return fail(:moved, new)
        end
        r = ranges[k]
        if t.shape === :lower
            L = Matrix(pt.st.Ls[k])
            m = size(L, 1)
            out = _reml_beyond_rank(L)
            for c in 1:t.K, i in c:m
                out[i, c] && (held[r[i == c ? c : _lower_index(m, t.K, i, c)]] = true)
            end
            zero_rows = findall(i -> all(iszero, view(L, i, :)), 1:m)
            # The free entries of a zero row reach only some of its directions: try each.
            for i in zero_rows, j in 1:t.K
                all(iszero, view(L, :, j)) && continue
                new = _reml_try((sds..., (-).(sds)...), pt, M) do sd
                    A = copy(L)
                    A[i, j] = sd
                    θ = copy(pt.θ)
                    θ[r] .= pack_lambda(_reml_echelon(A))
                    return θ
                end
                new === nothing || return fail(:moved, new)
            end
            any(out) || !isempty(zero_rows) || continue
            # With a zero or dependent row, L of this shape cannot move in every direction to
            # first order. The slope by the whole matrix can.
            G = pt.dS[k] * L
            if maximum(abs, G) > 1e-6
                G ./= maximum(abs, G)
                new = _reml_try(sds, pt, M) do sd
                    θ = copy(pt.θ)
                    θ[r] .= pack_lambda(_reml_echelon(L .- sd .* G))
                    return θ
                end
                new === nothing || return fail(:moved, new)
            end
        else
            all(!iszero, pt.θ[r]) && continue
            held[r[pt.θ[r] .== 0]] .= true
        end
        push!(edges, t.name)
    end
    for g in 1:M.nresid
        p = npar - M.nresid + g
        if _reml_held(pt, g, M, u)
            new = _reml_try(sd -> (θ = copy(pt.θ); θ[p] = u[g] + log(sd); θ), sds, pt, M)
            new === nothing || return fail(:moved, new)
            held[p] = true
            push!(edges, M.nresid == 1 ? "residual" : "residual group $g")
        elseif pt.θ[p] < u[g] + log(1e-3) && pt.g[p] > 1e-4 * max(1, length(M.y) / 100) &&
               pt.st.σ²[g] * sum(abs2, view(pt.st.α, M.resid .== g)) <= pt.g[p] / 10
            # f falls, and the residuals of this group no longer hold it back.
            θ = copy(pt.θ)
            θ[p] -= 1
            return fail(_reml_state(θ, M) === nothing ? :no_maximum : :not_yet)
        end
    end
    free = findall(.!held)
    label = isempty(edges) ? :interior : :edge
    quick && return (; status = label, pt, H = fill(NaN, length(free), length(free)), free, edges)
    H = _reml_observed(pt, M, free)
    isempty(free) && return (; status = label, pt, H, free, edges)
    all(isfinite, H) || return fail(:not_yet)
    F, s = _reml_scaled_eigen(H, abs.(diag(H)))
    if F.values[1] < -1e-7
        v = zeros(npar)
        v[free] = F.vectors[:, 1] ./ s
        v ./= maximum(abs, v)
        new = _reml_try(c -> pt.θ .+ c .* v, (sds..., (-).(sds)...), pt, M)
        new === nothing || return fail(:moved, new)
    end
    # Flat or still bent downwards: no usable optimum here.
    F.values[1] > 1e-9 || return fail(:not_yet)
    z = F.vectors' * (pt.g[free] ./ s)
    sum(abs2.(z) ./ F.values) / 2 <= pt.tol || return fail(:not_yet)
    return (; status = label, pt, H, free, edges)
end

# Damped steps on AI + T from θ0, in the coordinates of `M` (y with SD about 1).
function _reml_search(θ0::Vector{Float64}, M::_REMLModel, u; max_steps::Integer = 100,
        quick::Bool = false)
    pt = _reml_point(θ0, M)
    pt === nothing && return nothing, 0
    μ, steps, moves, checks = 1e-4, 0, 0, 0
    while steps < max_steps
        steps += 1
        pt = _reml_to_floor(pt, M, u, 1e-3)
        AI = _reml_average_information(pt.st, M)
        T = _reml_T(pt.g, pt.dS, M)
        # A residual at the floor stays there: its flat slope would slow the other parameters.
        keep = trues(length(pt.θ))
        for g in 1:M.nresid
            keep[end - M.nresid + g] = !_reml_held(pt, g, M, u)
        end
        keep = findall(keep)
        A, size_ = (AI .+ T)[keep, keep], (diag(AI) .+ abs.(diag(T)))[keep]
        if steps > 20                                       # a narrow ridge: exact curvature
            H = _reml_observed(pt, M, keep)
            all(isfinite, H) && (A = H; size_ = max.(abs.(diag(H)), size_))
        end
        F, s = _reml_scaled_eigen(A, size_)
        z = F.vectors' * (pt.g[keep] ./ s)
        λ = max.(abs.(F.values), 1e-8)
        gain = sum(abs2.(z) ./ λ) / 2                       # what an undamped step promises
        new = nothing
        while μ < 1e10
            step = zeros(length(pt.θ))
            step[keep] = (F.vectors * (z ./ (λ .+ μ))) ./ s
            # No log SD moves by more than 2 at once.
            big = maximum(abs, view(step, (length(step) - M.nresid + 1):length(step)); init = 0.0)
            big > 2 && (step .*= 2 / big)
            θ = pt.θ .- step
            st = _reml_state(θ, M)
            if st !== nothing && st.f <= pt.f + pt.tol / 1000
                new = _reml_point(θ, M, st)
                new === nothing || break
            end
            μ = max(10μ, 1e-4)
        end
        stuck = new === nothing
        if stuck
            μ = 1e-4
        else
            pt = new
            μ = μ <= 1e-4 ? 0.0 : μ / 10
        end
        if stuck || gain <= pt.tol / 10
            v = _reml_verdict(pt, M, u; quick)
            v.status in (:interior, :edge, :no_maximum) && return v, steps
            pt = v.pt
            checks += 1
            v.status === :moved ? (moves += 1) : (stuck || checks > 5) && return v, steps
            moves <= 10 + length(pt.θ) || return v, steps
        end
    end
    return _reml_verdict(pt, M, u; quick), steps
end

# A start from the data: with only residual variance in the model, the directions in which
# each term most lowers f, each term given an equal share of half the variance.
function _reml_start(M::_REMLModel)
    N, q = size(M.X)
    e = q > 0 ? M.y .- M.X * (M.X \ M.y) : M.y
    s² = sum(abs2, e) / (N - q)
    (isfinite(s²) && s² > 0) || (s² = 1.0)
    θ = zeros(_reml_npar(M))
    for g in 1:M.nresid                                     # groups can differ in units
        r = M.resid .== g
        θ[end - M.nresid + g] = log(max(sum(abs2, e[r]) / max(count(r), 1), 1e-8 * s²)) / 2
    end
    pt = _reml_point(copy(θ), M)
    θ[(end - M.nresid + 1):end] .-= log(2) / 2
    for (k, (t, r)) in enumerate(zip(M.terms, _reml_ranges(M.terms)))
        m = size(t.W, 1)
        weight = sum(abs2, t.W; dims = 2)[:] ./ N .* max(sum(M.cdiag[k]) / N, floatmin())
        share = s² / (2 * length(M.terms))
        if t.shape === :lower
            V = pt === nothing ? Matrix(1.0I, m, m) : eigen(Symmetric(pt.dS[k])).vectors
            L = V[:, 1:t.K]
            L .*= sqrt(share / max(sum(weight .* sum(abs2, L; dims = 2)), floatmin()))
            θ[r] .= pack_lambda(_lower_triangular_loadings(L))
        else
            θ[r] .= sqrt(share / max(sum(weight), floatmin()))
        end
    end
    return θ
end

# Changes to a start, for `restarts` of `_reml_ai`.
function _reml_larger_start(φ, M::_REMLModel)
    o = length(φ) - M.nresid
    return vcat(1.35 .* φ[1:o], φ[(o + 1):end] .- 1)
end

const _REML_SCREEN = 8        # steps for each of the `spread` starts
const _REML_FINISH = 2        # how many of them are then searched to the end

# Start number j of a fixed, well-spread set: normal scores of a Weyl sequence, in the units of
# the search, where a response has variance near 1. The directions of the loadings differ between
# starts, which is what separates the maxima.
function _reml_spread_start(j::Integer, M::_REMLModel)
    n = _reml_npar(M)
    o = n - M.nresid
    z(i) = quantile(Normal(), clamp(mod(0.5 + j * sqrt(2) + i * (sqrt(5) - 1) / 2 + i * j * sqrt(3), 1),
        0.01, 0.99))
    return [i <= o ? 0.7 * z(i) : -0.7 + 0.5 * z(i) for i in 1:n]
end

#    _reml_ai(M::_REMLModel, theta0 = `_reml_start` on scaled data; max_steps = 100,
#             algorithm = :ai_reml, iterations = 1000, spread = 0, quick = false)
#        -> (; theta, value, converged, status, algorithm, fallback_used, iterations,
#              edges, inner)
#
# Minimise `_reml_value` by AI-REML (at most `max_steps` steps); if that cannot finish, by
# L-BFGS (at most `iterations`) from the best point, judged by the same test. With
# `algorithm = :lbfgs` only L-BFGS is used. The search runs on y / s and scaled weights, so the
# result does not depend on the units of y, W or C, or of each trait. `status` is `:interior`,
# `:edge` (a maximum of the likelihood with the variances named in `edges` at zero),
# `:no_maximum` or `:failed`; `converged` is true for the first two. It finds a local maximum;
# there can be several. `spread` more starts are each searched for a few steps, the best
# `_REML_FINISH` of them to the end, and the best answer is kept; a start that ends `:no_maximum`
# below every maximum found gives that status. `iterations` counts every search; `fallback_used`
# says that the answer is from L-BFGS. `quick` leaves out the observed Hessian and the second start
# at an edge: the value is that of a good point, but `converged` is then not a verdict.
function _reml_ai(M::_REMLModel, θ0::Union{Nothing, AbstractVector} = nothing;
        max_steps::Integer = 100, algorithm::Symbol = :ai_reml, iterations::Integer = 1000,
        spread::Integer = 0, quick::Bool = false)
    N, q = size(M.X)
    e = q > 0 ? M.y .- M.X * (M.X \ M.y) : M.y
    known = _reml_known_variance(M)
    # Residuals at rounding level say nothing about scale; known variances do.
    s = norm(e) > 1e-10 * norm(M.y) ? norm(e) / sqrt(N) : sqrt(sum(known) / N)
    (isfinite(s) && s > 0) || (s = 1.0)
    # Weights of size 1, times the size of y where each one acts: traits can differ in units.
    size_(w) = clamp(norm(w .* e) / max(norm(w), floatmin()) / s, 1e-8, Inf)
    Bs = map(enumerate(M.terms)) do (k, t)
        B = _reml_basis(t, M.cdiag[k])
        t.shape === :common ? B : Diagonal([size_(w) for w in eachrow(B * t.W)]) * B
    end
    u = [log(clamp(sqrt(sum(abs2.(e[r]) .+ known[r]) / max(count(r), 1)) / s, 1e-8, Inf))
         for r in (M.resid .== g for g in 1:M.nresid)]
    Ms = _reml_rebase(M, Bs, s)
    # L-BFGS can run a residual SD down to where nothing can be computed, or where rounding hides
    # the slope and it stops: then back to the floor.
    function floored(θ)
        o = length(θ) - Ms.nresid
        return vcat(θ[1:o], max.(θ[(o + 1):end], u .+ _REML_FLOOR))
    end
    function at(θ)
        pt = _reml_point(θ, Ms)
        return pt === nothing && Ms.nresid > 0 ? _reml_point(floored(θ), Ms) : pt
    end
    function lbfgs(φ, most = iterations)
        r = _reml_lbfgs(Ms, φ; iterations = most)
        pt = at(r.theta)
        pt === nothing && return nothing, r.iterations
        got = _reml_verdict(pt, Ms, u; quick)
        (got.status === :not_yet && r.iterations < most) || return got, r.iterations
        # On a flat likelihood the slope can pass the usual tolerance short of the maximum.
        r2 = _reml_lbfgs(Ms, floored(got.pt.θ); g_tol = 1e-8, iterations = most - r.iterations)
        pt = at(r2.theta)
        return pt === nothing ? got : _reml_verdict(pt, Ms, u; quick), r.iterations + r2.iterations
    end
    ai(φ, most = max_steps) = _reml_search(φ, Ms, u; max_steps = most, quick)
    first_ = algorithm === :lbfgs ? lbfgs : ai
    φ = θ0 === nothing ? _reml_start(Ms) : _reml_change(θ0, M, [inv(B') for B in Bs], s)
    v, steps = first_(φ)
    fallback = false
    if algorithm !== :lbfgs && (v === nothing || !(v.status in (:interior, :edge, :no_maximum)))
        fallback = true
        w, more = lbfgs(v === nothing ? φ : v.pt.θ)
        steps += more
        w === nothing || (v = w)
    end
    used = algorithm === :lbfgs || fallback ? :lbfgs : :ai_reml
    # `v` is nothing where the first start led to no point at all; further starts may still.
    if v === nothing || v.status !== :no_maximum
        # Further starts; the better answer is kept. A variance at zero is where a better maximum
        # most often hides, so an edge gets one with larger variances and smaller residuals.
        starts = !quick && v !== nothing && v.status === :edge ?
            [_reml_larger_start(_reml_start(Ms), Ms)] : Vector{Float64}[]
        most = algorithm === :lbfgs ? iterations : max_steps
        early = map(1:spread) do j
            w, more = first_(_reml_spread_start(j, Ms), min(_REML_SCREEN, most))
            steps += more
            w === nothing ? (Inf, Float64[]) : (w.pt.f, w.pt.θ)
        end
        sort!(filter!(x -> isfinite(x[1]), early); by = first)
        append!(starts, last.(early[1:min(end, _REML_FINISH)]))
        rising = nothing                    # the lowest start along which f never stops falling
        for φ in starts
            w, more = first_(φ)
            steps += more
            w === nothing && continue
            w.status === :no_maximum && (rising === nothing || w.pt.f < rising.pt.f) && (rising = w)
            if v === nothing || w.status in (:interior, :edge) &&
                    (!(v.status in (:interior, :edge)) || w.pt.f < v.pt.f - v.pt.tol)
                v, fallback = w, false
                used = algorithm
            end
        end
        # Below every maximum found and still falling: there is no highest likelihood.
        if rising !== nothing && rising.pt.f < v.pt.f - v.pt.tol
            v, fallback, used = rising, false, algorithm
        end
    end
    v === nothing && return (; theta = _reml_change(φ, M, [Matrix(B') for B in Bs], 1 / s),
        value = Inf, converged = false,
        status = :failed, algorithm = used, fallback_used = fallback, iterations = steps,
        edges = String[], inner = nothing)
    ok = v.status in (:interior, :edge)
    return (; theta = _reml_change(v.pt.θ, M, [Matrix(B') for B in Bs], 1 / s),
        value = v.pt.f + (N - q) * log(s), converged = ok,
        status = ok || v.status === :no_maximum ? v.status : :failed,
        algorithm = used, fallback_used = fallback, iterations = steps,
        edges = v.edges, inner = (; v, Ms, Bs, s))
end

# The covariance of the parameters in the coordinates of the search, and for each term the
# derivative of vec(S) by them, in the units of the data.
function _reml_joint(fit, M::_REMLModel)
    fit.converged || throw(ArgumentError("no standard errors: the fit did not converge"))
    (; v, Ms, Bs, s) = fit.inner
    npar = length(v.pt.θ)
    Σ = zeros(npar, npar)
    isempty(v.free) || (Σ[v.free, v.free] = inv(cholesky(Symmetric(v.H))))
    Σ = (Σ .+ Σ') ./ 2
    Js = map(enumerate(zip(Ms.terms, _reml_ranges(Ms.terms)))) do (k, (t, r))
        m = size(t.W, 1)
        L = Matrix(v.pt.st.Ls[k])
        J = zeros(m^2, length(r))
        for p in eachindex(r)
            x = zeros(length(r))
            x[p] = 1
            A = Matrix(_reml_sparse_L(t, x)) * L'            # L is linear in θ
            J[:, p] .= vec(Bs[k]' * (A .+ A') * Bs[k]) .* s^2
        end
        J
    end
    return Σ, Js
end

#    _reml_se(fit, M) -> (; S, σ, β, cov_β)
#
# Standard errors from the observed Hessian of the restricted likelihood: `S[k]` for every
# entry of term k's S, `σ` for the residual SDs, and `β` from (XᵀV⁻¹X)⁻¹. Parameters held at
# zero are treated as known zeros. An entry of S that is zero for that reason, or by the
# structure of the term, has no standard error (`NaN`).
function _reml_se(fit, M::_REMLModel)
    Σ, Js = _reml_joint(fit, M)
    (; v, Ms, Bs, s) = fit.inner
    npar = length(v.pt.θ)
    S = map(enumerate(zip(Js, _reml_ranges(Ms.terms)))) do (k, (J, r))
        m = size(Ms.terms[k].W, 1)
        L = Matrix(v.pt.st.Ls[k])
        se = reshape(sqrt.(max.(vec(sum((J * Σ[r, r]) .* J; dims = 2)), 0.0)), m, m)
        for i in 1:m                                        # a zero variance: its covariances too
            b = Bs[k][:, i]
            norm(L' * b) <= 1e-12 * norm(b) && (se[i, :] .= 0; se[:, i] .= 0)
        end
        ifelse.(se .== 0, NaN, se)
    end
    o = npar - M.nresid
    σ = [(o + g) in v.free ? sqrt(Σ[o + g, o + g] * v.pt.st.σ²[g]) * s : NaN for g in 1:M.nresid]
    Ri = inv(v.pt.st.R)
    cov_β = Matrix(Ri * Ri') .* s^2
    return (; S, σ, β = sqrt.(diag(cov_β)), cov_β)
end

#    _reml_total_se(fit, M, ks, groups) -> Matrix
#
# Standard errors of Σ_{k in ks} S_k + Diagonal(σ²[groups]), all m×m; `groups[i] = 0` adds no
# residual variance to entry i.
function _reml_total_se(fit, M::_REMLModel, ks, groups::AbstractVector{<:Integer})
    Σ, Js = _reml_joint(fit, M)
    (; v, Ms, s) = fit.inner
    m = length(groups)
    J = zeros(m^2, size(Σ, 1))
    for k in ks
        J[:, _reml_ranges(Ms.terms)[k]] .= Js[k]
    end
    o = size(Σ, 1) - M.nresid
    for (i, g) in enumerate(groups)
        g > 0 && (J[(i - 1) * m + i, o + g] += 2 * v.pt.st.σ²[g] * s^2)
    end
    se = reshape(sqrt.(max.(vec(sum((J * Σ) .* J; dims = 2)), 0.0)), m, m)
    for i in 1:m                                            # a zero variance: its covariances too
        se[i, i] == 0 && (se[i, :] .= 0; se[:, i] .= 0)
    end
    return ifelse.(se .== 0, NaN, se)
end
