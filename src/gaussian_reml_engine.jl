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
    for (j, p) in enumerate(free)
        h = 1e-4 * (p > o ? 1.0 : max(abs(pt.θ[p]), 0.1))
        θ = copy(pt.θ)
        θ[p] += h
        up = _reml_value_grad!(gp, θ, M)
        θ[p] -= 2h
        (isfinite(up) && isfinite(_reml_value_grad!(gm, θ, M))) || return fill(NaN, size(H))
        H[:, j] .= (gp[free] .- gm[free]) ./ 2h
    end
    return (H .+ H') ./ 2
end

# Sets every SD that is as good as zero to exactly zero, in every direction of a loading matrix.
function _reml_snap(θ::Vector{Float64}, M::_REMLModel)
    out = copy(θ)
    small = 1e-3                                            # y has SD about 1
    for (t, r) in zip(M.terms, _reml_ranges(M.terms))
        if t.shape === :lower
            F = svd(Matrix(_reml_sparse_L(t, θ[r])))
            any(<(small), F.S) || continue
            L = _lower_triangular_loadings(F.U .* ifelse.(F.S .< small, 0.0, F.S)')
            L[:, [norm(c) <= 1e-12 for c in eachcol(L)]] .= 0
            out[r] .= pack_lambda(L)
        else
            out[r] .= ifelse.(abs.(θ[r]) .< small, 0.0, θ[r])
        end
    end
    return out
end

# Where term k has room for one more variance direction and `dS` says that adding it lowers f:
# the new θ for a given SD, or `nothing`.
function _reml_opening(pt, M::_REMLModel, k::Int)
    t, r = M.terms[k], _reml_ranges(M.terms)[k]
    D = pt.dS[k]
    if t.shape === :lower
        L = Matrix(pt.st.Ls[k])
        F = svd(L)
        F.S[end] <= 1e-9 || return nothing
        e = eigen(Symmetric(D))
        e.values[1] < 0 || return nothing
        return function (sd)
            A = F.U .* F.S'
            A[:, end] .= sd .* e.vectors[:, 1]
            θ = copy(pt.θ)
            θ[r] .= pack_lambda(_lower_triangular_loadings(A))
            return θ
        end
    end
    zero_ = findall(==(0), pt.θ[r])
    isempty(zero_) && return nothing
    slope, j = t.shape === :diag ? findmin(j -> D[j, j], zero_) : (tr(D), 1)
    slope < 0 || return nothing
    return sd -> (θ = copy(pt.θ); θ[r[zero_[j]]] = sd; θ)
end

# A residual SD (y has SD about 1) that ends at zero is held at this log SD. Far below it, f is
# too inexact for the other parameters to converge. The value of f is then at most about 5e-5
# above its limit at zero (the slope allowed by `_reml_settled`, over 2).
const _REML_FLOOR = log(1e-4)

# The slope of f per log SD vanishes if zero is as good, and tends to a positive constant if
# the likelihood is unbounded there.
_reml_settled(pt, p::Int, M::_REMLModel) =
    p > length(pt.θ) - M.nresid && pt.θ[p] < log(1e-2) && abs(pt.g[p]) <= 1e-4 * max(1, length(M.y) / 100)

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
# found), `:not_yet`, or `:no_maximum` (the likelihood keeps rising as a residual variance
# goes to zero). `free` are the parameters that are not held at zero.
function _reml_verdict(pt, M::_REMLModel)
    fail(status, p = pt) = (; status, pt = p, H = zeros(0, 0), free = Int[], edges = String[])
    φ = _reml_snap(pt.θ, M)
    if φ != pt.θ
        st = _reml_state(φ, M)
        if st !== nothing && st.f <= pt.f + pt.tol
            pt = _reml_point(φ, M, st)
            pt === nothing && return fail(:not_yet)
        end
    end
    steps = (0.5, 0.2, 0.05, 0.01, 2e-3)
    npar = length(pt.θ)
    edges = String[]
    held = falses(npar)
    ranges = _reml_ranges(M.terms)
    for (k, t) in enumerate(M.terms)
        open_ = _reml_opening(pt, M, k)
        if open_ !== nothing
            new = _reml_try(open_, steps, pt, M)
            new === nothing || return fail(:moved, new)
        end
        r = ranges[k]
        if t.shape === :lower
            L = Matrix(pt.st.Ls[k])
            lost = [all(iszero, c) for c in eachcol(L)]
            any(lost) || continue
            for c in findall(lost), i in c:size(L, 1)
                held[r[i == c ? c : _lower_index(size(L, 1), t.K, i, c)]] = true
            end
        else
            all(!iszero, pt.θ[r]) && continue
            held[r[pt.θ[r] .== 0]] .= true
        end
        push!(edges, t.name)
    end
    # A residual SD near zero.
    for g in 1:M.nresid
        p = npar - M.nresid + g
        pt.θ[p] < log(1e-3) || continue
        if _reml_settled(pt, p, M)
            held[p] = true
            push!(edges, M.nresid == 1 ? "residual" : "residual group $g")
        elseif pt.g[p] > 0
            θ = copy(pt.θ)
            θ[p] -= 1
            return fail(_reml_state(θ, M) === nothing ? :no_maximum : :not_yet)
        end
    end
    free = findall(.!held)
    H = _reml_observed(pt, M, free)
    isempty(free) && return (; status = :edge, pt, H, free, edges)
    all(isfinite, H) || return fail(:not_yet)
    F, s = _reml_scaled_eigen(H, abs.(diag(H)))
    if F.values[1] < -1e-7
        v = zeros(npar)
        v[free] = F.vectors[:, 1] ./ s
        v ./= maximum(abs, v)
        new = _reml_try(c -> pt.θ .+ c .* v, (steps..., (-).(steps)...), pt, M)
        new === nothing || return fail(:moved, new)
    end
    # Flat or still bent downwards: no usable optimum here.
    F.values[1] > 1e-9 || return fail(:not_yet)
    z = F.vectors' * (pt.g[free] ./ s)
    sum(abs2.(z) ./ F.values) / 2 <= pt.tol || return fail(:not_yet)
    return (; status = isempty(edges) ? :interior : :edge, pt, H, free, edges)
end

# Damped steps on AI + T from θ0, in the coordinates of `M` (y with SD about 1).
function _reml_search(θ0::Vector{Float64}, M::_REMLModel; max_steps::Integer = 100)
    pt = _reml_point(θ0, M)
    pt === nothing && return nothing, 0
    μ, steps, moves, checks = 1e-4, 0, 0, 0
    while steps < max_steps
        steps += 1
        AI = _reml_average_information(pt.st, M)
        T = _reml_T(pt.g, pt.dS, M)
        # A residual at the floor stays there: its flat slope would slow the other parameters.
        keep = [p for p in eachindex(pt.θ) if !(pt.θ[p] <= _REML_FLOOR && _reml_settled(pt, p, M))]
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
            for p in (length(θ) - M.nresid + 1):length(θ)
                _reml_settled(pt, p, M) && pt.g[p] > 0 && (θ[p] = _REML_FLOOR)
            end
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
            v = _reml_verdict(pt, M)
            v.status in (:interior, :edge, :no_maximum) && return v, steps
            pt = v.pt
            checks += 1
            v.status === :moved ? (moves += 1) : (stuck || checks > 5) && return v, steps
            moves <= 10 || return v, steps
        end
    end
    return _reml_verdict(pt, M), steps
end

# A start from the data: with only residual variance in the model, the directions in which
# each term most lowers f, each term given an equal share of half the variance.
function _reml_start(M::_REMLModel)
    N, q = size(M.X)
    e = q > 0 ? M.y .- M.X * (M.X \ M.y) : M.y
    s² = sum(abs2, e) / (N - q)
    (isfinite(s²) && s² > 0) || (s² = 1.0)
    θ = zeros(_reml_npar(M))
    θ[(end - M.nresid + 1):end] .= log(s²) / 2
    pt = _reml_point(copy(θ), M)
    θ[(end - M.nresid + 1):end] .= log(s² / 2) / 2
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

#    _reml_ai(M::_REMLModel, theta0 = _reml_start(M); max_steps = 100)
#        -> (; theta, value, converged, status, algorithm, fallback_used, iterations,
#              edges, inner)
#
# Minimise `_reml_value` by AI-REML; if that cannot finish, by L-BFGS from the best point,
# judged by the same test. The search runs on y / s and weights of size 1 (`_reml_basis`), so
# the result does not depend on the units of y, W or C. `status` is `:interior`, `:edge` (a
# maximum of the likelihood with the variances named in `edges` at zero), `:no_maximum` or
# `:failed`; `converged` is true for the first two. It finds a local maximum; there can be several.
function _reml_ai(M::_REMLModel, θ0::AbstractVector = _reml_start(M); max_steps::Integer = 100)
    N, q = size(M.X)
    e = q > 0 ? M.y .- M.X * (M.X \ M.y) : M.y
    s = sqrt(sum(abs2, e) / N)
    (isfinite(s) && s > 0) || (s = 1.0)
    Bs = [_reml_basis(t, M.cdiag[k]) for (k, t) in enumerate(M.terms)]
    Ms = _reml_rebase(M, Bs, s)
    φ = _reml_change(θ0, M, [inv(B') for B in Bs], s)
    v, steps = _reml_search(φ, Ms; max_steps)
    fallback = false
    if v === nothing || !(v.status in (:interior, :edge, :no_maximum))
        fallback = true
        r = _reml_lbfgs(Ms, v === nothing ? φ : v.pt.θ)
        steps += r.iterations
        pt = _reml_point(r.theta, Ms)
        pt === nothing || (v = _reml_verdict(pt, Ms))
    end
    v === nothing && return (; theta = Vector{Float64}(θ0), value = Inf, converged = false,
        status = :failed, algorithm = :lbfgs, fallback_used = true, iterations = steps,
        edges = String[], inner = nothing)
    ok = v.status in (:interior, :edge)
    return (; theta = _reml_change(v.pt.θ, M, [Matrix(B') for B in Bs], 1 / s),
        value = v.pt.f + (N - q) * log(s), converged = ok,
        status = ok || v.status === :no_maximum ? v.status : :failed,
        algorithm = fallback ? :lbfgs : :ai_reml, fallback_used = fallback, iterations = steps,
        edges = v.edges, inner = (; v, Ms, Bs, s))
end

#    _reml_se(fit, M) -> (; S, σ, β, cov_β)
#
# Standard errors from the observed Hessian of the restricted likelihood: `S[k]` for every
# entry of term k's S, `σ` for the residual SDs, and `β` from (XᵀV⁻¹X)⁻¹. Parameters held at
# zero are treated as known zeros. An entry of S that is zero for that reason, or by the
# structure of the term, has no standard error (`NaN`).
function _reml_se(fit, M::_REMLModel)
    fit.converged || throw(ArgumentError("no standard errors: the fit did not converge"))
    (; v, Ms, Bs, s) = fit.inner
    npar = length(v.pt.θ)
    Σ = zeros(npar, npar)
    isempty(v.free) || (Σ[v.free, v.free] = inv(cholesky(Symmetric(v.H))))
    Σ = (Σ .+ Σ') ./ 2
    S = Matrix{Float64}[]
    for (k, (t, r)) in enumerate(zip(Ms.terms, _reml_ranges(Ms.terms)))
        m = size(t.W, 1)
        L = Matrix(v.pt.st.Ls[k])
        J = zeros(m^2, length(r))
        for p in eachindex(r)
            x = zeros(length(r))
            x[p] = 1
            A = Matrix(_reml_sparse_L(t, x)) * L'            # L is linear in θ
            J[:, p] .= vec(Bs[k]' * (A .+ A') * Bs[k]) .* s^2
        end
        se = reshape(sqrt.(max.(vec(sum((J * Σ[r, r]) .* J; dims = 2)), 0.0)), m, m)
        push!(S, ifelse.(se .== 0, NaN, se))
    end
    o = npar - M.nresid
    σ = [(o + g) in v.free ? sqrt(Σ[o + g, o + g] * v.pt.st.σ²[g]) * s : NaN for g in 1:M.nresid]
    Ri = inv(v.pt.st.R)
    cov_β = Matrix(Ri * Ri') .* s^2
    return (; S, σ, β = sqrt.(diag(cov_β)), cov_β)
end
