# Mode search for the per-trait phylogenetic scales of a `has_phy_unique`
# Gaussian fit. The mathematics and the notation are in
# docs/dev-log/decisions/2026-12-22-phy-unique-modes.md.
#
# At a fixed scaled site covariance Ã the scales ρ = σ_phy / σ_eps and the fixed
# effects β enter the profile likelihood only through
#
#   g(ρ, β) = np log(Q_W(β) + n m(β)' C(ρ)⁻¹ m(β)) + logdet C(ρ),
#   C(ρ) = E + n (ρρ') .* S,   m(β) = ȳ - X̄β,   Q_W(β) = a0 - 2β'a1 + β'A2 β,
#
# and -2ℓ_profile = np (log 2π + 1 - log np) + (n - 1) logdet Ã + g. `E` is Ã,
# plus n (L_phy L_phy') .* S when K_phy > 0. g has many local minima: about one
# for each sign pattern of ρ, and sometimes more than one within a pattern, mostly
# with different β. The search below is p × p algebra; the data are read once, to
# form ȳ, X̄, a0, a1 and A2. Its result is only a proposal: the fitter tests it on
# the full likelihood before use.

struct _PhyBetween
    E::Matrix{Float64}
    S::Matrix{Float64}
    n::Int
    ybar::Vector{Float64}
    Xbar::Matrix{Float64}      # p × q site means of X
    a0::Float64
    a1::Vector{Float64}
    A2::Matrix{Float64}
end

# Build the problem at the point `rec` (a `profile_recover` result).
function _phy_between(rec, y::AbstractMatrix, X, q::Integer, Σ_phy::AbstractMatrix)
    p, n = size(y)
    σ² = rec.σ_eps^2
    At = Matrix{Float64}(rec.Λ_B * rec.Λ_B') ./ σ²
    rec.Λ_W === nothing || (At .+= (rec.Λ_W * rec.Λ_W') ./ σ²)
    @inbounds for t in 1:p
        At[t, t] += 1.0
        rec.σ²_B === nothing || (At[t, t] += (rec.σ²_B[t] + rec.σ²_W[t]) / σ²)
    end
    S = Matrix{Float64}(Σ_phy)
    E = copy(At)
    rec.Λ_phy === nothing || (E .+= n .* ((rec.Λ_phy * rec.Λ_phy') ./ σ²) .* S)
    F = cholesky(Symmetric(At))
    ybar = vec(sum(y, dims = 2)) ./ n
    Yc = Matrix{Float64}(y) .- ybar
    a0 = dot(Yc, F \ Yc)
    Xbar = zeros(Float64, p, q); a1 = zeros(Float64, q); A2 = zeros(Float64, q, q)
    if q > 0
        Xc = [Matrix{Float64}(@view X[:, :, j]) for j in 1:q]
        for j in 1:q
            Xbar[:, j] .= vec(sum(Xc[j], dims = 2)) ./ n
            Xc[j] .-= @view Xbar[:, j]
        end
        for j in 1:q
            AiX = F \ Xc[j]
            a1[j] = dot(AiX, Yc)
            for k in 1:q
                A2[k, j] = dot(AiX, Xc[k])
            end
        end
    end
    return _PhyBetween(E, S, Int(n), ybar, Xbar, a0, a1, A2)
end

_phy_between_mean(b::_PhyBetween, β) = isempty(β) ? copy(b.ybar) : b.ybar .- b.Xbar * β
_phy_between_qw(b::_PhyBetween, β) = isempty(β) ? b.a0 : b.a0 - 2 * dot(β, b.a1) + dot(β, b.A2 * β)

function _phy_between_C(b::_PhyBetween, ρ::AbstractVector)
    C = copy(b.E)
    p = length(ρ)
    @inbounds for j in 1:p, i in 1:p
        C[i, j] += b.n * ρ[i] * ρ[j] * b.S[i, j]
    end
    return C
end

# g(ρ, β); Inf where it cannot be evaluated.
function _phy_between_obj(b::_PhyBetween, ρ::AbstractVector, β::AbstractVector)
    m = _phy_between_mean(b, β)
    F = cholesky(Symmetric(_phy_between_C(b, ρ)); check = false)
    issuccess(F) || return Inf
    quad = _phy_between_qw(b, β) + b.n * dot(m, F \ m)
    return quad > 0 ? b.n * length(ρ) * log(quad) + logdet(F) : Inf
end

# Real roots of c3 x³ + c2 x² + c1 x + c0, each polished by Newton steps.
function _real_cubic_roots(c3::Float64, c2::Float64, c1::Float64, c0::Float64)
    sc = max(abs(c3), abs(c2), abs(c1), abs(c0))
    (sc > 0 && isfinite(sc)) || return Float64[]
    a3, a2, a1, a0 = c3 / sc, c2 / sc, c1 / sc, c0 / sc
    roots = if abs(a3) < 1e-14
        if abs(a2) < 1e-14
            abs(a1) < 1e-14 ? Float64[] : [-a0 / a1]
        else
            disc = a1^2 - 4 * a2 * a0
            if disc < 0
                Float64[]
            else
                h = -(a1 + copysign(sqrt(disc), a1)) / 2
                h == 0 ? [0.0] : [h / a2, a0 / h]
            end
        end
    else
        a, b, c = a2 / a3, a1 / a3, a0 / a3
        P = b - a^2 / 3
        Q = 2 * a^3 / 27 - a * b / 3 + c
        disc = (Q / 2)^2 + (P / 3)^3
        if disc > 0
            s = sqrt(disc)
            [cbrt(-Q / 2 + s) + cbrt(-Q / 2 - s) - a / 3]
        elseif P >= 0
            [-a / 3]
        else
            r = 2 * sqrt(-P / 3)
            θ = acos(clamp(3 * Q / (P * r), -1.0, 1.0)) / 3
            [r * cos(θ - 2π * k / 3) - a / 3 for k in 0:2]
        end
    end
    for i in eachindex(roots), _ in 1:2
        x = roots[i]
        f = ((a3 * x + a2) * x + a1) * x + a0
        df = (3 * a3 * x + 2 * a2) * x + a1
        (df != 0 && isfinite(f / df)) || break
        roots[i] = x - f / df
    end
    return roots
end

# W = (I + D P)⁻¹ D for symmetric 2 × 2 matrices D = [d11 d12; d12 0] and P, so
# that inv(C + U D U') = G - G U W U' G when G = inv(C) and P = U' G U. The
# determinant is det(C + U D U') / det(C), positive whenever both are positive
# definite. Returns (W11, W12, W22).
function _phy_rank2(d11::Float64, d12::Float64, P11::Float64, P12::Float64, P22::Float64)
    det = (1 + d11 * P11 + d12 * P12) * (1 + d12 * P12) - (d11 * P12 + d12 * P22) * d12 * P11
    return (d11 - d12^2 * P22) / det, (d12 + d12^2 * P12) / det, -d12^2 * P11 / det
end

# One pass over the coordinates `coords` of ρ at fixed β (`m` and `qw` given).
# Each ρ[t] moves to the global minimum of g along its coordinate. With C₀ = C at
# ρ[t] = 0 the change in ρ[t] is of rank two, U K U' with U = [e_t  S[:, t] .* ρ]
# and K = n [ρ[t]² S[t, t]  ρ[t]; ρ[t]  0], so
#   g = np log T(ρ[t]) - (np - 1) log q(ρ[t]) + logdet C₀
# for two quadratics T and q, and the stationary points are the roots of a cubic.
# inv(C) is carried along by rank-two updates, O(p²) per coordinate.
function _phy_between_sweep!(ρ::Vector{Float64}, b::_PhyBetween, m::Vector{Float64},
                             qw::Float64, coords = eachindex(ρ))
    p = length(ρ); n = b.n; N = n * p; S = b.S
    F = cholesky(Symmetric(_phy_between_C(b, ρ)); check = false)
    issuccess(F) || return ρ
    G = inv(F)
    Gm = G * m
    c = dot(m, Gm)
    bt = zeros(Float64, p); Gb = zeros(Float64, p); Ge = zeros(Float64, p)
    for t in coords
        Stt = S[t, t]
        Stt > 0 || continue
        old = ρ[t]
        @inbounds for i in 1:p
            bt[i] = S[i, t] * ρ[i]
            Ge[i] = G[i, t]
        end
        bt[t] = 0.0
        mul!(Gb, G, bt)
        P11 = Ge[t]; P12 = Gb[t]; P22 = dot(bt, Gb)
        r1 = Gm[t]; r2 = dot(bt, Gm)
        # the same quantities at ρ[t] = 0
        W11, W12, W22 = _phy_rank2(-n * old^2 * Stt, -n * old, P11, P12, P22)
        α = P11 - (W11 * P11^2 + 2 * W12 * P11 * P12 + W22 * P12^2)
        β = P12 - (W11 * P11 * P12 + W12 * (P11 * P22 + P12^2) + W22 * P12 * P22)
        γ = P22 - (W11 * P12^2 + 2 * W12 * P12 * P22 + W22 * P22^2)
        w1 = r1 - (P11 * (W11 * r1 + W12 * r2) + P12 * (W12 * r1 + W22 * r2))
        w2 = r2 - (P12 * (W11 * r1 + W12 * r2) + P22 * (W12 * r1 + W22 * r2))
        c0 = c - (W11 * r1^2 + 2 * W12 * r1 * r2 + W22 * r2^2)
        q1 = 2 * n * β
        q2 = n * (Stt * α - n * (α * γ - β^2))
        κ = (Stt - n * γ) * w1^2 + 2 * n * β * w1 * w2 - n * α * w2^2
        t0 = qw + n * c0
        t1 = t0 * q1 - 2 * n^2 * w1 * w2
        t2 = t0 * q2 - n^2 * κ
        val(x) = begin
            T = t0 + t1 * x + t2 * x^2
            q = 1 + q1 * x + q2 * x^2
            (T > 0 && q > 0) ? N * log(T) - (N - 1) * log(q) : Inf
        end
        best = old; fbest = val(old)
        for x in _real_cubic_roots(2 * t2 * q2,
                                   N * (t1 * q2 + 2 * t2 * q1) - (N - 1) * (q1 * t2 + 2 * q2 * t1),
                                   N * (t1 * q1 + 2 * t2) - (N - 1) * (q1 * t1 + 2 * q2 * t0),
                                   N * t1 - (N - 1) * q1 * t0)
            fx = val(x)
            if fx < fbest - 1e-12 * (1 + abs(fbest))
                best = x; fbest = fx
            end
        end
        best == old && continue
        # move ρ[t] and update inv(C), inv(C) m and m' inv(C) m
        W11, W12, W22 = _phy_rank2(n * (best^2 - old^2) * Stt, n * (best - old), P11, P12, P22)
        @inbounds for j in 1:p
            f1 = W11 * Ge[j] + W12 * Gb[j]
            f2 = W12 * Ge[j] + W22 * Gb[j]
            for i in 1:p
                G[i, j] -= Ge[i] * f1 + Gb[i] * f2
            end
        end
        h1 = W11 * r1 + W12 * r2
        h2 = W12 * r1 + W22 * r2
        @inbounds for i in 1:p
            Gm[i] -= Ge[i] * h1 + Gb[i] * h2
        end
        c -= r1 * h1 + r2 * h2
        ρ[t] = best
    end
    return ρ
end

# Generalised least squares for β at fixed ρ. Leaves β alone when the normal
# matrix is not positive definite.
function _phy_between_gls!(β::Vector{Float64}, b::_PhyBetween, ρ::Vector{Float64})
    isempty(β) && return β
    F = cholesky(Symmetric(_phy_between_C(b, ρ)); check = false)
    issuccess(F) || return β
    M = b.A2 .+ b.n .* (b.Xbar' * (F \ b.Xbar))
    FM = cholesky(Symmetric((M .+ M') ./ 2); check = false)
    issuccess(FM) || return β
    β .= FM \ (b.a1 .+ b.n .* (b.Xbar' * (F \ b.ybar)))
    return β
end

# Coordinate passes over ρ, each followed by the GLS step for β, to a fixed point.
# The passes converge linearly, slowly when Σ_phy is strongly correlated, so each
# cycle of two passes is followed by one extrapolated point along their common
# direction (the squared extrapolation of Varadhan and Roland, as in
# src/em_squarem.jl), one more pass from it, and a test: the point is kept only
# when it lowers g. g never increases. Returns g.
function _phy_between_descend!(ρ::Vector{Float64}, β::Vector{Float64}, b::_PhyBetween;
                               maxcycle::Int = 30, tol::Float64 = 1e-9)
    pass!(ρx, βx) = begin
        _phy_between_sweep!(ρx, b, _phy_between_mean(b, βx), _phy_between_qw(b, βx))
        _phy_between_gls!(βx, b, ρx)
    end
    g = _phy_between_obj(b, ρ, β)
    ρ0 = similar(ρ); ρ1 = similar(ρ); ρe = similar(ρ); βe = similar(β)
    for _ in 1:maxcycle
        copyto!(ρ0, ρ)
        pass!(ρ, β)
        copyto!(ρ1, ρ)
        pass!(ρ, β)
        gn = _phy_between_obj(b, ρ, β)
        r2 = 0.0; v2 = 0.0
        @inbounds for t in eachindex(ρ)
            r = ρ1[t] - ρ0[t]
            v = (ρ[t] - ρ1[t]) - r
            r2 += r^2; v2 += v^2
        end
        if r2 > 0 && v2 > 0
            a = max(1.0, sqrt(r2 / v2))
            @inbounds for t in eachindex(ρ)
                r = ρ1[t] - ρ0[t]
                ρe[t] = ρ0[t] + 2 * a * r + a^2 * ((ρ[t] - ρ1[t]) - r)
            end
            copyto!(βe, β)
            _phy_between_gls!(βe, b, ρe)
            pass!(ρe, βe)
            ge = _phy_between_obj(b, ρe, βe)
            if ge < gn
                copyto!(ρ, ρe); copyto!(β, βe); gn = ge
            end
        end
        done = !(g - gn > tol * (1 + abs(gn)))
        g = gn
        done && break
    end
    return g
end

# Shifts c for the starts sign(m0 - c d): one inside each interval between
# neighbouring sign changes m0[t] / d[t] that meets (-w, w), and one beyond each
# end. The interval that holds c = 0 is left out (it is the unshifted start).
function _phy_pencil_shifts(m0::AbstractVector, d::AbstractVector, w::Float64)
    cuts = Float64[]
    for t in eachindex(m0)
        d[t] == 0 && continue
        c = m0[t] / d[t]
        isfinite(c) && push!(cuts, c)
    end
    isempty(cuts) && return Float64[]
    sort!(cuts)
    width = cuts[end] > cuts[1] ? cuts[end] - cuts[1] : (cuts[1] != 0 ? abs(cuts[1]) : 1.0)
    shifts = Float64[]
    for i in 0:length(cuts)
        lo = i == 0 ? -Inf : cuts[i]
        hi = i == length(cuts) ? Inf : cuts[i + 1]
        (hi > lo && lo < w && hi > -w) || continue
        lo < 0 < hi && continue
        push!(shifts, i == 0 ? hi - width : i == length(cuts) ? lo + width : (lo + hi) / 2)
    end
    return shifts
end

# Sign patterns s of Σ_phy to try, each with the scale v of one draw from
# N(0, s s' .* Σ_phy) (`_phy_unique_mean_scale`). The first is s = 1, the best
# pattern in the strong-signal limit when Σ_phy has no negative entry. With
# negative entries the best pattern depends on Σ_phy: the candidates are the sign
# patterns of its four leading eigenvectors and the pattern reached from the
# first of them by single flips that raise the strong-signal likelihood.
function _phy_unique_sign_patterns(Σ_phy::AbstractMatrix)
    S = Matrix{Float64}(Σ_phy)
    p = size(S, 1)
    patterns = Tuple{Vector{Float64}, Vector{Float64}}[(ones(Float64, p), _phy_unique_mean_scale(S))]
    any(<(0), S) || return patterns
    scale(s) = _phy_unique_mean_scale(s .* S .* s')
    # -2 log-likelihood of the best scales in pattern s is 2p minus this value
    function value(s)
        w = [x > 0 ? 1 / x : 0.0 for x in scale(s)]
        return dot(w, (s .* S .* s') * w) - 2 * sum(x -> x > 0 ? log(x) : 0.0, w)
    end
    vecs = eigen(Symmetric(S)).vectors
    lead = [[x < 0 ? -1.0 : 1.0 for x in @view vecs[:, p + 1 - k]] for k in 1:min(p, 4)]
    s = copy(lead[1]); h = value(s)
    for _ in 1:20
        t_best = 0; h_best = h
        for t in 1:p
            s[t] = -s[t]
            ht = value(s)
            s[t] = -s[t]
            if ht > h_best + 1e-10
                h_best = ht; t_best = t
            end
        end
        t_best == 0 && break
        s[t_best] = -s[t_best]; h = h_best
    end
    push!(lead, s)
    for s in lead
        any(q -> q[1] == s || q[1] == -s, patterns) && continue
        push!(patterns, (s, scale(s)))
    end
    return patterns
end

# Starts (ρ, β) for the descent at one site covariance. Every start is a closed
# form s .* x ./ (σ v): the strong-signal scales for a vector x of trait means,
# in the sign pattern of x turned by a sign pattern (s, v) of Σ_phy. `σ` turns
# raw means into ρ units. For each sign pattern of Σ_phy:
#   1. x = m(β0).
#   2. For each fixed-effect column j with site means d = X̄[:, j]: x = m - c d at
#      β0[j] + c, one start for each sign pattern met as c runs over the line.
#   3. For each site-factor column d = Λ[:, k]: x = m - c d, the trait means
#      after taking out a site-mean score c. A score is N(0, 1/n), so only the
#      patterns with |c| < 4 / sqrt(n) are tried.
function _phy_between_starts(b::_PhyBetween, σ::Float64, β0::Vector{Float64},
                             Λ::AbstractMatrix, patterns)
    p = length(b.ybar)
    m0 = _phy_between_mean(b, β0)
    closed(x, s, vs) = [vs[t] > 0 ? s[t] * x[t] / (σ * vs[t]) : 0.0 for t in 1:p]
    starts = Tuple{Vector{Float64}, Vector{Float64}}[]
    for (s, vs) in patterns
        push!(starts, (closed(m0, s, vs), copy(β0)))
        for j in eachindex(β0)
            d = @view b.Xbar[:, j]
            for c in _phy_pencil_shifts(m0, d, Inf)
                β = copy(β0); β[j] += c
                push!(starts, (closed(m0 .- c .* d, s, vs), β))
            end
        end
        for k in axes(Λ, 2)
            d = @view Λ[:, k]
            for c in _phy_pencil_shifts(m0, d, 4 / sqrt(b.n))
                push!(starts, (closed(m0 .- c .* d, s, vs), copy(β0)))
            end
        end
    end
    return starts
end

# `params` with the loadings of the site factors replaced by the PPCA loadings of
# the within-site scatter of y - Xβ (trait means taken out), in σ_eps units. The
# within-site scatter does not depend on the phylogenetic draw, so without a
# covariate that varies between sites this site covariance is the same whichever
# mode the fit is in (with one it moves with the fitted slope). A fit that
# explains trait means with the site factors has its loadings bent towards those
# means; a better mode can then be above the fit at the fitted site covariance
# and below it at this one.
function _phy_unique_within_params(params::Vector{Float64}, y::AbstractMatrix, X,
                                   K::Integer, β_range::UnitRange{Int},
                                   b_range::UnitRange{Int})
    resid = Matrix{Float64}(y)
    for (k, j) in enumerate(β_range)
        resid .-= params[j] .* @view X[:, :, k]
    end
    Λ, σ = ppca_init(resid .- mean(resid, dims = 2), K)
    out = copy(params)
    out[b_range] .= pack_lambda(Λ ./ max(σ, 1e-3))
    return out
end

# Scale factors tried along the ray of a start before the descent. When Σ_phy is
# nearly singular (identical tips) g has a long narrow valley, along which the
# coordinate descent can stop far from the minimum. A start of the right size gets
# there.
const _PHY_MODE_RAY = 2.0 .^ (-3:0.5:3)

# Lowest point found for (ρ, β) at the site covariance of `params`, written back
# into a copy of `params`; `nothing` when no point was found that is below the
# one in `params` by the fitter's margin (1e-8 on the negative log-likelihood,
# 2e-8 on g). `β_range` and `ρ_range` locate β and ρ in `params`; `patterns` is
# `_phy_unique_sign_patterns(Σ_phy)`.
#
# Each start is descended from every local minimum of g along its ray.
#
# For a Σ_phy with negative entries the best sign pattern is a combinatorial
# property of Σ_phy and the starts cover it less well. The signs of the best
# point so far (the point in `params` when no start beat it) are then turned,
# one trait and one sign pattern of Σ_phy at a time, each followed by a descent;
# the best such move is taken and the round repeated while it lowers g, at most
# three times (the fitter calls again after a restart).
function _phy_unique_mode_candidate(params::Vector{Float64}, y::AbstractMatrix, X,
                                    spec::NamedTuple, Σ_phy::AbstractMatrix,
                                    β_range::UnitRange{Int}, ρ_range::UnitRange{Int},
                                    patterns)
    rec = profile_recover(params, y; spec = spec, X = X, Σ_phy = Σ_phy,
                          profile_beta = false)
    b = _phy_between(rec, y, X, length(β_range), Σ_phy)
    Λ = rec.Λ_W === nothing ? rec.Λ_B : hcat(rec.Λ_B, rec.Λ_W)
    ρ_best = params[ρ_range]
    β_best = params[β_range]
    g_fit = _phy_between_obj(b, ρ_best, β_best)
    isfinite(g_fit) || return nothing
    g_best = g_fit
    for (ρ0, β0) in _phy_between_starts(b, rec.σ_eps, β_best, Λ, patterns)
        ray = [_phy_between_obj(b, κ .* ρ0, β0) for κ in _PHY_MODE_RAY]
        for i in eachindex(ray)
            isfinite(ray[i]) || continue
            (i == firstindex(ray) || ray[i] < ray[i - 1]) || continue
            (i == lastindex(ray) || ray[i] <= ray[i + 1]) || continue
            ρ = _PHY_MODE_RAY[i] .* ρ0
            β = copy(β0)
            g = _phy_between_descend!(ρ, β, b)
            if g < g_best
                g_best = g; ρ_best = ρ; β_best = β
            end
        end
    end
    p = length(ρ_best)
    turns = Vector{Float64}[]
    if length(patterns) > 1
        append!(turns, [[t == k ? -1.0 : 1.0 for t in 1:p] for k in 1:p])
        append!(turns, [patterns[i][1] for i in 2:length(patterns)])
    end
    for _ in 1:3
        isempty(turns) && break
        ρ_from = ρ_best; β_from = β_best
        improved = false
        for s in turns
            ρ = s .* ρ_from
            β = copy(β_from)
            g = _phy_between_descend!(ρ, β, b)
            if g < g_best - 1e-9 * (1 + abs(g_best))
                g_best = g; ρ_best = ρ; β_best = β
                improved = true
            end
        end
        improved || break
    end
    g_best < g_fit - 2e-8 || return nothing
    out = copy(params)
    out[β_range] .= β_best
    out[ρ_range] .= ρ_best
    return out
end
