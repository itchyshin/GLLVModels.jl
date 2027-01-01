# REML for Gaussian models with a relatedness matrix that depends on one estimated number
# (issue #2172): the range of a spatial field, an AR1 correlation or an OU rate. Internal;
# nothing here is exported.
#
# One or more terms share C(ρ), with ρ on the scale of the search: log κ, atanh φ or the log
# rate. With θ the parameters of an ordinary `_REMLModel` (gaussian_reml_engine.jl),
#
#   g(ρ) = min over θ of f(θ, ρ),   g' = ∂f/∂ρ,   g'' = f_ρρ − f_ρθ H⁻¹ f_θρ   at θ̂(ρ),
#
# with H = f_θθ. Each g(ρ) is one `_reml_ai` fit at a fixed C. The search takes g over a grid,
# then safeguarded Newton steps on g in the bracket of each low grid minimum, each fit started
# from the one at the nearest ρ. f_ρ, f_ρρ and f_θρ are central differences of f and of its
# exact gradient.
#
# For each term C(ρ) is divided by `scale`, the mean variance over the rows that X leaves of it
# with S = I. The loadings then keep their size as ρ moves. The mean diagonal of C does not do
# that: with a range far beyond the domain the field is almost constant, a mean in X absorbs
# almost all of it, and S grows without limit. S / scale goes with the C(ρ) the builder returns.
# y, X and the rows are the same at every ρ, so the values can be compared.

#    _REMLRelation(name, lower, upper, generic, build, restrict = nothing)
#
# C(ρ) for lower ≤ ρ ≤ upper. `build(ρ)` gives C as a dense `Matrix`, or a sparse factor F with
# C = F Fᵀ. Near both ends g is flat: an estimate there is an edge, reported as `name`. The
# search starts at `generic`, where C is neither near the identity nor near a constant.
# `restrict(seen)`, if given, is the same relation when only the levels `seen` have data.
struct _REMLRelation
    name::String
    lower::Float64
    upper::Float64
    generic::Float64
    build::Function
    restrict::Union{Nothing, Function}
end
_REMLRelation(name, lower, upper, generic, build) =
    _REMLRelation(name, lower, upper, generic, build, nothing)

#    _reml_spde_relation(nodes, tris, locs; α = 2)
#
# The Matérn field of `spde_precision` with τ = 1 at the rows of `locs`; ρ = log κ. Level i is
# row i of `locs`. C = A Q⁻¹ Aᵀ comes from K = κ² Cdiag + G, whose condition number is the square
# root of that of Q when α = 2. κ runs from 0.1 over the size of the mesh to 100 over its
# shortest edge.
function _reml_spde_relation(nodes::AbstractMatrix, tris::AbstractMatrix{<:Integer},
        locs::AbstractMatrix; α::Integer = 2)
    α in (1, 2) || throw(ArgumentError("α must be 1 or 2; got $α"))
    Cdiag, G = spde_fem(nodes, tris)
    At = sparse(spde_projector(nodes, tris, locs)')
    function build(ρ)
        K = spde_precision(Cdiag, G, exp(ρ), 1.0; α = 1)
        B = cholesky(Symmetric(K)) \ Matrix(At)
        C = α == 1 ? At' * B : (B .*= sqrt.(Cdiag); B' * B)
        return Matrix(Symmetric(C))
    end
    size_ = _spde_domain_extent(nodes)
    return _REMLRelation("range", log(0.1 / size_), log(100 / _spde_min_edge(nodes, tris)),
        log(sqrt(8) / (size_ / 3)), build)
end

#    _reml_series_relation(structure, series, time)
#
# `:ar1` (correlation φ^gap, integer gaps, ρ = atanh φ) or `:ou` (exp(−rate · gap), ρ = log
# rate) within each series. Level i is occasion i, in series `series[i]` at `time[i]`; an
# occasion is given once. Only the occasions in `seen` count, for the gaps too: the others have
# no data and their rows of C are zero. When every gap is even φ and −φ are the same model, and
# φ ≥ 0.
function _reml_series_relation(structure::Symbol, series::AbstractVector,
        time::AbstractVector{<:Real}; seen = eachindex(time))
    structure in (:ar1, :ou) || throw(ArgumentError("structure must be :ar1 or :ou; got :$structure"))
    length(series) == length(time) || throw(ArgumentError("series and time differ in length"))
    all(isfinite, time) || throw(ArgumentError("time must be finite"))
    structure === :ar1 && !all(isinteger, time) &&
        throw(ArgumentError("AR1 needs integer times"))
    rows = Dict{eltype(series), Vector{Int}}()
    for i in seen
        push!(get!(rows, series[i], Int[]), i)
    end
    chains = [sort!(rows[s]; by = i -> time[i]) for s in unique(series[seen])]
    gaps = [Float64.(diff(time[c])) for c in chains]
    all(g -> all(>(0), g), gaps) || throw(ArgumentError("a series has two occasions at one time"))
    any(!isempty, gaps) || throw(ArgumentError(
        "no series has two occasions, so the correlation in time cannot be estimated"))
    # x is log |φ| or minus the rate. The Cholesky factor of a Markov chain, by row.
    function factor(x, negative)
        I_, J_, V_ = Int[], Int[], Float64[]
        for (c, g) in zip(chains, gaps)
            row = [1.0]
            for j in eachindex(c)
                if j > 1
                    r = exp(x * g[j - 1])
                    row .*= negative && isodd(g[j - 1]) ? -r : r
                    push!(row, sqrt(-expm1(2 * x * g[j - 1])))
                end
                append!(I_, fill(c[j], j))
                append!(J_, view(c, 1:j))
                append!(V_, row)
            end
        end
        return dropzeros!(sparse(I_, J_, V_, length(time), length(time)))
    end
    low = minimum(minimum, filter(!isempty, gaps))
    span = maximum(sum, gaps)
    restrict(seen) = _reml_series_relation(structure, series, time; seen)
    structure === :ou && return _REMLRelation("OU rate", log(1e-3 / span), log(20 / low),
        log(log(2) / low), ρ -> factor(-exp(ρ), false), restrict)
    even = all(g -> all(iseven, g), gaps)
    # atanh φ for φ = exp(−x), and log |tanh ρ|, both exact near φ = 1: times can be in seconds.
    at(x) = -log(tanh(x / 2)) / 2
    upper = at(1e-3 / span)
    return _REMLRelation("AR1", even ? at(log(1e6) / low) : -upper, upper, at(log(2) / low),
        ρ -> factor(log1p(-2 / (exp(2 * abs(ρ)) + 1)), ρ < 0), restrict)
end

#    _REMLProfile(y, X, terms, on, relation; resid, known, shape = nothing)
#
# `_REMLModel` with C(ρ) in the terms numbered `on`; these are given without C or factor, and
# their levels are the levels of `relation`. `shape = (p, n)` says that the rows are the cells of
# a complete p×n matrix, in order; `_reml_rotate` is then tried. The relation is restricted to the
# levels that have data.
struct _REMLProfile
    y::Vector{Float64}
    X::Matrix{Float64}
    terms::Vector{_REMLTerm}
    on::Vector{Int}
    relation::_REMLRelation
    resid::Vector{Int}
    known::VecOrMat{Float64}
    shape::Union{Nothing, Tuple{Int, Int}}
end

function _REMLProfile(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        terms::AbstractVector{_REMLTerm}, on, relation::_REMLRelation;
        resid::AbstractVector{<:Integer} = ones(Int, length(y)),
        known::AbstractVecOrMat{<:Real} = zeros(length(y)), shape = nothing)
    on = collect(Int, on)
    !isempty(on) && all(in(eachindex(terms)), on) || throw(ArgumentError(
        "on must number the terms that use the relation"))
    all(k -> terms[k].C === nothing && terms[k].factor === nothing, on) || throw(ArgumentError(
        "a term that uses the relation takes no C or factor of its own"))
    relation.restrict === nothing ||
        (relation = relation.restrict(sort!(unique(reduce(vcat, terms[k].level for k in on)))))
    return _REMLProfile(y, X, terms, on, relation, resid, known, shape)
end

# The terms at ρ, and the scale of each one in `on`.
function _reml_profile_terms(P::_REMLProfile, ρ::Real)
    A = P.relation.build(ρ)
    v = A isa Matrix ? diag(A) : _reml_row_ss(A)
    Q = size(P.X, 2) == 0 ? P.X : Matrix(qr(P.X).Q)
    terms = copy(P.terms)
    scale = map(P.on) do k
        t = terms[k]
        maximum(t.level) <= length(v) || throw(ArgumentError(
            "term \"$(t.name)\" has more levels than the relation"))
        m, N = size(t.W)
        # Σ_i w_i e_g(i)ᵀ q_i for each weight and each column q of Q
        U = zeros(length(v), m * size(Q, 2))
        for j in axes(Q, 2), i in 1:N, l in 1:m
            U[t.level[i], (j - 1) * m + l] += t.W[l, i] * Q[i, j]
        end
        all_ = sum(v[t.level[i]] * sum(abs2, view(t.W, :, i)) for i in 1:N)
        c = (all_ - (A isa Matrix ? dot(U, A * U) : sum(abs2, A' * U))) / sum(abs2, t.W)
        # Nothing is left of a term that X absorbs; `_reml_check` refuses it.
        c > 1e-12 * all_ / sum(abs2, t.W) || (c = all_ / sum(abs2, t.W))
        terms[k] = A isa Matrix ?
            _REMLTerm(t.name, t.level, t.W, A ./ c, nothing, t.K, t.shape) :
            _REMLTerm(t.name, t.level, t.W, nothing, A ./ sqrt(c), t.K, t.shape)
        c
    end
    return terms, scale
end

# The model at ρ, and the scales.
function _reml_profile_model(P::_REMLProfile, ρ::Real)
    terms, scale = _reml_profile_terms(P, ρ)
    if P.shape !== nothing && P.known isa Vector
        # `_reml_rotate` reads the data and the terms only, so the designs, slow for a dense C,
        # are made after it.
        bare = _REMLModel(P.y, P.X, terms, P.resid, P.known, spzeros(length(P.y), 0),
            maximum(P.resid), SparseMatrixCSC{Float64, Int}[], Vector{Float64}[], false, false)
        M = _reml_rotate(bare, P.shape...; factors = true)
        M === bare || return M, scale
    end
    return _REMLModel(P.y, P.X, terms; resid = P.resid, known = P.known), scale
end

# `_reml_check` at the generic ρ. Where C(ρ) is near the identity a term can be confounded with
# the residual; that is an edge of the fit, not a fault of the model.
function _reml_profile_check(P::_REMLProfile)
    terms, _ = _reml_profile_terms(P, P.relation.generic)
    return _reml_check(_REMLModel(P.y, P.X, terms; resid = P.resid, known = P.known))
end

# The inner fit at ρ, from θ0 in the units of the data. After a quick fit `full` finishes it.
function _reml_profile_fit(P::_REMLProfile, ρ::Real, θ0; quick::Bool = false, kwargs...)
    M, scale = _reml_profile_model(P, ρ)
    a = _reml_ai(M, θ0; quick, kwargs...)
    return (; ρ = Float64(ρ), M, scale, a, f = a.value, quick)
end

# Is every term that uses ρ zero? Then g does not depend on ρ.
_reml_profile_none(P::_REMLProfile, pt) =
    all(k -> all(iszero, pt.a.theta[_reml_ranges(P.terms)[k]]), P.on)

# Derivatives of f at a fitted point, θ in the coordinates of the inner search: g' and g'', H and
# f_θρ over the free parameters, and the change with ρ of θ̂, of log `scale` and of β̂.
# `nothing` where the inner fit gave no usable H.
function _reml_profile_slopes(P::_REMLProfile, pt)
    pt.a.converged && !pt.quick || return nothing
    (; v, Bs, s) = pt.a.inner
    h = 3e-3
    θ, free = v.pt.θ, v.free
    G = [zeros(length(θ)) for _ in 1:2]
    Ms = map((pt.ρ + h, pt.ρ - h)) do ρ
        M, scale = _reml_profile_model(P, ρ)
        (_reml_rebase(M, Bs, s), scale)
    end
    up, down = (_reml_value_grad!(G[i], θ, Ms[i][1]) for i in 1:2)
    isfinite(up) && isfinite(down) || return nothing
    c = (G[1][free] .- G[2][free]) ./ 2h
    dθ = zeros(length(θ))
    isempty(free) || (dθ[free] = -(cholesky(Symmetric(v.H)) \ c))
    β = [_reml_state(θ .+ e .* dθ, M) for (e, (M, _)) in zip((h, -h), Ms)]
    any(isnothing, β) && return nothing
    return (; g1 = (up - down) / 2h, g2 = (up - 2v.pt.f + down) / h^2 + dot(c, dθ[free]), c, dθ,
        dscale = (log.(Ms[1][2]) .- log.(Ms[2][2])) ./ 2h,
        dβ = (β[1].β .- β[2].β) .* (s / 2h))
end

#    _reml_profile(P::_REMLProfile; spread = 0, algorithm = :ai_reml, max_steps = 100,
#                  iterations = 1000)
#        -> (; rho, theta, value, converged, status, edges, algorithm, fallback_used,
#              iterations, evaluations, scale, fit, M, slopes, points)
#
# Minimise f over θ and ρ. `theta` is in the units of the data, for the `scale`d C(ρ); `fit` is
# the `_reml_ai` result at `rho` on the model `M`. `status` is
#   :interior    an ordinary maximum of the restricted likelihood;
#   :edge        a maximum with the variances in `edges` at zero, or with ρ at an end of its
#                range (`edges` then has the name of the relation). `rho` is `NaN` where every
#                term that uses it is zero;
#   :flat        the data do not determine ρ, though no end and no zero variance is as good. With
#                "sign of AR1" in `edges` they determine |φ| only: φ and −φ fit equally well, and
#                the answer has φ ≥ 0;
#   :no_maximum  as in `_reml_ai`;
#   :failed      the search did not finish.
# `converged` is true for the first two. Of several maxima over ρ the best one found is kept; a
# better one between grid points can be missed. `spread` is that of `_reml_ai`, used at the
# generic ρ and again at the answer. `iterations` counts the steps of every inner fit,
# `evaluations` the inner fits, and `points` holds (ρ, g(ρ)) for each of them.
function _reml_profile(P::_REMLProfile; spread::Integer = 0, algorithm::Symbol = :ai_reml,
        max_steps::Integer = 100, iterations::Integer = 1000)
    R = P.relation
    pts = []
    # On the way to the answer a good value is enough. Where a term is confounded with the
    # residual an inner fit cannot finish, so the quick ones are also kept short.
    function quick(ρ, θ0)
        pt = _reml_profile_fit(P, ρ, θ0; quick = true, algorithm, max_steps = min(max_steps, 20),
            iterations = min(iterations, 100))
        push!(pts, pt)
        return pt
    end
    # Another quick fit at the same ρ, kept if it is lower.
    function lower(pt, θ0)
        a = _reml_ai(pt.M, θ0; quick = true, algorithm, max_steps = min(max_steps, 20),
            iterations = min(iterations, 100))
        new = merge(pt, (; a, f = a.value, quick = true))
        push!(pts, new)
        return new.f < pt.f - tol(pt) ? new : pt
    end
    function full(pt; θ0 = pt.a.theta, spread = 0)
        pt.quick || θ0 !== pt.a.theta || return pt
        a = _reml_ai(pt.M, θ0; spread, algorithm, max_steps, iterations)
        new = merge(pt, (; a, f = a.value, quick = false))
        push!(pts, new)
        return new
    end
    tol(pt) = pt.a.inner === nothing ? 0.0 : pt.a.inner.v.pt.tol

    # The grid, outwards from the generic ρ. Each fit starts from the one before it and also from
    # scratch: the inner maximum followed so far, or a field of zero, need not be the best here.
    M, scale = _reml_profile_model(P, R.generic)
    a = _reml_ai(M; spread, algorithm, max_steps, iterations)
    first_ = (; ρ = R.generic, M, scale, a, f = a.value, quick = false)
    push!(pts, first_)
    for stop in (R.lower, R.upper)
        k = max(1, ceil(Int, abs(stop - R.generic)))
        pt = first_
        for j in 1:k
            pt = lower(quick(j == k ? stop : R.generic + j * (stop - R.generic) / k, pt.a.theta),
                nothing)
        end
    end

    # Newton steps on g from `pt`, kept between a and b. The inner fit can change to another
    # maximum on the way, so an end that g still falls beyond is moved out.
    function refine(pt, a, b)
        for _ in 1:30
            pt = full(pt)
            if !pt.a.converged
                new = full(pt; θ0 = nothing)
                new.a.converged && new.f <= pt.f + tol(new) && (pt = new)
            end
            _reml_profile_none(P, pt) && return pt, nothing
            d = _reml_profile_slopes(P, pt)
            d === nothing && return pt, nothing
            (d.g1 >= 0 && pt.ρ <= R.lower || d.g1 <= 0 && pt.ρ >= R.upper) && return pt, d
            gain = d.g2 > 0 ? d.g1^2 / 2d.g2 : Inf
            gain <= tol(pt) && return pt, d
            d.g1 < 0 && pt.ρ >= b && (b = min(pt.ρ + 1, R.upper))
            d.g1 > 0 && pt.ρ <= a && (a = max(pt.ρ - 1, R.lower))
            t = d.g2 > 0 ? clamp(pt.ρ - d.g1 / d.g2, a, b) : ((d.g1 > 0 ? a : b) + pt.ρ) / 2
            new = nothing
            for _ in 1:(gain > 1e-7 ? 12 : 1)
                new = quick(t, _reml_profile_ahead(pt, d, t))
                new.f <= pt.f + tol(pt) && break
                new = lower(new, pt.a.theta)            # the start was poor, or g is higher here
                new.f <= pt.f + tol(pt) && break
                d.g1 > 0 ? (a = t) : (b = t)
                t = (t + pt.ρ) / 2
                new = nothing
            end
            # No lower point: at the limit of rounding, or a failure.
            new === nothing && return pt, gain > 1e-7 ? nothing : d
            d.g1 > 0 ? (b = pt.ρ) : (a = pt.ρ)
            pt = new
        end
        return pt, nothing
    end
    # Every ρ once, with its lowest fit.
    function lowest()
        out = sort(pts; by = p -> (p.ρ, p.f))
        return out[[i == 1 || out[i].ρ != out[i - 1].ρ for i in eachindex(out)]]
    end
    # From the nearest points of the grid on both sides.
    around(pt) = refine(pt, maximum(p.ρ for p in grid if p.ρ < pt.ρ; init = R.lower),
        minimum(p.ρ for p in grid if p.ρ > pt.ρ; init = R.upper))

    # Halve the steps where g is near its lowest: a shallow minimum can hide between two points.
    grid = lowest()
    top = minimum(p -> p.f, grid) + 1
    for (p, q) in zip(grid, grid[2:end])
        min(p.f, q.f) <= top && lower(quick((p.ρ + q.ρ) / 2, (p.f < q.f ? p : q).a.theta), nothing)
    end
    grid = lowest()
    is_low(i) = grid[i].f <= grid[max(i - 1, 1)].f && grid[i].f <= grid[min(i + 1, end)].f
    low = [grid[i] for i in eachindex(grid) if is_low(i)]
    # A minimum between two points, neither of them lower than its neighbours, shows in the sign of g'.
    falls = [p.f <= top ? _reml_profile_falls(P, p) : 0 for p in grid]
    for i in 1:(length(grid) - 1)
        falls[i] > 0 && falls[i + 1] < 0 && !is_low(i) && !is_low(i + 1) &&
            push!(low, grid[i].f < grid[i + 1].f ? grid[i] : grid[i + 1])
    end
    sort!(low; by = p -> p.f)
    found = [around(p) for p in low[1:min(end, 4)] if p.f <= low[1].f + 3]
    best, slopes = argmin(x -> x[1].f, found)
    # From scratch at the answer: the inner fits can have followed a maximum that is not the best.
    again = full(best; θ0 = nothing, spread)
    again.f < best.f - 1e-7 && ((best, slopes) = around(again))
    # Can φ and −φ be told apart? Only where C(0) is worse than both is there a sign to ask for.
    same = false
    for _ in 1:2
        R.name == "AR1" && R.lower < 0 && !_reml_profile_none(P, best) || break
        side = argmin(p -> (abs(p.ρ + best.ρ), p.f), pts)
        other = lower(quick(-best.ρ, side.a.theta), nothing)
        other.f <= best.f + 1e-3 && (other = full(other))
        if other.f < best.f - 1e-6
            best, slopes = around(other)
            continue
        end
        same = other.a.converged && other.f <= best.f + 1e-6 &&
            lower(quick(0.0, best.a.theta), nothing).f > best.f + 1e-6
        same && best.ρ < 0 && (best = other)
        break
    end
    return _reml_profile_verdict(P, best, slopes, pts, full; same)
end

# θ̂ at a nearby ρ, to first order, in the units of the data. A residual SD changes by a factor of
# e at most: the line for its log is no guide far from `pt`.
function _reml_profile_ahead(pt, slopes, ρ::Real)
    (; v, Bs, s) = pt.a.inner
    step = (ρ - pt.ρ) .* slopes.dθ
    o = length(step) - pt.M.nresid
    step[(o + 1):end] .= clamp.(step[(o + 1):end], -1, 1)
    return _reml_change(v.pt.θ .+ step, pt.M, [Matrix(B') for B in Bs], 1 / s)
end

# 1 if g falls with ρ at a fitted point, -1 if it rises, 0 if that cannot be told. At θ̂ the slope
# of g is that of f with θ held.
function _reml_profile_falls(P::_REMLProfile, pt)
    _reml_profile_none(P, pt) && return 0
    h = pt.ρ + 3e-3 <= P.relation.upper ? 3e-3 : -3e-3
    f = _reml_value(pt.a.theta, _reml_profile_model(P, pt.ρ + h)[1])
    return isfinite(f) && isfinite(pt.f) ? Int(sign((pt.f - f) * h)) : 0
end

# The status of the answer `best`, given every inner fit made.
function _reml_profile_verdict(P::_REMLProfile, best, slopes, pts, full; same::Bool = false)
    R = P.relation
    near = best.f + 1e-6
    none(pt) = _reml_profile_none(P, pt)
    done(pt, status, edges; rho = pt.ρ, slopes = nothing) = (; rho, theta = pt.a.theta,
        value = pt.f, converged = status in (:interior, :edge), status, edges,
        algorithm = pt.a.algorithm, fallback_used = pt.a.fallback_used,
        iterations = sum(p -> p.a.iterations, pts), evaluations = length(pts), pt.scale,
        fit = pt.a, pt.M, slopes, points = sort!([(p.ρ, p.f) for p in pts]))
    best.a.status === :no_maximum && return done(best, :no_maximum, best.a.edges)
    for p in sort(filter(p -> p.f <= near && none(p), pts); by = p -> p.f)
        pt = full(p)
        pt.a.converged && none(pt) && return done(pt, :edge, pt.a.edges; rho = NaN)
    end
    # Is every fit from `best` to an end as good as `best`?
    ends = [argmin(p -> (abs(p.ρ - e), p.f), pts) for e in (R.lower, R.upper)]
    lowest = Dict{Float64, Float64}()
    for p in pts
        lowest[p.ρ] = min(p.f, get(lowest, p.ρ, Inf))
    end
    level = [all(f <= near for (ρ, f) in lowest if
             min(e.ρ, best.ρ) <= ρ <= max(e.ρ, best.ρ)) for e in ends]
    all(level) && return done(best, :flat, best.a.edges)
    same && return done(best, :flat, vcat(best.a.edges, "sign of $(R.name)"))
    if any(level)
        pt = full(ends[findfirst(level)])
        return done(pt, :edge, vcat(pt.a.edges, R.name))
    end
    slopes === nothing && return done(best, :failed, best.a.edges)
    # A standard error of ρ wider than the whole range.
    slopes.g2 * (R.upper - R.lower)^2 > 1 || return done(best, :flat, best.a.edges)
    return done(best, best.a.status, best.a.edges; slopes)
end

# The inner result with H replaced by H − f_θρ f_ρθ / f_ρρ, the inverse of the joint covariance of
# θ: `_reml_se` and `_reml_total_se` of it then allow for the estimation of ρ. With
# v = 1 / g'' and d = dθ̂/dρ, that covariance is H⁻¹ + v d dᵀ. With ρ at an end or without a
# meaning, the result as it is: ρ is then treated as known.
function _reml_profile_joint(r)
    (r.slopes === nothing || !r.fit.converged) && return r.fit
    (; c, dθ, g2) = r.slopes
    v = r.fit.inner.v
    frr = g2 - dot(c, dθ[v.free])
    return merge(r.fit, (; inner = merge(r.fit.inner, (; v = merge(v, (; H = v.H .- c .* c' ./ frr))))))
end

#    _reml_profile_total_se(r, P, ks) -> Matrix
#
# Standard errors of the sum over the terms `ks` (of one size m) of S / scale, with scale 1 for a
# term without C(ρ): the covariance that goes with C(ρ) as the builder returns it.
function _reml_profile_total_se(r, P::_REMLProfile, ks)
    m = size(P.terms[first(ks)].W, 1)
    r.fit.converged || return fill(NaN, m, m)
    Σ, Js = _reml_joint(_reml_profile_joint(r), r.M)
    ranges = _reml_ranges(P.terms)
    # The change of the sum with θ, and with ρ at a fixed θ.
    J, w = zeros(m^2, size(Σ, 1)), zeros(m^2)
    for k in ks
        i = findfirst(==(k), P.on)
        c = i === nothing ? 1.0 : r.scale[i]
        J[:, ranges[k]] .= Js[k] ./ c
        (i === nothing || r.slopes === nothing) && continue
        L = Matrix(_reml_sparse_L(P.terms[k], r.theta[ranges[k]]))
        w .-= (r.slopes.dscale[i] / c) .* vec(L * L')
    end
    V = vec(sum((J * Σ) .* J; dims = 2))
    r.slopes === nothing || (V .+= (2 .* w .* (J * r.slopes.dθ) .+ w .^ 2) ./ r.slopes.g2)
    se = reshape(sqrt.(max.(V, 0.0)), m, m)
    for i in 1:m                                            # a zero variance: its covariances too
        se[i, i] == 0 && (se[i, :] .= 0; se[:, i] .= 0)
    end
    return ifelse.(se .== 0, NaN, se)
end

#    _reml_profile_se(r, P) -> (; S, natural, σ, β, cov_β, ρ)
#
# Standard errors for a result of `_reml_profile`, from the joint observed Hessian of θ and ρ:
# `S` and `σ` as in `_reml_se`, `natural[i]` for S / scale of term `P.on[i]`, and `ρ` on the scale of
# the search. `cov_β` is (XᵀV⁻¹X)⁻¹ + Var(ρ) b bᵀ with b = dβ̂/dρ. `ρ` is `NaN` at an edge in ρ.
# At an end of the range where a term is confounded with the residual, `S`, `natural` and `σ` are
# `NaN`.
function _reml_profile_se(r, P::_REMLProfile)
    r.converged || throw(ArgumentError("no standard errors: the fit did not converge"))
    if !r.fit.converged
        st = _reml_state(r.theta, r.M)
        Ri = inv(st.R)
        S = [fill(NaN, size(t.W, 1), size(t.W, 1)) for t in P.terms]
        cov_β = Matrix(Ri * Ri')
        return (; S, natural = S[P.on], σ = fill(NaN, r.M.nresid), β = sqrt.(diag(cov_β)), cov_β,
            ρ = NaN)
    end
    joint = _reml_profile_joint(r)
    se = _reml_se(joint, r.M)
    natural = [_reml_profile_total_se(r, P, k:k) for k in P.on]
    r.slopes === nothing && return (; se.S, natural, se.σ, se.β, se.cov_β, ρ = NaN)
    (; dβ, g2) = r.slopes
    cov_β = se.cov_β .+ dβ .* dβ' ./ g2
    return (; se.S, natural, se.σ, β = sqrt.(diag(cov_β)), cov_β, ρ = 1 / sqrt(g2))
end
