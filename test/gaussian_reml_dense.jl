# Dense reference for the general Gaussian REML code (internal), shared by
# test/auto/test_gaussian_reml_general.jl and test/auto/test_gaussian_reml_engine.jl.
# The module shares no code with src/.
using GLLVModels, LinearAlgebra, ForwardDiff, StableRNGs

# Dense side: plain data and textbook formulas. This module does not load GLLVModels.
module REMLGeneralDense
using LinearAlgebra, ForwardDiff, StableRNGs

function term(name, level, W; C = nothing, K = size(W, 1), shape = :lower)
    return (; name, level = collect(Int, level), W = Matrix{Float64}(W), C, K, shape)
end
function design(y, X, terms; resid = ones(Int, length(y)), known = zeros(length(y)))
    return (; y = Vector{Float64}(y), X = Matrix{Float64}(X), terms = collect(terms),
        resid = collect(Int, resid), known = Float64.(known))
end
without_X(D) = merge(D, (; X = zeros(length(D.y), 0)))

function nterm(t)
    m = size(t.W, 1)
    t.shape === :diag && return m
    t.shape === :common && return 1
    return m * t.K - t.K * (t.K - 1) ÷ 2
end
npar(D) = sum(nterm, D.terms) + maximum(D.resid)
function term_range(D, name)
    o = 0
    for t in D.terms
        t.name == name && return (o + 1):(o + nterm(t))
        o += nterm(t)
    end
    error("no term $name")
end
resid_range(D) = (npar(D) - maximum(D.resid) + 1):npar(D)

# Lower-trapezoidal packing: the K diagonal entries, then below the diagonal by column.
function pack(L)
    m, K = size(L)
    return vcat([L[k, k] for k in 1:K], [L[i, k] for k in 1:K for i in (k + 1):m])
end
function factor(t, x)                       # S = L L'
    m = size(t.W, 1)
    t.shape === :diag && return Matrix(Diagonal(x))
    t.shape === :common && return Matrix(Diagonal(fill(x[1], m)))
    L = zeros(eltype(x), m, t.K)
    for k in 1:(t.K)
        L[k, k] = x[k]
    end
    pos = t.K
    for k in 1:(t.K), i in (k + 1):m
        L[i, k] = x[pos += 1]
    end
    return L
end

# S_k = L_k L_k' of every term.
function term_S(θ, D)
    o = 0
    return map(D.terms) do t
        L = factor(t, θ[(o + 1):(o + nterm(t))])
        o += nterm(t)
        L * L'
    end
end

# V[i,j] = Σ_k C_k[g_k(i), g_k(j)] w_k(i)' S_k w_k(j) + δ_ij (known_i + σ²_r(i)), or + known_ij for a matrix
function covariance_S(Ss, logσ, D)
    N = length(D.y)
    V = zeros(promote_type(eltype(logσ), map(eltype, Ss)...), N, N)
    for (t, S) in zip(D.terms, Ss)
        C = [t.C === nothing ? Float64(g == h) : t.C[g, h] for g in t.level, h in t.level]
        V .+= C .* (t.W' * S * t.W)
    end
    D.known isa Matrix && (V .+= D.known)
    for i in 1:N
        D.known isa Vector && (V[i, i] += D.known[i])
        D.resid[i] > 0 && (V[i, i] += exp(2logσ[D.resid[i]]))   # 0: known variance only
    end
    return V
end
covariance(θ, D) = covariance_S(term_S(θ, D), θ[resid_range(D)], D)

# Minus the restricted log-likelihood (minus the log-likelihood when X has no columns).
value(θ, D) = criterion(covariance(θ, D), D)
function criterion(V, D)
    N, q = size(D.X)
    c = cholesky(Symmetric(V))
    a = c.L \ D.y
    f = (N - q) * log(2π) + logdet(c) + dot(a, a)
    q == 0 && return f / 2
    B = c.L \ D.X
    s = cholesky(Symmetric(B' * B))
    b = B' * a
    return (f + logdet(s) - dot(b, s \ b)) / 2
end
gradient(θ, D) = ForwardDiff.gradient(t -> value(t, D), θ)

# The same value and gradient in 256 bits, for designs that double precision cannot check.
function big_value_gradient(θ, D)
    setprecision(BigFloat, 256) do
        B = (; y = big.(D.y), X = big.(D.X))
        f(t) = criterion(covariance(t, D), B)
        t, h = big.(θ), big"1e-25"
        g = map(eachindex(t)) do i
            e = zeros(BigFloat, length(t))
            e[i] = h
            (f(t + e) - f(t - e)) / 2h
        end
        (Float64(f(t)), Float64.(g))
    end
end

# The derivative of the value with respect to each symmetric S_k.
# ForwardDiff is not used here: on some machines it drops the derivative of an entry of S that
# is exactly zero.
function gradient_S(θ, D)
    Vi = inv(cholesky(Symmetric(covariance(θ, D))))
    XVi = D.X' * Vi
    P = size(D.X, 2) == 0 ? Vi : Vi - XVi' * ((XVi * D.X) \ XVi)
    α = P * D.y
    return map(D.terms) do t
        C = [t.C === nothing ? Float64(g == h) : t.C[g, h] for g in t.level, h in t.level]
        A = t.W * (C .* (P - α * α')) * t.W'
        (A + A') / 4
    end
end

# The same by central differences of the value, one entry of S at a time.
function difference_S(θ, D; h = 1e-4)
    Ss = term_S(θ, D)
    return map(eachindex(Ss)) do k
        function moved(a, b, step)
            T = map(copy, Ss)
            T[k][a, b] += step / 2
            T[k][b, a] += step / 2
            return criterion(covariance_S(T, θ[resid_range(D)], D), D)
        end
        [(8 * (moved(a, b, h) - moved(a, b, -h)) - (moved(a, b, 2h) - moved(a, b, -2h))) / 12h
         for a in axes(Ss[k], 1), b in axes(Ss[k], 1)]
    end
end

function generic(rng, D)
    k = npar(D) - maximum(D.resid)
    return vcat([rand(rng, (-1, 1)) * (0.4 + 0.6 * rand(rng)) for _ in 1:k],
        [-0.6 + 0.8 * rand(rng) for _ in 1:maximum(D.resid)])
end

# Which directions of θ change the likelihood? Columns are vec(L⁻¹ dV_i L⁻ᵀ), projected off X
# under REML and each scaled to length one; a null vector is a direction that cannot be seen.
function visible(D; reml = true, seed = 1)
    θ = generic(StableRNG(seed), D)
    N, r = length(D.y), npar(D)
    J = ForwardDiff.jacobian(t -> vec(covariance(t, D)), θ)
    L = cholesky(Symmetric(covariance(θ, D))).L
    q = reml ? size(D.X, 2) : 0
    A = q == 0 ? Matrix(1.0I, N, N) : (qr(L \ D.X).Q * Matrix(1.0I, N, N))[:, (q + 1):N]
    B = zeros((N - q)^2, r)
    len = ones(r)
    for i in 1:r
        M = L \ reshape(J[:, i], N, N) / L'
        b = vec(A' * M * A)
        norm(b) > 1e-9 * norm(M) && (len[i] = norm(b); B[:, i] = b ./ len[i])
    end
    # Thin SVD, padded to at least r rows (nullspace() would build the full square U).
    size(B, 1) < r && (B = vcat(B, zeros(r - size(B, 1), r)))
    s = svd(B)
    unseen = s.S .<= 1e-7
    Z = s.V[:, unseen]
    gap = all(unseen) ? 0.0 : minimum(s.S[.!unseen])       # smallest direction that is seen
    return (; nullity = count(unseen), touched = [norm(Z[i, :]) > 1e-4 for i in 1:r], gap,
        θ, null = Z ./ len)                                 # null vectors in θ
end

# The entries (i ≥ j) of one term's S that some unseen direction moves.
function moved_entries(D, seen, name)
    r = term_range(D, name)
    k = findfirst(t -> t.name == name, D.terms)
    J = ForwardDiff.jacobian(x -> vec(term_S(vcat(seen.θ[1:(first(r) - 1)], x,
            seen.θ[(last(r) + 1):end]), D)[k]), seen.θ[r])
    m = size(D.terms[k].W, 1)
    out = Set{Tuple{Int, Int}}()
    for v in eachcol(seen.null)
        S = reshape(J * v[r], m, m)
        top = maximum(abs, S)
        top <= 1e-8 * maximum(abs, v) && continue
        union!(out, [(i, j) for j in 1:m for i in j:m if abs(S[i, j]) > 1e-6 * top])
    end
    return sort!(collect(out))
end

# ---- layouts ----------------------------------------------------------------------------
function layout(p, n; reps = 1)             # trait runs fastest, then replicate, then site
    rows = [(t, s) for s in 1:n for _ in 1:reps for t in 1:p]
    return first.(rows), last.(rows)
end
indicators(id, m) = [Float64(id[i] == j) for i in eachindex(id), j in 1:m]
traitW(trait, p) = permutedims(indicators(trait, p))
onesW(N) = ones(1, N)
slopeW(x) = permutedims(hcat(ones(length(x)), x))
traitslopeW(trait, p, x) = traitW(trait, p) .* x'
spd(rng, G) = (B = randn(rng, G, G); Matrix(Symmetric(B * B' / G + 0.2I)))
function tree_cov(rng, n)                   # Brownian covariance on a random ultrametric tree
    clusters = [[i] for i in 1:n]
    d = zeros(n, n)
    h = 0.0
    while length(clusters) > 1
        h += 0.2 + rand(rng)
        a = popat!(clusters, rand(rng, 1:length(clusters)))
        b = popat!(clusters, rand(rng, 1:length(clusters)))
        d[a, b] .= h
        d[b, a] .= h
        push!(clusters, vcat(a, b))
    end
    return 1.0 .- d ./ h
end

# ---- random designs ---------------------------------------------------------------------
function random_design(seed)
    rng = StableRNG(seed)
    p, n, reps = rand(rng, 1:4), rand(rng, 4:8), rand(rng, 1:2)
    trait, site = layout(p, n; reps = reps)
    holes = rand(rng) < 0.4
    if holes
        keep = [rand(rng) > 0.2 for _ in trait]
        foreach(t -> keep[findfirst(==(t), trait)] = true, 1:p)
        holes = !all(keep)
        trait, site = trait[keep], site[keep]
    end
    N = length(trait)
    x = randn(rng, n)[site]
    z = randn(rng, N)
    tags = Symbol[]
    terms = map(1:rand(rng, 1:3)) do k
        grouping = rand(rng, (:site, :crossed, :trait, :row, :one))
        level, G = grouping === :site ? (site, n) :
            grouping === :trait ? (trait, p) :
            grouping === :row ? (collect(1:N), N) :
            grouping === :one ? (ones(Int, N), 1) :
            (G = rand(rng, 2:5); (rand(rng, 1:G, N), G))
        kind = rand(rng, (:traits, :slope, :ones, :traitslope))
        W = kind === :traits ? traitW(trait, p) : kind === :slope ? slopeW(z) :
            kind === :ones ? onesW(N) : traitslopeW(trait, p, x)
        m = size(W, 1)
        shape = rand(rng, (:lower, :diag, :common))
        K = shape === :lower ? rand(rng, 1:m) : m
        rel = rand(rng, (:identity, :dense, :singular))
        H = G + (rand(rng) < 0.2 ? 2 : 0)              # relatedness may hold unused levels
        C = nothing
        if rel === :dense
            C = spd(rng, H) .* rand(rng, (0.1, 1.0, 10.0))
        elseif rel === :singular
            B = randn(rng, H, max(1, H - 2))
            C = Matrix(Symmetric(B * B' / size(B, 2)))
        end
        push!(tags, grouping, kind, shape, rel)
        term("term$k", level, W; C = C, K = K, shape = shape)
    end
    resid = (p > 1 && rand(rng) < 0.5) ? trait : ones(Int, N)
    known = rand(rng) < 0.3 ? 0.5 .* rand(rng, N) : zeros(N)
    xkind = rand(rng, (:none, :intercepts, :slopes, :mean, :random))
    X = xkind === :none ? zeros(N, 0) : xkind === :intercepts ? indicators(trait, p) :
        xkind === :slopes ? hcat(indicators(trait, p), x) :
        xkind === :mean ? ones(N, 1) : hcat(ones(N), randn(rng, N, 2))
    (size(X, 2) > 0 && (N <= size(X, 2) || rank(X) < size(X, 2))) && (X = ones(N, 1))
    y = 1.3 .* randn(rng, N) .+ X * randn(rng, size(X, 2))
    D = design(y, X, terms; resid = resid, known = known)

    θ = zeros(npar(D))
    o = 0
    for t in D.terms
        b = 0.8 .* randn(rng, nterm(t))
        u = rand(rng)
        if u < 0.1
            b .= 0.0
        elseif u < 0.35
            b[rand(rng, eachindex(b))] = 0.0
        end
        any(iszero, b) && push!(tags, t.shape === :lower ? :zero_loading : :zero_sd)
        θ[(o + 1):(o + nterm(t))] = b
        o += nterm(t)
    end
    θ[resid_range(D)] = [-1.0 + 1.5 * rand(rng) for _ in 1:maximum(D.resid)]
    holes && push!(tags, :missing)
    maximum(resid) > 1 && push!(tags, :per_trait)
    any(!iszero, known) && push!(tags, :known)
    size(X, 2) == 0 && push!(tags, :q0)
    count(t -> length(unique(t.level)) > 1, D.terms) > 1 && push!(tags, :several)
    return D, θ, unique(tags)
end

# ---- designs large and sparse enough for the sparse factor -----------------------------
function sparse_cases()
    rng = StableRNG(31)
    out = []

    # A balanced ±1 covariate: entries of H cancel to exactly zero, while the two residual
    # groups (equal SDs) each still need them.
    site = repeat(1:40, inner = 4)
    N = length(site)
    x = repeat([-1.0, 1.0], N ÷ 2)
    D = design(randn(rng, N), ones(N, 1),
        [term("slopes", site, slopeW(x); shape = :diag),
            term("grp", rand(rng, 1:30, N), onesW(N); shape = :common)];
        resid = [v < 0 ? 1 : 2 for v in x])
    push!(out, ("exact cancellation in H", D, [1.0, 0.5, 0.75, 0.0, 0.0]))

    # Loadings across sites plus relatedness in blocks of four, with missing cells.
    trait, site = layout(4, 40)
    keep = [rand(rng) > 0.15 for _ in trait]
    trait, site = trait[keep], site[keep]
    N = length(trait)
    C = zeros(40, 40)
    for first in 1:4:37
        C[first:(first + 3), first:(first + 3)] = spd(rng, 4)
    end
    D = design(randn(rng, N), indicators(trait, 4),
        [term("site_load", site, traitW(trait, 4); K = 2),
            term("kin", site, traitW(trait, 4); C = C, K = 1)]; resid = trait)
    θ = generic(rng, D)
    push!(out, ("blocked C and missing cells", D, θ))
    zeroed = copy(θ)
    zeroed[[1, 3, 8, 9, 10, 11]] .= 0.0
    push!(out, ("zero loadings", D, zeroed))
    return out
end

# ---- variance that REML cannot see ------------------------------------------------------
# names: terms that must be in the message; absent: terms that must not be; ml: not seen by
# ML either; a, b: two different θ with the same dense restricted likelihood.
function lost(label, D, names, a, b; absent = String[], resid = false, ml = false)
    return (; label, D, names, absent, resid, ml, a = Float64.(a), b = Float64.(b))
end

function lost_cases()
    rng = StableRNG(2172)
    out = []

    # J_n ⊗ C across traits: the trait intercepts take all of it.
    trait, site = layout(4, 8)
    N = length(trait)
    D = design(randn(rng, N), indicators(trait, 4),
        [term("site_load", site, traitW(trait, 4); K = 1),
            term("trait_tree", trait, onesW(N); C = tree_cov(rng, 4), shape = :common)])
    a = [0.8, 0.5, -0.4, 0.3, 0.2, 0.0]
    push!(out, lost("tree across traits", D, ["trait_tree"], a, [a[1:4]; 5.0; a[6]];
        absent = ["site_load"]))

    trait, site = layout(3, 6)
    N = length(trait)
    D = design(randn(rng, N), indicators(trait, 3),
        [term("site_load", site, traitW(trait, 3); K = 1),
            term("single_group", ones(Int, N), traitW(trait, 3); K = 2)])
    a = [0.8, 0.5, -0.4, 0.3, 0.2, 0.1, -0.2, 0.4, 0.0]
    push!(out, lost("a grouping with one level", D, ["single_group"], a,
        [a[1:3]; 2.0; -1.0; 0.7; 1.5; -0.3; 0.0]; absent = ["site_load"]))

    trait, unit = layout(3, 5; reps = 3)
    N = length(trait)
    D = design(randn(rng, N), indicators(trait .+ 3 .* (unit .- 1), 15),
        [term("unit_sd", unit, traitW(trait, 3); shape = :diag)])
    push!(out, lost("unit indicators per trait in X", D, ["unit_sd"],
        [0.5, 0.8, 1.1, -0.2], [2.0, 0.1, 0.4, -0.2]))

    # Trait 6 is observed once: its loadings and its own residual variance are lost.
    trait, site = layout(6, 15)
    keep = [t != 6 || s == 1 for (t, s) in zip(trait, site)]
    trait, site = trait[keep], site[keep]
    N = length(trait)
    for per_trait in (true, false)
        D = design(randn(rng, N), indicators(trait, 6),
            [term("site_load", site, traitW(trait, 6); K = 2)];
            resid = per_trait ? trait : ones(Int, N))
        a = generic(StableRNG(3), D)
        b = copy(a)
        b[7], b[11] = 2.0, -1.5             # Λ[6,1], Λ[6,2]
        per_trait && (b[17] = 0.7)          # log σ of trait 6
        push!(out, lost("trait observed once, per_trait = $per_trait", D, ["site_load"], a, b;
            resid = per_trait))
    end

    # One row per level and C = aI + cJ: only a·s² + σ² is seen.
    N = 12
    D = design(randn(rng, N), ones(N, 1),
        [term("equi_kin", 1:N, onesW(N); C = 0.8 * I(N) + fill(0.5, N, N), shape = :common)])
    push!(out, lost("C = aI + cJ", D, ["equi_kin"], [1.0, 0.0], [1.2, log(1.8 - 0.8 * 1.44) / 2];
        resid = true))

    trait, site = layout(3, 10)
    N = length(trait)
    v = randn(rng, 10)
    v .*= 0.9 / (2 * sqrt(10) * norm(v))
    D = design(randn(rng, N), indicators(trait, 3),
        [term("shifted_kin", site, traitW(trait, 3); C = Matrix(Symmetric(I(10) .+ v .+ v')),
            shape = :diag)]; resid = trait)
    push!(out, lost("C = aI + a1' + 1a'", D, ["shifted_kin"], [1, 1, 1, 0, 0, 0],
        [1.3, 0.5, 1.0, log(2 - 1.69) / 2, log(2 - 0.25) / 2, 0.0]; resid = true))

    N = 12
    C = spd(rng, N)
    D = design(randn(rng, N), ones(N, 1),
        [term("kin_one", 1:N, onesW(N); C = C, shape = :common),
            term("kin_two", 1:N, onesW(N); C = C .+ 0.7, shape = :common)])
    push!(out, lost("two C differing by a constant", D, ["kin_one", "kin_two"],
        [1.0, 1.0, 0.0], [0.5, sqrt(1.75), 0.0]))

    # Per-trait residuals with (p - K)² < p + K: not identified even under ML.
    trait, site = layout(2, 12)
    D = design(randn(rng, length(trait)), indicators(trait, 2),
        [term("site_load", site, traitW(trait, 2); K = 1)]; resid = trait)
    push!(out, lost("p = 2, K = 1, per-trait residual", D, ["site_load"],
        [0.9, 0.7, log(0.6) / 2, log(0.5) / 2],
        [0.99, 0.7 / 1.1, log(0.81 + 0.6 - 0.99^2) / 2, log(0.49 + 0.5 - (0.7 / 1.1)^2) / 2];
        resid = true, ml = true))

    trait, site = layout(4, 14)
    D = design(randn(rng, length(trait)), indicators(trait, 4),
        [term("site_load", site, traitW(trait, 4); K = 2)]; resid = trait)
    a = [0.9, 0.0, 0.7, 0.0, 0.0, 0.8, 0.6, log(0.6) / 2, log(0.5) / 2, log(0.4) / 2,
        log(0.7) / 2]
    b = copy(a)
    b[1], b[3] = 0.99, 0.7 / 1.1
    b[8], b[9] = log(0.81 + 0.6 - 0.99^2) / 2, log(0.49 + 0.5 - (0.7 / 1.1)^2) / 2
    push!(out, lost("p = 4, K = 2, per-trait residual", D, ["site_load"], a, b;
        resid = true, ml = true))

    trait, unit = layout(3, 10)
    D = design(randn(rng, length(trait)), indicators(trait, 3),
        [term("unit_load", unit, traitW(trait, 3); K = 3)])
    L = [1.0 0 0; 0.4 0.8 0; -0.3 0.2 0.9]
    Lb = Matrix(cholesky(Symmetric(L * L' + 0.3I)).L)       # Σ = LL' + 0.5I = Lb Lb' + 0.2I
    push!(out, lost("K = p with a shared residual", D, ["unit_load"],
        [pack(L); log(0.5) / 2], [pack(Lb); log(0.2) / 2]; resid = true, ml = true))

    # One group: the intercept variance and covariance are lost, the slope variance is not.
    N = 10
    x = randn(rng, N)
    D = design(randn(rng, N), ones(N, 1), [term("one_group", ones(Int, N), slopeW(x))])
    push!(out, lost("one group, intercept and slope", D, ["one_group"],
        [0.5, 0.6, 0.8, 0.0], [2.0, 1.0, 0.0, 0.0]))
    D = design(randn(rng, N), ones(N, 1),
        [term("one_group", ones(Int, N), slopeW(x); shape = :diag)])
    push!(out, lost("one group, independent intercept and slope", D, ["one_group"],
        [0.5, 1.0, 0.0], [3.0, 1.0, 0.0]))

    trait, site = layout(3, 8)
    N = length(trait)
    x = randn(rng, 8)[site]
    X = hcat(indicators(trait, 3), indicators(trait, 3) .* x)
    D = design(randn(rng, N), X,
        [term("trait_slopes", ones(Int, N), traitslopeW(trait, 3, x); shape = :diag)])
    push!(out, lost("per-trait slopes, covariate in X", D, ["trait_slopes"],
        [0.5, 0.8, 1.1, -0.2], [2.0, 0.1, 0.4, -0.2]))
    D = design(randn(rng, N), X,
        [term("trait_slopes", ones(Int, N), traitslopeW(trait, 3, x))])
    push!(out, lost("per-trait slopes, unstructured", D, ["trait_slopes"],
        [0.5, 0.8, 1.1, 0.2, 0.1, -0.3, -0.2], [2.0, 0.1, 0.4, -0.5, 0.3, 0.6, -0.2]))

    # One shared slope in X: S and S + v1' + 1v' still cannot be told apart.
    D = design(randn(rng, N), hcat(indicators(trait, 3), x),
        [term("trait_slopes", ones(Int, N), traitslopeW(trait, 3, x))])
    L = [1.0 0 0; 0.2 0.9 0; 0.1 0.3 0.8]
    v = [0.2, -0.1, 0.15]
    Lb = Matrix(cholesky(Symmetric(L * L' .+ v .+ v')).L)
    push!(out, lost("per-trait slopes, shared covariate in X", D, ["trait_slopes"],
        [pack(L); -0.2], [pack(Lb); -0.2]))

    # The second coefficient is the intercept, so only its loading is lost. The covariate is
    # far from zero, which makes the two loadings nearly collinear inside the check.
    N = 30
    x = randn(rng, N) .+ 3.0
    D = design(randn(rng, N), ones(N, 1),
        [term("shifted", ones(Int, N), vcat(x', ones(1, N)); K = 1)])
    push!(out, lost("intercept loading on a shifted covariate", D, ["shifted"],
        [0.8, 0.3, 0.0], [0.8, 2.0, 0.0]))

    # No fixed effects: only S[1,1] and the sum of all of S are seen.
    W = [1.0 1 1 1 1 1; 1 1 1 1 1 0]
    D = design(randn(rng, 6), zeros(6, 0), [term("two_patterns", [1, 1, 2, 2, 2, 3], W)])
    push!(out, lost("two weight patterns", D, ["two_patterns"],
        [1, 1, 0, 0], [1, sqrt(0.56), 0.2, 0]; ml = true))

    # A single parameter: trait 2 never has a nonzero covariate.
    trait, site = layout(3, 10)
    N = length(trait)
    x = [t == 2 ? 0.0 : randn(rng) for t in trait]
    D = design(randn(rng, N), indicators(trait, 3),
        [term("gappy_slopes", site, traitslopeW(trait, 3, x); shape = :diag)])
    push!(out, lost("one slope with a zero covariate", D, ["gappy_slopes"],
        [0.8, 0.5, 0.6, -0.2], [0.8, 4.0, 0.6, -0.2]; ml = true))
    return out
end

# ---- ordinary designs that must be accepted ---------------------------------------------
function pass_cases()
    rng = StableRNG(1281)
    out = Pair{String, Any}[]
    add!(label, X, terms; kw...) =
        push!(out, label => design(randn(rng, size(X, 1)), X, terms; kw...))

    trait, site = layout(5, 15)
    X = indicators(trait, 5)
    load = term("site_load", site, traitW(trait, 5); K = 2)
    add!("site loadings, shared residual", X, [load])
    add!("site loadings, per-trait residual", X, [load]; resid = trait)

    keep = [rand(rng) > 0.2 for _ in trait]
    tr, st = trait[keep], site[keep]
    add!("site loadings, missing cells", indicators(tr, 5),
        [term("site_load", st, traitW(tr, 5); K = 2)]; resid = tr)

    trait, unit = layout(5, 8; reps = 3)
    X = indicators(trait, 5)
    two = [term("unit_load", unit, traitW(trait, 5); K = 2),
        term("unit_sd", unit, traitW(trait, 5); shape = :diag)]
    add!("replicated units, loadings and diagonal", X, two)
    add!("replicated units, per-trait residual", X, two; resid = trait)
    keep = [rand(rng) > 0.15 for _ in trait]
    tr, un = trait[keep], unit[keep]
    add!("replicated units, missing cells", indicators(tr, 5),
        [term("unit_load", un, traitW(tr, 5); K = 2),
            term("unit_sd", un, traitW(tr, 5); shape = :diag)])

    trait, obs = layout(4, 32)
    group = (obs .- 1) .÷ 4 .+ 1
    add!("two-level", indicators(trait, 4),
        [term("between_load", group, traitW(trait, 4); K = 1),
            term("between_sd", group, traitW(trait, 4); shape = :diag),
            term("within_load", obs, traitW(trait, 4); K = 1)]; resid = trait)

    trait, site = layout(3, 24)
    ga, gb = rand(rng, 1:5, 24)[site], rand(rng, 1:6, 24)[site]
    add!("two crossed groupings", indicators(trait, 3),
        [term("grp_a", ga, traitW(trait, 3); K = 1),
            term("grp_b", gb, traitW(trait, 3); shape = :diag)])

    trait, obs = layout(3, 20)
    level = (obs .- 1) .÷ 2 .+ 1
    N = length(trait)
    C = spd(rng, 10)
    for (label, s) in (("generic C", 1.0), ("large C", 1e6), ("small C", 1e-6))
        add!(label, indicators(trait, 3),
            [term("kin", level, traitW(trait, 3); C = C .* s, K = 2),
                term("nonkin", level, traitW(trait, 3); shape = :diag)])
    end

    trait, site = layout(6, 8)
    N = length(trait)
    x = randn(rng, 8)[site]
    add!("column coefficients", hcat(ones(N), x), [term("column_coef", trait, slopeW(x))])
    add!("column coefficients, related traits", hcat(ones(N), x),
        [term("column_coef", trait, slopeW(x); C = tree_cov(rng, 6))]; resid = trait)

    group = repeat(1:6, inner = 5)
    x = randn(rng, 30)
    for (label, s) in (("random slopes", 1.0), ("large covariate", 1e4), ("small covariate", 1e-4))
        add!(label, hcat(ones(30), s .* x), [term("slopes", group, slopeW(s .* x))])
    end

    trait, site = layout(3, 12)
    add!("tree across sites", indicators(trait, 3),
        [term("phylo", site, traitW(trait, 3); C = tree_cov(rng, 12), K = 2)])

    study = repeat(1:8, inner = 3)
    add!("known sampling variances", hcat(ones(24), randn(rng, 24)),
        [term("study", study, onesW(24); shape = :common)]; known = 0.05 .+ rand(rng, 24))

    trait, site = layout(4, 8)
    N = length(trait)
    add!("tree across traits, one common mean", ones(N, 1),
        [term("site_load", site, traitW(trait, 4); K = 1),
            term("trait_tree", trait, onesW(N); C = tree_cov(rng, 4), shape = :common)])

    trait, site = layout(2, 4)
    add!("small sample", indicators(trait, 2), [term("site_load", site, traitW(trait, 2); K = 1)])
    add!("two groups of two", ones(4, 1), [term("grp", [1, 1, 2, 2], onesW(4); shape = :common)])

    trait, site = layout(25, 10)
    X = indicators(trait, 25)
    load = term("site_load", site, traitW(trait, 25); K = 2)
    add!("large p", X, [load])
    add!("large p, per-trait residual", X, [load]; resid = trait)

    trait, unit = layout(3, 6; reps = 3)
    add!("K = p, replicated units", indicators(trait, 3),
        [term("unit_load", unit, traitW(trait, 3); K = 3)])
    trait, unit = layout(2, 8; reps = 3)
    add!("p = 2, K = 1, replicated units", indicators(trait, 2),
        [term("unit_load", unit, traitW(trait, 2); K = 1),
            term("unit_sd", unit, traitW(trait, 2); shape = :common)]; resid = trait)
    return out
end

# ---- well-behaved data simulated from the model -----------------------------------------
function simulate(rng, D, θ, β)
    V = covariance(θ, D)
    return merge(D, (; y = D.X * β .+ cholesky(Symmetric(V)).L * randn(rng, length(D.y))))
end

function fit_cases()
    rng = StableRNG(7)
    out = Pair{String, Any}[]
    add!(label, D, θ) =
        push!(out, label => simulate(rng, D, θ, 0.5 .* randn(rng, size(D.X, 2))))

    trait, site = layout(5, 60)
    X = hcat(indicators(trait, 5), randn(rng, 60)[site])
    D = design(zeros(300), X, [term("site_load", site, traitW(trait, 5); K = 2)])
    add!("site loadings", D, [1.0, 0.8, 0.6, -0.5, 0.4, 0.3, 0.5, -0.6, 0.4, log(0.6)])

    trait, site = layout(3, 60)
    D = design(zeros(180), indicators(trait, 3),
        [term("grp_a", rand(rng, 1:10, 60)[site], traitW(trait, 3); K = 1),
            term("grp_b", rand(rng, 1:12, 60)[site], traitW(trait, 3); K = 1)])
    add!("crossed", D, [1.0, 0.7, -0.6, 0.8, -0.5, 0.6, log(0.6)])

    trait, obs = layout(2, 90)
    level = (obs .- 1) .÷ 3 .+ 1
    D = design(zeros(180), indicators(trait, 2),
        [term("kin", level, traitW(trait, 2); C = tree_cov(rng, 30) + 0.1I, K = 1),
            term("nonkin", level, traitW(trait, 2); shape = :common)];
        known = 0.1 .* rand(rng, 180))
    add!("relatedness", D, [1.2, 0.9, 0.6, log(0.6)])

    group = repeat(1:25, inner = 6)
    x = randn(rng, 150)
    D = design(zeros(150), hcat(ones(150), x), [term("slopes", group, slopeW(x))])
    add!("random slopes", D, [1.0, 0.7, 0.4, log(0.6)])
    return out
end

function start(D)
    θ = Float64[]
    for t in D.terms
        append!(θ, t.shape === :lower ?
            [k <= t.K ? 0.5 : 0.1 for k in 1:nterm(t)] : fill(0.5, nterm(t)))
    end
    return append!(θ, zeros(maximum(D.resid)))
end

# ---- second derivatives, from textbook formulas ------------------------------------------
# With P = V⁻¹ − V⁻¹X(XᵀV⁻¹X)⁻¹XᵀV⁻¹ and α = Py, of minus the restricted log-likelihood:
# score ½[tr(P V_i) − αᵀV_iα], AI ½αᵀV_iPV_jα, E ½tr(P V_i P V_j), T ½[tr(P V_ij) − αᵀV_ijα],
# and the Hessian is 2AI − E + T.
function second_order(θ, D)
    N, o = length(D.y), 0
    dV = Matrix{Float64}[]
    pairs = Dict{Tuple{Int, Int}, Matrix{Float64}}()
    for t in D.terms
        C = [t.C === nothing ? Float64(g == h) : t.C[g, h] for g in t.level, h in t.level]
        n = nterm(t)
        L = factor(t, θ[(o + 1):(o + n)])
        Es = [factor(t, [Float64(i == j) for i in 1:n]) for j in 1:n]     # L is linear in θ
        for i in 1:n
            push!(dV, C .* (t.W' * (Es[i] * L' + L * Es[i]') * t.W))
            for j in 1:i
                pairs[(o + i, o + j)] = C .* (t.W' * (Es[i] * Es[j]' + Es[j] * Es[i]') * t.W)
            end
        end
        o += n
    end
    for g in 1:maximum(D.resid)
        push!(dV, Matrix(Diagonal(2exp(2θ[o + g]) .* (D.resid .== g))))
        pairs[(o + g, o + g)] = 2 .* dV[end]
    end
    Vi = inv(cholesky(Symmetric(covariance(θ, D))))
    XVi = D.X' * Vi
    P = size(D.X, 2) == 0 ? Vi : Vi - XVi' * ((XVi * D.X) \ XVi)
    α = P * D.y
    r = length(dV)
    PV = [P * A for A in dV]
    score = [(tr(PV[i]) - α' * dV[i] * α) / 2 for i in 1:r]
    AI = [(dV[i] * α)' * P * (dV[j] * α) / 2 for i in 1:r, j in 1:r]
    E = [sum(PV[i] .* PV[j]') / 2 for i in 1:r, j in 1:r]
    T = zeros(r, r)
    for ((i, j), A) in pairs
        T[i, j] = T[j, i] = (sum(P .* A) - α' * A * α) / 2
    end
    return (; score, AI, E, T, hessian = 2 .* AI .- E .+ T)
end

# The design with y drawn from the model at θ.
function redraw(D, θ, rng)
    L = cholesky(Symmetric(covariance(θ, D))).L
    return merge(D, (; y = D.X * randn(rng, size(D.X, 2)) .+ L * randn(rng, length(D.y))))
end
end # module

const _RGD = REMLGeneralDense
const _RGP = GLLVModels

function _rg_model(D)
    terms = _RGP._REMLTerm[t.shape === :lower ?
        _RGP._REMLTerm(t.name, t.level, t.W; C = t.C, K = t.K, shape = t.shape) :
        _RGP._REMLTerm(t.name, t.level, t.W; C = t.C, shape = t.shape) for t in D.terms]
    return _RGP._REMLModel(D.y, D.X, terms; resid = D.resid, known = D.known)
end
