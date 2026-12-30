# General Gaussian REML (internal): value, gradient, L-BFGS reference and the "can REML see
# it" test, against a dense calculation that shares no code with src/.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> test/auto/test_gaussian_reml_general.jl
using Test, GLLVModels, LinearAlgebra
using ForwardDiff, StableRNGs

# Dense side: plain data and textbook formulas. This module does not load GLLVModels.
module REMLGeneralDense
using LinearAlgebra, ForwardDiff, StableRNGs

function term(name, level, W; C = nothing, K = size(W, 1), shape = :lower)
    return (; name, level = collect(Int, level), W = Matrix{Float64}(W), C, K, shape)
end
function design(y, X, terms; resid = ones(Int, length(y)), known = zeros(length(y)))
    return (; y = Vector{Float64}(y), X = Matrix{Float64}(X), terms = collect(terms),
        resid = collect(Int, resid), known = Vector{Float64}(known))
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

# V[i,j] = Σ_k C_k[g_k(i), g_k(j)] w_k(i)' S_k w_k(j) + δ_ij (known_i + σ²_r(i))
function covariance_S(Ss, logσ, D)
    N = length(D.y)
    V = zeros(promote_type(eltype(logσ), map(eltype, Ss)...), N, N)
    for (t, S) in zip(D.terms, Ss)
        C = [t.C === nothing ? Float64(g == h) : t.C[g, h] for g in t.level, h in t.level]
        V .+= C .* (t.W' * S * t.W)
    end
    for i in 1:N
        V[i, i] += D.known[i]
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
end # module

const _RGD = REMLGeneralDense
const _RGP = GLLVModels

function _rg_model(D)
    terms = _RGP._REMLTerm[t.shape === :lower ?
        _RGP._REMLTerm(t.name, t.level, t.W; C = t.C, K = t.K, shape = t.shape) :
        _RGP._REMLTerm(t.name, t.level, t.W; C = t.C, shape = t.shape) for t in D.terms]
    return _RGP._REMLModel(D.y, D.X, terms; resid = D.resid, known = D.known)
end

# g_tol = 1e-6 as in fit_gaussian_reml: 1e-8 is below what rounding in the value allows on some
# designs.
function _rg_lbfgs(M, θ0; g_tol = 1e-6, iterations = 2000)
    r = _RGP._reml_lbfgs(M, θ0; g_tol = g_tol, iterations = iterations)
    if hasproperty(r, :value)
        θ = hasproperty(r, :theta) ? r.theta : r.θ
        return (; theta = θ, value = r.value, converged = r.converged,
            iterations = r.iterations)
    end
    θ, value, converged, iterations = r
    return (; theta = θ, value, converged, iterations)
end

_rg_error(f) =
    try
        f()
        nothing
    catch e
        e
    end

@testset "general Gaussian REML" begin
    @testset "value and gradient match dense on 200 random designs" begin
        seen = Dict{Symbol, Int}()
        bad_npar, bad_value, bad_grad, bad_dS = Int[], Any[], Any[], Any[]
        for seed in 1:200
            D, θ, tags = _RGD.random_design(seed)
            foreach(t -> seen[t] = get(seen, t, 0) + 1, tags)
            M = _rg_model(D)
            _RGP._reml_npar(M) == length(θ) || push!(bad_npar, seed)
            fd, gd = _RGD.value(θ, D), _RGD.gradient(θ, D)
            f = _RGP._reml_value(θ, M)
            G = fill(NaN, length(θ))
            dS = Matrix{Float64}[]
            f2 = _RGP._reml_value_grad!(G, θ, M; dS = dS)
            eS = maximum(norm(a - b) / max(1.0, norm(b))
                         for (a, b) in zip(dS, _RGD.gradient_S(θ, D)))
            eS <= 1e-8 || push!(bad_dS, (seed, eS))
            ev = max(abs(f - fd), abs(f2 - fd)) / max(1.0, abs(fd))
            eg = norm(G - gd) / max(1.0, norm(gd))
            ev <= 1e-8 || push!(bad_value, (seed, ev))
            eg <= 1e-8 || push!(bad_grad, (seed, eg))
        end
        @test bad_npar == Int[]
        @test bad_value == Any[]
        @test bad_grad == Any[]
        @test bad_dS == Any[]
        # Designs whose S has entries of exactly zero.
        for seed in (20, 53, 74, 82)
            D, θ, _ = _RGD.random_design(seed)
            dS = Matrix{Float64}[]
            _RGP._reml_value_grad!(zeros(length(θ)), θ, _rg_model(D); dS = dS)
            @test all(isapprox.(dS, _RGD.difference_S(θ, D); rtol = 1e-7, atol = 1e-7))
        end
        # The designs really do mix everything.
        for tag in (:lower, :diag, :common, :identity, :dense, :singular, :traits, :slope,
            :ones, :traitslope, :site, :crossed, :trait, :row, :one, :several, :missing,
            :per_trait, :known, :q0, :zero_loading, :zero_sd)
            @test get(seen, tag, 0) >= 10
        end
    end

    @testset "sparse factor: value, gradient and dS match dense" begin
        for (label, D, θ) in _RGD.sparse_cases()
            @testset "$label" begin
                M = _rg_model(D)
                @test !M.dense && !M.denseH
                dS = Matrix{Float64}[]
                G = zeros(length(θ))
                f = _RGP._reml_value_grad!(G, θ, M; dS = dS)
                @test f ≈ _RGD.value(θ, D) rtol = 1e-8
                @test G ≈ _RGD.gradient(θ, D) rtol = 1e-8
                dense_dS = _RGD.gradient_S(θ, D)
                @test length(dS) == length(dense_dS)
                for (a, b) in zip(dS, dense_dS)
                    @test a ≈ b rtol = 1e-8
                end
            end
        end
    end

    @testset "sparse M with a dense factor of H: crossed groupings" begin
        rng = StableRNG(41)
        cells = [(a, b) for a in 1:40 for b in 1:40 if rand(rng) < 0.4]
        a, b = first.(cells), last.(cells)
        N = length(cells)
        trait = [mod1(i, 2) for i in 1:N]
        W = _RGD.traitW(trait, 2)
        D = _RGD.design(randn(rng, N), _RGD.indicators(trait, 2),
            [_RGD.term("a", a, W; K = 1), _RGD.term("b", b, W; K = 1)])
        θ = [0.8, 0.5, -0.6, 0.7, log(0.6)]
        M = _rg_model(D)
        @test !M.dense && M.denseH
        @test _RGP._reml_state(θ, M).c.perm === nothing         # H really is factored dense
        dS = Matrix{Float64}[]
        G = zeros(5)
        @test _RGP._reml_value_grad!(G, θ, M; dS = dS) ≈ _RGD.value(θ, D) rtol = 1e-8
        @test G ≈ _RGD.gradient(θ, D) rtol = 1e-8
        for (x, y) in zip(dS, _RGD.gradient_S(θ, D))
            @test x ≈ y rtol = 1e-8
        end
    end

    @testset "a dense factor of H does not make the sparse B dense" begin
        rng = StableRNG(48)
        N = 3000
        a, b = rand(rng, 1:300, N), rand(rng, 1:300, N)
        trait = [mod1(i, 20) for i in 1:N]
        W = _RGD.traitW(trait, 20)
        M = _rg_model(_RGD.design(randn(rng, N), _RGD.indicators(trait, 20),
            [_RGD.term("a", a, W; K = 1), _RGD.term("b", b, W; K = 1)]))
        @test !M.dense && M.denseH
        θ = vcat(0.3 .+ rand(rng, 40), -0.2)
        G, H = zero(θ), zero(θ)
        f = _RGP._reml_value_grad!(G, θ, M)
        # B is 600 × 12 000, 58 MB if stored dense.
        @test @allocated(_RGP._reml_value_grad!(G, θ, M)) < 60_000_000
        sparse_H = _RGP._REMLModel(M.y, M.X, M.terms, M.resid, M.known, M.nresid, M.Zt,
            M.cdiag, false, false)
        @test _RGP._reml_value_grad!(H, θ, sparse_H) ≈ f rtol = 1e-10
        @test H ≈ G rtol = 1e-9
    end

    @testset "ill-conditioned X: value and gradient match 256-bit dense" begin
        rng = StableRNG(42)
        trait, site = _RGD.layout(3, 20)
        N = length(trait)
        W = _RGD.traitW(trait, 3)
        y = randn(rng, N) .+ 0.8 .* randn(rng, 20)[site]
        julian = 2.46e6 .+ rand(rng, 0:365, 20)[site]
        x = randn(rng, N)
        θ = [0.5, 0.4, 0.3, 0.0]
        for (label, X) in (
                ("Julian date and its square", hcat(permutedims(W), julian, julian .^ 2)),
                ("near-collinear columns", hcat(ones(N), x, x .+ 1e-7 .* randn(rng, N))))
            D = _RGD.design(y, X, [_RGD.term("site_load", site, W; K = 1)])
            f, g = _RGD.big_value_gradient(θ, D)
            G = zeros(4)
            @testset "$label" begin
                @test _RGP._reml_value_grad!(G, θ, _rg_model(D)) ≈ f rtol = 1e-8
                @test G ≈ g rtol = 1e-6
            end
        end
    end

    @testset "a covariate far from zero is not reported as lost" begin
        rng = StableRNG(43)
        N = 120
        t = 1.7e9 .+ 100 .* rand(rng, N)                # seconds, not centred
        D = _RGD.design(randn(rng, N), hcat(ones(N), t),
            [_RGD.term("is", repeat(1:20, inner = 6), vcat(ones(1, N), t'))])
        M = _rg_model(D)
        @test isempty(_RGP._reml_lost(M))
        θ = [0.5, 1e-10, 1e-10, 0.0]                    # variances of order one in these units
        @test _RGP._reml_value(θ, M) ≈ _RGD.big_value_gradient(θ, D)[1] rtol = 1e-8
    end

    @testset "an uncentred covariate in column slopes is not reported as lost" begin
        rng = StableRNG(47)
        trait, site = _RGD.layout(6, 40)                # one group of rows per trait
        N = length(trait)
        X = _RGD.indicators(trait, 6)
        build(W; shape = :lower) = _rg_model(_RGD.design(randn(rng, N), X,
            [_RGD.term("coef", trait, W; shape = shape)]))
        for (label, origin) in (("Julian date", 2.46e6), ("unix seconds", 1.7e9))
            x1 = (origin .+ 100 .* rand(rng, 40))[site]
            x2 = (origin .+ 100 .* rand(rng, 40))[site]
            @testset "$label" begin
                @test isempty(_RGP._reml_lost(build(permutedims(x1); shape = :common)))
                @test isempty(_RGP._reml_lost(build(vcat(x1', x2'))))
                @test isempty(_RGP._reml_lost(build(vcat(x1', x2'); shape = :diag)))
                # An intercept beside it is still absorbed with its covariance, and ML sees
                # all of it.
                found = _RGP._reml_lost(build(_RGD.slopeW(x1)))
                @test sort!(unique!([x.kind for x in found])) == [:absorbed, :confounded]
                @test sort!(unique!(reduce(vcat,
                    [x.coefficients["coef"] for x in found]))) == [(1, 1), (2, 1)]
            end
        end
    end

    @testset "a column slope is kept when one trait's covariate does not vary" begin
        trait, site = _RGD.layout(6, 20)
        N = length(trait)
        X = _RGD.indicators(trait, 6)
        for origin in (2.46e6, 1.7e9), level6 in (0.0, 50.0)
            rng = StableRNG(51)
            x = (origin .+ rand(rng, 0:100, 20))[site]
            x[trait .== 6] .= origin + level6
            M = _rg_model(_RGD.design(randn(rng, N), X,
                [_RGD.term("coef", trait, permutedims(x); shape = :common)]))
            @test isempty(_RGP._reml_lost(M))
        end
    end

    @testset "a variance absorbed by a covariate far from zero is found" begin
        # The basis of X must not lose the small spread beside the large constant.
        N = 20
        for seed in 1:20, traits in (false, true), swap in (false, true)
            rng = StableRNG(seed)
            x = 1.7e9 .+ rand(rng, -1:1, N)
            allequal(x) && continue
            z = Float64.(rand(rng, -5:5, N))
            half = Float64.(isodd.(1:N))
            X = traits ? hcat(half, 1 .- half, x) : swap ? hcat(x, ones(N)) : hcat(ones(N), x)
            M = _rg_model(_RGD.design(randn(rng, N), X,
                [_RGD.term("slope", ones(Int, N), vcat(x', z'); K = 1)]))
            found = _RGP._reml_lost(M)
            @test any(l -> l.kind === :absorbed && 1 in l.params, found)
        end
        # Two values, as many as an indicator has, and listed before the indicators.
        trait, _ = _RGD.layout(4, 10)
        for seed in 1:10
            rng = StableRNG(seed)
            x = 1.7e9 .+ rand(rng, 0:1, 40)
            M = _rg_model(_RGD.design(randn(rng, 40), hcat(x, _RGD.indicators(trait, 4)),
                [_RGD.term("slope", ones(Int, 40), vcat(x', randn(rng, 40)'); K = 1)]))
            @test any(l -> l.kind === :absorbed && 1 in l.params, _RGP._reml_lost(M))
        end
    end

    @testset "what ML sees is judged with the weights as given" begin
        # Two rows per trait, the covariate a different constant ± 1. Centred, ML could not
        # tell the two variances from the residual one; as given, it can.
        trait, _ = _RGD.layout(6, 2)
        N = length(trait)
        x = [t + (i <= 6 ? -1.0 : 1.0) for (i, t) in enumerate(trait)]
        y, X = randn(StableRNG(49), N), _RGD.indicators(trait, 6)
        D = _RGD.design(y, X, [_RGD.term("coef", trait, _RGD.slopeW(x))])
        @test _RGD.visible(_RGD.without_X(D)).nullity == 0
        kinds(D) = sort!(unique!([k.kind for k in _RGP._reml_lost(_rg_model(D))]))
        @test kinds(D) == [:absorbed, :confounded]
        # Two copies of one term on an uncentred covariate: ML cannot split them.
        W = permutedims(1.7e9 .+ x)
        D = _RGD.design(y, X,
            [_RGD.term(name, trait, W; shape = :common) for name in ("first", "second")])
        @test :not_identified in kinds(D)
    end

    @testset "an exact dependence between weights is found" begin
        rng = StableRNG(46)
        N = 60
        group = repeat(1:10, inner = 6)
        day = Float64.(rand(rng, 0:100, N))
        x = 1e4 .+ randn(rng, N)
        trait, site = _RGD.layout(6, 10)
        date = (2.46e6 .+ rand(rng, 0:100, 10))[site]
        for (label, level, X, W, npar) in (
                ("date and day of season", group, ones(N, 1),
                    vcat(ones(1, N), (2.46e6 .+ day)', day'), 6),
                ("x and x minus a constant", group, ones(N, 1),
                    vcat(ones(1, N), x', (x .- 1e4)'), 6),
                # Dependent only after centring, which magnifies the rounding error.
                ("days and weeks, column slopes", trait, _RGD.indicators(trait, 6),
                    vcat(date', date' ./ 7), 3))
            @testset "$label" begin
                M = _rg_model(_RGD.design(randn(rng, N), X, [_RGD.term("dep", level, W)]))
                found = _RGP._reml_lost(M)
                @test !isempty(found) &&
                      sort!(unique!(reduce(vcat, [x.params for x in found]))) == 1:npar
            end
        end
    end

    @testset "fixed residual: resid = 0 uses the known variance alone" begin
        rng = StableRNG(44)
        N = 24
        study = repeat(1:8, inner = 3)
        known = 0.05 .+ rand(rng, N)
        X = hcat(ones(N), randn(rng, N))
        terms = [_RGD.term("study", study, ones(1, N); shape = :common),
            _RGD.term("effect", 1:N, ones(1, N); shape = :common)]
        for (label, resid) in (("all fixed", zeros(Int, N)),
                ("some fixed", [isodd(i) ? 1 : 0 for i in 1:N]))
            @testset "$label" begin
                D = _RGD.design(randn(rng, N), X, terms; resid = resid, known = known)
                θ = vcat([0.7, 0.4], fill(-0.3, maximum(resid)))
                M = _rg_model(D)
                @test _RGP._reml_npar(M) == length(θ)
                G = zero(θ)
                @test _RGP._reml_value_grad!(G, θ, M) ≈ _RGD.value(θ, D) rtol = 1e-8
                @test G ≈ _RGD.gradient(θ, D) rtol = 1e-8
            end
        end
        # One study effect and one known sampling variance per row: tau is identified.
        D = _RGD.design(randn(rng, N), X, terms[2:2]; resid = zeros(Int, N), known = known)
        M = _rg_model(D)
        @test isempty(_RGP._reml_lost(M))
        @test _rg_lbfgs(M, [0.5]).converged
        @test _rg_error(() -> _rg_model(merge(D, (; known = zeros(N))))) isa ArgumentError
    end

    @testset "relatedness with one very large variance keeps every level" begin
        D = Diagonal([1e7; ones(19)])
        C = Matrix(Symmetric(D * (0.5I + fill(0.5, 20, 20)) * D))
        F = Matrix(_RGP._reml_factor(C, "C"))
        @test size(F, 2) == 20
        sd = sqrt.(diag(C))
        @test maximum(abs, (F * F' .- C) ./ (sd .* sd')) <= 1e-12
        # A large variance does not hide an indefinite part.
        C = [1e8 0.1 0.1; 0.1 1 2; 0.1 2 1]
        @test _rg_error(() -> _RGP._reml_factor(C, "C")) isa ArgumentError
        # Semi-definite to rounding, with a level of almost no variance: the other stays right.
        F = Matrix(_RGP._reml_factor([1e-18 1e-8; 1e-8 1.0], "C"))
        @test (F * F')[2, 2] ≈ 1
    end

    @testset "L-BFGS does not stop at a start of zero" begin
        D = Dict(_RGD.fit_cases())["random slopes"]
        M = _rg_model(D)
        ref = _rg_lbfgs(M, _RGD.start(D))
        # The default tolerance: rounding in the value can stall the slope near 1e-6.
        fit = _rg_lbfgs(M, zeros(length(_RGD.start(D))); g_tol = 1e-5)
        @test fit.converged
        @test fit.value ≈ ref.value atol = 1e-6
        # Loadings so small that, with the residual SD of a model without them, every slope
        # already passes the tolerance.
        e = D.y .- D.X * (D.X \ D.y)
        s0 = log(norm(e) / sqrt(length(e) - size(D.X, 2)))
        tiny = _rg_lbfgs(M, [3e-8, 3e-8, 0.0, s0]; g_tol = 1e-5)
        @test tiny.value ≈ ref.value atol = 1e-6
        # Independent intercept and slope, both SDs at zero.
        D2 = merge(D, (; terms = [merge(only(D.terms), (; shape = :diag))]))
        M2 = _rg_model(D2)
        @test _rg_lbfgs(M2, zeros(3); g_tol = 1e-5).value ≈
              _rg_lbfgs(M2, _RGD.start(D2); g_tol = 1e-5).value atol = 1e-6
        # One row per unit: the two loadings never meet, so a zero second loading has zero
        # slope whatever the first one is.
        rng = StableRNG(2)
        trait = repeat(1:2, 40)
        x = randn(rng, 80)
        y = ifelse.(trait .== 1, 0.2, 1.5) .* x .* randn(rng, 80) .+ 0.3 .* randn(rng, 80)
        M3 = _rg_model(_RGD.design(y, ones(80, 1), [_RGD.term("unit", collect(1:80),
            Float64.(vcat((trait .== 1)', (trait .== 2)')) .* x'; K = 1)]))
        @test _rg_lbfgs(M3, zeros(3); g_tol = 1e-5).value ≈
              _rg_lbfgs(M3, [0.5, 0.5, -0.5]; g_tol = 1e-5).value atol = 1e-6
    end

    @testset "agrees with gaussian_reml_loglik" begin
        rng = StableRNG(11)
        p, n, K = 4, 12, 2
        Y = randn(rng, p, n)
        X = cat(zeros(p, n, p), randn(rng, p, n, 1); dims = 3)
        for t in 1:p
            X[t, :, t] .= 1.0
        end
        trait, site = _RGD.layout(p, n)
        Xl = reshape(X, p * n, p + 1)
        L = _RGD.factor((; W = zeros(p, 1), K = K, shape = :lower), randn(rng, 2p - 1))
        LW = 0.5 .* randn(rng, p, 1)
        ψ = 0.2 .+ rand(rng, p)
        σ = 0.7
        W = _RGD.traitW(trait, p)
        D = _RGD.design(vec(Y), Xl, [_RGD.term("B", site, W; K = K)])
        @test _RGP._reml_value([_RGD.pack(L); log(σ)], _rg_model(D)) ≈
              -gaussian_reml_loglik(Y, X, L, σ) rtol = 1e-10
        D = _RGD.design(vec(Y), Xl, [_RGD.term("B", site, W; K = K),
            _RGD.term("W", site, W; K = 1), _RGD.term("psi", site, W; shape = :diag)])
        θ = [_RGD.pack(L); vec(LW); sqrt.(ψ); log(σ)]
        @test _RGP._reml_value(θ, _rg_model(D)) ≈
              -gaussian_reml_loglik(Y, X, L, σ; Λ_W = LW, σ²_B = ψ) rtol = 1e-10
    end

    @testset "Inf where the value cannot be computed" begin
        trait, site = _RGD.layout(3, 5)
        D = _RGD.design(randn(StableRNG(12), 15), _RGD.indicators(trait, 3),
            [_RGD.term("site_load", site, _RGD.traitW(trait, 3); K = 1)])
        M = _rg_model(D)
        for θ in ([0.5, 0.5, 0.5, 800.0], [0.0, 0.0, 0.0, -800.0], [NaN, 0.5, 0.5, 0.0])
            @test _RGP._reml_value(θ, M) == Inf
            @test _RGP._reml_value_grad!(zeros(4), θ, M) == Inf
        end
    end

    @testset "units of y shift the value by a known constant" begin
        for (label, D) in _RGD.fit_cases()
            θ = _RGD.generic(StableRNG(13), D)
            nr = maximum(D.resid)
            N, q = size(D.X)
            M = _rg_model(D)
            G = zero(θ)
            f = _RGP._reml_value_grad!(G, θ, M)
            for c in (1e-4, 37.0, 1e4)
                Mc = _rg_model(merge(D, (; y = c .* D.y, known = c^2 .* D.known)))
                θc = [c .* θ[1:(end - nr)]; θ[(end - nr + 1):end] .+ log(c)]
                Gc = zero(θ)
                fc = _RGP._reml_value_grad!(Gc, θc, Mc)
                @test fc ≈ f + (N - q) * log(c) rtol = 1e-9
                Gc[1:(end - nr)] .*= c
                @test Gc ≈ G rtol = 1e-7
            end
        end
    end

    @testset "L-BFGS reference: zero dense gradient, not beaten by restarts" begin
        for (label, D) in _RGD.fit_cases()
            @testset "$label" begin
                M = _rg_model(D)
                θ0 = _RGD.start(D)
                fit = _rg_lbfgs(M, θ0)
                @test fit.converged
                @test fit.iterations >= 1
                @test fit.value ≈ _RGD.value(fit.theta, D) rtol = 1e-8
                @test maximum(abs, _RGD.gradient(fit.theta, D)) <= 1e-4
                rng = StableRNG(14)
                best = minimum(_rg_lbfgs(M, θ0 .+ 0.3 .* randn(rng, length(θ0))).value
                               for _ in 1:5)
                @test fit.value <= best + 1e-6
            end
        end
    end

    @testset "L-BFGS equals fit_gaussian_reml on its model" begin
        D = Dict(_RGD.fit_cases())["site loadings"]
        p, n, K, q = 5, 60, 2, size(D.X, 2)
        fit = _rg_lbfgs(_rg_model(D), _RGD.start(D))
        ref = fit_gaussian_reml(reshape(D.y, p, n), reshape(D.X, p, n, q); K = K,
            algorithm = :lbfgs, g_tol = 1e-8, iterations = 2000)
        @test fit.value ≈ -ref.reml_loglik atol = 1e-6
        L = _RGD.factor((; W = zeros(p, 1), K = K, shape = :lower), fit.theta[1:(end - 1)])
        @test L * L' ≈ ref.Λ * ref.Λ' rtol = 1e-3
        @test exp(fit.theta[end]) ≈ ref.σ_eps rtol = 1e-4
    end

    @testset "L-BFGS results do not depend on the units of y" begin
        D = Dict(_RGD.fit_cases())["relatedness"]
        N, q = size(D.X)
        θ0 = _RGD.start(D)
        fit = _rg_lbfgs(_rg_model(D), θ0)
        for c in (1e-4, 1e4)
            Mc = _rg_model(merge(D, (; y = c .* D.y, known = c^2 .* D.known)))
            fc = _rg_lbfgs(Mc, [c .* θ0[1:(end - 1)]; θ0[end] + log(c)])
            @test fc.converged
            @test fc.value - (N - q) * log(c) ≈ fit.value atol = 1e-6
            # Signs of loadings are free, so compare squares and cross-products.
            a, b = fit.theta, fc.theta
            @test (b[1:2] ./ c) * (b[1:2] ./ c)' ≈ a[1:2] * a[1:2]' rtol = 1e-4
            @test (b[3] / c)^2 ≈ a[3]^2 rtol = 1e-4
            @test b[4] - log(c) ≈ a[4] atol = 1e-4
        end
    end

    @testset "variance REML cannot see is refused" begin
        for case in _RGD.lost_cases()
            @testset "$(case.label)" begin
                D, a, b = case.D, case.a, case.b
                # The dense restricted likelihood really is flat.
                fa = _RGD.value(a, D)
                @test norm(a - b) > 0.1
                @test _RGD.value(b, D) ≈ fa rtol = 1e-9
                seen = _RGD.visible(D)
                @test seen.nullity >= 1
                for name in case.names
                    @test any(seen.touched[_RGD.term_range(D, name)])
                end
                case.resid && @test any(seen.touched[_RGD.resid_range(D)])
                # And ML sees it, or does not, as the case says.
                D0 = _RGD.without_X(D)
                @test (_RGD.visible(D0).nullity > 0) == case.ml
                @test isapprox(_RGD.value(a, D0), _RGD.value(b, D0); rtol = 1e-9) == case.ml

                M = _rg_model(D)
                @test _RGP._reml_value(a, M) ≈ fa rtol = 1e-8
                @test _RGP._reml_value(b, M) ≈ fa rtol = 1e-8
                found = _RGP._reml_lost(M)
                @test !isempty(found)
                # Exactly the parameters the dense calculation cannot see.
                @test sort!(unique!(reduce(vcat, [x.params for x in found]))) ==
                      findall(seen.touched)
                # And the entries of each term's S.
                for t in D.terms
                    named = [get(x.coefficients, t.name, Tuple{Int, Int}[]) for x in found]
                    @test sort!(unique!(reduce(vcat, named))) ==
                          _RGD.moved_entries(D, seen, t.name)
                end
                err = _rg_error(() -> _RGP._reml_check(M))
                @test err isa ArgumentError
                msg = err === nothing ? "" : sprint(showerror, err)
                for name in case.names
                    @test occursin(name, msg)
                end
                for name in case.absent
                    @test !occursin(name, msg)
                end
                case.resid && @test occursin("resid", lowercase(msg))
                # The reason: lost to ML too, or only once X is integrated out.
                @test occursin(r"even (under|by) (ML|maximum likelihood)", msg) == case.ml
                case.ml || @test occursin(r"fixed effects|under REML", msg)
            end
        end
        # The slope variance of the one-group case is seen.
        case = only(filter(c -> c.label == "one group, intercept and slope", _RGD.lost_cases()))
        c = copy(case.a)
        c[2] = 1.2
        @test abs(_RGD.value(c, case.D) - _RGD.value(case.a, case.D)) > 1e-3
        @test _RGD.visible(case.D).nullity == 2
    end

    @testset "each reason is reported for the right parameters" begin
        cases = Dict(c.label => c for c in _RGD.lost_cases())
        kinds(D) = unique(x.kind for x in _RGP._reml_lost(_rg_model(D)))
        @test kinds(cases["tree across traits"].D) == [:absorbed]
        @test kinds(cases["C = aI + cJ"].D) == [:confounded]
        @test kinds(cases["p = 2, K = 1, per-trait residual"].D) == [:not_identified]
        @test kinds(cases["intercept loading on a shifted covariate"].D) == [:absorbed]
        # The entries of S that are named, term by term.
        entries(label, name) = sort!(unique!(reduce(vcat,
            [x.coefficients[name] for x in _RGP._reml_lost(_rg_model(cases[label].D))])))
        # One group: the intercept variance and covariance, not the slope variance.
        @test entries("one group, intercept and slope", "one_group") == [(1, 1), (2, 1)]
        @test entries("one group, independent intercept and slope", "one_group") == [(1, 1)]
        @test entries("one slope with a zero covariate", "gappy_slopes") == [(2, 2)]
        @test entries("trait observed once, per_trait = false", "site_load") ==
              [(6, j) for j in 1:6]
        # Two one-level groupings: each is absorbed by itself, and ML cannot split them.
        N = 10
        D = _RGD.design(randn(StableRNG(16), N), ones(N, 1),
            [_RGD.term(name, ones(Int, N), ones(1, N); shape = :common)
             for name in ("first_group", "second_group")])
        lost = _RGP._reml_lost(_rg_model(D))
        absorbed = [only(x.names) for x in lost if x.kind === :absorbed]
        @test sort(absorbed) == ["first_group", "second_group"]
        @test any(x -> x.kind === :not_identified, lost)
    end

    @testset "named entries do not depend on the signs inside the check" begin
        # K = p with a shared residual: only the three variances of S can move.
        M = _rg_model(only(filter(c -> c.label == "K = p with a shared residual",
            _RGD.lost_cases())).D)
        for seed in 1:12
            found = _RGP._reml_lost(M; seed = seed)
            @test sort!(unique!(reduce(vcat, [x.coefficients["unit_load"] for x in found]))) ==
                  [(1, 1), (2, 2), (3, 3)]
        end
        # Nor on the units of the weights.
        trait, unit = _RGD.layout(3, 10)
        W = _RGD.traitW(trait, 3) .* [1.0, 1e4, 1e-4]
        M = _rg_model(_RGD.design(randn(StableRNG(17), 30), _RGD.indicators(trait, 3),
            [_RGD.term("unit_load", unit, W; K = 3)]))
        @test sort!(unique!(reduce(vcat,
            [x.coefficients["unit_load"] for x in _RGP._reml_lost(M)]))) ==
              [(1, 1), (2, 2), (3, 3)]
    end

    @testset "every lost parameter and entry is named, and no other" begin
        # One parameter of the lost direction can be below the cut at one generic point: the
        # report pools its draws.
        rng = StableRNG(1)
        trait, site = _RGD.layout(3, 12; reps = 2)
        N = length(trait)
        x = randn(rng, 12)[site]
        T = _RGD.traitW(trait, 3)
        C = Matrix(0.7I(12) .+ 0.5)
        pooled = _RGD.design(randn(rng, N), ones(N, 1),
            [_RGD.term("dummy", site, vcat(ones(1, N), T); C = C, shape = :diag),
                _RGD.term("both", site, vcat(T, T .* x'); C = C, K = 4)];
            resid = zeros(Int, N), known = 0.1 .+ rand(rng, N))
        # A small coefficient can be needed to cancel an entry: all of them are summed.
        rng = StableRNG(51)
        trait, _ = _RGD.layout(2, 12; reps = 3)
        N = length(trait)
        x = 20.0 .+ randn(rng, N)
        T = _RGD.traitW(trait, 2)
        W = vcat(T, T .* x')
        c = [1.0, 0.5 + rand(rng)]
        summed = _RGD.design(randn(rng, N), zeros(N, 0),
            [_RGD.term("a", trait, W; K = 2), _RGD.term("one", trait, W; C = c * c', K = 4)];
            resid = trait)
        for (label, D) in (("pooled over draws", pooled), ("summed", summed))
            @testset "$label" begin
                seen = _RGD.visible(D)
                found = _RGP._reml_lost(_rg_model(D))
                @test sort!(unique!(reduce(vcat, [x.params for x in found]))) ==
                      findall(seen.touched)
                for t in D.terms
                    named = [get(x.coefficients, t.name, Tuple{Int, Int}[]) for x in found]
                    @test sort!(unique!(reduce(vcat, named))) ==
                          _RGD.moved_entries(D, seen, t.name)
                end
            end
        end
    end

    @testset "ordinary designs are accepted" begin
        for (label, D) in _RGD.pass_cases()
            @testset "$label" begin
                @test _RGD.visible(D).nullity == 0
                M = _rg_model(D)
                @test _rg_error(() -> _RGP._reml_check(M)) === nothing
                @test isempty(_RGP._reml_lost(M))
            end
        end
    end

    @testset "few probes give no false alarm" begin
        accepted(M; kw...) = isempty(_RGP._reml_lost(M; kw...))
        build(y, X, t) = _rg_model(_RGD.design(y, X, [t]))
        rng = StableRNG(45)
        # Unstructured loadings on 28 traits: a random triangular L is ill-conditioned.
        trait, site = _RGD.layout(28, 120)
        W = _RGD.traitW(trait, 28)
        @test accepted(build(randn(rng, 3360), permutedims(W),
            _RGD.term("group", (site .+ 1) .÷ 2, W)))
        # Two groups and 10 traits: each probe says little, and large N starts with few.
        trait, site = _RGD.layout(10, 3000)
        W = _RGD.traitW(trait, 10)
        @test accepted(build(randn(rng, 30000), permutedims(W),
            _RGD.term("region", mod1.(site, 2), W)))
        # One level and 8 weights; 3 levels and 20 covariates.
        N = 40000
        @test accepted(build(randn(rng, N), ones(N, 1),
            _RGD.term("slopes", ones(Int, N), randn(rng, 8, N))))
        trait, site = _RGD.layout(3, 2000)
        env = randn(rng, 20, 2000)[:, site]
        @test accepted(build(randn(rng, 6000), _RGD.indicators(trait, 3),
            _RGD.term("coef", trait, env)); probes = 3)
        # A real loss stays one, however few probes it starts from.
        case = only(filter(c -> c.label == "K = p with a shared residual", _RGD.lost_cases()))
        @test !accepted(_rg_model(case.D); probes = 1)
    end

    @testset "constructor errors" begin
        rng = StableRNG(15)
        trait, site = _RGD.layout(2, 4)
        N = length(trait)
        y, X, W = randn(rng, N), _RGD.indicators(trait, 2), _RGD.traitW(trait, 2)
        function build(; y = y, X = X, W = W, level = site, C = nothing, K = 1,
                shape = :lower, resid = ones(Int, N), known = zeros(N))
            t = _RGP._REMLTerm("t", level, W; C = C, K = K, shape = shape)
            return _RGP._REMLModel(y, X, _RGP._REMLTerm[t]; resid = resid, known = known)
        end
        refused(; kw...) = _rg_error(() -> build(; kw...)) isa ArgumentError
        bad(A, v) = (B = float(copy(A)); B[1] = v; B)
        C = Matrix(1.0I, 4, 4)

        @test _rg_error(build) === nothing
        @test _rg_error(() -> build(; C = ones(4, 4))) === nothing      # singular C is fine
        @test refused(level = site[1:(end - 1)])
        @test refused(W = W[:, 1:(end - 1)])
        @test refused(X = X[1:(end - 1), :])
        @test refused(resid = ones(Int, N - 1))
        @test refused(known = zeros(N - 1))
        @test refused(level = [0; site[2:end]])
        @test refused(C = C[1:3, 1:3])                  # level 4 has no row in C
        @test refused(C = ones(4, 5))
        @test refused(C = [C[i, j] + (i == 1 && j == 2) * 0.5 for i in 1:4, j in 1:4])
        @test refused(C = Matrix(Diagonal([1.0, 1, 1, -1])))
        @test refused(C = bad(C, NaN))
        @test refused(y = bad(y, NaN))
        @test refused(X = bad(X, Inf))
        @test refused(W = bad(W, NaN))
        @test refused(known = bad(zeros(N), Inf))
        @test refused(K = 3)
        @test refused(shape = :full)
        @test refused(X = [X X[:, 1]])                  # rank deficient
        day, z = collect(0.0:7.0), randn(rng, N)
        date = 2.46e6 .+ 50 .* day
        @test refused(X = [ones(N) day day .+ 1e-12 .* z])      # and nearly so
        @test refused(X = [ones(N) date date .^ 2 date .^ 3])
        @test !refused(X = [ones(N) day day .+ 1e-7 .* z])
        @test refused(X = Matrix(1.0I, N, N))           # N = q
    end
end
