# A random term given as a sparse factor F (C = F Fᵀ) in the general Gaussian REML engine
# (internal), and the factor built from a tree or pedigree precision.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> test/auto/test_gaussian_reml_factor.jl
using Test, GLLVModels, LinearAlgebra, SparseArrays
using StableRNGs

# Dense side, shared with test_gaussian_reml_general.jl.
isdefined(@__MODULE__, :REMLGeneralDense) ||
    include(joinpath(@__DIR__, "..", "gaussian_reml_dense.jl"))

_rf_rel(a, b) = norm(a - b) / max(1.0, norm(b))

# A rooted tree as `parent[node]` (0 at the root) and the branch above each node. The precision
# of Brownian motion over the non-root nodes, and the node numbers of the tips.
function _rf_tree(parent, len)
    nodes = findall(!=(0), parent)
    at = zeros(Int, length(parent))
    at[nodes] = 1:length(nodes)
    Q = zeros(length(nodes), length(nodes))
    for c in nodes
        a, b, w = at[c], at[parent[c]], 1 / len[c]
        Q[a, a] += w
        b == 0 && continue
        Q[b, b] += w
        Q[a, b] -= w
        Q[b, a] -= w
    end
    tips = setdiff(eachindex(parent), parent)
    path(i) = (out = Int[]; while parent[i] != 0; push!(out, i); i = parent[i]; end; out)
    # The covariance of two tips is the length of the path they share, from the tree itself.
    A = [sum(len[k] for k in intersect(path(i), path(j)); init = 0.0) for i in tips, j in tips]
    return (; Q = sparse(Q), tips = at[tips], A)
end

# Tips 1:n and then the internal nodes: every new node joins `arity` of the open ones.
function _rf_random_tree(rng, n; arity = 2, comb = false)
    parent, open_ = zeros(Int, n), collect(1:n)
    while length(open_) > 1
        k = min(arity, length(open_))
        push!(parent, 0)
        node = length(parent)
        for _ in 1:k
            child = comb ? pop!(open_) : popat!(open_, rand(rng, 1:length(open_)))
            parent[child] = node
        end
        push!(open_, node)
    end
    return _rf_tree(parent, [0.2 + rand(rng) for _ in parent])
end

# Random mating after `nf` founders. Henderson's rules give the precision; the tabular method
# gives the relationships independently. Only the last `nobs_` animals have data.
function _rf_pedigree(rng, nf, n, nobs_)
    sire, dam = zeros(Int, n), zeros(Int, n)
    A = zeros(n, n)
    for i in 1:n
        i > nf && ((sire[i], dam[i]) = (rand(rng, 1:(i - 1)), 0);
                   dam[i] = rand(rng, setdiff(1:(i - 1), sire[i])))
        s, d = sire[i], dam[i]
        for j in 1:(i - 1)
            A[i, j] = A[j, i] = s == 0 ? 0.0 : (A[j, s] + A[j, d]) / 2
        end
        A[i, i] = s == 0 ? 1.0 : 1 + A[s, d] / 2
    end
    Q = zeros(n, n)
    for i in 1:n
        s, d = sire[i], dam[i]
        v = zeros(n)
        v[i] = 1
        var = 1.0
        if s > 0
            v[s] -= 0.5
            v[d] -= 0.5
            var = A[i, i] - (A[s, s] + 2A[s, d] + A[d, d]) / 4
        end
        Q .+= v * v' ./ var
    end
    keep = (n - nobs_ + 1):n
    return (; Q = sparse(Q), tips = collect(keep), A = A[keep, keep])
end

# The designs: p traits on the n species of `tree`, `reps` observations each. The tree term has
# `K` loadings and a variance per trait; `second` adds an independent effect of the species.
# `zero_` puts the loadings, or the first variance per trait of the tree, at zero.
function _rf_design(rng, tree; p = 2, reps = 2, K = 1, second = false, missing_ = 0.0,
        covariate = false, per_trait = false, zero_ = :none, observed = axes(tree.A, 1))
    species = repeat(repeat(collect(observed); inner = p), reps)
    N = length(species)
    trait = repeat(1:p, N ÷ p)
    keep = [i for i in 1:N if rand(rng) >= missing_]
    species, trait = species[keep], trait[keep]
    N = length(keep)
    W = _RGD.traitW(trait, p)
    x = 2000 .+ randn(rng, N)                       # far from zero: `_reml_centred` acts
    Wk = covariate ? _RGD.slopeW(x) : W
    Kk = min(K, size(Wk, 1))
    terms = Any[_RGD.term("tree", species, Wk; C = tree.A, K = Kk),
        _RGD.term("tree diag", species, Wk; C = tree.A, shape = :diag)]
    covariate && pop!(terms)
    second && push!(terms, _RGD.term("species", species, W; shape = :diag))
    X = covariate ? hcat(W', x .- 2000) : W'
    D = _RGD.design(randn(rng, N), X, terms; resid = per_trait ? trait : ones(Int, N))
    θ = _RGD.generic(rng, D)
    zero_ === :loadings && (θ[_RGD.term_range(D, "tree")] .= 0)
    zero_ === :variance && (θ[first(_RGD.term_range(D, "tree diag"))] = 0)
    return _RGD.redraw(D, θ, rng), θ, species
end

# The engine model with a factor in place of each tree covariance.
function _rf_model(D, F)
    terms = _RGP._REMLTerm[_RGP._REMLTerm(t.name, t.level, t.W;
        factor = t.C === nothing ? nothing : F, K = t.K, shape = t.shape) for t in D.terms]
    return _RGP._REMLModel(D.y, D.X, terms; resid = D.resid)
end

function _rf_cases()
    rng = StableRNG(2172)
    star = _rf_tree(vcat(fill(8, 7), 0), ones(8))
    return [
        ("random tree", _rf_random_tree(rng, 9), (;)),
        ("comb tree", _rf_random_tree(rng, 12; comb = true), (; K = 2)),
        ("star", star, (;)),
        ("polytomies", _rf_random_tree(rng, 13; arity = 4), (; second = true)),
        ("pedigree, unobserved ancestors", _rf_pedigree(rng, 5, 24, 10), (;)),
        ("unobserved tips", _rf_random_tree(rng, 14), (; observed = [2, 3, 5, 7, 8, 11, 14])),
        ("missing cells", _rf_random_tree(rng, 10), (; p = 3, K = 2, second = true, missing_ = 0.3)),
        ("uncentred covariate", _rf_random_tree(rng, 9), (; reps = 4, covariate = true, K = 2)),
        ("residual per trait, rank p - 1", _rf_random_tree(rng, 9),
            (; p = 3, K = 2, per_trait = true)),
        ("rank p", _rf_random_tree(rng, 8), (; p = 3, K = 3, per_trait = true, missing_ = 0.2)),
        ("loadings at zero", _rf_random_tree(rng, 9),
            (; p = 3, K = 2, per_trait = true, zero_ = :loadings)),
        ("a variance at zero", _rf_random_tree(rng, 9), (; second = true, zero_ = :variance)),
    ]
end

@testset "Gaussian REML with a sparse factor" begin
    @testset "value, gradient, AI and T: factor, dense C and dense oracle" begin
        for (label, tree, opts) in _rf_cases()
            @testset "$label" begin
                rng = StableRNG(length(label))
                D, θ, _ = _rf_design(rng, tree; opts...)
                F = _RGP._reml_precision_factor(tree.Q, tree.tips)
                @test _rf_rel(Matrix(F * F'), tree.A) <= 1e-12
                M, Md = _rf_model(D, F), _rg_model(D)
                @test M.terms[1].C === nothing && M.terms[1].factor == F
                @test _rf_rel(M.cdiag[1], Md.cdiag[1]) <= 1e-12
                pt, pd = _RGP._reml_point(θ, M), _RGP._reml_point(θ, Md)
                # The dense gradient loses digits with the uncentred covariate.
                tol = get(opts, :covariate, false) ? 1e-5 : 1e-9
                @test _rf_rel(pt.f, pd.f) <= tol
                @test _rf_rel(pt.g, pd.g) <= tol
                @test _rf_rel(pt.f, _RGD.value(θ, D)) <= tol
                so = _RGD.second_order(θ, D)
                AI = _RGP._reml_average_information(pt.st, M)
                T = _RGP._reml_T(pt.g, pt.dS, M)
                @test _rf_rel(pt.g, so.score) <= tol
                @test _rf_rel(AI, so.AI) <= tol
                @test _rf_rel(T, so.T) <= tol
                @test _rf_rel(AI, _RGP._reml_average_information(pd.st, Md)) <= tol
                @test _rf_rel(T, _RGP._reml_T(pd.g, pd.dS, Md)) <= tol
            end
        end
    end

    @testset "centring, rebasing and the fit with a factor" begin
        rng = StableRNG(31)
        tree = _rf_random_tree(rng, 9)
        D, θ, _ = _rf_design(rng, tree; reps = 4, covariate = true, K = 2)
        F = _RGP._reml_precision_factor(tree.Q, tree.tips)
        M = _rf_model(D, F)
        # The intercept of the covariate term is centred within species (X spans them here).
        X = hcat(_RGD.indicators(D.terms[1].level, 9), D.terms[1].W[2, :] .- 2000)
        t, noise = _RGP._reml_centred(M.terms[1], _RGP._reml_x_basis(X))
        @test t.factor === M.terms[1].factor && t.C === nothing
        @test t.W != M.terms[1].W && maximum(noise) > 100
        Mc = _RGP._REMLModel(D.y, X, [t])
        Mcd = _RGP._REMLModel(D.y, X, [_RGP._REMLTerm("tree", D.terms[1].level, t.W; C = tree.A, K = 2)])
        @test _rf_rel(_RGP._reml_value(θ, Mc), _RGP._reml_value(θ, Mcd)) <= 1e-9
        # What the species effects in X absorb is the same for both.
        @test _RGP._reml_lost(Mc) == _RGP._reml_lost(Mcd)
        @test isempty(_RGP._reml_lost(M))
        # w_new = B w and y_new = y / s.
        B = [1.0 0; -2000 1]
        Mb = _RGP._reml_rebase(M, [B], 3.0)
        @test Mb.terms[1].factor === M.terms[1].factor && Mb.terms[1].C === nothing
        φ = _RGP._reml_change(θ, M, [inv(B')], 3.0)
        N, q = size(D.X)
        @test _rf_rel(_RGP._reml_value(φ, Mb) + (N - q) * log(3), _RGP._reml_value(θ, M)) <= 1e-8
        a, b = _RGP._reml_ai(M), _RGP._reml_ai(_rg_model(D))
        @test a.converged && b.converged
        @test a.value ≈ b.value rtol = 1e-8
    end

    @testset "a lost variance with a residual per trait" begin
        rng = StableRNG(41)
        tree = _rf_random_tree(rng, 9)
        D, _, _ = _rf_design(rng, tree; p = 3, per_trait = true)
        F = _RGP._reml_precision_factor(tree.Q, tree.tips)
        @test isempty(_RGP._reml_lost(_rf_model(D, F)))
        # Trait 3 in one cell: its residual variance and its loading cannot be told apart.
        trait = [findfirst(==(1), view(D.terms[1].W, :, i)) for i in eachindex(D.y)]
        keep = vcat(findall(!=(3), trait), findfirst(==(3), trait))
        cut(t) = _RGD.term(t.name, t.level[keep], t.W[:, keep]; C = t.C, K = t.K, shape = t.shape)
        Dc = _RGD.design(D.y[keep], D.X[keep, :], map(cut, D.terms); resid = D.resid[keep])
        @test _RGD.visible(Dc).nullity > 0
        M, Md = _rf_model(Dc, F), _rg_model(Dc)
        @test !isempty(_RGP._reml_lost(M))
        @test _RGP._reml_lost(M) == _RGP._reml_lost(Md)
    end

    @testset "_reml_rotate" begin
        rng = StableRNG(5)
        tree = _rf_random_tree(rng, 10)
        F = _RGP._reml_precision_factor(tree.Q, tree.tips)
        p, n = 2, 20                                         # 10 species, 2 observations
        D, θ, _ = _rf_design(rng, tree; p, reps = 2, second = true)
        M = _rf_model(D, F)
        @test _RGP._reml_rotate(M, p, n) === M
        R = _RGP._reml_rotate(M, p, n; factors = true)
        @test R !== M && all(t -> t.C === nothing && t.factor === nothing, R.terms)
        @test _RGP._reml_value(θ, R) ≈ _RGP._reml_value(θ, M) rtol = 1e-10
        @test _RGP._reml_value(θ, R) ≈ _RGP._reml_value(θ, _RGP._reml_rotate(_rg_model(D), p, n)) rtol = 1e-10
        # A factor beside a dense C: with the same eigenvectors, and without.
        for (C, rotates) in ((tree.A * tree.A, true), (_RGD.spd(rng, 10), false))
            terms = [M.terms[1], _RGP._REMLTerm("dense", D.terms[1].level, D.terms[1].W; C, shape = :diag)]
            Mx = _RGP._REMLModel(D.y, D.X, terms)
            @test _RGP._reml_rotate(Mx, p, n) === Mx
            Rx = _RGP._reml_rotate(Mx, p, n; factors = true)
            @test (Rx !== Mx) == rotates
            θx = vcat(0.8, 0.3, 0.5, 0.4, -0.2)
            @test _RGP._reml_value(θx, Rx) ≈ _RGP._reml_value(θx, Mx) rtol = 1e-10
        end
        # Missing cells: nothing to rotate, the factor stays.
        Dm, _, _ = _rf_design(rng, tree; p, reps = 2, missing_ = 0.2)
        Mm = _rf_model(Dm, F)
        @test _RGP._reml_rotate(Mm, p, n; factors = true) === Mm
        # A whole column without data: every other column is complete, but there are not p n cells.
        Ms = _RGP._REMLModel(D.y[1:(end - p)], D.X[1:(end - p), :], [_RGP._REMLTerm(t.name,
            D.terms[1].level[1:(end - p)], D.terms[1].W[:, 1:(end - p)]; factor = F, shape = :diag)
            for t in D.terms[1:1]])
        @test _RGP._reml_rotate(Ms, p, n; factors = true) === Ms
        # Many columns: the sparse factor is kept. The limit is 300 p columns for each term with a
        # factor, here 2 terms and p = 2.
        big = _rf_random_tree(rng, 200)
        Fb = _RGP._reml_precision_factor(big.Q, big.tips)
        for (reps, rotates) in ((6, true), (7, false))
            Db, θb, _ = _rf_design(rng, big; p, reps)
            Mb = _rf_model(Db, Fb)
            Rb = _RGP._reml_rotate(Mb, p, 200reps; factors = true)
            @test (Rb !== Mb) == rotates
            rotates && @test _RGP._reml_value(θb, Rb) ≈ _RGP._reml_value(θb, Mb) rtol = 1e-10
        end
    end

    @testset "named terms: factor and dense C give the same fit" begin
        rng = StableRNG(8)
        tree = _rf_random_tree(rng, 12)
        F = _RGP._reml_precision_factor(tree.Q, tree.tips)
        p, n = 3, 24
        level = repeat(repeat(1:12; inner = p), 2)
        W = repeat(Matrix(1.0I, p, p), 1, n)
        g = F * randn(rng, size(F, 2), p)
        Y = [g[(i - 1) % 12 + 1, t] + 0.5 * randn(rng) for t in 1:p, i in 1:n]
        design = _RGP._reml_trait_design(p, n, nothing)
        for seen in (trues(p, n), BitMatrix([rand(rng) > 0.15 for t in 1:p, i in 1:n]))
            fit(C, factor) = _RGP._reml_terms_fit("test", :sources, Y, seen, design,
                [_RGP._REMLNamedTerm(:phylo, ["trait1", "trait2", "trait3"], level, W, 1, :diag, false,
                    C, 12, factor)]; spread = 0, algorithm = :ai_reml, iterations = 100)
            a, b = fit(nothing, F), fit(tree.A, nothing)
            @test a.reml_loglik ≈ b.reml_loglik rtol = 1e-8
            @test a.Σ[1] ≈ b.Σ[1] rtol = 1e-5
            @test a.sigma_eps ≈ b.sigma_eps rtol = 1e-5
        end
    end

    @testset "elimination order" begin
        rng = StableRNG(9)
        # A pedigree has cycles: the default order is used.
        ped = _rf_pedigree(rng, 4, 20, 8)
        @test _RGP._reml_centroid_order(ped.Q) === nothing
        star = _rf_tree(vcat(fill(6, 5), 0), ones(6))
        @test sort(_RGP._reml_centroid_order(star.Q)) == 1:5
        # A comb tree of 1,000 tips stays sparse: the path from root to tip has up to 999 branches.
        n = 1000
        parent = zeros(Int, 2n - 1)
        parent[1] = parent[2] = n + 1
        for i in 3:n
            parent[i] = parent[n + i - 2] = n + i - 1
        end
        len = zeros(2n - 1)
        height = vcat(zeros(n), 1:(n - 1)) ./ (n - 1)
        for i in 1:(2n - 2)
            len[i] = height[parent[i]] - height[i]
        end
        at = cumsum(parent .!= 0)
        nodes = findall(!=(0), parent)
        I_, J_, V_ = Int[], Int[], Float64[]
        for c in nodes
            a, w = at[c], 1 / len[c]
            push!(I_, a); push!(J_, a); push!(V_, w)
            parent[parent[c]] == 0 && continue
            b = at[parent[c]]
            append!(I_, (b, a, b)); append!(J_, (b, b, a)); append!(V_, (w, -w, -w))
        end
        Q = sparse(I_, J_, V_)
        F = _RGP._reml_precision_factor(Q, 1:n)
        @test nnz(F) <= 15_000
        # Shared path of tips i < j (2 ≤ j): from the node that joins tip j to the root.
        share(j) = 1 - height[n + max(j, 2) - 1]
        for (i, j) in ((1, 2), (1, 500), (700, 900), (n, n - 1))
            @test dot(F[i, :], F[j, :]) ≈ share(max(i, j)) atol = 1e-8
        end
        @test all(i -> dot(F[i, :], F[i, :]) ≈ 1, (1, 2, 500, n))
    end

    @testset "input checks" begin
        F = sparse(1.0I, 3, 3)
        W = ones(1, 3)
        @test_throws ArgumentError _RGP._REMLTerm("a", 1:3, W; C = Matrix(1.0I, 3, 3), factor = F)
        @test_throws ArgumentError _RGP._REMLTerm("a", [1, 2, 4], W; factor = F)
        @test_throws ArgumentError _RGP._REMLTerm("a", 1:3, W; factor = F .* NaN)
        @test_throws ArgumentError _RGP._reml_precision_factor(sparse(-1.0I, 3, 3), 1:3)
    end
end
