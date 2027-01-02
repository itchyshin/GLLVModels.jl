# `fit_phylo_latent_gllvm`: the Julia twin of gllvmTMB's bare Gaussian
# `phylo_latent(species, d = K)` at gllvmTMB P1
# (9539352f66f2db2cc26b1c393e67212a359b60c9, version 0.7.1).
#
# The model is R's `phylo_rr` block: per-trait intercepts, a rank-K
# lower-triangular trait loading matrix on K independent phylogenetic fields
# with prior precision `A^{-1}` over the augmented (root-dropped) nodes, and
# one shared Gaussian residual. It is fitted by the existing
# `fit_precision_multivariate` path; this file only admits R's inputs, matches
# species by label and ports R's refusals. See
# `docs/design/phylo-latent-port-spec.md` (draft PR #545) for the R citations.
#
# Two P1 facts differ from the spec and are recorded in the decisions note:
#  * R's in-keyword `phylo_latent(Ainv = )` is rewritten to
#    `vcv = solve(as.matrix(Ainv))` (R/brms-sugar.R:3311-3319), i.e. the dense
#    ridged route. The twin ports exactly that; R's sparse direct route
#    (reached only by a global sparse `phylo_vcv`) has no keyword twin.
#  * R's tree validator (R/phylo-tree-precision.R:70-160) does not refuse a
#    node of out-degree one, so no unary-node refusal is added.

using LinearAlgebra
using SparseArrays

const _PHYLO_LATENT_RIDGE = 1e-8          # R/fit-multi.R:4741, replicated exactly
const _PHYLO_LATENT_KAPPA_WARN = 1e8       # Q2 condition-number warning (never a refusal)

@noinline function _phylo_latent_refuse(sentence::AbstractString, tag::AbstractString,
        hint::AbstractString = "")
    msg = isempty(hint) ? "$(sentence) ($(tag))" : "$(sentence) ($(tag)) $(hint)"
    throw(ArgumentError(msg))
end

# A general rooted tree as parent/child/edge-length arrays, tips first in
# tip-label order. Accepts a Newick string (polytomies and unary nodes are
# represented as R represents them) or an `AugmentedPhy`.
function _phylo_latent_tree_edges(tree::AbstractString)
    s = filter(!isspace, String(tree))
    parsed = try
        endswith(s, ";") || error("no terminating ';'")
        body = s[1:prevind(s, lastindex(s))]
        c = _NewickCursor(body, firstindex(body))
        node_parent = Int[]; node_is_leaf = Bool[]; node_name = String[]
        node_length = Float64[]; leaf_indices = Int[]; leaf_names = String[]
        root = _parse_node!(c, node_parent, node_is_leaf, node_name, node_length,
            leaf_indices, leaf_names)
        c.i <= lastindex(c.s) && error("extra characters after the tree")
        (node_parent, node_is_leaf, node_length, leaf_indices, leaf_names, root)
    catch err
        err isa InterruptException && rethrow()
        _phylo_latent_refuse("tree must be a phylogeny object.",
            "GJL-GATE-PHYLO-LATENT-TREE",
            "The Newick string could not be parsed: $(sprint(showerror, err)).")
    end
    node_parent, node_is_leaf, node_length, leaf_indices, leaf_names, root = parsed
    n_total = length(node_parent)
    n_tip = length(leaf_indices)
    # Renumber: tips 1:n_tip in encounter order, internal nodes after.
    new_id = zeros(Int, n_total)
    for (k, old) in enumerate(leaf_indices)
        new_id[old] = k
    end
    next = n_tip
    for old in 1:n_total
        node_is_leaf[old] && continue
        next += 1
        new_id[old] = next
    end
    parent = Int[]; child = Int[]; len = Float64[]
    for old in 1:n_total
        node_parent[old] == 0 && continue
        push!(parent, new_id[node_parent[old]])
        push!(child, new_id[old])
        push!(len, node_length[old])
    end
    return (n_tip = n_tip, n_total = n_total, tip_labels = collect(String, leaf_names),
            parent = parent, child = child, edge_length = len, root = new_id[root])
end

function _phylo_latent_tree_edges(tree::AugmentedPhy)
    p = tree.n_leaves
    n_total = tree.n_total
    Q = tree.Q_topology
    rows = rowvals(Q); vals = nonzeros(Q)
    # Tips first (tip-label order), internal nodes after.
    order = vcat(tree.leaf_indices, setdiff(1:n_total, tree.leaf_indices))
    new_id = zeros(Int, n_total)
    new_id[order] = 1:n_total
    parent = Int[]; child = Int[]; len = Float64[]
    visited = falses(n_total)
    visited[tree.root_index] = true
    queue = [tree.root_index]
    head = 1
    while head <= length(queue)
        i = queue[head]; head += 1
        for idx in nzrange(Q, i)
            j = rows[idx]
            (j == i || visited[j]) && continue
            visited[j] = true
            push!(queue, j)
            push!(parent, new_id[i]); push!(child, new_id[j])
            # Off-diagonal entries store -scale / branch_length.
            push!(len, -tree.scale / vals[idx])
        end
    end
    return (n_tip = p, n_total = n_total, tip_labels = copy(tree.leaf_names),
            parent = parent, child = child, edge_length = len,
            root = new_id[tree.root_index])
end

_phylo_latent_tree_edges(::Any) = _phylo_latent_refuse("tree must be a phylogeny object.",
    "GJL-GATE-PHYLO-LATENT-TREE",
    "Pass a Newick string or an AugmentedPhy (augmented_phy / make_phy).")

"""
    _phylo_latent_tree_precision(tree) -> (phy::PrecisionPhy, tip_labels)

R's `.gllvm_phylo_tree_precision(tree, correlation = TRUE)`
(`R/phylo-tree-precision.R:183-249`): validate, keep every non-root node
(internal nodes first, tips last in tip-label order), add `1/edge_length`
blocks with the root row dropped, scale by the root-to-tip height, and record
`log_det = n_aug * log(height) - sum(log(edge_length))`. Polytomies give
`n_aug = n_tip + Nnode - 1`, exactly as in R.
"""
function _phylo_latent_tree_precision(tree)
    e = _phylo_latent_tree_edges(tree)
    n_tip, n_total = e.n_tip, e.n_total
    tag = "GJL-GATE-PHYLO-LATENT-TREE"
    labels = e.tip_labels
    (n_tip >= 2 && all(!isempty, labels)) ||
        _phylo_latent_refuse("tree must contain at least two non-missing tip labels.", tag)
    length(unique(labels)) == n_tip ||
        _phylo_latent_refuse("tree tip labels must be unique.", tag)
    (all(isfinite, e.edge_length) && length(e.edge_length) == n_total - 1) ||
        _phylo_latent_refuse("tree must contain finite branch lengths for every edge.", tag)
    all(>=(0), e.edge_length) ||
        _phylo_latent_refuse("tree branch lengths must be non-negative.", tag)
    # Root-to-node depths.
    depth = fill(NaN, n_total)
    depth[e.root] = 0.0
    children = [Int[] for _ in 1:n_total]
    elen = zeros(n_total)
    for k in eachindex(e.child)
        push!(children[e.parent[k]], e.child[k])
        elen[e.child[k]] = e.edge_length[k]
    end
    stack = [e.root]
    while !isempty(stack)
        i = pop!(stack)
        for c in children[i]
            depth[c] = depth[i] + elen[c]
            push!(stack, c)
        end
    end
    tip_depths = depth[1:n_tip]
    height = tip_depths[1]
    tol = sqrt(eps(Float64)) * max(1.0, abs(height), maximum(abs, tip_depths))
    maximum(abs.(tip_depths .- height)) <= tol ||
        _phylo_latent_refuse("tree must be ultrametric. Root-to-tip distances differ by more than $(sqrt(eps(Float64))).",
            "GJL-GATE-PHYLO-NONULTRAMETRIC")
    all(>(0), tip_depths) ||
        _phylo_latent_refuse("tree must have positive root-to-tip height.", tag)
    all(>(0), e.edge_length) ||
        _phylo_latent_refuse("tree branch lengths must be positive to build sparse precision.", tag)
    # R's node order: internal (non-root) nodes first, tips last.
    internal = [i for i in (n_tip + 1):n_total if i != e.root]
    included = vcat(internal, collect(1:n_tip))
    n_aug = length(included)
    index = zeros(Int, n_total)
    index[included] = 1:n_aug
    I = Int[]; J = Int[]; V = Float64[]
    for k in eachindex(e.child)
        c = index[e.child[k]]
        w = 1.0 / e.edge_length[k]
        push!(I, c); push!(J, c); push!(V, w)
        if e.parent[k] != e.root
            pa = index[e.parent[k]]
            append!(I, (pa, pa, c)); append!(J, (pa, c, pa)); append!(V, (w, -w, -w))
        end
    end
    scale = height
    V .*= scale
    log_det = n_aug * log(scale) - sum(log, e.edge_length)
    node_labels = vcat(["node$(i)" for i in internal], labels)
    species_aug_id = index[1:n_tip]
    phy = PrecisionPhy(I, J, V, n_aug, n_tip, node_labels, log_det, scale, species_aug_id)
    return phy, labels
end

# Trees whose very short branches make `height / edge_length` entries too large
# to store in `Float64` without rounding in `Q`: the analytic `log_det` shipped
# with the bundle is still the right target, but the recomputed value differs
# from it by more than an admitted fit may carry, 1e-4 (issue #1218; the limit
# below that grows with the tree, see `_precision_logdet_agrees`).
# Called by the Gaussian fitter only: the Poisson fitter shares the builder
# above but does not use `log_det` and fits such trees.
@noinline function _phylo_latent_tree_precision_float64_gate(phy::PrecisionPhy, tree)
    _, _, abs_diff = try
        precision_logdet_check(phy)
    catch err
        err isa InterruptException && rethrow()
        _phylo_latent_refuse("could not verify the tree precision log-determinant.",
            "GJL-GATE-PRECISION-FIT-LOGDET")
    end
    _precision_logdet_agrees(phy.Q, abs_diff) && return
    F = cholesky(Symmetric(phy.Q); check = false)
    issuccess(F) ||
        _phylo_latent_refuse("tree branch lengths do not yield a positive-definite " *
            "augmented precision.", "GJL-GATE-PRECISION-FIT-PD")
    min_branch = minimum(_phylo_latent_tree_edges(tree).edge_length)
    tol = _PRECISION_FIT_LOGDET_MAX_TOL
    throw(ArgumentError("GJL-GATE-PHYLO-TREE-PRECISION-FLOAT64: shortest branch " *
        "length is $(min_branch); the augmented phylogenetic precision cannot be " *
        "stored in Float64 accurately enough for its log-determinant (recomputed " *
        "from the stored matrix) to match the analytic value within $(tol) " *
        "(|Δ| = $(abs_diff)). The precision matrix is ill-conditioned but not " *
        "singular. Use the correlation-kernel route instead of the sparse tree " *
        "route: `fit_kernel_indep_gllvm` or `fit_kernel_dep_gllvm` with the tip " *
        "correlation matrix (an independent or unstructured trait covariance, " *
        "not a rank-d one)."))
end

"""
    _phylo_latent_dense_precision(vcv, tip_labels, levels) -> PrecisionPhy

R's legacy dense route (`R/fit-multi.R:4724-4755`): reorder the tip covariance
to the species levels, add the `1e-8` diagonal ridge, invert, and record
`log_det = -logdet(A + 1e-8 I)`. Tip-only precision with the identity map.
"""
function _phylo_latent_dense_precision(vcv::AbstractMatrix, labels::Vector{String},
        levels::Vector{String})
    idx = [findfirst(==(l), labels) for l in levels]
    Aphy = Matrix{Float64}(vcv[idx, idx]) + _PHYLO_LATENT_RIDGE * I
    F = try
        cholesky(Symmetric(Aphy))
    catch err
        err isa PosDefException || rethrow()
        _phylo_latent_refuse("phylo_vcv must be a positive-definite covariance matrix.",
            "GJL-GATE-PHYLO-LATENT-VCV")
    end
    kappa = cond(Aphy)
    kappa > _PHYLO_LATENT_KAPPA_WARN &&
        @warn "phylo_vcv is ill-conditioned (condition number $(round(kappa; sigdigits = 3)) > 1e8 after the 1e-8 ridge); estimates may be numerically fragile."
    Qd = inv(F)
    Qd = (Qd + Qd') / 2
    Qs = sparse(Qd)
    I_, J_, V_ = findnz(Qs)
    p = length(levels)
    return PrecisionPhy(I_, J_, V_, p, p, levels, -logdet(F), 1.0, collect(1:p))
end

# A covariance or precision matrix must be finite and symmetric. The dense
# route factorises `Symmetric(A)`, which reads the upper triangle only, so a
# non-symmetric matrix was fitted as if its lower triangle did not exist, and a
# NaN reached LAPACK. Only the rows and columns in `idx` are read and checked.
# An asymmetry up to 1e-5 of the largest entry is accepted as rounding.
function _phylo_latent_check_dense(M::AbstractMatrix, what::AbstractString,
        idx::AbstractVector{<:Integer} = axes(M, 1))
    B = view(M, idx, idx)
    all(isfinite, B) || _phylo_latent_refuse(
        "$(what) must contain only finite values.", "GJL-GATE-PHYLO-LATENT-VCV")
    scale = isempty(B) ? 0.0 : Float64(maximum(abs, B))
    for j in idx, i in idx
        i < j || continue
        abs(M[i, j] - M[j, i]) <= 1e-5 * scale || _phylo_latent_refuse(
            "$(what) must be symmetric; entries [$(i), $(j)] and [$(j), $(i)] differ.",
            "GJL-GATE-PHYLO-LATENT-VCV")
    end
    return nothing
end

function _phylo_latent_coverage(levels::Vector{String}, covered::Vector{String},
        observed::Vector{String}, what::AbstractString)
    missing_levels = setdiff(levels, covered)
    isempty(missing_levels) && return nothing
    unused = intersect(missing_levels, setdiff(levels, observed))
    observed_missing = intersect(missing_levels, observed)
    parts = String["$(what) do not cover all species levels."]
    if !isempty(unused)
        n = length(unused)
        push!(parts, "$(n) declared level$(n > 1 ? "s" : "") of `species` " *
            "$(n > 1 ? "have" : "has") no observations and $(n > 1 ? "are" : "is") " *
            "not covered: $(join(unused, ", ")).")
        push!(parts, "Call `droplevels()` on `species` (in Julia: drop the unused " *
            "labels from `species_levels`) so its levels match the species actually being fit.")
    end
    if !isempty(observed_missing)
        n = length(observed_missing)
        push!(parts, "$(n) observed species level$(n > 1 ? "s" : "") of `species` not " *
            "covered: $(join(observed_missing, ", ")). This is a genuine mismatch and is " *
            "NOT fixed by droplevels() -- supply a tree/vcv that covers these species.")
    end
    _phylo_latent_refuse(join(parts, " "), "GJL-GATE-PHYLO-LATENT-COVERAGE")
end

"""
    fit_phylo_latent_gllvm(Y, species; d = 1, tree = nothing, vcv = nothing,
                           A = nothing, Ainv = nothing, tip_labels = nothing,
                           species_levels = nothing, unique = false, rho = 1,
                           X = nothing, start = nothing, g_tol = 1e-5,
                           iterations = 400) -> PrecisionMultivariateFit

Fit the Gaussian phylogenetic latent-factor model of gllvmTMB's
`phylo_latent(species, d = K)` (the twin of R at gllvmTMB 0.7.1):

    y[t, o] = b[t] + sum_k Lambda[t, k] * g_k[species(o)] + eps[t, o],
    g_k ~ N(0, A) independently over k,  eps ~ N(0, sigma_eps^2),

with `A` the unit-height (correlation-form) phylogenetic covariance, a
lower-triangular `T x K` loading matrix `Lambda` with a signed diagonal (only
`Sigma_phy = Lambda * Lambda'` is identified), one intercept per trait and one
shared residual variance. The phylogenetic scale is fixed at one and absorbed
by `Lambda`, as in R.

`Y` is traits x observations; `species[o]` is the label of observation `o`.
Species are matched to the phylogeny by label (R's factor-level rule), never
by position. `species_levels` optionally declares the full level set (R's
factor levels, which may include labels with no observations); it defaults
to the sorted distinct labels of `species`. Tips of a tree that carry no
observation are legal and are integrated out.

Exactly one phylogeny source is required:

* `tree`: a Newick string or an [`AugmentedPhy`](@ref). The sparse precision
  over every non-root node is built as R builds it (internal nodes first, tips
  last, entries `height / edge_length`), so polytomies are admitted with
  `n_aug = n_tip + Nnode - 1`. The tree must be ultrametric.
* `vcv` (or its alias `A`): a dense tip covariance with row labels
  `tip_labels`. R's `1e-8` diagonal ridge is added before inversion, exactly as
  in R, so the dense route and the tree route agree only to roughly `1e-5` in
  log-density. A condition number above `1e8` warns; it never refuses.
* `Ainv`: a precision matrix with row labels `tip_labels`, treated exactly as
  R's keyword treats it (`vcv = solve(as.matrix(Ainv))`): it is inverted over
  all its rows first, so unobserved rows (ancestors, extra tips) are
  marginalised, then subset to the species levels and passed through the
  dense ridged route above. R's separate sparse direct route, reached only by
  a global sparse `phylo_vcv` argument, has no keyword twin and is not
  admitted here.

Refusals port R's sentences: `d` above the number of traits, no source, two
sources, a non-phylogeny `tree`, a non-ultrametric tree, `vcv` without labels,
and species labels the source does not cover (naming `droplevels()` when the
uncovered level has no observations). One Julia scope fence is labelled as
such: `rho != 1` (`GJL-GATE-PHYLO-LATENT-RHO`; R accepts `rho`, the twin does
not yet).

The model is equivariant to a common rescaling of `Y`, but the search is not:
when the within-trait standard deviation of `Y` is outside `0.1` to `10` and no
`start` is given, the standardised response is fitted as well. That second fit is returned only when
its log-likelihood is higher by more than `1e-6`, or when it converged at the
same value and the first did not, so a response in units of 1e4 does not stop at
the default start with the phylogenetic loadings near zero. `iterations` then
counts the search on the standardised response.

`unique = true` adds a per-trait phylogenetic unique variance (positive log
link); it corresponds to the folded diagonal of gllvmTMB's
`phylo_latent(species, d = K, unique = TRUE)`.

Optimisation uses finite-difference gradients because the sparse Cholesky
does not accept automatic-differentiation numbers. `g_tol` is an absolute
bound on the largest finite-difference gradient entry, and `converged = true`
requires it. L-BFGS can stall a hair short of the optimum with the gradient
just above `g_tol` (where it stalls depends on the platform's BLAS); from such
a stall the fitter takes at most three Newton steps on the finite-difference
Hessian, accepting only positive-definite descent steps, and refits from the
polished point under the same `g_tol`. A step that changes the objective by
less than it can resolve (a rise of at most `1000 * eps() * max(1, |nll|)`)
is accepted when it lowers the largest gradient entry. On the A15 receipt (100 species, 5
replicates, 20 traits, `d = 2`, objective about 7372) L-BFGS alone stops at
gradient `2e-4`; after the polish the fit reports `converged = true` with
gradient `6e-6` and matches R's logLik to `3e-13`. A fit that is genuinely not
stationary still reports `converged = false`; inspect `gradient_norm` and
`stopping_reason` rather than raising `g_tol` blindly. A fit that stops at the
objective's rounding floor (positive-definite finite-difference Hessian, Newton
decrement `g' H^-1 g / 2` at most `1000 * eps() * max(1, |nll|)`, and
`max |gradient| <= 100 * max(g_tol, 1e-5)`) is reported `converged = true` with
`stopping_reason = :rounding_floor` only when the stored `gradient_norm` is
already `<= g_tol` (#822). The fitter never reports `converged = true` when
`gradient_norm > g_tol`. When the phylogenetic loadings end at zero, next to the
residual standard deviation, the estimates are kept, a warning says so,
`converged` is `false` and `stopping_reason` is `:boundary`. Returns a
[`PrecisionMultivariateFit`](@ref) with `residual_mode = :shared`; use
`extract_Sigma(fit; level = :phy)` and [`extract_phylo_signal`](@ref).

`reml = true` (experimental) fits the same model by restricted maximum likelihood and returns a
[`GaussianREMLTermsFit`](@ref) (`model = :phylo`, no species labels). `Y` may then have `missing`
cells, `algorithm` is `:ai_reml` (the default) or `:lbfgs`, and `start` and `g_tol` are refused.
A `tree` is used in sparse form for large trees with few traits. With complete data and many traits
for the number of columns, a dense matrix between the columns is faster and is used instead. `vcv`,
`A` and `Ainv` are always dense.
Each fit is run from several starts, which does not guarantee the highest maximum.
"""
function fit_phylo_latent_gllvm(Y0::AbstractMatrix{<:Union{Missing,Real}}, species::AbstractVector;
        d::Integer = 1, tree = nothing, vcv = nothing, A = nothing, Ainv = nothing,
        tip_labels = nothing, species_levels = nothing, unique::Bool = false,
        rho::Real = 1, X = nothing, start = nothing, g_tol::Real = 1e-5,
        iterations::Integer = 400, reml::Bool = false, algorithm = nothing)
    _reml_controls("fit_phylo_latent_gllvm", reml, algorithm,
        (; start = (start, nothing), g_tol = (g_tol, 1e-5)))
    # With reml = true, missing cells are left out of the likelihood; otherwise they are refused.
    Y = reml ? Y0 : _complete_response("fit_phylo_latent_gllvm", Y0)
    rho == 1 || _phylo_latent_refuse(
        "rho is outside the A14/A15 scope of the Julia twin; fit rho = 1 or use R.",
        "GJL-GATE-PHYLO-LATENT-RHO")
    source_tag = "GJL-GATE-PHYLO-LATENT-SOURCE"
    (A !== nothing && vcv !== nothing) && _phylo_latent_refuse(
        "phylo_latent() got both A and vcv.", source_tag, "These are aliases -- supply only one.")
    # R turns A into vcv first, so A together with Ainv meets the same refusal.
    (Ainv !== nothing && (vcv !== nothing || A !== nothing)) && _phylo_latent_refuse(
        "phylo_latent() got both Ainv and vcv.", source_tag, "These are aliases -- supply only one.")
    if Ainv !== nothing
        # R/brms-sugar.R:3317: `vcv = solve(as.matrix(Ainv))`, inverted over all
        # rows before the species-level subset of the dense route.
        Ainv isa AbstractMatrix || _phylo_latent_refuse(
            "Ainv must be a numeric matrix.", "GJL-GATE-PHYLO-LATENT-VCV")
        Ainv_dense = Matrix{Float64}(Ainv)
        size(Ainv_dense, 1) == size(Ainv_dense, 2) || _phylo_latent_refuse(
            "Ainv must be square.", "GJL-GATE-PHYLO-LATENT-VCV")
        _phylo_latent_check_dense(Ainv_dense, "Ainv")
        vcv = try
            inv(Ainv_dense)
        catch err
            err isa LinearAlgebra.SingularException || rethrow()
            _phylo_latent_refuse("Ainv must be invertible.", "GJL-GATE-PHYLO-LATENT-VCV")
        end
    end
    dense = A !== nothing ? A : vcv
    n_sources = count(!isnothing, (tree, dense))
    n_sources == 0 && _phylo_latent_refuse(
        "phylo_latent() / phylo_slope() found in formula but phylo_vcv (or phylo_tree) is NULL.",
        source_tag, "Pass tree = ... or vcv = ... to fit_phylo_latent_gllvm.")
    n_sources > 1 && _phylo_latent_refuse(
        "Supply one of tree, vcv, or A / Ainv.", source_tag)
    n_traits, m = size(Y)
    d > n_traits && _phylo_latent_refuse(
        "phylo_latent(d = $(d)) exceeds the number of traits ($(n_traits)); the latent rank must satisfy d <= n_traits.",
        "GJL-GATE-PHYLO-LATENT-RANK", "Pass d at most $(n_traits).")
    d >= 1 || throw(ArgumentError("d must be a positive integer"))
    length(species) == m || throw(DimensionMismatch(
        "species has length $(length(species)); Y has $(m) observations (columns)"))
    obs_labels = String[string(s) for s in species]
    observed = sort(Base.unique(obs_labels))
    levels = species_levels === nothing ? observed : String[string(l) for l in species_levels]
    length(Base.unique(levels)) == length(levels) ||
        throw(ArgumentError("species_levels must not repeat a label"))
    issubset(observed, levels) || throw(ArgumentError(
        "species_levels must include every label in species; missing: " *
        join(setdiff(observed, levels), ", ")))

    phy, tip_names, C = if tree !== nothing
        phy_t, labels_t = _phylo_latent_tree_precision(tree)
        _phylo_latent_coverage(levels, labels_t, observed, "phylo_tree tip labels")
        _phylo_latent_tree_precision_float64_gate(phy_t, tree)
        (phy_t, labels_t, nothing)
    else
        dense isa AbstractMatrix || _phylo_latent_refuse(
            "phylo_vcv must be a numeric matrix.", "GJL-GATE-PHYLO-LATENT-VCV")
        tip_labels === nothing && _phylo_latent_refuse(
            "phylo_vcv must have rownames matching levels of species.",
            "GJL-GATE-PHYLO-LATENT-LABELS", "Pass tip_labels = the row labels of vcv.")
        labels_d = String[string(l) for l in tip_labels]
        size(dense) == (length(labels_d), length(labels_d)) || _phylo_latent_refuse(
            "phylo_vcv must be square with one row per tip label.", "GJL-GATE-PHYLO-LATENT-LABELS")
        length(Base.unique(labels_d)) == length(labels_d) || _phylo_latent_refuse(
            "phylo_vcv rownames must be unique.", "GJL-GATE-PHYLO-LATENT-LABELS")
        _phylo_latent_coverage(levels, labels_d, observed, "phylo_vcv rownames")
        # Only the tips in the fit are read, so only they are checked. A vcv
        # obtained by inverting Ainv was checked as Ainv above, over all rows
        # because all of them enter the inverse.
        Ainv === nothing && _phylo_latent_check_dense(dense, "phylo_vcv",
            [findfirst(==(l), labels_d) for l in levels])
        idx = [findfirst(==(l), labels_d) for l in levels]
        (_phylo_latent_dense_precision(dense, labels_d, levels), levels,
            reml ? Matrix(Symmetric(Matrix{Float64}(dense[idx, idx]))) + _PHYLO_LATENT_RIDGE * I : nothing)
    end
    tip_position = Dict(l => i for (i, l) in enumerate(tip_names))
    species_id = [tip_position[l] for l in obs_labels]
    # REML takes a tree as its precision, and a covariance matrix as it is (with the same ridge).
    reml && C !== nothing && _validate_precision_fit_input(phy)     # the same admission as ML
    reml && return _fit_phylo_reml("fit_phylo_latent_gllvm", Y, C === nothing ? phy : C;
        species_id, rank = d, mode = unique ? :explicitunique : :barelowrank,
        residual_mode = :shared, X, algorithm, iterations)
    run_on = (data, s) -> fit_precision_multivariate(data, phy; rank = d,
        mode = unique ? :explicitunique : :barelowrank, residual_mode = :shared,
        species_id = species_id, X = X, start = s, g_tol = g_tol,
        iterations = iterations)
    run = s -> run_on(Y, s)
    fit = _phylo_latent_newton_polish(run(start), run, g_tol)
    fit = _phylo_latent_accept_rounding_floor(fit, g_tol)
    start === nothing && (fit = _phylo_latent_scale_rescue(fit, Y, run_on, g_tol))
    fit = _phylo_latent_apply_loading_boundary(fit)
    return _pmv_with_labels(fit, obs_labels, tip_names)
end

# Data-scale rescue. The model is equivariant to a common rescaling of `Y`
# (`Y -> c Y` maps every mean coefficient and loading to `c` times itself, adds
# `log(c)` to every log standard deviation and subtracts `length(Y) * log(c)`
# from the log-likelihood), but the default start is not: the loadings start at
# a fixed size whatever the units of `Y`. With `Y` on a scale of 1e4 the
# objective is flat in the loadings there, every finite-difference gradient
# entry is below the absolute `g_tol`, and the fit stopped after a handful of
# iterations with `converged = true` and the phylogenetic term near zero.
#
# When the within-trait standard deviation of `Y` is outside
# `_PHYLO_LATENT_SCALE_BAND`, also fit `Y / scale` from its own default start,
# map that optimum back to the units of `Y`, and refit from it so the unchanged
# fitter recomputes every diagnostic. The band only decides when this second fit
# is tried. The first fit is kept unless the second log-likelihood is higher by
# more than `_PHYLO_LATENT_SCALE_GAIN`, or the second converged at the same value
# and the first did not. Inside the band the fit above is returned untouched.
const _PHYLO_LATENT_SCALE_BAND = (0.1, 10.0)
const _PHYLO_LATENT_SCALE_GAIN = 1e-6

function _phylo_latent_prefer_rescued(fit, rescued)
    isfinite(rescued.loglik) || return false
    isfinite(fit.loglik) || return true
    gain = rescued.loglik - fit.loglik
    return gain > _PHYLO_LATENT_SCALE_GAIN ||
        (gain >= -_PHYLO_LATENT_SCALE_GAIN && rescued.converged && !fit.converged)
end

function _phylo_latent_data_scale(Y::AbstractMatrix{<:Real})
    size(Y, 2) >= 2 || return NaN
    return sqrt(sum(var(Float64.(Y); dims = 2)) / size(Y, 1))
end

function _phylo_latent_scale_rescue(fit::PrecisionMultivariateFit, Y::AbstractMatrix{<:Real},
        run_on, g_tol::Real)
    scale = _phylo_latent_data_scale(Y)
    (isfinite(scale) && scale > 0) || return fit
    _PHYLO_LATENT_SCALE_BAND[1] <= scale <= _PHYLO_LATENT_SCALE_BAND[2] && return fit
    labels = fit.parameter_labels
    is_log = [startswith(l, "log_sd") for l in labels]
    is_linear = [startswith(l, "beta") || startswith(l, "phylo.loading") for l in labels]
    all(is_log .| is_linear) || return fit
    search_iterations = 0
    rescued = try
        Ys = Float64.(Y) ./ scale
        run_std = s -> run_on(Ys, s)
        search = run_std(nothing)
        search_iterations = search.iterations
        standardised = _phylo_latent_newton_polish(search, run_std, g_tol)
        isfinite(standardised.loglik) || return fit
        theta = copy(standardised.parameters)
        theta[is_log] .+= log(scale)
        theta[is_linear] .*= scale
        run = s -> run_on(Y, s)
        _phylo_latent_accept_rounding_floor(
            _phylo_latent_newton_polish(run(theta), run, g_tol), g_tol)
    catch err
        err isa InterruptException && rethrow()
        return fit
    end
    _phylo_latent_prefer_rescued(fit, rescued) || return fit
    # The refit starts at the optimum, so its own count (often 0) says nothing
    # about the search that found it.
    return PrecisionMultivariateFit(rescued.beta, rescued.loading,
        rescued.phylo_unique_variance, rescued.residual_variance, rescued.mode,
        rescued.rank, rescued.phy, rescued.species_id, rescued.parameters,
        rescued.loglik, rescued.converged, rescued.gradient_norm,
        rescued.hessian_min_eigenvalue, rescued.hessian_positive_definite,
        rescued.hessian_condition_number, search_iterations + rescued.iterations,
        rescued.stopping_reason, rescued.response, rescued.mean_design,
        rescued.response_shape, rescued.coefficient_names, rescued.residual_mode,
        rescued.parameter_labels)
end

const _PHYLO_LATENT_POLISH_STEPS = 3

# L-BFGS with a backtracking line search can stall a hair short of the optimum
# with the finite-difference gradient just above `g_tol`, and where it stalls
# depends on the platform's BLAS (PR #547: the 50-species tree fit stopped at
# max |gradient| 1.7e-5 on Linux OpenBLAS, converged on macOS). From such a
# stall, take at most three Newton steps on the finite-difference Hessian,
# accepting a step only when it is a descent step with a positive-definite
# Hessian, then refit from the polished point so the unchanged fitter
# recomputes every diagnostic and applies the unchanged `g_tol` gate. The
# convergence criterion is not relaxed; a fit that is genuinely away from a
# stationary point stays `converged = false`.
#
# At such a stall the step can be worth less than the objective can resolve:
# on the 50-species tree fit (Julia 1.13, AVX-512 OpenBLAS kernel, one BLAS
# thread) the Newton decrement is 1.5e-13 while the computed objective at the
# Newton point is 4.0e-13 (28 rounding units) HIGHER, although the largest
# gradient entry falls from 1.15e-5 to 1.7e-7. Comparing the two objective
# values there ranks rounding noise, and the step was refused. So a candidate
# whose objective is higher by no more than the rounding band
# `_PHYLO_LATENT_FLOOR_ULPS * eps() * max(1, |nll|)` is accepted when it
# strictly lowers the largest finite-difference gradient entry. A rise above
# the band is refused as before, and so is a step inside the band that does
# not lower the gradient.
_phylo_latent_rounding_band(value::Real) =
    _PHYLO_LATENT_FLOOR_ULPS * eps(Float64) * max(1.0, abs(value))

# The Newton steps of the polish on a plain objective. Returns the polished
# point and whether any step was accepted.
function _phylo_latent_polish_steps(objective, theta0::AbstractVector, g_tol::Real)
    theta = copy(theta0)
    value = objective(theta)
    gradient = similar(theta)
    _pmv_fd_gradient!(gradient, objective, theta)
    moved = false
    for _ in 1:_PHYLO_LATENT_POLISH_STEPS
        (all(isfinite, gradient) && maximum(abs, gradient) > g_tol) || break
        H = _fd_hessian(objective, theta)
        all(isfinite, H) || break
        F = cholesky(Symmetric(H); check = false)
        issuccess(F) || break
        candidate = theta .- (F \ gradient)
        candidate_value = objective(candidate)
        _pmv_valid_objective(candidate_value) || break
        if candidate_value <= value
            theta, value, moved = candidate, candidate_value, true
            _pmv_fd_gradient!(gradient, objective, theta)
        else
            candidate_value - value <= _phylo_latent_rounding_band(value) || break
            candidate_gradient = similar(theta)
            _pmv_fd_gradient!(candidate_gradient, objective, candidate)
            (all(isfinite, candidate_gradient) &&
                maximum(abs, candidate_gradient) < maximum(abs, gradient)) || break
            theta, value, gradient, moved = candidate, candidate_value, candidate_gradient, true
        end
    end
    return theta, moved
end

function _phylo_latent_newton_polish(fit::PrecisionMultivariateFit, run, g_tol::Real)
    (fit.converged || fit.stopping_reason !== :gradient_not_converged ||
        !isfinite(fit.loglik)) && return fit
    objective = theta -> _precision_multivariate_nll(fit.response, fit.phy, theta;
        rank = fit.rank, mode = fit.mode, residual_mode = fit.residual_mode,
        species_id = fit.species_id, mean_design = fit.mean_design)
    theta, moved = _phylo_latent_polish_steps(objective, fit.parameters, g_tol)
    moved || return fit
    polished = run(theta)
    isfinite(polished.loglik) || return fit
    polished.loglik >= fit.loglik && return polished
    # Lower only inside the rounding band: keep the refit when it converged
    # with a smaller gradient, since the two log-likelihoods cannot be ranked.
    return polished.converged && polished.gradient_norm < fit.gradient_norm &&
        fit.loglik - polished.loglik <= _phylo_latent_rounding_band(fit.loglik) ? polished : fit
end

# Rounding-floor acceptance (#822). On some fits (DEP, d = 4, 120 tips; the
# folded-unique fit on Linux) the objective is flat to rounding: the Newton
# decrement g' H^-1 g / 2 is about 1e-12 to 1e-11, no descent step is
# resolvable, yet the finite-difference gradient on a poorly scaled coordinate
# sits above `g_tol` (about 4e-5 against 1e-5), so the unchanged gate reports
# `converged = false` on a correct optimum, and which side of the line a fit
# lands on depends on the platform's BLAS. The criterion, all three required:
#   1. the finite-difference Hessian at the returned parameters is positive
#      definite (a saddle or ridge never qualifies);
#   2. the Newton decrement is at most `_PHYLO_LATENT_FLOOR_ULPS * eps() *
#      max(1, |nll|)`, i.e. the objective reduction any step could still buy is
#      within a stated multiple of the objective's own rounding unit;
#   3. max |gradient| is at most `_PHYLO_LATENT_FLOOR_GRAD_FACTOR * max(g_tol,
#      1e-5)` (a tighter `g_tol` cannot be resolved by the FD stencil), so a
#      tiny decrement from a huge curvature cannot hide a gradient that is far
#      from zero.
# A fit that meets them is eligible for `stopping_reason = :rounding_floor`,
# but `converged` is set true only when the stored `gradient_norm` is already
# `<= g_tol`. A fit with `gradient_norm > g_tol` is returned untouched.
const _PHYLO_LATENT_FLOOR_ULPS = 1000.0
const _PHYLO_LATENT_FLOOR_GRAD_FACTOR = 100.0

# Returns (accepted, decrement, gradient_max) at `fit.parameters`.
function _phylo_latent_floor_check(fit::PrecisionMultivariateFit, g_tol::Real)
    objective = theta -> _precision_multivariate_nll(fit.response, fit.phy, theta;
        rank = fit.rank, mode = fit.mode, residual_mode = fit.residual_mode,
        species_id = fit.species_id, mean_design = fit.mean_design)
    theta = fit.parameters
    value = objective(theta)
    _pmv_valid_objective(value) || return (false, Inf, Inf)
    gradient = similar(theta)
    _pmv_fd_gradient!(gradient, objective, theta)
    all(isfinite, gradient) || return (false, Inf, Inf)
    gmax = maximum(abs, gradient)
    H = try
        _fd_hessian(objective, theta)
    catch err
        err isa InterruptException && rethrow()
        return (false, Inf, gmax)
    end
    all(isfinite, H) || return (false, Inf, gmax)
    F = cholesky(Symmetric(H); check = false)
    issuccess(F) || return (false, Inf, gmax)
    decrement = dot(gradient, F \ gradient) / 2
    accepted = isfinite(decrement) &&
        decrement <= _PHYLO_LATENT_FLOOR_ULPS * eps(Float64) * max(1.0, abs(value)) &&
        gmax <= _PHYLO_LATENT_FLOOR_GRAD_FACTOR * max(g_tol, 1e-5)
    return (accepted, decrement, gmax)
end

function _phylo_latent_accept_rounding_floor(fit::PrecisionMultivariateFit, g_tol::Real)
    (fit.converged || fit.stopping_reason !== :gradient_not_converged ||
        !isfinite(fit.loglik)) && return fit
    accepted, _, _ = _phylo_latent_floor_check(fit, g_tol)
    accepted || return fit
    # Never report converged = true when the stored FD max is still above g_tol.
    fit.gradient_norm > g_tol && return fit
    return PrecisionMultivariateFit(fit.beta, fit.loading, fit.phylo_unique_variance,
        fit.residual_variance, fit.mode, fit.rank, fit.phy, fit.species_id,
        fit.parameters, fit.loglik, true, fit.gradient_norm, fit.hessian_min_eigenvalue,
        fit.hessian_positive_definite, fit.hessian_condition_number, fit.iterations,
        :rounding_floor, fit.response, fit.mean_design, fit.response_shape,
        fit.coefficient_names, fit.residual_mode, fit.parameter_labels)
end

# Phylogenetic loadings that ended at zero (#1645). The numbers are kept; the status goes in
# `stopping_reason`. A fit that was already not converged is left alone.
function _phylo_latent_apply_loading_boundary(fit::PrecisionMultivariateFit)
    fit.converged || return fit
    residual_sd = sqrt(mean(fit.residual_variance))
    norm(fit.loading) < _GAUSSIAN_PHY_ZERO_TOL * residual_sd || return fit
    @warn string("fit_phylo_latent_gllvm: the phylogenetic loadings ended at zero, so this is ",
        "the model without them. The estimates are kept and the fit is reported as not ",
        "converged (stopping_reason = :boundary).")
    return PrecisionMultivariateFit(fit.beta, fit.loading, fit.phylo_unique_variance,
        fit.residual_variance, fit.mode, fit.rank, fit.phy, fit.species_id,
        fit.parameters, fit.loglik, false, fit.gradient_norm, fit.hessian_min_eigenvalue,
        fit.hessian_positive_definite, fit.hessian_condition_number, fit.iterations,
        :boundary, fit.response, fit.mean_design, fit.response_shape,
        fit.coefficient_names, fit.residual_mode, fit.parameter_labels)
end
