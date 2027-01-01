# REML for the Gaussian models written as a list of named random terms with one residual SD
# (issue #2172): explicit groupings, a random SD per trait and covariate, response-column
# coefficients, and sources with a known relatedness matrix. One builder, one result type. The search is `_reml_ai` (gaussian_reml_engine.jl).
#
# Rows of the engine are the observed cells of Y. A random term k has a group for every cell and
# a weight vector w for every cell, and adds wᵀ b with b ~ N(0, Σ_k), independent between groups
# or with covariance C_k[g, h] Σ_k between groups g and h:
#
#   model              term k                    group              w (cell: trait t, column i)
#   :grouped           one GroupingTerm          label of column i  unit vector of trait t
#   :per_trait_slope   one column k of Z         group of column i  Z[i, k] in place t, else 0
#   :column_coef       the coefficient basis     trait t            basis row of column i
#   :sources           one SourceCovariance      node of column i   unit vector of trait t
#   :phylo             a tree, and groupings     species of col. i  unit vector of trait t
#
# :phylo has one residual SD per trait, or one for all; its builder is gaussian_reml_phylo.jl.

"""
    GaussianREMLTermsFit

EXPERIMENTAL. REML fit of a Gaussian model with named random terms, from
`reml = true` in [`fit_gllvm`](@ref) and [`gllvm`](@ref) with Gaussian `grouping` terms,
[`fit_per_trait_random_slope_gaussian`](@ref), [`fit_gaussian_column_coef`](@ref) or
[`fit_gaussian_sources`](@ref) and the functions that call it, or from a model with a tree, pedigree
or precision between the columns of `Y` ([`fit_phylo_latent_gllvm`](@ref), `phylo =`,
[`fit_phylo_gaussian`](@ref), [`fit_branch_re`](@ref)), a spatial field
([`fit_spde_gaussian`](@ref), [`spatial_indep`](@ref), [`spatial_latent`](@ref) and the rest) or a
time series ([`fit_temporal_gllvm`](@ref)). `model`
is `:grouped`, `:per_trait_slope`, `:column_coef`, `:sources`, `:phylo`, `:spatial` or `:temporal`.

A `:spatial` or `:temporal` fit also estimates the one number of the relatedness, in `relation`
(empty for the other models). Spatial: `(parameter = :kappa, value, se, tau, se_tau, alpha)`.
`Σ` of the term `:spatial` is for the field with `τ = 1` (gllvmTMB's convention: `Λ` carries the
scale), so only `Λ / τ` is identified. With a variance per trait, `tau[t] = 1 / sqrt(Σ[t, t])`;
with loadings `tau` is 1 and `se_tau` is `NaN`. For `alpha = 2` the marginal variance of the field,
away from the mesh boundary, is `Σ / (4π κ²)`. Temporal: `(parameter, value, se)`, where
`parameter` is `:phi`, the AR1 correlation `tanh(θ)` (maximum likelihood uses
`(1 - 1e-6) tanh(θ)`), or `:ou_rate`. `value` is `NaN` where every term that uses it is zero, and
`se` is `NaN` there and where `value` is at an end of the search, named in `boundary` as `range`,
`AR1` or `OU rate`.

It is a type of its own, so that functions which recompute the maximum likelihood (intervals,
profiles, standard errors) stop with an error and do not mix the two.

Term `k` is `term_names[k]`: `:unit`, `:cluster` and so on for groupings, the name of a column of
`Z` for the slopes, `:column_coef` for the column coefficients, the name of the source for
sources, `:phylo` for the tree term (`level = :phy` also reads it). Its covariance is
`Σ[k] = Λ[k] Λ[k]ᵀ + diag(ψ²[k])`, with rows named by `row_names[k]`: traits, or for
`:column_coef` the coefficients. `Λ[k]` has columns only for a term with loadings, and `ψ²[k]`
is empty for a term without variances per row. For an unstructured covariance both are empty.
[`extract_Sigma`](@ref) reads these by name. `se_Σ[k]` has the standard errors of the entries of
`Σ[k]`, from the observed information of the restricted likelihood; `NaN` where an entry is zero.
`sigma_eps` is the residual SD, held at a given value if `sigma_fixed`. A `:phylo` fit with
`residual_mode = :trait` has one residual SD per trait in `sigma_eps_trait`, and `sigma_eps` is
`NaN`; otherwise `sigma_eps_trait` is empty. `species_terms` names the groupings of a `:phylo`
fit that group the columns as the species do (`:residual` for the one-trait tree fitters).
[`slope_sd_ci`](@ref) gives intervals for the SDs of the slopes, and [`column_coef`](@ref) the
table of fixed effects of a `:column_coef` fit.

Means: `β`, `coefnames` and `vcov_β` (generalised least squares at the estimated variances; it
does not allow for their uncertainty, except that for `:spatial` and `:temporal` it does allow
for that of the range, `phi` or rate, not of the other variances). [`coef`](@ref), [`vcov`](@ref), [`stderror`](@ref) and
[`confint`](@ref) read these.

`reml_loglik` is the maximised restricted log-likelihood, constants included. It can be compared
only between fits with the same mean model and the same observed cells, and so can
[`aic`](@ref) and [`bic`](@ref), which warn. `nobs` counts the observed cells.

`status` is `:interior`, `:boundary` (a maximum with the variances named in `boundary` at zero),
`:flat` (`:spatial` and `:temporal` only: the data do not determine the range or correlation, or,
with `"sign of AR1"` in `boundary`, not its sign),
`:no_maximum` or `:failed`. `converged` is `true` only for `:interior`. At a `:boundary` the
estimates are usable, and the standard errors hold the named variances at zero.

The likelihood can have several maxima. Where this was found to matter, the fit is run from several
starts, some only for a few steps, and the best answer is kept: groupings with `unique = true` or
with two or more latent terms, slopes on two or more columns of `Z`, `||` column coefficients, all
sources and all `:phylo` fits. The other models have one start, and one more when a variance is at
zero. None of this guarantees the highest maximum. With very few columns per trait for the number of
loadings, the restricted likelihood can have no highest value (it keeps rising as residual SDs go to
zero); the starts do not always find this, and the fit can then report `:boundary` at a maximum that
is only local.

`algorithm` is the search that gave the result (`:ai_reml` or `:lbfgs`), and `fallback_used` says
that L-BFGS had to finish an AI-REML search. `iterations` counts the steps from every start. The
argument `iterations` of the fitters limits each start, and an AI-REML start stops after 100
steps at most.
"""
struct GaussianREMLTermsFit <: _GaussianREMLVarianceFit
    model::Symbol
    β::Vector{Float64}
    coefnames::Vector{String}
    vcov_β::Matrix{Float64}
    term_names::Vector{Symbol}
    row_names::Vector{Vector{String}}
    Λ::Vector{Matrix{Float64}}
    ψ²::Vector{Vector{Float64}}
    Σ::Vector{Matrix{Float64}}
    se_Σ::Vector{Matrix{Float64}}
    n_levels::Vector{Int}
    sigma_eps::Float64
    sigma_fixed::Bool
    reml_loglik::Float64
    status::Symbol
    converged::Bool
    boundary::Vector{String}
    algorithm::Symbol
    fallback_used::Bool
    iterations::Int
    npar::Int
    nobs::Int
    sigma_eps_trait::Vector{Float64}
    species_terms::Vector{Symbol}
    relation::NamedTuple
end

# One random term of the model. `level` and the columns of `W` run over all p·n cells of Y.
# `K` is the number of loadings, `diag` is `:none`, `:diag` or `:common`. A term with both is two
# terms in the engine. `unstructured`: the loadings (`K = size(W, 1)`) only parameterise Σ. `C` is
# the covariance between levels (`nothing`: independent), `n_levels` a count that replaces the
# number of levels with data where the levels are not the groups the user gave. `factor`, a sparse
# F with C = F Fᵀ, takes the place of C for a tree or pedigree.
struct _REMLNamedTerm
    name::Symbol
    rows::Vector{String}
    level::Vector{Int}
    W::Matrix{Float64}
    K::Int
    diag::Symbol
    unstructured::Bool
    C::Union{Nothing, Matrix{Float64}}
    n_levels::Union{Nothing, Int}
    factor::Union{Nothing, SparseMatrixCSC{Float64, Int}}
end
_REMLNamedTerm(name, rows, level, W, K, diag, unstructured, C = nothing, n_levels = nothing) =
    _REMLNamedTerm(name, rows, level, W, K, diag, unstructured, C, n_levels, nothing)

# With complete data and one relatedness matrix, a term with a dense C couples every column of Y and
# a fit with many traits takes minutes. Let S_k be the n×n covariance between the columns in term
# k. If one orthogonal U makes every UᵀS_kU diagonal, the columns of Y U are independent with
# variances from those diagonals: the same model (|det U| = 1 and XᵀX is unchanged, so the
# restricted likelihood is the same number) with independent levels. Returns `M` itself where
# that does not hold: missing cells, weights that change between columns, no C, or relatedness
# matrices without common eigenvectors.
#
# A model with a factor term is returned as it is. With `factors = true` a factor counts as
# C = F Fᵀ, so that one rule picks between rotating a dense C and keeping the sparse factor.
function _reml_rotate(M::_REMLModel, p::Int, n::Int; factors::Bool = false)
    N = length(M.y)
    related(t) = t.C !== nothing || t.factor !== nothing
    factors || all(t -> t.factor === nothing, M.terms) || return M
    N == p * n && any(related, M.terms) || return M
    # With many columns per level the eigenvectors cost more than they save.
    n <= 4 * p * sum(length(unique(t.level)) for t in M.terms if related(t)) || return M
    # The eigenvectors cost n³, a sparse factor grows about linearly in n: past this it wins.
    nf = count(t -> t.factor !== nothing, M.terms)
    nf == 0 || n <= 300 * p * nf || return M
    first_(i) = (i - 1) % p + 1
    all(i -> M.known[i] == M.known[first_(i)] && M.resid[i] == M.resid[first_(i)], 1:N) &&
        all(t -> all(i -> view(t.W, :, i) == view(t.W, :, first_(i)) &&
            t.level[i] == t.level[i - first_(i) + 1], 1:N), M.terms) || return M
    S = map(M.terms) do t
        g = t.level[1:p:N]
        t.factor === nothing || return (F = t.factor[g, :]; Matrix(Symmetric(Matrix(F * F'))))
        t.C === nothing ? Float64.(g .== g') : t.C[g, g]
    end
    # One set of columns that no S_k ties to the others at a time, such as a time series.
    sets = _reml_blocks(sum(abs.(A) for A in S))
    Us = map(sets) do b
        _reml_eigenvectors(sum(sqrt(k) .* A[b, b] ./ max(tr(A), floatmin()) for (k, A) in enumerate(S)))
    end
    any(isnothing, Us) && return M
    column = [(i - 1) ÷ p + 1 for i in 1:N]
    terms = _REMLTerm[]
    for (t, A) in zip(M.terms, S)
        v, off = zeros(n), 0.0
        for (b, U) in zip(sets, Us)
            R = U' * A[b, b] * U
            v[b] = diag(R)
            off += sum(abs2, R - Diagonal(v[b]))
        end
        sqrt(off) <= 1e-12 * norm(A) || return M
        v[v .<= n * eps() * maximum(v)] .= 0
        push!(terms, _REMLTerm(t.name, column, t.W .* sqrt.(v[column])'; K = t.K, shape = t.shape))
    end
    function turn(x)
        x = copy(reshape(x, p, n))
        for (b, U) in zip(sets, Us)
            x[:, b] = x[:, b] * U
        end
        return vec(x)
    end
    X = reduce(hcat, [turn(x) for x in eachcol(M.X)]; init = zeros(N, 0))
    return _REMLModel(turn(M.y), X, terms; resid = M.resid, known = M.known)
end

# LAPACK's default method for a symmetric matrix can stop with an error when entries are near the
# smallest number (correlations between distant occasions). The QR iteration does not use the same
# steps. `nothing` if both fail.
function _reml_eigenvectors(A::Matrix{Float64})
    for method in (A -> eigen(Symmetric(A)).vectors, A -> LAPACK.syev!('V', 'U', copy(A))[2])
        try
            return method(A)
        catch e
            e isa LinearAlgebra.LAPACKException || rethrow()
        end
    end
    return nothing
end

# `design` is (D, A, names) as in `_reml_trait_design`.
function _reml_terms_fit(caller::AbstractString, model::Symbol, Y::Matrix{Float64},
        seen::BitMatrix, design, terms::Vector{_REMLNamedTerm}; spread::Integer,
        algorithm::Symbol, iterations::Integer, fixed_sd::Union{Nothing, Float64} = nothing,
        per_trait::Bool = false, species_terms::Vector{Symbol} = Symbol[])
    iterations >= 1 || throw(ArgumentError("$caller: iterations must be at least 1."))
    D, A, names = design
    size(D, 2) > 0 || throw(ArgumentError(
        "$caller: with no mean coefficients REML is the same as maximum likelihood; use reml = false."))
    allunique(t.name for t in terms) || throw(ArgumentError(
        "$caller: the random terms need different names with reml = true."))
    cells = findall(vec(seen))
    n_levels = [something(t.n_levels, length(unique(view(t.level, cells)))) for t in terms]
    for (t, L) in zip(terms, n_levels)
        L >= 2 || throw(ArgumentError(
            "$caller: the number of groups with observed cells in the term $(t.name) is $L. REML needs at least 2."))
    end
    engine = _REMLTerm[]
    parts = map(terms) do t                                # the engine terms of each named term
        level, W = t.level[cells], t.W[:, cells]
        both = t.K > 0 && t.diag !== :none
        first_ = length(engine) + 1
        t.K > 0 && push!(engine, _REMLTerm(both ? "$(t.name): loadings" : "$(t.name)", level, W;
            C = t.C, factor = t.factor, K = t.K))
        t.diag === :none || push!(engine, _REMLTerm(both ? "$(t.name): per row" : "$(t.name)", level, W;
            C = t.C, factor = t.factor, shape = t.diag))
        first_:length(engine)
    end
    N = length(cells)
    p = size(Y, 1)
    resid = per_trait ? [(c - 1) % p + 1 for c in cells] : ones(Int, N)
    M = fixed_sd === nothing ? _REMLModel(vec(Y)[cells], D[cells, :], engine; resid) :
        _REMLModel(vec(Y)[cells], D[cells, :], engine; resid = zeros(Int, N), known = fill(fixed_sd^2, N))
    # The check is made before the rotation, which would blur a covariate far from zero.
    _reml_check(M)
    # With one trait the rotation saves nothing, and the sparse factor handles many species.
    M = _reml_rotate(M, size(Y)...; factors = p > 1)
    a = _reml_ai(M; algorithm, iterations, max_steps = min(iterations, 100), spread)
    st = _reml_state(a.theta, M)
    β = st === nothing ? fill(NaN, size(D, 2)) : A * st.β
    r = _reml_ranges(engine)
    Λ, ψ², Σ, se_Σ = Matrix{Float64}[], Vector{Float64}[], Matrix{Float64}[], Matrix{Float64}[]
    boundary = String[]
    for (t, ks) in zip(terms, parts)
        m = size(t.W, 1)
        L = t.K > 0 ? unpack_lambda(a.theta[r[first(ks)]], m, t.K) : zeros(m, 0)
        L = L .* [L[c, c] < 0 ? -1.0 : 1.0 for c in 1:t.K]'              # a positive diagonal
        v = t.diag === :none ? Float64[] : t.diag === :common ?
            fill(only(a.theta[r[last(ks)]])^2, m) : a.theta[r[last(ks)]] .^ 2
        full = L * L' + Diagonal(isempty(v) ? zeros(m) : v)
        push!(Σ, Matrix(Symmetric(full)))
        push!(se_Σ, a.converged ? _reml_total_se(a, M, ks, zeros(Int, m)) : fill(NaN, m, m))
        push!(ψ², v)
        push!(Λ, t.unstructured ? zeros(m, 0) : L)
        a.status === :edge && append!(boundary, _reml_term_boundary(t, L, v))
    end
    if a.status === :edge && fixed_sd === nothing
        o = length(a.theta) - M.nresid
        for g in 1:M.nresid
            o + g in a.inner.v.free || push!(boundary, per_trait ? "σ_eps at trait$g" : "σ_eps")
        end
    end
    V = a.converged ? A * _reml_se(a, M).cov_β * A' : fill(NaN, length(β), length(β))
    status = a.status === :edge ? :boundary : a.status
    _reml_report(caller, status, boundary)
    return GaussianREMLTermsFit(model, β, String.(names), Matrix(Symmetric((V .+ V') ./ 2)),
        [t.name for t in terms], [t.rows for t in terms], Λ, ψ², Σ, se_Σ, n_levels,
        something(fixed_sd, per_trait || M.nresid == 0 ? NaN : exp(a.theta[end])), fixed_sd !== nothing,
        -a.value, status, status === :interior, boundary, a.algorithm,
        a.fallback_used, a.iterations, length(β) + _reml_npar(M), length(cells),
        per_trait ? exp.(a.theta[(end - p + 1):end]) : Float64[], species_terms, (;))
end

# The variances of one term that are at zero, by name.
function _reml_term_boundary(t::_REMLNamedTerm, L::Matrix{Float64}, v::Vector{Float64})
    out = String[]
    what = t.unstructured ? "Σ" : "Λ"
    if t.K > 0
        lost = _reml_rank_lost(L)
        lost > 0 && push!(out, "$what[$(t.name)] (rank $(t.K - lost) of $(t.K))")
        (lost == 0 || what == "Σ") && for i in findall(iszero, eachrow(L))
            push!(out, "$what[$(t.name)] at $(t.rows[i])")
        end
    end
    t.diag === :common && only(unique(v)) == 0 && return push!(out, "ψ²[$(t.name)]")
    append!(out, "ψ²[$(t.name)] at $(t.rows[i])" for i in findall(==(0), v))
    return out
end

# ---------------------------------------------------------------------------
# The fitters' `reml = true` branches
# ---------------------------------------------------------------------------

# `fit_gllvm(Y; grouping, reml = true)` for a Gaussian Y; Y may have missing cells. Extra
# starts are used where the likelihood can have several maxima: two or more terms with loadings,
# or loadings with a variance per trait in one term.
function _fit_grouped_reml(caller::AbstractString, Y::AbstractMatrix; terms, unit = nothing,
        unit_obs = nothing, cluster = nothing, cluster2 = nothing, X = nothing,
        coefficient_names = nothing, mask = nothing, algorithm::Symbol,
        iterations::Union{Nothing, Integer} = nothing)
    p, n = size(Y)
    p > 0 && n >= 2 || throw(ArgumentError(
        "$caller: grouped fitting needs at least one trait and two observations"))
    all(t -> t isa GroupingTerm, terms) || throw(ArgumentError(
        "$caller: grouping must contain GroupingTerm objects"))
    termvec = GroupingTerm[terms...]
    labels = _grouped_labels(n, termvec; unit, unit_obs, cluster, cluster2)
    Yf, seen = _reml_response(caller, Y, mask)
    D = X === nothing ? _trait_mean_design(p, n) : _source_mean_design(X, p, n)
    q = size(D, 2)
    names = _source_coefficient_names(coefficient_names, q; default_trait_names = X === nothing)
    W = repeat(Matrix(1.0I, p, p), 1, n)
    traits = ["trait$t" for t in 1:p]
    named = map(termvec, labels) do t, values
        t.rank <= p || throw(ArgumentError(
            "$caller: the $(t.name) term has rank $(t.rank), more than the $p traits."))
        codes, _ = _code_grouping(values)
        _REMLNamedTerm(t.name, traits, repeat(codes; inner = p), W,
            t.mode === :dep ? p : t.rank,
            t.mode === :indep || t.unique ? (t.common ? :common : :diag) : :none,
            t.mode === :dep)
    end
    loadings = count(t -> t.mode === :latent, termvec)
    several = loadings > 1 || any(t -> t.unique, termvec)
    return _reml_terms_fit(caller, :grouped, Yf, seen, (D, Matrix(1.0I, q, q), String.(names)),
        named; spread = several ? _REML_MODEL_SPREAD : 0, algorithm,
        iterations = something(iterations, 500))
end

# In small data sets the SDs of the slopes and the residual SD can trade places, so this model
# gets more starts than the others.
const _REML_SLOPE_SPREAD = 10

function _fit_per_trait_slope_reml(Y::AbstractMatrix, grouping::AbstractVector,
        Z::AbstractMatrix; X, terms, trait_names, algorithm::Symbol, iterations::Integer)
    caller = "fit_per_trait_random_slope_gaussian"
    p, n = size(Y)
    length(grouping) == n || throw(ArgumentError(
        "$caller: length(grouping) = $(length(grouping)) must equal size(Y, 2) = $n"))
    q = size(Z, 2)
    size(Z, 1) == n && q >= 1 || throw(ArgumentError(
        "$caller: Z must have $n rows and at least one column; got $(size(Z))"))
    any(ismissing, Z) && throw(ArgumentError("$caller: Z must not contain missing values."))
    Zf = Matrix{Float64}(Z)
    _per_trait_rs_check_finite(caller, "Z", Zf)
    Yf, seen = _reml_response(caller, Y)
    Xf = X === nothing ? nothing : _reml_covariates(caller, X, n)
    Xf === nothing || _check_intercept_design_rank(caller, Xf)
    names = _per_trait_rs_term_names(Zf, terms)
    traits = _per_trait_rs_trait_names(p, trait_names)
    codes, _ = _code_grouping(grouping)
    level = repeat(codes; inner = p)
    named = map(1:q) do k
        W = zeros(p, p * n)
        for i in 1:n, t in 1:p
            W[t, (i - 1) * p + t] = Zf[i, k]
        end
        _REMLNamedTerm(Symbol(names[k]), traits, level, W, 0, :diag, false)
    end
    return _reml_terms_fit(caller, :per_trait_slope, Yf, seen, _reml_trait_design(p, n, Xf),
        named; spread = q > 1 ? _REML_SLOPE_SPREAD : 0, algorithm, iterations)
end

# `Z` is the n × q basis in the units given, `fixed` the n × k shared design.
function _fit_column_coef_reml(Y::AbstractMatrix, Z::Matrix{Float64}, fixed::Matrix{Float64},
        term, fixed_names::Vector{String}; algorithm::Symbol, iterations::Integer)
    caller = "fit_gaussian_column_coef"
    p, n = size(Y)
    # Every coefficient is shared by the traits, so a trait without data does no harm.
    Yf, seen = _reml_response(caller, Y; every_trait = false)
    k, q = size(fixed, 2), size(Z, 2)
    named = _REMLNamedTerm(:column_coef, copy(term.basis), repeat(1:p, n),
        repeat(Matrix(Z'); inner = (1, p)), term.correlated ? q : 0,
        term.correlated ? :none : :diag, term.correlated)
    return _reml_terms_fit(caller, :column_coef, Yf, seen,
        (repeat(fixed; inner = (p, 1)), Matrix(1.0I, k, k), fixed_names), [named];
        spread = !term.correlated && q > 1 ? _REML_SLOPE_SPREAD : 0, algorithm, iterations)
end

# `fit_gaussian_sources(Y; sources, reml = true)`; Y may have missing cells.
function _fit_sources_reml(Y::AbstractMatrix; sources, X = nothing, coefficient_names = nothing,
        start = nothing, sigma_eps_fixed = nothing, g_tol::Real = 1e-6, iterations::Integer = 500,
        optimizer = nothing, psi_sd_priors = nothing, priors = nothing, trait_names = nothing,
        algorithm::Union{Nothing, Symbol} = nothing)
    caller = "fit_gaussian_sources"
    search = _reml_controls(caller, true, algorithm, (; start = (start, nothing),
        g_tol = (g_tol, 1e-6), optimizer = (optimizer, nothing),
        psi_sd_priors = (psi_sd_priors, nothing), priors = (priors, nothing)))
    p, n = size(Y)
    p > 0 && n >= 2 || throw(ArgumentError("source fitting needs at least one trait and two units"))
    Yf, seen = _reml_response(caller, Y)
    ss = _source_snapshots(sources, n)
    any(s -> s.name === :residual, ss) && throw(ArgumentError(
        "$caller: with reml = true a source cannot be named :residual."))
    traits = trait_names === nothing ? ["trait$t" for t in 1:p] : String.(collect(trait_names))
    length(traits) == p && allunique(traits) || throw(ArgumentError(
        "$caller: trait_names needs $p different names, one per row of Y."))
    D = X === nothing ? _trait_mean_design(p, n) : _source_mean_design(X, p, n)
    q = size(D, 2)
    names = _source_coefficient_names(coefficient_names, q; default_trait_names = X === nothing)
    fixed_sd = sigma_eps_fixed === nothing ? nothing : _source_fixed_sigma(sigma_eps_fixed)
    cells = findall(vec(seen))
    y = vec(Yf)[cells]
    e = q == 0 ? y : y .- D[cells, :] * (D[cells, :] \ y)
    spread_y = norm(e) / sqrt(length(e))
    if fixed_sd === nothing
        spread_y > 1e-12 * norm(y) / sqrt(length(y)) || throw(ArgumentError(
            "$caller: the means fit Y exactly, so there is no residual variance to estimate; " *
            "sigma_eps_fixed is required."))
    elseif fixed_sd < 1e-5 * spread_y
        throw(ArgumentError("$caller: sigma_eps_fixed = $fixed_sd is too small for reml = true, " *
            "less than 1e-5 of the residual spread of Y ($(round(spread_y; sigdigits = 3)))."))
    end
    W = repeat(Matrix(1.0I, p, p), 1, n)
    observed = vec(any(seen; dims = 1))
    named = map(ss) do s
        _source_nparams(s, p)                               # checks the rank
        P = s.projection
        one_node = all(r -> count(!iszero, r) == 1 && sum(r) == 1, eachrow(P))
        level = one_node ? [findfirst(!iszero, r) for r in eachrow(P)] : collect(1:n)
        S = one_node ? s.covariance : P * s.covariance * P'
        nodes = count(c -> any(!iszero, view(c, observed)), eachcol(P))
        _REMLNamedTerm(s.name, traits, repeat(level; inner = p), W,
            s.mode === :dep ? p : s.mode === :latent ? s.rank : 0,
            s.mode === :indep || s.unique ? (s.common ? :common : :diag) : :none,
            s.mode === :dep, Matrix(Symmetric(S)), nodes)
    end
    # Even one source with a variance per trait can have several maxima when the levels are few.
    spread = isempty(ss) ? 0 : _REML_SLOPE_SPREAD
    return _reml_terms_fit(caller, :sources, Yf, seen, (D, Matrix(1.0I, q, q), String.(names)),
        _REMLNamedTerm[named...]; spread, algorithm = search, iterations, fixed_sd)
end

# ---------------------------------------------------------------------------
# Reading a fit
# ---------------------------------------------------------------------------

function Base.show(io::IO, f::GaussianREMLTermsFit)
    print(io, "GaussianREMLTermsFit(:", f.model, ", terms=", join(f.term_names, ","),
        ", σ_eps=", isempty(f.sigma_eps_trait) ? round(f.sigma_eps; sigdigits = 4) :
            "[" * join(round.(f.sigma_eps_trait; sigdigits = 4), ", ") * "] by trait",
        f.sigma_fixed ? " (fixed)" : "",
        isempty(f.relation) ? "" : ", " * (f.relation.parameter === :kappa ? "κ" :
            String(f.relation.parameter)) * "=" * string(round(f.relation.value; sigdigits = 4)),
        ", reml_loglik=", round(f.reml_loglik; sigdigits = 7), _reml_show_status(f), ")")
end

Base.summary(f::GaussianREMLTermsFit) = sprint(show, f)

"""
    extract_Sigma(fit::GaussianREMLTermsFit; level, part = :total) -> NamedTuple

Covariance of the random term `level` of a REML fit, one of `fit.term_names`; `level = :residual`
gives the residual covariance of a `:grouped`, `:sources`, `:phylo`, `:spatial` or `:temporal` fit,
and `level = :phy`
the tree term of a `:phylo` fit. `part` is `:total`, `:shared` (`Λ Λᵀ`) or
`:unique` (the variances per trait). An unstructured covariance is all `:shared`.

A `:column_coef` fit has one term, the default `level`. As for maximum likelihood, its `part` is
`:total`, `:dep` (a `|` term) or `:indep` (a `||` term), and the result also has `basis`.
"""
function extract_Sigma(f::GaussianREMLTermsFit;
        level::Union{Nothing, Symbol} = f.model === :column_coef ? :column_coef : nothing,
        part::Symbol = :total)
    f.model === :column_coef && return _reml_column_coef_Sigma(f, level, part)
    part in (:total, :shared, :unique) || throw(ArgumentError(
        "part must be one of :total, :shared, :unique; got :$part"))
    has_residual = f.model in (:grouped, :sources, :phylo, :spatial, :temporal)
    residual = level === :residual && has_residual
    k = findfirst(==(f.model === :phylo && level === :phy ? :phylo : level), f.term_names)
    k === nothing && !residual && throw(ArgumentError(
        "level must be one of $(join(repr.(f.term_names), ", "))" *
        (has_residual ? " or :residual" : "") *
        (level === nothing ? "; none was given" : "; got :$level")))
    isempty(f.term_names) && throw(ArgumentError("this fit has no random terms; read fit.sigma_eps"))
    m = length(f.row_names[1])
    e² = residual && !isempty(f.sigma_eps_trait) ? f.sigma_eps_trait .^ 2 : fill(f.sigma_eps^2, m)
    Λ, ψ², Σ = residual ? (zeros(m, 0), e², Matrix(Diagonal(e²))) : (f.Λ[k], f.ψ²[k], f.Σ[k])
    part === :total && return (Sigma = copy(Σ), R = _to_correlation(Σ), level = level, part = part)
    unstructured = size(Λ, 2) == 0 && isempty(ψ²)
    return part === :shared ?
        (Sigma = unstructured ? copy(Σ) : Λ * Λ', level = level, part = part) :
        (s = isempty(ψ²) ? zeros(size(Σ, 1)) : copy(ψ²), level = level, part = part)
end

function _reml_column_coef_Sigma(f::GaussianREMLTermsFit, level, part::Symbol)
    level === :column_coef || throw(ArgumentError(
        "a :column_coef fit has the one level :column_coef; got $(repr(level))"))
    bar = isempty(f.ψ²[1]) ? :dep : :indep
    part in (:total, bar) || throw(ArgumentError(
        "part must be :total or the fitted bar (:$bar); got :$part"))
    return (Sigma = copy(f.Σ[1]), R = _to_correlation(f.Σ[1]), level = :column_coef, part = bar,
        basis = copy(f.row_names[1]))
end

# `Λ` is a vector here, so the functions for one loadings matrix must not read it.
_loadings(::GaussianREMLTermsFit) = throw(ArgumentError(
    "loadings functions and fit diagnostics do not support GaussianREMLTermsFit. Read fit.Λ, " *
    "fit.status and extract_Sigma(fit; level)."))

"""
    slope_sd_ci(fit::GaussianREMLTermsFit; level = 0.95, scale = :sd) -> Vector{NamedTuple}

Wald intervals on the log scale for the random SDs of a REML fit from
[`fit_per_trait_random_slope_gaussian`](@ref), with the rows and columns of the maximum
likelihood method. The standard errors come from the observed information of the restricted
likelihood. An SD at zero, or a fit whose estimates are not usable, has `NaN` bounds and
`method = :failed`.
"""
function slope_sd_ci(f::GaussianREMLTermsFit; level::Real = 0.95, scale::Symbol = :sd)
    f.model === :per_trait_slope || throw(ArgumentError(
        "slope_sd_ci needs a fit from fit_per_trait_random_slope_gaussian; got a :$(f.model) fit"))
    0 < level < 1 || throw(ArgumentError("slope_sd_ci: level must be in (0, 1); got $level"))
    scale in (:sd, :log) || throw(ArgumentError(
        "slope_sd_ci: scale must be :sd or :log; got :$scale"))
    z = quantile(Normal(), 0.5 + level / 2)
    out = NamedTuple[]
    for (t, trait) in enumerate(f.row_names[1]), k in eachindex(f.term_names)
        v = f.ψ²[k][t]
        θ, se = v > 0 ? (log(v) / 2, f.se_Σ[k][t, t] / (2v)) : (NaN, NaN)
        ok = isfinite(se) && f.status in (:interior, :boundary)
        back = scale === :log ? identity : exp
        push!(out, _per_trait_rs_ci_row(; trait, term = String(f.term_names[k]),
            estimate = scale === :log ? θ : sqrt(v), lower = ok ? back(θ - z * se) : NaN,
            upper = ok ? back(θ + z * se) : NaN, se_transformed = ok ? se : NaN,
            pd_hessian = ok, method = ok ? :transformed_wald : :failed))
    end
    return out
end

"""
    column_coef(fit::GaussianREMLTermsFit) -> ColumnCoefTable

Table of the shared fixed effects of a REML fit from [`fit_gaussian_column_coef`](@ref).
"""
function column_coef(f::GaussianREMLTermsFit)
    f.model === :column_coef || throw(ArgumentError(
        "column_coef needs a fit from fit_gaussian_column_coef; got a :$(f.model) fit"))
    return _column_coef_table(copy(f.coefnames), copy(f.β), StatsAPI.stderror(f))
end
