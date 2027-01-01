# `reml = true` for the Gaussian models with a tree, pedigree or sparse precision between the
# columns of Y (issue #2172). With s = s(i) the species of column i,
#
#   y[t, i] = mean + (Λ g[s])[t] + sqrt(u[t]) h[t, s] + groupings + e[t, i],   g, h ~ N(0, C)
#
# `phy` is a `PrecisionPhy` (C = the tip block of Q⁻¹, used through a sparse factor) or C itself.
# The terms go to `_reml_terms_fit`; the result is a `GaussianREMLTermsFit` with model `:phylo`.
#
# Callers: `fit_phylo_latent_gllvm`, `fit_gllvm(phylo = ...)`, `fit_precision_multivariate` and
# `fit_joint_phylo_grouped_gaussian`.
# `fit_phylo_gaussian` and `fit_branch_re` use `_fit_tree_reml` below.

# `fit_gllvm` and the added methods of `fit_precision_multivariate` and
# `fit_joint_phylo_grouped_gaussian` pass their keywords on: refuse, under the name the user
# called, one that maximum likelihood does not take.
function _phylo_reml_keywords(caller::AbstractString, kwargs)
    own = caller == "fit_gllvm" ? () : caller == "fit_precision_multivariate" ? (:mode,) :
        (:phylo_mode, :terms, :unit, :unit_obs, :cluster, :cluster2)
    both = (:rank, :residual_mode, :species_id, :mask, :X, :coefficient_names, :algorithm, :start,
        :g_tol, :iterations)
    for k in keys(kwargs)
        k in own || k in both || throw(ArgumentError("$caller has no keyword $k."))
    end
end

function _fit_phylo_reml(caller::AbstractString, Y::AbstractMatrix,
        phy::Union{PrecisionPhy, Matrix{Float64}};
        rank::Integer = 1, mode::Symbol = :barelowrank, phylo_mode::Symbol = mode,
        residual_mode::Symbol = :trait, terms = nothing, unit = nothing, unit_obs = nothing,
        cluster = nothing, cluster2 = nothing,
        species_id::AbstractVector{<:Integer} = collect(1:(phy isa PrecisionPhy ?
            phy.n_leaves : size(phy, 1))),
        mask = nothing, X = nothing, coefficient_names = nothing, algorithm = nothing,
        start = nothing, g_tol::Real = 1e-5, iterations::Integer = 400)
    search = _reml_controls(caller, true, algorithm,
        (; start = (start, nothing), g_tol = (g_tol, 1e-5)))
    _pmv_mode(phylo_mode)
    _pmv_residual_mode(residual_mode)
    phy isa PrecisionPhy && (phy = _validate_precision_fit_input(phy))
    n_tips = phy isa PrecisionPhy ? phy.n_leaves : size(phy, 1)
    p, n = size(Y)
    p > 0 && n >= 2 || throw(ArgumentError("$caller: fitting needs at least one trait and two observations"))
    1 <= rank <= p || throw(ArgumentError("$caller: rank must lie in 1:$p; got $rank"))
    length(species_id) == n && all(s -> 1 <= s <= n_tips, species_id) ||
        throw(ArgumentError("$caller: species_id must map every observation to a valid tip"))
    # As for maximum likelihood, the joint fitter needs groupings, each with a variance per trait.
    termvec = GroupingTerm[]
    if terms === nothing
        all(isnothing, (unit, unit_obs, cluster, cluster2)) || throw(ArgumentError(
            "$caller: group identifiers do not add random effects; supply explicit grouping terms"))
    else
        all(t -> t isa GroupingTerm, terms) || throw(ArgumentError(
            "$caller: terms must contain GroupingTerm objects"))
        termvec = GroupingTerm[terms...]
        isempty(termvec) && throw(ArgumentError(
            "$caller: at least one ordinary independent grouping term is required"))
        all(t -> t.mode === :indep && !t.common, termvec) || throw(ArgumentError(
            "$caller: joint ordinary terms must use mode=:indep and common=false"))
    end
    Yf, seen = _reml_response(caller, Y, mask)
    D = X === nothing ? _trait_mean_design(p, n) : _source_mean_design(X, p, n)
    q = size(D, 2)
    names = _source_coefficient_names(coefficient_names, q; default_trait_names = X === nothing)

    # The levels are the species that have a column; the other tips are integrated out.
    observed = sort!(unique(species_id))
    level = repeat([searchsortedfirst(observed, s) for s in species_id]; inner = p)
    C, factor = phy isa PrecisionPhy ?
        (nothing, _reml_precision_factor(phy.Q, phy.species_aug_id[observed])) :
        (phy[observed, observed], nothing)
    traits = ["trait$t" for t in 1:p]
    W = repeat(Matrix(1.0I, p, p), 1, n)
    named = [_REMLNamedTerm(:phylo, traits, level, W, Int(rank),
        phylo_mode === :explicitunique ? :diag : :none, false, C, nothing, factor)]
    species_terms = Symbol[]
    if !isempty(termvec)
        labels = _grouped_labels(n, termvec; unit, unit_obs, cluster, cluster2)
        for (t, values) in zip(termvec, labels)
            codes, groups = _code_grouping(values)
            push!(named, _REMLNamedTerm(t.name, traits, repeat(codes; inner = p), W, 0, :diag, false))
            # Same partition of the columns as the species (read by extract_phylo_signal).
            length(groups) == length(observed) == length(Set(zip(codes, species_id))) &&
                push!(species_terms, t.name)
        end
    end
    # Extra starts for every tree model: with one start the fit can end at a lower maximum.
    return _reml_terms_fit(caller, :phylo, Yf, seen, (D, Matrix(1.0I, q, q), String.(names)),
        named; spread = _REML_SLOPE_SPREAD, algorithm = search, iterations,
        per_trait = residual_mode === :trait, species_terms)
end

# One trait with one record per species: y = mean + g + e, g ~ N(0, σ² C), C the tip block of Q⁻¹.
function _fit_tree_reml(caller::AbstractString, Q::SparseMatrixCSC,
        tips::AbstractVector{<:Integer}, y::AbstractVector; algorithm::Symbol,
        iterations::Integer, fix_σ²_eps::Union{Nothing, Real} = nothing)
    any(ismissing, y) && throw(ArgumentError(
        "$caller: y contains missing values; this fitter takes complete finite responses"))
    yf = collect(Float64, y)
    p = length(tips)
    _branch_re_check_y(yf, p; caller)
    fixed_sd = nothing
    if fix_σ²_eps !== nothing
        isfinite(fix_σ²_eps) && fix_σ²_eps > 0 || throw(ArgumentError(
            "$caller: fix_σ²_eps must be finite and positive; got $fix_σ²_eps"))
        fixed_sd = Float64(sqrt(fix_σ²_eps))
        spread_y = std(yf; corrected = false)
        fixed_sd >= 1e-5 * spread_y || throw(ArgumentError(
            "$caller: fix_σ²_eps = $fix_σ²_eps is too small for reml = true, a standard deviation " *
            "less than 1e-5 of that of y ($(round(spread_y; sigdigits = 3)))."))
    end
    term = _REMLNamedTerm(:phylo, ["trait1"], collect(1:p), ones(1, p), 0, :common, false,
        nothing, nothing, _reml_precision_factor(Q, tips))
    # `:residual` marks that the residual splits the data as the species do, so that the
    # phylogenetic signal is not read as 1.
    return _reml_terms_fit(caller, :phylo, reshape(yf, 1, p), trues(1, p),
        (ones(p, 1), ones(1, 1), ["(Intercept)"]), [term]; spread = _REML_SLOPE_SPREAD,
        algorithm, iterations, fixed_sd, species_terms = [:residual])
end

# ---------------------------------------------------------------------------
# Reading a fit
# ---------------------------------------------------------------------------

"""
    extract_phylo_signal(fit::GaussianREMLTermsFit; species_level = nothing, ci = false) -> NamedTuple

Per-trait phylogenetic signal of a REML fit with a tree, pedigree or precision (`model =
:phylo`), defined as for the maximum likelihood fits: `H2 = a / (a + u)`, with `a` the diagonal
of the tree covariance and `u` that of the grouping `species_level`, which must group the columns
as the species do (`fit.species_terms`). Without groupings `u = 0` and `species_level` is left
out. Returns `(trait, H2, C2_non, Psi, V_eta)`.
"""
function extract_phylo_signal(f::GaussianREMLTermsFit; species_level = nothing, ci::Bool = false)
    f.model === :phylo || return _refuse_reml_reader("extract_phylo_signal", f)
    # As for maximum likelihood, the one-trait fitters have no signal of this definition.
    :residual in f.species_terms && throw(ArgumentError(
        "extract_phylo_signal is not available for a fit of fit_phylo_gaussian or " *
        "fit_branch_re. Read extract_Sigma(fit; level = :phylo) and fit.sigma_eps."))
    ci && throw(ArgumentError("phylogenetic signal intervals are not available " *
        "(GJL-GATE-PHYLO-LATENT-SIGNAL-CI)"))
    p = length(f.row_names[1])
    a = diag(f.Σ[1])
    u = zeros(p)
    if length(f.term_names) > 1
        species_level === nothing && throw(ArgumentError(
            "species_level is required to identify the species-grouped variance source"))
        species_level in f.species_terms || throw(ArgumentError(
            "species_level must name a grouping with the same partition as the species; " *
            (isempty(f.species_terms) ? "this fit has none" :
                "this fit has $(join(repr.(f.species_terms), ", "))")))
        u = diag(f.Σ[findfirst(==(species_level), f.term_names)])
    elseif species_level !== nothing
        throw(ArgumentError("this fit has no grouping; leave species_level out"))
    end
    v = a .+ u
    return (trait = copy(f.row_names[1]), H2 = [v[t] > 0 ? a[t] / v[t] : NaN for t in 1:p],
        C2_non = zeros(p), Psi = [v[t] > 0 ? u[t] / v[t] : NaN for t in 1:p], V_eta = v)
end

# Readers of maximum likelihood fits that REML fits do not have.
_refuse_reml_reader(what::AbstractString, f) = throw(ArgumentError(
    "$what is not available for a REML fit (:$(f.model)). Read coef, vcov, confint and " *
    "extract_Sigma(fit; level), or refit with reml = false."))

extract_phylo_signal(f::_GaussianREMLVarianceFit; kwargs...) =
    _refuse_reml_reader("extract_phylo_signal", f)
predict(f::_GaussianREMLVarianceFit, args...; kwargs...) = _refuse_reml_reader("predict", f)
StatsAPI.fitted(f::_GaussianREMLVarianceFit, args...; kwargs...) = _refuse_reml_reader("fitted", f)
StatsAPI.residuals(f::_GaussianREMLVarianceFit, args...; kwargs...) =
    _refuse_reml_reader("residuals", f)
coef_table(f::_GaussianREMLVarianceFit; kwargs...) = _refuse_reml_reader("coef_table", f)
coef_table(f::_GaussianREMLVarianceFit, ::AbstractMatrix; kwargs...) =
    _refuse_reml_reader("coef_table", f)
precision_multivariate_intervals(f::_GaussianREMLVarianceFit, args...; kwargs...) =
    _refuse_reml_reader("precision_multivariate_intervals", f)
joint_phylo_grouped_intervals(f::_GaussianREMLVarianceFit; kwargs...) =
    _refuse_reml_reader("joint_phylo_grouped_intervals", f)
for _f in (:bootstrap_Sigma, :bootstrap_ci, :profile_ci, :profile_ci_phylo_signal,
        :profile_phylo_signal, :profile_ci_total_variance, :profile_targets, :tmbprofile_wrapper,
        :phylo_signal_wald_ci, :correlation_wald_ci, :communality_wald_ci, :confint_inspect,
        :simulate, :extract_latent_scores, :extract_communality, :extract_correlations,
        :extract_proportions)
    @eval $_f(f::_GaussianREMLVarianceFit, args...; kwargs...) =
        _refuse_reml_reader($(string(_f)), f)
end
StatsAPI.aicc(f::_GaussianREMLVarianceFit) = _refuse_reml_reader("aicc", f)
StatsAPI.coeftable(f::_GaussianREMLVarianceFit, args...; kwargs...) =
    _refuse_reml_reader("coeftable", f)
# The forms that take data or a count; the one-argument methods do work on a REML fit.
for _f in (:bic, :loglikelihood, :nobs, :stderror, :vcov, :confint)
    @eval StatsAPI.$_f(f::_GaussianREMLVarianceFit, ::Union{Integer, AbstractVecOrMat}; kwargs...) =
        _refuse_reml_reader($("$_f with data"), f)
end
grouped_gaussian_intervals(::AbstractMatrix{<:Real}, f::_GaussianREMLVarianceFit; kwargs...) =
    _refuse_reml_reader("grouped_gaussian_intervals", f)
Base.summary(f::_GaussianREMLVarianceFit, ::AbstractMatrix) =
    _refuse_reml_reader("summary with data", f)
StatsAPI.deviance(f::_GaussianREMLVarianceFit, args...) = throw(ArgumentError(
    "deviance is not available for a REML fit (:$(f.model)): its likelihood is restricted. " *
    "Read reml_loglik, or refit with reml = false."))
