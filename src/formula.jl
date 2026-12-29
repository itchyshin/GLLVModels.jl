# @formula front-end — a pre-processor mapping gllvmTMB-style syntax and StatsModels
# formulas onto the matrix-level engine. Slices 1–2 of the formula-front-end design spec
# (docs/superpowers/specs/2026-05-31-formula-frontend-random-slopes-design.md).
#
#     gllvm(@formula(y ~ 1 + temp + depth), Y, site_data; family = Poisson(), K = 2)
#     gllvm(@formula(y ~ 1 + temp + habitat), Y, site_data; contrasts = Dict(:habitat => DummyCoding()))
#
# Mapping (verified against the engine contract):
#  - The intercept `1` means one intercept per species. The non-Gaussian fitters
#    estimate these themselves (e.g. fit_gllvm_cov's β), so `1` is dropped from X.
#    fit_gaussian_gllvm has NO built-in intercept (with no X it is a zero-mean factor
#    model), so the Normal() routes supply it explicitly: `y ~ 1` goes through
#    _fit_gaussian_trait_intercepts, and a formula with covariates gets per-trait
#    intercept columns from _pervar_formula_design. `y ~ 0` stays zero mean.
#    Phylogenetic fits (`Σ_phy` supplied) use one common intercept instead, since
#    per-trait intercepts would absorb the species-constant phylo effect.
#  - Site-level covariates (continuous, categorical contrasts via StatsModels, function
#    terms, interactions) become columns of the engine's (p, n, q) design X, broadcast
#    across species (X[t,s,k] = covariate[s,k]) ⇒ a coefficient SHARED across species.
#  - Dispatch: Normal() → fit_gaussian_gllvm(Y; X); other families → fit_gllvm_cov /
#    specialised grouped-cov fitters.
#
# StatsModels integration supports continuous covariates, categorical contrasts
# (DummyCoding, EffectsCoding, HelmertCoding, etc.), function transformations (e.g. `log(x)`),
# and interaction terms across site-level variables.
#
# StatsModels is imported SELECTIVELY so it does not bring StatsAPI's
# `predict`/`residuals`/`fit` into the module and clash with GLLVModels's own post-fit generics.

import StatsModels
using StatsModels: @formula, FormulaTerm, Term, ConstantTerm, FunctionTerm, InteractionTerm, schema, apply_schema, modelmatrix, coefnames
import Tables

struct _FormulaKUnset end
const _FORMULA_K_UNSET = _FormulaKUnset()

function _extract_formula_symbols(term)
    syms = Symbol[]
    if term isa Term
        push!(syms, term.sym)
    elseif term isa FunctionTerm
        for arg in term.args
            append!(syms, _extract_formula_symbols(arg))
        end
    elseif term isa InteractionTerm
        for t in term.terms
            append!(syms, _extract_formula_symbols(t))
        end
    elseif term isa Tuple
        for t in term
            append!(syms, _extract_formula_symbols(t))
        end
    end
    return syms
end

# Columns that enter the formula RHS as bare terms, alone or in an interaction. Arguments of a
# function term are not included: the function sees the raw column and owns its `missing`.
function _formula_bare_symbols(term)
    term isa Term && return Symbol[term.sym]
    parts = term isa InteractionTerm ? term.terms : term isa Tuple ? term : ()
    return Symbol[s for t in parts for s in _formula_bare_symbols(t)]
end

# Covariate columns used as bare terms in the formula RHS. A bare column holding a `missing`
# stopped with `KeyError: key missing not found` inside StatsModels; `gllvm` does not drop or
# impute sites, so it refuses such a column with a message that names it. A column used only
# inside a function term (e.g. `coalesce(x, 0.0)`) is left to that function. A column whose
# type allows `Missing` but holds none is passed through unchanged (how it is read is a
# separate, undecided question), and columns the formula does not use are not looked at.
# `long_route` names a long-data fitter (one data row per observation); its message speaks of
# rows of the data instead of `gllvm`, `Y` and sites.
function _formula_covariate_columns(rhs, cols::NamedTuple; long_route::Union{Nothing, String} = nothing)
    for s in unique(_formula_bare_symbols(rhs))
        haskey(cols, s) || continue
        v = cols[s]
        Missing <: eltype(v) || continue
        nmiss = count(ismissing, v)
        nmiss == 0 && continue
        i1 = findfirst(ismissing, v)
        long_route === nothing && throw(ArgumentError(
            "covariate `$s` in the formula has $nmiss `missing` value(s) (first at site " *
            "$i1); `gllvm` does not drop or impute sites. Remove those " *
            "sites from `Y` and `data`, or fill the covariate, before fitting"))
        throw(ArgumentError(
            "covariate `$s` in the formula has $nmiss `missing` value(s) (first at row $i1); " *
            "`$long_route` does not drop or impute rows. Remove those rows from the data, or " *
            "fill the covariate, before fitting"))
    end
    return cols
end

# StatsModels applies a function term such as `temp^2` or `abs2(temp)` to the column as it is
# stored, so on an `Int8`, `UInt8`, `Int16`, ... column the arithmetic wrapped around with no
# error (`Int8(12)^2 == -112`) and the fit differed from the same column held as `Int`. The
# design builders widen such columns to `Int64` first; values, levels and coefficient names
# are unchanged. `Bool` and the 64-bit and wider integer types are left as they are.
const _NarrowInteger = Union{Int8, Int16, Int32, UInt8, UInt16, UInt32}
_widen_narrow_integer_column(c) = c
function _widen_narrow_integer_column(c::AbstractVector)
    T = nonmissingtype(eltype(c))
    (T !== Union{} && T <: _NarrowInteger) || return c
    return Missing <: eltype(c) ? convert(Vector{Union{Missing, Int64}}, c) : convert(Vector{Int64}, c)
end
_widen_narrow_integer_columns(cols::NamedTuple) = map(_widen_narrow_integer_column, cols)

# Extract site-level model matrix mm (n × q) and coefficient names from formula RHS.
function _build_site_modelmatrix(rhs, data; contrasts::AbstractDict = Dict{Symbol, Any}())
    cols = _widen_narrow_integer_columns(Tables.columntable(data))
    ts = rhs isa Tuple ? rhs : (rhs,)
    non_const = [t for t in ts if !(t isa ConstantTerm)]
    if isempty(non_const)
        n = length(Tables.rows(cols))
        return zeros(Float64, n, 0), String[]
    end

    # Validate that required symbols exist in data
    for t in non_const
        syms = _extract_formula_symbols(t)
        for s in syms
            haskey(cols, s) || throw(ArgumentError(
                "covariate `$s` in the formula is not a column of `data`"))
        end
    end

    rhs_term = length(non_const) == 1 ? non_const[1] : Tuple(non_const)
    f_cov = FormulaTerm(ConstantTerm(0), rhs_term)
    # A function term whose function cannot take the column (e.g. `scale(x)`, which StatsModels
    # does not define for a scalar) stopped with a raw `MethodError` (#1190).
    fterms = [t for t in non_const if t isa FunctionTerm]
    local applied, mm
    try
        sch = StatsModels.schema(f_cov, cols, contrasts)
        applied = StatsModels.apply_schema(f_cov, sch)
        mm = StatsModels.modelmatrix(applied.rhs, cols)
    catch e
        e isa MethodError && any(t -> e.f === t.f, fterms) && throw(ArgumentError(
            "function term `$(first(t for t in fterms if e.f === t.f))` in the formula cannot be " *
            "evaluated on a column of `data` (no method `$(e.f)` for $(typeof.(e.args))); " *
            "compute the transformed column first and use its name in the formula"))
        rethrow()
    end
    cnames = StatsModels.coefnames(applied.rhs)
    cnames_vec = cnames isa AbstractVector ? string.(cnames) : [string(cnames)]
    return Matrix{Float64}(mm), cnames_vec
end

# The per-variance Gaussian fitter treats X as the complete mean design. Use
# StatsModels' intercept/rank rules before expanding a site intercept to one
# coefficient per trait. The shared-variance route with covariates uses it too.
# `common_intercept=true` keeps one intercept shared by all traits instead (for
# phylogenetic fits, where per-trait intercepts would absorb the phylo effect).
function _default_route_no_intercept_error(formula::FormulaTerm, family)
    StatsModels.omitsintercept(formula.rhs) && !(family isa Normal) && throw(ArgumentError(
        "cannot fit `$formula` on the default gllvm route: a no-intercept formula (`0` or `-1`) " *
        "removes species intercepts, but $(typeof(family)) always fits per-species intercepts " *
        "here; use `pervar=true` with `family=Normal()` or include `1` in the formula"))
    return nothing
end

function _pervar_formula_design(rhs, cols, p, n; contrasts, names::Bool=false,
                                common_intercept::Bool=false)
    cols = _widen_narrow_integer_columns(cols)   # see `_NarrowInteger`
    intercept = !StatsModels.omitsintercept(rhs)
    site_names = String[]
    terms = rhs isa Tuple ? rhs : (rhs,)
    non_const = [t for t in terms if !(t isa ConstantTerm)]
    if isempty(non_const)
        site = zeros(n, 0)
    else
        # Keep the original RHS, including `0`/`-1`. Stripping those constants
        # before schema makes DummyCoding drop the base level and re-add an
        # intercept, so `0 + habitat` collapsed to one column.
        f = FormulaTerm(ConstantTerm(0), rhs)
        sch = StatsModels.schema(f, cols, contrasts)
        applied = StatsModels.apply_schema(f, sch, StatsModels.StatisticalModel)
        mm = Matrix{Float64}(StatsModels.modelmatrix(applied.rhs, cols))
        model_names = StatsModels.coefnames(applied.rhs)
        model_names = model_names isa AbstractVector ? string.(model_names) : [string(model_names)]
        site_idx = findall(!=("(Intercept)"), model_names)
        site = mm[:, site_idx]
        site_names = model_names[site_idx]
    end
    size(site, 1) == n || throw(DimensionMismatch("formula design must have one row per site"))
    q0 = intercept ? (common_intercept ? 1 : p) : 0
    X = zeros(p, n, q0 + size(site, 2))
    if intercept && common_intercept
        X[:, :, 1] .= 1
    elseif intercept
        for t in 1:p
            X[t, :, t] .= 1
        end
    end
    for k in axes(site, 2), s in 1:n, t in 1:p
        X[t, s, q0 + k] = site[s, k]
    end
    if names
        coefficient_names = String[]
        if intercept && common_intercept
            push!(coefficient_names, "(Intercept)")
        else
            append!(coefficient_names, ("trait_$(trait)" for trait in 1:p if intercept))
        end
        append!(coefficient_names, site_names)
        return X, coefficient_names
    end
    return X
end

function gllvm(Y::AbstractMatrix; kwargs...)
    throw(ArgumentError(
        "matrix-first fitting does not use `gllvm`; pass a `@formula` as the first argument " *
        "(e.g. `gllvm(@formula(y ~ 1), Y, site_data; family, K)`). For a species×sites matrix alone, " *
        "use `fit_gllvm(Y; family, K)`. `fit_gaussian_gllvm(Y; K)` fits a zero mean, so it is only " *
        "for centred Normal data."))
end

# Refuse `data === ()`; otherwise widen site-level `data` to a column table for `gllvm`.
function _wide_formula_site_data(data)
    data === () && throw(ArgumentError(
        "site-level `data` must not be the empty tuple `()`; use `NamedTuple()` when there " *
        "are no covariate columns, or a tables-compatible site table (e.g. a `NamedTuple` or `DataFrame`)"))
    return Tables.columntable(data)
end

"""
    gllvm(formula, Y, data; family = Normal(), K, sources = nothing,
          contrasts = Dict(), kwargs...)

Fit a GLLVM from an R-`gllvmTMB`-style `@formula` over a wide species×site response
matrix `Y` (`p × n`) and a `Tables`-compatible `data` of **site-level** covariates
(one row per site = per column of `Y`).

```julia
using GLLVModels, Distributions, StatsModels
gllvm(@formula(y ~ 1 + temp + depth), Y, site_data; family = Normal(),  K = 2)
gllvm(@formula(y ~ 1 + temp + habitat), Y, site_data; family = Poisson(), K = 2,
      contrasts = Dict(:habitat => DummyCoding()))
```

The response symbol on the formula LHS (`y`) names the matrix `Y` and is otherwise
ignored. The intercept (`1`) gives one intercept per species: non-Gaussian fitters
estimate it internally, and for `Normal()` the formula adds trait-intercept columns
(`fit_gaussian_gllvm` itself has no built-in intercept). Each
covariate column on the RHS (continuous, categorical via `contrasts`, interactions)
becomes a coefficient **shared across species** (the engine's `(p,n,q)` design).
Dispatches to [`fit_gaussian_gllvm`](@ref) for `Normal()`, to [`fit_nb_gllvm_grouped_cov`](@ref) /
[`fit_beta_gllvm_grouped_cov`](@ref) / [`fit_gamma_gllvm_grouped_cov`](@ref) /
[`fit_nb1_gllvm_grouped_cov`](@ref) / `fit_beta_binomial_gllvm_grouped_cov` for
NB2/NB1/Beta/Gamma/beta-binomial (per-trait φ/α + shared site-X; twin API B; the
beta-binomial route also threads a binomial-style `N` trial-count kwarg), to
[`fit_ordinal_gllvm_pertrait_cov`](@ref) for `Ordinal()` (per-trait cutpoints +
shared site-X), to [`fit_zip_gllvm_cov`](@ref) for `ZIPoisson()` (separate
`γz`/`γc`, `Λz=0`; Julia-forward), to [`fit_zinb_gllvm_cov`](@ref) for
`ZINegBin()` (separate `γz`/`γc`, `Λz=0`, shared scalar `r`; Julia-forward),
and to [`fit_gllvm_cov`](@ref) for the other non-Gaussian families with
covariates (Poisson, Binomial, … — **shared** dispersion + X where applicable).
With covariates, `Gamma()`, `Beta()`, `NegativeBinomial()`, `NB1()`, and
beta-binomial **do not** use `fit_gllvm_cov`; they use the grouped covariate
fitters above (per-trait φ/α/`r` + shared `γ`). A direct matrix call
`fit_gllvm_cov(Y; family = Gamma(), X = X, …)` keeps one shared Gamma shape and
is a different estimand — compare `loglik` only within the same route. Returns
that fitter's result.
For `Normal()`, `pervar=true` instead selects
[`fit_gaussian_pervar_gllvm`](@ref). This route constructs the complete mean:
`y ~ 1 + x` (or `y ~ x`) has trait-specific intercepts and a shared slope;
`y ~ 0 + x` or `y ~ -1 + x` removes those intercepts. `y ~ 0` is zero mean.
`fixed_residual_sd=c` passes an explicit fixed residual scale to this route;
it does not choose R's data-dependent scale automatically. Categorical contrasts
follow StatsModels' rank rules. Do not also supply `X` with a formula; every route
throws an `ArgumentError` if you do.
The default shared-variance route uses the same design when the formula has
covariates.
With no covariates it reduces to the intercept-only fit. Supplied table columns
must still have one entry per site; an empty table is allowed for an
intercept-only formula because `Y` supplies the site count. Julia's empty tuple
`()` is not accepted (use `NamedTuple()` instead).
With explicit `sources`, only `Normal()` is admitted and `K`, `pervar=true`, and
an explicit `X` are rejected. The formula then supplies the complete source-model
mean design: trait-specific intercept columns (when present) and shared
site-level coefficients, using StatsModels' contrast, interaction, and rank
rules. This does not parse formula source terms, trees, pedigrees, meshes, or
random slopes.
With `grouping=[GroupingTerm(...), ...]`, the formula defines the complete mean.
Grouping identifiers may be vectors or symbols naming data columns, for example
`unit=:plot`. Grouped support covers Gaussian, Poisson-log, Binomial-logit,
Beta-logit and NB2-log responses; do not also supply `K`, `sources`, `X`, or
`pervar`. Unsupported links and covariance combinations fail explicitly.
With `phylo=precision`, the same complete-design route supports Gaussian
precision-only or precision-plus-grouping fits; `species_id=:tip_column`
resolves the observation-to-tip map from `data`. Use `phylo_rank` for the
phylogenetic rank, not `K`; ordinary joint terms currently require independent,
non-common trait variances. This does not open public R bridge admission.
`ZIB` through `@formula` is **no-X only** for now (bridge still OWED; ZIB+X formula
is fenced).

On ordinary no-covariate Gaussian and count routes, `optimizer` accepts `:lbfgs`,
`:bfgs`, or a configured `Optim.LBFGS()` / `Optim.BFGS()` object. The default
NB2 formula route remains per-trait dispersion when an optimizer is selected.
Nested formula routes reject explicit selection. `optimizer_info(fit)` records
the solver stages; profile and bootstrap refits require `optimizer = nothing`.

For supported intercept-only dispersion fits, use `disp_group = :response` for
one dispersion per response. The legacy `:species` spelling is equivalent.

`weights` (observation weights) follow [`fit_gllvm`](@ref) and are accepted on the
no-covariate Poisson route only (`@formula(y ~ 1)`, `family = Poisson()`); every other formula
route refuses them with an `ArgumentError`.

`offset` follows the rules of [`fit_gllvm`](@ref) (a scalar broadcasts; a `p×n` matrix, a
`1×n` or `p×1` matrix or a length-`p` vector is accepted; an unusable shape or a non-finite
value at an observed cell throws an `ArgumentError`). With covariates in the formula only
`family = Normal()` takes an offset; the other covariate routes, explicit `sources` and the
families `fit_gllvm` lists as taking none refuse it with an `ArgumentError`.

`fixed_effect_priors` and `control = gllvmTMBcontrol(...)` use the same
experimental prior fields as [`fit_gllvm`](@ref). They are translated into
the existing `priors` table before the formula is fitted. A Binomial formula
may name a shared slope (`@formula(y ~ 1 + x)`). A Gaussian prior formula
remains intercept-only with `K = 0`.
"""
function gllvm(formula::FormulaTerm, Y::AbstractMatrix, data;
               family = Normal(), K::Union{Integer, _FormulaKUnset} = _FORMULA_K_UNSET,
               sources = nothing, grouping=nothing,
               pervar::Bool = false,
               contrasts::AbstractDict = Dict{Symbol, Any}(), weights = nothing, kwargs...)
    if haskey(kwargs, :optimizer) && kwargs[:optimizer] !== nothing
        requested = kwargs[:optimizer]
        _optimizer_method(requested, Optim.LBFGS(); route = "gllvm")
        grouping === nothing || _refuse_optimizer(requested, "gllvm", "composite grouping fits")
        pervar && _refuse_optimizer(requested, "gllvm", "pervar fits")
        if sources !== nothing
            family isa Normal || _refuse_optimizer(requested, "gllvm", "non-Gaussian source fits")
        elseif family isa Union{Normal,Poisson,NegativeBinomial}
            nothing
        else
            _refuse_optimizer(requested, "gllvm", "this formula family")
        end
    end
    _reject_constructor_only_family(family)
    _reject_zi_link_descriptor(family)
    p, n = size(Y)
    # Observation weights reach only the no-covariate Poisson route (through `fit_gllvm`,
    # which owns the shape rules); every other formula route refuses them. `nothing` never
    # reaches a fitter.
    weights === nothing || grouping === nothing && get(kwargs, :phylo, nothing) === nothing ||
        _refuse_weights("gllvm", "explicit grouping or phylo terms")
    weights === nothing || sources === nothing || _refuse_weights("gllvm", "explicit Gaussian sources")
    weights === nothing || !pervar || _refuse_weights("gllvm", "pervar = true")
    cols = _wide_formula_site_data(data)
    for (name, column) in pairs(cols)
        length(column) == n || throw(DimensionMismatch(
            "`data` column `$name` has $(length(column)) rows but Y has $n sites (columns)"))
    end
    _formula_covariate_columns(formula.rhs, cols)
    if grouping !== nothing || get(kwargs, :phylo, nothing) !== nothing
        sources === nothing || throw(ArgumentError("do not combine grouping with explicit sources"))
        K === _FORMULA_K_UNSET || throw(ArgumentError("grouping terms own their ranks; do not supply K"))
        pervar && throw(ArgumentError("pervar=true is incompatible with explicit grouping"))
        haskey(kwargs, :X) && throw(ArgumentError("the grouping formula supplies the complete mean; do not supply X"))
        haskey(kwargs, :coefficient_names) && throw(ArgumentError("the formula supplies coefficient names"))
        X, coefficient_names = _pervar_formula_design(
            formula.rhs, cols, p, n; contrasts=contrasts, names=true)
        resolved = map(collect(pairs(kwargs))) do (key, value)
            if key in (:unit, :unit_obs, :cluster, :cluster2, :species_id) && value isa Symbol
                haskey(cols, value) || throw(ArgumentError("group column `$value` is absent from data"))
                key => getproperty(cols, value)
            else
                key => value
            end
        end
        return fit_gllvm(Y; family=family, grouping=grouping, X=X,
            coefficient_names=coefficient_names, resolved...)
    end
    if sources !== nothing
        kwargs = _no_offset_kwargs(kwargs, "gllvm", "explicit Gaussian sources")
        family isa Normal || throw(ArgumentError("formula source models require family=Normal()"))
        K === _FORMULA_K_UNSET || throw(ArgumentError("do not supply K with explicit sources; each source owns its rank"))
        pervar && throw(ArgumentError("pervar=true is incompatible with explicit sources"))
        haskey(kwargs, :X) && throw(ArgumentError("do not supply X with a source formula; the formula defines the complete mean"))
        haskey(kwargs, :coefficient_names) && throw(ArgumentError("do not supply coefficient_names with a source formula; the formula supplies them"))
        X, coefficient_names = _pervar_formula_design(
            formula.rhs, cols, p, n; contrasts=contrasts, names=true)
        return fit_gaussian_sources(Y; sources=sources, X=X,
            coefficient_names=coefficient_names, kwargs...)
    end
    K === _FORMULA_K_UNSET && throw(UndefKeywordError(:K))
    _check_K_argument(K, "gllvm"; family = family)
    # The formula builds the design below and splats `kwargs...` after it, so a caller `X`
    # would silently win over the formula covariates (#742).
    haskey(kwargs, :X) && throw(ArgumentError(
        "the formula defines the complete mean; do not supply X"))
    if pervar
        family isa Normal || throw(ArgumentError("pervar=true requires family=Normal()"))
        haskey(kwargs, :X) && throw(ArgumentError("do not supply X with a pervar formula; the formula defines the complete mean"))
        X = _pervar_formula_design(formula.rhs, cols, p, n; contrasts=contrasts)
        return fit_gllvm(Y; family=family, K=K, pervar=true, X=X, kwargs...)
    end
    mm, cnames = _build_site_modelmatrix(formula.rhs, cols; contrasts = contrasts)
    q = size(mm, 2)
    priors_kw = get(kwargs, :priors, nothing)
    response_names_kw = get(kwargs, :response_names, nothing)
    priors_kw, response_names_kw, kwargs = _apply_gllvm_tmb_control(
        priors_kw, response_names_kw, kwargs; p=p, family=family,
        prior_formula=(; rhs=formula.rhs, cols, contrasts, coefficient_names=cnames))
    if response_names_kw !== get(kwargs, :response_names, nothing)
        kwargs = merge(kwargs, (; response_names=response_names_kw))
    end
    if priors_kw !== get(kwargs, :priors, nothing)
        kwargs = merge(kwargs, (; priors=priors_kw))
    end
    prior_controls = nothing
    if get(kwargs, :priors, nothing) !== nothing
        if family isa Binomial
            prior_controls = _gllv_prior_table_controls(kwargs[:priors])
        elseif family isa Normal
            prior_controls = _resolve_gaussian_intercept_prior_table(
                kwargs[:priors], p; response_names=get(kwargs, :response_names, nothing))
        else
            throw(ArgumentError(
                "GLLVModels prior tables currently support Binomial Laplace and intercept-only Gaussian K=0 fits"))
        end
    elseif haskey(kwargs, :response_names)
        throw(ArgumentError("response_names is available only with `priors`"))
    end
    if family isa Normal && prior_controls !== nothing &&
       (q > 0 || K != 0 || StatsModels.omitsintercept(formula.rhs))
        throw(ArgumentError(
            "Gaussian prior tables currently require an intercept-only formula with K=0"))
    end
    haskey(kwargs, :coefficient_names) && throw(ArgumentError(
        "gllvm(formula, data) derives coefficient_names from the formula; do not supply them"))
    if haskey(kwargs, :optimizer) && kwargs[:optimizer] !== nothing && q > 0 &&
       !(family isa Normal)
        _refuse_optimizer(kwargs[:optimizer], "gllvm", "non-Gaussian covariate formula fits")
    end

    _default_route_no_intercept_error(formula, family)

    if q == 0
        if family isa Normal && prior_controls !== nothing
            unsupported = filter(k -> !(k in (:priors, :response_names, :g_tol, :iterations, :optimizer)), keys(kwargs))
            isempty(unsupported) || throw(ArgumentError(
                "gllvm: the Gaussian intercept-only prior route does not accept: $(join(string.(unsupported), ", "))"))
            return _fit_gaussian_intercept_prior_table(Y, prior_controls;
                g_tol=get(kwargs, :g_tol, 1e-6),
                iterations=get(kwargs, :iterations, 500),
                optimizer=get(kwargs, :optimizer, nothing))
        end
        weights === nothing || family isa Poisson ||
            _refuse_weights("gllvm", "family $(nameof(typeof(family)))")
        if prior_controls !== nothing && !isempty(prior_controls.coefficient_priors)
            X0 = zeros(Float64, p, n, 0)
            return fit_gllvm_cov(Y; family = family, X = X0, K = K,
                coefficient_names = String[], kwargs...)
        end
        if get(kwargs, :disp_group, nothing) === :response
            kwargs = merge((; kwargs...), (; disp_group = :species))
        end
        # The Gaussian and zero-inflated fitters below are called directly, not through
        # `fit_gllvm`, so they get the same offset rules here (a scalar broadcasts, a shape
        # that cannot be broadcast or a non-finite value is refused). Every other family goes
        # through `fit_gllvm`, which applies them itself.
        family isa Union{Normal, ZIPoisson, ZINegBin} &&
            (kwargs = _normalize_offset_kwargs(kwargs, Y; caller = "gllvm", maskable = family isa Normal))
        # `y ~ 1` estimates trait intercepts; `y ~ 0` is the documented zero mean.
        gaussian_fit = StatsModels.omitsintercept(formula.rhs) ?
            fit_gaussian_gllvm : _fit_gaussian_trait_intercepts
        return family isa Normal ? gaussian_fit(Y; K = K, kwargs...) :
               family isa ZIPoisson ? fit_zip_gllvm(Y; K = K, kwargs...) :
               family isa ZINegBin ? fit_zinb_gllvm(Y; K = K, kwargs...) :
               family isa ZIB ? fit_gllvm(Y; family = family, K = K, kwargs...) :
               family isa Poisson && weights !== nothing ?
                                fit_gllvm(Y; family = family, K = K, weights = weights, kwargs...) :
               # NB keeps gllvmTMB's per-trait r here; bare fit_gllvm defaults to shared r (#615).
               family isa NegativeBinomial && !haskey(kwargs, :disp_group) ?
                                fit_gllvm(Y; family = family, K = K, disp_group = :species, kwargs...) :
                                fit_gllvm(Y; family = family, K = K, kwargs...)
    end

    size(mm, 1) == n || throw(DimensionMismatch(
        "`data` has $(size(mm, 1)) rows but Y has $n sites (columns)"))
    weights === nothing || _refuse_weights("gllvm", "covariates in the formula")

    X = Array{Float64, 3}(undef, p, n, q)
    @inbounds for k in 1:q, s in 1:n, t in 1:p
        X[t, s, k] = mm[s, k]
    end

    # With covariates the Gaussian fitter takes an offset (same rules as `fit_gllvm`); the
    # covariate fitters of the other families have no offset keyword, so an offset is
    # refused here rather than reaching them as a MethodError.
    if family isa Normal
        kwargs = _normalize_offset_kwargs(kwargs, Y; caller = "gllvm")
    else
        kwargs = _no_offset_kwargs(kwargs, "gllvm",
            "family $(nameof(typeof(family))) with covariates in the formula")
    end

    if family isa Normal
        # fit_gaussian_gllvm treats X as the complete mean, so build the same
        # trait-intercept + shared-slope design as the other Gaussian routes.
        # A phylogenetic fit keeps one common intercept (see _fit_gaussian_trait_intercepts).
        Xg = _pervar_formula_design(formula.rhs, cols, p, n; contrasts = contrasts,
            common_intercept = get(kwargs, :Σ_phy, nothing) !== nothing)
        return fit_gaussian_gllvm(Y; X = Xg, K = K, kwargs...)
    elseif family isa NegativeBinomial
        return fit_nb_gllvm_grouped_cov(Y; X = X, K = K, kwargs...)
    elseif family isa Beta
        return fit_beta_gllvm_grouped_cov(Y; X = X, K = K, kwargs...)
    elseif family isa Gamma
        return fit_gamma_gllvm_grouped_cov(Y; X = X, K = K, kwargs...)
    elseif family isa NB1
        return fit_nb1_gllvm_grouped_cov(Y; X = X, K = K, kwargs...)
    elseif family isa BetaBinom
        return fit_beta_binomial_gllvm_grouped_cov(Y; X = X, K = K, kwargs...)
    elseif family isa Ordinal
        return fit_ordinal_gllvm_pertrait_cov(Y; X = X, K = K, kwargs...)
    elseif family isa OrdinalLogit
        # Same fitter as Ordinal(), but the marker pins the link (see
        # ordinal_logit()'s docstring): refuse an explicit non-logit `link`.
        _check_ordinal_logit_link(kwargs)
        return fit_ordinal_gllvm_pertrait_cov(Y; X = X, K = K, kwargs...)
    elseif family isa OrdinalProbit
        return fit_ordinal_gllvm_pertrait_cov(Y; X = X, K = K, _ordinal_probit_options(kwargs)...)
    elseif family isa ZIPoisson
        return fit_zip_gllvm_cov(Y; X = X, K = K, kwargs...)
    elseif family isa ZINegBin
        return fit_zinb_gllvm_cov(Y; X = X, K = K, kwargs...)
    elseif family isa ZIB
        throw(ArgumentError(
            "ZIB through @formula is no-X only for now (pass `@formula(y ~ 1)`); " *
            "ZIB+X formula / bridge admission is still OWED"))
    else
        _check_cov_route_family_and_keywords(family, kwargs)
        return fit_gllvm_cov(Y; family = family, X = X, K = K,
                             coefficient_names = cnames, kwargs...)
    end
end

_r_fixed_prior_term_supported(::Any) = false
_r_fixed_prior_term_supported(::StatsModels.ContinuousTerm) = true
_r_fixed_prior_term_supported(t::StatsModels.CategoricalTerm) =
    t.contrasts.contrasts isa StatsModels.DummyCoding &&
    all(level -> level isa AbstractString, t.contrasts.levels)
_r_fixed_prior_term_supported(t::InteractionTerm) = all(_r_fixed_prior_term_supported, t.terms)

function _r_fixed_prior_aliases(formula)
    (; rhs, cols, contrasts, coefficient_names) = formula
    # Use the fitted formula's own data and contrast selection. Resolve only
    # aliases that have a unique exact name in the actual design.
    design = FormulaTerm(ConstantTerm(0), rhs)
    schema = StatsModels.schema(design, _widen_narrow_integer_columns(cols), contrasts)
    applied = StatsModels.apply_schema(design, schema).rhs
    terms = applied isa StatsModels.MatrixTerm ? applied.terms : (applied,)
    aliases = Dict{String,Vector{String}}()
    for term in terms
        _r_fixed_prior_term_supported(term) || continue
        native = StatsModels.coefnames(term)
        native = native isa AbstractString ? [native] : native
        for (name, r_name) in zip(native, _response_kernel_coefnames(term))
            name == r_name && continue
            count(==(name), coefficient_names) == 1 || continue
            push!(get!(() -> String[], aliases, r_name), name)
        end
    end
    return aliases
end

# The generic covariate route (`fit_gllvm_cov`) takes a family marker with a `_cov_default_link`
# method and a closed keyword list. A marker without covariate support, a non-family value
# (String, Symbol, vector) or a keyword the fitter lacks (a typo, or `row_eff`) used to stop
# with a raw `MethodError` naming an internal function (#1190). Refuse them here, by name.
function _check_cov_route_family_and_keywords(family, kwargs)
    hasmethod(_cov_default_link, Tuple{typeof(family)}) || throw(ArgumentError(
        "gllvm: family `$(family isa Union{AbstractString, Symbol} ? repr(family) : typeof(family))` " *
        "has no covariate formula route (a formula with covariates such as `y ~ 1 + x`); " *
        "use `@formula(y ~ 1)` for the no-covariate route where the family allows it, or " *
        "pass a family instance such as `Poisson()`. The family must be a family object, " *
        "not a String, Symbol or vector"))
    accepted = Symbol[]
    for m in methods(fit_gllvm_cov)
        append!(accepted, Base.kwarg_decl(m))
    end
    accepted = unique(accepted)
    unknown = [k for k in keys(kwargs) if !(k in accepted)]
    isempty(unknown) || throw(ArgumentError(
        "gllvm: keyword(s) $(join(string.("`", unknown, "`"), ", ")) not accepted by the covariate " *
        "formula route for family $(nameof(typeof(family))); accepted keywords are " *
        join(string.("`", sort!(setdiff(accepted, [:family, :X, :K])), "`"), ", ") *
        ". Check the spelling"))
    return nothing
end

# Resolve explicit aliases before looking at the data. Omission keeps the existing defaults.
function _long_column_selector(preferred, legacy, fallback::Symbol, preferred_name, legacy_name)
    preferred === nothing && return something(legacy, fallback)
    selected = Symbol(preferred)
    if legacy !== nothing && legacy !== selected
        throw(ArgumentError("`$preferred_name` and `$legacy_name` must name the same column when both are supplied."))
    end
    return selected
end

"""
    gllvm(formula, long_data; family = Normal(), K, response = nothing, unit = nothing,
          species = nothing, site = nothing, temporal = nothing, contrasts = Dict(),
          keep_data = false, kwargs...)

Fit a model from a long table with a response label and a unit label on each
row. The left side of the formula names the measured value. Use `response`
and `unit` to select the two label columns.

```julia
gllvm(@formula(value ~ 1 + temp + habitat), long_data; family = Poisson(), K = 2,
      response = :response, unit = :unit, contrasts = Dict(:habitat => DummyCoding()))
```

The earlier selectors `species` and `site` still work. Omitting both
spellings for a selector uses the original column names `:species` and
`:site`. If both spellings are supplied, they must name the same column.

The function builds a response-by-unit matrix in sorted label order and
calls the wide engine. It requires one row for every response and unit
pair, and unit-level covariates must be constant within each unit.
For explicit Gaussian `sources`, source projection rows follow the same
sorted unit order.
For `censored_poisson()`, `censored = :flag` selects a column with
0 for exact counts or 1 for right-censoring. The measured value and
censor indicator are reshaped together. A missing value in either column
excludes that measurement from the likelihood.
Set `keep_data = true` on an ordinary long Gaussian fit to retain the
measured training rows and fixed-effect formula for `modelframe`,
`terms`, and `modelmatrix`. On a Gaussian prior-table fit, this also saves
the call for `update`. For ordinary Poisson, NB1, NB2, binomial and Gamma
fits with response intercepts, pass `keep_data = true` and
`missing = miss_control(response = "include")` to report missing responses in
source row order with [`predict_missing`](@ref). For grouped binomial
observations use the quoted formula `:(cbind(successes, failures) ~ 1)`.
For complete zero-inflated binomial data, use
`:(cbind(successes, failures) ~ 1)` or supply a success column and a
response-by-unit `trials` matrix. Zero-inflated formula fits retain their
count frame for `modelframe` and count-intercept terms for `terms`.
Use `disp_group = :response` to match the R response-specific Gamma shapes.
On the retained Poisson route, use a named `weights` column or one weight per
submitted row. These are likelihood weights. A measured count with zero
weight stays in the measured count and in point diagnostics.

For complete long Gaussian data, use `pervar = true`, a positive
`fixed_residual_sd` and `keep_data = true` to retain the fitted response
grid and design for `getREsd(fit; block = "diag_unit")`.

For an explicit grouped model, pass `response` with the new column selector
`unit`. Existing grouped calls without `response` keep the earlier meaning
of `unit` as a grouping argument for the wide engine. A vector passed as
`unit` remains a grouping argument.

For a Gaussian temporal model, supply a [`TemporalTerm`](@ref) with
`temporal`. This route uses one row per series, occasion and response
(and optional replicate). The temporal term supplies its rank. Use
`response` to name the label column when it is called something other
than `trait`.
"""
function gllvm(formula::FormulaTerm, long_data; family = Normal(),
               K::Union{Integer, _FormulaKUnset} = _FORMULA_K_UNSET,
               response::Union{Nothing,Symbol,AbstractString} = nothing,
               unit = nothing,
               species::Union{Nothing,Symbol} = nothing, site::Union{Nothing,Symbol} = nothing,
               temporal = nothing, contrasts::AbstractDict = Dict{Symbol, Any}(),
               keep_data::Bool = false, kwargs...)
    if family isa _FormulaMultinomial
        temporal === nothing && !keep_data ||
            throw(ArgumentError("The fixed-effect multinomial formula does not take temporal or keep_data."))
        response_key = _long_column_selector(response, species, :response, :response, :species)
        unit_key = _long_column_selector(unit, site, :unit, :unit, :site)
        return _fit_multinomial_formula(formula, long_data; family, K, contrasts,
                                        response = response_key, unit = unit_key, kwargs...)
    end
    if long_data isa AbstractMatrix
        throw(ArgumentError(
            "a wide response-by-unit matrix was passed to the long-format " *
            "`gllvm(formula, long_data)` entry point; long data must be a table with " *
            "a measured value column, a response label, and a unit label. For a wide matrix `Y`, use " *
            "`fit_gllvm(Y; ...)` or supply a site table as the third argument, e.g. " *
            "`gllvm(formula, Y, (unit = collect(1:size(Y, 2)),); ...)`."))
    end
    saved_missing = nothing
    report_missing = true
    retain_response = keep_data && family isa _RetainedResponseFamily
    retain_pervar = keep_data && family isa Normal && get(kwargs, :pervar, false)
    if keep_data
        ordinary = (family isa Normal || retain_response) && temporal === nothing &&
                   all(key -> get(kwargs, key, nothing) === nothing,
                       (:grouping, :phylo, :sources, :Σ_phy)) &&
                   (retain_pervar || !get(kwargs, :pervar, false))
        ordinary || throw(ArgumentError("keep_data on this route requires an ordinary Gaussian, Poisson, NB1, NB2, binomial, Beta or Gamma formula."))
        if retain_response
            default_link = family isa Union{Binomial,Beta} ? LogitLink() : LogLink()
            poisson = family isa Poisson
            offset_ok = poisson || get(kwargs, :offset, nothing) === nothing
            weights_ok = poisson || get(kwargs, :weights, nothing) === nothing
            isempty(_extract_formula_symbols(formula.rhs)) && offset_ok && weights_ok &&
                all(key -> get(kwargs, key, nothing) === nothing, (:mask, :X_lv)) &&
                _aghq_request(get(kwargs, :aghq, false)) === :off &&
                get(kwargs, :link, default_link) isa typeof(default_link) ||
                throw(ArgumentError("A retained response report requires a Laplace fit with response intercepts, the default link, and no separate mask. Only Poisson supports weights or offsets here."))
            family isa Binomial && first(Distributions.params(family)) != 1 &&
                throw(ArgumentError("Use Binomial() with cbind(successes, failures) for grouped trials."))

        end
        if retain_pervar
            residual_sd = get(kwargs, :fixed_residual_sd, 0)
            residual_sd isa Real && !(residual_sd isa Bool) && isfinite(residual_sd) && residual_sd > 0 ||
                throw(ArgumentError("Retaining a per-variance Gaussian fit requires a positive fixed_residual_sd."))
            get(kwargs, :mask, nothing) === nothing && !haskey(kwargs, :missing) ||
                throw(ArgumentError("Retaining a per-variance Gaussian fit requires complete responses without a separate mask or missing-data policy."))
        end
        if haskey(kwargs, :missing)
            saved_missing = kwargs[:missing]
            report_missing = retain_response ? _retained_response_policy(saved_missing) :
                             _gaussian_missing_response_policy(saved_missing)
            kwargs = Base.structdiff((; kwargs...), NamedTuple{(:missing,)})
        end
    end
    if temporal !== nothing
        family isa Normal || throw(ArgumentError("temporal gllvm fits require family = Normal()."))
        K === _FORMULA_K_UNSET || throw(ArgumentError("the temporal term owns its rank; omit K."))
        isempty(contrasts) || throw(ArgumentError("temporal gllvm fits do not accept contrast overrides."))
        haskey(kwargs, :formula) && throw(ArgumentError("supply the temporal formula positionally."))
        legacy_trait = get(kwargs, :trait, species)
        if haskey(kwargs, :trait) && species !== nothing && legacy_trait !== species
            throw(ArgumentError("`trait` and `species` must name the same column when both are supplied."))
        end
        legacy_trait isa Union{Nothing,Symbol} ||
            throw(ArgumentError("`trait` must be a column symbol."))
        trait = _long_column_selector(response, legacy_trait, :trait, :response, :trait)
        unit_col = unit === nothing && site === nothing ? nothing :
                   _long_column_selector(unit, site, :unit, :unit, :site)
        options = Base.structdiff((; kwargs...), NamedTuple{(:trait,)})
        return fit_temporal_gllvm(long_data; formula, temporal, trait, unit = unit_col, options...)
    end
    cols = Tables.columntable(long_data)
    paired = ((retain_response && family isa Binomial) || family isa ZiBinomial) &&
             formula.lhs isa StatsModels.FunctionTerm
    if paired
        spec = _wide_response_term(formula.lhs.exorig, family)
        trial_keyword = family isa ZiBinomial ? :trials : :N
        (haskey(kwargs, :N) || haskey(kwargs, trial_keyword)) &&
            throw(ArgumentError("Supply trial counts through the formula or $trial_keyword, not both."))
        value_key = spec.success
    else
        formula.lhs isa Term || throw(ArgumentError(
            "long-format gllvm needs a single measured value column on the formula LHS; got $(formula.lhs)"))
        value_key = formula.lhs.sym
    end
    response_key = _long_column_selector(response, species, :species, :response, :species)
    grouping_terms = get(kwargs, :grouping, nothing)
    grouped = grouping_terms !== nothing || get(kwargs, :phylo, nothing) !== nothing
    legacy_unit = grouped && (response === nothing || unit isa AbstractVector)
    unit_selector = legacy_unit ? nothing : unit
    unit_selector isa Union{Nothing,Symbol,AbstractString} ||
        throw(ArgumentError("`unit` must name a column or be a grouping vector on a grouped fit."))
    unit_key = _long_column_selector(unit_selector, site, :site, :unit, :site)
    for key in (value_key, response_key, unit_key)
        haskey(cols, key) || throw(ArgumentError("column `$key` not found in long data"))
    end
    response_labels = getproperty(cols, response_key)
    unit_labels = getproperty(cols, unit_key)
    ycol = getproperty(cols, value_key)
    row_trials = nothing
    if paired
        hasproperty(cols, spec.other) || throw(ArgumentError("column `$(spec.other)` not found in long data"))
        length(cols[spec.other]) == length(ycol) ||
            throw(DimensionMismatch("The two binomial columns must have equal length."))
        y, N, mask = _wide_binomial_counts([spec], cols, length(ycol))
        other = cols[spec.other]
        any(i -> !ismissing(ycol[i]) && !ismissing(other[i]) && iszero(N[i]), eachindex(ycol)) &&
            throw(ArgumentError("cbind(successes, failures) in long data requires positive trials when both counts are measured."))
        ycol = vec(mask === nothing ? y : ifelse.(mask, y, missing))
        row_trials = vec(N)
    end
    censoring = get(kwargs, :censored, nothing)
    censor_column = censoring isa Union{Symbol,AbstractString}
    if censor_column
        family isa CensoredPoisson || throw(ArgumentError(
            "a censored column selector requires family = censored_poisson()"))
        hasproperty(cols, Symbol(censoring)) || throw(ArgumentError(
            "censor indicator column `$censoring` not found in long data"))
    end
    censor_flags = censor_column ? getproperty(cols, Symbol(censoring)) : nothing
    nrow = length(ycol)
    (length(response_labels) == nrow && length(unit_labels) == nrow) ||
        throw(DimensionMismatch("measurement, response label, and unit label columns must have equal length"))
    censor_column && length(censor_flags) != nrow && throw(DimensionMismatch(
        "the censor indicator column must have one entry per row of long data"))

    response_levels = sort(unique(response_labels))
    unit_levels = sort(unique(unit_labels))
    if legacy_unit && unit !== nothing
        kwargs = merge((; kwargs...), (; unit))
    elseif unit_selector !== nothing && grouping_terms isa Union{AbstractVector,Tuple} &&
           any(term -> term isa GroupingTerm && term.name in (:unit, :unit_obs), grouping_terms)
        # A column used for reshaping supplies model labels only for an explicit unit term.
        kwargs = merge((; kwargs...), (; unit = unit_levels))
    end
    p = length(response_levels); n = length(unit_levels)
    response_index = Dict(v => i for (i, v) in enumerate(response_levels))
    unit_index = Dict(v => j for (j, v) in enumerate(unit_levels))

    Y = Matrix{censor_column ? Union{Missing,eltype(ycol)} : eltype(ycol)}(undef, p, n)
    trials = paired ? Matrix{Int}(undef, p, n) : get(kwargs, :N, nothing)
    censored = censor_column ? falses(p, n) : nothing
    filled = falses(p, n)
    @inbounds for r in 1:nrow
        i = response_index[response_labels[r]]
        j = unit_index[unit_labels[r]]
        filled[i, j] && throw(ArgumentError(
            "duplicate (response, unit) = ($(response_labels[r]), $(unit_labels[r])) in long data"))
        Y[i, j] = ycol[r]
        paired && (trials[i, j] = row_trials[r])
        if censor_column && !ismissing(ycol[r])
            flag = censor_flags[r]
            if ismissing(flag)
                Y[i, j] = missing
            else
                flag isa Real && flag in (0, 1) || throw(ArgumentError(
                    "column `$censoring` must contain 0 or 1 for measured counts"))
                censored[i, j] = isone(flag)
            end
        end
        filled[i, j] = true
    end
    all(filled) || throw(ArgumentError(
        "long data is not a complete response-by-unit grid (every pair must be present; " *
        "missing-response handling is a separate capability)"))

    # Repeated terms in interactions share one site-level column. `unique`
    # preserves first occurrence, which keeps the formula's covariate order.
    syms = unique(_extract_formula_symbols(formula.rhs))
    site_data = if isempty(syms)
        NamedTuple()
    else
        vecs = map(syms) do cv
            haskey(cols, cv) || throw(ArgumentError("covariate `$cv` not found in long data"))
            col = getproperty(cols, cv)
            vals = Vector{eltype(col)}(undef, n)
            seen = falses(n)
            for r in 1:nrow
                j = unit_index[unit_labels[r]]
                if seen[j]
                    isequal(vals[j], col[r]) || throw(ArgumentError(
                        "covariate `$cv` is not constant within unit `$(unit_labels[r])` " *
                        "(a unit-level covariate must repeat identically across responses)"))
                else
                    vals[j] = col[r]; seen[j] = true
                end
            end
            vals
        end
        NamedTuple{Tuple(syms)}(Tuple(vecs))
    end

    prior_names = haskey(kwargs, :priors) || haskey(kwargs, :fixed_effect_priors) ||
        haskey(kwargs, :control)
    original_options = (; kwargs...)
    if prior_names && get(kwargs, :sources, nothing) === nothing && !haskey(kwargs, :response_names)
        kwargs = merge(original_options, (; response_names = String.(response_levels)))
    end
    censor_column && (kwargs = merge((; kwargs...), (; censored)))
    if retain_response && family isa Union{NegativeBinomial,NB1,Beta,Gamma}
        groups = _retained_dispersion_groups(family, get(kwargs, :disp_group, missing), p)
        kwargs = merge((; kwargs...), (; disp_group = groups))
    end
    if paired
        kwargs = merge((; kwargs...), NamedTuple{(trial_keyword,)}((trials,)))
        formula = FormulaTerm(Term(value_key), formula.rhs)
    end
    if retain_pervar && any(ismissing, Y)
        throw(ArgumentError("Retaining a per-variance Gaussian fit requires complete responses."))
    end
    row_order = keep_data ? sortperm(1:nrow; by = r -> (unit_labels[r], response_labels[r])) : nothing
    offset_column = nothing
    if retain_response && family isa Poisson && get(kwargs, :offset, nothing) !== nothing
        offset, offset_column = _retained_poisson_offset(kwargs[:offset], cols, Y, row_order)
        offset_column in (value_key, response_key, unit_key) &&
            throw(ArgumentError("The offset column must be distinct from the value, response and unit columns."))
        kwargs = merge((; kwargs...), (; offset))
    end
    if retain_response && family isa Poisson && get(kwargs, :weights, nothing) !== nothing
        weights = _retained_poisson_weights(kwargs[:weights], cols, Y, row_order)
        kwargs = merge((; kwargs...), (; weights))
    end
    fit = gllvm(formula, Y, site_data; family, K, contrasts, kwargs...)
    if fit isa ZiFit
        outcome_key = value_key
        if paired
            outcome_key = _RetainedBinomialOutcome(value_key, spec.other, spec.total)
        elseif family isa ZiBinomial
            other = first(name for name in (:failures, :trials, :total) if name ∉ (value_key, response_key))
            outcome_key = _RetainedBinomialOutcome(value_key, other, other !== :failures)
        end
        return _zi_with_training_grid(fit, Y, response_levels, unit_levels, unit_key;
                                     is_wide=false, response_column=response_key, outcome_key)
    end
    keep_data || return fit
    if retain_pervar
        design = _pervar_formula_design(formula.rhs, site_data, p, n; contrasts)
        return _RetainedGaussianPerVarFit(fit, Matrix{Float64}(Y), design,
                                         response_levels, unit_levels, deepcopy(formula))
    end
    if retain_response
        if family isa Binomial && trials !== nothing
            Y = ifelse.(trials .> 0, Y, missing)
        end
        outcome = paired ? _RetainedBinomialOutcome(value_key, spec.other, spec.total) : value_key
        return _RetainedResponseFit(fit, Y, unit_levels, response_levels, unit_key,
                                    response_key, row_order, report_missing, trials, outcome, offset_column)
    end

    replay = nothing
    if haskey(fit.pars, :prior_resolution) && get(original_options, :weights, nothing) === nothing
        options = (; family, K, response = response_key, unit = unit_key, contrasts,
                   keep_data, original_options...)
        saved_missing === nothing || (options = merge(options, (; missing = saved_missing)))
        replay = deepcopy((; formula, data = cols, options))
    end
    comparison = (; responses = collect(response_levels), units = collect(unit_levels),
                  response_key, unit_key, report_missing,
                  ordinary = !haskey(fit.pars, :prior_resolution) &&
                             isinf(get(original_options, :loading_ridge, Inf)) &&
                             get(original_options, :lambda_constraint, nothing) === nothing)
    return _retain_gaussian_frame(fit, formula, cols, row_order, response_key,
                                  site_data, contrasts, Y; replay, comparison)
end

# ===========================================================================
# Structured-term recognizer (core070 formula-recognizer-spec, §2 Steps 0-6)
#
# STATUS: SPEC + lane implementation only. Formula grammar changes are
# maintainer-approval-required to merge (AGENTS.md merge authority: "any ...
# formula grammar change"; see docs/dev-log/core070/formula-recognizer-spec.md
# and docs/dev-log/core070/formula-recognizer-impl-notes.md). Nothing below
# is wired into the public `gllvm(formula, ...)` front door, and none of it
# is authorized to reach `main` without Shinichi's explicit approval.
#
# StatsModels' `@formula` macro does not understand the R `lhs | group` bar
# sugar (`@formula(y ~ indep(0 + trait | g))` errors at macro-expansion —
# verified against StatsModels 0.7; `|` has no Term method). This recognizer
# therefore walks *raw, unevaluated* Julia `Expr` trees — e.g.
# `:(indep(0 + trait | g, common = true))` — rather than `@formula`-produced
# `FormulaTerm`s. Callers assemble those Exprs themselves (`Meta.parse` or
# `:(...)` quoting).
# ===========================================================================

const _STRUCTURED_TERM_KINDS = (:dep, :indep, :scalar,
    :kernel_indep, :kernel_dep, :kernel_scalar, :kernel_latent, :kernel_unique)

"""
    SourceTermSpec

Parsed, not-yet-materialized structured source term recognized from a raw
formula `Expr` by [`GLLVModels._recognize_source_term`](@ref). `kind` is one of
`:dep, :indep, :scalar, :kernel_indep, :kernel_dep, :kernel_scalar,
:kernel_latent, :kernel_unique`. `group` names the grouping column (the bar
RHS). `common`/`unique` are literal booleans, `nothing` when not applicable
to `kind`. `name` defaults to `:source` (non-kernel kinds) or `:kernel`
(kernel kinds). `K` carries the *raw, unresolved* kernel-matrix expression
for `kernel_*` kinds (`nothing` otherwise); `d` is the requested rank for
`kernel_latent` (`nothing` otherwise). Internal and not exported.
"""
struct SourceTermSpec
    kind::Symbol
    group::Symbol
    common::Union{Bool,Nothing}
    unique::Union{Bool,Nothing}
    name::Symbol
    K::Union{Nothing,Expr,Symbol,QuoteNode}
    d::Union{Nothing,Int,Symbol}
end

_is_structured_call(expr) = expr isa Expr && expr.head === :call &&
    !isempty(expr.args) && expr.args[1] isa Symbol && expr.args[1] in _STRUCTURED_TERM_KINDS

"""Port of R `.assert_no_augmented_lhs` (brms-sugar.R:2172-2215): the bar LHS
of a structured source term must be exactly `0 + trait` or `1`; anything else
(e.g. an augmented `1 + x | g`) aborts."""
function _assert_no_augmented_lhs(lhs, kind::Symbol)
    (lhs isa Integer && !(lhs isa Bool) && lhs == 1) && return nothing
    if lhs isa Expr && lhs.head === :call && length(lhs.args) == 3 &&
            lhs.args[1] === :+ && lhs.args[2] == 0 && lhs.args[3] === :trait
        return nothing
    end
    throw(ArgumentError("$(kind)(...) does not support an augmented random-effect " *
        "LHS (only `0 + trait | g` or `1 | g` are recognized); got `$lhs`"))
end

"""Port of R `.read_common_flag` / the kernel `unique=` gate
(brms-sugar.R:2464-2483, :3364-3372): the flag must be a literal `true`/
`false`, never an expression or symbol."""
function _read_literal_flag(expr, key::Symbol)
    expr isa Bool || throw(ArgumentError("`$key` must be a literal `true` or `false`"))
    return expr
end

_read_optional_flag(kwargs::AbstractDict, key::Symbol, default::Bool) =
    haskey(kwargs, key) ? _read_literal_flag(kwargs[key], key) : default

function _literal_symbol(expr, key::Symbol)
    expr isa Symbol && return expr
    expr isa QuoteNode && expr.value isa Symbol && return expr.value
    expr isa String && return Symbol(expr)
    throw(ArgumentError("`$key` must be a literal name"))
end

function _literal_positive_int(expr, key::Symbol)
    expr isa Integer && !(expr isa Bool) && expr > 0 && return Int(expr)
    throw(ArgumentError("`$key` must be a positive integer literal"))
end

function _structured_call_kwargs(args)
    kwargs = Dict{Symbol,Any}()
    for a in args
        (a isa Expr && a.head === :kw && length(a.args) == 2) ||
            throw(ArgumentError("structured term arguments after the bar formula must be named (key = value); got `$a`"))
        key = a.args[1]::Symbol
        haskey(kwargs, key) && throw(ArgumentError("duplicate keyword `$key`"))
        kwargs[key] = a.args[2]
    end
    return kwargs
end

function _reject_unknown_kwargs(kwargs::AbstractDict, allowed, kind::Symbol)
    extra = setdiff(keys(kwargs), allowed)
    isempty(extra) || throw(ArgumentError("$(kind)(...) does not accept keyword(s) " *
        join(sort(String.(collect(extra))), ", ")))
end

const _KERNEL_TERM_KINDS = (:kernel_indep, :kernel_dep, :kernel_scalar, :kernel_latent, :kernel_unique)

"""
    _recognize_source_term(expr::Expr) -> SourceTermSpec

Recognize one structured source term from a raw `Expr`. `dep(...)`,
`indep(...)`, and `scalar(...)` take an R-style bar formula as their first
argument (`dep(0 + trait | g)`, matching R signatures `dep(formula)` /
`indep(form, common=FALSE)`); the bar is split off here and validated. The
`kernel_*(...)` siblings instead take a **bare grouping symbol** as their
first argument (R signature `kernel_latent(unit, K, d=1, name="kernel",
unique=FALSE)` — kernel-keywords.R:55-57 — no bar). Throws `ArgumentError` on
an unrecognized shape, an augmented LHS, or a non-literal flag. This helper is
internal and not exported.
"""
function _recognize_source_term(expr::Expr)
    _is_structured_call(expr) || throw(ArgumentError("not a recognized structured source term: `$expr`"))
    kind = expr.args[1]::Symbol
    rest = expr.args[2:end]
    isempty(rest) && throw(ArgumentError("$(kind)(...) requires a grouping argument"))
    if kind in _KERNEL_TERM_KINDS
        group_expr = rest[1]
        group_expr isa Symbol || throw(ArgumentError("$(kind)(...) requires a bare grouping symbol as its first argument; got `$group_expr`"))
        kwargs = _structured_call_kwargs(rest[2:end])
        return _build_source_term_spec(kind, group_expr::Symbol, kwargs)
    end
    bar = rest[1]
    (bar isa Expr && bar.head === :call && length(bar.args) == 3 && bar.args[1] === :(|)) ||
        throw(ArgumentError("$(kind)(...) requires a `lhs | group` bar expression as its first argument"))
    lhs, group_expr = bar.args[2], bar.args[3]
    _assert_no_augmented_lhs(lhs, kind)
    group_expr isa Symbol || throw(ArgumentError("$(kind)(...) group must be a bare column symbol; got `$group_expr`"))
    group = group_expr::Symbol
    kwargs = _structured_call_kwargs(rest[2:end])
    return _build_source_term_spec(kind, group, kwargs)
end

function _build_source_term_spec(kind::Symbol, group::Symbol, kwargs::AbstractDict; quoted_rank=false)
    if kind === :dep
        _reject_unknown_kwargs(kwargs, (), kind)
        return SourceTermSpec(:dep, group, nothing, nothing, :source, nothing, nothing)
    elseif kind === :indep
        _reject_unknown_kwargs(kwargs, (:common,), kind)
        common = _read_optional_flag(kwargs, :common, false)
        return SourceTermSpec(:indep, group, common, nothing, :source, nothing, nothing)
    elseif kind === :scalar
        _reject_unknown_kwargs(kwargs, (), kind)
        _warn_scalar_deprecated_once()
        return SourceTermSpec(:scalar, group, true, nothing, :source, nothing, nothing)
    elseif kind in (:kernel_indep, :kernel_dep, :kernel_scalar, :kernel_latent, :kernel_unique)
        haskey(kwargs, :K) || throw(ArgumentError("$(kind)(...) requires a named `K` matrix"))
        K = kwargs[:K]
        name = haskey(kwargs, :name) ? _literal_symbol(kwargs[:name], :name) : :kernel
        if kind === :kernel_latent
            _reject_unknown_kwargs(kwargs, (:K, :d, :name, :unique), kind)
            unique = _read_optional_flag(kwargs, :unique, false)
            rank = get(kwargs, :d, 1)
            d = if quoted_rank && rank isa String && rank == "auto"
                :auto
            elseif quoted_rank && rank isa Integer && !(rank isa Bool) && rank == 0
                unique || throw(ArgumentError("rank zero requires unique=true"))
                0
            else
                _literal_positive_int(rank, :d)
            end
            return SourceTermSpec(:kernel_latent, group, nothing, unique, name, K, d)
        elseif kind === :kernel_indep
            _reject_unknown_kwargs(kwargs, (:K, :name, :common), kind)
            common = _read_optional_flag(kwargs, :common, false)
            return SourceTermSpec(:kernel_indep, group, common, nothing, name, K, nothing)
        elseif kind === :kernel_scalar
            _reject_unknown_kwargs(kwargs, (:K, :name), kind)
            return SourceTermSpec(:kernel_scalar, group, true, nothing, name, K, nothing)
        elseif kind === :kernel_dep
            _reject_unknown_kwargs(kwargs, (:K, :name), kind)
            return SourceTermSpec(:kernel_dep, group, nothing, nothing, name, K, nothing)
        else # :kernel_unique
            _reject_unknown_kwargs(kwargs, (:K, :name), kind)
            return SourceTermSpec(:kernel_unique, group, nothing, nothing, name, K, nothing)
        end
    end
    throw(ArgumentError("unrecognized structured term kind `$kind`"))
end

# One-shot deprecation warning mirroring R `.gllvmTMB_warn_scalar_family_deprecated`
# (brms-sugar.R:150-167, fired at :4170). Session-scoped, matching the R helper's
# once-per-session behaviour (no persistent option store on the Julia side).
const _SCALAR_DEPRECATION_WARNED = Ref(false)

function _warn_scalar_deprecated_once()
    if !_SCALAR_DEPRECATION_WARNED[]
        _SCALAR_DEPRECATION_WARNED[] = true
        @warn "scalar(...) is deprecated; use indep(..., common = true) instead"
    end
    return nothing
end

"""Port of the fit-multi.R exclusion-gate quartet (dep+latent same grouping
fit-multi.R:1642-1656; dep+unique :1657-1671; dep+indep :1672-1681;
indep+latent :1682-1695), generalized over this recognizer's kind vocabulary
(`kernel_indep`/`kernel_scalar` count as `indep`-family; `kernel_latent`
counts as `latent`; a `kernel_latent(unique=true)` term is the Julia
unique-folded analogue of R's separate `unique` term). Throws `ArgumentError`
naming both terms and the shared group on any forbidden pairing within one
grouping column. This helper is internal."""
function _check_source_term_exclusions(specs::Vector{SourceTermSpec})
    by_group = Dict{Symbol,Vector{Symbol}}()
    for s in specs
        push!(get!(by_group, s.group, Symbol[]), s.kind)
    end
    indep_family = (:indep, :scalar, :kernel_indep, :kernel_scalar)
    for (g, kinds) in by_group
        has_dep = :dep in kinds || :kernel_dep in kinds
        has_indep = any(k -> k in indep_family, kinds)
        has_latent = :kernel_latent in kinds
        has_unique = :kernel_unique in kinds ||
            any(s -> s.group === g && s.kind === :kernel_latent && s.unique === true, specs)
        has_dep && has_indep && throw(ArgumentError(
            "group `$g`: dep(...) and indep/scalar(...) on the same grouping are mutually exclusive (redundant covariance structure)"))
        has_dep && has_latent && throw(ArgumentError(
            "group `$g`: dep(...) and latent(...) (kernel_latent) on the same grouping are over-parameterised"))
        has_dep && has_unique && throw(ArgumentError(
            "group `$g`: dep(...) and a unique(-folded latent) term on the same grouping are mutually exclusive"))
        # indep + latent on one grouping is deliberately ALLOWED: it is the
        # diag + reduced-rank model (Sigma = K.*(LL') + diag), which the
        # frozen R oracle ACCEPTS (wave6-conversion6 receipt: the R fit for
        # indep + kernel_latent on `species` succeeded). The spec's original
        # Step-4 over-parameterisation guess contradicted the oracle and was
        # removed — observed oracle behavior is the contract.
    end
    return nothing
end

"""Resolve a recognized `K=` reference (a bare `Symbol`/`QuoteNode` captured
by [`GLLVModels._recognize_source_term`](@ref)) against `kernel_env` — a
`NamedTuple`/`Dict`-like environment supplied by the caller, mirroring R's
calling-environment lookup for `K=A`. Internal helper."""
function _resolve_kernel(K, kernel_env)
    key = K isa Symbol ? K :
          (K isa QuoteNode && K.value isa Symbol) ? K.value :
          throw(ArgumentError("K= must be a bare symbol naming a matrix in `kernel_env`; got `$K`"))
    env = kernel_env isa NamedTuple ? kernel_env : NamedTuple(kernel_env)
    haskey(env, key) || throw(ArgumentError("K=$key not found in kernel_env"))
    M = getproperty(env, key)
    M isa AbstractMatrix || throw(ArgumentError("K=$key must resolve to a matrix; got $(typeof(M))"))
    return M
end

"""
    _source_term_covariance(spec::SourceTermSpec, data; kernel_env=NamedTuple())
        -> SourceCovariance

Materialize a [`SourceCovariance`](@ref) (src/source_fit.jl) from a recognized
[`SourceTermSpec`](@ref). `data` supplies the grouping column named by
`spec.group`; its levels (sorted, matching `SourceCovariance(C; groups=...)`'s
one-based convention) define an identity/kernel covariance over the group
nodes with a one-hot projection built by unit row. `kernel_env` resolves
`K=` for `kernel_*` kinds. `:kernel_unique` has no standalone
`SourceCovariance` mode; use `kernel_latent(..., unique=true)` instead. This
helper is internal.
"""
function _source_term_covariance(spec::SourceTermSpec, data; kernel_env=NamedTuple())
    cols = Tables.columntable(data)
    haskey(cols, spec.group) || throw(ArgumentError("group column `$(spec.group)` not found in data"))
    gcol = getproperty(cols, spec.group)
    levels = sort(unique(gcol))
    level_index = Dict(v => i for (i, v) in enumerate(levels))
    ids = [level_index[v] for v in gcol]
    if spec.kind in (:indep, :dep, :scalar)
        C = Matrix{Float64}(I, length(levels), length(levels))
        mode = spec.kind === :dep ? :dep : :indep
        common = spec.kind === :scalar ? true : (spec.common === nothing ? false : spec.common)
        return mode === :dep ? SourceCovariance(C; groups=ids, name=spec.name, mode=:dep) :
            SourceCovariance(C; groups=ids, name=spec.name, mode=:indep, common=common)
    elseif spec.kind === :kernel_unique
        throw(ArgumentError("kernel_unique(...) has no standalone SourceCovariance mode; " *
            "fold it via kernel_latent(..., unique=true) (formula-recognizer-spec.md §1.4)"))
    else
        K = _resolve_kernel(spec.K, kernel_env)
        size(K, 1) == length(levels) || throw(DimensionMismatch(
            "$(spec.kind)(...) K has $(size(K,1)) rows but group `$(spec.group)` has $(length(levels)) levels"))
        if spec.kind === :kernel_latent
            return _kernel_latent_source(spec, K, ids)
        elseif spec.kind === :kernel_indep
            common = spec.common === nothing ? false : spec.common
            return SourceCovariance(K; groups=ids, name=spec.name, mode=:indep, common=common)
        elseif spec.kind === :kernel_scalar
            return SourceCovariance(K; groups=ids, name=spec.name, mode=:indep, common=true)
        else # :kernel_dep
            return SourceCovariance(K; groups=ids, name=spec.name, mode=:dep)
        end
    end
end

function _kernel_latent_source(spec::SourceTermSpec, K, groups)
    automatic = spec.d === :auto
    unique = spec.unique === true
    source = spec.d === 0 ?
        SourceCovariance(K; groups, name=spec.name, mode=:indep) :
        SourceCovariance(K; groups, name=spec.name, rank=automatic ? 1 : spec.d, unique)
    return automatic ? auto_rank(source) : source
end

"""
    _fit_gaussian_structured_sources(Y, data, term_exprs; kernel_env=NamedTuple(), kwargs...)

Internal recognizer entry point: recognizes each raw structured-term `Expr` in `term_exprs` against
`data`, runs the Step 4 mutual-exclusion gates over the full set, materializes
their `SourceCovariance`s, and fits them via [`fit_gaussian_sources`](@ref).
**Not wired into the public `gllvm(formula, ...)` front door** — StatsModels'
`@formula` macro does not parse the `lhs | group` bar syntax these terms use
(see module header note above); surface integration is a separate grammar
extension. `kwargs` forward to `fit_gaussian_sources` (e.g. `X`,
`sigma_eps_fixed`, `start`). Not exported.
"""
function _fit_gaussian_structured_sources(Y::AbstractMatrix{<:Real}, data, term_exprs;
        kernel_env=NamedTuple(), kwargs...)
    specs = SourceTermSpec[_recognize_source_term(e) for e in term_exprs]
    _check_source_term_exclusions(specs)
    sources = SourceCovariance[_source_term_covariance(s, data; kernel_env=kernel_env) for s in specs]
    return fit_gaussian_sources(Y; sources=sources, kwargs...)
end

"""
    fit_gaussian_structured(Y, data; structure::Vector{Expr}, family=Normal(),
                             kernel_env=NamedTuple(), kwargs...)

Public entry point for the structured-term source grammar:
exposes the recognizers driven by `_fit_gaussian_structured_sources` through an
explicit `structure=` keyword, **not** a macro. This is a thin, documented
wrapper — it runs exactly the same recognizer/gate/fit pipeline as the internal
function: parse each `Expr` in `structure` with [`_recognize_source_term`](@ref),
run the Step-4 mutual-exclusion gates via [`_check_source_term_exclusions`](@ref),
materialize each spec's [`SourceCovariance`](@ref) via [`_source_term_covariance`](@ref),
and fit with [`fit_gaussian_sources`](@ref). Every named error raised inside that
pipeline (augmented-LHS rejection, non-literal flag rejection, unknown term name,
mutual-exclusion violations, PD-strictness on kernel matrices, ...) surfaces
unchanged through this wrapper.

# Why `Expr`, not `@formula`

StatsModels' `@formula` macro parses its right-hand side into `Term`s at
macro-expansion time and rejects the `lhs | group` bar syntax these structured
terms use (`indep(0 + trait | g)`, `dep(1 | grp)`, `kernel_latent(g, K=K, d=2)`,
...) before any GLLVModels code ever runs — the macro has no hook to recognize a
`|`-headed call as anything but a parse error. Passing raw, unevaluated `Expr`s
via `structure=` sidesteps `@formula` entirely: each `Expr` is quoted by the
caller with `:(...)` and walked by GLLVModels's own recognizer, so the grammar can
support the bar syntax without teaching StatsModels a new dialect. A macro
front door that lets users write `structure(indep(0 + trait | g))` directly
(instead of quoting) is a separate, later grammar decision — this wrapper does
not attempt it.

# Family support

Gaussian only, for now: `family` must be `Normal()` (`Distributions.Normal`),
matching every fitter this wrapper delegates to (`fit_gaussian_sources`, which
takes no `family` argument at all). Any other `family` value throws a named
`ArgumentError` rather than silently ignoring it.

# Arguments

- `Y::AbstractMatrix{<:Real}`: `p × n` response matrix (species × units).
- `data`: a Tables.jl-compatible table (or `NamedTuple` of vectors) holding the
  grouping columns referenced inside `structure`.
- `structure::Vector{Expr}`: one or more raw, quoted structured-term calls —
  `indep(...)`, `dep(...)`, `scalar(...)`, `kernel_indep(...)`,
  `kernel_scalar(...)`, `kernel_dep(...)`, or `kernel_latent(...)`.
- `family`: response family; only `Normal()` is accepted (default).
- `kernel_env=NamedTuple()`: named kernel matrices referenced by
  `kernel_*(...)` terms' `K=` keyword (e.g. `(K = phylogenetic_kernel,)`).
- `kwargs...`: forwarded to [`fit_gaussian_sources`](@ref) (e.g. `X`,
  `sigma_eps_fixed`, `start`, `g_tol`, `iterations`).

# Example

```jldoctest
julia> using GLLVModels, Random, LinearAlgebra

julia> rng = MersenneTwister(70100); p, n = 3, 24;

julia> g = repeat(1:6; inner = 4); data = (g = g,);

julia> Y = randn(rng, p, n) .+ [1.0, -0.5, 0.2];

julia> L = randn(rng, 6, 6); K = L * L' + 6.0 * Matrix(I, 6, 6);

julia> kernel_env = (K = K,);

julia> fit = fit_gaussian_structured(Y, data;
           structure = [:(indep(0 + trait | g)), :(kernel_latent(g, K = K, d = 1, name = "k1"))],
           kernel_env = kernel_env, sigma_eps_fixed = 0.5, g_tol = 1e-7);

julia> isfinite(fit.loglik)
true
```

See also [`_fit_gaussian_structured_sources`](@ref) (the internal function this
wraps), [`SourceCovariance`](@ref), [`fit_gaussian_sources`](@ref).

This is a direct matrix-and-data interface. It is not currently called by
`gllvm(formula, ...)`; use the documented `structure=` form shown above.
"""
function fit_gaussian_structured(Y::AbstractMatrix{<:Real}, data;
        structure::Vector{Expr}, family::Distribution=Normal(),
        kernel_env=NamedTuple(), kwargs...)
    family isa Normal || throw(ArgumentError(
        "fit_gaussian_structured supports family=Normal() only; got $(family)"))
    return _fit_gaussian_structured_sources(Y, data, structure; kernel_env=kernel_env, kwargs...)
end

function _check_animal_rank_covariance(source, ordinary)
    projected = source.projection * source.covariance * source.projection'
    grouping = ordinary.projection * ordinary.projection'
    # Rescale before taking the Frobenius norm to keep it in range.
    scale = maximum(abs, projected)
    scale > 0 || throw(ArgumentError("automatic animal rank selection requires nonzero observed animal covariance"))
    scaled = projected ./ scale
    distance = norm(scaled / norm(scaled) - grouping / norm(grouping))
    distance <= 1e-10 && throw(ArgumentError(
        "automatic animal rank selection requires distinct animal and ordinary group covariance"))
    return nothing
end

"""
    gllvm(formula::Expr, Y, data; kernel_env, kernel_labels, return_selection=false, kwargs...)

Fit trait intercepts with a quoted R-style formula containing one
`phylo_latent` or `animal_latent` source and one ordinary `latent` source
on the same group. Supply a fixed phylogenetic covariance through `vcv = K`
or a fixed animal relationship matrix through `A = K` in the term, with
`kernel_env = (K = K,)` and `kernel_labels` in matrix row order.
With complete Gaussian responses, a quoted formula can also contain a
single `phylo_indep`, `phylo_dep`, `animal_indep`, or `animal_dep` term.
Each can pair with ordinary `latent` when the relatedness and ordinary
covariances can be distinguished. Numeric `d` fixes the ordinary rank,
and `d = "auto"` selects it. Supply `ranks=(tip=0:1,)` or a one-entry
positional tuple to restrict that search.

Numeric `d` fixes a rank. The phylogenetic pair also accepts `d = "auto"`.
For an animal pair, automatic rank selection compares BIC on complete
Gaussian identity-link responses. Supply a positive fixed `sigma_eps_fixed`
for one measurement per group. With repeated measurements, omit it to estimate
a common residual SD. Gaussian–NB2 responses, optionally with Gamma traits,
support BIC and `criterion=:blocked_cv` with repeated measured Gaussian
responses, an estimated Gaussian residual SD, and trait-specific variances
on both terms. For blocked CV, supply `folds` that hold out whole groups.
Represent unmeasured cells as `missing` in these mixtures. Use
`0 + trait | group` in both terms.
The relationship matrix must distinguish the animal and ordinary covariance
over the observed groups. The animal scale is fixed at `rho=1`.
Fixed ranks use the same covariance-coordinate limits
as `select_lv`. The formula supplies the intercept design and covariance
sources. Gaussian fits with an observation-level diagonal source that
confounds the residual variance require a positive `sigma_eps_fixed`.
Complete Gaussian responses at fixed ranks use the direct Gaussian source
fitter. Other supported responses at fixed ranks use the structured
selector with a single candidate. Automatic selection uses the same selector.

A quoted Gaussian identity-link formula can also contain two
`kernel_latent(group, K=K, name="source", d=1, unique=true)` terms on the
same grouping with distinct names. Resolve both matrices through
`kernel_env` and give their common row order in `kernel_labels`. Supply a
positive fixed `sigma_eps_fixed`. Mark terms with `d = "auto"` and pass
name-keyed `ranks` to select ranks. For blocked CV, supply `folds` in
measurement order and use `return_selection=true` to inspect the fold
scores and failures. With one measurement per group, positive candidate
ranks, and trait-specific variances on both kernels, `gaussian_restarts=true`
uses the same bounded training restarts as the source selector. A positive
numeric companion rank can remain fixed while the other term is searched.
"""
function gllvm(formula::Expr, Y::AbstractMatrix, data;
               kernel_env=NamedTuple(), kernel_labels,
               family=Normal(), return_selection::Bool=false, kwargs...)
    for keyword in (:sources, :X)
        haskey(kwargs, keyword) && throw(ArgumentError(
            "the quoted formula determines $keyword; remove that keyword"))
    end
    size(Y, 1) > 0 && size(Y, 2) >= 2 ||
        throw(ArgumentError("quoted formula fitting needs at least one trait and two units"))
    Meta.isexpr(formula, :call, 3) && formula.args[1] === :~ &&
        formula.args[2] isa Symbol ||
        throw(ArgumentError("use a quoted formula of the form y ~ 1 + structured terms"))
    rhs = formula.args[3]
    function additive_terms(expr)
        Meta.isexpr(expr, :call) && first(expr.args) === :+ ||
            return [expr]
        return reduce(vcat, additive_terms.(expr.args[2:end]))
    end
    terms = additive_terms(rhs)
    count(==(1), terms) == 1 ||
        throw(ArgumentError("the quoted formula requires one explicit intercept"))
    model_terms = filter(!=(1), terms)
    kernel_pair = length(model_terms) == 2 &&
        all(t -> Meta.isexpr(t, :call) && first(t.args) === :kernel_latent, model_terms)
    if kernel_pair
        family isa Normal || throw(ArgumentError("quoted kernel_latent pairs require Gaussian responses"))
        sigma = get(kwargs, :sigma_eps_fixed, nothing)
        sigma === nothing && throw(ArgumentError("quoted kernel_latent pairs require a positive sigma_eps_fixed"))
        _source_fixed_sigma(sigma)
    end
    cols = Tables.columntable(data)
    labels = collect(kernel_labels)
    all(x -> !ismissing(x) && !(x isa AbstractFloat && isnan(x)), labels) &&
        allunique(labels) || throw(ArgumentError("kernel_labels must be distinct and nonmissing"))
    label_index = Dict(label => i for (i, label) in enumerate(labels))
    sources = _RankSourceSpec[]
    group_name = nothing
    animal_rho = nothing
    fixed_covariance_terms = (:animal_indep, :animal_dep, :phylo_indep, :phylo_dep)
    for term in model_terms
        Meta.isexpr(term, :call) && length(term.args) >= 2 ||
            throw(ArgumentError("quoted formulas require a relatedness or latent covariance term"))
        kind, group = term.args[1:2]
        (kernel_pair || kind in (:phylo_latent, :animal_latent, :latent, fixed_covariance_terms...)) ||
            throw(ArgumentError("unsupported quoted formula term: $kind"))
        if Meta.isexpr(group, :call, 3) && group.args[1] === :|
            group.args[2] in (1, :(0 + trait)) ||
                throw(ArgumentError("use 1 or 0 + trait on the left of the group bar"))
            group = group.args[3]
        end
        group isa Symbol && haskey(cols, group) ||
            throw(ArgumentError("missing grouping column $group"))
        group_name === nothing && (group_name = group)
        group == group_name || throw(ArgumentError("both terms must share a grouping column"))
        observations = getproperty(cols, group)
        length(observations) == size(Y, 2) ||
            throw(DimensionMismatch("Y columns must match grouping observations"))
        all(label -> haskey(label_index, label), observations) ||
            throw(ArgumentError("kernel_labels must cover every observed group"))
        groups = [label_index[label] for label in observations]
        options = _structured_call_kwargs(term.args[3:end])
        if kernel_pair
            spec = _build_source_term_spec(kind, group, options; quoted_rank=true)
            C = _resolve_kernel(spec.K, kernel_env)
            size(C) == (length(labels), length(labels)) ||
                throw(DimensionMismatch("kernel_labels must match the structured covariance dimensions"))
            push!(sources, _kernel_latent_source(spec, C, groups))
            continue
        end
        matrix_key = kind in (:phylo_latent, :phylo_indep, :phylo_dep) ? :vcv :
                     kind in (:animal_latent, :animal_indep, :animal_dep) ? :A : nothing
        if kind in fixed_covariance_terms
            family isa Normal || throw(ArgumentError("fixed covariance formula terms require Gaussian responses"))
            mode = kind in (:animal_indep, :phylo_indep) ? :indep : :dep
            allowed = mode === :indep ? (matrix_key, :common) : (matrix_key,)
            _reject_unknown_kwargs(options, allowed, kind)
            common = _read_optional_flag(options, :common, false)
            C = _resolve_kernel(get(options, matrix_key, nothing), kernel_env)
            size(C) == (length(labels), length(labels)) ||
                throw(DimensionMismatch("kernel_labels must match the structured covariance dimensions"))
            name = matrix_key === :A ? :animal : :phy
            push!(sources, SourceCovariance(C; groups, name, mode, common))
            continue
        end
        ordinary = matrix_key === nothing
        allowed = ordinary ? (:d, :unique) : (:d, matrix_key, :unique)
        if kind === :animal_latent
            allowed = (allowed..., :rho)
            haskey(options, :rho) && (animal_rho = Some(options[:rho]))
        end
        _reject_unknown_kwargs(options, allowed, kind)
        unique = _read_optional_flag(options, :unique, ordinary)
        rank = get(options, :d, 1)
        automatic = rank isa String && rank == "auto"
        if !automatic
            rank isa Integer && !(rank isa Bool) && 0 <= rank <= size(Y, 1) ||
                throw(ArgumentError("d must be a rank from zero through the trait count, or \"auto\""))
            rank == 0 && !unique &&
                throw(ArgumentError("rank zero requires unique=true"))
        end
        C = ordinary ? Matrix{Float64}(I, length(labels), length(labels)) :
            _resolve_kernel(get(options, matrix_key, nothing), kernel_env)
        size(C) == (length(labels), length(labels)) ||
            throw(DimensionMismatch("kernel_labels must match the structured covariance dimensions"))
        name = ordinary ? :tip : kind === :phylo_latent ? :phy : :animal
        source = rank == 0 || automatic && unique ?
            SourceCovariance(C; groups, name, mode=:indep) :
            SourceCovariance(C; groups, name, rank=automatic ? 1 : rank, unique)
        push!(sources, automatic ? auto_rank(source) : source)
    end
    base_sources = [s isa _AutoRankSource ? s.source : s for s in sources]
    names = Set(s.name for s in base_sources)
    single_fixed = length(sources) == 1 && first(model_terms).args[1] in fixed_covariance_terms
    kernel_pair && length(names) != 2 &&
        throw(ArgumentError("the two kernel_latent terms require distinct names"))
    (kernel_pair || single_fixed || length(sources) == 2 && (names == Set((:phy, :tip)) || names == Set((:animal, :tip)))) ||
        throw(ArgumentError("provide one fixed relatedness term, or pair one relatedness term with one latent term"))
    has_fixed_covariance = any(t -> t.args[1] in fixed_covariance_terms, model_terms)
    if has_fixed_covariance
        all(y -> y isa Real && isfinite(y), Y) && get(kwargs, :mask, nothing) === nothing ||
            throw(ArgumentError("fixed relatedness formulas require complete Gaussian responses"))
        kwargs = Base.structdiff((; kwargs...), NamedTuple{(:mask,)})
    end
    if has_fixed_covariance && :tip in names
        related = only(s for s in base_sources if s.name !== :tip)
        ordinary = only(s for s in base_sources if s.name === :tip)
        projected = related.projection * related.covariance * related.projection'
        grouping = ordinary.projection * ordinary.projection'
        scale = maximum(abs, projected)
        scale > 0 || throw(ArgumentError("the relatedness term must have nonzero observed covariance"))
        scaled = projected ./ scale
        distance = norm(scaled / norm(scaled) - grouping / norm(grouping))
        distance > 1e-10 || throw(ArgumentError(
            "the relatedness and ordinary group covariance must be distinct over the observed groups"))
    end
    resolved = SourceCovariance[s for s in sources if s isa SourceCovariance]
    fixed = Dict(s.name => [s.rank] for s in resolved if s.mode !== :dep)
    isempty(fixed) || _structured_rank_grid(resolved, fixed, size(Y, 1))
    automatic = length(resolved) != length(sources)
    if automatic && has_fixed_covariance
        choices = get(kwargs, :ranks, nothing)
        if choices isa Tuple || choices isa AbstractVector
            length(choices) == 1 || throw(ArgumentError("supply candidates for the ordinary latent term only"))
            kwargs = merge((; kwargs...), (; ranks=(tip=only(choices),)))
        elseif choices isa NamedTuple || choices isa AbstractDict
            Set(keys(choices)) == Set((:tip,)) ||
                throw(ArgumentError("supply candidates for the ordinary latent term only"))
        end
    elseif has_fixed_covariance
        (return_selection || haskey(kwargs, :criterion)) && throw(ArgumentError(
            "rank selection options require an automatic latent term in a fixed relatedness formula"))
        eltype(Y) <: Real || (Y = Matrix{Float64}(Y))
    end
    if family isa Normal && haskey(kwargs, :link)
        kwargs[:link] isa Union{Nothing,IdentityLink} ||
            throw(ArgumentError("quoted Gaussian formulas require an identity link"))
        # Gaussian source fitters already use the identity link.
        kwargs = Base.structdiff((; kwargs...), NamedTuple{(:link,)})
    end
    if !kernel_pair && automatic && :animal in names
        rho = something(animal_rho, 1)
        rho isa Real && !(rho isa Bool) && rho == 1 ||
            throw(ArgumentError("automatic animal rank selection requires rho=1"))
        gaussian = family isa Normal
        gaussian_nb2 = family isa AbstractVector && length(family) == size(Y, 1) &&
            all(f -> f isa Union{Normal,Gamma,NegativeBinomial}, family) &&
            any(f -> f isa Normal, family) && any(f -> f isa NegativeBinomial, family)
        (gaussian || gaussian_nb2) && eltype(Y) <: Union{Missing,Real} &&
            all(y -> (y isa Real && isfinite(y)) || (gaussian_nb2 && ismissing(y)), Y) &&
            get(kwargs, :mask, nothing) === nothing ||
            throw(ArgumentError("automatic animal rank selection requires complete Gaussian responses or Gaussian–NB2 responses, optionally with Gamma traits, with missing cells represented by missing"))
        get(kwargs, :link, nothing) === nothing ||
            throw(ArgumentError("automatic animal rank selection uses Gaussian identity and Gamma/NB2 log links"))
        all(t -> Meta.isexpr(t.args[2], :call, 3) && t.args[2].args[1] === :| &&
                 t.args[2].args[2] == :(0 + trait), model_terms) ||
            throw(ArgumentError("automatic animal rank selection requires 0 + trait | group in both terms"))
        criterion = get(kwargs, :criterion, :bic)
        (criterion === :bic || gaussian_nb2 && criterion === :blocked_cv) ||
            throw(ArgumentError("automatic animal rank selection supports BIC, or blocked CV for Gaussian–NB2 mixtures with optional Gamma traits"))
        animal = only(s for s in base_sources if s.name === :animal)
        ordinary = only(s for s in base_sources if s.name === :tip)
        site_groups = _shared_rank_groups((animal, ordinary))
        site_groups === nothing &&
            throw(ArgumentError("automatic animal rank selection requires at least two observed groups"))
        supplied_groups = get(kwargs, :site_groups, nothing)
        if supplied_groups !== nothing
            supplied_groups isa AbstractVector && length(supplied_groups) == length(site_groups) &&
                all(_valid_structured_group_label, supplied_groups) &&
                indexin(supplied_groups, unique(supplied_groups)) == site_groups ||
                throw(ArgumentError("site_groups must match the grouping partition in the formula"))
        end
        sigma = get(kwargs, :sigma_eps_fixed, nothing)
        if gaussian_nb2
            all(s -> s.mode === :indep || s.unique, (animal, ordinary)) ||
                throw(ArgumentError("mixed animal rank selection requires trait-specific variances on both terms"))
            repeated_gaussian = any(i -> family[i] isa Normal &&
                !allunique(site_groups[.!ismissing.(view(Y, i, :))]), axes(Y, 1))
            repeated_gaussian && sigma === nothing ||
                throw(ArgumentError("mixed animal rank selection requires repeated measured Gaussian responses and an estimated Gaussian residual SD"))
        elseif sigma === nothing
            allunique(site_groups) &&
                throw(ArgumentError("supply a positive sigma_eps_fixed when each group has one measurement"))
        else
            _source_fixed_sigma(sigma)
        end
        _check_animal_rank_covariance(animal, ordinary)
        kwargs = Base.structdiff((; kwargs...), NamedTuple{(:site_groups,)})
        return fit_gllvm(Y, sources; family, return_selection, site_groups, kwargs...)
    end
    animal_rho === nothing ||
        throw(ArgumentError("animal_latent(...) does not accept keyword(s) rho with numeric ranks"))
    kernel_pair && !automatic && get(kwargs, :gaussian_restarts, false) &&
        throw(ArgumentError("gaussian_restarts requires automatic kernel ranks"))
    !automatic && haskey(kwargs, :ranks) &&
        throw(ArgumentError("numeric formula ranks are fixed; omit ranks"))
    if family isa Normal && get(kwargs, :sigma_eps_fixed, nothing) === nothing
        ntraits = size(Y, 1)
        check_sources = resolved
        if automatic
            baseline, choices = _normalize_rank_search(sources, get(kwargs, :ranks, nothing),
                ntraits, something(get(kwargs, :max_candidates, nothing), 100))
            _structured_rank_grid(baseline, choices, ntraits)
            # The shared residual alias is monotone in rank for each source.
            # The largest requested rank therefore checks the entire grid.
            largest = Dict(name => maximum(ranks) for (name, ranks) in pairs(choices))
            check_sources = _structured_candidate_sources(baseline, largest)
        end
        aliased = findfirst(s -> _source_aliases_shared_residual(s, ntraits), check_sources)
        aliased === nothing || throw(ArgumentError(
            "Gaussian residual variance is confounded with source $(check_sources[aliased].name); supply sigma_eps_fixed"))
    end
    automatic && return fit_gllvm(Y, sources; family, return_selection, kwargs...)
    if family isa Normal && eltype(Y) <: Real && !return_selection &&
            !any(key -> haskey(kwargs, key), (:mask, :criterion))
        if kernel_pair && get(kwargs, :gaussian_restarts, nothing) === false
            kwargs = Base.structdiff((; kwargs...), NamedTuple{(:gaussian_restarts,)})
        end
        return fit_gaussian_sources(Y; sources=resolved, kwargs...)
    end
    any(s -> s.mode === :dep, resolved) && throw(ArgumentError(
        "fixed dependent formulas require the dense Gaussian fit path"))
    ranks = Tuple(s.rank for s in resolved)
    return fit_gllvm(Y, resolved; family, ranks, return_selection, kwargs...)
end
