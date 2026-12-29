struct _FormulaCOMPoissonFit{S} <: StatsAPI.StatisticalModel
    fit::_COMPoissonRankSourcesFit
    response_names::Vector{String}
    select_lv::S
end

coef(fit::_FormulaCOMPoissonFit) = _GaussianNamedVector(copy(coef(fit.fit)), copy(fit.response_names))
StatsAPI.coefnames(fit::_FormulaCOMPoissonFit) = copy(fit.response_names)
loglikelihood(fit::_FormulaCOMPoissonFit) = loglikelihood(fit.fit)
nobs(fit::_FormulaCOMPoissonFit) = nobs(fit.fit)
dof(::_FormulaCOMPoissonFit) = missing
StatsAPI.aic(::_FormulaCOMPoissonFit) = missing
StatsAPI.bic(::_FormulaCOMPoissonFit) = missing

struct _COMPoissonRankSelectionError{S} <: Exception
    rank_selection::S
end

function Base.showerror(io::IO, err::_COMPoissonRankSelectionError)
    print(io, "COM-Poisson rank selection returned no fit. Inspect rank_selection for the candidate diagnostics.")
end

function _fit_compoisson_formula(formula, data; rank_candidates=nothing, rank_criterion=nothing,
                                 rank_folds=nothing, kwargs...)
    ranks = rank_candidates
    selection = _select_compoisson_formula(formula, data; ranks, criterion=rank_criterion,
                                           folds=rank_folds, kwargs...)
    selection.best !== nothing && selection.best.fit !== nothing ||
        throw(_COMPoissonRankSelectionError(selection))
    return selection.best.fit
end

function _compoisson_formula_ranks(ranks, specs)
    selectable = [spec.name for spec in specs if spec.kind === :kernel_latent]
    if ranks isa Tuple || ranks isa AbstractVector
        length(ranks) == length(selectable) ||
            throw(ArgumentError("supply one positional rank vector per kernel_latent term"))
        ranks = NamedTuple{Tuple(selectable)}(Tuple(ranks))
    end
    ranks isa Union{NamedTuple,AbstractDict} && !isempty(ranks) ||
        throw(ArgumentError("supply candidate ranks for at least one named kernel_latent term"))
    reserved = (:status, :message, :loglik, :npar, :nobs, :aic, :bic, :bic_sites, :blocked_cv)
    normalized = Dict{Symbol,Vector{Int}}()
    for (name, values) in pairs(ranks)
        name isa Union{Symbol,AbstractString} || throw(ArgumentError("rank candidates must use source names"))
        key = Symbol(name)
        key in selectable && !(key in reserved) && !haskey(normalized, key) ||
            throw(ArgumentError("invalid candidate source name: $name"))
        candidates = values isa Real ? [values] : values
        candidates isa AbstractVector && !isempty(candidates) && allunique(candidates) &&
            all(x -> x isa Real && !(x isa Bool) && (x == 0 || x == 1), candidates) ||
            throw(ArgumentError("ranks for $name must be distinct values of zero or one"))
        normalized[key] = Int.(candidates)
    end
    return normalized
end

function _compoisson_formula_terms(rhs)
    Meta.isexpr(rhs, :call) && first(rhs.args) === :+ || return [rhs]
    return reduce(vcat, _compoisson_formula_terms.(rhs.args[2:end]))
end

function _select_compoisson_formula(formula, data; ranks, criterion, folds=nothing, unit=nothing,
                                    kernel_env=NamedTuple(), kernel_labels=nothing,
                                    max_candidates=nothing, tie_atol=1e-8,
                                    cluster=nothing, missing=miss_control(), silent::Bool=false)
    criterion isa Union{Symbol,AbstractString} && Symbol(criterion) === :blocked_cv ||
        throw(ArgumentError("COM-Poisson rank selection requires criterion = :blocked_cv"))
    missing isa MissControl && missing.response == "drop" && missing.predictor == "fail" &&
        missing.engine == "laplace" ||
        throw(ArgumentError("COM-Poisson rank selection uses the default missing-data policy"))
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        throw(ArgumentError("supply a quoted wide formula with responses(...)"))
    _, lhs, rhs = formula.args
    Meta.isexpr(lhs, :call) && first(lhs.args) in (:responses, :traits) &&
        all(x -> x isa Symbol, lhs.args[2:end]) ||
        throw(ArgumentError("list the count columns by name in responses(...)"))
    response_specs, _, _, _ = _wide_latent_terms(Expr(:call, :~, lhs, 1), Normal())
    response_keys = [spec.success for spec in response_specs]

    terms = filter(!=(1), _compoisson_formula_terms(rhs))
    length(terms) == 2 && all(t -> Meta.isexpr(t, :call) &&
        first(t.args) in (:kernel_latent, :kernel_indep), terms) ||
        throw(ArgumentError("COM-Poisson rank selection requires two fixed named kernels and response intercepts"))
    specs = map(terms) do term
        spec, rho = _quoted_kernel_spec(term)
        isone(rho) && (spec.kind === :kernel_indep ? spec.common !== true :
                        spec.unique === true && spec.d == 1) ||
            throw(ArgumentError("use unattenuated kernels with response-specific variances and ranks zero or one"))
        return spec
    end
    allunique(spec.name for spec in specs) || throw(ArgumentError("the two kernel names must be distinct"))
    if kernel_labels isa NamedTuple
        all(name -> any(spec -> spec.name === name, specs), keys(kernel_labels)) ||
            throw(ArgumentError("kernel_labels names must appear in the formula"))
    end
    normalized = _compoisson_formula_ranks(ranks, specs)
    columns = Tables.columntable(data)
    unit isa Union{Nothing,Symbol,AbstractString} || throw(ArgumentError("unit must name a data column"))
    unit_key = unit === nothing ? first(specs).group : Symbol(unit)
    unit_key in response_keys && throw(ArgumentError("unit cannot also be a response column"))
    all(s -> s.group === unit_key, specs) && (cluster === nothing || Symbol(cluster) === unit_key) ||
        throw(ArgumentError("both kernels must use the same unit grouping"))
    all(key -> haskey(columns, key), [unit_key; response_keys]) ||
        throw(ArgumentError("data is missing a unit or response column named in the formula"))
    units = getproperty(columns, unit_key)
    all(x -> _valid_structured_group_label(x) && !isempty(string(x)), units) ||
        throw(ArgumentError("supply a nonmissing unit label for every measurement row"))
    folds isa AbstractVector && length(folds) == length(units) ||
        throw(ArgumentError("supply one blocked-CV fold label per input row"))
    Y = stack((map(x -> _compoisson_measured_count(x, key), columns[key]) for key in response_keys); dims=1)
    sources = map(specs) do spec
        labels = kernel_labels isa NamedTuple ? get(kernel_labels, spec.name, nothing) : kernel_labels
        _quoted_kernel_source(spec, 1, units, kernel_env, labels)
    end

    selection = select_lv(Y, sources; ranks=normalized, criterion=:blocked_cv,
                          family=COMPoisson(), site_groups=units, folds, max_candidates, tie_atol)
    (selection.best === nothing || selection.best.fit === nothing) && return selection
    best = Base.structdiff(selection.best, NamedTuple{(:fit,)})
    report = (; selection..., best)
    fit = _FormulaCOMPoissonFit(selection.best.fit, string.(response_keys), report)
    return (; selection..., best=(; best..., fit))
end

_compoisson_measured_count(x::Missing, _) = missing
function _compoisson_measured_count(x, key)
    x isa Real && isfinite(x) ||
        throw(ArgumentError("column `$key` must contain finite counts or missing values"))
    return _wide_whole_count(x, key)
end
