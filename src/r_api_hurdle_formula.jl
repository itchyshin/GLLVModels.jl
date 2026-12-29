"""
    hurdle_poisson()

Select a Bernoulli occurrence model with logit link and a zero-truncated
Poisson model for positive counts. Returns the existing `HurdlePoisson()`
marker. Structured formulas support named covariance ranks.
"""
hurdle_poisson() = HurdlePoisson()

"""
    hurdle_nbinom2()

Select a Bernoulli occurrence model with logit link and a zero-truncated
NB2 model for positive counts. Returns the existing `HurdleNB()` marker.
Structured rank fits estimate a separate count size per response.
"""
hurdle_nbinom2() = HurdleNB()

struct _FormulaHurdleRankFit{F<:_HurdleRankSourcesFit,S} <: StatsAPI.StatisticalModel
    fit::F
    response_names::Vector{String}
    select_lv::S
    n_groups::Int
end

loglikelihood(fit::_FormulaHurdleRankFit) = loglikelihood(fit.fit)
nobs(fit::_FormulaHurdleRankFit) = nobs(fit.fit)
dof(fit::_FormulaHurdleRankFit) = dof(fit.fit)

export family

"""
    family(fit)

Return the family and link names stored by the fitted hurdle model.
Links are ordered as occurrence then positive response. For hurdle Beta,
the two family names are reported in the same order.
"""
family(fit::_FormulaHurdleRankFit) = _hurdle_family_report(fit.fit)

_hurdle_family_report(::HurdlePoissonRankSourcesFit) =
    (; family = "hurdle_poisson", link = ["logit", "log"])
_hurdle_family_report(::HurdleNB2RankSourcesFit) =
    (; family = "hurdle_nbinom2", link = ["logit", "log"])
_hurdle_family_report(::HurdleBetaRankSourcesFit) =
    (; family = ["binomial", "Beta"], link = ["logit", "logit"], delta = true,
       clean_name = "delta_beta(link1 = 'logit', link2 = 'logit')")

_hurdle_report_label(::HurdlePoissonRankSourcesFit) = "Hurdle Poisson"
_hurdle_report_label(::HurdleNB2RankSourcesFit) = "Hurdle NB2"
_hurdle_report_label(::HurdleBetaRankSourcesFit) = "Hurdle Beta"

function Base.show(io::IO, fit::_FormulaHurdleRankFit)
    label = _hurdle_report_label(fit.fit)
    amount = fit.fit isa HurdleBetaRankSourcesFit ? "positive proportions" : "positive counts"
    positive = nobs(_hurdle_positive_fit(fit.fit))
    println(io, label, " rank fit")
    println(io, nobs(fit), " measured cells in ", fit.n_groups, " groups, ", positive, " ", amount)
    print(io, "Log likelihood: ", @sprintf("%.7g", loglikelihood(fit)))
end

Base.show(io::IO, ::MIME"text/plain", fit::_FormulaHurdleRankFit) = show(io, fit)

struct _HurdleFormulaRankError{S} <: Exception
    rank_selection::S
end

function Base.showerror(io::IO, err::_HurdleFormulaRankError)
    print(io, "Hurdle rank selection returned no fit. Inspect rank_selection for the candidate diagnostics.")
end

function _fit_hurdle_formula(formula, data; rank_candidates=nothing, rank_criterion=nothing,
                             rank_folds=nothing, kwargs...)
    rank_criterion === nothing && throw(ArgumentError("supply rank_criterion with rank_candidates"))
    selection = _select_hurdle_formula(formula, data;
        ranks=rank_candidates, criterion=rank_criterion, folds=rank_folds, kwargs...)
    selection.best !== nothing && selection.best.fit !== nothing ||
        throw(_HurdleFormulaRankError(selection))
    return selection.best.fit
end

function _hurdle_formula_source_term(term, allowed)
    kind = first(term.args)
    options = _quoted_kernel_options(term, (:formula, allowed...))
    bar = pop!(options, :formula, nothing)
    Meta.isexpr(bar, :call, 3) && first(bar.args) === :| && bar.args[3] isa Symbol ||
        throw(ArgumentError("$kind requires a formula such as 0 + response | unit"))
    lhs, group = bar.args[2:3]
    Meta.isexpr(lhs, :call, 3) && lhs.args[1:2] == [:+, 0] &&
        lhs.args[3] in (:response, :trait) ||
        throw(ArgumentError("$kind expects 0 + response | unit"))
    get(options, :unique, nothing) === true ||
        throw(ArgumentError("set unique = true on both hurdle rank sources"))
    rank = get(options, :d, 1)
    rank isa Integer && !(rank isa Bool) && rank >= 0 ||
        throw(ArgumentError("$kind requires a nonnegative integer d"))
    return (; group, rank, options)
end

function _select_hurdle_formula(formula, data; family, ranks=nothing, criterion=nothing,
                                folds=nothing, unit=nothing, cluster=nothing,
                                kernel_env=NamedTuple(), kernel_labels=nothing,
                                max_candidates=nothing, tie_atol=1e-8,
                                missing=miss_control(), silent::Bool=false)
    ranks isa Union{NamedTuple,AbstractDict} && !isempty(ranks) ||
        throw(ArgumentError("supply named ranks for phy and/or tip"))
    choices = Dict(key => (value isa Integer ? [value] : value) for (key, value) in pairs(ranks))
    criterion = something(criterion, :bic)
    criterion isa Union{Symbol,AbstractString} && Symbol(criterion) in (:aic, :bic, :bic_sites, :blocked_cv) ||
        throw(ArgumentError("use criterion = :aic, :bic, :bic_sites or :blocked_cv for hurdle ranks"))
    missing isa MissControl && missing.response == "drop" && missing.predictor == "fail" &&
        missing.engine == "laplace" ||
        throw(ArgumentError("hurdle rank selection uses the default missing-data policy"))
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        throw(ArgumentError("supply a quoted wide formula with responses(...)"))
    _, lhs, rhs = formula.args
    Meta.isexpr(lhs, :call) && first(lhs.args) in (:responses, :traits) &&
        all(x -> x isa Symbol, lhs.args[2:end]) ||
        throw(ArgumentError("list the measurement columns by name in responses(...)"))
    response_specs, _, _, _ = _wide_latent_terms(Expr(:call, :~, lhs, 1), Normal())
    response_keys = [spec.success for spec in response_specs]
    terms = _compoisson_formula_terms(rhs)
    source_terms = filter(!=(1), terms)
    length(terms) == 3 && count(==(1), terms) == 1 && length(source_terms) == 2 &&
        all(t -> Meta.isexpr(t, :call), source_terms) ||
        throw(ArgumentError("hurdle rank selection requires response intercepts, phylo_latent and latent"))
    by_kind = Dict(first(term.args) => term for term in source_terms)
    haskey(by_kind, :phylo_latent) && haskey(by_kind, :latent) ||
        throw(ArgumentError("supply one phylo_latent and one latent term"))
    phy = _hurdle_formula_source_term(by_kind[:phylo_latent], (:vcv, :unique, :d))
    tip = _hurdle_formula_source_term(by_kind[:latent], (:unique, :d))
    unit isa Union{Nothing,Symbol,AbstractString} && cluster isa Union{Nothing,Symbol,AbstractString} ||
        throw(ArgumentError("unit and cluster must name data columns"))
    unit_key = unit === nothing ? phy.group : Symbol(unit)
    phy.group === unit_key && tip.group === unit_key &&
        cluster !== nothing && Symbol(cluster) === unit_key ||
        throw(ArgumentError("both terms must use the unit column and cluster must name that column"))
    unit_key in response_keys && throw(ArgumentError("unit cannot also be a response column"))
    columns = Tables.columntable(data)
    all(key -> haskey(columns, key), [unit_key; response_keys]) ||
        throw(ArgumentError("data is missing a unit or response column named in the formula"))
    units = columns[unit_key]
    all(x -> _valid_structured_group_label(x) && !isempty(string(x)), units) ||
        throw(ArgumentError("supply a nonmissing unit label for every measurement row"))
    Y = stack((map(x -> _hurdle_formula_response(x, family, key), columns[key])
               for key in response_keys); dims=1)
    haskey(phy.options, :vcv) || throw(ArgumentError("phylo_latent requires a vcv matrix"))
    kernel = _resolve_kernel(phy.options[:vcv], kernel_env)
    labels = kernel_labels === nothing ? sort(unique(units)) : collect(kernel_labels)
    size(kernel) == (length(labels), length(labels)) ||
        throw(DimensionMismatch("kernel_labels must match the vcv dimensions"))
    allunique(labels) && all(_valid_structured_group_label, labels) ||
        throw(ArgumentError("kernel_labels must be unique and nonmissing"))
    order = Dict(label => i for (i, label) in enumerate(labels))
    ids = [get(order, unit, 0) for unit in units]
    all(!iszero, ids) || throw(ArgumentError("kernel_labels must include all units"))
    sizes = zeros(Int, length(labels))
    for id in ids
        sizes[id] += 1
    end
    represented = findall(>(0), sizes)
    all(i -> sizes[i] >= 2, represented) ||
        throw(ArgumentError("hurdle ranks require repeated measurements within each unit"))
    kernel = kernel[represented, represented]
    identity = Matrix{Float64}(I, size(kernel)...)
    singular = svdvals(hcat(vec(kernel), vec(identity)))
    length(singular) == 2 && last(singular) > first(singular) * length(kernel) * eps(Float64) ||
        throw(ArgumentError("the phylogenetic and identity covariances must be distinct"))
    reindex = Dict(id => i for (i, id) in enumerate(represented))
    groups = [reindex[id] for id in ids]
    # Match the fitted R phylogenetic covariance, which adds this diagonal ridge.
    phy_source = _hurdle_formula_covariance(kernel + 1e-8I, groups, :phy, phy.rank)
    tip_source = _hurdle_formula_covariance(identity, groups, :tip, tip.rank)
    # An explicit mask avoids the default message about deriving it from missing values.
    observed = silent ? observed_mask(Y) : nothing
    selection = select_lv(Y, [phy_source, tip_source]; ranks=choices, criterion=Symbol(criterion),
        family, site_groups=units, folds, mask=observed, max_candidates, tie_atol)
    (selection.best === nothing || selection.best.fit === nothing) && return selection
    best = Base.structdiff(selection.best, NamedTuple{(:fit,)})
    measured_rows = vec(any(selection.observation_mask; dims = 1))
    n_groups = length(unique(units[measured_rows]))
    fit = _FormulaHurdleRankFit(selection.best.fit, string.(response_keys),
                               (; selection..., best), n_groups)
    return (; selection..., best=(; best..., fit))
end

function _hurdle_formula_covariance(K, groups, name, rank)
    iszero(rank) && return SourceCovariance(K; groups, name, mode=:indep)
    return SourceCovariance(K; groups, name, rank, unique=true)
end

_hurdle_formula_response(::Missing, _, _) = missing
function _hurdle_formula_response(x, family, key)
    family isa BetaHurdle || return _compoisson_measured_count(x, key)
    x isa Real && isfinite(x) && 0 <= x < 1 ||
        throw(ArgumentError("column `$key` must contain zeros, proportions below one or missing values"))
    return Float64(x)
end
