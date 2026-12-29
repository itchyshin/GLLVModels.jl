include("r_api_response_kernel.jl")
include("r_api_spatial_formula.jl")
include("r_api_phylo_slope.jl")

_response_kernel_marker(term) = Meta.isexpr(term, :call) &&
    (first(term.args) in _RESPONSE_COLUMN_SLOPES ||
     first(term.args) in (:column_coef, :kernel_coef, :phylo_coef, :animal_coef, :spatial_coef))

# One dense-kernel source in a quoted public formula. Keep resolution local to
# kernel_env so parsing a formula never evaluates expressions in the caller.
_is_quoted_relationship_intercept(term) =
    Meta.isexpr(term, :call) && first(term.args) in (:phylo, :phylo_indep, :phylo_dep, :phylo_latent,
                         :animal_indep, :animal_dep, :animal_latent,
                         :phylo_scalar, :phylo_unique, :animal_scalar, :animal_unique)

function _quoted_kernel_parts(rhs)
    terms = Meta.isexpr(rhs, :call) && first(rhs.args) === :+ ? rhs.args[2:end] : [rhs]
    selected = findall(t -> _response_kernel_marker(t) || _is_quoted_spatial_intercept(t) ||
                       _is_quoted_relationship_intercept(t) ||
                       (_is_structured_call(t) && first(t.args) in _KERNEL_TERM_KINDS), terms)
    isempty(selected) && return nothing
    length(selected) == 1 || throw(ArgumentError("use one kernel term on this quoted fitting route"))
    i = only(selected)
    return terms[i], terms[eachindex(terms) .!= i]
end

function _quoted_kernel_options(term, slots; required_keyword = nothing)
    kind = first(term.args)
    positional = Any[]
    named = Any[]
    for arg in term.args[2:end]
        if Meta.isexpr(arg, :parameters)
            append!(named, arg.args)
        elseif Meta.isexpr(arg, :kw)
            push!(named, arg)
        else
            push!(positional, arg)
        end
    end
    length(positional) <= length(slots) || throw(ArgumentError("too many arguments to $kind"))

    if required_keyword !== nothing
        options = _structured_call_kwargs(named)
        haskey(options, required_keyword) ||
            throw(ArgumentError("`$kind` requires a named `$required_keyword` argument"))
    end
    append!(named, [Expr(:kw, key, value) for (key, value) in zip(slots, positional)])
    options = _structured_call_kwargs(named)
    _reject_unknown_kwargs(options, slots, kind)
    return options
end

function _quoted_kernel_spec(term::Expr)
    kind = first(term.args)
    slots = if kind === :kernel_latent
        (:unit, :K, :d, :name, :unique, :rho)
    elseif kind === :kernel_indep
        (:unit, :K, :name, :common, :rho)
    elseif kind === :kernel_dep
        (:unit, :K, :name, :rho)
    else
        (:unit, :K, :name)
    end
    options = _quoted_kernel_options(term, slots)
    group = pop!(options, :unit, nothing)
    group isa Symbol || throw(ArgumentError("$kind requires a bare grouping column name"))
    rho = _quoted_kernel_rho(pop!(options, :rho, 1))
    spec = _build_source_term_spec(kind, group, options)
    return spec, rho
end

function _quoted_kernel_rho(rho)
    rho isa Real && !(rho isa Bool) && isfinite(rho) && 0 <= rho <= 1 ||
        throw(ArgumentError("rho must be a fixed number in [0, 1] for a quoted single-kernel fit"))
    return rho
end

function _quoted_relationship_intercept_spec(term, response_key, kernel_env)
    marker = first(term.args)
    legacy = marker in (:phylo_scalar, :phylo_unique, :animal_scalar, :animal_unique)
    animal = marker in (:animal_indep, :animal_dep, :animal_latent, :animal_scalar, :animal_unique)
    independent = legacy || marker in (:phylo_indep, :animal_indep)
    reduced = marker in (:phylo_latent, :animal_latent)
    source_slots = animal ? (:pedigree, :A, :Ainv) : (:tree, :vcv, :A, :Ainv)
    group_key = reduced || legacy ? (animal ? :id : :species) : :formula
    leading = reduced ? (group_key, :d) : (group_key,)
    trailing = legacy ? () : reduced ? (:unique, :rho) : independent ? (:common, :rho) : (:rho,)
    options = _quoted_kernel_options(term, (leading..., source_slots..., trailing...))
    input = get(options, group_key, nothing)
    group = if (legacy || reduced) && input isa Symbol
        input
    else
        (Meta.isexpr(input, :call, 3) && first(input.args) === :| && last(input.args) isa Symbol) ||
            throw(ArgumentError("$marker requires a grouping column or formula such as 1 | cluster"))
        lhs, column = input.args[2:3]
        response_intercept = response_key !== nothing && lhs == Expr(:call, :+, 0, response_key)
        (lhs === 1 || response_intercept) ||
            throw(ArgumentError("$marker requires 1 | cluster or 0 + response | cluster for an intercept fit"))
        column
    end

    function provided(key)
        value = get(options, key, nothing)
        return value !== nothing && value !== :nothing
    end
    common = marker in (:phylo_scalar, :animal_scalar) ||
             (independent && !legacy && _read_optional_flag(options, :common, false))
    providers = filter(provided, animal ? (:pedigree, :A, :Ainv) : (:vcv, :A, :Ainv))
    provider = if animal
        isempty(providers) && throw(ArgumentError("supply pedigree, A, or Ainv to $marker"))
        first(providers) # Pinned R gives pedigree precedence over A, then Ainv.
    else
        length(providers) <= 1 || throw(ArgumentError("supply at most one of vcv, A, or Ainv to $marker"))
        # R uses the tree with response-specific variances. The shared
        # variance model gives a supplied matrix precedence.
        if provided(:tree) && (!common || isempty(providers))
            :tree
        else
            isempty(providers) && throw(ArgumentError("supply tree, vcv, A, or Ainv to $marker"))
            only(providers)
        end
    end
    rho = _quoted_kernel_rho(get(options, :rho, 1))
    source_options = Dict{Symbol, Any}(:K => options[provider], :name => :phy)
    if independent
        source_options[:common] = common
    elseif reduced
        rank = get(options, :d, 1)
        if rank isa Symbol
            rank = _resolve_response_source(:d, rank, kernel_env)
        end
        rank isa Real && !(rank isa Bool) && isinteger(rank) && 1 <= rank < typemax(Int) ||
            throw(ArgumentError("d must be a positive whole number"))
        source_options[:d] = Int(rank)
        source_options[:unique] = _read_optional_flag(options, :unique, false)
    end
    if legacy
        preferred = animal ? :animal_indep : :phylo_indep
        guidance = common ? "`$preferred(..., common = true)`" : "`$preferred(...)`"
        @warn "`$marker(...)` uses compatibility syntax. Use $guidance for the same model." maxlog=1 _id=marker
    end
    kind = reduced ? :kernel_latent : independent ? :kernel_indep : :kernel_dep
    return _build_source_term_spec(kind, group, source_options), rho, (; key=provider, animal)
end

function _quoted_phylo_intercept(term, response_key, kernel_env)
    provider_keys = (:tree, :vcv, :A, :Ainv)
    options = _quoted_kernel_options(term, (:formula, :tree, :vcv, :mode, :d, :unique, :A, :Ainv))
    input = get(options, :formula, nothing)
    bar = input isa Symbol ? Expr(:call, :|, 1, input) : input
    (Meta.isexpr(bar, :call, 3) && first(bar.args) === :| && last(bar.args) isa Symbol) ||
        throw(ArgumentError("phylo requires a bare group name or an intercept bar formula"))
    lhs, group = bar.args[2:3]
    label = something(response_key, :response)
    intercept = lhs === 1
    labelled = lhs == Expr(:call, :+, 0, label) || lhs == :(0 + trait)
    intercept || labelled ||
        throw(ArgumentError("phylo requires 1 | cluster or 0 + response | cluster"))
    requested = get(options, :mode, intercept ? :scalar : nothing)
    requested isa QuoteNode && (requested = requested.value)
    mode = requested isa AbstractString ? Symbol(requested) : requested
    if intercept
        mode === :scalar ||
            throw(ArgumentError("phylo with 1 | cluster requires mode = :scalar when supplied"))
    else
        mode isa Symbol && mode in (:indep, :diag, :dep, :latent) ||
            throw(ArgumentError("phylo with 0 + response requires mode = :indep, :diag, :dep or :latent"))
    end
    canonical_lhs = intercept || response_key === nothing ? 1 : Expr(:call, :+, 0, label)
    canonical_bar = Expr(:call, :|, canonical_lhs, group)
    kwargs = [Expr(:kw, key, options[key]) for key in provider_keys if haskey(options, key)]
    canonical = if mode === :latent
        Expr(:call, :phylo_latent, group, kwargs..., Expr(:kw, :d, get(options, :d, 1)),
             Expr(:kw, :unique, get(options, :unique, false)))
    elseif mode === :dep
        Expr(:call, :phylo_dep, canonical_bar, kwargs...)
    elseif mode === :diag
        Expr(:call, :phylo_unique, group, kwargs...)
    else
        Expr(:call, :phylo_indep, canonical_bar, kwargs..., Expr(:kw, :common, mode === :scalar))
    end
    return _quoted_relationship_intercept_spec(canonical, response_key, kernel_env)
end

function _quoted_kernel_fit_spec(term, response_key, kernel_env)
    Meta.isexpr(term, :call) && first(term.args) === :phylo &&
        return _quoted_phylo_intercept(term, response_key, kernel_env)
    _is_quoted_relationship_intercept(term) &&
        return _quoted_relationship_intercept_spec(term, response_key, kernel_env)
    spec, rho = _quoted_kernel_spec(term)
    return spec, rho, nothing
end

function _quoted_relationship_covariance(matrix, provider)
    # R passes a sparse animal source to its precision route, including sparse A.
    sparse_animal = provider.animal && issparse(matrix)
    if provider.key in (:Ainv, :pedigree) || sparse_animal
        covariance = _response_precision_covariance(matrix, axes(matrix, 1))
    else
        issparse(matrix) &&
            throw(ArgumentError("supply a dense vcv or A covariance, or use Ainv for a precision"))
        covariance = _response_symmetric_source(matrix)
        eigmin(Symmetric(covariance)) >= -1e-8 ||
            throw(ArgumentError("relationship covariance must be positive semidefinite"))
    end
    # R conditions the supplied dense covariance before applying fixed rho.
    return sparse_animal ? covariance : covariance + 1e-8I
end

function _quoted_kernel_source(spec::SourceTermSpec, rho, groups, kernel_env, kernel_labels;
                               provider=nothing)
    K = provider === nothing ? _resolve_kernel(spec.K, kernel_env) :
        _resolve_response_source(provider.key, spec.K, kernel_env)
    if provider !== nothing && provider.key in (:pedigree, :tree)
        kernel_labels === nothing || throw(ArgumentError("tree tips and pedigree IDs supply the kernel labels"))
        all(!ismissing, groups) || throw(ArgumentError("relationship grouping values must be nonmissing"))
        if provider.key === :tree
            phy, labels = _phylo_latent_tree_precision(K)
            K = _response_precision_covariance(phy.Q, phy.species_aug_id)
            if spec.common === true && size(phy.Q, 1) > length(unique(groups))
                K += 1e-8I
            end
        else
            K, labels = _response_pedigree_precision(K)
        end
        groups = string.(groups)
    else
        labels = kernel_labels === nothing ? sort(unique(groups)) : collect(kernel_labels)
    end
    K isa AbstractMatrix || throw(ArgumentError("the supplied kernel source must be a matrix"))
    size(K) == (length(labels), length(labels)) ||
        throw(DimensionMismatch("kernel_labels must match the supplied square kernel dimensions"))
    all(label -> !ismissing(label) && !(label isa AbstractFloat && isnan(label)), labels) &&
        allunique(labels) || throw(ArgumentError("kernel_labels must be distinct and nonmissing"))
    lookup = Dict(label => i for (i, label) in enumerate(labels))
    ids = [get(lookup, group, 0) for group in groups]
    all(!iszero, ids) || throw(ArgumentError("kernel_labels must include every observed group"))
    if provider !== nothing
        length(unique(ids)) >= 2 || throw(ArgumentError("a supplied relationship source requires at least two observed groups"))
        if provider.key !== :tree
            K = _quoted_relationship_covariance(K, provider)
        end
    end
    # Fixed attenuation in R: rho * K + (1 - rho) * diag(diag(K)).
    # Keep the diagonal exact and preserve K itself when rho is one.
    if !isone(rho)
        weighted = Float64(rho) .* Matrix{Float64}(K)
        weighted[diagind(weighted)] .= diag(K)
        K = weighted
    end
    spec.kind === :kernel_latent && return _kernel_latent_source(spec, K, ids)
    spec.kind === :kernel_dep && return SourceCovariance(K; groups = ids, name = spec.name, mode = :dep)
    if spec.kind === :kernel_unique
        @warn "kernel_unique(...) is deprecated. Use kernel_indep(...) for a diagonal kernel." maxlog = 1
    end
    return SourceCovariance(K; groups = ids, name = spec.name, mode = :indep, common = spec.common === true)
end

function _quoted_kernel_mean(value, terms, response_key = nothing)
    with_intercept = count(==(1), terms) == 1 && !(0 in terms) && !(response_key in terms)
    explicit_response = response_key !== nothing && count(==(0), terms) == 1 &&
                        count(==(response_key), terms) == 1 && !(1 in terms)
    with_intercept || explicit_response || throw(ArgumentError(
        "use an intercept, or use 0 + response for separate long-format response intercepts"))
    predictors = filter(t -> t != 0 && t != 1 && t != response_key, terms)
    all(t -> t isa Symbol, predictors) && allunique(predictors) ||
        throw(ArgumentError("quoted single-kernel fixed predictors must be distinct column names"))
    rhs = foldl(+, StatsModels.Term.(predictors); init = StatsModels.ConstantTerm(1))
    return StatsModels.FormulaTerm(StatsModels.Term(value), rhs)
end

function _quoted_wide_kernel_predictors(terms)
    count(==(1), terms) == 1 && !(0 in terms) ||
        throw(ArgumentError("the quoted wide kernel formula requires one explicit intercept"))
    shared = Symbol[]
    separate = Symbol[]
    for term in terms
        term == 1 && continue
        if term isa Symbol
            push!(separate, term)
        elseif Meta.isexpr(term, :call, 2) && first(term.args) === :shared && term.args[2] isa Symbol
            push!(shared, term.args[2])
        else
            throw(ArgumentError("wide fixed predictors must be column names or shared(column)"))
        end
    end
    allunique([shared; separate]) || throw(ArgumentError("fixed predictor names must be distinct"))
    return shared, separate
end

function _quoted_wide_kernel_design(terms, cols, response_names, n, contrasts)
    shared, separate = _quoted_wide_kernel_predictors(terms)
    p = length(response_names)
    rhs = foldl(+, StatsModels.Term.(shared); init = StatsModels.ConstantTerm(1))
    design, coefficient_names = _pervar_formula_design(rhs, cols, p, n; contrasts, names = true)
    isempty(separate) && return design, coefficient_names

    # The ordinary design shares each site predictor across responses. Expand
    # bare predictors into the separate slopes used by R's wide formula.
    rhs_separate = foldl(+, StatsModels.Term.(separate); init = StatsModels.ConstantTerm(1))
    covariates, names = _pervar_formula_design(rhs_separate, cols, p, n; contrasts, names = true)
    n_predictors = size(covariates, 3) - p
    slopes = zeros(p, n, p * n_predictors)
    for j in 1:n_predictors, t in 1:p
        slopes[t, :, (j - 1) * p + t] .= view(covariates, t, :, p + j)
        push!(coefficient_names, "$(response_names[t]):$(names[p + j])")
    end
    return cat(design, slopes; dims = 3), coefficient_names
end

function _quoted_kernel_groups(cols, unit, group)
    haskey(cols, unit) && haskey(cols, group) ||
        throw(ArgumentError("the unit and kernel grouping columns must be present in data"))
    units = cols[unit]
    groups = cols[group]
    length(units) == length(groups) || throw(DimensionMismatch("unit and group columns must have equal length"))
    by_unit = Dict{eltype(units),eltype(groups)}()
    for (u, g) in zip(units, groups)
        !ismissing(u) && !ismissing(g) || throw(ArgumentError("unit and kernel groups must be nonmissing"))
        previous = get!(by_unit, u, g)
        isequal(previous, g) ||
            throw(ArgumentError("kernel grouping column `$group` must be constant within unit `$u`"))
    end
    return [by_unit[u] for u in sort!(collect(keys(by_unit)))]
end

struct _QuotedKernelPriorTable{T}
    table::T
    response_names::Vector{String}
end

function _source_prior_table(priors::_QuotedKernelPriorTable, coefficient_names)
    table = priors.table
    Tables.istable(typeof(table)) || return table
    rows = table isa AbstractVector && all(row -> row isa NamedTuple, table) ?
           table : Tables.rowtable(table)
    isempty(rows) && return table
    # Resolve response intercept aliases after the fitted design has its
    # final column order. Exact native coefficient names take precedence.
    aliases = Dict(prefix * name => "trait_$index"
                   for (index, name) in enumerate(priors.response_names)
                   for prefix in ("trait", "response"))
    return map(rows) do row
        kind = _prior_table_value(row, :class)
        target = _prior_table_value(row, :coef)
        kind isa Union{AbstractString,Symbol} && lowercase(String(kind)) == "fixef" &&
            target isa AbstractString || return row
        name = strip(target)
        name in coefficient_names && return row
        native = get(aliases, name, nothing)
        native in coefficient_names || return row
        return merge(row, (; coef = native))
    end
end

function _quoted_source_prior_options(kwargs, response_names)
    options = NamedTuple(kwargs)
    if haskey(options, :control)
        control = options.control
        control isa GllvmTMBControl ||
            throw(ArgumentError("control must be returned by gllvmTMBcontrol"))
        control.fixed_effect_priors === nothing ||
            throw(ArgumentError("Use the shared priors table in gllvmTMBcontrol for a Gaussian kernel formula."))
        options = Base.structdiff(options, NamedTuple{(:control,)})
        if control.priors !== nothing
            get(options, :priors, nothing) === nothing ||
                throw(ArgumentError("Supply priors either directly or in gllvmTMBcontrol, not both."))
            table = control.priors
            # R's named unique-SD table can omit the fixed-coefficient selector.
            if table isa AbstractVector && all(row -> row isa NamedTuple, table)
                isempty(table) || (table = [merge((; coef = ""), row) for row in table])
            elseif Tables.istable(typeof(table))
                columns = Tables.columntable(table)
                if haskey(columns, :prior) && !haskey(columns, :coef)
                    table = merge(columns, (; coef = fill("", length(columns.prior))))
                end
            end
            options = merge(options, (; priors = _QuotedKernelPriorTable(table, string.(collect(response_names)))))
            labels = get(options, :trait_names, nothing)
            (labels === nothing || (labels isa Union{AbstractVector,Tuple} &&
             string.(collect(labels)) == string.(response_names))) ||
                throw(ArgumentError("trait_names must follow the response order in the fitted formula."))
        end
    end
    uses_prior = get(options, :priors, nothing) !== nothing ||
                 get(options, :psi_sd_priors, nothing) !== nothing
    if uses_prior && get(options, :trait_names, nothing) === nothing
        options = merge(options, (; trait_names = string.(response_names)))
    end
    return options
end

function _fit_quoted_single_kernel(lhs, parts, data, independent_cluster=nothing; unit, response, kernel_env, kernel_labels,
                                  contrasts::AbstractDict = Dict{Symbol,Any}(), kwargs...)
    for argument in (:sources, :K, :X, :coefficient_names)
        haskey(kwargs, argument) && throw(ArgumentError(
            "the quoted kernel and fixed formula determine $argument; remove that keyword"))
    end
    term, fixed = parts
    slope_bar = _quoted_phylo_slope_bar(term)
    if slope_bar !== nothing
        independent_cluster === nothing && isempty(contrasts) &&
            all(key -> key in (:trait, :cluster, :phylo_tree, :integration, :estimator, :REML,
                              :se, :iterations, :g_tol), keys(kwargs)) ||
            throw(ArgumentError("unsupported controls for a phylo_latent random slope"))
        return _fit_quoted_phylo_slope(lhs, term, fixed, slope_bar, data;
            unit, response, kernel_env, kernel_labels, kwargs...)
    end
    if _is_quoted_spatial_intercept(term)
        return _quoted_spatial_intercept_fit(lhs, term, fixed, data;
            unit, response, kernel_env, kernel_labels, contrasts, kwargs...)
    end
    if _response_kernel_marker(term)
        return _fit_quoted_response_kernel(lhs, parts, data; unit, response,
                                           kernel_env, kernel_labels, contrasts, kwargs...)
    end
    cols = Tables.columntable(data)
    response_key = nothing
    if lhs isa Symbol
        legacy_trait = get(kwargs, :trait, nothing)
        legacy_trait isa Union{Nothing,Symbol} ||
            throw(ArgumentError("`trait` must be a column symbol"))
        response_default = if haskey(cols, :response)
            :response
        elseif haskey(cols, :trait) && !haskey(cols, :species)
            :trait
        else
            :species
        end
        response_key = _long_column_selector(response, legacy_trait, response_default, :response, :trait)
        kwargs = Base.structdiff((; kwargs...), NamedTuple{(:trait,)})
    end
    spec, rho, provider = _quoted_kernel_fit_spec(term, response_key, kernel_env)
    source_kind = provider === nothing ? :kernel : (provider.animal ? :animal : :phylo)
    source_metadata = (; kind=source_kind, rho)
    haskey(kwargs, :mask) && throw(ArgumentError(
        "Use missing response values and miss_control rather than a separate mask on a quoted kernel formula."))
    allow_missing = haskey(kwargs, :missing)
    include_missing = allow_missing && _gaussian_missing_response_policy(kwargs[:missing])
    kwargs = Base.structdiff((; kwargs...), NamedTuple{(:missing,)})
    if independent_cluster !== nothing && haskey(kwargs, :cluster)
        cluster = kwargs[:cluster]
        cluster isa Union{Symbol,AbstractString} && Symbol(cluster) === spec.group ||
            throw(ArgumentError("cluster must name the grouping column in the phylogenetic formula."))
        kwargs = Base.structdiff((; kwargs...), NamedTuple{(:cluster,)})
    end
    if lhs isa Symbol
        unit_key = _long_column_selector(unit, nothing,
            haskey(cols, :unit) ? :unit : :site, :unit, :site)
        formula = _quoted_kernel_mean(lhs, fixed, response_key)
        haskey(cols, lhs) || throw(ArgumentError("measured response column `$lhs` is absent"))
        measured = cols[lhs]
        all(y -> (allow_missing && ismissing(y)) || (y isa Real && isfinite(y)), measured) ||
            throw(ArgumentError("Use finite responses and supply miss_control to allow missing Gaussian kernel measurements."))
        groups = _quoted_kernel_groups(cols, unit_key, spec.group)
        source = _quoted_kernel_source(spec, rho, groups, kernel_env, kernel_labels; provider)
        complete = merge(cols, NamedTuple{(lhs,)}((Float64.(coalesce.(measured, 0.0)),)))
        sources = _quoted_phylo_cluster_sources(source, independent_cluster, response_key, spec.group, groups)
        response_levels = sort(unique(cols[response_key]))
        unit_levels = sort(unique(cols[unit_key]))
        units = Dict(label => i for (i,label) in enumerate(unit_levels))
        responses = Dict(label => i for (i,label) in enumerate(response_levels))
        order = [length(response_levels) * (units[u] - 1) + responses[v]
                 for (u,v) in zip(cols[unit_key], cols[response_key])]
        options = _quoted_source_prior_options(kwargs, response_levels)
        observed = .!ismissing.(measured)
        if !all(observed)
            mask = falses(length(response_levels), length(unit_levels))
            mask[order] = observed
            options = merge(options, (; mask))
        end
        fit = gllvm(formula, complete; response = response_key, unit = unit_key,
                    sources, contrasts, options...)
        if fit isa Union{GaussianSourcesFit,PenalizedGaussianSourcesFit}
            shared = Symbol[t for t in fixed if t isa Symbol && t !== response_key]
            reported = include_missing || all(observed) ? nothing : observed
            frame = _source_formula_prediction_frame(cols, unit_key, response_key, spec.group,
                        unit_levels, response_levels, groups, order, shared, Symbol[], contrasts;
                        outcome=lhs, reported)
            return _with_source_prediction_frame(fit, (; frame..., source_metadata))
        end
        return fit
    end
    response === nothing || throw(ArgumentError("use responses(...) to select columns in wide data"))
    responses, _, _, _ = _wide_latent_terms(Expr(:call, :~, lhs, 1), Normal())
    response_names = [column.label for column in responses]
    unit_key = unit === nothing && haskey(cols, :unit) ? :unit : unit
    values, units = _wide_response_columns(cols, response_names, nothing, unit_key; allow_missing)
    haskey(cols, spec.group) || throw(ArgumentError("kernel grouping column `$(spec.group)` is absent"))
    length(cols[spec.group]) == length(first(values)) ||
        throw(DimensionMismatch("kernel grouping column must have one entry per unit"))
    source = _quoted_kernel_source(spec, rho, cols[spec.group], kernel_env, kernel_labels; provider)
    observations = _wide_gaussian_responses(values)
    Y = coalesce.(observations, 0.0)
    X, coefficient_names = _quoted_wide_kernel_design(fixed, cols, response_names, size(Y, 2), contrasts)
    sources = _quoted_phylo_cluster_sources(source, independent_cluster, nothing, spec.group, cols[spec.group])
    options = _quoted_source_prior_options(kwargs, response_names)
    mask = .!ismissing.(observations)
    all(mask) || (options = merge(options, (; mask)))
    fit = fit_gaussian_sources(Y; sources, X, coefficient_names, options...)
    if fit isa Union{GaussianSourcesFit,PenalizedGaussianSourcesFit}
        shared, separate = _quoted_wide_kernel_predictors(fixed)
        resolved_unit = unit_key === nothing ? :site : Symbol(unit_key)
        frame = _source_formula_prediction_frame(cols, resolved_unit, :response, spec.group,
                    units, response_names, cols[spec.group], collect(1:length(Y)),
                    shared, separate, contrasts; wide=true,
                    reported = include_missing || all(mask) ? nothing : vec(mask))
        return _with_source_prediction_frame(fit, (; frame..., source_metadata))
    end
    return fit
end
