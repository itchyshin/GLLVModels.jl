const _QUOTED_SPATIAL_INTERCEPTS = (:spatial, :spatial_indep, :spatial_dep, :spatial_latent)

_is_quoted_spatial_intercept(term) =
    Meta.isexpr(term, :call) && first(term.args) in _QUOTED_SPATIAL_INTERCEPTS

struct _SpatialGaussianFormulaFit{F,U}
    fit::F
    y::Matrix{Float64}
    locations::Matrix{Float64}
    xy_cols::Vector{String}
    unit_key::Symbol
    response_key::Symbol
    unit_labels::Vector{U}
    response_labels::Vector{String}
    coefficient_prefix::String
    row_order::Vector{Int}
end

function _quoted_unified_spatial_term(term)
    options = _quoted_kernel_options(term, (:formula, :mesh, :coords, :mode, :d, :unique);
                                     required_keyword=:mesh)
    bar = pop!(options, :formula, nothing)
    Meta.isexpr(bar, :call, 3) && first(bar.args) === :| && last(bar.args) isa Symbol ||
        throw(ArgumentError("spatial requires an intercept bar such as 1 | unit or 0 + response | coords."))
    bar_lhs = bar.args[2]
    scalar = bar_lhs === 1
    labelled = Meta.isexpr(bar_lhs, :call, 3) && bar_lhs.args[1] === :+ &&
               bar_lhs.args[2] === 0 && bar_lhs.args[3] isa Symbol
    scalar || labelled ||
        throw(ArgumentError("spatial accepts only an intercept or response intercepts before the bar."))
    hint = pop!(options, :coords, nothing)
    if Meta.isexpr(hint, :vect)
        hint = Expr(:vect, (name isa QuoteNode ? name.value : name for name in hint.args)...)
    end
    hint === nothing || hint === :nothing || _spatial_latent_coords_token(hint)

    requested = pop!(options, :mode, nothing)
    requested isa QuoteNode && (requested = requested.value)
    mode = requested isa AbstractString ? Symbol(requested) : requested
    mode === :nothing && (mode = nothing)
    if scalar
        (mode === nothing || mode === :scalar) ||
            throw(ArgumentError("spatial with 1 before the bar requires mode = :scalar when supplied."))
        mode = :scalar
    else
        mode isa Symbol && mode in (:indep, :dep, :latent, :diag) ||
            throw(ArgumentError("spatial with 0 + response requires mode = :indep, :dep, or :latent."))
    end

    if mode !== :latent
        pop!(options, :d, nothing)
        pop!(options, :unique, nothing)
    end
    if mode === :scalar
        options[:common] = true
    elseif mode === :diag
        @warn "The spatial mode :diag uses compatibility syntax. Use mode = :indep." maxlog=1
    end
    kind = mode === :latent ? :spatial_latent : mode === :dep ? :spatial_dep : :spatial_indep
    return (; kind, bar, options, scalar)
end

function _quoted_spatial_term(term)
    kind = first(term.args)
    kind === :spatial && return _quoted_unified_spatial_term(term)

    arguments = filter(arg -> !Meta.isexpr(arg, :parameters) && !Meta.isexpr(arg, :kw),
                       term.args[2:end])
    length(arguments) == 1 || throw(ArgumentError("$kind requires one bar expression."))
    bar = only(arguments)
    Meta.isexpr(bar, :call, 3) && bar.args[1] === :| && bar.args[3] === :coords ||
        throw(ArgumentError("Use a spatial term with | coords and supply a labelled mesh."))
    marker_options = [arg for arg in term.args[2:end] if arg !== bar]
    parser_call = Expr(:call, kind, marker_options...)
    slots = kind === :spatial_indep ? (:mesh, :rho, :common) :
        kind === :spatial_dep ? (:mesh, :rho) : (:mesh, :rho, :d, :unique)
    options = _quoted_kernel_options(parser_call, slots; required_keyword=:mesh)
    return (; kind, bar, options, scalar=false)
end

function _quoted_spatial_intercept_fit(lhs, term, fixed, data;
        unit, response, kernel_env, kernel_labels, contrasts,
        trait=nothing, kwargs...)
    isempty(contrasts) && kernel_labels === nothing ||
        throw(ArgumentError("Use labelled mesh rows and response intercepts for quoted spatial fits."))
    allowed = (:κ_init, :τ_init, :iterations, :g_tol)
    all(key -> key in allowed, keys(kwargs)) ||
        throw(ArgumentError("Quoted spatial fits take κ_init, τ_init, iterations and g_tol optimizer controls."))
    trait isa Union{Nothing,AbstractString,Symbol} ||
        throw(ArgumentError("trait must name a column."))
    trait = trait === nothing ? nothing : Symbol(trait)
    columns = Tables.columntable(data)
    unit_key = _long_column_selector(unit, nothing, haskey(columns, :unit) ? :unit : :site,
                                     :unit, :site)
    unit_key === :est && throw(ArgumentError("The unit selector cannot be named est."))
    (; kind, bar, options, scalar) = _quoted_spatial_term(term)
    mesh = _resolve_response_source(:mesh, pop!(options, :mesh), kernel_env)
    mesh isa GllvmTMBMesh && mesh.id_col == String(unit_key) && mesh.row_labels !== nothing ||
        throw(ArgumentError("Build the mesh with id_col = :$unit_key."))
    rho = get(options, :rho, 1)
    rho isa Real && !(rho isa Bool) && rho == 1 ||
        throw(ArgumentError("Quoted spatial fits currently require fixed rho = 1."))

    if lhs isa Symbol
        response_key = _long_column_selector(response, trait,
            haskey(columns, :response) ? :response : :trait, :response, :trait)
        length(fixed) == 2 && 0 in fixed && response_key in fixed ||
            throw(ArgumentError("Use 0 + $response_key in the fixed formula."))
        scalar || bar.args[2] == Expr(:call, :+, 0, response_key) ||
            throw(ArgumentError("Use 0 + $response_key before the spatial bar."))
        coefficient_prefix = String(response_key)
        Y, labels, units, _ = _gaussian_unit_covariance_long(columns, lhs, response_key,
                                                            unit_key, kind)
        unit_index = Dict(label => i for (i, label) in enumerate(units))
        response_index = Dict(label => i for (i, label) in enumerate(labels))
        grid = LinearIndices(Y)
        row_order = [grid[response_index[string(r)], unit_index[u]]
                     for (r, u) in zip(columns[response_key], columns[unit_key])]
    else
        response === nothing && trait === nothing && fixed == [1] && bar.args[2] === 1 ||
            throw(ArgumentError("Use responses(a, b) ~ 1 and a spatial bar with 1 | coords in wide data."))
        responses, _, _, _ = _wide_latent_terms(Expr(:call, :~, lhs, 1), Normal())
        names = [column.label for column in responses]
        values, units = _wide_response_columns(columns, names, nothing, unit_key)
        Y = _wide_gaussian_responses(values)
        labels = string.(names)
        response_key = :response
        coefficient_prefix = "trait"
        row_order = collect(1:length(Y))
    end
    unit_key !== response_key && response_key !== :est ||
        throw(ArgumentError("Use distinct unit, response, and est output column names."))
    mesh_index = Dict(label => index for (index, label) in enumerate(mesh.row_labels))
    length(mesh_index) == length(mesh.row_labels) ||
        throw(ArgumentError("The spatial mesh has duplicate unit labels."))
    mesh_labels = string.(units)
    allunique(mesh_labels) && all(label -> haskey(mesh_index, label), mesh_labels) ||
        throw(ArgumentError("The spatial mesh must label every fitted unit exactly once."))
    locations = mesh.loc_xy[[mesh_index[label] for label in mesh_labels], :]
    helper = kind === :spatial_indep ? spatial_indep :
        kind === :spatial_dep ? spatial_dep : spatial_latent
    if kind === :spatial_latent && get(options, :unique, false) === true
        fit = _fit_spatial_gaussian_unique(Y, mesh.nodes, mesh.tris, locations;
                                          d=get(options, :d, 1), kwargs...)
    else
        fit = helper(Y, mesh.nodes, mesh.tris, locations; family=Normal(),
                     options..., kwargs...)
    end
    return _SpatialGaussianFormulaFit(fit, Y, locations, copy(mesh.xy_cols), unit_key, response_key,
                                      collect(units), labels, coefficient_prefix, row_order)
end

Base.show(io::IO, fit::_SpatialGaussianFormulaFit) = show(io, fit.fit)
StatsAPI.loglikelihood(fit::_SpatialGaussianFormulaFit) = fit.fit.loglik
StatsAPI.nobs(fit::_SpatialGaussianFormulaFit) = length(fit.y)
StatsAPI.coef(fit::_SpatialGaussianFormulaFit) = copy(fit.fit.β)
StatsAPI.coefnames(fit::_SpatialGaussianFormulaFit) = copy(fit.response_labels)

_spatial_formula_covariance_dof(fit::SPDEIndepFit) = fit.common ? 1 : length(fit.τ)
_spatial_formula_covariance_dof(fit::SPDELatentFit) = rr_theta_len(size(fit.Λ)...)
StatsAPI.dof(fit::_SpatialGaussianFormulaFit) =
    length(fit.response_labels) + _spatial_formula_covariance_dof(fit.fit) + 2

function _spatial_formula_fitted(fit::SPDEIndepFit, y, locations, target=nothing)
    A = spde_projector(fit.nodes, fit.tris, locations)
    Cdiag, G = spde_fem(fit.nodes, fit.tris)
    projection = target === nothing ? A : target
    values = similar(y, size(y, 1), size(projection, 1))
    for i in axes(y, 1)
        Q = spde_precision(Cdiag, G, fit.κ, fit.τ[i]; α=fit.α)
        factor = cholesky(Symmetric(Q + (A' * A) / fit.σ2))
        mode = factor \ (A' * (y[i, :] .- fit.β[i]) / fit.σ2)
        values[i, :] .= fit.β[i] .+ projection * mode
    end
    return values
end

function _spatial_formula_fitted(fit::SPDELatentFit, y, locations, target=nothing)
    modes, training, _ = _spde_latent_rebuild(fit, y, locations; α=fit.α)
    projection = target === nothing ? training : target
    return fit.β .+ fit.Λ * (projection * modes)'
end

StatsAPI.fitted(fit::_SpatialGaussianFormulaFit) =
    vec(_spatial_formula_fitted(fit.fit, fit.y, fit.locations))[fit.row_order]

function _spatial_formula_prediction_projector(fit, cols)
    all(name -> haskey(cols, Symbol(name)), fit.xy_cols) || return nothing
    coords = try
        _mesh_extract_xy(cols, fit.xy_cols)
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
    A = _spde_projector(fit.fit.nodes, fit.fit.tris, coords, 0.0, nothing, true)
    outside = count(iszero, vec(sum(A; dims=2)))
    if outside > 0
        @warn "$outside newdata row(s) fall outside the mesh hull. Their spatial contribution is zero."
    end
    return A
end

"""
    predict(fit::_SpatialGaussianFormulaFit; newdata=nothing, type=:link,
            re_form=nothing, var"re.form"=nothing, se_fit=nothing, var"se.fit"=nothing)

Conditional means for the fitted rows or a long table with the fitted
response and mesh coordinate columns. Use `re_form=:zero` for fixed means.
On training rows, `se_fit=true` adds fixed-effect standard errors in
`se_fit`. The R spelling `var"se.fit"=true` names the column `se.fit`.
The link and response scales coincide. Use the R spelling `var"re.form"`
as an alias for `re_form`. Supply one spelling per option. Requesting
standard errors with `newdata` throws an `ArgumentError`.
"""
function StatsAPI.predict(fit::_SpatialGaussianFormulaFit; newdata=nothing, type=:link,
                          re_form=nothing, var"re.form"=nothing,
                          se_fit::Union{Nothing,Bool}=nothing,
                          var"se.fit"::Union{Nothing,Bool}=nothing)
    type in (:link, :response, "link", "response") ||
        throw(ArgumentError("type must be link or response."))
    se_fit !== nothing && var"se.fit" !== nothing && throw(ArgumentError("Specify se_fit only once."))
    se = something(se_fit, var"se.fit", false)
    se && newdata !== nothing &&
        throw(ArgumentError("Spatial prediction standard errors require training rows."))
    re_form !== nothing && var"re.form" !== nothing &&
        throw(ArgumentError("Specify re_form only once."))
    fixed_only = _response_predict_fixed_only(re_form === nothing ? var"re.form" : re_form)
    if newdata === nothing
        units = repeat(fit.unit_labels; inner=size(fit.y, 1))[fit.row_order]
        responses = repeat(fit.response_labels; outer=size(fit.y, 2))[fit.row_order]
        est = fixed_only ? repeat(fit.fit.β; outer=size(fit.y, 2))[fit.row_order] : fitted(fit)
        table = NamedTuple{(fit.unit_key, fit.response_key, :est)}((units, responses, est))
        se || return table
        key = var"se.fit" === nothing ? :se_fit : Symbol("se.fit")
        haskey(table, key) && throw(ArgumentError("Prediction SE column conflicts with a fitted label."))
        errors = sqrt.(diag(vcov(fit)))
        aligned = repeat(errors; outer=size(fit.y, 2))[fit.row_order]
        return merge(table, NamedTuple{(key,)}((aligned,)))
    end
    cols = Tables.columntable(newdata)
    haskey(cols, fit.response_key) ||
        throw(ArgumentError("Supply newdata in long format with a `$(fit.response_key)` column."))
    response_index = Dict(label => i for (i, label) in enumerate(fit.response_labels))
    ids = [ismissing(label) ? missing : get(response_index, string(label), 0)
           for label in cols[fit.response_key]]
    any(id -> isequal(id, 0), ids) &&
        throw(ArgumentError("newdata contains an unseen level in `$(fit.response_key)`."))
    A = fixed_only ? nothing : _spatial_formula_prediction_projector(fit, cols)
    if !fixed_only && A === nothing
        @warn "Cannot re-add the spatial field on newdata without usable mesh coordinates. Returning fixed-effects-only predictions."
    end
    est = if A === nothing
        [ismissing(i) ? missing : fit.fit.β[i] for i in ids]
    else
        predictions = _spatial_formula_fitted(fit.fit, fit.y, fit.locations, A)
        [ismissing(i) ? missing : predictions[i, row] for (row, i) in enumerate(ids)]
    end
    input = Base.structdiff(cols, NamedTuple{(:est,)})
    return merge(input, (; est))
end

StatsAPI.predict(fit::_SpatialGaussianFormulaFit, data; kwargs...) =
    predict(fit; newdata=data, kwargs...)

include("r_api_spatial_unique.jl")
include("r_api_spatial_inference.jl")

include("r_api_spatial_simulation.jl")
include("r_api_spatial_covariance.jl")
include("r_api_spatial_tables.jl")
