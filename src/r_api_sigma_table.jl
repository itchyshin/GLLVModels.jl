export compare_Sigma_table

const _SigmaTableFit = Union{WideGaussianFit,BetaGroupedFit}

struct _ReportableCovarianceTable{T<:NamedTuple} <: AbstractVector{T}
    rows::Vector{T}
end

Base.size(table::_ReportableCovarianceTable) = size(table.rows)
Base.IndexStyle(::Type{<:_ReportableCovarianceTable}) = IndexLinear()
Base.getindex(table::_ReportableCovarianceTable, i::Int) = table.rows[i]
Tables.istable(::Type{<:_ReportableCovarianceTable}) = true
Tables.rowaccess(::Type{<:_ReportableCovarianceTable}) = true
Tables.rows(table::_ReportableCovarianceTable) = table.rows

_covariance_report_cell(value) = string(value)
_covariance_report_cell(::Missing) = "NA"
_covariance_report_cell(value::Bool) = value ? "TRUE" : "FALSE"
_covariance_report_cell(value::AbstractFloat) = @sprintf("%.7g", value)

function Base.show(io::IO, table::_ReportableCovarianceTable)
    columns = filter(!=(:validation_row), fieldnames(eltype(table)))
    headers = String.(columns)
    cells = [map(name -> _covariance_report_cell(getproperty(row, name)), columns) for row in table]
    widths = [maximum(row -> textwidth(row[j]), cells; init=textwidth(headers[j]))
              for j in eachindex(headers)]
    print(io, join(lpad.(headers, widths), " "))
    for row in cells
        print(io, '\n', join(lpad.(row, widths), " "))
    end
end

Base.show(io::IO, ::MIME"text/plain", table::_ReportableCovarianceTable) = show(io, table)

function _sigma_choice(value, option, choices)
    name = value isa Symbol ? String(value) : value
    name isa AbstractString && name in choices ||
        throw(ArgumentError("$option must be one of $(join(choices, ", "))."))
    return String(name)
end

function _sigma_tier(level)
    name = level isa Symbol ? String(level) : level
    name isa AbstractString || throw(ArgumentError("level must name a covariance tier."))
    if name == "B"
        @warn "The covariance level B is deprecated. Use unit." maxlog = 1
        return "unit"
    elseif name == "W"
        @warn "The covariance level W is deprecated. Use unit_obs." maxlog = 1
        return "unit_obs"
    end
    return String(name)
end

"""
    extract_Sigma(fit::BetaGroupedFit; level = :unit, part = :total,
                  link_residual = :auto, y = nothing, mask = nothing, response_names = nothing)

Return the labeled covariance components of a one-tier grouped Beta-logit
fit. Supply the training response matrix `y` for total covariance with the
Beta link-residual diagonal. Use `link_residual = :none` for the loading
covariance alone. The `:unique` component is zero for this fitted model.
"""
function extract_Sigma(fit::BetaGroupedFit; level = :unit, part = :total,
                       link_residual = :auto, y = nothing, mask = nothing,
                       response_names = nothing)
    tier = _sigma_tier(level)
    part = _sigma_choice(part, "part", ("total", "shared", "unique"))
    rule = _sigma_choice(link_residual, "link_residual", ("auto", "none"))
    tier == "unit_obs" && return nothing
    tier == "unit" || throw(ArgumentError("This fit has no covariance tier at level $(repr(tier))."))
    fit.offset === nothing && fit.link isa LogitLink ||
        throw(ArgumentError("This R Julia-engine view requires a logit link and no offset."))
    labels = _bridge_prediction_names(response_names, size(fit.Λ, 1), "trait")
    note = ["Only the ordinary unit tier is present in this grouped Beta fit.",
            rule == "auto" ? "Total covariance includes the Beta link-residual diagonal." :
                             "Total covariance uses the shared loading block."]
    if part == "unique"
        return (; s = _GaussianNamedVector(zeros(length(labels)), labels), level = tier, part, note)
    end
    if part == "total" && rule == "auto"
        y isa AbstractMatrix || throw(ArgumentError("Supply the training response matrix as y for link_residual = :auto."))
        Sigma = extract_residual_cov(fit; y, mask, format = :r_matrix, response_names = labels)
    else
        Sigma = _GaussianNamedMatrix(fit.Λ * fit.Λ', labels, Tuple(labels))
    end
    part == "shared" && return (; Sigma, level = tier, part, note)
    R = _GaussianNamedMatrix(_latent_correlation(Sigma), labels, Tuple(labels))
    return (; Sigma, R, level = tier, part, note)
end

function _sigma_entry_selected(entries, i, j, value)
    entries == "unique" && return i <= j
    entries == "all" && return !ismissing(value) && !isnan(value)
    entries == "upper" && return i < j
    entries == "lower" && return i > j
    entries == "offdiag" && return i != j
    return i == j
end

function _sigma_report_row(labels, i, j, value, part, matrix, scale, validation, level)
    matrix_name = matrix == "Sigma" && part != "total" ? "Sigma_$(level)_$part" : "$(matrix)_$level"
    return (;
        estimand = "$matrix_name[$(labels[i]),$(labels[j])]", trait_i = labels[i],
        trait_j = labels[j], i, j, level, component = part, matrix,
        estimate = ismissing(value) || isnan(value) ? missing : value, lower = missing, upper = missing,
        interval_method = "none", interval_status = "none", scale,
        validation_row = validation, diagonal = i == j,
        triangle = i == j ? "diagonal" : i < j ? "upper" : "lower",
    )
end

"""
    extract_Sigma_table(fit::Union{WideGaussianFit,BetaGroupedFit}; level = :unit,
                        part = :total, measure = :covariance, entries = :unique,
                        link_residual = :auto, format = :native, kwargs...)

Return the point covariance report as a vector of named rows.
Use `format = :report` to display reader-facing columns and keep the full
original rows available through indexing and Tables.jl. Use
`measure = :correlation` with the total covariance, or `part = :unique`
for the response-specific diagonal variances. The report traverses columns
first and uses the fitted response names. For grouped Beta, pass `y` for
the total covariance with link residuals and `response_names` to label it.
"""
extract_Sigma_table(fit::_SigmaTableFit; kwargs...) = _formatted_sigma_point_report(fit; kwargs...)

function _formatted_sigma_point_report(fit; format = :native, kwargs...)
    layout = _sigma_choice(format, "format", ("native", "report"))
    rows = _sigma_point_report(fit; kwargs...)
    return layout == "report" ? _ReportableCovarianceTable(rows) : rows
end

"""
    extract_Sigma_table(fit::GllvmFit; format = :native, level = :unit, part = :total, kwargs...)

Keep the native three-column covariance rows by default. For a long
Gaussian model with a single loadings-only unit tier, fit with
`keep_data = true` and use `format = :report` to display the named table.
The estimate column follows the covariance or correlation `measure`.
"""
function extract_Sigma_table(fit::GllvmFit; format = :native,
                             level = :unit, part = :total, kwargs...)
    layout = _sigma_choice(format, "format", ("native", "report"))
    if layout == "native"
        return invoke(extract_Sigma_table, Tuple{_GllvmOrTwoLevel}, fit; level, part, kwargs...)
    end
    return _ReportableCovarianceTable(_sigma_point_report(fit; level, part, kwargs...))
end

_sigma_table_payload(fit::WideGaussianFit; kwargs...) =
    extract_Sigma(fit; _skip_info = true, kwargs...)
_sigma_table_payload(fit::BetaGroupedFit; kwargs...) = extract_Sigma(fit; kwargs...)

function _sigma_table_payload(fit::GllvmFit; kwargs...)
    saved = get(fit.pars, :training_frame, nothing)
    info = saved === nothing ? nothing : get(saved, :comparison, nothing)
    info === nothing && throw(ArgumentError(
        "The named covariance report requires fitted response labels. Use keep_data = true when fitting a long Gaussian formula."))
    model = fit.model
    model.K > 0 && model.K_W == 0 && model.K_phy == 0 &&
        !model.has_diag && !model.has_phy_unique || throw(ArgumentError(
            "The named covariance report requires a single loadings-only unit tier."))
    return _gaussian_unit_sigma(fit, String.(info.responses); _skip_info = true, kwargs...)
end

function _sigma_point_report(fit; level=:unit, part=:total, measure=:covariance,
                             entries=:unique, link_residual=:auto, kwargs...)
    part = _sigma_choice(part, "part", ("total", "shared", "unique"))
    measure = _sigma_choice(measure, "measure", ("covariance", "correlation"))
    entries = _sigma_choice(entries, "entries", ("unique", "all", "upper", "lower", "offdiag", "diag"))
    _sigma_choice(link_residual, "link_residual", ("auto", "none"))
    measure == "correlation" && part != "total" &&
        throw(ArgumentError("measure = :correlation requires part = :total."))
    levels = level isa Union{AbstractVector,Tuple} ? level : (level,)
    requested = map(_sigma_tier, levels)
    ("unit" in requested || (length(requested) == 1 && only(requested) == "all")) ||
        throw(ArgumentError("None of the requested covariance levels are present. Available: unit."))
    payload = _sigma_table_payload(fit; part, link_residual, kwargs...)
    validation = fit isa BetaGroupedFit ? "Julia-bridge covariance/ordination extractor (partial)" :
                                          "Sigma/Psi summary table (point estimates only)"
    return _sigma_table_rows(payload, part, measure, entries, validation)
end

function _sigma_table_rows(payload, part, measure, entries, validation)
    if part == "unique"
        return [_sigma_report_row(payload.s.names, i, i, payload.s[i], part, "Psi",
                                  "latent", validation, payload.level) for i in eachindex(payload.s)]
    end
    iscor = measure == "correlation"
    values = iscor ? payload.R : payload.Sigma
    return [_sigma_report_row(values.rownames, i, j, values[i,j], part,
                              iscor ? "R" : "Sigma", iscor ? "correlation" : "latent", validation, payload.level)
            for j in axes(values, 2) for i in axes(values, 1)
            if _sigma_entry_selected(entries, i, j, values[i,j])]
end

"""
    compare_Sigma_table(x, truth; measure = :covariance, truth_names = nothing, kwargs...)

Compare point covariance rows to a square reference matrix. Pass a supported
fit or the rows returned by [`extract_Sigma_table`](@ref). A labeled reference
matrix matches by response name. Supply `truth_names` for a plain matrix in a
different response order. `measure = :correlation` standardizes the reference
covariance before comparing.
"""
compare_Sigma_table(fit::_SigmaTableFit, truth::AbstractMatrix; kwargs...) =
    _compare_fitted_sigma_table(fit, truth; kwargs...)

function _compare_fitted_sigma_table(fit, truth; measure = :covariance, truth_names = nothing, kwargs...)
    rows = extract_Sigma_table(fit; measure, kwargs...)
    return compare_Sigma_table(rows, truth; measure, truth_names)
end

function compare_Sigma_table(rows::AbstractVector{<:NamedTuple}, truth::AbstractMatrix;
                             measure = :covariance, truth_names = nothing)
    measure = _sigma_choice(measure, "measure", ("covariance", "correlation"))
    isempty(rows) && throw(ArgumentError("No Sigma table rows to compare."))
    all(row -> all(k -> hasproperty(row, k), (:trait_i, :trait_j, :estimate)), rows) ||
        throw(ArgumentError("The report needs trait_i, trait_j and estimate columns."))
    size(truth, 1) == size(truth, 2) || throw(ArgumentError("truth must be a square matrix."))
    all(x -> ismissing(x) || x isa Real, truth) ||
        throw(ArgumentError("truth must be a numeric matrix."))
    row_labels = if truth_names !== nothing
        string.(collect(truth_names))
    elseif truth isa _GaussianNamedMatrix
        truth.rownames == collect(truth.colnames) ||
            throw(ArgumentError("truth row names and column names must match."))
        truth.rownames
    else
        unique(vcat([string(row.trait_i) for row in rows], [string(row.trait_j) for row in rows]))
    end
    length(row_labels) == size(truth, 1) && allunique(row_labels) ||
        throw(ArgumentError("Supply one unique truth name per response."))
    index = Dict(label => i for (i, label) in enumerate(row_labels))
    values = Float64.(coalesce.(truth, NaN))
    if measure == "correlation"
        deviations = sqrt.(ifelse.(diag(values) .>= 0, diag(values), NaN))
        values = values ./ (deviations * deviations')
        values[diagind(values)] .= 1
    end
    return map(rows) do row
        i = get(index, string(row.trait_i), 0)
        j = get(index, string(row.trait_j), 0)
        i > 0 && j > 0 || throw(ArgumentError("truth is missing a response label in the report."))
        reference = isnan(values[i,j]) ? missing : values[i,j]
        error = row.estimate - reference
        status = coalesce(isfinite(row.estimate) & isfinite(reference), false) ? "compared" : "missing"
        merge(row, (; truth = reference, error, abs_error = abs(error), comparison_status = status))
    end
end

include("r_api_sigma_comparison_plot.jl")
