const _CorrelationReportRow = NamedTuple{
    (:tier, :trait_i, :trait_j, :correlation, :lower, :upper, :method, :interval_status),
    Tuple{String,String,String,Union{Missing,Float64},Union{Missing,Float64},
          Union{Missing,Float64},String,String},
}

_correlation_report_tiers(fit::WideGaussianFit) =
    fit.fit isa GaussianPerVarFit || size(_loadings(fit.fit), 2) > 0 ? ["unit"] : String[]
function _correlation_report_tiers(fit::GroupedGaussianFit)
    return [String(tier) for tier in (:unit, :unit_obs) if any(t -> t.name === tier, fit.terms)]
end

_correlation_report_names(fit::WideGaussianFit, names) =
    _bridge_prediction_names(something(names, fit.traits), length(fit.traits), "trait")
_correlation_report_names(fit::GroupedGaussianFit, names) =
    _bridge_prediction_names(names, fit.response_shape[1], "trait")

# A single loading axis without a diagonal has exact ±1 correlations whenever
# both loadings are nonzero. Avoid rounding them into the Fisher-z domain.
function _rank_one_report_correlation(loadings)
    signs = map(x -> iszero(x) ? NaN : sign(x), vec(loadings))
    return signs * signs'
end

function _correlation_report_covariance(fit::WideGaussianFit, tier, link_residual)
    loads = _loadings(fit.fit)
    fit.fit isa GllvmFit && size(loads, 2) == 1 && return _rank_one_report_correlation(loads)
    return extract_Sigma(fit; level = tier, link_residual, _skip_info = true).R
end

function _correlation_report_covariance(fit::GroupedGaussianFit, tier, _)
    index = findfirst(t -> t.name === Symbol(tier), fit.terms)
    term = fit.terms[index]
    if term.mode === :latent && term.rank == 1 && !term.unique
        covariance = fit.term_covariances[index]
        pivot = argmax(diag(covariance))
        return _rank_one_report_correlation(view(covariance, :, pivot))
    end
    return _cov2cor(fit.term_covariances[index])
end

_correlation_report_count(fit::WideGaussianFit, _) = length(fit.units)
function _correlation_report_count(fit::GroupedGaussianFit, tier)
    index = findfirst(t -> t.name === Symbol(tier), fit.terms)
    return size(fit.incidences[index], 2)
end

function _correlation_report_pair(pair, labels)
    pair isa Union{Tuple,AbstractVector} && length(pair) == 2 ||
        throw(ArgumentError("pair must contain two distinct response labels or positions."))
    if all(x -> x isa Real && !(x isa Bool) && isfinite(x) && isinteger(x) && 1 <= x <= length(labels), pair)
        pair = map(Int, pair)
    end
    indices = _cross_table_indices(pair, labels, "pair")
    return [extrema(indices)]
end

function _correlation_report_pairs(p, entries)
    if entries == "unique"
        return [(i, j) for j in 2:p for i in 1:j-1]
    end
    return [(i, j) for j in 1:p for i in 1:p if entries == "all" || i != j]
end

function _correlation_report_row(tier, labels, i, j, rho, method, halfwidth)
    if i == j
        return (; tier, trait_i = labels[i], trait_j = labels[j], correlation = 1.0,
                lower = missing, upper = missing, method = "fixed", interval_status = "none")
    end
    status = method == "none" ? "none" : "heuristic_unvalidated"
    label = method != "none" && halfwidth === nothing ? "(unavailable)" : method
    lower = upper = missing
    if halfwidth !== nothing && isfinite(rho) && abs(rho) < 1
        z = atanh(rho)
        lower, upper = tanh(z - halfwidth), tanh(z + halfwidth)
    end
    return (; tier, trait_i = labels[i], trait_j = labels[j], correlation = isnan(rho) ? missing : rho,
            lower, upper, method = label, interval_status = status)
end

function _correlation_report(fit; tier = :all, pair = nothing, level = nothing,
                             method = :none, n_eff = nothing, link_residual = :auto,
                             entries = :unique, response_names = nothing)
    method = method === :fisher_z ? "fisher-z" : method
    method in (:profile, "profile") &&
        throw(ArgumentError("Nonlinear profile intervals for correlations are not currently available."))
    method = _sigma_choice(method, "method", ("none", "fisher-z", "wald"))
    if method == "wald"
        @info "The wald method uses Fisher-z intervals. Use fisher-z for new calls." maxlog = 1
    end
    entries = _sigma_choice(entries, "entries", ("unique", "all", "offdiag"))
    link_residual = _sigma_choice(link_residual, "link_residual", ("auto", "none"))
    pair === nothing || entries == "unique" ||
        throw(ArgumentError("Use entries = :unique when supplying pair."))
    n_eff === nothing || (n_eff isa Real && isfinite(n_eff) && 4 <= n_eff < typemax(Int)) ||
        throw(ArgumentError("n_eff must be a finite number of at least 4."))
    confidence = level === nothing ? 0.95 : level
    if method != "none"
        confidence isa Real && 0 < confidence < 1 ||
            throw(ArgumentError("level must be a confidence level between 0 and 1."))
    end
    cutoff = method == "none" ? nothing : quantile(Normal(), 1 - (1 - confidence) / 2)
    available = _correlation_report_tiers(fit)
    requested = tier isa Union{Tuple,AbstractVector} ? tier : (tier,)
    requested = length(requested) == 1 && only(requested) in (:all, "all") ?
                available : intersect(map(_sigma_tier, collect(requested)), available)
    isempty(requested) && throw(ArgumentError("None of the requested covariance tiers are present. Available: $(join(available, ", "))."))
    labels = _correlation_report_names(fit, response_names)
    pairs = pair === nothing ? _correlation_report_pairs(length(labels), entries) :
                               _correlation_report_pair(pair, labels)
    rows = _CorrelationReportRow[]
    for name in requested
        R = _correlation_report_covariance(fit, name, link_residual)
        width = nothing
        if cutoff !== nothing
            count = n_eff === nothing ? _correlation_report_count(fit, name) : trunc(Int, n_eff)
            if count === nothing || count < 4
                @warn "Fisher-z intervals are unavailable for $name because the effective sample size is missing or below 4. Supply n_eff to use an explicit effective sample size."
            else
                width = cutoff / sqrt(count - 3)
            end
        end
        for (i, j) in pairs
            push!(rows, _correlation_report_row(name, labels, i, j, R[i, j], method, width))
        end
    end
    return rows
end

"""
    extract_correlations(fit::Union{WideGaussianFit,GroupedGaussianFit}; level = :unit)
    extract_correlations(fit; format = :r_table, tier = :all, pair = nothing,
                         level = 0.95, method = :none, n_eff = nothing,
                         link_residual = :auto, entries = :unique, response_names = nothing)

Read the native correlation matrix for one tier or the R-style table for
one or more tiers. The table reports point correlations by default.
Use `method = "fisher-z"` for heuristic intervals, or `"wald"` for the
same computation with the old R method label. `level` specifies the
confidence level for the table and selects a covariance tier for the matrix.
The default effective sample size counts fitted groups at the selected tier.
Use `n_eff` to request an explicit count.

Use `format = :report` for the same table with a reader-facing display.
Indexing and Tables.jl still expose the full original rows.
The default table returns unique response pairs. Use `entries = :offdiag`
for mirrored off-diagonal rows or `:all` to include the fixed diagonal.
`pair` takes two fitted names or positions when `entries = :unique`.
"""
function extract_correlations(fit::Union{WideGaussianFit,GroupedGaussianFit};
                              level = nothing, format = :native, kwargs...)
    if format === :native
        isempty(kwargs) || throw(ArgumentError("The report options require format = :r_table or :report."))
        tier = level === nothing ? "unit" : _sigma_tier(level)
        tier in _correlation_report_tiers(fit) ||
            throw(ArgumentError("The fit has no $tier covariance tier."))
        if fit isa WideGaussianFit
            return extract_Sigma(fit; level = tier, _skip_info = true).R
        end
        index = findfirst(t -> t.name === Symbol(tier), fit.terms)
        return _cov2cor(fit.term_covariances[index])
    end
    format === :r_table || format === :report ||
        throw(ArgumentError("format must be :native, :r_table, or :report."))
    rows = _correlation_report(fit; level, kwargs...)
    return format === :report ? _ReportableCovarianceTable(rows) : rows
end
