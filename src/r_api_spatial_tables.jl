_spatial_has_loadings(fit::_SpatialGaussianFormulaFit) = !(fit.fit isa SPDEIndepFit)

function _spatial_table_tier(level)
    if level in (:spde, "spde")
        @warn "The covariance level spde is deprecated. Use spatial." maxlog=1
        return "spatial"
    end
    return _sigma_tier(level)
end


"""
    extract_Sigma_table(fit::_SpatialGaussianFormulaFit; level=:unit, part=:total,
                        measure=:covariance, entries=:unique, link_residual=:auto)

Report named covariance entries for a fitted Gaussian spatial field. Select
level :spatial or :all. Covariances describe the field coefficients before
mesh projection. Use measure :correlation with part :total. The unique
component always lists the diagonal variances. Other components honor the
requested triangle or entry selection in column order.
"""
function extract_Sigma_table(fit::_SpatialGaussianFormulaFit; level=:unit, part=:total,
                             measure=:covariance, entries=:unique, link_residual=:auto)
    part = _sigma_choice(part, "part", ("total", "shared", "unique"))
    measure = _sigma_choice(measure, "measure", ("covariance", "correlation"))
    entries = _sigma_choice(entries, "entries", ("unique", "all", "upper", "lower", "offdiag", "diag"))
    _sigma_choice(link_residual, "link_residual", ("auto", "none"))
    measure == "correlation" && part != "total" &&
        throw(ArgumentError("measure = :correlation requires part = :total."))
    _spatial_has_loadings(fit) || throw(ArgumentError("No covariance levels found in the fit."))
    levels = level isa Union{AbstractVector,Tuple} ? level : (level,)
    requested = map(_spatial_table_tier, levels)
    ("spatial" in requested || (length(requested) == 1 && only(requested) == "all")) ||
        throw(ArgumentError("None of the requested covariance levels are present. Available: spatial."))
    payload = _spatial_field_covariance(fit, Symbol(part))
    return _sigma_table_rows(payload, part, measure, entries, "Sigma/Psi summary table (point estimates only)")
end

"""
    compare_Sigma_table(fit::_SpatialGaussianFormulaFit, truth; level=:unit, measure=:covariance, truth_names=nothing)

Match selected fitted spatial entries to a reference matrix by response
name. Supply level :spatial and compare on the field coefficient scale.
An unnamed truth matrix can use a different response order when truth_names
specifies its axes.
"""
function compare_Sigma_table(fit::_SpatialGaussianFormulaFit, truth::AbstractMatrix;
                             measure=:covariance, truth_names=nothing, kwargs...)
    rows = extract_Sigma_table(fit; measure, kwargs...)
    return compare_Sigma_table(rows, truth; measure, truth_names)
end

_correlation_report_tiers(fit::_SpatialGaussianFormulaFit) =
    _spatial_has_loadings(fit) ? ["spatial"] : String[]

_correlation_report_names(fit::_SpatialGaussianFormulaFit, ::Nothing) = fit.response_labels
_correlation_report_count(fit::_SpatialGaussianFormulaFit, _) = length(fit.unit_labels)

function _correlation_report_covariance(fit::_SpatialGaussianFormulaFit, _, _)
    core = fit.fit
    # One loading axis without a unique field gives exact boundary
    # correlations. Rounding must not create finite Fisher-z intervals.
    if core isa SPDELatentFit && size(core.Λ, 2) == 1
        return _rank_one_report_correlation(core.Λ)
    end
    return coalesce.(Matrix(_spatial_field_covariance(fit, :total).R), NaN)
end

"""
    extract_correlations(fit::_SpatialGaussianFormulaFit; tier=:all, pair=nothing,
                         level=0.95, method=:none, n_eff=nothing, entries=:unique)

Report paired spatial field correlations. The default gives point estimates
for all fitted pairs. Select two response names or positions with pair,
or use entries :all to include both triangles and the fixed diagonal.

Fisher-z intervals are heuristic. The default effective sample size
counts fitted units. Use n_eff to supply another count. The wald spelling
uses the same calculation. For the spatial tier a bootstrap request
returns the pinned Fisher-z Wald fallback and its uncalibrated status.
"""
function extract_correlations(fit::_SpatialGaussianFormulaFit; tier=:all, pair=nothing,
                              level=0.95, method=:none, n_eff=nothing, nsim=500, seed=nothing,
                              link_residual=:auto, entries=:unique, format=:r_table)
    format === :r_table || throw(ArgumentError("Use format = :r_table for a spatial correlation report."))
    if method in (:profile, "profile")
        throw(ArgumentError("Nonlinear profile intervals for correlations are not currently available."))
    end
    # Let the common report validate the pair, entry and confidence options.
    levels = tier isa Union{AbstractVector,Tuple} ? tier : (tier,)
    selected = map(t -> t in (:spde, "spde") ? _spatial_table_tier(t) : t, levels)
    bootstrap = method in (:bootstrap, "bootstrap")
    rows = _correlation_report(fit; tier=selected, pair, level,
                               method=bootstrap ? "fisher-z" : method, n_eff, link_residual, entries)
    bootstrap || return rows
    @info "Bootstrap intervals are unavailable for the spatial tier. Using Fisher-z Wald limits."
    return _CorrelationReportRow[
        row.method == "fixed" ? row :
        merge(row, (; method=row.method == "fisher-z" ? "wald" : row.method,
                     interval_status="target_specific_uncalibrated"))
        for row in rows
    ]
end
