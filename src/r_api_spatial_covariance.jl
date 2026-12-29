function _spatial_field_components(fit::SPDEIndepFit)
    term = fit.common ? "spatial_indep(common=true)" : "spatial_indep()"
    throw(ArgumentError("The fixed-strength `$term` has no loading covariance at level = :spatial."))
end

_spatial_field_components(fit::SPDELatentFit) =
    (fit.Λ ./ fit.τ, zeros(length(fit.β)),
     "The spatial tier has no unique field, so its total equals the shared loading covariance.")

_spatial_field_components(fit::_SpatialGaussianUniqueFit) =
    (fit.Λ, fit.ψ,
     "The spatial tier includes a response-specific field, so its total includes the unique diagonal.")

function _spatial_covariance_option(option, choices, name)
    option isa Union{Symbol,AbstractString} && Symbol(option) in choices ||
        throw(ArgumentError("$name must be one of $(join(choices, ", "))."))
    return Symbol(option)
end

function _spatial_field_covariance(fit::_SpatialGaussianFormulaFit, part)
    Λ, diagonal, advisory = _spatial_field_components(fit.fit)
    labels = fit.response_labels
    part = part === :psi ? :unique : part
    metadata = (; level="spatial", part=String(part), note=[advisory])
    part === :unique && return (; s=_GaussianNamedVector(copy(diagonal), copy(labels)), metadata...)
    shared = Λ * Λ'
    covariance = part === :shared ? shared : shared + Diagonal(diagonal)
    named = _GaussianNamedMatrix(covariance, copy(labels), Tuple(labels))
    part === :shared && return (; Sigma=named, metadata...)
    scales = [isfinite(v) && v > 0 ? sqrt(v) : missing for v in diag(covariance)]
    correlations = [covariance[i, j] / (scales[i] * scales[j]) for i in eachindex(scales), j in eachindex(scales)]
    return (; Sigma=named, R=_GaussianNamedMatrix(correlations, copy(labels), Tuple(labels)),
            metadata...)
end

"""
    extract_Sigma(fit::_SpatialGaussianFormulaFit; level=:unit, part=:total, link_residual=:auto)

Select `level=:spatial` to report the response covariance of a fitted
dependent or latent Gaussian spatial field. The covariance is on the
field coefficient scale, before projection to locations. Its shared part
is the loading covariance. The unique part is the named field variance
diagonal, with zeros if the model has no unique field. The total is
their sum and includes a correlation matrix.

The spatial tier excludes independent Gaussian observation noise.
The default unit tier returns `nothing` for these spatial-only fits.
The pinned fixed-strength scalar and independent formulas refuse a
spatial loading covariance.
"""
function extract_Sigma(fit::_SpatialGaussianFormulaFit; level=:unit, part=:total, link_residual=:auto)
    level = _spatial_covariance_option(level, (:unit, :unit_obs, :spatial, :B, :W, :spde), "level")
    part = _spatial_covariance_option(part, (:total, :shared, :unique, :psi), "part")
    _spatial_covariance_option(link_residual, (:auto, :none), "link_residual")
    if level in (:B, :W, :spde)
        replacement = level === :B ? :unit : level === :W ? :unit_obs : :spatial
        @warn "The covariance level $level is deprecated. Use $replacement." maxlog=1
        level = replacement
    end
    level === :spatial || return nothing
    report = _spatial_field_covariance(fit, part)
    @info only(report.note)
    return report
end

"""
    extract_Omega(fit::_SpatialGaussianFormulaFit; tiers=nothing, link_residual=:auto)

Return the named covariance and correlation for explicitly selected tiers.
Use `tiers=:spatial` for a spatial field. Omission uses the usual automatic
selection, which has no available tier on these spatial-only fits. Gaussian
observation noise stays outside the field covariance.
"""
function extract_Omega(fit::_SpatialGaussianFormulaFit; tiers=nothing, link_residual=:auto)
    _spatial_covariance_option(link_residual, (:auto, :none), "link_residual")
    tiers === nothing && throw(ArgumentError("No covariance tiers available in this fit. Supply tiers = :spatial."))
    selection = tiers isa Union{Symbol,AbstractString} ? (tiers,) : tiers
    structured = if selection isa Union{Tuple,AbstractVector} &&
                    any(tier -> tier in (:spatial, "spatial", :spde, "spde"), selection)
        report = _spatial_field_covariance(fit, :total)
        spatial = (Matrix(report.Sigma), report.note)
        Dict("spatial" => spatial, "spde" => spatial)
    else
        nothing
    end
    labels = fit.response_labels
    return _omega_report(nothing, labels, false, () -> zeros(length(labels));
                         tiers, link_residual, structured)
end

"""
    extract_residual_split(fit::_SpatialGaussianFormulaFit)

Report the fitted responses with zero link-implicit residual variance and
zero observation-level diagonal term. This report excludes the independent
Gaussian observation variance used in the fitted likelihood.
"""
function extract_residual_split(fit::_SpatialGaussianFormulaFit)
    labels = fit.response_labels
    return _residual_split_table(labels, zeros(length(labels)), zeros(length(labels)))
end

sigma(::_SpatialGaussianFormulaFit) = throw(ArgumentError(
    "sigma() is not defined for multivariate GLLVM fits. Use extract_Sigma for fitted Gaussian covariance components."))
