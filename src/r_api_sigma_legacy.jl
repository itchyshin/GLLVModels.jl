function _sigma_legacy_rule(rule)
    rule isa Union{Symbol,AbstractString} && Symbol(rule) in (:native, :gllvmtmb) ||
        throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    return Symbol(rule)
end

function _sigma_legacy_payload(fit, level; kwargs...)
    (haskey(kwargs, :level) || haskey(kwargs, :part)) &&
        throw(ArgumentError("Use extract_Sigma to select a level or part."))
    return extract_Sigma(fit; level, part=:total, kwargs...)
end

"""
    extract_Sigma_B(fit; kwargs...)

Return the between-unit covariance and correlation as `Sigma_B` and
`R_B`. Returns `nothing` if the selected extractor reports an absent tier.

Use [`extract_Sigma`](@ref) with `level = :unit` in new code. Additional
keywords go to that method. For a grouped Beta fit, pass
`link_residual = :none` for the latent covariance used by R's legacy call.
"""
function extract_Sigma_B(fit; kwargs...)
    out = _sigma_legacy_payload(fit, :unit; kwargs...)
    out === nothing && return nothing
    return (Sigma_B = out.Sigma, R_B = out.R)
end

"""
    extract_Sigma_W(fit; kwargs...)

Return the within-unit covariance and correlation as `Sigma_W` and
`R_W`. Returns `nothing` if the selected extractor reports an absent tier.

Use [`extract_Sigma`](@ref) with `level = :unit_obs` in new code. For a
single-tier `GllvmFit`, the native report includes the observation variance.
Pass `rule = :gllvmtmb` to report an absent within-unit tier as `nothing`.
"""
function extract_Sigma_W(fit; kwargs...)
    out = _sigma_legacy_payload(fit, :unit_obs; kwargs...)
    out === nothing && return nothing
    return (Sigma_W = out.Sigma, R_W = out.R)
end
