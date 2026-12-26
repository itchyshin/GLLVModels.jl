struct NamedVector <: AbstractVector{Float64}
    values::Vector{Float64}
    names::Vector{String}
end

Base.size(result::NamedVector) = size(result.values)
Base.IndexStyle(::Type{NamedVector}) = IndexLinear()
Base.getindex(result::NamedVector, i::Int) = result.values[i]
Base.getindex(result::NamedVector, i::AbstractString) = result.values[_name_index(result.names, i)]

"""
    GLLVModels.R.extract_Sigma(fit; level = "unit", part = "total", link_residual = "auto")

Extract the unit-level covariance or one of its components from a
one-row-per-unit Gaussian fit. `part = "shared"` gives the loading
covariance. `part = "unique"` (or `"psi"`) gives the trait-specific
diagonal variances. `"total"` returns both the unit covariance and its
correlation matrix. The unit covariance excludes the observation
residual, which is reported separately by `GLLVModels.R.VP`.
"""
function extract_Sigma(object::GaussianFit; level = "unit", part = "total", link_residual = "auto")
    level isa AbstractString || throw(ArgumentError("level must be the name of a covariance tier."))
    part isa AbstractString && part in ("total", "shared", "unique", "psi") ||
        throw(ArgumentError("part must be total, shared, unique or psi."))
    link_residual isa AbstractString && link_residual in ("auto", "none") ||
        throw(ArgumentError("link_residual must be auto or none."))
    if level == "B"
        @warn "The covariance level B is deprecated. Use unit." maxlog = 1
        level = "unit"
    elseif level == "W"
        @warn "The covariance level W is deprecated. Use unit_obs." maxlog = 1
        level = "unit_obs"
    end
    level == "unit_obs" && return nothing
    level == "unit" || throw(ArgumentError("This fit has no covariance tier at level $(repr(level))."))

    fit = object.fit
    traits = object.traits
    columns = Tuple(traits)
    has_unique = fit isa GLLVModels.GaussianPerVarFit
    diagonal = has_unique ? fit.ψ² : zeros(length(traits))
    note = String[]
    if part == "unique" || part == "psi"
        return (; s = NamedVector(copy(diagonal), copy(traits)), level, part = "unique", note)
    end

    loadings = GLLVModels._loadings(fit)
    covariance = loadings * loadings'
    if part == "shared"
        return (; Sigma = NamedMatrix(covariance, copy(traits), columns), level, part, note)
    end
    if has_unique
        for i in eachindex(diagonal)
            covariance[i, i] += diagonal[i]
        end
    else
        push!(note, "Unit covariance contains only the shared loading covariance. Use unique = true to estimate per-trait diagonal variances.")
        @info only(note)
    end
    sigma = NamedMatrix(covariance, copy(traits), columns)
    correlation = NamedMatrix(GLLVModels._cov2cor(covariance), copy(traits), columns)
    return (; Sigma = sigma, R = correlation, level, part, note)
end
