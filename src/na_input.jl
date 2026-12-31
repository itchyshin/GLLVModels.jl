# NA input on the Gaussian fitters that have no `mask` (and so no way to use a missing cell).
#
# These fitters already accept any `AbstractMatrix` for `Y`, so a `Matrix{Union{Missing,T}}` reaches
# the body and used to fail there with a `MethodError` from a `convert` (or, for `em_fa`, NaN went
# through to an all-NaN result without a word). `_refuse_na_response` is a check only: it throws a
# typed ArgumentError naming the fitter, the count and the first cell, and returns `nothing`.
# `_complete_response` runs that check and, when the eltype still includes `Missing`, copies to a
# concrete real matrix (the em_fa pattern). Fitters typed `AbstractMatrix{<:Real}` get a forwarding
# method below: a Union eltype used to find no method at all (#1147).
# `fit_gaussian_gllvm` / `fit_gaussian_pervar_gllvm` derive a mask from `missing` and are not touched.
function _refuse_na_response(caller::AbstractString, Y::AbstractMatrix; nan::Bool = false)
    if Missing <: eltype(Y) && any(ismissing, Y)
        bad = findall(ismissing, Y)
        throw(ArgumentError("$caller does not accept `missing` in `Y`: $(length(bad)) missing " *
            "cell(s), first at (row, column) = ($(bad[1][1]), $(bad[1][2])). This fitter has no " *
            "`mask`; remove or impute the missing cells, or use `fit_gaussian_gllvm`, which " *
            "derives a mask from `missing`."))
    end
    # The values decide, not the eltype: a `Matrix{Real}` can hold a NaN too.
    # Integers are always finite, and an integer matrix is not read here.
    if nan && !(nonmissingtype(eltype(Y)) <: Integer) && any(x -> x isa Real && !isfinite(x), Y)
        for (kind, test) in (("NaN", isnan), ("Inf", isinf))
            bad = findall(x -> x isa Real && test(x), Y)
            isempty(bad) || throw(ArgumentError("$caller does not accept $kind in `Y`: $(length(bad)) $kind cell(s), " *
                "first at (row, column) = ($(bad[1][1]), $(bad[1][2]))."))
        end
    end
    return nothing
end

# Refuse missing/NaN, then drop a Union eltype that has nothing missing so later BLAS/Symmetric
# paths see a concrete real matrix (Julia 1.10 otherwise takes the generic kernel or MethodErrors).
function _complete_response(caller::AbstractString, Y::AbstractMatrix; nan::Bool = true)
    _refuse_na_response(caller, Y; nan = nan)
    return Missing <: eltype(Y) ? Matrix{nonmissingtype(eltype(Y))}(Y) : Y
end

# `source_fit.jl` is included before this file. The Real method is more specific than this
# Union method, so a plain `Matrix{Float64}` still hits `AbstractMatrix{<:Real}`.
function fit_gaussian_sources(Y::AbstractMatrix{<:Union{Missing,Real}}; reml::Bool = false, kwargs...)
    reml && return _fit_sources_reml(Y; kwargs...)          # REML takes missing cells
    return fit_gaussian_sources(_complete_response("fit_gaussian_sources", Y); kwargs...)
end
