# Known sampling covariance for meta-analytic GLLVMs.
#
# gllvmTMB (R/two-stage.R, R/brms-sugar.R at 1763c294): `block_V` builds the
# n × n sampling matrix; `meta_V` / `meta_known_V` are formula markers. The
# matrix is supplied separately as `known_V` and enters the linear predictor
# as an `equalto` term. The unexported fits live in meta_v_fit.jl (Gaussian
# σ² still estimated) and meta_v_extra.jl (Poisson log-link Laplace, and the
# known_sigma_eps == 0 paired-kernel marginal). This file is the matrix
# builder and the markers only.

"""
    MetaVTerm

EXPERIMENTAL: marker returned by [`meta_V`](@ref) and [`meta_known_V`](@ref). `type` is
`"exact"`. The known matrix is not stored on the marker.

Unexported fits consume this marker: `_fit_gaussian_known_v`,
`_fit_poisson_known_v`, and `_fit_gaussian_exact_pair`.
"""
struct MetaVTerm
    type::String
end

function Base.show(io::IO, marker::MetaVTerm)
    print(io, "meta_V(type = \"", marker.type, "\")")
end

function _meta_v_check_type(type::AbstractString)
    if type != "exact" && type != "proportional"
        throw(ArgumentError(
            "meta_V type must be \"exact\" or \"proportional\"; got \"$(type)\". " *
            "Use meta_V(V; type=\"exact\")."))
    end
    if type == "proportional"
        throw(ArgumentError(
            "meta_V(type = \"proportional\") is not implemented. " *
            "The supported route is exact additive known sampling covariance. " *
            "Use meta_V(V; type=\"exact\") and pass the matrix as known_V."))
    end
    return String(type)
end

"""
    meta_V(V; type::AbstractString = "exact") -> MetaVTerm

EXPERIMENTAL: formula marker for a known sampling covariance. This is the Julia name of
gllvmTMB's `meta_V(V = V)`.

`V` names the marker and is not stored. In gllvmTMB the matrix is passed
separately as `known_V` (build it with [`block_V`](@ref)). `type = "exact"`
is the implemented mode. `type = "proportional"` is refused, matching the
gllvmTMB formula parser, which rejects that mode instead of treating it as
exact. A direct `meta_V(..., type = "proportional")` call in R returns
without checking; the check lives in the parser. Julia has no `meta_V`
formula desugarer yet, so the constructor applies that parser check.

The marker does not store `V` and does not fit a model. Internal ML fits
(`_fit_gaussian_known_v`, `_fit_poisson_known_v`, `_fit_gaussian_exact_pair`) are not exported.

See also [`meta_known_V`](@ref), [`block_V`](@ref).
"""
function meta_V(V; type::AbstractString="exact")
    _meta_v_check_type(type)
    return MetaVTerm("exact")
end
meta_V(V, type::AbstractString) = meta_V(V; type=type)
meta_V(; V, type::AbstractString="exact") = meta_V(V; type=type)

"""
    meta_known_V(V; type::AbstractString = "exact") -> MetaVTerm

EXPERIMENTAL: deprecated alias of [`meta_V`](@ref). gllvmTMB soft-deprecates
`meta_known_V()` in favour of `meta_V()` as of 0.2.0. A direct call warns
once per session and returns the same [`MetaVTerm`](@ref).
"""
function meta_known_V(V; type::AbstractString="exact")
    @warn "meta_known_V() was deprecated in gllvmTMB 0.2.0 in favour of meta_V(). Both markers record the same type." maxlog=1
    return meta_V(V; type=type)
end
meta_known_V(V, type::AbstractString) = meta_known_V(V; type=type)
meta_known_V(; V, type::AbstractString="exact") = meta_known_V(V; type=type)

function _block_v_label(s)
    if s isa Missing
        throw(ArgumentError(
            "study_id must not contain NA. Drop or impute the missing study labels before calling block_V."))
    elseif s isa Bool
        throw(ArgumentError("study_id entries must be strings, symbols, or integers; got a Bool."))
    elseif s isa Integer
        return string(s)
    elseif s isa AbstractFloat
        isfinite(s) || throw(ArgumentError(
            "study_id must not contain NA. Drop or impute the missing study labels before calling block_V."))
        isinteger(s) || throw(ArgumentError(
            "Non-integer numeric study_id is not accepted. Pass character labels (R's factor labels) instead of $s."))
        return string(Integer(s))
    elseif s isa AbstractString
        return String(s)
    elseif s isa Symbol
        return String(s)
    else
        throw(ArgumentError(
            "study_id entries must be strings, symbols, or integers; got $(typeof(s))."))
    end
end

function _block_v_labels(study_id)
    study_id isa AbstractVector || throw(ArgumentError("study_id must be a vector."))
    labels = Vector{String}(undef, length(study_id))
    for i in eachindex(study_id)
        labels[i] = _block_v_label(study_id[i])
    end
    return labels
end

_block_v_is_na(x) = x isa Missing || (x isa AbstractFloat && isnan(x))

function _block_v_rho_table(rho_within, levels::Vector{String})
    if rho_within isa Bool
        throw(ArgumentError("rho_within must be a real correlation in (-1, 1), or one named value per study."))
    elseif rho_within isa Real
        _block_v_is_na(rho_within) && throw(ArgumentError(
            "rho_within must not contain NA. Supply a complete within-study correlation, or one named value per study, with no missing entries."))
        value = Float64(rho_within)
        if value <= -1 || value >= 1
            throw(ArgumentError("All rho_within entries must lie strictly in (-1, 1)."))
        end
        return Dict(level => value for level in levels)
    elseif rho_within isa NamedTuple
        names = String[string(k) for k in keys(rho_within)]
        rho_values = [rho_within[k] for k in keys(rho_within)]
        return _block_v_named_rho(names, rho_values, levels)
    elseif rho_within isa AbstractDict
        names = String[]
        values = Any[]
        for (k, v) in pairs(rho_within)
            push!(names, _block_v_label(k))
            push!(values, v)
        end
        return _block_v_named_rho(names, values, levels)
    elseif rho_within isa AbstractVector{<:Pair}
        names = String[]
        values = Any[]
        for p in rho_within
            push!(names, _block_v_label(p.first))
            push!(values, p.second)
        end
        return _block_v_named_rho(names, values, levels)
    elseif rho_within isa AbstractVector
        if any(_block_v_is_na, rho_within)
            throw(ArgumentError(
                "rho_within must not contain NA. Supply a complete within-study correlation, or one named value per study, with no missing entries."))
        end
        if length(rho_within) == 1 && rho_within[1] isa Real && !(rho_within[1] isa Bool)
            value = Float64(rho_within[1])
            if value <= -1 || value >= 1
                throw(ArgumentError("All rho_within entries must lie strictly in (-1, 1)."))
            end
            return Dict(level => value for level in levels)
        end
        throw(ArgumentError("If rho_within is a vector, it must be named with study levels."))
    else
        throw(ArgumentError(
            "rho_within must be a real in (-1, 1) or a named value per study (NamedTuple, Dict, or pairs)."))
    end
end

function _block_v_named_rho(names::Vector{String}, values, levels::Vector{String})
    length(names) == length(values) || throw(ArgumentError("rho_within names and values differ in length."))
    if any(_block_v_is_na, values)
        throw(ArgumentError(
            "rho_within must not contain NA. Supply a complete within-study correlation, or one named value per study, with no missing entries."))
    end
    table = Dict{String,Float64}()
    for (name, value) in zip(names, values)
        (value isa Real && !(value isa Bool)) || throw(ArgumentError("rho_within values must be real."))
        # First name wins, matching R's named-vector subset.
        haskey(table, name) && continue
        table[name] = Float64(value)
    end
    missing_levels = [level for level in levels if !haskey(table, level)]
    if !isempty(missing_levels)
        throw(ArgumentError("Missing rho_within entries for studies: $(join(missing_levels, ", "))."))
    end
    return table
end

"""
    block_V(study_id, sampling_var; rho_within = 0.5) -> Matrix{Float64}

EXPERIMENTAL: build the block-diagonal sampling-variance matrix consumed by [`meta_V`](@ref).

This matches gllvmTMB's `block_V`. Rows with the same study form one
compound-symmetric block

```math
V_s = D_s^{1/2} R_s D_s^{1/2},
```

where `D_s` is diagonal with that study's sampling variances and `R_s` has
ones on the diagonal and `rho_within` off it. Different studies are
independent. `rho_within = 0` returns `Diagonal(sampling_var)` as a dense
matrix. A single-row study stores `sampling_var` on that diagonal entry and
ignores `rho_within`.

`study_id` is a vector of strings, symbols, or integers. Labels follow R's
`factor` on those inputs: integers (and integer-valued floats) become their
decimal labels, and the level order used for named `rho_within` is sorted.
`rho_within` is a scalar in `(-1, 1)`, broadcast to every study, or one
value per study level via a `NamedTuple`, `Dict`, or vector of pairs.
A block of `m > 1` rows is positive definite only when
`rho_within > -1/(m - 1)`; the bound is refused.

Building `V` does not fit a model. The known-V fits are unexported.

```julia
study = ["s1", "s1", "s2", "s2"]
sampling_var = [0.04, 0.04, 0.09, 0.09]
V = block_V(study, sampling_var; rho_within = 0.5)
V[1, 2]          # 0.02
V[3, 4]          # 0.045
V[1, 3]          # 0.0
meta_V(V)        # meta_V(type = "exact")
```
"""
function block_V(study_id, sampling_var; rho_within=0.5)
    labels = _block_v_labels(study_id)
    n = length(labels)
    sampling_var isa AbstractVector || throw(ArgumentError("sampling_var must be a vector."))
    if length(sampling_var) != n
        throw(ArgumentError(
            "length(sampling_var) must equal length(study_id) (got $(length(sampling_var)) vs $(n))."))
    end
    variances = Vector{Float64}(undef, n)
    for i in eachindex(sampling_var)
        v = sampling_var[i]
        if _block_v_is_na(v)
            throw(ArgumentError(
                "sampling_var must not contain NA. Drop or impute the missing sampling variances before calling block_V."))
        end
        v isa Real || throw(ArgumentError("sampling_var entries must be real."))
        v isa Bool && throw(ArgumentError("sampling_var entries must be real variances, not Bool."))
        fv = Float64(v)
        if !isfinite(fv)
            throw(ArgumentError(
                "sampling_var must be finite (got $(v)). Drop rows with a missing or infinite variance before calling block_V."))
        end
        if fv < 0
            throw(ArgumentError("All sampling_var entries must be non-negative."))
        end
        variances[i] = fv
    end
    levels = sort!(unique(labels))
    rho_table = _block_v_rho_table(rho_within, levels)
    for level in levels
        rho = rho_table[level]
        if rho <= -1 || rho >= 1
            throw(ArgumentError("All rho_within entries must lie strictly in (-1, 1)."))
        end
    end
    V = zeros(Float64, n, n)
    sd = sqrt.(variances)
    for level in levels
        idx = findall(==(level), labels)
        m = length(idx)
        rho = rho_table[level]
        if m == 1
            V[idx[1], idx[1]] = variances[idx[1]]
        elseif m > 1
            lower_bound = -1 / (m - 1)
            if rho <= lower_bound
                shown = round(lower_bound; digits=4)
                throw(ArgumentError(
                    "rho_within for study $(level) is too negative for a positive-definite block. " *
                    "A compound-symmetric $(m)x$(m) block needs rho > $(shown) (got $(rho)). " *
                    "The smallest eigenvalue is 1 + (m - 1) * rho, which must be positive."))
            end
            for a in 1:m
                i = idx[a]
                V[i, i] = variances[i]
                for b in (a + 1):m
                    j = idx[b]
                    cov_ij = rho * sd[i] * sd[j]
                    V[i, j] = cov_ij
                    V[j, i] = cov_ij
                end
            end
        end
    end
    return V
end

# R accepts `block_V(study, var, rho)` positionally. The keyword form is the
# one used in the gllvmTMB examples.
function block_V(study_id, sampling_var, rho_within)
    return block_V(study_id, sampling_var; rho_within=rho_within)
end
