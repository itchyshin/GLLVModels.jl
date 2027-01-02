# Helpers for zero-constrained fixed-effect coefficients.
#
# Julia-side fitters see only the already-built design array X[p, n, q], not
# formula column names. The R bridge therefore translates named R-side
# Xcoef_fixed values into a positional mask before calling Julia.

function _fixed_coefficient_count(q::Integer, label::AbstractString)
    !(q isa Bool) && q >= 0 || throw(ArgumentError("$label: q must be non-negative"))
    q <= typemax(Int) || throw(ArgumentError("$label: q must be representable as Int"))
    return Int(q)
end

function _fixed_coefficient_index(raw, q::Int, label::AbstractString)
    if raw isa AbstractString || raw isa Symbol
        i = tryparse(Int, String(raw))
        i === nothing && throw(ArgumentError("$label index $raw is not a valid integer"))
    elseif raw isa Real && isfinite(raw) && isinteger(raw)
        1 <= raw <= q || throw(ArgumentError(
            "$label index $(BigInt(raw)) is outside 1:$q"))
        i = Int(raw)
    else
        throw(ArgumentError("$label index $raw is not a valid integer"))
    end
    1 <= i <= q || throw(ArgumentError(
        "$label index $i is outside 1:$q"))
    return i
end

function _fixed_zero_mask(fixed, q::Integer, label::AbstractString)
    q = _fixed_coefficient_count(q, label)
    mask = falses(q)
    fixed === nothing && return mask

    if fixed isa AbstractVector{Bool}
        length(fixed) == q || throw(ArgumentError(
            "$label must have length q = $q; got $(length(fixed))"))
        mask .= fixed
        return mask
    elseif fixed isa AbstractVector{<:Integer}
        for raw in fixed
            i = _fixed_coefficient_index(raw, q, label)
            mask[i] = true
        end
        return mask
    elseif fixed isa AbstractVector{<:Real}
        vals = collect(fixed)
        if length(vals) == q && all(v -> v == 0 || v == 1, vals)
            mask .= vals .!= 0
            return mask
        elseif all(v -> isfinite(v) && isinteger(v), vals)
            for raw in vals
                i = _fixed_coefficient_index(raw, q, label)
                mask[i] = true
            end
            return mask
        end
        throw(ArgumentError(
            "$label numeric vectors must be a 0/1 mask of length q or integer indices"))
    elseif fixed isa AbstractDict
        for (raw, value) in fixed
            (raw isa Integer || raw isa AbstractString || raw isa Symbol) ||
                throw(ArgumentError("$label index $raw is not a valid integer"))
            i = _fixed_coefficient_index(raw, q, label)
            value isa Number && iszero(value) || throw(ArgumentError(
                "$label only supports zero constraints; index $i has value $value"))
            mask[i] = true
        end
        return mask
    else
        throw(ArgumentError(
            "$label must be nothing, a Bool vector of length q, an integer " *
            "index vector, or a Dict index=>0; got $(typeof(fixed))"))
    end
end

_free_coeff_indices(mask::AbstractVector{Bool}) = findall(!, mask)

function _slice_fixed_X(X::AbstractArray{<:Real, 3}, fixed_mask::AbstractVector{Bool})
    q = size(X, 3)
    length(fixed_mask) == q || throw(ArgumentError(
        "fixed mask length $(length(fixed_mask)) must equal size(X, 3) = $q"))
    free = _free_coeff_indices(fixed_mask)
    return Array{Float64,3}(X[:, :, free]), free
end

function _expand_fixed_zero(free_values::AbstractVector, fixed_mask::AbstractVector{Bool})
    free = _free_coeff_indices(fixed_mask)
    length(free_values) == length(free) || throw(ArgumentError(
        "free coefficient vector has length $(length(free_values)); expected $(length(free))"))
    T = eltype(free_values)
    out = zeros(T, length(fixed_mask))
    @inbounds for (j, i) in enumerate(free)
        out[i] = free_values[j]
    end
    return out
end

function _fixed_status(fixed_mask::AbstractVector{Bool})
    return [fixed ? "fixed" : "estimated" for fixed in fixed_mask]
end

function _pars_fixed_mask(pars::NamedTuple, key::Symbol, q::Integer)
    q = _fixed_coefficient_count(q, String(key))
    if haskey(pars, key)
        mask = collect(Bool, pars[key])
        length(mask) == q || throw(ArgumentError(
            "$key length ($(length(mask))) must equal coefficient length $q"))
        return mask
    end
    return falses(q)
end

function _fixed_init_free(init, fixed_mask::AbstractVector{Bool}, label::AbstractString)
    init === nothing && return nothing
    length(init) == length(fixed_mask) || throw(ArgumentError(
        "$label length ($(length(init))) must equal q = $(length(fixed_mask))"))
    free = _free_coeff_indices(fixed_mask)
    values = collect(Float64, init[free])
    all(isfinite, values) || throw(ArgumentError(
        "$label must contain finite initial values for free coefficients"))
    return values
end

# Keep the usual Float64 output contract without discarding AD partials.
_cov_design_type(::Type) = Float64
_cov_design_type(::Type{T}) where {T<:ForwardDiff.Dual} = promote_type(Float64, T)
_cov_design_primal(x::Real) = x
_cov_design_primal(x::ForwardDiff.Dual) = _cov_design_primal(ForwardDiff.value(x))

# Affine reparametrisation of a covariate design for the optimiser:
# `Xs[t, i, j] = (X[t, i, j] - centre[t, j]) / scale[j]`, with `centre[t, j]` the mean of
# column `j` over the observed cells of trait `t` and `scale[j]` the largest per-trait
# standard deviation of that column. Each trait has its own intercept, so
# `β + Xγ = β̃ + Xs γ̃` with `γ = γ̃ ./ scale` and `β = β̃ - centre * γ`: the model and
# its maximum are unchanged, only the coordinates the optimiser works in. A column that
# is constant within every trait (it is aliased with the intercepts) is left as it is;
# the test is relative to the column's size because the running mean of a constant such
# as 0.1 or 2.3 misses it by rounding, which leaves `sj` near 1e-15 and not 0.
# Cells the mask marks unobserved are transformed like the others and never read;
# `obs = nothing` means every cell is observed. Used by the covariate fitters whose
# search runs on a finite-difference gradient (ordinal per-trait, species-specific
# slopes, zero-inflated binomial).
function _standardise_cov_design(X::AbstractArray{<:Real, 3}, obs = nothing)
    p, n, q = size(X)
    obs === nothing && (obs = trues(p, n))
    obs isa AbstractMatrix{Bool} && size(obs) == (p, n) || throw(ArgumentError(
        "obs must be a Boolean matrix of size ($p, $n)"))
    T = _cov_design_type(eltype(X))
    Xs = Array{T}(X)
    centre = zeros(T, p, q)
    scale = ones(T, q)
    p == 0 && return Xs, centre, scale
    for j in 1:q
        m = zeros(T, p)
        sj = zero(T)
        for t in 1:p
            cnt = 0; acc = zero(T)
            for i in 1:n
                obs[t, i] || continue
                isfinite(Xs[t, i, j]) || throw(ArgumentError(
                    "observed covariate X[$t, $i, $j] must be finite in Float64"))
                cnt += 1; acc += X[t, i, j]
            end
            cnt == 0 && continue
            m[t] = acc / cnt
            isfinite(m[t]) || throw(ArgumentError(
                "non-finite covariate mean for trait $t, column $j"))

            # Work in units of the largest observed deviation when squaring
            # could overflow or lose the variance to underflow. Keep the
            # original arithmetic for ordinary designs. The divisor is a
            # numerical aid, not an AD variable; its factors cancel exactly.
            maxdev = 0.0
            for i in 1:n
                obs[t, i] || continue
                d = _cov_design_primal(X[t, i, j] - m[t])
                maxdev = max(maxdev, abs(d))
            end
            isfinite(maxdev) || throw(ArgumentError(
                "non-finite covariate scale for column $j"))
            iszero(maxdev) && continue
            rescale = maxdev < sqrt(floatmin(Float64) * cnt) ||
                      maxdev >= sqrt(floatmax(Float64) / cnt)
            v = zero(T)
            if rescale
                for i in 1:n
                    obs[t, i] || continue
                    v += abs2((X[t, i, j] - m[t]) / maxdev)
                end
                st = maxdev * sqrt(v / cnt)
            else
                for i in 1:n
                    obs[t, i] && (v += abs2(X[t, i, j] - m[t]))
                end
                st = sqrt(v / cnt)
            end
            sj = max(sj, st)
        end
        primal_sj = _cov_design_primal(sj)
        isfinite(sj) && isfinite(Float64(primal_sj)) || throw(ArgumentError(
            "non-finite covariate scale for column $j"))
        primal_sj > 1e-10 * maximum(x -> abs(_cov_design_primal(x)), m) || continue
        Float64(primal_sj) > 0 || throw(ArgumentError(
            "covariate scale for column $j underflows Float64"))
        centre[:, j] .= m
        scale[j] = sj
        for t in 1:p, i in 1:n
            Xs[t, i, j] = (X[t, i, j] - m[t]) / sj
            if obs[t, i] && !isfinite(Xs[t, i, j])
                throw(ArgumentError(
                    "non-finite standardised covariate at ($t, $i, $j)"))
            end
        end
    end
    return Xs, centre, scale
end
