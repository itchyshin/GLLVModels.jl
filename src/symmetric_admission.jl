# Symmetry admission: accept exact symmetry or symmetrize harmless
# round-off; reject larger asymmetry with a measured error.

function _symmetric_admit(C::AbstractMatrix{<:Real}, label::AbstractString)
    size(C, 1) == size(C, 2) || throw(DimensionMismatch("$(label) must be square"))
    isempty(C) && throw(ArgumentError("$(label) must be nonempty"))
    all(isfinite, C) || throw(ArgumentError("$(label) must be finite"))
    issymmetric(C) && return C
    # Integer differences (including unsigned differences) can wrap before abs.
    A = eltype(C) <: Integer ? float.(C) : C
    δ = maximum(abs, A - A')
    scale = max(1.0, maximum(abs, A))
    if !isfinite(δ) || !isfinite(scale) || δ > 1e-10 * scale
        throw(ArgumentError(
            "$(label) must be symmetric within relative tolerance 1e-10 " *
            "(max |C - C'| = $(δ))"))
    end
    # Only halve before adding where the sum actually overflows. Halving
    # unrelated subnormal entries first can erase a representable midpoint.
    midpoint = function (x, y)
        s = x + y
        return isfinite(s) ? s / 2 : x / 2 + y / 2
    end
    averaged = midpoint.(A, A')
    all(isfinite, averaged) || throw(ArgumentError("$(label) cannot be symmetrized finitely"))
    return averaged
end

function _symmetric_sparse_admit(Q::AbstractMatrix, label::AbstractString)
    size(Q, 1) == size(Q, 2) || throw(DimensionMismatch("$(label) must be square"))
    isempty(Q) && throw(ArgumentError("$(label) must be nonempty"))
    # Check stored entries first: NaN comparisons cannot enforce a tolerance.
    entries = Q isa SparseMatrixCSC ? nonzeros(Q) : Q
    all(isfinite, entries) || throw(ArgumentError("$(label) must be finite"))
    ishermitian(Q) && return Q
    # Promote before subtraction to avoid signed or unsigned integer wrap.
    A = eltype(Q) <: Integer ? float.(Q) : Q
    values = A isa SparseMatrixCSC ? nonzeros(A) : A
    # Scale both sides of the original Frobenius tolerance by the same
    # factor before subtracting or taking norms. Even a finite matrix can
    # have a Frobenius norm larger than the largest representable float.
    magnitude = max(1.0, maximum(abs, values))
    isfinite(magnitude) || throw(ArgumentError("$(label) must have finite magnitude"))
    scaled = A ./ magnitude
    δ = norm(scaled - scaled')
    scale = max(inv(magnitude), norm(scaled))
    if !isfinite(δ) || !isfinite(scale) || δ > 1e-10 * scale
        throw(ArgumentError(
            "$(label) must be symmetric within relative tolerance 1e-10 " *
            "(scaled Frobenius |Q - Q'| = $(δ), scaling factor = $(magnitude))"))
    end
    return Q
end
