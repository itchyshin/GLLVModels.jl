# Observation and tip labels on a `PrecisionMultivariateFit`, used by the
# `fit_phylo_latent_gllvm` twin (`phylo_latent.jl`).
#
# The labels are derived from the fit's own precision rather than stored as
# struct fields: `precision_multivariate_fit.jl` is hashed by the frozen
# destination-B receipts (`tools/destination_b/compare_phylo_uncertainty.jl`)
# and must stay byte-identical. `fit.tip_labels[t]` names tip `t` (the
# precision's node label for that tip) and `fit.species_labels[o]` names the
# tip observation `o` maps to.

function _pmv_default_labels(phy::PrecisionPhy, species_id::AbstractVector{<:Integer})
    tips = String[phy.node_labels[i] for i in phy.species_aug_id]
    return tips[species_id], tips
end

function Base.getproperty(fit::PrecisionMultivariateFit, name::Symbol)
    if name === :species_labels
        return first(_pmv_default_labels(getfield(fit, :phy), getfield(fit, :species_id)))
    elseif name === :tip_labels
        return last(_pmv_default_labels(getfield(fit, :phy), getfield(fit, :species_id)))
    end
    return getfield(fit, name)
end

Base.propertynames(::PrecisionMultivariateFit, private::Bool = false) =
    (fieldnames(PrecisionMultivariateFit)..., :species_labels, :tip_labels)

# Check that `fit`'s derived labels are the caller's observation and tip labels.
# The twin builds its precision so that they always agree; a mismatch is a bug.
function _pmv_with_labels(fit::PrecisionMultivariateFit,
        species_labels::Vector{String}, tip_labels::Vector{String})
    length(species_labels) == length(fit.species_id) ||
        throw(DimensionMismatch("species_labels must have one entry per observation"))
    length(tip_labels) == fit.phy.n_leaves ||
        throw(DimensionMismatch("tip_labels must have one entry per tip"))
    (fit.species_labels == species_labels && fit.tip_labels == tip_labels) ||
        error("internal: phylo_latent precision labels disagree with the caller's labels")
    return fit
end

# Near a very short branch, Float64 elimination subtracts terms of the order
# of the inverse branch length to get a much smaller pivot. Recheck the
# determinant of the *stored* matrix independently by eliminating leaves in
# higher precision. A forest has no fill-in, so this costs O(n) on trees.
# Reject a cyclic graph or nonpositive pivot as a fallback candidate.
function _phylo_forest_logdet(Q::SparseMatrixCSC{Float64,Int})
    issymmetric(Q) || return nothing
    precision(BigFloat) >= 128 || return nothing
    rows, entries = rowvals(Q), nonzeros(Q)
    remaining = zeros(Int, size(Q, 1))
    for j in eachindex(remaining), k in nzrange(Q, j)
        if rows[k] != j && !iszero(entries[k])
            remaining[j] += 1
        end
    end
    pivots = BigFloat.(diag(Q))
    leaves = findall(<=(1), remaining)
    result = zero(BigFloat)
    cursor = 1
    while cursor <= length(leaves)
        leaf = leaves[cursor]
        pivot = pivots[leaf]
        isfinite(pivot) && pivot > 0 || return nothing
        result += log(pivot)
        remaining[leaf] = -1
        for k in nzrange(Q, leaf)
            neighbor, weight = rows[k], entries[k]
            if neighbor != leaf && remaining[neighbor] >= 0 && !iszero(weight)
                pivots[neighbor] -= abs2(BigFloat(weight)) / pivot
                remaining[neighbor] -= 1
                remaining[neighbor] == 1 && push!(leaves, neighbor)
            end
        end
        cursor += 1
    end
    return length(leaves) == length(remaining) ? Float64(result) : nothing
end

"""
    precision_logdet_check(phy::PrecisionPhy{Float64})

Compare the stored log determinant with sparse Cholesky. When they disagree
beyond the admission tolerance and the nonzero pattern of `Q` is a forest,
recompute the determinant of the stored matrix by higher-precision leaf
elimination. Return `(recomputed, shipped, abs_diff)`.
"""
function precision_logdet_check(phy::PrecisionPhy{Float64})
    fast = invoke(precision_logdet_check, Tuple{PrecisionPhy}, phy)
    fast[3] <= _PRECISION_FIT_LOGDET_TOL && return fast
    recomputed = _phylo_forest_logdet(phy.Q)
    recomputed === nothing && return fast
    # Where the sparse Cholesky value would be admitted, switch only if this one is
    # closer, so a matrix the sparse Cholesky admits is never refused.
    abs(recomputed - fast[2]) < fast[3] || !_precision_logdet_agrees(phy.Q, fast[3]) ||
        return fast
    return recomputed, fast[2], abs(recomputed - fast[2])
end
