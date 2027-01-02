"""
    extract_Gamma(fit::GllvmFit; row_traits, col_traits)

Extract the shared phylogenetic covariance block between two sets of stacked
entities from a fitted model with phylogenetic loadings `Λ_phy`.

The returned matrix is the corresponding block of `Λ_phy * transpose(Λ_phy)`.
The selectors are positional integer vectors indexing the stacked entities,
host first and then partner. Their order is preserved, including repeated
indices. Empty selectors produce a matrix with the corresponding empty axis.

# Arguments

- `fit`: a fitted `GllvmFit` with phylogenetic loadings.
- `row_traits`: positional indices for the rows of the requested block.
- `col_traits`: positional indices for the columns of the requested block.

# Returns

A matrix of size `length(row_traits) × length(col_traits)` containing the
shared phylogenetic covariance coefficients. This is the loading covariance
block, not a covariance multiplied by a particular kernel entry.

For a two-lineage model, the stacked entities should be ordered consistently
with the cross kernel `Σ_phy = K*` (see `make_cross_kernel`). `row_traits` and
`col_traits` refer to those stacked positions. This is the positional Julia
counterpart of the name-indexed shared `Λ Λᵀ` block.

Throws `ArgumentError` if the fit has no usable finite phylo loadings, if either
selector contains Boolean indices or falls outside `1:p`, or if computing the
requested block produces non-finite entries.
"""
function extract_Gamma(fit::GllvmFit; row_traits::AbstractVector{<:Integer},
                       col_traits::AbstractVector{<:Integer})
    L = hasproperty(fit.pars, :Λ_phy) ? fit.pars.Λ_phy : nothing
    L === nothing && throw(ArgumentError(
        "fit has no phylogenetic loadings (Λ_phy === nothing); refit with " *
        "K_phy > 0 and Σ_phy = K* before calling `extract_Gamma`."))
    (L isa AbstractMatrix && !isempty(L)) || throw(ArgumentError(
        "Λ_phy must be a non-empty real loading matrix with K_phy > 0."))
    all(v -> v isa Real && isfinite(v), L) || throw(ArgumentError(
        "Λ_phy must contain only finite real phylogenetic loadings."))
    p = size(L, 1)
    for (what, indices) in (("row_traits", row_traits), ("col_traits", col_traits))
        all(i -> !(i isa Bool) && 1 <= i <= p, indices) || throw(ArgumentError(
            "`$what` must index 1:$p (the stacked two-lineage entities, " *
            "host first then partner); Boolean masks are not indices."))
    end
    # Slice before multiplying: the full p × p covariance is not needed.
    rows = collect(Int, row_traits)
    cols = collect(Int, col_traits)
    Γ = Matrix(L[rows, :] * transpose(L[cols, :]))
    all(isfinite, Γ) || throw(ArgumentError(
        "the requested Γ block contains non-finite entries; check the scale of Λ_phy."))
    return Γ
end
