# Nominal-block multiple correlation.
#
# Point estimand of gllvmTMB::extract_cross_correlations (R/extract-correlations.R):
#   multiple_r = sqrt(clamp(Spc * Scc^+ * t(Spc) / Sigma[p, p], 0, 1))
# with Scc^+ the Moore-Penrose pseudoinverse (R uses solve, and MASS::ginv when
# that fails). On a correlation matrix this is sqrt(clamp(r' * R_BB^+ * r, 0, 1)).
# A length-1 block with unit diagonal reduces to abs(R[block, j]).
#
# The caller passes the nominal contrast columns. Nothing here infers a
# multinomial trait from a fitted model.

"""
    extract_cross_correlations(R::AbstractMatrix{<:Real},
        block_idx::AbstractVector{<:Integer};
        partner_idx=nothing, names=nothing, is_covariance::Bool=false)

Multiple correlation of one nominal block against each partner column.

`R` is a symmetric `p × p` correlation, or a covariance when
`is_covariance` is true (it is then standardized to a correlation, and the
result does not change when columns are rescaled by positive constants).
A zero or negative diagonal throws `ArgumentError` in that case.
Without `is_covariance`, a diagonal that is not 1 throws `ArgumentError`.

For each partner `j`, with `R_BB = R[block_idx, block_idx]` and
`r = R[block_idx, j]` on the correlation scale,

```
multiple_r = sqrt(clamp(r' * R_BB^+ * r, 0, 1))
r_squared  = multiple_r^2
```

`R_BB^+` comes from one symmetric eigendecomposition: eigenvalues below
`-1e-10` times the spectral scale throw `ArgumentError` (not positive
semidefinite); eigenvalues within that tolerance of zero are dropped, which
is the symmetric Moore-Penrose inverse. A single-column block of a
correlation matrix reduces to `abs(R[block_idx[1], j])`.

`partner_idx` defaults to every column outside `block_idx`, in increasing
index order. `names`, when given, has length `p` and supplies the `partner`
label; otherwise `partner` is the column index.

This is the formula only. GLLVModels.jl cannot fit a multinomial trait with
latent variables ([`fit_multinomial_gllvm`](@ref) has fixed effects only), so
no fit in this package supplies the matrix for a nominal trait. Pass one from
elsewhere, such as the `Sigma` that gllvmTMB's `extract_Sigma()` returns. With
its default `link_residual = "auto"` that matrix already holds the link
residual, which for a nominal block is `(π²/6)(I + J)`: `π²/3` on the diagonal
and `π²/6` between contrasts.

Also throws `ArgumentError` when `R` is non-square, non-finite, or
asymmetric beyond the shared symmetry tolerance, or when `block_idx` or
`partner_idx` is empty, contains Boolean indices, is out of bounds or
duplicated, or the two sets overlap.

Returns a `NamedTuple` with `pairs` and `table` (the same vector of
`(partner, multiple_r, r_squared)` rows), `block_indices`,
`partner_indices`, and `R_block` (the correlation-scale block).
"""
function extract_cross_correlations(R::AbstractMatrix{<:Real},
                                    block_idx::AbstractVector{<:Integer};
                                    partner_idx=nothing,
                                    names=nothing,
                                    is_covariance::Bool=false)
    C = _correlation_from_cross_input(R, is_covariance)
    p = size(C, 1)
    block = _cross_column_indices(block_idx, p, "block_idx")
    if partner_idx !== nothing && !(partner_idx isa AbstractVector{<:Integer})
        throw(ArgumentError("partner_idx must be a vector of integer column indices"))
    end
    partners = partner_idx === nothing ?
               Vector{Int}(setdiff(1:p, block)) :
               _cross_column_indices(partner_idx, p, "partner_idx")
    isempty(partners) && throw(ArgumentError(
        "partner_idx is empty; block_idx covers every column"))
    overlap = intersect(block, partners)
    isempty(overlap) || throw(ArgumentError(
        "block_idx and partner_idx overlap at index $(first(overlap))"))
    if names !== nothing
        (names isa AbstractString || !applicable(length, names) ||
         !applicable(getindex, names, 1)) && throw(ArgumentError(
            "names must be a length-$p collection of labels"))
        length(names) == p || throw(ArgumentError(
            "names must have length $p; got $(length(names))"))
    end
    return _cross_block_result(C, block, partners, names)
end

function _correlation_from_cross_input(R::AbstractMatrix{<:Real}, is_covariance::Bool)
    size(R, 1) == size(R, 2) || throw(ArgumentError(
        "R must be square; got $(size(R, 1)) × $(size(R, 2))"))
    isempty(R) && throw(ArgumentError("R must be a non-empty square matrix"))
    S = _symmetric_admit(R, "R")
    if !is_covariance
        off = findfirst(x -> !isapprox(x, 1; atol = 1e-8), diag(S))
        off === nothing || throw(ArgumentError(
            "R must have a unit diagonal when is_covariance = false; diagonal entry " *
            "$off is $(S[off, off]). Pass is_covariance = true for a covariance"))
        C = Matrix{Float64}(S)
        all(isfinite, C) || throw(ArgumentError(
            "R must contain only finite entries on the Float64 correlation scale"))
        return C
    end
    d = diag(S)
    bad = findfirst(x -> !(isfinite(x) && x > 0), d)
    if bad !== nothing
        throw(ArgumentError(
            "is_covariance = true requires a positive diagonal to standardize " *
            "to a correlation; diagonal entry $bad is $(d[bad])"))
    end
    C = _cov2cor(S)
    all(isfinite, C) || throw(ArgumentError(
        "standardized correlation has non-finite entries"))
    return C
end

function _cross_column_indices(idx::AbstractVector{<:Integer}, p::Int, what::AbstractString)
    isempty(idx) && throw(ArgumentError(
        "$what must be a non-empty vector of column indices"))
    out = Vector{Int}(undef, length(idx))
    seen = Set{Int}()
    sizehint!(seen, length(idx))
    for (k, v) in enumerate(idx)
        v isa Bool && throw(ArgumentError(
            "$what must contain integer column indices, not Boolean values"))
        iv = try
            Int(v)
        catch err
            err isa InexactError || rethrow()
            throw(ArgumentError("$what index $v is not a valid column index"))
        end
        1 <= iv <= p || throw(ArgumentError(
            "$what index $iv is outside 1:$p"))
        iv in seen && throw(ArgumentError("$what contains duplicate index $iv"))
        push!(seen, iv)
        out[k] = iv
    end
    return out
end

# Factor the nominal block once, independently of the partner column.
function _cross_block_eigen(R_BB::AbstractMatrix{<:Real})
    (size(R_BB, 1) == size(R_BB, 2) && !isempty(R_BB)) || throw(ArgumentError(
        "block correlation R_BB must be a non-empty square matrix"))
    B = Matrix{Float64}(R_BB)
    all(isfinite, B) || throw(ArgumentError(
        "block correlation R_BB must contain only finite entries"))
    F = eigen(Symmetric(B))
    λ = F.values
    all(isfinite, λ) || throw(ArgumentError(
        "block correlation R_BB has non-finite eigenvalues"))
    scale = max(1.0, maximum(abs, λ))
    tol = 1e-10 * scale
    λmin = minimum(λ)
    λmin < -tol && throw(ArgumentError(
        "block correlation R_BB is not positive semidefinite " *
        "(most negative eigenvalue $(λmin))"))
    return F, tol
end

# Squared multiple correlation r' * R_BB^+ * r, clamped to [0, 1].
# A numerically zero eigenvalue is dropped (Moore-Penrose).
function _multiple_r_squared(R_BB::AbstractMatrix{<:Real}, r::AbstractVector{<:Real})
    F, tol = _cross_block_eigen(R_BB)
    return _cross_projected_r_squared(F, tol, r)
end

function _cross_projected_r_squared(F, tol, r::AbstractVector{<:Real})
    λ = F.values
    length(r) == length(λ) || throw(ArgumentError(
        "partner correlation vector must have length $(length(λ)); got $(length(r))"))
    v = Vector{Float64}(r)
    all(isfinite, v) || throw(ArgumentError(
        "partner correlation vector must contain only finite entries"))
    coords = F.vectors' * v
    all(isfinite, coords) || throw(ArgumentError(
        "projected partner correlations contain non-finite entries"))
    q = 0.0
    @inbounds for i in eachindex(λ)
        if λ[i] > tol
            q += coords[i]^2 / λ[i]
        end
    end
    isfinite(q) || throw(ArgumentError(
        "squared multiple correlation is non-finite; check the correlation scale"))
    return clamp(q, 0.0, 1.0)
end

function _cross_block_result(C::AbstractMatrix{<:Real}, block::Vector{Int},
                             partners::Vector{Int}, names)
    R_BB = Matrix{Float64}(C[block, block])
    F, tol = _cross_block_eigen(R_BB)
    labels = names === nothing ? partners : [names[j] for j in partners]
    rows = map(eachindex(partners)) do t
        j = partners[t]
        q = _cross_projected_r_squared(F, tol, C[block, j])
        (partner = labels[t], multiple_r = sqrt(q), r_squared = q)
    end
    return (pairs = rows, table = rows, block_indices = block,
            partner_indices = partners, R_block = R_BB)
end
