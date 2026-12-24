# Confirmatory `lambda_constraint` matrix builder from functional-group membership.
#
# Ported from `gllvmTMB` `R/confirmatory-lambda.R` (`confirmatory_lambda()`).
# Builds a plain `Matrix{Float64}` (`NaN` = free, `0.0` = pinned zero, `1.0` =
# opt-in `+1` anchor) directly consumable by `fit_gllvm(Y; K = d, lambda_constraint = M)`
# and `fit_gaussian_gllvm(Y; K = d, lambda_constraint = M)`.

# Validate and normalize the axis specification for a single group entry in `loads_on`.
function _parse_confirmatory_axes(grp::String, v, d::Int)
    if v isa Integer && !(v isa Bool)
        ax = Int(v)
        (1 <= ax <= d) || throw(ArgumentError(
            "Axis index for group $(repr(grp)) must be in 1:$d (got $ax)."))
        return Int[ax]
    elseif v isa AbstractVector || v isa Tuple
        isempty(v) && throw(ArgumentError(
            "Axis index for group $(repr(grp)) must be non-empty and in 1:$d."))
        out = Int[]
        for x in v
            (x isa Integer && !(x isa Bool)) || throw(ArgumentError(
                "Axis index for group $(repr(grp)) must be an integer in 1:$d " *
                "(got $(repr(x)))."))
            ax = Int(x)
            (1 <= ax <= d) || throw(ArgumentError(
                "Axis index for group $(repr(grp)) must be in 1:$d (got $ax)."))
            ax in out || push!(out, ax)
        end
        return out
    else
        throw(ArgumentError(
            "Axis index for group $(repr(grp)) must be an integer or vector/tuple of " *
            "integers in 1:$d (got $(repr(v)))."))
    end
end

# Validate and normalize `loads_on` into an ordered vector of `(group_name, axes)` pairs.
function _parse_confirmatory_loads_on(loads_on, d::Int)
    raw_pairs = if loads_on isa NamedTuple || loads_on isa AbstractDict
        pairs(loads_on)
    elseif loads_on isa AbstractVector
        all(x -> x isa Pair, loads_on) || throw(ArgumentError(
            "`loads_on` must be a NamedTuple, AbstractDict, or Vector of Pairs " *
            "mapping group name to axis index."))
        loads_on
    else
        throw(ArgumentError(
            "`loads_on` must be a NamedTuple, AbstractDict, or Vector of Pairs " *
            "mapping group name to axis index (got $(typeof(loads_on)))."))
    end

    entries = Tuple{String, Vector{Int}}[]
    seen = Set{String}()
    for (k, v) in raw_pairs
        (k isa AbstractString || k isa Symbol) || throw(ArgumentError(
            "`loads_on` keys must be strings or symbols (got $(typeof(k)))."))
        grp = string(k)
        isempty(grp) && throw(ArgumentError(
            "`loads_on` must be fully named with non-empty group codes."))
        grp in seen && throw(ArgumentError(
            "`loads_on` must not contain duplicate group names (got duplicate $(repr(grp)))."))
        push!(seen, grp)
        push!(entries, (grp, _parse_confirmatory_axes(grp, v, d)))
    end

    isempty(entries) && throw(ArgumentError(
        "`loads_on` must be a non-empty named mapping of group code to axis index."))
    return entries
end

"""
    confirmatory_lambda(species, group, d, loads_on; anchors = missing, axis_labels = nothing) -> Matrix{Float64}
    confirmatory_lambda(species, group, d, loads_on, anchors; axis_labels = nothing) -> Matrix{Float64}
    confirmatory_lambda(species, group, d, loads_on, anchors, axis_labels) -> Matrix{Float64}

Build an `n_species × d` confirmatory loading-constraint matrix `M` from a discrete
functional-group hypothesis, ported from `gllvmTMB::confirmatory_lambda()`. Each
group listed in `loads_on` is free on its assigned latent axis (or axes) and pinned
to `0.0` on all other axes. Groups present in `group` but absent from `loads_on`
remain free (`NaN`) on every axis.

By default (`anchors = missing`, matching R's `anchors = NA`), no `+1` anchors are
applied. Because latent axes already have unit variance and the lower-triangular
convention fixes rotation, a `+1` anchor is a substantive restriction rather than a
scale choice: it removes a free parameter and can bias other loadings and unique
variances. Opt into `+1` anchors explicitly via `anchors = :auto` / `anchors = nothing`
(matching R's `anchors = NULL`) or by passing a length-`d` vector of species names.

The returned `Matrix{Float64}` uses `NaN` for free entries, `0.0` for fixed zeros,
and `1.0` for fixed `+1` anchors, and can be passed directly as `lambda_constraint = M`
to [`fit_gllvm`](@ref) or [`fit_gaussian_gllvm`](@ref) (and subsequently profiled with
[`loading_profile`](@ref)).

# Arguments
- `species`: non-empty `AbstractVector` of unique species names (`AbstractString` or `Symbol`).
- `group`: `AbstractVector` of the same length as `species` giving each species'
  functional-group code (converted with `string`; `missing` entries match no group
  and remain free on all axes).
- `d::Integer`: positive number of latent axes (`d >= 1`).
- `loads_on`: `NamedTuple`, `AbstractDict`, or `AbstractVector{<:Pair}` mapping
  group name (`AbstractString` or `Symbol`) to an integer axis index or a vector/tuple
  of integer axis indices in `1:d`. Emits `@warn` and skips any group in `loads_on`
  that has no matching species in `group`. For deterministic auto-anchor order when
  multiple groups load on the same axis, pass a `NamedTuple` or `Vector{<:Pair}`.

# Keywords
- `anchors = missing`: opt-in `+1` anchors:
  - `missing` (default): zeros-only pattern, no `+1` anchors (R's `anchors = NA`).
  - `nothing` or `:auto`: for each axis `j in 1:d`, pick the first species of the
    first group in `loads_on` that loads on `j` whose row index satisfies `i >= j`
    (lower-triangular convention; throws `ArgumentError` if no eligible member exists).
  - `AbstractVector` of length `d`: species name (`AbstractString` or `Symbol`) to pin
    at `1.0` on axis `j`, or `missing` / `nothing` / `""` to skip axis `j`. Every
    anchored species must belong to `species` and sit on or below the diagonal (`i >= j`).
- `axis_labels = nothing`: optional `AbstractVector{<:AbstractString}` of length `d`.
  Validated for length `d` as in R, though the returned plain `Matrix{Float64}` does
  not carry dimension names.

# Example
```julia
species = ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "C4"]
group   = vcat(fill("A", 3), fill("B", 3), fill("C", 4))

# Zeros-only confirmatory pattern (default): A loads on axis 1, B on axis 2, C free.
M = confirmatory_lambda(species, group, 2, (A = 1, B = 2))

# Pass directly to fit_gllvm:
fit = fit_gllvm(Y; K = 2, lambda_constraint = M)
```
"""
function confirmatory_lambda(
    species::AbstractVector,
    group::AbstractVector,
    d::Integer,
    loads_on;
    anchors = missing,
    axis_labels = nothing,
)
    # ---- Validation ----
    if !isempty(species) && !all(s -> s isa AbstractString || s isa Symbol, species)
        throw(ArgumentError("`species` must be a vector of strings or symbols."))
    end
    n = length(species)
    n > 0 || throw(ArgumentError("`species` must have at least one element."))
    sp_names = String[string(s) for s in species]
    allunique(sp_names) || throw(ArgumentError("`species` must not contain duplicates."))

    length(group) == n || throw(ArgumentError(
        "`species` and `group` must have the same length (got $n and $(length(group)))."))
    group_names = Union{String, Missing}[ismissing(g) ? missing : string(g) for g in group]

    (!(d isa Bool) && d >= 1) || throw(ArgumentError("`d` must be a single positive integer."))
    d_int = Int(d)

    entries = _parse_confirmatory_loads_on(loads_on, d_int)

    if axis_labels !== nothing
        if !(axis_labels isa AbstractVector) || !all(x -> x isa AbstractString, axis_labels)
            throw(ArgumentError(
                "`axis_labels` must be `nothing` or a vector of strings of length `d` ($d_int)."))
        end
        length(axis_labels) == d_int || throw(ArgumentError(
            "`axis_labels` must have length `d` ($d_int); got $(length(axis_labels))."))
    end

    # ---- Build matrix ----
    M = fill(NaN, n, d_int)

    for (grp, axes_for_grp) in entries
        members = findall(g -> !ismissing(g) && g == grp, group_names)
        if isempty(members)
            @warn "Group $(repr(grp)) has no matching species in `group`; skipping."
            continue
        end
        for j in 1:d_int
            if !(j in axes_for_grp)
                for m in members
                    M[m, j] = 0.0
                end
            end
        end
    end

    # ---- Anchors ----
    if anchors === missing
        # Default: zeros-only, no +1 anchors (matches R's `anchors = NA`).
        return M
    elseif anchors === nothing || anchors === :auto
        # Opt-in auto-pick (matches R's `anchors = NULL`): anchor each loaded axis j
        # on the first species of the first loaded group with row index >= j.
        for j in 1:d_int
            idx = findfirst(e -> j in e[2], entries)
            idx === nothing && continue
            grp = entries[idx][1]
            members = findall(g -> !ismissing(g) && g == grp, group_names)
            eligible = [m for m in members if m >= j]
            if isempty(eligible)
                throw(ArgumentError(
                    "No species in group $(repr(grp)) can anchor axis $j under the " *
                    "lower-triangular loading convention: every matching member sits above " *
                    "row $j (strict upper triangle, where Lambda[i, j] has no packed slot). " *
                    "Reorder `species` so a member of group $(repr(grp)) is at or below " *
                    "row $j, or pass `anchors` naming an eligible species."))
            end
            M[eligible[1], j] = 1.0
        end
        return M
    elseif anchors isa AbstractVector
        length(anchors) == d_int || throw(ArgumentError(
            "`anchors` must have length `d` ($d_int); got $(length(anchors))."))
        for j in 1:d_int
            sp = anchors[j]
            (sp === missing || sp === nothing) && continue
            if !(sp isa AbstractString || sp isa Symbol)
                throw(ArgumentError(
                    "Anchor entry for axis $j must be a string, symbol, missing, or " *
                    "nothing (got $(typeof(sp)))."))
            end
            sp_str = string(sp)
            isempty(sp_str) && continue
            i = findfirst(==(sp_str), sp_names)
            i === nothing && throw(ArgumentError(
                "Anchor species $(repr(sp_str)) for axis $j not in `species`."))
            if j > i
                throw(ArgumentError(
                    "Anchor species $(repr(sp_str)) for axis $j sits at row $i, which is " *
                    "in the strict upper triangle of Lambda (row $i < axis $j). The " *
                    "engine's lower-triangular loading parameterisation cannot pin " *
                    "Lambda[$i, $j]. Choose an anchor at or below row $j, or reorder " *
                    "`species`."))
            end
            M[i, j] = 1.0
        end
        return M
    else
        throw(ArgumentError(
            "`anchors` must be `missing` (zeros-only default), `nothing` or `:auto` " *
            "(auto-pick), or a length-$d_int vector of anchor species names/symbols " *
            "(got $(repr(anchors)))."))
    end
end

confirmatory_lambda(
    species::AbstractVector,
    group::AbstractVector,
    d::Integer,
    loads_on,
    anchors;
    axis_labels = nothing,
) = confirmatory_lambda(species, group, d, loads_on; anchors = anchors, axis_labels = axis_labels)

confirmatory_lambda(
    species::AbstractVector,
    group::AbstractVector,
    d::Integer,
    loads_on,
    anchors,
    axis_labels,
) = confirmatory_lambda(species, group, d, loads_on; anchors = anchors, axis_labels = axis_labels)
