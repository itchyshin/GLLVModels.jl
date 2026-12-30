# Pedigree tools: dense numerator relationship matrix A and sparse Henderson/Quaas A⁻¹.
#
# Semantics mirror gllvmTMB exports `pedigree_to_A` and `pedigree_to_Ainv_sparse`
# (R/animal-keyword.R + R/pedigree-precision.R). PROVENANCE: algorithm logic
# ported from gllvmTMB (GPL-3, Shinichi Nakagawa); see inst/COPYRIGHTS.

using SparseArrays
using Tables

const _PEDIGREE_ID_SYN = ("id", "animal")
const _PEDIGREE_SIRE_SYN = ("sire", "father")
const _PEDIGREE_DAM_SYN = ("dam", "mother")

function _pick_pedigree_column(names::AbstractVector{<:AbstractString}, synonyms::Tuple{Vararg{String}})
    lower = lowercase.(string.(names))
    for syn in synonyms
        hit = findfirst(==(lowercase(syn)), lower)
        hit !== nothing && return hit
    end
    return nothing
end

# One label per individual, whatever numeric type carries it. gllvmTMB compares
# `as.character()` labels, and R prints a whole number the same way from an integer or a
# double column ("1"). `string(1.0)` is "1.0", so integer ids with Float64 parents (the usual
# result when the parent columns hold missing values and came through a numeric conversion)
# matched nothing: `pedigree_to_A` returned the identity with one warning. Whole-number
# floats and rationals therefore take the integer spelling; strings are never rewritten.
_pedigree_label(x) = string(x)
_pedigree_label(x::AbstractString) = String(x)
function _pedigree_label(x::Union{AbstractFloat,Rational})
    (isfinite(x) && isinteger(x) && abs(x) <= maxintfloat(Float64)) || return string(x)
    return string(BigInt(x))
end

function _normalize_pedigree_parent(x)
    s = _pedigree_label(x)
    (ismissing(x) || x === missing || s == "0" || s == "") && return missing
    return s
end

_normalize_pedigree_parent(::Missing) = missing
_normalize_pedigree_parent(::Nothing) = missing
_normalize_pedigree_parent(x::AbstractString) = begin
    s = String(x)
    (s == "0" || s == "") ? missing : s
end

"""
    _pedigree_column_vectors(pedigree) -> (ids, sires, dams, used_positional::Bool)

Resolve `id`, `sire`, and `dam` columns MCMCglmm-style (by name, else positional).
"""
function _pedigree_column_vectors(pedigree; require_ids::Bool = false)
    Tables.istable(pedigree) || throw(ArgumentError(
        "pedigree must be a Tables.jl-compatible table (e.g. a DataFrame or NamedTuple)"))
    cols = Tables.columns(pedigree)
    cnames = Tables.columnnames(cols)
    names = string.(collect(cnames))
    length(names) < 3 && throw(ArgumentError(
        "pedigree must be a table with at least 3 columns (id, sire, dam); got: $(join(names, ", "))"))
    id_col = _pick_pedigree_column(names, _PEDIGREE_ID_SYN)
    sire_col = _pick_pedigree_column(names, _PEDIGREE_SIRE_SYN)
    dam_col = _pick_pedigree_column(names, _PEDIGREE_DAM_SYN)
    used_positional = false
    if id_col === nothing || sire_col === nothing || dam_col === nothing
        @info "pedigree column names not recognised; using positional access (col 1 = id, 2 = sire, 3 = dam)" maxlog = 1
        id_col, sire_col, dam_col = 1, 2, 3
        used_positional = true
    end
    raw_ids = Tables.getcolumn(cols, cnames[id_col])
    raw_sires = Tables.getcolumn(cols, cnames[sire_col])
    raw_dams = Tables.getcolumn(cols, cnames[dam_col])
    length(raw_ids) == length(raw_sires) == length(raw_dams) ||
        throw(ArgumentError("pedigree columns must have equal length"))
    # Spell the ids as the parents are spelt (`_pedigree_label`), so 3 and 3.0 are one animal.
    ids = Vector{String}(undef, length(raw_ids))
    @inbounds for (k, x) in enumerate(raw_ids)
        (ismissing(x) || x === nothing) &&
            throw(ArgumentError("pedigree id values must be non-missing labels"))
        ids[k] = _pedigree_label(x)
    end
    sires = [_normalize_pedigree_parent(x) for x in raw_sires]
    dams = [_normalize_pedigree_parent(x) for x in raw_dams]
    return ids, sires, dams, used_positional
end

function _pedigree_parent_index(parents, ids::Vector{String})
    idx = Vector{Union{Int,Missing}}(undef, length(parents))
    id_loc = Dict{String,Int}(zip(ids, eachindex(ids)))
    @inbounds for i in eachindex(parents)
        p = parents[i]
        if p === missing || ismissing(p)
            idx[i] = missing
        else
            idx[i] = get(id_loc, String(p), missing)
        end
    end
    return idx
end

function _pedigree_standardize(ids, sires, dams; object::AbstractString = "pedigree")
    n = length(ids)
    n < 2 && throw(ArgumentError("pedigree $object must contain at least two individuals"))
    any(isempty, ids) && throw(ArgumentError("pedigree $object id values must be non-missing labels"))
    if length(unique(ids)) != n
        dup = first([ids[i] for i in 2:n if ids[i] in ids[1:(i - 1)]])
        throw(ArgumentError("pedigree $object id values must be unique; duplicated id: $dup"))
    end
    id_set = Set(ids)
    for (_, parents) in (("sire", sires), ("dam", dams))
        for p in parents
            (p === missing || ismissing(p)) && continue
            p in id_set || throw(ArgumentError(
                "pedigree $object parents must appear in the id column; missing parent id: $p"))
        end
    end
    return ids, sires, dams
end

function _pedigree_topological_order(ids, sires, dams; object::AbstractString = "pedigree")
    n = length(ids)
    unresolved = collect(1:n)
    resolved_ids = Set{String}()
    sizehint!(resolved_ids, n)
    out = Int[]
    sizehint!(out, n)
    while !isempty(unresolved)
        ready = Int[]
        for i in unresolved
            s_ok = begin
                ps = sires[i]
                ps === missing || ismissing(ps) || ps in resolved_ids
            end
            d_ok = begin
                pd = dams[i]
                pd === missing || ismissing(pd) || pd in resolved_ids
            end
            (s_ok && d_ok) && push!(ready, i)
        end
        isempty(ready) && throw(ArgumentError(
            "pedigree $object must not contain parent-offspring cycles; could not resolve: $(ids[unresolved])"))
        append!(out, ready)
        for i in ready
            push!(resolved_ids, ids[i])
        end
        ready_set = Set{Int}(ready)
        filter!(x -> !(x in ready_set), unresolved)
    end
    return out
end

"""
    pedigree_to_A(pedigree) -> Matrix{Float64}

EXPERIMENTAL: dense numerator-relationship matrix **A** from a three-column pedigree (`id`, `sire`, `dam`),
matching gllvmTMB [`pedigree_to_A`](https://github.com/itchyshin/gllvmTMB).

Unknown parents may be `missing`, `""`, or `"0"`. Rows must be ordered so every parent
appears before its offspring (founders first). Parents referenced but absent from
`id` are treated as unrelated founders (with a one-time warning).

Returns an `n × n` matrix with `rownames`/`colnames` semantics via `dimnames` stored only
implicitly in row order matching `id`; callers should keep `id` labels alongside the matrix.
"""
function pedigree_to_A(pedigree)
    ids, sires, dams, _ = _pedigree_column_vectors(pedigree)
    n = length(ids)
    any(isempty, ids) && throw(ArgumentError("pedigree id values must be non-missing labels"))
    if length(unique(ids)) != n
        dup = first([ids[i] for i in 2:n if ids[i] in ids[1:(i - 1)]])
        throw(ArgumentError("pedigree id has duplicate IDs; each row must be a unique individual (e.g. $dup)"))
    end
    s_idx = _pedigree_parent_index(sires, ids)
    d_idx = _pedigree_parent_index(dams, ids)

    for i in 1:n
        si = s_idx[i]
        di = d_idx[i]
        # A parent must appear strictly before the offspring. `si == i` is a
        # self-parent cycle: the old `si > i` check missed it, treated the
        # individual as a founder, and returned a fabricated A.
        if si !== missing && !ismissing(si) && si == i
            throw(ArgumentError(
                "pedigree must not contain parent-offspring cycles; individual $(ids[i]) is its own sire"))
        end
        if di !== missing && !ismissing(di) && di == i
            throw(ArgumentError(
                "pedigree must not contain parent-offspring cycles; individual $(ids[i]) is its own dam"))
        end
        if si !== missing && !ismissing(si) && si > i
            throw(ArgumentError(
                "Pedigree is not in topological order at row $i (id $(ids[i]): sire $(sires[i]) appears after offspring)"))
        end
        if di !== missing && !ismissing(di) && di > i
            throw(ArgumentError(
                "Pedigree is not in topological order at row $i (id $(ids[i]): dam $(dams[i]) appears after offspring)"))
        end
    end

    missing_sire = Bool[]
    missing_dam = Bool[]
    @inbounds for i in 1:n
        push!(missing_sire, sires[i] !== missing && !ismissing(sires[i]) && (s_idx[i] === missing || ismissing(s_idx[i])))
        push!(missing_dam, dams[i] !== missing && !ismissing(dams[i]) && (d_idx[i] === missing || ismissing(d_idx[i])))
    end
    if any(missing_sire) || any(missing_dam)
        bad = unique(vcat(sires[missing_sire], dams[missing_dam]))
        @warn "Some parents are referenced but absent from the id column; treating them as unrelated founders" missing_ids = bad maxlog = 1
        @inbounds for i in 1:n
            missing_sire[i] && (s_idx[i] = missing)
            missing_dam[i] && (d_idx[i] = missing)
        end
    end

    A = zeros(Float64, n, n)
    @inbounds for i in 1:n
        si = s_idx[i]
        di = d_idx[i]
        F_i = 0.0
        if si !== missing && !ismissing(si) && di !== missing && !ismissing(di)
            F_i = A[si, di] / 2
        end
        A[i, i] = 1 + F_i
        if i > 1
            for j in 1:(i - 1)
                a_js = (si === missing || ismissing(si)) ? 0.0 : A[j, si]
                a_jd = (di === missing || ismissing(di)) ? 0.0 : A[j, di]
                v = 0.5 * (a_js + a_jd)
                A[j, i] = v
                A[i, j] = v
            end
        end
    end
    return A
end

function _pedigree_inbreeding_meuwissen_luo(ids, sires, dams; object::AbstractString = "pedigree")
    n = length(ids)
    id_loc = Dict(zip(ids, eachindex(ids)))
    sire = Vector{Int}(undef, n)
    dam = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        ps = sires[i]
        pd = dams[i]
        sire[i] = (ps === missing || ismissing(ps)) ? 0 : id_loc[String(ps)]
        dam[i] = (pd === missing || ismissing(pd)) ? 0 : id_loc[String(pd)]
        if (sire[i] != 0 && sire[i] >= i) || (dam[i] != 0 && dam[i] >= i)
            throw(ArgumentError(
                "pedigree $object could not be ordered ancestors-to-descendants at individual $(ids[i])"))
        end
    end

    F = zeros(Float64, n)
    L = zeros(Float64, n)
    heap = Vector{Int}(undef, max(64, n))
    heap_n = 0

    function heappush!(x::Int)
        heap_n += 1
        if heap_n > length(heap)
            resize!(heap, 2 * length(heap))
        end
        heap[heap_n] = x
        hi = heap_n
        while hi > 1
            p = hi ÷ 2
            heap[p] >= heap[hi] && break
            heap[p], heap[hi] = heap[hi], heap[p]
            hi = p
        end
        return nothing
    end

    function heappop_max!()
        top = heap[1]
        last = heap[heap_n]
        heap_n -= 1
        if heap_n >= 1
            heap[1] = last
            hi = 1
            while true
                left = 2 * hi
                right = left + 1
                m = hi
                if left <= heap_n && heap[left] > heap[m]
                    m = left
                end
                if right <= heap_n && heap[right] > heap[m]
                    m = right
                end
                m == hi && break
                heap[hi], heap[m] = heap[m], heap[hi]
                hi = m
            end
        end
        return top
    end

    @inbounds for i in 1:n
        s = sire[i]
        d = dam[i]
        if s == 0 || d == 0
            F[i] = 0.0
            continue
        end
        L[i] = 1.0
        heappush!(i)
        fi = 0.0
        while heap_n > 0
            j = heappop_max!()
            lj = L[j]
            L[j] = 0.0
            sj = sire[j]
            fj_s = sj == 0 ? -1.0 : F[sj]
            dmj = dam[j]
            fj_d = dmj == 0 ? -1.0 : F[dmj]
            fi += lj * lj * (0.5 - 0.25 * (fj_s + fj_d))
            if sj != 0
                L[sj] == 0 && heappush!(sj)
                L[sj] += 0.5 * lj
            end
            if dmj != 0
                L[dmj] == 0 && heappush!(dmj)
                L[dmj] += 0.5 * lj
            end
        end
        F[i] = fi - 1.0
    end
    return F
end

function _pedigree_quaas_ainv(ids, sires, dams, Finb::AbstractVector{<:Real})
    n = length(ids)
    id_loc = Dict(zip(ids, eachindex(ids)))
    ri = Int[]
    ci = Int[]
    vx = Float64[]
    sizehint!(ri, 9 * n)
    sizehint!(ci, 9 * n)
    sizehint!(vx, 9 * n)
    push_triplet!(r, c, v) = (push!(ri, r); push!(ci, c); push!(vx, v))

    @inbounds for i in 1:n
        ps = sires[i]
        pd = dams[i]
        has_s = ps !== missing && !ismissing(ps)
        has_d = pd !== missing && !ismissing(pd)
        s = has_s ? id_loc[String(ps)] : 0
        d = has_d ? id_loc[String(pd)] : 0
        d_i = if has_s && has_d
            0.5 - 0.25 * (Finb[s] + Finb[d])
        elseif has_s
            0.75 - 0.25 * Finb[s]
        elseif has_d
            0.75 - 0.25 * Finb[d]
        else
            1.0
        end
        b = 1.0 / d_i
        push_triplet!(i, i, b)
        if has_s
            push_triplet!(i, s, -0.5 * b)
            push_triplet!(s, i, -0.5 * b)
            push_triplet!(s, s, 0.25 * b)
        end
        if has_d
            push_triplet!(i, d, -0.5 * b)
            push_triplet!(d, i, -0.5 * b)
            push_triplet!(d, d, 0.25 * b)
        end
        if has_s && has_d
            push_triplet!(s, d, 0.25 * b)
            push_triplet!(d, s, 0.25 * b)
        end
    end
    Ainv = sparse(ri, ci, vx, n, n)
    dropzeros!(Ainv)
    return Ainv
end

function _pedigree_ainv_sparse_ordered(ids, sires, dams)
    Finb = _pedigree_inbreeding_meuwissen_luo(ids, sires, dams)
    return _pedigree_quaas_ainv(ids, sires, dams, Finb)
end

"""
    pedigree_to_Ainv_sparse(pedigree) -> SparseMatrixCSC{Float64,Int}

EXPERIMENTAL: sparse inverse numerator-relationship matrix **A⁻¹** (Henderson/Quaas), matching
gllvmTMB [`pedigree_to_Ainv_sparse`](https://github.com/itchyshin/gllvmTMB).

The pedigree is standardised, topologically reordered (ancestors first), inbreeding
is computed by Meuwissen–Luo (1992), then **A⁻¹** is assembled. Parents must appear
in the `id` column (unlike [`pedigree_to_A`](@ref), which warns and treats absent
parents as founders).
"""
function pedigree_to_Ainv_sparse(pedigree)
    ids, sires, dams, _ = _pedigree_column_vectors(pedigree; require_ids = true)
  # Normalise string parents for standardize (already normalized in column extract)
    s_str = Vector{Union{Missing,String}}(undef, length(sires))
    d_str = Vector{Union{Missing,String}}(undef, length(dams))
    @inbounds for i in eachindex(sires)
        s_str[i] = (sires[i] === missing || ismissing(sires[i])) ? missing : String(sires[i])
        d_str[i] = (dams[i] === missing || ismissing(dams[i])) ? missing : String(dams[i])
    end
    ids, s_str, d_str = _pedigree_standardize(ids, s_str, d_str)
    ord = _pedigree_topological_order(ids, s_str, d_str)
    ids = ids[ord]
    s_str = s_str[ord]
    d_str = d_str[ord]
    return _pedigree_ainv_sparse_ordered(ids, s_str, d_str)
end