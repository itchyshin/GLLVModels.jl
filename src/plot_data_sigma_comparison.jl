# plot_data_sigma_comparison.jl -- R-mirroring compare_Sigma_table(x, truth)
# and plot_Sigma_comparison() plot-data twin of gllvmTMB.
#
# R references (gllvmTMB origin/main):
#   * R/extract-sigma-table.R   -- compare_Sigma_table()
#   * R/plot-covariance-tables.R -- plot_Sigma_comparison(),
#                                   .gtmb_order_comparison_rows(),
#                                   .gtmb_prepare_comparison_plot_rows()
#
# Like `src/plot_data.jl`, `plot_Sigma_comparison` returns the plot-ready data
# layer `(data = Vector{NamedTuple}, meta = NamedTuple)` with no plotting
# dependency, dropping R's leading dot on helper columns (`.facet` -> `facet`,
# `.pair_label` -> `pair_label`, `.error_sign` -> `error_sign`,
# `.can_compare` -> `can_compare`, `.row_key` -> `row_key`, `.y` -> `y`).
#
# The deprecated two-fit shim `compare_Sigma_table(args...; kwargs...)` in
# `src/diagnostics.jl` remains intact for two-fit calls (`fit1, fit2`); the
# method here dispatches cleanly when the second argument is an `AbstractMatrix`.

const _COMPARE_REQUIRED_COLUMNS = (:trait_i, :trait_j, :estimate)
const _SIGMA_COMPARISON_REQUIRED_COLUMNS = (
    :trait_i, :trait_j, :estimate, :truth, :error, :abs_error, :comparison_status,
)

_fit_n_traits(fit::GllvmFit) = fit.model.p
_fit_n_traits(fit::TwoLevelFit) = size(fit.Σ_B, 1)

function _truth_matrix_float(truth::AbstractMatrix, fname::AbstractString)
    nr, nc = size(truth)
    nr == nc || throw(ArgumentError(
        "$fname: `truth` must be a square matrix; got $(nr)×$(nc)"))
    nr > 0 || throw(ArgumentError(
        "$fname: `truth` must be a non-empty square matrix"))
    eltype(truth) === Bool && throw(ArgumentError(
        "$fname: `truth` must be a numeric matrix; got $(typeof(truth))"))
    M = Matrix{Float64}(undef, nr, nc)
    @inbounds for j in 1:nc, i in 1:nr
        v = truth[i, j]
        if ismissing(v) || v === nothing
            M[i, j] = NaN
        elseif v isa Real && !(v isa Bool)
            M[i, j] = Float64(v)
        else
            throw(ArgumentError(
                "$fname: `truth` must be a numeric matrix; got element of type $(typeof(v))"))
        end
    end
    return M
end

function _truth_cov2cor(M::Matrix{Float64}, fname::AbstractString)
    p = size(M, 1)
    d = Vector{Float64}(undef, p)
    @inbounds for i in 1:p
        v = M[i, i]
        (isfinite(v) && v > 0.0) || throw(ArgumentError(
            "$fname: `truth` must have positive finite diagonal entries when " *
            "`measure = :correlation`; got truth[$i, $i] = $v"))
        d[i] = 1.0 / sqrt(v)
    end
    R = Matrix{Float64}(undef, p, p)
    @inbounds for j in 1:p, i in 1:p
        R[i, j] = i == j ? 1.0 : d[i] * M[i, j] * d[j]
    end
    return R
end

function _normalize_trait_names(trait_names, fname::AbstractString)
    (trait_names isa AbstractVector || trait_names isa Tuple) || throw(ArgumentError(
        "$fname: `trait_names` must be a vector or tuple of trait names; got $(typeof(trait_names))"))
    tn = String[]
    sizehint!(tn, length(trait_names))
    for t in trait_names
        (t isa AbstractString || t isa Symbol) || throw(ArgumentError(
            "$fname: each entry of `trait_names` must be a String or Symbol; got $(typeof(t))"))
        push!(tn, String(t))
    end
    length(unique(tn)) == length(tn) || throw(ArgumentError(
        "$fname: `trait_names` must not contain duplicate names"))
    return tn
end

_plot_comparison_is_correlation(rows) =
    any(r -> isequal(r.matrix, "R"), rows) ||
    (!isempty(rows) && hasproperty(rows[1], :scale) &&
     any(r -> isequal(r.scale, "correlation"), rows))

# R: .gtmb_order_comparison_rows(dat, sort) — facet-first stable ordering,
# with NaN sorted last (matching R's order(..., na.last = TRUE)).
function _plot_comparison_order(
    facet::Vector{String},
    abs_err::Vector{Float64},
    err::Vector{Float64},
    est::Vector{Float64},
    tr::Vector{Float64},
    label::Vector{String},
    sort::Symbol,
)
    n = length(facet)
    by = if sort === :abs_error
        k -> (facet[k], abs_err[k], label[k])
    elseif sort === :error
        k -> (facet[k], err[k], label[k])
    elseif sort === :estimate
        k -> (facet[k], est[k], label[k])
    elseif sort === :truth
        k -> (facet[k], tr[k], label[k])
    else  # :trait and :level both order by facet then pair label in R
        k -> (facet[k], label[k])
    end
    return sortperm(1:n; by = by, alg = MergeSort)
end

function _plot_comparison_fill_defaults(
    rows::Vector{NamedTuple},
    level,
    measure::Symbol,
    fname::AbstractString,
)
    isempty(rows) && return rows
    has_level = hasproperty(rows[1], :level)
    has_diag = hasproperty(rows[1], :diagonal)
    has_matrix = hasproperty(rows[1], :matrix)
    (has_level && has_diag && has_matrix) && return rows

    default_level = ""
    if !has_level
        lvls = _plot_levels(level)
        (!isempty(lvls) && lvls[1] isa Union{Symbol, AbstractString}) || throw(ArgumentError(
            "$fname: `level` must be a Symbol or String; got $(repr(level))"))
        default_level = String(lvls[1])
    end
    default_matrix = measure === :correlation ? "R" : "Sigma"

    out = NamedTuple[]
    sizehint!(out, length(rows))
    for r in rows
        r2 = r
        has_level || (r2 = merge(r2, (level = default_level,)))
        has_diag || (r2 = merge(r2, (diagonal = string(r2.trait_i) == string(r2.trait_j),)))
        has_matrix || (r2 = merge(r2, (matrix = default_matrix,)))
        push!(out, r2)
    end
    return out
end

function _plot_sigma_comparison_rows(
    rows::Vector{NamedTuple},
    notes::Vector{String};
    level,
    measure::Symbol,
    include_diagonal::Bool,
    facet::Symbol,
    sort::Symbol,
    style::Symbol,
    fname::AbstractString,
)
    rows = _plot_comparison_fill_defaults(rows, level, measure, fname)
    if !include_diagonal
        rows = filter(r -> r.diagonal !== true, rows)
    end
    isempty(rows) && throw(ArgumentError(
        "$fname: no Sigma comparison rows to plot. " *
        "If only diagonal rows were supplied, set `include_diagonal = true`."))

    n = length(rows)
    est = Float64[_plot_num(r.estimate) for r in rows]
    tr = Float64[_plot_num(r.truth) for r in rows]
    err = Float64[_plot_num(r.error) for r in rows]
    abs_err = Float64[_plot_num(r.abs_error) for r in rows]
    can_compare = Bool[isfinite(est[k]) && isfinite(tr[k]) && isfinite(err[k]) for k in 1:n]
    any(can_compare) || throw(ArgumentError(
        "$fname: no finite comparison rows to plot; check `estimate` and `truth`."))

    facets = if facet === :comparison
        hasproperty(rows[1], :comparison) || throw(ArgumentError(
            "$fname: `x` is missing required column(s): comparison. " *
            "Supply a `comparison` column when `facet = :comparison`."))
        String[string(r.comparison) for r in rows]
    else
        String[_plot_pretty_level(r.level) for r in rows]
    end
    labels = String[
        r.diagonal === true ? string(r.trait_i, " variance") : string(r.trait_i, " - ", r.trait_j)
        for r in rows
    ]
    error_sign = String[_plot_sign(isfinite(e) ? e : 0.0) for e in err]

    if facet === :none
        if length(unique(facets)) > 1
            labels = String[string(l, " | ", f) for (l, f) in zip(labels, facets)]
        end
        facets = fill("All rows", n)
    end

    ord = _plot_comparison_order(facets, abs_err, err, est, tr, labels, sort)
    data = NamedTuple[]
    sizehint!(data, n)
    for (rank, k) in enumerate(ord)
        push!(data, merge(rows[k], (
            can_compare = can_compare[k],
            facet = facets[k],
            pair_label = labels[k],
            error_sign = error_sign[k],
            row_key = string(rank, "__", labels[k]),
            y = n - rank + 1,
        )))
    end

    meta = (
        type = style === :scatter ? "sigma_comparison_scatter" : "sigma_comparison_difference",
        source = "compare_Sigma_table",
        level = unique(String[r.facet for r in data]),
        interval_status = "not_applicable",
        rotation_status = "rotation_invariant",
        comparison_status = all(r -> r.can_compare, data) ? "compared" : "partial",
        notes = notes,
        is_correlation = _plot_comparison_is_correlation(rows),
        style = String(style),
    )
    return (data = data, meta = meta)
end

"""
    compare_Sigma_table(x, truth::AbstractMatrix; level = :unit, part = :total,
                        measure = :covariance, entries = :unique,
                        link_residual = :auto, trait_names = nothing)
        -> Vector{NamedTuple}

R-mirroring twin of `gllvmTMB::compare_Sigma_table()`: joins estimated trait
covariance or correlation rows from `x` against a supplied square ground-truth
matrix `truth`.

`x` is either a fitted [`GllvmFit`](@ref)/[`TwoLevelFit`](@ref) or a Tables.jl
table (for example a `Vector{NamedTuple}` from R's `extract_Sigma_table()`)
carrying at least the columns `trait_i`, `trait_j`, and `estimate`.

Choices (Symbol or String; anything else throws a named `ArgumentError`):
`part` in `:total, :shared, :unique`; `measure` in `:covariance, :correlation`
(`:correlation` needs `part = :total` for fit inputs and standardizes `truth`
via `cov2cor` after checking that its diagonal entries are positive and
finite); `entries` in `:unique, :all, :upper, :lower, :offdiag, :diag`;
`link_residual` in `:auto, :none` (validated to match R's signature; Gaussian
fits have zero link-implicit residual variance). `level` is a Symbol/String or
a vector of them (fit input only).

`trait_names` names the rows/columns of `truth` (and the extracted fit traits
when `x` is a fit). When omitted on a table input, `truth` is matched to the
unique trait names of `x` in order of first appearance (`[trait_i; trait_j]`)
and must have the same dimension; when omitted on a fit input, traits default
to `"trait_1"`, `"trait_2"`, ... .

Each returned row preserves the input columns and appends `truth`,
`error` (`estimate - truth`), `abs_error` (`abs(error)`),
`squared_error` (`error^2`), `covered` (`lower <= truth <= upper` when `lower`,
`upper`, and `truth` are all present and finite, else `missing`), and
`comparison_status` (`"compared"` when both `estimate` and `truth` are finite,
else `"missing"`).

See also [`plot_Sigma_comparison`](@ref), [`plot_Sigma_table`](@ref),
[`extract_Sigma_table`](@ref), and [`compare_fits_Sigma_table`](@ref) (the
two-fit comparison surface formerly called `compare_Sigma_table(fit1, fit2)`).
"""
function compare_Sigma_table(
    x,
    truth::AbstractMatrix;
    level = :unit,
    part = :total,
    measure = :covariance,
    entries = :unique,
    link_residual = :auto,
    trait_names = nothing,
)
    fname = "compare_Sigma_table"
    part = _plot_choice(fname, :part, part, (:total, :shared, :unique))
    measure = _plot_choice(fname, :measure, measure, (:covariance, :correlation))
    entries = _plot_choice(fname, :entries, entries, (:unique, :all, :upper, :lower, :offdiag, :diag))
    _plot_choice(fname, :link_residual, link_residual, (:auto, :none))

    truth_mat = _truth_matrix_float(truth, fname)
    if measure === :correlation
        truth_mat = _truth_cov2cor(truth_mat, fname)
    end

    tn_vec = trait_names === nothing ? nothing : _normalize_trait_names(trait_names, fname)
    rows, truth_traits = if x isa Union{GllvmFit, TwoLevelFit}
        rws = _plot_sigma_rows(
            x, fname;
            level = level, part = part, measure = measure,
            entries = entries, trait_names = tn_vec,
        )
        isempty(rws) && throw(ArgumentError("$fname: no Sigma table rows to compare."))
        p_fit = _fit_n_traits(x)
        size(truth_mat, 1) == p_fit || throw(ArgumentError(
            "$fname: `truth` must be $(p_fit)×$(p_fit) to match the traits in `x`; " *
            "got $(size(truth_mat, 1))×$(size(truth_mat, 2))"))
        fit_traits = tn_vec === nothing ? ["trait_$i" for i in 1:p_fit] : tn_vec
        (rws, fit_traits)
    else
        rws = _plot_input_rows(x, _COMPARE_REQUIRED_COLUMNS, fname, (:estimate, :lower, :upper))
        isempty(rws) && throw(ArgumentError("$fname: no Sigma table rows to compare."))
        traits = if tn_vec === nothing
            row_traits = unique(vcat(
                String[string(r.trait_i) for r in rws],
                String[string(r.trait_j) for r in rws],
            ))
            length(row_traits) == size(truth_mat, 1) || throw(ArgumentError(
                "$fname: `truth` must have the same number of traits as `x` (or supply `trait_names`); " *
                "rows in `x` contain $(length(row_traits)) trait names, `truth` has $(size(truth_mat, 1)) rows."))
            row_traits
        else
            length(tn_vec) == size(truth_mat, 1) || throw(ArgumentError(
                "$fname: `trait_names` must have one name per trait in `truth` " *
                "($(size(truth_mat, 1))); got $(length(tn_vec))"))
            tn_vec
        end
        (rws, traits)
    end

    trait_index = Dict{String, Int}(t => idx for (idx, t) in enumerate(truth_traits))
    missing_traits = String[]
    for r in rows
        ti = string(r.trait_i)
        tj = string(r.trait_j)
        if !haskey(trait_index, ti) && !(ti in missing_traits)
            push!(missing_traits, ti)
        end
        if !haskey(trait_index, tj) && !(tj in missing_traits)
            push!(missing_traits, tj)
        end
    end
    isempty(missing_traits) || throw(ArgumentError(
        "$fname: `truth` is missing trait name(s): " * join(missing_traits, ", ")))

    has_bounds = hasproperty(rows[1], :lower) && hasproperty(rows[1], :upper)
    out = NamedTuple[]
    sizehint!(out, length(rows))
    for r in rows
        ii = trait_index[string(r.trait_i)]
        jj = trait_index[string(r.trait_j)]
        est = Float64(r.estimate)
        tr = truth_mat[ii, jj]
        err = est - tr
        abs_err = abs(err)
        sq_err = err^2
        cov = if has_bounds
            lo = Float64(r.lower)
            hi = Float64(r.upper)
            (isfinite(lo) && isfinite(hi) && isfinite(tr)) ? (lo <= tr <= hi) : missing
        else
            missing
        end
        status = (isfinite(est) && isfinite(tr)) ? "compared" : "missing"
        push!(out, merge(r, (
            truth = tr,
            error = err,
            abs_error = abs_err,
            squared_error = sq_err,
            covered = cov,
            comparison_status = status,
        )))
    end
    return out
end

"""
    plot_Sigma_comparison(x; level = :unit, part = :total,
                          measure = :covariance, entries = :upper,
                          link_residual = :auto, include_diagonal = false,
                          facet = :level, sort = :abs_error,
                          style = :difference, trait_names = nothing)
        -> (data, meta)

    plot_Sigma_comparison(x, truth; level = :unit, part = :total,
                          measure = :covariance, entries = :upper,
                          link_residual = :auto, include_diagonal = false,
                          facet = :level, sort = :abs_error,
                          style = :difference, trait_names = nothing)
        -> (data, meta)

Plot-ready DATA twin of `gllvmTMB::plot_Sigma_comparison()` (the rows R keeps
in `attr(p, "gllvmTMB_data")` and `attr(p, "gllvmTMB_meta")`), with no plotting
dependency, in the manner of [`ordiplot`](@ref) and [`plot_Sigma_table`](@ref).

When `truth` is supplied, `x` may be a [`GllvmFit`](@ref)/[`TwoLevelFit`](@ref)
or a Tables.jl table suitable for [`compare_Sigma_table`](@ref), and comparison
rows are constructed via [`compare_Sigma_table`](@ref) first (defaulting to
`entries = :upper` as in R). When `truth` is omitted, `x` must already be a
Tables.jl comparison table containing `trait_i`, `trait_j`, `estimate`, `truth`,
`error`, `abs_error`, and `comparison_status`.

Choices (Symbol or String; anything else throws a named `ArgumentError`):
`part` in `:total, :shared, :unique`; `measure` in `:covariance, :correlation`;
`entries` in `:upper, :unique, :all, :offdiag, :lower, :diag`; `link_residual`
in `:auto, :none`; `facet` in `:level, :comparison, :none` (`:comparison`
requires a `comparison` column in `x`); `sort` in `:abs_error, :error,
:estimate, :truth, :trait, :level`; `style` in `:difference, :scatter`.
`include_diagonal` (`false` by default) controls whether diagonal entries are
retained.

Rows with non-finite `estimate`, `truth`, or `error` are retained in `data`
with `can_compare = false` and `error_sign = "zero"`, provided at least one
finite comparison row exists (otherwise an `ArgumentError` is thrown).

`data` is a `Vector{NamedTuple}` sorted in R's order with columns `can_compare`,
`facet`, `pair_label`, `error_sign`, `row_key`, and `y` appended (mirroring R's
dot-prefixed helper columns). `meta` carries `type`
(`"sigma_comparison_difference"` or `"sigma_comparison_scatter"`),
`source = "compare_Sigma_table"`, `level`, `interval_status = "not_applicable"`,
`rotation_status = "rotation_invariant"`, `comparison_status` (`"compared"` or
`"partial"`), `notes`, `is_correlation`, and `style`.
"""
function plot_Sigma_comparison(
    x;
    level = :unit,
    part = :total,
    measure = :covariance,
    entries = :upper,
    link_residual = :auto,
    include_diagonal = false,
    facet = :level,
    sort = :abs_error,
    style = :difference,
    trait_names = nothing,
)
    fname = "plot_Sigma_comparison"
    _plot_choice(fname, :part, part, (:total, :shared, :unique))
    measure = _plot_choice(fname, :measure, measure, (:covariance, :correlation))
    _plot_choice(fname, :entries, entries, (:upper, :unique, :all, :offdiag, :lower, :diag))
    _plot_choice(fname, :link_residual, link_residual, (:auto, :none))
    include_diagonal = _plot_flag(fname, :include_diagonal, include_diagonal)
    facet = _plot_choice(fname, :facet, facet, (:level, :comparison, :none))
    sort = _plot_choice(fname, :sort, sort, (:abs_error, :error, :estimate, :truth, :trait, :level))
    style = _plot_choice(fname, :style, style, (:difference, :scatter))

    if x isa Union{GllvmFit, TwoLevelFit} || !Tables.istable(x)
        throw(ArgumentError(
            "$fname: `truth` is required unless `x` is already a Tables.jl table from " *
            "`compare_Sigma_table`; got $(typeof(x))"))
    end
    rows = _plot_input_rows(
        x, _SIGMA_COMPARISON_REQUIRED_COLUMNS, fname,
        (:estimate, :truth, :error, :abs_error, :squared_error, :lower, :upper),
    )
    return _plot_sigma_comparison_rows(
        rows, String[];
        level = level, measure = measure, include_diagonal = include_diagonal,
        facet = facet, sort = sort, style = style, fname = fname,
    )
end

function plot_Sigma_comparison(
    x,
    truth;
    level = :unit,
    part = :total,
    measure = :covariance,
    entries = :upper,
    link_residual = :auto,
    include_diagonal = false,
    facet = :level,
    sort = :abs_error,
    style = :difference,
    trait_names = nothing,
)
    fname = "plot_Sigma_comparison"
    part = _plot_choice(fname, :part, part, (:total, :shared, :unique))
    measure = _plot_choice(fname, :measure, measure, (:covariance, :correlation))
    entries = _plot_choice(fname, :entries, entries, (:upper, :unique, :all, :offdiag, :lower, :diag))
    link_residual = _plot_choice(fname, :link_residual, link_residual, (:auto, :none))
    include_diagonal = _plot_flag(fname, :include_diagonal, include_diagonal)
    facet = _plot_choice(fname, :facet, facet, (:level, :comparison, :none))
    sort = _plot_choice(fname, :sort, sort, (:abs_error, :error, :estimate, :truth, :trait, :level))
    style = _plot_choice(fname, :style, style, (:difference, :scatter))

    truth isa AbstractMatrix || throw(ArgumentError(
        "$fname: `truth` must be a numeric matrix; got $(typeof(truth))"))

    rows = compare_Sigma_table(
        x, truth;
        level = level, part = part, measure = measure, entries = entries,
        link_residual = link_residual, trait_names = trait_names,
    )
    notes = ["Compared $(length(rows)) rows against supplied $(measure) truth matrix."]
    return _plot_sigma_comparison_rows(
        rows, notes;
        level = level, measure = measure, include_diagonal = include_diagonal,
        facet = facet, sort = sort, style = style, fname = fname,
    )
end
