# Confirmatory loading constraints, the Julia counterparts of gllvmTMB's
# `confirmatory_lambda()`, `suggest_lambda_constraint()` and
# `suggest_lambda_constraints()` (R/confirmatory-lambda.R and
# R/suggest-lambda-constraint.R on gllvmTMB main).
#
# Free cells are `NaN`, which is what `fit_gaussian_gllvm(...; lambda_constraint = M)`
# already treats as "estimate this loading" (R stores `NA` in the same cells).
# A finite number is a pin. The fit itself is the existing
# `lambda_constraint` keyword; these functions only build the matrix.

const _SLC_CONVENTIONS = (
    :lower_triangular, :pin_top_one, :none,
    :varimax_threshold, :wald_retention, :profile_retention,
)
const _SLC_IMPLEMENTED = (:lower_triangular, :pin_top_one, :none)
const _SLC_EVIDENCE_RANK = Dict{Symbol, Int}(
    :none => 0,
    :pin_top_one => 1,
    :lower_triangular => 2,
    :varimax_threshold => 3,
    :wald_retention => 4,
    :profile_retention => 5,
)

"""
    confirmatory_lambda(species, group, d; loads_on, anchors = missing,
                        axis_labels = nothing) -> Matrix{Float64}

Build the `length(species)` by `d` confirmatory loading-constraint matrix from
a discrete group hypothesis, the Julia counterpart of gllvmTMB's
`confirmatory_lambda()`.

Each named group in `loads_on` is pinned to load only on the listed latent
axes: every other axis is `0`. Groups that appear in `group` but not in
`loads_on` stay free on every axis. Free cells are `NaN` (R's `NA`). Pass the
matrix to [`fit_gaussian_gllvm`](@ref) as `lambda_constraint = M`.

`loads_on` is a named collection mapping a group code to an axis index, or to
several axis indices. A `NamedTuple` or a vector of pairs keeps the group
order R's named list uses (that order chooses the auto-anchor). A `Dict` is
accepted; its iteration order is not the list order.

`anchors` matches R's argument:

- `missing` (the default, R's `anchors = NA`) applies no `+1` anchor. A `+1`
  is a restriction, not a scale choice: the latent axes already have unit
  variance, so the pin removes a free parameter.
- `nothing` (R's `anchors = NULL`) auto-picks, for each axis that a group
  loads on, the first species of the first such group whose row is on or
  below the diagonal (`row >= axis`). The engine can pin only the lower
  triangle of `Λ`, so an anchor in the strict upper triangle is an error.
- a length-`d` vector names one anchor species per axis, pinned at `+1`.
  `missing`, `nothing` or `""` skips that axis. A length-1 `missing` means
  no anchors, as in R.

Rows follow `species` in order. `axis_labels` is checked for length `d` and
is not stored on the matrix (a Julia `Matrix` has no dimnames); the columns
are axes `1:d` in order.

A group named in `loads_on` with no member in `group` warns and is skipped.
Duplicate species names, a non-positive `d`, an axis outside `1:d`, or an
anchor that is not in `species` raise `ArgumentError`.
"""
function confirmatory_lambda(species::AbstractVector{<:AbstractString},
                             group::AbstractVector,
                             d::Real;
                             loads_on,
                             anchors = missing,
                             axis_labels = nothing)
    species_s = String.(species)
    n = length(species_s)
    n == 0 && throw(ArgumentError("species must have at least one element"))
    any(isempty, species_s) && throw(ArgumentError("species must not contain empty names"))
    length(unique(species_s)) == n ||
        throw(ArgumentError("species must not contain duplicates"))
    length(group) == n || throw(ArgumentError(
        "species and group must have the same length (got $n and $(length(group)))"))
    group_s = String.(group)
    d_int = _confirmatory_positive_int(d, "d")
    if axis_labels !== nothing
        axis_labels isa AbstractVector || throw(ArgumentError(
            "axis_labels must be a length-d vector of names"))
        length(axis_labels) == d_int || throw(ArgumentError(
            "axis_labels must have length d (got $(length(axis_labels)))"))
        all(x -> x isa AbstractString, axis_labels) || throw(ArgumentError(
            "axis_labels must be strings"))
    end
    load_pairs = _confirmatory_load_pairs(loads_on, d_int)

    M = fill(NaN, n, d_int)
    for (grp, axes) in load_pairs
        members = findall(==(grp), group_s)
        if isempty(members)
            @warn "Group \"$grp\" has no matching species in group; skipping."
            continue
        end
        other = setdiff(1:d_int, axes)
        for i in members, k in other
            M[i, k] = 0.0
        end
    end

    anchor_names = _confirmatory_resolve_anchors(
        anchors, species_s, group_s, d_int, load_pairs)
    for j in 1:d_int
        sp = anchor_names[j]
        sp === nothing && continue
        i = findfirst(==(sp), species_s)
        i === nothing && throw(ArgumentError(
            "Anchor species \"$sp\" for axis $j not in species"))
        if j > i
            throw(ArgumentError(
                "Anchor species \"$sp\" for axis $j sits at row $i, which is the strict upper triangle of Lambda. " *
                "The engine's lower-triangular loading parameterisation cannot pin Lambda[$i, $j]. " *
                "Choose an anchor at or below row $j, or reorder species so \"$sp\" is on or below the diagonal."))
        end
        M[i, j] = 1.0
    end
    return M
end

function _confirmatory_positive_int(d, name::AbstractString)
    (d isa Real && isfinite(d) && isinteger(d) && d >= 1) || throw(ArgumentError(
        "$name must be a single positive integer"))
    return Int(d)
end

function _confirmatory_load_pairs(loads_on, d::Int)
    raw = if loads_on isa NamedTuple || loads_on isa AbstractDict
        collect(pairs(loads_on))
    elseif loads_on isa AbstractVector{<:Pair}
        loads_on
    else
        throw(ArgumentError(
            "loads_on must be a named list or named integer vector mapping group -> axis"))
    end
    isempty(raw) && throw(ArgumentError(
        "loads_on must be fully named (group codes as names)"))
    out = Pair{String, Vector{Int}}[]
    seen = Set{String}()
    for (k, v) in raw
        name = String(k)
        isempty(name) && throw(ArgumentError(
            "loads_on must be fully named (group codes as names)"))
        name in seen && throw(ArgumentError(
            "loads_on group \"$name\" is duplicated"))
        push!(seen, name)
        push!(out, name => _confirmatory_axes(v, name, d))
    end
    return out
end

function _confirmatory_axes(v, grp::AbstractString, d::Int)
    raw = if v isa Integer
        [Int(v)]
    elseif v isa Real
        isfinite(v) && isinteger(v) || throw(ArgumentError(
            "Axis index for group \"$grp\" must be in 1:$d (got $v)"))
        [Int(v)]
    elseif v isa AbstractVector
        xs = Int[]
        isempty(v) && throw(ArgumentError(
            "Axis index for group \"$grp\" must be in 1:$d (got empty)"))
        for x in v
            (x isa Real && isfinite(x) && isinteger(x)) || throw(ArgumentError(
                "Axis index for group \"$grp\" must be in 1:$d (got $x)"))
            push!(xs, Int(x))
        end
        xs
    else
        throw(ArgumentError(
            "Axis index for group \"$grp\" must be in 1:$d (got $v)"))
    end
    for a in raw
        1 <= a <= d || throw(ArgumentError(
            "Axis index for group \"$grp\" must be in 1:$d (got $a)"))
    end
    return unique!(raw)
end

function _confirmatory_resolve_anchors(anchors, species, group, d, load_pairs)
    # R: length-1 NA (including the default) means no anchors, whatever d is.
    if anchors === missing ||
            (anchors isa AbstractVector && !(anchors isa AbstractString) &&
             length(anchors) == 1 && _anchor_is_blank(anchors[1]))
        return fill(nothing, d)
    end
    if anchors isa AbstractString
        anchors = [anchors]
    end
    names_out = Vector{Union{Nothing, String}}(undef, d)
    if anchors === nothing
        for j in 1:d
            groups_on = String[]
            for (grp, axes) in load_pairs
                j in axes && push!(groups_on, grp)
            end
            if isempty(groups_on)
                names_out[j] = nothing
                continue
            end
            members = findall(==(groups_on[1]), group)
            eligible = [i for i in members if i >= j]
            if isempty(eligible)
                g = groups_on[1]
                throw(ArgumentError(
                    "No species in group \"$g\" can anchor axis $j under the lower-triangular loading convention. " *
                    "Every member sits above row $j, so the +1 pin would fall in the strict upper triangle and cannot be applied. " *
                    "Reorder species so a group-\"$g\" member is at or below row $j, or pass anchors naming such a species."))
            end
            names_out[j] = species[eligible[1]]
        end
        return names_out
    end
    anchors isa AbstractVector || throw(ArgumentError(
        "anchors must have length d (got a $(typeof(anchors)))"))
    length(anchors) == d || throw(ArgumentError(
        "anchors must have length d (got $(length(anchors)))"))
    for j in 1:d
        sp = anchors[j]
        if _anchor_is_blank(sp)
            names_out[j] = nothing
        else
            sp isa AbstractString || throw(ArgumentError(
                "anchors must name species (got $(typeof(sp)) at axis $j)"))
            names_out[j] = String(sp)
        end
    end
    return names_out
end

_anchor_is_blank(sp) = sp === nothing || sp === missing || (sp isa AbstractString && isempty(sp))

"""
    suggest_lambda_constraint(trait_names, d; convention = :lower_triangular,
        level = :unit, threshold = 0.30, retention_prob = 0.90,
        sigma_d2 = nothing, site = nothing, unit = nothing)
        -> @NamedTuple{constraint::Matrix{Float64}, convention::String, d::Int,
                       n_pins::Int, note::String, usage_hint::String}
    suggest_lambda_constraint(fit::GllvmFit; trait_names = nothing, kwargs...)

Suggest an identification scaffold for the reduced-rank loadings, the Julia
counterpart of gllvmTMB's `suggest_lambda_constraint()` for the three
conventions that do not need a fitted rotation:

- `:lower_triangular` (default) pins `M[i, j] = 0` for `j > i`. With one axis
  nothing is pinned.
- `:pin_top_one` pins `M[1, 1] = 1`. This is an extra restriction, not a scale
  choice, and it does not remove rotational ambiguity.
- `:none` returns an all-`NaN` matrix.

`trait_names` supplies the row count and is recorded only in the note's
companion matrix order (rows follow `trait_names`). `d` is the number of
axes. A [`GllvmFit`](@ref) supplies `model.p` and, for `level = :unit`,
`model.K` (`model.K_W` for `:unit_obs`). Pass `trait_names` to name the rows;
otherwise they are `"t1"`, `"t2"`, ....

Free cells are `NaN` (R's `NA`). `level` accepts `:unit` / `"unit"` (R's
`"B"`) and `:unit_obs` / `"unit_obs"` (R's `"W"`). The matrix is the same
scaffold either way. [`fit_gaussian_gllvm`](@ref) accepts
`lambda_constraint` on the unit tier only, so a `:unit_obs` matrix cannot yet
be fitted.

`:varimax_threshold`, `:wald_retention` and `:profile_retention` are the R
conventions that prune loadings from a fitted rotation or from per-entry
refits. They are not in this slice and raise `ArgumentError`. `sigma_d2`,
when passed, warns and is ignored, as in R since gllvmTMB 0.6.0. `site` warns
and is the deprecated alias of `unit`; neither changes the matrix once `d`
and the trait names are known (there is no gllvmTMB formula object to parse).
"""
function suggest_lambda_constraint(trait_names::AbstractVector{<:AbstractString},
                                  d::Real;
                                  convention = :lower_triangular,
                                  level = :unit,
                                  threshold::Real = 0.30,
                                  retention_prob::Real = 0.90,
                                  sigma_d2 = nothing,
                                  site = nothing,
                                  unit = nothing)
    _slc_sigma_site!(sigma_d2, site)
    names = String.(trait_names)
    isempty(names) && throw(ArgumentError("trait_names must have at least one element"))
    level_sym = _slc_level(level)
    return _suggest_lambda_matrix(names, _confirmatory_positive_int(d, "d");
        convention = convention, level = level_sym,
        threshold = threshold, retention_prob = retention_prob)
end

function suggest_lambda_constraint(fit::GllvmFit;
                                  trait_names = nothing,
                                  convention = :lower_triangular,
                                  level = :unit,
                                  threshold::Real = 0.30,
                                  retention_prob::Real = 0.90,
                                  sigma_d2 = nothing,
                                  site = nothing,
                                  unit = nothing)
    _slc_sigma_site!(sigma_d2, site)
    level_sym = _slc_level(level)
    p = fit.model.p
    if level_sym === :unit
        K = fit.model.K
        K >= 1 || throw(ArgumentError(
            "Fit has no latent term at level unit — nothing to constrain"))
    else
        K = fit.model.K_W
        K >= 1 || throw(ArgumentError(
            "Fit has no latent term at the within-unit tier — nothing to constrain at level unit_obs"))
    end
    names = if trait_names === nothing
        string.("t", 1:p)
    else
        trait_names isa AbstractVector || throw(ArgumentError(
            "trait_names must be a vector of $(p) names"))
        String.(trait_names)
    end
    length(names) == p || throw(ArgumentError(
        "trait_names must have length $(p) (one per trait); got $(length(names))"))
    return _suggest_lambda_matrix(names, K;
        convention = convention, level = level_sym,
        threshold = threshold, retention_prob = retention_prob)
end

function _slc_sigma_site!(sigma_d2, site)
    if sigma_d2 !== nothing
        @warn "suggest_lambda_constraint: sigma_d2 is ignored. Standardisation uses each trait's model-implied total variance; the argument is deprecated as in gllvmTMB 0.6.0."
    end
    if site !== nothing
        @warn "The site argument of suggest_lambda_constraint is deprecated. Use unit instead. With trait names and d given explicitly, unit does not change the matrix."
    end
    return nothing
end

function _slc_level(level)
    key = level isa Symbol ? String(level) : String(level)
    if key in ("unit", "B")
        return :unit
    elseif key in ("unit_obs", "W")
        return :unit_obs
    else
        throw(ArgumentError(
            "level must be :unit, :unit_obs, or the deprecated aliases :B and :W; got $(level)"))
    end
end

function _slc_convention(convention)
    key = convention isa Symbol ? convention : Symbol(String(convention))
    key in _SLC_CONVENTIONS || throw(ArgumentError(
        "convention must be one of $(join(string.(_SLC_CONVENTIONS), ", ")); got $(convention)"))
    if key ∉ _SLC_IMPLEMENTED
        throw(ArgumentError(
            "suggest_lambda_constraint: convention = $(key) is not in this slice. " *
            "Implemented now: lower_triangular, pin_top_one, none. " *
            "varimax_threshold, wald_retention and profile_retention prune loadings from a " *
            "fitted rotation or from one refit per entry; they are left for a later slice."))
    end
    return key
end

function _suggest_lambda_matrix(trait_names::Vector{String}, K::Int;
                               convention = :lower_triangular,
                               level::Symbol = :unit,
                               threshold::Real = 0.30,
                               retention_prob::Real = 0.90)
    n_traits = length(trait_names)
    K > n_traits && throw(ArgumentError(
        "Number of factors K = $K exceeds number of traits T = $n_traits. A T x K loadings matrix requires K <= T."))
    conv = _slc_convention(convention)
    if conv in (:varimax_threshold, :wald_retention)
        (threshold isa Real && isfinite(threshold) && 0 <= threshold < 1) ||
            throw(ArgumentError(
                "threshold must be one finite number in [0, 1) for standardised-loading retention"))
    end
    if conv in (:wald_retention, :profile_retention)
        (retention_prob isa Real && isfinite(retention_prob) && 0 < retention_prob < 1) ||
            throw(ArgumentError(
                "retention_prob must be one finite number in (0, 1)"))
    end
    M = fill(NaN, n_traits, K)
    n_pins = 0
    note = ""
    if conv === :lower_triangular
        if K == 1
            note = "K = 1: no rotational ambiguity exists for a single factor, so no entries are pinned. Returned matrix is all NA."
        else
            for i in 1:n_traits, j in 1:K
                j > i && (M[i, j] = 0.0)
            end
            n_pins = K * (K - 1) ÷ 2
            note = "Pinned the K(K-1)/2 = $(n_pins) upper-triangular entries of Lambda to 0 (lower-triangular convention). Removes the rotational ambiguity completely."
        end
    elseif conv === :pin_top_one
        M[1, 1] = 1.0
        n_pins = 1
        note = "Pinned M[1, 1] = 1 (single-anchor convention). The latent axes already have unit variance, so this +1 is an extra restriction, not a scale choice, and can bias the other loadings. It does NOT remove the rotational ambiguity; consider rotation after fitting (e.g. varimax) for interpretation."
    else
        note = "No pins. Returned matrix is all NA. Use this if you intend to rotate the fitted Lambda after fitting (e.g. varimax)."
    end
    arg = level === :unit ? "unit" : "unit_obs"
    usage_hint = "fit_gaussian_gllvm(Y; K = $(K), lambda_constraint = result.constraint)  # R: lambda_constraint = list($(arg) = result\$constraint). The fitter accepts the unit tier only."
    return (; constraint = M, convention = String(conv), d = K,
            n_pins = n_pins, note = note, usage_hint = usage_hint)
end

"""
    suggest_lambda_constraints(trait_names, d; methods = ("lower_triangular", "pin_top_one", "none"), kwargs...)
    suggest_lambda_constraints(fit::GllvmFit; methods = ("lower_triangular", "pin_top_one", "none"), kwargs...)

Run [`suggest_lambda_constraint`](@ref) under several conventions and compare
them, the Julia counterpart of gllvmTMB's `suggest_lambda_constraints()`.

The return value has `summary` (one named tuple per method: `method`,
`decision_basis`, `cost`, `n_entries`, `n_pins`, `n_free`, `note`),
`suggestions` (a `Dict` of the full suggestion objects), `recommended_method`
(the highest-evidence method among those requested; `profile_retention` ranks
above `wald_retention`, then `varimax_threshold`, `lower_triangular`,
`pin_top_one`, `none`) and `recommended`.

This slice's default `methods` are the three scaffolds that do not refit
(`lower_triangular`, `pin_top_one`, `none`). R's default is
`c("varimax_threshold", "wald_retention")`. Those two, and
`profile_retention`, raise `ArgumentError` until the rotated-loading retention
rules are ported. Other keywords are forwarded to
[`suggest_lambda_constraint`](@ref).
"""
function suggest_lambda_constraints(trait_names::AbstractVector{<:AbstractString},
                                   d::Real;
                                   methods = ("lower_triangular", "pin_top_one", "none"),
                                   kwargs...)
    return _suggest_lambda_constraints(methods) do method
        suggest_lambda_constraint(trait_names, d; convention = method, kwargs...)
    end
end

function suggest_lambda_constraints(fit::GllvmFit;
                                   methods = ("lower_triangular", "pin_top_one", "none"),
                                   kwargs...)
    return _suggest_lambda_constraints(methods) do method
        suggest_lambda_constraint(fit; convention = method, kwargs...)
    end
end

function _suggest_lambda_constraints(build, methods)
    methods isa AbstractVector || methods isa Tuple || throw(ArgumentError(
        "methods must be a non-empty character vector"))
    raw = String.(methods)
    isempty(raw) && throw(ArgumentError("methods must be a non-empty character vector"))
    allowed = Set(string.(_SLC_CONVENTIONS))
    bad = setdiff(raw, allowed)
    isempty(bad) || throw(ArgumentError(
        "methods contains unsupported convention values: $(join(bad, ", ")). " *
        "Choose from $(join(sort!(collect(allowed)), ", "))."))
    uniq = unique(raw)
    suggestions = Dict{String, Any}()
    summary = NamedTuple[]
    for method in uniq
        suggestion = build(method)
        suggestions[method] = suggestion
        constraint = suggestion.constraint
        n_entries = length(constraint)
        n_pins = count(x -> !isnan(x), constraint)
        push!(summary, (;
            method = method,
            decision_basis = _slc_decision_basis(Symbol(method)),
            cost = _slc_decision_cost(Symbol(method)),
            n_entries = n_entries,
            n_pins = n_pins,
            n_free = n_entries - n_pins,
            note = suggestion.note,
        ))
    end
    recommended_method = uniq[argmax([_SLC_EVIDENCE_RANK[Symbol(m)] for m in uniq])]
    return (; summary = summary, suggestions = suggestions,
            recommended_method = recommended_method,
            recommended = suggestions[recommended_method])
end

function _slc_decision_basis(method::Symbol)
    method === :lower_triangular && return "rotation convention"
    method === :pin_top_one && return "single anchor"
    method === :none && return "no pins"
    method === :varimax_threshold && return "standardized varimax point threshold"
    method === :wald_retention && return "standardized joint-delta Fisher-z retention"
    method === :profile_retention && return "profile LRT retention"
    return ""
end

function _slc_decision_cost(method::Symbol)
    method === :lower_triangular && return "no refit"
    method === :pin_top_one && return "no refit"
    method === :none && return "no refit"
    method === :varimax_threshold && return "no refit"
    method === :wald_retention && return "no refit; needs PD Hessian"
    method === :profile_retention && return "one refit per testable loading"
    return ""
end
