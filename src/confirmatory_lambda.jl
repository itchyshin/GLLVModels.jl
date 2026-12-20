# Confirmatory loading constraints, the Julia counterparts of gllvmTMB's
# `confirmatory_lambda()`, `suggest_lambda_constraint()` and
# `suggest_lambda_constraints()` (R/confirmatory-lambda.R and
# R/suggest-lambda-constraint.R on gllvmTMB main).
#
# Free cells are `NaN`, which is what `fit_gaussian_gllvm(...; lambda_constraint = M)`
# already treats as "estimate this loading" (R stores `NA` in the same cells).
# A finite number is a pin. The public return is that matrix. The fitter is
# the existing `lambda_constraint` keyword on an ordinary Gaussian fit, and
# `lambda_constraint` / `lambda_constraint_W` on `fit_twolevel_gaussian`.
# `profile_retention` refits internally.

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
const _SLC_WALD_NONPD_NOTE =
    "wald_retention: the observed information is not positive definite; returning NaN entries (hessian_pd = false) instead of Wald pins."

"""
EXPERIMENTAL: confirmatory loading constraints are experimental.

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
EXPERIMENTAL: confirmatory loading constraints are experimental.

    suggest_lambda_constraint(trait_names, d; convention = :lower_triangular,
        level = :unit, threshold = 0.30, retention_prob = 0.90,
        sigma_d2 = nothing, site = nothing, unit = nothing)
        -> @NamedTuple{constraint::Matrix{Float64}, convention::String, d::Int,
                       n_pins::Int, note::String, usage_hint::String}
    suggest_lambda_constraint(fit::GllvmFit; trait_names = nothing, y = nothing,
        kwargs...)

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
scaffold either way. [`fit_gaussian_gllvm`](@ref) accepts `lambda_constraint`
on the ordinary unit tier. A within-unit matrix from a repeated-measures
Gaussian fit is passed to [`fit_twolevel_gaussian`](@ref) as
`lambda_constraint_W` (the between-unit matrix is `lambda_constraint` there).

`:varimax_threshold`, `:wald_retention` and `:profile_retention` prune
loadings from a fitted rotation or from per-entry refits. They need a
[`GllvmFit`](@ref) or a [`TwoLevelFit`](@ref); trait names and `d` alone
raise `ArgumentError`, as R does for a formula. On a `GllvmFit`, pass `y`
for `:wald_retention` and `:profile_retention`. On a `TwoLevelFit`, pass `y`
and `individual` (the same arguments the fit was built with; the fitter
centres `y`).

Standardisation is `ρ = (Λ T) ./ sqrt.(diag(Σ_total))` at the requested
level. `Σ_total` is gllvmTMB's `extract_Sigma(part = "total")`: `ΛΛ'` when
that tier has no unique diagonal, and `ΛΛ' + diag(ψ)` when it does
(`unique = TRUE`). The Gaussian observation residual is not in that
denominator. On a `GllvmFit` at `:unit` this is
[`extract_Sigma`](@ref)`(; level = :unit)`. At `:unit_obs` the denominator is
`Λ_W Λ_W' + diag(σ²_W)` and does not add `σ²_eps` (the `GllvmFit` method of
`extract_Sigma` at `:unit_obs` does add it). On a `TwoLevelFit` the
denominator is `diag(extract_Sigma(fit; level).Sigma)`.

The three conventions run on an ordinary unit-tier Gaussian fit, on
`has_diag = true` at `:unit`, on a within-unit block (`K_W > 0`) at
`:unit_obs`, and on a `TwoLevelFit` at either level. A phylogenetic block
raises `ArgumentError`. `:profile_retention` still starts from an exploratory
fit: no `lambda_constraint` and no covariate design. On a fitted model,
[`suggest_lambda_constraints`](@ref) defaults to
`("varimax_threshold", "wald_retention")`, matching gllvmTMB 0.9.1. Trait
names and `d` alone still default to the three scaffolds. This function's
default `convention` stays `:lower_triangular`, which is gllvmTMB's
`match.arg` default.

`sigma_d2`, when passed, warns and is ignored, as in R since gllvmTMB 0.6.0.
`site` warns and is the deprecated alias of `unit`; neither changes the matrix
once `d` and the trait names are known (there is no gllvmTMB formula object
to parse).

A `wald_retention` suggestion whose observed information is not positive
definite does not throw. That return has an all-`NaN` `constraint`,
`n_pins = 0`, `hessian_pd = false`, and the note names the flag; a warning
is issued. Other conventions omit `hessian_pd`. `profile_retention` still
follows gllvmTMB: a test refit that does not converge, or whose free Hessian
is not positive definite, is skipped (`NaN` likelihood ratio, entry kept
free). On a repeated-measures fit that Hessian is the finite-difference
`pdHess` check TMB uses, including the fixed observation SD gllvmTMB keeps
when the within-unit diagonal already absorbs the residual.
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
                                  unit = nothing,
                                  y = nothing)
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
    conv = _slc_convention_name(convention)
    _slc_check_retention_args(conv, threshold, retention_prob)
    if conv in (:varimax_threshold, :wald_retention, :profile_retention)
        return _suggest_lambda_retention(fit, names, K;
            y = y, convention = conv, level = level_sym,
            threshold = threshold, retention_prob = retention_prob)
    end
    return _suggest_lambda_matrix(names, K;
        convention = conv, level = level_sym,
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

function _slc_convention_name(convention)
    key = convention isa Symbol ? convention : Symbol(String(convention))
    key in _SLC_CONVENTIONS || throw(ArgumentError(
        "convention must be one of $(join(string.(_SLC_CONVENTIONS), ", ")); got $(convention)"))
    return key
end

function _slc_convention(convention)
    key = _slc_convention_name(convention)
    if key ∉ _SLC_IMPLEMENTED
        throw(ArgumentError(
            "suggest_lambda_constraint: convention = $(key) needs a fitted model " *
            "(pass the GllvmFit, and y for wald_retention and profile_retention). " *
            "Trait names and d alone cannot prune loadings."))
    end
    return key
end

function _slc_check_retention_args(conv::Symbol, threshold, retention_prob)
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
    return nothing
end

function _suggest_lambda_matrix(trait_names::Vector{String}, K::Int;
                               convention = :lower_triangular,
                               level::Symbol = :unit,
                               threshold::Real = 0.30,
                               retention_prob::Real = 0.90)
    n_traits = length(trait_names)
    K > n_traits && throw(ArgumentError(
        "Number of factors K = $K exceeds number of traits T = $n_traits. A T x K loadings matrix requires K <= T."))
    conv = convention isa Symbol ? convention : _slc_convention_name(convention)
    _slc_check_retention_args(conv, threshold, retention_prob)
    conv = _slc_convention(conv)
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
    return (; constraint = M, convention = String(conv), d = K,
            n_pins = n_pins, note = note, usage_hint = _slc_usage_hint(level, K))
end

"""
EXPERIMENTAL: confirmatory loading constraints are experimental.

    suggest_lambda_constraints(trait_names, d; methods = ("lower_triangular", "pin_top_one", "none"), kwargs...)
    suggest_lambda_constraints(fit::GllvmFit; methods = ("varimax_threshold", "wald_retention"), kwargs...)
    suggest_lambda_constraints(fit::TwoLevelFit; methods = ("varimax_threshold", "wald_retention"), kwargs...)

Run [`suggest_lambda_constraint`](@ref) under several conventions and compare
them, the Julia counterpart of gllvmTMB's `suggest_lambda_constraints()`.

The return value has `summary` (one named tuple per method: `method`,
`decision_basis`, `cost`, `n_entries`, `n_pins`, `n_free`, `note`),
`suggestions` (a `Dict` of the full suggestion objects), `recommended_method`
(the highest-evidence method among those requested; `profile_retention` ranks
above `wald_retention`, then `varimax_threshold`, `lower_triangular`,
`pin_top_one`, `none`) and `recommended`.

On a [`GllvmFit`](@ref) or a [`TwoLevelFit`](@ref) the default `methods` are
`("varimax_threshold", "wald_retention")`, gllvmTMB 0.9.1's default in
`R/suggest-lambda-constraint.R` at `79f276a`. Pass `y` for a `GllvmFit`, and
`y` plus `individual` for a `TwoLevelFit`: `wald_retention` reads the response
the fitter does not store. Trait names and `d` alone keep
`("lower_triangular", "pin_top_one", "none")`, because those two conventions
need a fitted model (gllvmTMB refuses them on a formula). Other keywords are
forwarded to [`suggest_lambda_constraint`](@ref). The singular function's
default `convention` stays `:lower_triangular`, gllvmTMB's `match.arg` default.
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
                                   methods = ("varimax_threshold", "wald_retention"),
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

# ---------------------------------------------------------------------------
# Data-driven retention. These follow gllvmTMB's suggest_lambda_constraint
# conventions varimax_threshold, wald_retention and profile_retention
# (R/suggest-lambda-constraint.R). The varimax step is stats::varimax
# (normalize = TRUE, eps = 1e-5), then the same axis-order and sign-anchor
# post-processing as rotate_loadings. The rotation matrix is held fixed in
# the Wald delta, matching .loading_delta_at_mle(..., T_mat = rot$T).
# ---------------------------------------------------------------------------

function _slc_fixed(x::Real, digits::Int)
    scale = 10^digits
    scaled = round(Int, abs(Float64(x)) * scale)
    ip, fp = divrem(scaled, scale)
    body = string(ip) * "." * lpad(string(fp), digits, '0')
    return (Float64(x) < 0 && scaled != 0) ? "-" * body : body
end

function _slc_usage_hint(level::Symbol, K::Int)
    if level === :unit
        return "fit_gaussian_gllvm(Y; K = $(K), lambda_constraint = result.constraint)  # ordinary unit tier. Two-level: fit_twolevel_gaussian(Y, individual; K_B = $(K), K_W, lambda_constraint = result.constraint). R: lambda_constraint = list(unit = result\$constraint)."
    end
    return "fit_twolevel_gaussian(Y, individual; K_B, K_W = $(K), lambda_constraint_W = result.constraint)  # R: lambda_constraint = list(unit_obs = result\$constraint)."
end

function _slc_retention_scope!(fit::GllvmFit, level::Symbol)
    m = fit.model
    (m.K_phy == 0 && !m.has_phy_unique) || throw(ArgumentError(
        "varimax_threshold, wald_retention and profile_retention are not implemented " *
        "for this fitter's phylogenetic block. gllvmTMB's phylo_latent is a different model."))
    if level === :unit_obs && m.K_W < 1
        throw(ArgumentError(
            "Fit has no latent term at the within-unit tier — nothing to constrain at level unit_obs"))
    end
    return nothing
end

# ρ = (Λ T) ./ sqrt(diag(ΛΛ' + diag(ψ))). ψ is nothing when the tier has no
# unique diagonal (gllvmTMB unique = FALSE). σ²_eps is not added: Gaussian
# extract_Sigma(part = "total") leaves the observation residual out.
function _slc_rho_from_lambda(Λ::AbstractMatrix, ψ, T::AbstractMatrix)
    den = diag(Λ * Λ')
    if ψ !== nothing
        den = den .+ ψ
    end
    return (Λ * T) ./ sqrt.(den)
end

function _slc_level_pieces(u, level::Symbol)
    if level === :unit
        return u.Λ_B, u.σ²_B
    end
    u.Λ_W === nothing && throw(ArgumentError(
        "retention at level unit_obs needs a within-unit loading matrix"))
    return u.Λ_W, u.σ²_W
end

function _slc_require_y(y, fit::GllvmFit, conv::Symbol)
    y === nothing && throw(ArgumentError(
        "suggest_lambda_constraint(convention = :$(conv)) needs y, the same response " *
        "matrix passed to fit_gaussian_gllvm"))
    y isa AbstractMatrix{<:Real} || throw(ArgumentError(
        "y must be the traits × sites response matrix"))
    size(y, 1) == fit.model.p || throw(ArgumentError(
        "y must have $(fit.model.p) trait rows; got $(size(y, 1))"))
    return y
end

# stats::varimax (R factanal.R): Kaiser normalization, eps = 1e-5, 1000 iterations.
# Returns the orthogonal rotmat TT. Λ_rot = Λ * TT before axis order and signs.
function _slc_stats_varimax(Λ::AbstractMatrix)
    p, k = size(Λ)
    T = Matrix{Float64}(I, k, k)
    k < 2 && return T
    h = sqrt.(vec(sum(abs2, Λ; dims = 2)))
    X = Λ ./ h
    d = 0.0
    for _ in 1:1000
        z = X * T
        colsq = vec(sum(abs2, z; dims = 1)) ./ p
        B = X' * (z .^ 3 .- z * Diagonal(colsq))
        F = svd(B)
        T = F.U * F.Vt
        dpast = d
        d = sum(F.S)
        d < dpast * (1 + 1e-5) && break
    end
    return T
end

# Λ_rot and T with Λ_rot = Λ * T, after decreasing colSums(Λ²) order and a
# positive anchor (the largest-|loading| trait on each returned axis).
function _slc_ordered_varimax(Λ::AbstractMatrix)
    K = size(Λ, 2)
    if K <= 1
        return Matrix{Float64}(Λ), Matrix{Float64}(I, K, K)
    end
    T = _slc_stats_varimax(Λ)
    Λrot = Λ * T
    order = sortperm(vec(sum(abs2, Λrot; dims = 1)); rev = true)
    Λrot = Λrot[:, order]
    T = T[:, order]
    for k in 1:K
        at = argmax(abs.(view(Λrot, :, k)))
        if Λrot[at, k] < 0
            Λrot[:, k] .*= -1
            T[:, k] .*= -1
        end
    end
    return Λrot, T
end

# rho[t, k] = (Λ(θ) * T)[t, k] / sqrt(Σ_total[t, t]). T is fixed.
# Σ_total is ΛΛ' (unique = FALSE) or ΛΛ' + diag(ψ) (unique = TRUE) at `level`.
# Dividing by a structurally one-nonzero row's own norm cancels a scale, so
# those standardized SEs are zero when ψ is nothing.
function _slc_rho_rotated(θ::AbstractVector, spec::NamedTuple, T::AbstractMatrix,
                          level::Symbol = :unit)
    u = _derived_unpack(θ, spec)
    Λ, ψ = _slc_level_pieces(u, level)
    return _slc_rho_from_lambda(Λ, ψ, T)
end

function _slc_salience_prob(rho::AbstractVecOrMat, se::AbstractVecOrMat, threshold::Real)
    ε = eps(Float64)
    zc = atanh(Float64(threshold))
    prob = similar(rho, Float64)
    for i in eachindex(rho, se, prob)
        if se[i] == 0
            prob[i] = abs(rho[i]) > threshold ? 1.0 : 0.0
        else
            ρ = clamp(rho[i], -1 + ε, 1 - ε)
            se_z = se[i] / max(1 - ρ^2, ε)
            z = atanh(ρ)
            prob[i] = 1 - cdf(Normal(), (zc - z) / se_z) + cdf(Normal(), (-zc - z) / se_z)
        end
    end
    return prob
end

function _slc_wald_numbers(fit::GllvmFit, y::AbstractMatrix, threshold::Real;
                           level::Symbol = :unit)
    Λ = level === :unit ? Matrix{Float64}(fit.pars.Λ) : Matrix{Float64}(fit.pars.Λ_W)
    K = size(Λ, 2)
    T = K == 1 ? Matrix{Float64}(I, 1, 1) : _slc_ordered_varimax(Λ)[2]
    spec = _derived_spec(fit)
    θ̂ = fit.pars.θ_packed
    rho = _slc_rho_rotated(θ̂, spec, T, level)
    Σθ, pd = _tw_sigma_from_hessian(fit, y, nothing, nothing)
    if Σθ === nothing || !pd
        return _slc_wald_blank(Λ)
    end
    J = ForwardDiff.jacobian(θ -> vec(_slc_rho_rotated(θ, spec, T, level)), θ̂)
    se = reshape(sqrt.(max.(diag(J * Σθ * J'), 0.0)), size(Λ))
    prob = _slc_salience_prob(rho, se, threshold)
    return (; rho = rho, se = se, prob = prob, hessian_pd = true)
end

# Per-entry 2 ΔlogLik against a zero pin. NaN marks an engine upper-triangle
# pin or a refit that did not converge with a positive-definite Hessian.
function _slc_profile_numbers(fit::GllvmFit, y::AbstractMatrix, retention_prob::Real;
                              level::Symbol = :unit)
    Λlvl = level === :unit ? fit.pars.Λ : fit.pars.Λ_W
    n_traits, K = size(Λlvl)
    _, pd0 = _tw_sigma_from_hessian(fit, y, nothing, nothing)
    pd0 || @warn "Baseline exploratory fit has a non-PD Hessian. Profile retention does not use that Hessian for the test, but the baseline fit itself may need fewer free parameters."
    ll_full = fit.logLik
    crit = quantile(Chisq(1), retention_prob)
    LR = fill(NaN, n_traits, K)
    n_tested = 0
    n_skipped = 0
    ordinary = _slc_is_ordinary_unit(fit, level)
    for i in 1:n_traits, j in 1:K
        j > i && continue
        if ordinary
            M_test = fill(NaN, n_traits, K)
            M_test[i, j] = 0.0
            fit_test = fit_gaussian_gllvm(y; K = K, lambda_constraint = M_test)
            ok = fit_test.converged
            if ok
                _, pd = _tw_sigma_from_hessian(fit_test, y, nothing, nothing)
                ok = pd
            end
            ll_test = ok ? fit_test.logLik : NaN
        else
            name = level === :unit ? "Lambda_B[$i,$j]" : "Lambda_W[$i,$j]"
            idx = _profile_parm_index(fit, name)
            fixes = [(idx, 0.0)]
            ll_test, ok, θ_red, converged = _profile_refit_with_multi_fixed(
                fit, fixes, y;
                x_tol = 1e-8, f_tol = 0.0, g_tol = 1e-6, iterations = 500)
            if ok && converged
                θ, free_idx = _slc_assemble_theta(fit.pars.θ_packed, fixes, θ_red)
                ok = _slc_free_pd(fit, y, θ, free_idx)
            else
                ok = false
            end
        end
        if !ok
            n_skipped += 1
            continue
        end
        LR[i, j] = 2 * (ll_full - ll_test)
        n_tested += 1
    end
    return (; LR = LR, n_tested = n_tested, n_skipped = n_skipped, crit = crit)
end

function _slc_result(M::Matrix{Float64}, conv::Symbol, K::Int, n_pins::Int,
                     note::AbstractString, level::Symbol;
                     hessian_pd::Union{Nothing,Bool} = nothing)
    base = (; constraint = M, convention = String(conv), d = K,
            n_pins = n_pins, note = String(note), usage_hint = _slc_usage_hint(level, K))
    return hessian_pd === nothing ? base : (; base..., hessian_pd)
end

function _slc_wald_blank(Λ)
    nan = fill(NaN, size(Λ))
    return (; rho = nan, se = nan, prob = nan, hessian_pd = false)
end

function _slc_wald_nonpd(M::Matrix{Float64}, K::Int, level::Symbol)
    @warn _SLC_WALD_NONPD_NOTE
    return _slc_result(M, :wald_retention, K, 0, _SLC_WALD_NONPD_NOTE, level;
                       hessian_pd = false)
end

function _slc_is_ordinary_unit(fit::GllvmFit, level::Symbol)
    m = fit.model
    return level === :unit && m.K_W == 0 && !m.has_diag && m.K_phy == 0 && !m.has_phy_unique
end

function _slc_assemble_theta(θ̂::AbstractVector, fixes, θ_red)
    N = length(θ̂)
    fixed_dict = Dict{Int, Float64}(fixes)
    free_idx = [j for j in 1:N if !haskey(fixed_dict, j)]
    θ = Vector{Float64}(undef, N)
    for (idx, v) in fixes
        θ[idx] = v
    end
    for (r, j) in enumerate(free_idx)
        θ[j] = θ_red[r]
    end
    return θ, free_idx
end

function _slc_free_pd(fit::GllvmFit, y::AbstractMatrix, θ::AbstractVector, free_idx)
    spec = _profile_spec(fit)
    nll = θv -> gaussian_nll_packed(θv, y; spec = spec)
    H = try
        ForwardDiff.hessian(nll, θ)
    catch e
        e isa InterruptException && rethrow()
        return false
    end
    _, pd = _tw_sigma_from_hessian_matrix(H[free_idx, free_idx])
    return pd
end

function _suggest_lambda_retention(fit::GllvmFit, trait_names::Vector{String}, K::Int;
                                  y = nothing,
                                  convention::Symbol,
                                  level::Symbol,
                                  threshold::Real,
                                  retention_prob::Real)
    n_traits = length(trait_names)
    K > n_traits && throw(ArgumentError(
        "Number of factors K = $K exceeds number of traits T = $n_traits. A T x K loadings matrix requires K <= T."))
    _slc_retention_scope!(fit, level)
    Λ = level === :unit ? Matrix{Float64}(fit.pars.Λ) : Matrix{Float64}(fit.pars.Λ_W)
    size(Λ) == (n_traits, K) || throw(ArgumentError(
        "loadings at level $(level) are $(size(Λ)); retention expects $(n_traits) × $(K)"))
    M = fill(NaN, n_traits, K)
    if convention === :varimax_threshold
        if K == 1
            note = "K = 1: no rotational ambiguity exists for a single factor, so varimax_threshold returns an all-NA matrix."
            return _slc_result(M, convention, K, 0, note, level)
        end
        _, T = _slc_ordered_varimax(Λ)
        spec = _derived_spec(fit)
        rho = _slc_rho_rotated(fit.pars.θ_packed, spec, T, level)
        all(v -> isfinite(v), rho) || throw(ArgumentError(
            "Cannot standardize loadings because at least one trait has non-positive total variance."))
        mask = abs.(rho) .< threshold
        M[mask] .= 0.0
        n_pins = count(mask)
        note = "varimax_threshold: rotated Lambda to varimax, standardised each row by sqrt(Sigma_total[t,t]), and pinned $(n_pins) entries with |rho| < $(_slc_fixed(threshold, 2)). Hard cutoff; no uncertainty. Use 'wald_retention' for the uncertainty-aware version."
        return _slc_result(M, convention, K, n_pins, note, level)
    elseif convention === :wald_retention
        y = _slc_require_y(y, fit, convention)
        numbers = _slc_wald_numbers(fit, y, threshold; level = level)
        numbers.hessian_pd || return _slc_wald_nonpd(M, K, level)
        mask = numbers.prob .< retention_prob
        M[mask] .= 0.0
        n_pins = count(mask)
        which_rot = K > 1 ? "varimax-rotated loadings;" : "unrotated loadings (K=1);"
        note = "wald_retention: $(which_rot) pinned $(n_pins) entries where Pr(|rho| > $(_slc_fixed(threshold, 2))) < $(_slc_fixed(retention_prob, 2)) under the joint-delta Fisher-z approximation. Each rho uses sqrt(Sigma_total[t,t]); the fitted rotation matrix is treated as fixed. Use profile_retention when you want raw-Lambda likelihood-ratio refits for higher-order curvature checks."
        return _slc_result(M, convention, K, n_pins, note, level)
    else
        y = _slc_require_y(y, fit, convention)
        if haskey(fit.pars, :lambda_constraint)
            M0 = fit.pars.lambda_constraint
            if M0 !== nothing && any(x -> x isa Real && isfinite(x), M0)
                throw(ArgumentError(
                    "profile_retention starts from the exploratory fit. Refit without lambda_constraint, then pass that fit."))
            end
        end
        # Trait intercepts live in pars.β even when X is omitted. A non-empty
        # β_fixed mask means a covariate design, which the refit does not rebuild.
        β_fixed = haskey(fit.pars, :β_fixed) ? fit.pars.β_fixed : Bool[]
        if β_fixed isa AbstractVector && !isempty(β_fixed)
            throw(ArgumentError(
                "profile_retention refits with fit_gaussian_gllvm and no covariate design. This fit has a β block."))
        end
        α = haskey(fit.pars, :alpha_lv) ? fit.pars.alpha_lv : nothing
        α === nothing || throw(ArgumentError(
            "profile_retention refits with fit_gaussian_gllvm and no predictor-informed latents. This fit has alpha_lv."))
        numbers = _slc_profile_numbers(fit, y, retention_prob; level = level)
        for i in 1:n_traits, j in 1:K
            isfinite(numbers.LR[i, j]) && numbers.LR[i, j] <= numbers.crit && (M[i, j] = 0.0)
        end
        n_pins = count(!isnan, M)
        note = "profile_retention: per-entry LRT against H0:Lambda = 0 (retention_prob = $(_slc_fixed(retention_prob, 2)) => alpha = $(_slc_fixed(1 - retention_prob, 2)), chi^2_1 critical = $(_slc_fixed(numbers.crit, 3))). Tested $(numbers.n_tested) entries; $(numbers.n_skipped) skipped (non-converged or non-PD test refit, kept free for safety); pinned $(n_pins) entries where the data did not reject the null. Lower-triangular parameterisation (not varimax-rotated). Robust to non-PD Hessians in baseline and test refits."
        return _slc_result(M, convention, K, n_pins, note, level)
    end
end

# Repeated-measures Gaussian. Σ_total at either level is the TwoLevelFit
# extract_Sigma total, which is ΛΛ' + diag(ψ) and does not include an
# observation residual. That is gllvmTMB's extract_Sigma(part = "total")
# for unique = TRUE at that tier.
function _slc_twolevel_theta(fit::TwoLevelFit)
    return vcat(pack_lambda(fit.Λ_B), log.(fit.σ²_B),
                pack_lambda(fit.Λ_W), log.(fit.σ²_W))
end

function _slc_twolevel_rho(θ::AbstractVector, p::Int, K_B::Int, K_W::Int,
                           T::AbstractMatrix, level::Symbol)
    Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ, p, K_B, K_W)
    if level === :unit
        return _slc_rho_from_lambda(Λ_B, σ²_B, T)
    end
    return _slc_rho_from_lambda(Λ_W, σ²_W, T)
end

function _slc_twolevel_prepared(fit::TwoLevelFit, y::AbstractMatrix, individual::AbstractVector)
    p = size(fit.Λ_B, 1)
    size(y, 1) == p || throw(DimensionMismatch(
        "y has $(size(y, 1)) traits; the fit has $p"))
    size(y, 2) == length(individual) || throw(DimensionMismatch(
        "individual length must equal n_obs = $(size(y, 2))"))
    yf = Matrix{Float64}(y)
    μ = vec(sum(yf, dims = 2)) ./ size(yf, 2)
    yf = yf .- reshape(μ, p, 1)
    codes, _ = _code_grouping(individual)
    L = maximum(codes)
    L == fit.nindiv || throw(ArgumentError(
        "individual has $L groups; fit_twolevel_gaussian recorded $(fit.nindiv)"))
    ind_idx = [findall(==(g), codes) for g in 1:L]
    return yf, ind_idx
end

function _slc_twolevel_nll(θ, yf, ind_idx, p, K_B, K_W)
    Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ, p, K_B, K_W)
    return -_twolevel_loglik(yf, ind_idx, Λ_B, σ²_B, Λ_W, σ²_W)
end

# gllvmTMB fixes sigma_eps at max(sd(y)/1000, 1e-6) when the within-unit
# diagonal already absorbs the observation residual. pdHess is TMB's
# central-difference Hessian of the gradient (ndeps = 0.001) on the free
# log-SD parameters, followed by a Cholesky check. Julia stores log-variance,
# so the difference step is taken after converting those coordinates to log-SD.
const _SLC_PDHESS_NDEPS = 0.001

function _slc_twolevel_sigma_eps(y::AbstractMatrix)
    return max(1e-3 * std(vec(Float64.(y))), 1e-6)
end

function _slc_logvar_to_logsd(θ::AbstractVector, p::Int, K_B::Int, K_W::Int)
    nB = rr_theta_len(p, K_B)
    nW = rr_theta_len(p, K_W)
    φ = collect(Float64, θ)
    φ[nB+1:nB+p] ./= 2
    φ[nB+p+nW+1:nB+p+nW+p] ./= 2
    return φ
end

function _slc_logsd_to_logvar(φ::AbstractVector, p::Int, K_B::Int, K_W::Int)
    nB = rr_theta_len(p, K_B)
    nW = rr_theta_len(p, K_W)
    θ = collect(φ)
    θ[nB+1:nB+p] .*= 2
    θ[nB+p+nW+1:nB+p+nW+p] .*= 2
    return θ
end

function _slc_twolevel_pdhess(yf, ind_idx, p, K_B, K_W, θ, pin::Int, sigma_eps::Real)
    φ = _slc_logvar_to_logsd(θ, p, K_B, K_W)
    free = setdiff(1:length(φ), pin)
    function nll(φv)
        θv = _slc_logsd_to_logvar(φv, p, K_B, K_W)
        Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θv, p, K_B, K_W)
        return -_twolevel_loglik(yf, ind_idx, Λ_B, σ²_B, Λ_W, σ²_W .+ sigma_eps^2)
    end
    h = _SLC_PDHESS_NDEPS
    H = zeros(length(free), length(free))
    for (c, j) in enumerate(free)
        φp = copy(φ); φp[j] += h
        φm = copy(φ); φm[j] -= h
        gp = ForwardDiff.gradient(nll, φp)
        gm = ForwardDiff.gradient(nll, φm)
        H[:, c] .= (gp[free] .- gm[free]) ./ (2h)
    end
    all(isfinite, H) || return false
    _, pd = _tw_sigma_from_hessian_matrix(H)
    return pd
end

function _slc_twolevel_wald(fit::TwoLevelFit, y, individual, threshold::Real, level::Symbol)
    y isa AbstractMatrix || throw(ArgumentError(
        "wald_retention needs y, the matrix passed to fit_twolevel_gaussian"))
    individual isa AbstractVector || throw(ArgumentError(
        "wald_retention needs individual, the grouping vector passed to fit_twolevel_gaussian"))
    p = size(fit.Λ_B, 1)
    K_B = size(fit.Λ_B, 2)
    K_W = size(fit.Λ_W, 2)
    Λ = level === :unit ? Matrix{Float64}(fit.Λ_B) : Matrix{Float64}(fit.Λ_W)
    K = size(Λ, 2)
    T = K == 1 ? Matrix{Float64}(I, 1, 1) : _slc_ordered_varimax(Λ)[2]
    θ̂ = _slc_twolevel_theta(fit)
    yf, ind_idx = _slc_twolevel_prepared(fit, y, individual)
    nll = θ -> _slc_twolevel_nll(θ, yf, ind_idx, p, K_B, K_W)
    H = try
        ForwardDiff.hessian(nll, θ̂)
    catch e
        e isa InterruptException && rethrow()
        return _slc_wald_blank(Λ)
    end
    Σθ, pd = _tw_sigma_from_hessian_matrix(H)
    (Σθ === nothing || !pd) && return _slc_wald_blank(Λ)
    rho = _slc_twolevel_rho(θ̂, p, K_B, K_W, T, level)
    J = ForwardDiff.jacobian(θ -> vec(_slc_twolevel_rho(θ, p, K_B, K_W, T, level)), θ̂)
    se = reshape(sqrt.(max.(diag(J * Σθ * J'), 0.0)), size(Λ))
    prob = _slc_salience_prob(rho, se, threshold)
    return (; rho = rho, se = se, prob = prob, hessian_pd = true)
end

function _slc_twolevel_profile(fit::TwoLevelFit, y, individual, retention_prob::Real, level::Symbol)
    y isa AbstractMatrix || throw(ArgumentError(
        "profile_retention needs y, the matrix passed to fit_twolevel_gaussian"))
    individual isa AbstractVector || throw(ArgumentError(
        "profile_retention needs individual, the grouping vector passed to fit_twolevel_gaussian"))
    p = size(fit.Λ_B, 1)
    K_B = size(fit.Λ_B, 2)
    K_W = size(fit.Λ_W, 2)
    Λ = level === :unit ? fit.Λ_B : fit.Λ_W
    n_traits, K = size(Λ)
    yf, ind_idx = _slc_twolevel_prepared(fit, y, individual)
    ll_full = fit.loglik
    crit = quantile(Chisq(1), retention_prob)
    LR = fill(NaN, n_traits, K)
    n_tested = 0
    n_skipped = 0
    offset = level === :unit ? 0 : rr_theta_len(p, K_B) + p
    K_tier = level === :unit ? K_B : K_W
    sigma_eps = _slc_twolevel_sigma_eps(y)
    for i in 1:n_traits, j in 1:K
        j > i && continue
        M_test = fill(NaN, n_traits, K)
        M_test[i, j] = 0.0
        fit_test = fit_twolevel_gaussian(y, individual; K_B = K_B, K_W = K_W,
            lambda_constraint = level === :unit ? M_test : nothing,
            lambda_constraint_W = level === :unit_obs ? M_test : nothing)
        ok = fit_test.converged
        if ok
            θ = _slc_twolevel_theta(fit_test)
            pin = offset + _twolevel_loading_index(p, K_tier, i, j)
            ok = try
                _slc_twolevel_pdhess(yf, ind_idx, p, K_B, K_W, θ, pin, sigma_eps)
            catch e
                e isa InterruptException && rethrow()
                false
            end
        end
        if !ok
            n_skipped += 1
            continue
        end
        LR[i, j] = 2 * (ll_full - fit_test.loglik)
        n_tested += 1
    end
    return (; LR = LR, n_tested = n_tested, n_skipped = n_skipped, crit = crit)
end

function suggest_lambda_constraint(fit::TwoLevelFit;
                                  trait_names = nothing,
                                  convention = :lower_triangular,
                                  level = :unit,
                                  threshold::Real = 0.30,
                                  retention_prob::Real = 0.90,
                                  sigma_d2 = nothing,
                                  site = nothing,
                                  unit = nothing,
                                  y = nothing,
                                  individual = nothing)
    _slc_sigma_site!(sigma_d2, site)
    level_sym = _slc_level(level)
    p = size(fit.Λ_B, 1)
    Λ = level_sym === :unit ? fit.Λ_B : fit.Λ_W
    K = size(Λ, 2)
    names = if trait_names === nothing
        string.("t", 1:p)
    else
        trait_names isa AbstractVector || throw(ArgumentError(
            "trait_names must be a vector of $(p) names"))
        String.(trait_names)
    end
    length(names) == p || throw(ArgumentError(
        "trait_names must have length $(p) (one per trait); got $(length(names))"))
    conv = _slc_convention_name(convention)
    _slc_check_retention_args(conv, threshold, retention_prob)
    if conv in (:varimax_threshold, :wald_retention, :profile_retention)
        return _suggest_lambda_retention_twolevel(fit, names, K;
            y = y, individual = individual, convention = conv, level = level_sym,
            threshold = threshold, retention_prob = retention_prob)
    end
    return _suggest_lambda_matrix(names, K;
        convention = conv, level = level_sym,
        threshold = threshold, retention_prob = retention_prob)
end

function suggest_lambda_constraints(fit::TwoLevelFit;
                                   methods = ("varimax_threshold", "wald_retention"),
                                   kwargs...)
    return _suggest_lambda_constraints(methods) do method
        suggest_lambda_constraint(fit; convention = method, kwargs...)
    end
end

function _suggest_lambda_retention_twolevel(fit::TwoLevelFit, trait_names::Vector{String}, K::Int;
                                           y = nothing,
                                           individual = nothing,
                                           convention::Symbol,
                                           level::Symbol,
                                           threshold::Real,
                                           retention_prob::Real)
    n_traits = length(trait_names)
    K > n_traits && throw(ArgumentError(
        "Number of factors K = $K exceeds number of traits T = $n_traits. A T x K loadings matrix requires K <= T."))
    Λ = level === :unit ? Matrix{Float64}(fit.Λ_B) : Matrix{Float64}(fit.Λ_W)
    size(Λ) == (n_traits, K) || throw(ArgumentError(
        "loadings at level $(level) are $(size(Λ)); retention expects $(n_traits) × $(K)"))
    M = fill(NaN, n_traits, K)
    if convention === :varimax_threshold
        if K == 1
            note = "K = 1: no rotational ambiguity exists for a single factor, so varimax_threshold returns an all-NA matrix."
            return _slc_result(M, convention, K, 0, note, level)
        end
        _, T = _slc_ordered_varimax(Λ)
        p = size(fit.Λ_B, 1)
        rho = _slc_twolevel_rho(_slc_twolevel_theta(fit), p, size(fit.Λ_B, 2), size(fit.Λ_W, 2), T, level)
        all(v -> isfinite(v), rho) || throw(ArgumentError(
            "Cannot standardize loadings because at least one trait has non-positive total variance."))
        mask = abs.(rho) .< threshold
        M[mask] .= 0.0
        n_pins = count(mask)
        note = "varimax_threshold: rotated Lambda to varimax, standardised each row by sqrt(Sigma_total[t,t]), and pinned $(n_pins) entries with |rho| < $(_slc_fixed(threshold, 2)). Hard cutoff; no uncertainty. Use 'wald_retention' for the uncertainty-aware version."
        return _slc_result(M, convention, K, n_pins, note, level)
    elseif convention === :wald_retention
        numbers = _slc_twolevel_wald(fit, y, individual, threshold, level)
        numbers.hessian_pd || return _slc_wald_nonpd(M, K, level)
        mask = numbers.prob .< retention_prob
        M[mask] .= 0.0
        n_pins = count(mask)
        which_rot = K > 1 ? "varimax-rotated loadings;" : "unrotated loadings (K=1);"
        note = "wald_retention: $(which_rot) pinned $(n_pins) entries where Pr(|rho| > $(_slc_fixed(threshold, 2))) < $(_slc_fixed(retention_prob, 2)) under the joint-delta Fisher-z approximation. Each rho uses sqrt(Sigma_total[t,t]); the fitted rotation matrix is treated as fixed. Use profile_retention when you want raw-Lambda likelihood-ratio refits for higher-order curvature checks."
        return _slc_result(M, convention, K, n_pins, note, level)
    else
        numbers = _slc_twolevel_profile(fit, y, individual, retention_prob, level)
        for i in 1:n_traits, j in 1:K
            isfinite(numbers.LR[i, j]) && numbers.LR[i, j] <= numbers.crit && (M[i, j] = 0.0)
        end
        n_pins = count(!isnan, M)
        note = "profile_retention: per-entry LRT against H0:Lambda = 0 (retention_prob = $(_slc_fixed(retention_prob, 2)) => alpha = $(_slc_fixed(1 - retention_prob, 2)), chi^2_1 critical = $(_slc_fixed(numbers.crit, 3))). Tested $(numbers.n_tested) entries; $(numbers.n_skipped) skipped (non-converged or non-PD test refit, kept free for safety); pinned $(n_pins) entries where the data did not reject the null. Lower-triangular parameterisation (not varimax-rotated). Robust to non-PD Hessians in baseline and test refits."
        return _slc_result(M, convention, K, n_pins, note, level)
    end
end
