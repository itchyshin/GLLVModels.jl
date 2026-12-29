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
const _SLC_WALD_NOT_CONVERGED_NOTE =
    "wald_retention: the fit did not converge (converged = false), so no Wald standard errors are computed; returning NaN entries and no pins. Refit with more iterations."
const _SLC_WALD_NOT_STATIONARY_NOTE =
    "No standard errors: the fit is not next to a stationary point of the likelihood of the y and individual passed (five Newton steps do not reach one, or the log-likelihood there differs from the fit's by more than 5e-4). Refit with more iterations, and pass the data the fit was made with."
const _SLC_WALD_WEAK_NOTE =
    "Some entries have no standard error (NaN) and are not pinned: they depend on a direction of the parameters whose curvature is below this package's fixed cut (1e-3 in unit-free coordinates, a standard error of more than 30 trait standard deviations along it). The rule is cautious: it can also drop an entry whose standard error would have been usable."
const _SLC_WALD_HIDDEN_NOTE =
    "Some entries have no standard error (NaN) and are not pinned: they move with a unique variance at zero that the data hold there only weakly, and a standard error computed with that variance held at zero would be more than 10 percent too small."
const _SLC_WALD_FLAT_ENTRY_NOTE =
    "Some entries have no standard error (NaN) and are not pinned: the level's loadings and unique variances can change together without changing its covariance (for example a factor with only two free loadings), and these entries change with them."
const _SLC_WALD_BOUNDARY_NOTE =
    "No standard errors at this level: it has two or more factors and a unique variance at zero. Standard errors computed with that variance held at zero were measured to be up to several times too small there, so every entry of the level is NaN and none is pinned."
const _SLC_WALD_FLAT_NOTE =
    "No standard errors at this level: it has two or more factors, and its loadings and unique variances can change together without changing the level's covariance (for example more parameters than covariance entries, or a factor with only two free loadings). The rotated loadings then depend on where along that direction the optimiser stopped, so every entry of the level is NaN and none is pinned."
const _SLC_WALD_UNCENTRED_NOTE =
    "The fit's log-likelihood is that of the uncentred data with the mean held at 0 (center = false), so the standard errors use that likelihood."

"""
EXPERIMENTAL: confirmatory loading constraints are experimental.

    confirmatory_lambda(species, group, d; loads_on, anchors = missing,
                        axis_labels = nothing) -> Matrix{Float64}
    confirmatory_lambda(species, group, d, loads_on[, anchors[, axis_labels]])

Build the `length(species)` by `d` confirmatory loading-constraint matrix from
a discrete group hypothesis, the Julia counterpart of gllvmTMB's
`confirmatory_lambda()`.

Each named group in `loads_on` is pinned to load only on the listed latent
axes: every other axis is `0`. Groups that appear in `group` but not in
`loads_on` stay free on every axis. Free cells are `NaN` (R's `NA`). Pass the
matrix to [`fit_gaussian_gllvm`](@ref) as `lambda_constraint = M`.

`loads_on`, `anchors` and `axis_labels` can also be given by position, in R's
argument order. `species` and anchor names are strings or symbols. A species
whose `group` is `missing` belongs to no group and stays free on every axis.
Group codes, in `group` and in `loads_on`, are strings, symbols or numbers;
`1`, `1.0` and `"1"` are the same group.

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
  If the first mapped group for an axis is absent, this raises an error.
- `:auto` picks anchors in the same way after skipping absent mapped groups.
- a length-`d` vector names one anchor species per axis, pinned at `+1`.
  `missing`, `nothing` or `""` skips that axis. A length-1 `missing` means
  no anchors, as in R. With `d = 1` the name can be given without a vector.

Rows follow `species` in order. `axis_labels` is checked for length `d` and
is not stored on the matrix (a Julia `Matrix` has no dimnames); the columns
are axes `1:d` in order.

A group named in `loads_on` with no member in `group` warns and is skipped
when building the matrix. The constructor also warns if a response's only
free loadings are in the strict upper triangle, where the fit fixes them at
zero. Duplicate species names, a non-positive `d`, an axis outside `1:d`,
or an anchor that is not in `species` raise `ArgumentError`.
"""
function confirmatory_lambda(species::AbstractVector,
                             group::AbstractVector,
                             d::Real;
                             loads_on,
                             anchors = missing,
                             axis_labels = nothing)
    all(s -> s isa Union{AbstractString, Symbol}, species) || throw(ArgumentError(
        "species must be a vector of strings or symbols"))
    species_s = String[String(s) for s in species]
    n = length(species_s)
    n == 0 && throw(ArgumentError("species must have at least one element"))
    any(isempty, species_s) && throw(ArgumentError("species must not contain empty names"))
    length(unique(species_s)) == n ||
        throw(ArgumentError("species must not contain duplicates"))
    length(group) == n || throw(ArgumentError(
        "species and group must have the same length (got $n and $(length(group)))"))
    # A missing entry matches no group, as R's `which(group == grp)`.
    group_s = Union{Missing, String}[ismissing(g) ? missing : _confirmatory_code(g) for g in group]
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
        members = findall(isequal(grp), group_s)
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
    unestimable = [species_s[i] for i in 1:min(n, d_int - 1)
                   if all(iszero, view(M, i, 1:i)) && any(isnan, view(M, i, i+1:d_int))]
    if !isempty(unestimable)
        @warn "Responses $(join(unestimable, ", ")) will have no estimated loading. Their groups load only on axes in the strict upper triangle."
    end
    return M
end

# R's argument order: loads_on, anchors and axis_labels by position.
confirmatory_lambda(species::AbstractVector, group::AbstractVector, d::Real, loads_on;
                    anchors = missing, axis_labels = nothing) =
    confirmatory_lambda(species, group, d; loads_on, anchors, axis_labels)
confirmatory_lambda(species::AbstractVector, group::AbstractVector, d::Real, loads_on, anchors;
                    axis_labels = nothing) =
    confirmatory_lambda(species, group, d; loads_on, anchors, axis_labels)
confirmatory_lambda(species::AbstractVector, group::AbstractVector, d::Real, loads_on, anchors,
                    axis_labels) =
    confirmatory_lambda(species, group, d; loads_on, anchors, axis_labels)

function _confirmatory_positive_int(d, name::AbstractString)
    (d isa Real && isfinite(d) && isinteger(d) && d >= 1) || throw(ArgumentError(
        "$name must be a single positive integer"))
    return Int(d)
end

# A group code as text, the same for `group` and `loads_on`. Whole numbers print without a decimal
# point, so 1, 1.0 and "1" are one group, as in R (`as.character(1)` is "1").
function _confirmatory_code(x)
    x isa Union{Bool, Nothing} && throw(ArgumentError(
        "group codes must be strings, symbols or numbers (got $x); use missing in group for a species without a group"))
    return x isa Real && isinteger(x) ? string(BigInt(x)) : string(x)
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
        ismissing(k) && throw(ArgumentError("a group named in loads_on must not be missing"))
        name = _confirmatory_code(k)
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
    if anchors isa AbstractString || (anchors isa Symbol && anchors !== :auto)
        anchors = [anchors]
    end
    names_out = Vector{Union{Nothing, String}}(undef, d)
    if anchors === nothing || anchors === :auto
        present_groups = anchors === :auto ? Set(group) : nothing
        for j in 1:d
            groups_on = String[]
            for (grp, axes) in load_pairs
                if j in axes && (present_groups === nothing || grp in present_groups)
                    push!(groups_on, grp)
                end
            end
            if isempty(groups_on)
                names_out[j] = nothing
                continue
            end
            members = findall(isequal(groups_on[1]), group)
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
            sp isa Union{AbstractString, Symbol} || throw(ArgumentError(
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
[`extract_residual_cov`](@ref)`(fit; level = :unit)`. At `:unit_obs` the denominator is
`Λ_W Λ_W' + diag(σ²_W)` and does not add `σ²_eps` (the `GllvmFit` method of
`extract_Sigma` at `:unit_obs` does add it). On a `TwoLevelFit` the
denominator is `diag(extract_Sigma(fit; level).Sigma)`.

The three conventions run on an ordinary unit-tier Gaussian fit, on
`has_diag = true` at `:unit`, on a within-unit block (`K_W > 0`) at
`:unit_obs`, and on a `TwoLevelFit` at either level. A phylogenetic block
raises `ArgumentError`. `:profile_retention` still starts from an exploratory
fit: no `lambda_constraint` (nor `lambda_constraint_W`) and no covariate design. On a fitted model,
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
is issued. On a repeated-measures fit, directions the data do not determine
(a tier with more loading and unique parameters than covariance entries, a
unique variance at zero, a weak curvature) do not count as "not positive
definite": the standardised loadings that depend on them get no standard
error and stay free, the others are judged as usual, and `hessian_pd = false`
is kept for a curvature that is negative by more than the numerical error
of the Hessian. Which directions count as determined is decided by a fixed
cut, not by the gradient left at the fit: with each loading counted in units
of its trait's total standard deviation and each unique variance on the log
scale, a direction is determined when its curvature exceeds `1e-3` (a
standard error of at most 31.6 such units along it). The cut is this
package's own choice: the literature gives no accepted value. It was set
from measured fits and is not a published standard. Where exactly the
optimiser stopped is rounding, so two things are decided by the likelihood
instead. A unique variance counts as at zero when setting it to exactly zero
lowers the log-likelihood by at most `5e-4`, whatever its value. And unless
every direction is determined by a wide margin, the curvatures are those of
the stationary point next to the fit (Newton steps along every direction
with a curvature above half the cut); a fit that is not next to one (the
log-likelihood there differs from the fit's by more than `5e-4`) gets `NaN`
for every entry, and so does a fit with `converged = false`. On a level with
two or more factors a unique variance at zero, or a direction that leaves
the level's covariance unchanged, gives `NaN` for every entry of that level;
on a level with one factor the entries next to a variance at zero keep their
standard error, as in gllvmTMB, unless the boundary is weakly held. The rules
are cautious: they can also remove a standard error that would have been
usable, above all when a unique variance is small but not zero. When one of
these rules removes numbers the note says which, with one exception: on a
level with one factor, the loading of a trait whose own unique variance is at
zero gets `NaN` without a note. A fit made with `center = false` is judged on the
likelihood it maximised (the mean held at 0). Other conventions omit
`hessian_pd`. `profile_retention` still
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
                           level::Symbol = :unit, X = nothing)
    Λ = level === :unit ? Matrix{Float64}(fit.pars.Λ) : Matrix{Float64}(fit.pars.Λ_W)
    K = size(Λ, 2)
    T = K == 1 ? Matrix{Float64}(I, 1, 1) : _slc_ordered_varimax(Λ)[2]
    spec = _derived_spec(fit)
    θ̂ = fit.pars.θ_packed
    rho = _slc_rho_rotated(θ̂, spec, T, level)
    Σθ, pd = _tw_sigma_from_hessian(fit, y, X, nothing)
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
                                  y = nothing, X = nothing,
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
        numbers = _slc_wald_numbers(fit, y, threshold; level, X)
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
    # the mean is profiled out, as in `fit_twolevel_gaussian(...; center = true)`
    return -_twolevel_loglik(yf, ind_idx, Λ_B, σ²_B, Λ_W, σ²_W; profile_mean = true)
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
        return -_twolevel_loglik(yf, ind_idx, Λ_B, σ²_B, Λ_W, σ²_W .+ sigma_eps^2;
                                  profile_mean = true)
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

# The two-level Wald step and the directions the data do not determine.
#
# A plain positive-definite test of the Hessian asks one yes/no question of a matrix that
# can have eigenvalues equal to zero in exact arithmetic. Their computed sign is then
# rounding, and so was the verdict (it changed with the BLAS kernel, the Julia version and
# a relative 1e-12 change of the data). There are two such cases, and both are known
# analytically:
#
#   * The likelihood depends on θ only through (Σ_B, Σ_W). A direction of θ that leaves
#     both unchanged is exactly flat. It exists at every θ when a tier has more loading and
#     unique parameters than covariance entries (K_W = 2, p = 4, unique: 11 against 10),
#     and when pins leave a factor with two free loadings. Along the flat curve θ(t) the
#     log-likelihood is constant, so with v = θ'(0) and a = θ''(0):
#     v' H v = -(gradient) · a.  At the stationary point the curvature is 0; at the point
#     where the optimiser stopped it is the leftover gradient times the bend of the curve,
#     of either sign.
#   * A unique variance at zero. The parameter is s = log σ², the likelihood is a smooth
#     function of σ² = exp(s), so both the gradient and the curvature along s are
#     c σ² (c = ∂nll/∂σ²) up to terms in σ⁴: the curvature equals the gradient component
#     and both go to 0.
#
# The fit itself is only where the optimiser stopped. L-BFGS with backtracking stops when a
# step no longer lowers the objective in floating point. That leaves a gradient of up to
# 9e-5 in the coordinates of step 1 (measured over the converged fits of 11 simulated
# designs with 40 to 320 observations on Julia 1.10 and 1.13; it grows with the size of the
# data), a unique variance on its way to zero anywhere below about 5e-4 of the trait's
# variance (most below 1e-6, some at an underflow), and a fit anywhere along a flat curve.
# Each of these is rounding: it changes with the BLAS kernel, the Julia version and a
# relative 1e-12 change of the data. So no decision between a standard error and NaN below
# compares a number of that kind with a limit. A limit is applied only to a quantity of the
# likelihood surface that refits reproduce, or one that the measurements quoted with it
# separate from the limit by orders of magnitude.
#
#   1. Coordinates without units. The loadings of trait i are counted in units of its
#      total standard deviation d_i (Σ_B + Σ_W); log variances have no unit. Gradient and
#      Hessian are then pure numbers of the same kind (changes of the log-likelihood per
#      unit step) and do not change when a trait is rescaled.
#   2. Unique variances at zero are found first, by the likelihood and not by their value
#      or by an eigenvector (`_slc_twolevel_zero_variances`): a unique variance counts as
#      at zero when setting it to exactly zero, everything else as fitted, lowers the
#      log-likelihood by no more than `_SLC_ZERO_DROP` = `_SLC_CURVATURE_CUT` / 2 = 5e-4
#      (for a likelihood that is quadratic in the variance this is a curvature along
#      log σ² below the cut of step 5, so such a variance would not be determined
#      either way). A variance that stopped on its way to zero gains from being set to
#      zero, or loses the rounding of one likelihood evaluation. In 699 such fits the
#      drop was at most 1.9e-7 for 1580 variances, above the limit for 4452, and between
#      5.6e-6 and the limit for 16: variances at 1e-4 to 1e-3 of the trait's variance
#      that the likelihood holds only weakly. Refits reproduced a drop near the limit to
#      0.1 percent (5.638e-4 to 5.642e-4), a smaller one less well (5.6e-6 to 7.1e-6),
#      so a drop within about a percent of the limit can fall on either side of it: on
#      one side the trait's entry is NaN (the whole level, with two or more factors), on
#      the other it has the two-sided Wald standard error of a fit with that variance
#      free.
#      A variance at zero is held at its value: log σ² is not a parameter of the steps
#      below, which is what TMB's delta method in log-SD coordinates amounts to. A unique
#      variance that moves along an exactly flat direction of its tier (step 3, judged in
#      the variances themselves) is held in the same way when the likelihood does not
#      notice it (the fit stopped where the flat curve ends), but it never counts as a
#      variance at zero in the rules below: whether the optimiser stopped inside the
#      flat curve or at its end is rounding, the entries of its own level are NaN either
#      way, and those of the other level do not depend on the position. Left as a
#      parameter, its log σ² would be a direction with a curvature near zero into which
#      the other quantities have a part proportional to the variance: rounding again.
#   3. The exactly flat directions are taken out analytically: they are the null space N of
#      the Jacobian of (Σ_B, Σ_W) in these coordinates (entry (i, j) over d_i d_j), with
#      the usual numerical rank (singular values below max(m, n) eps σ_max count as 0),
#      provided the covariances can be held along them to second order as well. No
#      eigenvalue of the Hessian is consulted for them. At a θ where the Jacobian only
#      loses rank (a loading column at 0) the second-order test fails, the likelihood has
#      a real curvature there (a saddle if it is negative), and N is left empty.
#   4. On the complement Q the Hessian has eigenvalues λ. A fit with no variance at zero,
#      no flat direction, every λ above twice the cut of step 5 and an error bound τ
#      (step 5) below ERR is used as it is: the plain inverse of the Hessian at the fit,
#      as before. (τ and λ here are those of the fit and carry its rounding, but which
#      route such a fit takes changes no entry between a number and NaN: every entry
#      gets a standard error on both, and the two differ as two refits do, by the
#      distance of the fit from its stationary point.)
#      Any other fit is first moved to the stationary point it stopped next to
#      (`_slc_twolevel_polish`): Newton steps along the directions with
#      λ > `_SLC_POLISH_CUT` = CUT / 2, variances at zero and pins held, until the
#      gradient along them is below `_SLC_POLISH_TOL` = 1e-7. The curvatures, and
#      everything that is compared with a limit below, are then those of the stationary
#      point and no longer depend on where the optimiser stopped; half the cut, so that
#      a curvature near the cut is polished along its own direction too. The fit counts
#      as next to that point when `_SLC_POLISH_STEPS` = 5 steps reach it and its
#      log-likelihood differs from the fit's by at most `_SLC_ZERO_DROP` (the fit is
#      then within 0.03 standard errors of it along every determined direction). In
#      1463 converged fits two steps were the most needed and 7e-10 the largest
#      difference. Otherwise the fit is not next to a stationary point of the likelihood
#      of the data passed: every entry is NaN, with a note. The reported ρ is always
#      that of the fit as passed.
#   5. At the stationary point the eigenvalues λ are sorted against two fixed numbers:
#        CUT = `_SLC_CURVATURE_CUT` = 1e-3. In these coordinates a curvature λ means a
#            standard error of 1 / sqrt(λ) along the direction, so below the cut it is
#            more than 31 trait standard deviations for a loading and a factor of e^31
#            for a variance: weakly determined in any statistical sense.
#        ERR = `_SLC_CURVATURE_REL` * CUT = 1e-4, the largest error of a curvature that
#            is accepted. Before step 4 the error is bounded by
#            τ = |gradient| + |H - H'| + n eps λ_max (the leftover gradient, the Hessian's
#            asymmetry and n ulps of its largest eigenvalue).
#      The verdict:
#        λ < -max(ERR, τ) at the fit, or λ < -ERR at the stationary point
#                             further below zero than the error: not a maximum,
#                             `hessian_pd = false` and no numbers;
#        λ > CUT              determined;
#        otherwise            not determined (weak).
#      Both numbers are this package's own choice. The literature gives no accepted cut.
#      Real curvatures form a continuum with no gap, so no cut separates "weak" from
#      "determined" by itself; 1e-3 is far below any curvature that carries a usable
#      standard error. A curvature can fall on the cut, as any number can fall on any
#      limit, but it is the curvature of the stationary point, which refits reproduced
#      to five digits or better (0.000987737 to 0.000987738 in a fit 1.2 percent below
#      the cut; 0.000987360 to 0.000987844 before the directions between CUT / 2 and CUT
#      were polished as well).
#
# Standard errors use the determined directions only. A quantity whose gradient has a part
# in N or in an undetermined direction gets NaN (and `prob` NaN, so it is never pinned): it
# is never given a number, small or large. "A part" means: any part beyond rounding in N
# (sqrt(eps) of the gradient's length); in the undetermined directions, more than
# `_SLC_LEAK_TOL` = 1e-6 of the gradient's length. A direction with curvature λ adds
# (part)² / λ to the variance, so a part below 1e-6 of the length adds less than
# 1e-12 len² / λ, which matters only for a λ that is itself rounding. A standardised
# loading of a trait whose unique variance is at zero also gets NaN: it is known only given
# that variance. When no direction is determined every entry is NaN and `hessian_pd` stays
# true: nothing says the fit is not a maximum.
#
# Five further rules, all of which only ever turn a number into NaN:
#
#   * Dependence on an exactly flat direction is judged in the variances themselves, not
#     in their logarithms (`_slc_twolevel_flat_dependence`). The flat curve of a tier
#     usually ends where one of its unique variances reaches zero, and a fit can stop
#     there. In log σ² the tangent of the curve is then the axis of that one log variance
#     (d log σ² = dσ² / σ² is infinite), the gradient of every other quantity along it is
#     zero, and steps 3 to 5 see a fit that is determined given that variance: the
#     loadings of the tier would get standard errors although they move along the curve
#     at a log-likelihood change of exactly 0. In (loadings, σ²) the tangent is the null
#     space of the Jacobian of the tier's covariance at every point of the curve, its end
#     included, so the answer no longer depends on where along the curve the optimiser
#     stopped.
#   * A level with two or more factors whose tier has an exactly flat direction gets NaN
#     for every entry, with a note. Its loadings move along the flat curve, the varimax
#     rotation is computed from the loadings where the optimiser stopped, and so every
#     rotated loading of the level, also of a trait the flat direction does not touch,
#     depends on a position that is rounding (standard errors of such entries differed
#     by up to 2.4 percent between refits of the same data).
#   * A Wald standard error describes a stationary point. A fit whose optimiser reports
#     `converged = false` gets no standard errors at all (and nothing is pinned);
#     `hessian_pd` is still decided as above.
#   * A level with two or more factors and a unique variance at zero gets NaN for every
#     entry of that level, with a note. A standard error computed with a unique variance
#     at zero is conditional on that variance staying at zero (TMB's delta method in
#     log-SD coordinates gives the same number), and with two or more factors numbers
#     kept that way were measured to be several times too small (the variance raised
#     until the log-likelihood has dropped by 1/2, everything else re-optimised: kept
#     entries moved by more than 1.5 standard errors). The other level is not covered.
#   * On a level with one factor the numbers next to a variance at zero are kept, as
#     gllvmTMB keeps them, unless the boundary is weakly held: the likelihood then falls
#     slowly as the variance is raised and the other quantities move with it. In σ²
#     itself the likelihood has a slope c and, after the determined directions are
#     profiled out, a curvature h along the variance: nll(ψ) = c ψ + h ψ² / 2 for
#     ψ = σ² / d². The variance can rise to ψ* = 1 / (c + sqrt(c² + h)) before the
#     log-likelihood has dropped by 1/2 (without end if it never does), and a quantity
#     with profiled slope r moves by r ψ* over that range. The standard error is kept only
#     if adding (r ψ*)² to its variance, summed over the variances at zero, raises the
#     standard error by less than `_SLC_CURVATURE_REL` (`_slc_twolevel_boundary_hidden`).
#     With c = 0 the sum is the plain two-sided Wald variance of the fit with that
#     variance free; with c large the added part vanishes. c, h and r are derivatives at
#     the stationary point of step 4, so the ratio compared with the limit is one of the
#     quantities that refits reproduce.
const _SLC_CURVATURE_REL = 0.1
const _SLC_CURVATURE_CUT = 1e-3
const _SLC_LEAK_TOL = 1e-6
const _SLC_ZERO_DROP = _SLC_CURVATURE_CUT / 2
const _SLC_POLISH_CUT = _SLC_CURVATURE_CUT / 2
const _SLC_POLISH_STEPS = 5
const _SLC_POLISH_TOL = 1e-7

# Units of the packed two-level parameters (d_i for the loadings of trait i, 1 otherwise)
# and the d_i. `nothing` when some d_i is not a positive number.
function _slc_twolevel_unit_scale(θ̂::AbstractVector, p::Int, K_B::Int, K_W::Int)
    Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ̂, p, K_B, K_W)
    d = sqrt.(diag(Λ_B * Λ_B' + Λ_W * Λ_W') .+ σ²_B .+ σ²_W)
    (all(isfinite, d) && all(>(0), d)) || return nothing
    scale = ones(length(θ̂))
    off_W = rr_theta_len(p, K_B) + p
    for (K, off) in ((K_B, 0), (K_W, off_W)), k in 1:K, i in k:p
        scale[off + _twolevel_loading_index(p, K, i, k)] = d[i]
    end
    return scale, d
end

# Steps 1, 3 and 5 above for the parameters `free` (pins and variances at zero left out):
# the unit scale `cf`, orthonormal bases `N` (exactly flat) and `Q` (the rest), the
# eigenvalues `λ` and eigenvectors `U` of the unit-free Hessian on Q, the unit-free
# gradient `g` and the error bound `τ`. `nothing` when there is no unit scale or a number
# is not finite; the caller then does what it always did.
function _slc_twolevel_directions(nll, θ̂::AbstractVector, H::AbstractMatrix, free,
                                  p::Int, K_B::Int, K_W::Int)
    isempty(free) && return nothing
    sc = _slc_twolevel_unit_scale(θ̂, p, K_B, K_W)
    sc === nothing && return nothing
    scale, d = sc
    cf = scale[free]
    g = cf .* ForwardDiff.gradient(nll, θ̂)[free]
    A = cf .* H[free, free] .* cf'
    (all(isfinite, g) && all(isfinite, A)) || return nothing
    function tiers(θ)
        Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ, p, K_B, K_W)
        Σ_B = Λ_B * Λ_B' + Diagonal(σ²_B)
        Σ_W = Λ_W * Λ_W' + Diagonal(σ²_W)
        return vcat([Σ_B[i, j] for j in 1:p for i in j:p],
                    [Σ_W[i, j] for j in 1:p for i in j:p])
    end
    rscale = repeat([1 / (d[i] * d[j]) for j in 1:p for i in j:p], 2)
    Js = rscale .* ForwardDiff.jacobian(tiers, θ̂)[:, free] .* cf'
    all(isfinite, Js) || return nothing
    F = svd(Js; full = true)
    r = count(>(maximum(size(Js)) * eps(Float64) * F.S[1]), F.S)
    r == 0 && return nothing
    Q = F.V[:, 1:r]
    N = F.V[:, (r + 1):end]
    # A null direction of the Jacobian is flat only if the covariances can also be held
    # to second order: the second derivative of (Σ_B, Σ_W) along every pair of null
    # directions must lie in the range of the Jacobian. Where the Jacobian merely loses
    # rank at this θ (a loading column at 0) it does not, the likelihood has a real
    # curvature there, and nothing is taken out: every direction goes to step 5.
    if size(N, 2) > 0
        R = F.U[:, 1:r]
        flat = true
        for a in 1:size(N, 2), b in a:size(N, 2)
            va = zeros(length(θ̂)); va[free] = cf .* N[:, a]
            vb = zeros(length(θ̂)); vb[free] = cf .* N[:, b]
            w = rscale .* ForwardDiff.derivative(
                s -> ForwardDiff.derivative(t -> tiers(θ̂ .+ s .* va .+ t .* vb), 0.0), 0.0)
            if norm(w .- R * (R' * w)) > sqrt(eps(Float64)) * max(1.0, norm(w))
                flat = false
                break
            end
        end
        if !flat
            Q = Matrix{Float64}(I, length(free), length(free))
            N = zeros(length(free), 0)
            r = length(free)
        end
    end
    B = Q' * ((A .+ A') ./ 2) * Q
    E = eigen(Symmetric((B .+ B') ./ 2))
    τ = norm(g) + opnorm(A .- A') + r * eps(maximum(abs, E.values))
    return (; cf = cf, d = d, Q = Q, N = N, λ = E.values, U = E.vectors, τ = τ, g = g)
end

# Step 4 above: Newton steps from the fit along the directions with curvature above
# `_SLC_POLISH_CUT` (half the cut of step 5) of the parameters `free`, until the gradient
# along them is below `_SLC_POLISH_TOL`. Returns the point reached and its directions, or
# `nothing` when the fit is not next to a stationary point: `_SLC_POLISH_STEPS` steps do
# not reach one, a number is not finite, or the log-likelihood of the point reached
# differs from the fit's by more than `_SLC_ZERO_DROP`.
function _slc_twolevel_polish(nll, θ̂::AbstractVector, dirs, free, p::Int, K_B::Int, K_W::Int)
    θ = Vector{Float64}(θ̂)
    for it in 0:_SLC_POLISH_STEPS
        keep = dirs.λ .> _SLC_POLISH_CUT
        gk = dirs.U[:, keep]' * (dirs.Q' * dirs.g)
        norm(gk) <= _SLC_POLISH_TOL && break
        it == _SLC_POLISH_STEPS && return nothing
        θ[free] .-= dirs.cf .* (dirs.Q * (dirs.U[:, keep] * (gk ./ dirs.λ[keep])))
        all(isfinite, view(θ, free)) || return nothing
        H = ForwardDiff.hessian(nll, θ)
        dirs = _slc_twolevel_directions(nll, θ, H, free, p, K_B, K_W)
        dirs === nothing && return nothing
    end
    abs(nll(θ) - nll(θ̂)) <= _SLC_ZERO_DROP || return nothing
    return θ, dirs
end

# Which entries of ρ at `level` depend on a direction of the free parameters that leaves
# that tier's covariance unchanged, judged in unit-free natural coordinates: the loadings
# of trait i over d_i and its unique variance over d_i² (not its logarithm). ρ at a level
# is a function of that tier's parameters only, so only that tier is looked at. The flat
# directions are the null space of the Jacobian of the tier's covariance (usual numerical
# rank), kept only if the covariance can be held along them to second order as well, as
# in step 3 above. An entry depends on them when the part of its gradient in that null
# space exceeds rounding (sqrt(eps) of the gradient's length); an entry whose gradient is
# not a finite number counts as dependent. Returns those entries, whether the tier has
# such a flat direction at all, and which of its unique variances move along one (a part
# of the unit vector of that variance in the null space beyond sqrt(eps)).
function _slc_twolevel_flat_dependence(θ̂::AbstractVector, free, d::AbstractVector,
                                       p::Int, K_B::Int, K_W::Int,
                                       T::AbstractMatrix, level::Symbol)
    K = level === :unit ? K_B : K_W
    rr = rr_theta_len(p, K)
    off = level === :unit ? 0 : rr_theta_len(p, K_B) + p
    û = Vector{Float64}(undef, rr + p)
    for k in 1:K, i in k:p
        j = _twolevel_loading_index(p, K, i, k)
        û[j] = θ̂[off + j] / d[i]
    end
    for t in 1:p
        û[rr + t] = exp(θ̂[off + rr + t]) / d[t]^2
    end
    cols = [j for j in 1:(rr + p) if (off + j) in free]
    n = K * p
    isempty(cols) && return falses(n), false, falses(p)
    function tier(u)
        Λ = unpack_lambda(view(u, 1:rr), p, K)
        Σ = Λ * Λ' + Diagonal(u[(rr + 1):(rr + p)])
        return [Σ[i, j] for j in 1:p for i in j:p]
    end
    rho(u) = vec(_slc_rho_from_lambda(unpack_lambda(view(u, 1:rr), p, K),
                                      u[(rr + 1):(rr + p)], T))
    Js = ForwardDiff.jacobian(tier, û)[:, cols]
    all(isfinite, Js) || return trues(n), false, falses(p)
    F = svd(Js; full = true)
    r = count(>(maximum(size(Js)) * eps(Float64) * F.S[1]), F.S)
    (r == 0 || r == length(cols)) && return falses(n), false, falses(p)
    N = F.V[:, (r + 1):end]
    R = F.U[:, 1:r]
    for a in 1:size(N, 2), b in a:size(N, 2)
        va = zeros(rr + p); va[cols] = N[:, a]
        vb = zeros(rr + p); vb[cols] = N[:, b]
        w = ForwardDiff.derivative(
            s -> ForwardDiff.derivative(t -> tier(û .+ s .* va .+ t .* vb), 0.0), 0.0)
        norm(w .- R * (R' * w)) > sqrt(eps(Float64)) * max(1.0, norm(w)) &&
            return falses(n), false, falses(p)
    end
    G = ForwardDiff.jacobian(rho, û)[:, cols]
    len = sqrt.(vec(sum(abs2, G; dims = 2)))
    leak = sqrt.(vec(sum(abs2, G * N; dims = 2)))
    moves = falses(p)
    for t in 1:p
        c = findfirst(==(rr + t), cols)
        c === nothing || (moves[t] = sqrt(sum(abs2, view(N, c, :))) > sqrt(eps(Float64)))
    end
    return [!(leak[i] <= sqrt(eps(Float64)) * len[i]) for i in 1:n], true, moves
end

# Step 2 above: the packed positions of the unique variances that are held at their value
# (setting one to exactly zero costs at most `_SLC_ZERO_DROP` of log-likelihood), and those
# of them that count as at zero for the rules on a variance at zero. `like` is the
# log-likelihood as a function of (Λ_B, σ²_B, Λ_W, σ²_W) and `moves` says, for the between
# and the within tier, which unique variances move along an exactly flat direction; those
# are held but never counted as at zero. A likelihood that cannot be evaluated with the
# variance at exactly zero (the covariance is singular there) means the variance is needed.
function _slc_twolevel_zero_variances(like, θ̂::AbstractVector, moves,
                                      p::Int, K_B::Int, K_W::Int)
    Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ̂, p, K_B, K_W)
    ll = like(Λ_B, σ²_B, Λ_W, σ²_W)
    n_B = rr_theta_len(p, K_B)
    off_W = n_B + p + rr_theta_len(p, K_W)
    held = Int[]
    at_zero = Int[]
    for (tier, off) in ((1, n_B), (2, off_W)), t in 1:p
        v_B = tier == 1 ? [k == t ? 0.0 : σ²_B[k] for k in 1:p] : σ²_B
        v_W = tier == 2 ? [k == t ? 0.0 : σ²_W[k] for k in 1:p] : σ²_W
        drop = try
            ll - like(Λ_B, v_B, Λ_W, v_W)
        catch e
            e isa InterruptException && rethrow()
            Inf
        end
        drop <= _SLC_ZERO_DROP || continue
        push!(held, off + t)
        moves[tier][t] || push!(at_zero, off + t)
    end
    return held, at_zero
end

# The variance that the standard error of each entry of ρ at `level` leaves out by
# holding the unique variance in packed position `j` (trait `t`) at its fitted value,
# (r ψ*)² in the notation above. `D` holds the determined directions as columns (in θ),
# `λ` their curvatures and `Z` the gradient of ρ along them. The variance enters as
# ψ = σ² / d_t², not through its logarithm, so its slope and curvature are real numbers
# at ψ = 0.
function _slc_twolevel_boundary_hidden(yf, ind_idx, θ̂::AbstractVector, D::AbstractMatrix,
                                       λ::AbstractVector, Z::AbstractMatrix, j::Int, t::Int,
                                       dt::Real, p::Int, K_B::Int, K_W::Int,
                                       T::AbstractMatrix, level::Symbol;
                                       profile_mean::Bool = true)
    between = j <= rr_theta_len(p, K_B) + p
    function pieces(ψ, z)
        θ = θ̂ .+ D * z
        S = promote_type(eltype(θ), typeof(ψ))
        θ0 = S[k == j ? zero(S) : θ[k] for k in eachindex(θ)]
        Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ0, p, K_B, K_W)
        if between
            σ²_B = S[k == t ? ψ * dt^2 : σ²_B[k] for k in 1:p]
        else
            σ²_W = S[k == t ? ψ * dt^2 : σ²_W[k] for k in 1:p]
        end
        return Λ_B, σ²_B, Λ_W, σ²_W
    end
    nk = length(λ)
    nllh(x) = -_twolevel_loglik(yf, ind_idx, pieces(x[1], x[2:end])...;
                                profile_mean = profile_mean)
    x̂ = vcat(exp(θ̂[j]) / dt^2, zeros(nk))
    c = ForwardDiff.gradient(nllh, x̂)[1]
    H = ForwardDiff.hessian(nllh, x̂)
    a = H[1, 2:end]
    h = H[1, 1] - sum(abs2.(a) ./ λ)
    # ψ* = 1 / (c + sqrt(c² + h)) is the positive root of c ψ + h ψ² / 2 = 1/2; when there
    # is none the log-likelihood never drops by 1/2 and the range has no end (κ = 0)
    root = c^2 + h >= 0 ? c + sqrt(c^2 + h) : 0.0
    κ = root > 0 ? root^2 : 0.0
    e = if between == (level === :unit)
        ForwardDiff.derivative(x̂[1]) do ψ
            Λ_B, σ²_B, Λ_W, σ²_W = pieces(ψ, zeros(nk))
            vec(level === :unit ? _slc_rho_from_lambda(Λ_B, σ²_B, T) :
                                  _slc_rho_from_lambda(Λ_W, σ²_W, T))
        end
    else
        zeros(size(Z, 1))
    end
    r = e .- Z * (a ./ λ)
    return [r[i] == 0 ? 0.0 : r[i]^2 / κ for i in eachindex(r)]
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
    notes = String[]
    # A fit made with `center = false` maximised the likelihood of the uncentred data with
    # the mean held at 0, and is not a stationary point of the profiled-mean likelihood
    # above. The fit does not record `center`, but its log-likelihood tells: when it is
    # that of the uncentred data and not that of the profiled mean, use that likelihood.
    y0 = Matrix{Float64}(y)
    nll_raw = θ -> -_twolevel_loglik(y0, ind_idx, _twolevel_unpack(θ, p, K_B, K_W)...;
                                     profile_mean = false)
    function reproduces(f)
        v = try
            f(θ̂)
        catch e
            e isa InterruptException && rethrow()
            NaN
        end
        return abs(v + fit.loglik) <= 1e-8 * max(1.0, abs(fit.loglik))
    end
    centred = reproduces(nll) || !reproduces(nll_raw)
    if !centred
        nll = nll_raw
        yf = y0
        push!(notes, _SLC_WALD_UNCENTRED_NOTE)
    end
    H = try
        ForwardDiff.hessian(nll, θ̂)
    catch e
        e isa InterruptException && rethrow()
        return _slc_wald_blank(Λ)
    end
    # Pinned loadings are not parameters: invert the free block, give them variance 0.
    free = setdiff(1:length(θ̂), _twolevel_pinned_indices(fit))
    rho = _slc_twolevel_rho(θ̂, p, K_B, K_W, T, level)
    J = ForwardDiff.jacobian(θ -> vec(_slc_twolevel_rho(θ, p, K_B, K_W, T, level)), θ̂)
    nan_result() = (nan = fill(NaN, size(Λ));
                    (; rho = rho, se = nan, prob = copy(nan), hessian_pd = true, notes = notes))
    sc = _slc_twolevel_unit_scale(θ̂, p, K_B, K_W)
    # entries that depend on an exactly flat direction of this level's tier, whether it has
    # one, and which unique variances of the between and the within tier move along one,
    # all judged in the variances themselves; if that cannot be computed no entry is given
    # a number
    dep, flat_here, moves = try
        sc === nothing && error("no unit scale")
        other = level === :unit ? :unit_obs : :unit
        K_o = level === :unit ? K_W : K_B
        dep_l, flat_l, mv_l = _slc_twolevel_flat_dependence(θ̂, free, sc[2], p, K_B, K_W, T, level)
        _, _, mv_o = _slc_twolevel_flat_dependence(θ̂, free, sc[2], p, K_B, K_W,
                                                   Matrix{Float64}(I, K_o, K_o), other)
        dep_l, flat_l, (level === :unit ? (mv_l, mv_o) : (mv_o, mv_l))
    catch e
        e isa InterruptException && rethrow()
        trues(length(rho)), false, (falses(p), falses(p))
    end
    # unique variances at zero: held at their value, their log σ² is not a parameter below
    zeros_found = try
        like = (Λ_B, σ²_B, Λ_W, σ²_W) ->
            _twolevel_loglik(yf, ind_idx, Λ_B, σ²_B, Λ_W, σ²_W; profile_mean = centred)
        _slc_twolevel_zero_variances(like, θ̂, moves, p, K_B, K_W)
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    zeros_found === nothing && return nan_result()
    held, at_zero = zeros_found
    par = setdiff(free, held)
    dirs = try
        _slc_twolevel_directions(nll, θ̂, H, par, p, K_B, K_W)
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    if dirs !== nothing
        err = _SLC_CURVATURE_REL * _SLC_CURVATURE_CUT
        # A curvature further below zero than the error of the Hessian: not a maximum.
        any(<(-max(err, dirs.τ)), dirs.λ) && return _slc_wald_blank(Λ)
        # A Wald standard error describes a stationary point.
        fit.converged || return nan_result()
        plain = isempty(held) && isempty(dirs.N) && !any(dep) && dirs.τ <= err &&
                all(>(2 * _SLC_CURVATURE_CUT), dirs.λ)
        if !plain
            # Not every direction is determined by a wide margin at the point where the
            # optimiser stopped: decide at the stationary point next to it.
            polished = try
                _slc_twolevel_polish(nll, θ̂, dirs, par, p, K_B, K_W)
            catch e
                e isa InterruptException && rethrow()
                nothing
            end
            if polished === nothing
                push!(notes, _SLC_WALD_NOT_STATIONARY_NOTE)
                return nan_result()
            end
            θ, dirs = polished
            (; cf, d, Q, N, λ, U) = dirs
            any(<(-err), λ) && return _slc_wald_blank(Λ)
            keep = λ .> _SLC_CURVATURE_CUT
            # Standard errors come from the determined directions, and a quantity keeps
            # its standard error only if the other directions cannot matter to it:
            #   a. its gradient has no part, beyond rounding, in an exactly flat direction
            #      (in log σ² here, and in σ² itself: `dep`);
            #   b. its part in the undetermined directions (curvature at most
            #      `_SLC_CURVATURE_CUT`) is at most `_SLC_LEAK_TOL` of its length;
            #   c. it does not change when a unique variance at zero is given another
            #      value: it is only known given that variance;
            #   d. its level does not have two or more factors together with an exactly
            #      flat direction or a variance at zero;
            #   e. on a level with one factor, holding a variance at zero at its value
            #      does not hide more than `_SLC_CURVATURE_REL` of its standard error (the
            #      boundary rule above).
            # Otherwise NaN, never a number, and `prob` is NaN so it is not pinned.
            ρθ = vec(_slc_twolevel_rho(θ, p, K_B, K_W, T, level))
            Jθ = ForwardDiff.jacobian(x -> vec(_slc_twolevel_rho(x, p, K_B, K_W, T, level)), θ)
            G = Jθ[:, par] .* cf'
            Z = G * (Q * U[:, keep])
            v = (Z .^ 2) * (1 ./ λ[keep])
            len = sqrt.(vec(sum(abs2, G; dims = 2)))
            leakN = sqrt.(vec(sum(abs2, G * N; dims = 2)))
            leakU = sqrt.(vec(sum(abs2, G * (Q * U[:, .!keep]); dims = 2)))
            rnd = sqrt(eps(Float64))
            okN(i) = leakN[i] <= rnd * len[i]
            okU(i) = leakU[i] <= _SLC_LEAK_TOL * len[i]
            se = reshape([okN(i) && okU(i) ? sqrt(max(v[i], 0.0)) : NaN for i in eachindex(v)],
                         size(Λ))
            # entries that lose their number to a weak direction alone get the note
            weak = [okN(i) && !okU(i) && !dep[i] for i in eachindex(v)]
            n_B = rr_theta_len(p, K_B)
            Dk = zeros(length(θ), count(keep))
            Dk[par, :] = cf .* (Q * U[:, keep])
            hidden_bd = zeros(length(v))
            zero_here = false               # a unique variance of this level is at zero
            for j in at_zero
                between = j <= n_B + p
                t = between ? j - n_B : j - (n_B + p + rr_theta_len(p, K_W))
                between == (level === :unit) && (zero_here = true)
                θ_up = copy(θ)
                θ_up[j] = 2 * log(d[t])             # that variance as large as the trait's
                moved = abs.(vec(_slc_twolevel_rho(θ_up, p, K_B, K_W, T, level)) .- ρθ)
                se[moved .> rnd] .= NaN
                weak[moved .> rnd] .= false
                hidden_bd .+= try
                    _slc_twolevel_boundary_hidden(yf, ind_idx, θ, Dk, λ[keep], Z, j, t,
                                                  d[t], p, K_B, K_W, T, level;
                                                  profile_mean = centred)
                catch e
                    e isa InterruptException && rethrow()
                    fill(Inf, length(v))
                end
            end
            hidden = false                  # the boundary rule removed a number
            for i in eachindex(v)
                hidden_bd[i] <= ((1 + _SLC_CURVATURE_REL)^2 - 1) * v[i] && continue
                hidden |= !isnan(se[i])
                se[i] = NaN
            end
            se[dep] .= NaN
            if K >= 2 && (flat_here || zero_here)
                fill!(se, NaN)
                flat_here && push!(notes, _SLC_WALD_FLAT_NOTE)
                zero_here && push!(notes, _SLC_WALD_BOUNDARY_NOTE)
            else
                any(weak) && push!(notes, _SLC_WALD_WEAK_NOTE)
                hidden && push!(notes, _SLC_WALD_HIDDEN_NOTE)
                flat_here && any(dep) && push!(notes, _SLC_WALD_FLAT_ENTRY_NOTE)
            end
            prob = _slc_salience_prob(rho, se, threshold)
            return (; rho = rho, se = se, prob = prob, hessian_pd = true, notes = notes)
        end
    end
    # Every direction is determined: the plain inverse of the Hessian at the fit.
    Σfree, pd = _tw_sigma_from_hessian_matrix(H[free, free])
    (Σfree === nothing || !pd) && return _slc_wald_blank(Λ)
    Σθ = zeros(length(θ̂), length(θ̂))
    Σθ[free, free] = Σfree
    se = reshape(sqrt.(max.(diag(J * Σθ * J'), 0.0)), size(Λ))
    fit.converged || fill!(se, NaN)
    prob = _slc_salience_prob(rho, se, threshold)
    return (; rho = rho, se = se, prob = prob, hessian_pd = true, notes = notes)
end

function _slc_twolevel_profile(fit::TwoLevelFit, y, individual, retention_prob::Real, level::Symbol)
    y isa AbstractMatrix || throw(ArgumentError(
        "profile_retention needs y, the matrix passed to fit_twolevel_gaussian"))
    individual isa AbstractVector || throw(ArgumentError(
        "profile_retention needs individual, the grouping vector passed to fit_twolevel_gaussian"))
    isempty(_twolevel_pinned_indices(fit)) || throw(ArgumentError(
        "profile_retention starts from the exploratory fit. Refit without lambda_constraint " *
        "and lambda_constraint_W, then pass that fit."))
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
        if !fit.converged
            @warn _SLC_WALD_NOT_CONVERGED_NOTE
            return _slc_result(M, convention, K, 0, _SLC_WALD_NOT_CONVERGED_NOTE, level)
        end
        mask = numbers.prob .< retention_prob
        M[mask] .= 0.0
        n_pins = count(mask)
        which_rot = K > 1 ? "varimax-rotated loadings;" : "unrotated loadings (K=1);"
        note = "wald_retention: $(which_rot) pinned $(n_pins) entries where Pr(|rho| > $(_slc_fixed(threshold, 2))) < $(_slc_fixed(retention_prob, 2)) under the joint-delta Fisher-z approximation. Each rho uses sqrt(Sigma_total[t,t]); the fitted rotation matrix is treated as fixed. Use profile_retention when you want raw-Lambda likelihood-ratio refits for higher-order curvature checks."
        # why some or all entries have no standard error, when a rule of this package says so
        extra = get(numbers, :notes, String[])
        isempty(extra) || (note = join(vcat(note, extra), " "))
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
