# Port of `gllvmTMB::suggest_lambda_constraint()` and `suggest_lambda_constraints()`
# (`R/suggest-lambda-constraint.R`, with helpers from `R/lambda-constraint.R` and
# `R/rotate-loadings.R`).
#
# Builds a `p × K` loading-constraint matrix `M` (`NaN` = free, numeric = pinned,
# matching `fit_gaussian_gllvm(Y; K, lambda_constraint = M)`) to fix rotational
# ambiguity of reduced-rank loadings `Λ`.

const _SLC_CONVENTIONS = (
    :lower_triangular,
    :pin_top_one,
    :none,
    :varimax_threshold,
    :wald_retention,
    :profile_retention,
)

const _SLC_PORTED_CONVENTIONS = (
    :lower_triangular,
    :pin_top_one,
    :none,
    :varimax_threshold,
)

const _SLC_UNPORTED_CONVENTIONS = (
    :wald_retention,
    :profile_retention,
)

const _SLC_FIT_REQUIRED_CONVENTIONS = (
    :varimax_threshold,
    :wald_retention,
    :profile_retention,
)

const _SLC_EVIDENCE_RANK = (
    none = 0,
    pin_top_one = 1,
    lower_triangular = 2,
    varimax_threshold = 3,
    wald_retention = 4,
    profile_retention = 5,
)

# Normalize `level` to `:unit` or `:unit_obs` (accepting legacy `:B` / `:W`).
function _slc_canonical_level(level)
    level === :unit || level === :B ? :unit :
    level === :unit_obs || level === :W ? :unit_obs :
    throw(ArgumentError(
        "level must be one of :unit, :unit_obs (or legacy :B, :W); got $(repr(level))"))
end

function _slc_validate_convention(convention)
    (convention isa Symbol && convention in _SLC_CONVENTIONS) ||
        throw(ArgumentError(
            "convention must be one of $(_SLC_CONVENTIONS); got $(repr(convention))."))
    return convention
end

function _slc_validate_threshold(threshold)
    (threshold isa Real && !(threshold isa Bool) && isfinite(threshold) &&
        0.0 <= threshold < 1.0) ||
        throw(ArgumentError(
            "threshold must be a single finite real number in [0, 1); got $(repr(threshold))."))
    return Float64(threshold)
end

function _slc_validate_retention_prob(retention_prob)
    (retention_prob isa Real && !(retention_prob isa Bool) && isfinite(retention_prob) &&
        0.0 < retention_prob < 1.0) ||
        throw(ArgumentError(
            "retention_prob must be a single finite real number in (0, 1); got $(repr(retention_prob))."))
    return Float64(retention_prob)
end

function _slc_validate_dims(n_traits::Integer, K::Integer)
    (n_traits isa Bool || K isa Bool) &&
        throw(ArgumentError("n_traits and K must be positive integers, not Bool."))
    p = Int(n_traits)
    d = Int(K)
    p >= 1 || throw(ArgumentError("n_traits must be >= 1; got $p."))
    d >= 1 || throw(ArgumentError("K must be >= 1; got $d."))
    d <= p || throw(ArgumentError(
        "Number of factors K = $d exceeds number of traits T = $p. " *
        "A T × K loadings matrix requires K <= T."))
    return p, d
end

function _slc_validate_trait_names(trait_names, p::Int)
    trait_names === nothing && return nothing
    trait_names isa AbstractVector ||
        throw(ArgumentError("trait_names must be an AbstractVector of length $p or nothing."))
    length(trait_names) == p ||
        throw(ArgumentError(
            "trait_names must have length n_traits = $p; got $(length(trait_names))."))
    return String[string(nm) for nm in trait_names]
end

# Extract the unrotated `p × K` loading matrix at `lvl` (`:unit` or `:unit_obs`).
function _slc_extract_loadings(fit::GllvmFit, lvl::Symbol)
    if lvl === :unit
        (fit.model.K >= 1 && fit.pars.Λ !== nothing && size(fit.pars.Λ, 2) >= 1) ||
            throw(ArgumentError(
                "Fit has no latent term at the unit tier -- nothing to constrain at level :unit."))
        return Matrix{Float64}(fit.pars.Λ)
    else
        (fit.model.K_W >= 1 && fit.pars.Λ_W !== nothing && size(fit.pars.Λ_W, 2) >= 1) ||
            throw(ArgumentError(
                "Fit has no latent term at the within-unit tier -- nothing to constrain at level :unit_obs."))
        return Matrix{Float64}(fit.pars.Λ_W)
    end
end

function _slc_extract_loadings(fit::TwoLevelFit, lvl::Symbol)
    Λ = lvl === :unit ? fit.Λ_B : fit.Λ_W
    size(Λ, 2) >= 1 || throw(ArgumentError(
        "Fit has no latent term at level :$(lvl) -- nothing to constrain."))
    return Matrix{Float64}(Λ)
end

function _slc_extract_loadings(fit, lvl::Symbol)
    lvl === :unit_obs && throw(ArgumentError(
        "Fit of type $(typeof(fit)) has no within-unit latent term -- " *
        "nothing to constrain at level :unit_obs."))
    Λ = try
        _loadings(fit)
    catch e
        e isa ArgumentError && throw(ArgumentError(
            "fit must be a fitted GLLVModels model with a loading matrix " *
            "(or pass (n_traits, K)); got $(typeof(fit))."))
        rethrow()
    end
    (Λ isa AbstractMatrix && size(Λ, 2) >= 1) || throw(ArgumentError(
        "Fit has no latent term at level :unit -- nothing to constrain."))
    return Matrix{Float64}(Λ)
end

# Varimax-rotated loadings with R's `getLoadings(..., rotate = "varimax")` /
# `rotate_loadings(..., method = :varimax, order_axes = true, sign_anchor = :auto)`
# convention: Kaiser-normalized varimax (`_varimax_rotation`), columns ordered by
# decreasing raw loading sum-of-squares, and each axis sign-anchored on its
# largest-`|loading|` trait.
function _varimax_rotated_loadings(Λ::AbstractMatrix)
    Λf = Matrix{Float64}(Λ)
    _, d = size(Λf)
    d <= 1 && return Λf
    Λrot, _ = _varimax_rotation(Λf)
    ss = vec(sum(abs2, Λrot; dims = 1))
    axis_order = sortperm(ss; rev = true)
    Λrot = Λrot[:, axis_order]
    for k in 1:d
        at = argmax(abs.(view(Λrot, :, k)))
        if Λrot[at, k] < 0
            Λrot[:, k] .*= -1
        end
    end
    return Λrot
end

# Standardise each row `t` of `Λ` by `sqrt(diag(extract_Sigma(fit; level, part = :total).Sigma)[t])`,
# mirroring R's `.standardize_loadings_by_total_variance()`.
function _standardize_loadings_by_total_variance(fit, Λ::AbstractMatrix, level::Symbol)
    sigma_out = try
        extract_Sigma(fit; level = level, part = :total)
    catch e
        e isa MethodError && throw(ArgumentError(
            "Cannot standardize loadings because extract_Sigma is unavailable for " *
            "$(typeof(fit)) at level :$(level)."))
        rethrow()
    end
    Σ = sigma_out.Sigma
    d = diag(Σ)
    length(d) == size(Λ, 1) || throw(ArgumentError(
        "extract_Sigma dimension ($(length(d))) does not match loading rows ($(size(Λ, 1)))."))
    if any(v -> !(v isa Real) || isnan(v), d)
        throw(ArgumentError(
            "Cannot standardize loadings because the total variance is unavailable (NaN) " *
            "for at least one trait."))
    end
    if any(v -> !isfinite(v) || v <= 0, d)
        throw(ArgumentError(
            "Cannot standardize loadings because at least one trait has non-positive total variance."))
    end
    denom = sqrt.(Float64.(d))
    return Λ ./ denom
end

# Port of R's `.lambda_unestimable_rows(M)` (`R/lambda-constraint.R`): rows
# `i <= min(p, K - 1)` where every entry on or below the diagonal is pinned at 0
# and at least one entry in the strict upper triangle is free (`NaN`). Because
# the lower-triangular packing holds entries above the diagonal at 0, those rows
# would silently receive no estimated shared loading (#1585).
function _lambda_unestimable_rows(M::AbstractMatrix{<:Real})
    p, K = size(M)
    rows = Int[]
    K <= 1 && return rows
    for i in 1:min(p, K - 1)
        lower = view(M, i, 1:i)
        upper = view(M, i, (i + 1):K)
        if any(isnan, upper) && !any(isnan, lower) && all(==(0.0), lower)
            push!(rows, i)
        end
    end
    return rows
end

function _lambda_row_labels(rows::AbstractVector{<:Integer},
                            trait_names::Union{Nothing, AbstractVector{<:AbstractString}})
    if trait_names === nothing
        return String[string(r) for r in rows]
    end
    return String[isempty(trait_names[r]) ? string(r) : String(trait_names[r]) for r in rows]
end

function _slc_perms(v::Vector{Int})
    length(v) <= 1 && return [copy(v)]
    out = Vector{Vector{Int}}()
    for k in eachindex(v)
        rest = Int[v[j] for j in eachindex(v) if j != k]
        for r in _slc_perms(rest)
            push!(out, vcat(v[k], r))
        end
    end
    return out
end

# Port of R's `.lambda_engine_frame_order(M)` (`R/lambda-constraint.R`): column
# permutation of `M` that minimizes (1) free (`NaN`) entries in the strict upper
# triangle and (2) diagonal entries pinned to 0. Ties keep the earlier order
# (starting with `1:K`). Returns `1:K` unchanged for `K < 2` or `K > 7`.
function _lambda_engine_frame_order(M::AbstractMatrix{<:Real})
    p, K = size(M)
    ident = collect(1:K)
    (K < 2 || K > 7) && return ident
    n_diag = min(p, K)
    function score(perm::Vector{Int})
        s1 = 0
        for j in 2:K, i in 1:min(p, j - 1)
            isnan(M[i, perm[j]]) && (s1 += 1)
        end
        s2 = 0
        for i in 1:n_diag
            v = M[i, perm[i]]
            (!isnan(v) && v == 0.0) && (s2 += 1)
        end
        return (s1, s2)
    end
    best = ident
    best_score = score(ident)
    for perm in _slc_perms(ident)
        s = score(perm)
        if s[1] < best_score[1] || (s[1] == best_score[1] && s[2] < best_score[2])
            best = perm
            best_score = s
        end
    end
    return best
end

function _slc_usage_hint(lvl::Symbol, K::Int)
    if lvl === :unit
        return "fit_gaussian_gllvm(Y; K = $(K), lambda_constraint = result.constraint)"
    else
        return "lambda_constraint = result.constraint  # level = :unit_obs"
    end
end

function _slc_unported_error(convention::Symbol)
    if convention === :wald_retention
        throw(ArgumentError(
            "convention = :wald_retention is not yet ported in GLLVModels.jl: " *
            "joint-delta standardised-loading SEs require an observed-information " *
            "parameter covariance (not stored on fit objects) and a matching tier " *
            "total-variance Jacobian. Use :varimax_threshold or :lower_triangular instead."))
    elseif convention === :profile_retention
        throw(ArgumentError(
            "convention = :profile_retention is not yet ported in GLLVModels.jl: " *
            "it requires one constrained refit per testable loading entry using the " *
            "training response matrix. Use :varimax_threshold or :lower_triangular instead."))
    end
end

# Build constraint matrix and metadata for fit-free conventions
# (`:lower_triangular`, `:pin_top_one`, `:none`).
function _slc_build_structural(p::Int, K::Int, convention::Symbol, lvl::Symbol,
                               trait_names::Union{Nothing, Vector{String}})
    M = fill(NaN, p, K)
    n_pins = 0
    note = ""
    if convention === :lower_triangular
        if K == 1
            note = "K = 1: no rotational ambiguity exists for a single factor, so " *
                   "no entries are pinned. Returned matrix is all NaN."
        else
            for i in 1:p, j in 1:K
                if j > i
                    M[i, j] = 0.0
                end
            end
            n_pins = K * (K - 1) ÷ 2
            note = "Pinned the K(K-1)/2 = $(n_pins) upper-triangular entries of Lambda " *
                   "to 0 (lower-triangular convention). Removes the rotational ambiguity completely."
        end
    elseif convention === :pin_top_one
        M[1, 1] = 1.0
        n_pins = 1
        note = "Pinned M[1, 1] = 1 (single-anchor convention). The latent axes " *
               "already have unit variance, so this +1 is an extra restriction, not " *
               "a scale choice, and can bias the other loadings. It does NOT remove " *
               "the rotational ambiguity; consider rotation after fitting (e.g. " *
               "varimax) for interpretation."
    elseif convention === :none
        note = "No pins. Returned matrix is all NaN. Use this if you intend to " *
               "rotate the fitted Lambda after fitting (e.g. varimax)."
    else
        throw(ArgumentError("Internal error: unexpected structural convention :$convention"))
    end

    return (
        constraint = M,
        convention = convention,
        d = K,
        n_pins = n_pins,
        note = note,
        usage_hint = _slc_usage_hint(lvl, K),
        unestimable_rows = Int[],
        suggested_axis_order = collect(1:K),
        trait_names = trait_names,
    )
end

function _lambda_constraint_decision_basis(method::Symbol)
    method === :lower_triangular  && return "rotation convention"
    method === :pin_top_one       && return "single anchor"
    method === :none              && return "no pins"
    method === :varimax_threshold && return "standardized varimax point threshold"
    method === :wald_retention    && return "standardized joint-delta Fisher-z retention"
    method === :profile_retention && return "profile LRT retention"
    throw(ArgumentError("Unsupported convention :$method"))
end

function _lambda_constraint_decision_cost(method::Symbol)
    method === :lower_triangular  && return "no refit"
    method === :pin_top_one       && return "no refit"
    method === :none              && return "no refit"
    method === :varimax_threshold && return "no refit"
    method === :wald_retention    && return "no refit; needs PD Hessian"
    method === :profile_retention && return "one refit per testable loading"
    throw(ArgumentError("Unsupported convention :$method"))
end

function _recommend_lambda_constraint_method(methods::AbstractVector{Symbol})
    best_m = methods[1]
    best_r = getproperty(_SLC_EVIDENCE_RANK, best_m)
    for m in methods
        r = getproperty(_SLC_EVIDENCE_RANK, m)
        if r > best_r
            best_m = m
            best_r = r
        end
    end
    return best_m
end

function _slc_normalize_methods(methods)
    raw = if methods isa Symbol
        Symbol[methods]
    elseif methods isa Tuple || methods isa AbstractVector
        isempty(methods) && throw(ArgumentError(
            "methods must be a non-empty collection of convention Symbols."))
        all(m -> m isa Symbol, methods) || throw(ArgumentError(
            "methods must contain Symbol convention names; got $(repr(methods))."))
        Symbol[m for m in methods]
    else
        throw(ArgumentError(
            "methods must be a non-empty collection of convention Symbols; got $(repr(methods))."))
    end
    bad = Symbol[m for m in raw if !(m in _SLC_CONVENTIONS)]
    isempty(bad) || throw(ArgumentError(
        "methods contains unsupported convention value(s): $(join(repr.(bad), ", ")). " *
        "Choose from $(_SLC_CONVENTIONS)."))
    return unique(raw)
end

"""
    suggest_lambda_constraint(fit; level = :unit, convention = :lower_triangular,
                              threshold = 0.30, retention_prob = 0.90) -> NamedTuple
    suggest_lambda_constraint(n_traits::Integer, K::Integer;
                              convention = :lower_triangular, level = :unit,
                              trait_names = nothing, threshold = 0.30,
                              retention_prob = 0.90) -> NamedTuple

Suggest a `p × K` loading-constraint matrix `M` (`NaN` = free, numeric = pinned,
matching `fit_gaussian_gllvm(Y; K, lambda_constraint = M)`) to fix rotational
ambiguity in reduced-rank loadings `Λ`, mirroring
`gllvmTMB::suggest_lambda_constraint()`.

The one-argument method accepts a fitted model (e.g. [`GllvmFit`](@ref) or
[`TwoLevelFit`](@ref)); the `(n_traits, K)` method builds a fit-free constraint
matrix directly without fitting a model.

# Arguments
- `level`: loading tier to constrain — `:unit` (default; legacy alias `:B`) or
  `:unit_obs` (legacy alias `:W`).
- `convention`:
  - `:lower_triangular` (default): pins every strict upper-triangular entry
    `M[i, j] = 0.0` for `j > i` (`K(K - 1) ÷ 2` pins; all `NaN` when `K == 1`).
  - `:pin_top_one`: pins `M[1, 1] = 1.0` and leaves all other entries `NaN`.
    Note that latent axes already have unit variance, so this adds an extra
    restriction and does not remove rotational ambiguity.
  - `:none`: all-`NaN` matrix (no pins).
  - `:varimax_threshold`: requires a fitted model. Rotates `Λ` by Kaiser-normalised
    varimax (with axes ordered by decreasing loading sum-of-squares and signs
    anchored as in [`rotate_loadings`](@ref)), standardises each row `t` by
    `sqrt(diag(extract_Sigma(fit; level, part = :total).Sigma)[t])`, and pins
    entries with `abs(rho) < threshold` to `0.0` (returns all `NaN` when
    `K == 1`).
  - `:wald_retention`: not yet ported (throws `ArgumentError`); requires an
    observed-information covariance not stored on fit objects and a matching
    tier total-variance Jacobian.
  - `:profile_retention`: not yet ported (throws `ArgumentError`); requires one
    constrained refit per testable loading entry using the training data.
- `threshold`: finite real number in `[0, 1)` (default `0.30`, Comrey–Lee
  salience threshold on standardised loadings).
- `retention_prob`: finite real number in `(0, 1)` (default `0.90`, reserved for
  uncertainty-aware retention conventions).
- `trait_names`: optional `AbstractVector` of length `n_traits` on the
  `(n_traits, K)` method, stored in the returned `NamedTuple`.

# Returns
A `NamedTuple` with fields:
- `constraint::Matrix{Float64}`: `p × K` matrix (`NaN` = free, `0.0` or `1.0` = pinned).
- `convention::Symbol`: chosen convention.
- `d::Int`: number of latent factors `K`.
- `n_pins::Int`: number of pinned (non-`NaN`) entries.
- `note::String`: short explanation of what was pinned and why.
- `usage_hint::String`: example Julia snippet passing `lambda_constraint = result.constraint`.
- `unestimable_rows::Vector{Int}`: for `:varimax_threshold` with `K > 1`, trait
  indices `i <= min(p, K - 1)` whose entries on or below the diagonal are all
  pinned to `0.0` while a free (`NaN`) entry sits in the strict upper triangle
  (held at `0` by lower-triangular packing). When non-empty, a warning is also
  emitted mirroring `gllvmTMB` (#1585).
- `suggested_axis_order::Vector{Int}`: column permutation of `constraint` that
  best fits the lower-triangular engine frame (identity `1:K` when not
  applicable).
- `trait_names::Union{Nothing, Vector{String}}`: trait labels when supplied,
  else `nothing`.

See also [`suggest_lambda_constraints`](@ref), [`fit_gaussian_gllvm`](@ref),
[`extract_Sigma`](@ref), and [`rotate_loadings`](@ref).
"""
function suggest_lambda_constraint(n_traits::Integer, K::Integer;
                                   convention = :lower_triangular,
                                   level = :unit,
                                   trait_names = nothing,
                                   threshold = 0.30,
                                   retention_prob = 0.90)
    lvl = _slc_canonical_level(level)
    conv = _slc_validate_convention(convention)
    p, d = _slc_validate_dims(n_traits, K)
    tnames = _slc_validate_trait_names(trait_names, p)
    _slc_validate_threshold(threshold)
    _slc_validate_retention_prob(retention_prob)

    if conv in _SLC_FIT_REQUIRED_CONVENTIONS
        throw(ArgumentError(
            "convention = :$(conv) requires a fitted model; cannot be supplied as (n_traits, K)."))
    end
    return _slc_build_structural(p, d, conv, lvl, tnames)
end

function suggest_lambda_constraint(fit;
                                   level = :unit,
                                   convention = :lower_triangular,
                                   threshold = 0.30,
                                   retention_prob = 0.90)
    lvl = _slc_canonical_level(level)
    conv = _slc_validate_convention(convention)
    thr = _slc_validate_threshold(threshold)
    _slc_validate_retention_prob(retention_prob)

    Λ = _slc_extract_loadings(fit, lvl)
    p, d = _slc_validate_dims(size(Λ, 1), size(Λ, 2))

    if conv in _SLC_UNPORTED_CONVENTIONS
        _slc_unported_error(conv)
    end

    if conv !== :varimax_threshold
        return _slc_build_structural(p, d, conv, lvl, nothing)
    end

    # `:varimax_threshold`
    M = fill(NaN, p, d)
    if d == 1
        note = "K = 1: no rotational ambiguity exists for a single factor, so " *
               "varimax_threshold returns an all-NaN matrix."
        return (
            constraint = M,
            convention = conv,
            d = d,
            n_pins = 0,
            note = note,
            usage_hint = _slc_usage_hint(lvl, d),
            unestimable_rows = Int[],
            suggested_axis_order = [1],
            trait_names = nothing,
        )
    end

    L_rot = _varimax_rotated_loadings(Λ)
    rho_rot = _standardize_loadings_by_total_variance(fit, L_rot, lvl)
    for i in 1:p, j in 1:d
        if abs(rho_rot[i, j]) < thr
            M[i, j] = 0.0
        end
    end
    n_pins = count(!isnan, M)
    note = "varimax_threshold: rotated Lambda to varimax, standardised each row " *
           "by sqrt(Sigma_total[t,t]), and pinned $(n_pins) entries with |rho| < " *
           "$(Printf.@sprintf("%.2f", thr)). Hard cutoff; no uncertainty."

    lost = _lambda_unestimable_rows(M)
    ord = _lambda_engine_frame_order(M)
    if !isempty(lost)
        lost_lab = _lambda_row_labels(lost, nothing)
        fixed = ord != collect(1:d) && isempty(_lambda_unestimable_rows(M[:, ord]))
        advice = if fixed
            "Pass constraint[:, $(ord)] instead: the order of rotated axes carries " *
            "no meaning, and this order keeps every loading estimable."
        else
            "Reorder the traits so trait(s) $(join(lost_lab, ", ")) are not among the " *
            "first rows, or use convention = :lower_triangular."
        end
        @warn "The suggested constraint leaves trait(s) $(join(lost_lab, ", ")) with " *
              "no estimated loading in fit_gaussian_gllvm: every entry on or below the " *
              "diagonal is pinned at 0, and the free entries sit above the diagonal where " *
              "lower-triangular packing holds loadings at 0. " * advice
    end

    return (
        constraint = M,
        convention = conv,
        d = d,
        n_pins = n_pins,
        note = note,
        usage_hint = _slc_usage_hint(lvl, d),
        unestimable_rows = lost,
        suggested_axis_order = ord,
        trait_names = nothing,
    )
end

"""
    suggest_lambda_constraints(fit; level = :unit,
                               methods = (:varimax_threshold, :wald_retention),
                               threshold = 0.30, retention_prob = 0.90) -> NamedTuple
    suggest_lambda_constraints(n_traits::Integer, K::Integer; level = :unit,
                               methods = (:none, :pin_top_one, :lower_triangular),
                               trait_names = nothing, threshold = 0.30,
                               retention_prob = 0.90) -> NamedTuple

Compare several loading-constraint conventions from
[`suggest_lambda_constraint`](@ref) and return a compact comparison table,
mirroring `gllvmTMB::suggest_lambda_constraints()`.

Methods not yet ported in `GLLVModels.jl` (`:wald_retention`,
`:profile_retention`) are skipped when at least one ported method is also
requested (and recorded in `skipped_methods`), so the default call
`suggest_lambda_constraints(fit)` runs `:varimax_threshold` and skips
`:wald_retention`. If every requested method is unported, or if any entry of
`methods` is not a recognised convention name, an `ArgumentError` is thrown.
On the `(n_traits, K)` method, requesting a fit-dependent convention (such as
`:varimax_threshold`) throws an `ArgumentError`.

# Returns
A `NamedTuple` with fields:
- `summary::Vector{NamedTuple}`: one row per executed method with fields
  `method`, `decision_basis`, `cost`, `n_entries`, `n_pins`, `n_free`, `note`.
- `suggestions::NamedTuple`: full [`suggest_lambda_constraint`](@ref) result
  per executed method, keyed by method `Symbol`.
- `recommended_method::Symbol`: highest-evidence executed method (`none` <
  `pin_top_one` < `lower_triangular` < `varimax_threshold` < `wald_retention` <
  `profile_retention`).
- `recommended::NamedTuple`: full suggestion object for `recommended_method`.
- `skipped_methods::Vector{Symbol}`: requested methods skipped because they are
  not yet ported.

See also [`suggest_lambda_constraint`](@ref).
"""
function suggest_lambda_constraints(fit;
                                    level = :unit,
                                    methods = (:varimax_threshold, :wald_retention),
                                    threshold = 0.30,
                                    retention_prob = 0.90)
    method_list = _slc_normalize_methods(methods)
    _slc_canonical_level(level)
    _slc_validate_threshold(threshold)
    _slc_validate_retention_prob(retention_prob)

    run_methods = Symbol[m for m in method_list if m in _SLC_PORTED_CONVENTIONS]
    skipped_methods = Symbol[m for m in method_list if m in _SLC_UNPORTED_CONVENTIONS]
    isempty(run_methods) && throw(ArgumentError(
        "None of the requested methods ($(join(repr.(method_list), ", "))) are ported " *
        "in GLLVModels.jl yet. Ported conventions are $(_SLC_PORTED_CONVENTIONS)."))

    sug_list = [
        suggest_lambda_constraint(
            fit;
            level = level,
            convention = m,
            threshold = threshold,
            retention_prob = retention_prob,
        ) for m in run_methods
    ]
    return _slc_pack_comparison(run_methods, sug_list, skipped_methods)
end

function suggest_lambda_constraints(n_traits::Integer, K::Integer;
                                    level = :unit,
                                    methods = (:none, :pin_top_one, :lower_triangular),
                                    trait_names = nothing,
                                    threshold = 0.30,
                                    retention_prob = 0.90)
    method_list = _slc_normalize_methods(methods)
    _slc_canonical_level(level)
    p, _ = _slc_validate_dims(n_traits, K)
    _slc_validate_trait_names(trait_names, p)
    _slc_validate_threshold(threshold)
    _slc_validate_retention_prob(retention_prob)

    for m in method_list
        if m in _SLC_FIT_REQUIRED_CONVENTIONS
            throw(ArgumentError(
                "convention = :$(m) requires a fitted model; cannot be supplied as (n_traits, K)."))
        end
    end

    sug_list = [
        suggest_lambda_constraint(
            n_traits,
            K;
            convention = m,
            level = level,
            trait_names = trait_names,
            threshold = threshold,
            retention_prob = retention_prob,
        ) for m in method_list
    ]
    return _slc_pack_comparison(method_list, sug_list, Symbol[])
end

function _slc_pack_comparison(run_methods::Vector{Symbol}, sug_list::Vector,
                              skipped_methods::Vector{Symbol})
    suggestions = NamedTuple{Tuple(run_methods)}(Tuple(sug_list))
    summary = Vector{NamedTuple}(undef, length(run_methods))
    for (idx, m) in enumerate(run_methods)
        sug = sug_list[idx]
        n_entries = length(sug.constraint)
        n_pins = count(!isnan, sug.constraint)
        summary[idx] = (
            method = m,
            decision_basis = _lambda_constraint_decision_basis(m),
            cost = _lambda_constraint_decision_cost(m),
            n_entries = n_entries,
            n_pins = n_pins,
            n_free = n_entries - n_pins,
            note = sug.note,
        )
    end
    rec_method = _recommend_lambda_constraint_method(run_methods)
    rec = getproperty(suggestions, rec_method)
    return (
        summary = summary,
        suggestions = suggestions,
        recommended_method = rec_method,
        recommended = rec,
        skipped_methods = skipped_methods,
    )
end
