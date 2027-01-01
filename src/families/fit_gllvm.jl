# Unified GLLVM fit entry point — dispatches on the response family.

# Offset normaliser: the one place that decides what shape an `offset` may have, for
# `fit_gllvm`, the `gllvm` formula front end AND every named fitter that takes an `offset`
# keyword (each calls it first thing, so a direct `fit_zip_gllvm(Y; offset = ...)` gets the
# same rules as `fit_gllvm(Y; family = ZIPoisson(), offset = ...)`).
# The rule is Julia's own broadcast rule, so nothing here is ambiguous: a real scalar becomes
# the p×n matrix `fill(c, p, n)` (R's gllvmTMB broadcasts `offset(log(2))` to every row); a
# matrix whose sides are each the full size or 1 (p×n, 1×n = one offset per unit, p×1 = one
# per trait) is stretched to p×n; a length-p vector is a column (one offset per trait);
# `nothing` and a clean p×n matrix pass through untouched (same object). Anything else is
# refused with an ArgumentError. A p×n matrix is always read as traits × units, so when p == n
# an n×p (units × traits) matrix is read transposed; that orientation is the documented one.
#
# Two inputs are ambiguous rather than merely wrong, and are refused too. (1) A bare vector
# when p == n: it could be one offset per trait or one per unit, and reading it per trait
# makes the intercepts absorb it completely, so a per-unit effort vector would silently do
# nothing. The caller says which with `reshape(o, 1, n)` or `reshape(o, p, 1)`. (2) A
# non-finite value (NaN, Inf, missing) at an OBSERVED cell: the two-part and zero-inflated
# routes turn it into a `-Inf`, unconverged fit. Non-finite values at cells that are not
# observed (`mask[t, s] == false`, or `missing` in `Y`) are allowed: the engines never read
# them (see also `aghq_gaussian_fit.jl`, which keeps them deliberately). `missing` there is
# read as NaN (the returned matrix is then a plain `Float64` matrix), so it behaves exactly
# like NaN on every route that honours `mask`.
#
# The fitters below do not check the shape themselves, and their objectives run inside
# `try ... catch` that turns any exception into a sentinel value, so a scalar offset used to
# come back as a loglik = -Inf, unconverged fit (the Gaussian route threw a
# DimensionMismatch), and a p×1 offset as -Inf or, on some routes, a finite fit of the wrong
# model. The two-part warm start read `offset[t, j]` unchecked, so a wrong shape reached
# memory it did not own. A 1×n matrix already worked on the count and continuous Laplace
# routes (the family code adds the offset by broadcast), and a length-p vector on most of
# them; the expansion below gives bit-identical fits there and also makes the Gaussian and
# AGHQ routes accept them. See the CHANGELOG for the routes where the old length-p and p×1
# results were wrong. `caller` names the function in the error message; `maskable = false`
# marks the routes that take neither `mask` nor `missing` responses (Lognormal, the two-part
# and the zero-inflated families), where every cell is observed, so the message does not
# suggest marking a cell unobserved.
function _normalize_offset(offset, p::Integer, n::Integer; Y = nothing, mask = nothing,
                           caller::AbstractString = "fit_gllvm", maskable::Bool = true)
    offset === nothing && return nothing
    if offset isa Real
        isfinite(offset) || throw(ArgumentError(
            "$caller: a scalar offset must be finite; got $offset"))
        return fill(Float64(offset), p, n)
    end
    O = nothing
    if offset isa AbstractMatrix
        r, c = size(offset)
        if (r == p || r == 1) && (c == n || c == 1)
            O = (r == p && c == n) ? offset : repeat(offset, r == p ? 1 : p, c == n ? 1 : n)
        end
    elseif offset isa AbstractVector
        if p == n && length(offset) == p
            throw(ArgumentError(
                "$caller: a bare length-$(p) offset vector is ambiguous when the number " *
                "of traits equals the number of units (p = n = $(p)): it could be one " *
                "offset per trait or one per unit. Pass reshape(o, 1, $(n)) for one offset " *
                "per unit, or reshape(o, $(p), 1) for one offset per trait."))
        elseif length(offset) == p
            O = repeat(offset, 1, n)
        end
    end
    O === nothing && throw(ArgumentError(
        "$caller: offset must be a real scalar (the same offset for every cell), " *
        "a $(p)×$(n) matrix (traits × units, the layout of Y; a $(p)×1 or 1×$(n) matrix is " *
        "stretched along its length-1 side), or a length-$(p) vector (one offset per trait); " *
        "got $(_describe_offset(offset)). For one offset per unit, pass reshape(o, 1, $(n))."))
    _check_offset_observed(O, Y, mask, caller, maskable)
    # `missing` is allowed only at unobserved cells (checked above); the engines never read
    # such a cell, but a `Union{Missing, Float64}` matrix would make the arithmetic around it
    # throw, so read it as NaN, which every mask-aware route already accepts there.
    eltype(O) <: Real || (O = map(o -> o isa Real ? float(o) : NaN, O))
    # The engines work in Float64. An offset of another real type is converted once, here:
    # left as it was, a BigFloat offset reached a LAPACK eigen-decomposition on the Lognormal
    # and zero-inflated routes (a raw MethodError). A Float64 offset is returned as given.
    eltype(O) === Float64 || (O = Matrix{Float64}(O))
    return O
end

# The training offset a Laplace fit keeps (a p×n Float64 copy), so `predict` and `getLV`
# can add it by default; `nothing` when the fit had no offset.
_stored_offset(::Nothing) = nothing
_stored_offset(O::AbstractMatrix) = Matrix{Float64}(O)

# What an offset looked like, for the error message ("a length-40 vector", "a 40×4 matrix").
function _describe_offset(offset)
    offset isa AbstractVector && return "a length-$(length(offset)) vector"
    offset isa AbstractMatrix && return "a $(size(offset, 1))×$(size(offset, 2)) matrix"
    offset isa AbstractArray && return "a $(join(size(offset), '×')) array"
    return "a value of type $(typeof(offset))"
end

# Refuse a non-finite offset at an observed cell. A cell is not observed when `mask` (a p×n
# Bool matrix) is false there or `Y` holds `missing` there.
function _check_offset_observed(O::AbstractMatrix, Y, mask, caller::AbstractString = "fit_gllvm",
                                maskable::Bool = true)
    use_mask = maskable && mask isa AbstractMatrix && size(mask) == size(O)
    use_Y = maskable && Y isa AbstractMatrix && size(Y) == size(O)
    @inbounds for s in axes(O, 2), t in axes(O, 1)
        o = O[t, s]
        (o isa Real && isfinite(o)) && continue
        use_mask && !mask[t, s] && continue
        use_Y && ismissing(Y[t, s]) && continue
        throw(ArgumentError(maskable ?
            "$caller: offset must be finite at every observed cell; got $(repr(o)) at " *
            "trait $t, unit $s. Give that cell a finite offset, or mark it unobserved " *
            "(mask = false, or missing in Y)." :
            "$caller: offset must be finite at every cell; got $(repr(o)) at trait $t, " *
            "unit $s. This route does not support mask and takes no missing responses, so " *
            "every cell is used: give that cell a finite offset."))
    end
    return nothing
end

# Families whose fitter has no `offset` keyword. A silent drop would be wrong and the raw
# MethodError says only "unsupported keyword argument", so `fit_gllvm` (and `gllvm`, which
# shares these rules) refuse an offset here first, naming the family. If a fitter below
# gains offset support, remove it from this list: test/test_offset.jl fits every route
# that is not listed and refuses every route that is. The gllvmTMB-twin zero-inflated
# markers (`ZiPoisson`, `ZiNbinom2`, `ZiBinomial`) are defined in zi_twin.jl, which is
# included after this file, so they join the list through a method there.
const _OFFSET_UNSUPPORTED_FAMILIES = Union{Multinomial, StudentTFamily, COMPoisson,
                                           BetaBinom, BetaHurdle, OrderedBeta,
                                           Ordinal, OrdinalLogit}
_offset_unsupported(family) = family isa _OFFSET_UNSUPPORTED_FAMILIES

# Families whose fitter takes neither `mask` nor `missing` responses, so every cell is
# observed and a non-finite offset anywhere is an error (no "unobserved cell" exemption).
const _OFFSET_MASKLESS_FAMILIES = Union{Lognormal, DeltaLogNormal, DeltaGamma, HurdlePoisson,
                                        HurdleNB, ZIPoisson, ZINegBin, ZIB}
_offset_maskless(family) = family isa _OFFSET_MASKLESS_FAMILIES

_refuse_offset(caller::AbstractString, what::AbstractString) = throw(ArgumentError(
    "$caller: offset is not supported for $what; remove the offset keyword. " *
    "Offsets are accepted by the Normal, count, positive-continuous, two-part and " *
    "zero-inflated (ZIPoisson, ZINegBin, ZIB) routes listed in ?fit_gllvm."))

# Which calls fit site covariates for a family whose plain `fit_gllvm` route takes no `X`. Only
# routes that exist for that family are named; the last method covers the families that have
# none. If a family gains a covariate fitter, add it here: test/auto/test_cursor_1127fx_1570.jl
# checks this list against the fitters.
_site_covariate_advice(::Union{Poisson,Binomial,NegativeBinomial,Beta,Gamma,Exponential}) =
    "use fit_gllvm_cov or gllvm(@formula(...)) for slopes shared by all traits, or " *
    "fit_gllvm_speciescov for a slope per trait"
_site_covariate_advice(::NB1) = "use fit_gllvm_cov or gllvm(@formula(...))"
_site_covariate_advice(::BetaBinom) =
    "use fit_beta_binomial_gllvm_grouped_cov or gllvm(@formula(...)), with the trial counts N"
_site_covariate_advice(::Union{Ordinal,OrdinalLogit}) =
    "use fit_ordinal_gllvm_pertrait_cov or gllvm(@formula(...))"
_site_covariate_advice(::ZIPoisson) = "use fit_zip_gllvm_cov or gllvm(@formula(...))"
_site_covariate_advice(::ZINegBin) = "use fit_zinb_gllvm_cov or gllvm(@formula(...))"
_site_covariate_advice(::ZIB) = "use fit_zib_gllvm_cov"
_site_covariate_advice(family) =
    "the covariate fitters do not take this family yet, so leave X out"

# Refuse a site design `X` on a plain route. Called only once the prior-table, phylogenetic,
# grouping, Multinomial, `pervar` and row-effect routes have been taken, so `X` is refused only
# where it would reach a fitter without an `X` keyword and end in an internal `MethodError`
# (#1570). The `Normal` and `Lognormal` fitters handle `X` themselves.
function _refuse_site_covariates(caller::AbstractString, family, X)
    (X === nothing || family isa Union{Normal,Lognormal}) && return nothing
    throw(ArgumentError(
        "$caller: site covariates (X) are not supported on the default " *
        "$(nameof(typeof(family))) route; " * _site_covariate_advice(family)))
end

# Fitters that take neither `mask` nor `missing` responses: every cell enters the likelihood.
# A mask, or a `missing` cell in `Y`, is refused here, before any work, with the same
# `ArgumentError` on every such route; without this the call ended in a raw `MethodError`
# that named an internal signature (#1217). Mask SUPPORT on these routes is a separate
# question and is not added here.
function _refuse_mask_route(caller::AbstractString, mask, Y = nothing)
    mask === nothing || throw(ArgumentError(
        "$caller: mask is not supported on this route (the fitter takes no mask and no missing " *
        "responses, so every cell enters the likelihood); drop the mask, or use a route that " *
        "accepts one (see ?fit_gllvm)"))
    Y === nothing && return nothing
    k = findfirst(ismissing, Y)
    k === nothing || throw(ArgumentError(
        "$caller: missing responses are not supported on this route (the fitter takes no mask " *
        "and no missing responses, so every cell enters the likelihood); Y is missing at " *
        "trait $(k[1]), unit $(k[2]). Remove the unobserved cells, or use a route that " *
        "accepts a mask (see ?fit_gllvm)"))
    return nothing
end

# The same refusal for a `Y` typed `Union{Missing, Real}` (these fitters are typed
# `AbstractMatrix{<:Real}`, so such a `Y` found no method at all). A matrix of that type with
# no missing cell is passed on as a plain real matrix.
for _f in (:fit_row_random_gllvm, :fit_rrr_gllvm, :fit_constrained_gllvm, :fit_quadratic_gllvm,
           :fit_studentt_gllvm, :fit_beta_hurdle_gllvm, :fit_delta_lognormal_gllvm,
           :fit_hurdle_poisson_gllvm, :fit_hurdle_nb_gllvm, :fit_delta_gamma_gllvm,
           :fit_zip_gllvm, :fit_zip_gllvm_cov, :fit_zinb_gllvm, :fit_zinb_gllvm_cov,
           :fit_zib_gllvm, :fit_zib_gllvm_cov, :fit_grouped_nongaussian,
           :fit_lognormal_gllvm)
    @eval function $_f(Y::AbstractMatrix{<:Union{Missing, Real}}; kwargs...)
        _refuse_mask_route($(string(_f)), nothing, Y)
        return $_f(convert(Matrix{nonmissingtype(eltype(Y))}, Y); kwargs...)
    end
end
# The second argument is typed `PrecisionPhy`: untyped, a plain real matrix with any other second
# argument would find only this method and recurse into itself until the stack overflows.
for _f in (:fit_precision_multivariate, :fit_joint_phylo_grouped_gaussian)
    @eval function $_f(Y::AbstractMatrix{<:Union{Missing, Real}}, phy::PrecisionPhy;
            reml::Bool = false, kwargs...)
        if reml                                                           # REML takes missing cells
            _phylo_reml_keywords($(string(_f)), kwargs)
            return _fit_phylo_reml($(string(_f)), Y, phy; kwargs...)
        end
        _refuse_mask_route($(string(_f)), nothing, Y)
        Yc = convert(Matrix{nonmissingtype(eltype(Y))}, Y)
        _refuse_na_response($(string(_f)), Yc; nan = true)
        return $_f(Yc, phy; kwargs...)
    end
end

# `fit_precision_multivariate` takes no `mask` keyword. Its source file is byte-pinned by frozen
# receipts (`test_destination_b_phylo_uncertainty.jl`), so the refusal for a mask, and the one that
# names the first NaN or Inf cell (#1147), is a method here and the fitter's own file is untouched.
# `PrecisionPhy{<:Real}` makes this method more specific than the fitter's own for every real matrix
# type (transposed, view and sparse included). The builders return `PrecisionPhy{Float64}`; one
# filled by hand with another real type is converted by the fitter and has to come here too.
# `reml = true` is taken here as well, and goes to `_fit_phylo_reml`.
"""
    fit_precision_multivariate(Y, phy::PrecisionPhy; reml = true, algorithm = :ai_reml, ...)
        -> GaussianREMLTermsFit

`reml = true` (experimental) fits the model of `fit_precision_multivariate` by restricted maximum
likelihood and returns a [`GaussianREMLTermsFit`](@ref) (`model = :phylo`). `rank`, `mode`,
`residual_mode`, `species_id`, `X` and `coefficient_names` mean what they do for maximum
likelihood. `algorithm` is `:ai_reml` or `:lbfgs`, and `iterations` limits each search; leave
`start` and `g_tol` out. Missing cells, marked by `missing` or `mask`, are allowed.
"""
function fit_precision_multivariate(Y::AbstractMatrix{<:Real}, phy::PrecisionPhy{<:Real};
                                    mask = nothing, reml::Bool = false, algorithm = nothing,
                                    kwargs...)
    if reml
        _phylo_reml_keywords("fit_precision_multivariate", kwargs)
        return _fit_phylo_reml("fit_precision_multivariate", Y, phy; mask, algorithm, kwargs...)
    end
    _reml_controls("fit_precision_multivariate", false, algorithm)
    _refuse_mask_route("fit_precision_multivariate", mask)
    _refuse_na_response("fit_precision_multivariate", Y; nan = true)
    return invoke(fit_precision_multivariate, Tuple{AbstractMatrix{<:Real}, PrecisionPhy},
                  Y, phy; kwargs...)
end

# Drop `offset = nothing` (no offset; some routes would otherwise reject the keyword), and
# normalise any other offset once. Shared by `fit_gllvm` and the `gllvm` formula front end,
# which calls some fitters directly.
function _normalize_offset_kwargs(kwargs, Y::AbstractMatrix; caller::AbstractString = "fit_gllvm",
                                  maskable::Bool = true)
    haskey(kwargs, :offset) || return kwargs
    nt = NamedTuple(kwargs)
    nt.offset === nothing && return Base.structdiff(nt, NamedTuple{(:offset,)})
    return merge(nt, (offset = _normalize_offset(nt.offset, size(Y, 1), size(Y, 2);
                                                 Y = Y, mask = get(nt, :mask, nothing),
                                                 caller = caller, maskable = maskable),))
end

# Entry check for the named fitters that take their options as `kwargs...` (the AGHQ-aware
# `fit_poisson_gllvm`, `fit_binomial_gllvm` and the grouped / Delta-Gamma AGHQ routes). No
# offset, or `offset = nothing`: the very same `kwargs` come back untouched, so those fits
# are bit-identical. Any other offset is normalised exactly as in `fit_gllvm`.
function _entry_offset_kwargs(kwargs, Y::AbstractMatrix, caller::AbstractString;
                              maskable::Bool = true)
    (haskey(kwargs, :offset) && kwargs[:offset] !== nothing) || return kwargs
    return _normalize_offset_kwargs(kwargs, Y; caller = caller, maskable = maskable)
end

# For a route that takes no offset: drop `offset = nothing`, refuse any other offset.
function _no_offset_kwargs(kwargs, caller::AbstractString, what::AbstractString)
    haskey(kwargs, :offset) || return kwargs
    kwargs[:offset] === nothing || _refuse_offset(caller, what)
    return Base.structdiff(NamedTuple(kwargs), NamedTuple{(:offset,)})
end

# ---------------------------------------------------------------------------
# Observation weights (gllvmTMB's `weights`; slice W4-1a). A weight multiplies the
# conditional log-density of its cell (src/families/laplace.jl), so 0 drops the cell
# and fractional values are allowed. Shapes mirror gllvmTMB's wide routes on Julia's
# traits × units layout: `nothing` (unweighted), a real scalar (every cell), a length-n
# vector (one weight per unit, every trait: R's `nrow(Y)` vector), or a p×n matrix (per
# cell; a 1×n or p×1 matrix stretches along its length-1 side). A bare vector of any
# other length is refused: one weight per trait is written `reshape(w, p, 1)`. Values
# must be real, finite and >= 0 at observed cells; an unobserved cell (`mask` false or
# `missing` in `Y`) contributes nothing whatever its weight, so any value there (NaN,
# `missing`) is accepted and stored as 0. Returns a fresh p×n Float64 matrix, or
# `nothing`.
function _normalize_weights(w, p::Integer, n::Integer; Y = nothing, mask = nothing,
                            caller::AbstractString = "fit_gllvm")
    w === nothing && return nothing
    # The loop below indexes `mask[t, s]` under `@inbounds`, and it runs before the
    # fitter's own mask-shape check. A mask of another shape was read out of bounds
    # (a raw BoundsError with bounds checking on, an unchecked read without it).
    mask === nothing || size(mask) == (p, n) || throw(DimensionMismatch(
        "$caller: mask is $(size(mask)); Y is $((Int(p), Int(n))). `mask` must have the " *
        "shape of Y (traits × units, true = observed)."))
    shape = if w isa Real
        :scalar
    elseif w isa AbstractVector
        length(w) == n || throw(ArgumentError(
            "$caller: a weights vector must have one entry per unit (length $(n)); got " *
            "length $(length(w)). For one weight per trait pass reshape(w, $(p), 1); for per-cell " *
            "weights pass a $(p)×$(n) matrix (traits × units)."))
        :unit
    elseif w isa AbstractMatrix
        r, c = size(w)
        ((r == p || r == 1) && (c == n || c == 1)) || throw(ArgumentError(
            "$caller: a weights matrix must be $(p)×$(n) (traits × units), 1×$(n) (one per unit) " *
            "or $(p)×1 (one per trait); got a $(r)×$(c) matrix" *
            ((r, c) == (n, p) ? ". A units × traits matrix (gllvmTMB_wide's orientation) is " *
                                "passed as permutedims(w)." : ".")))
        :matrix
    else
        throw(ArgumentError("$caller: weights must be nothing, a real scalar, a length-$(n) " *
                            "vector or a $(p)×$(n) matrix; got a value of type $(typeof(w))"))
    end
    W = Matrix{Float64}(undef, p, n)
    any_observed = any_positive = false
    @inbounds for s in 1:n, t in 1:p
        observed = (mask === nothing || mask[t, s]) && (Y === nothing || !ismissing(Y[t, s]))
        v = shape === :scalar ? w : shape === :unit ? w[s] :
            w[size(w, 1) == 1 ? 1 : t, size(w, 2) == 1 ? 1 : s]
        if !observed
            W[t, s] = 0.0
            continue
        end
        (v isa Real && isfinite(v) && v >= 0) || throw(ArgumentError(
            "$caller: weights must be finite and non-negative at every observed cell; got " *
            "$(repr(v)) at trait $t, unit $s"))
        W[t, s] = Float64(v)
        any_observed = true
        any_positive |= v > 0
    end
    # All-zero weights leave nothing to fit: the start values came back with loglik 0 and
    # `converged = true` (#1571). With no observed cell at all, the fitter's own message
    # (a trait has no observed cell) is the right one, so say nothing here.
    any_observed && !any_positive && throw(ArgumentError(
        "$caller: observation weights are zero at every observed cell; at least one " *
        "positive weight is required to fit."))
    return W
end

_refuse_weights(caller::AbstractString, what::AbstractString) = throw(ArgumentError(
    "$caller: weights are not supported for $what; remove the weights keyword. " *
    "Observation weights are available on the Poisson Laplace route " *
    "(fit_gllvm(Y; family = Poisson(), K, weights)) and in fit_gaussian_pervar_gllvm(Y; K, " *
    "fixed_residual_sd, weights) only."))

# The one route that takes weights is the default Poisson Laplace fit. Everything else is
# refused here, naming what blocks it, so no route silently ignores weights and none hits a
# raw MethodError. `nothing` = admitted.
function _weights_blocked_route(family; phylo = nothing, grouping = nothing,
        row_eff::Symbol = :none, disp_group = nothing, pervar::Bool = false,
        K = nothing, num_lv = nothing, kwargs = (;))
    phylo === nothing || return "explicit precision (phylo) fits"
    grouping === nothing || return "explicit grouping terms"
    family isa Binomial && return "family Binomial (gllvmTMB reads binomial weights as trial " *
        "counts; pass the trials as N instead)"
    family isa Poisson || return "family $(nameof(typeof(family)))"
    pervar && return "pervar = true"
    row_eff === :none || return "row_eff = :$row_eff"
    disp_group === nothing || return "disp_group"
    (K === nothing && num_lv === nothing) && return "an estimated K (K omitted); supply K"
    get(kwargs, :X_lv, nothing) === nothing || return "X_lv (predictor-informed latent scores)"
    _aghq_request(get(kwargs, :aghq, false)) === :off || return "AGHQ integration (aghq)"
    return nothing
end

# Per-response-column family (issue #98): `family` a length-p vector sends the fit to
# `fit_mixed_gllvm` (one shared K-dimensional latent block, one family per row of Y).
# Only the keywords that fitter takes are forwarded; every other structural or
# dispersion route is refused here rather than silently ignored.
const _PER_COLUMN_KWARGS = (:links, :N, :offset, :β_init, :Λ_init, :dispersion_init,
                            :g_tol, :iterations, :newton_maxiter, :newton_tol)

function _fit_gllvm_per_column(Y, family::AbstractVector; K, num_lv, row_eff, disp_group,
        pervar, grouping, unit, unit_obs, cluster, cluster2, phylo, phylo_rank, phylo_mode,
        species_id, Kmax, weights, kwargs)
    unsupported = String[]
    row_eff === :none || push!(unsupported, "row_eff")
    disp_group === nothing || push!(unsupported, "disp_group")
    pervar && push!(unsupported, "pervar")
    grouping === nothing || push!(unsupported, "grouping")
    phylo === nothing || push!(unsupported, "phylo")
    all(isnothing, (unit, unit_obs, cluster, cluster2, phylo_rank, phylo_mode, species_id,
                    Kmax)) || push!(unsupported, "unit/cluster/phylo/Kmax options")
    weights === nothing || push!(unsupported, "weights")
    for k in keys(kwargs)
        k in _PER_COLUMN_KWARGS || push!(unsupported, String(k))
    end
    isempty(unsupported) || throw(ArgumentError(
        "fit_gllvm: a per-column family vector (family = [one family per row of Y]) " *
        "routes to fit_mixed_gllvm, which does not take: " * join(unsupported, ", ") *
        ". Use links = [...] for per-row links; accepted keywords are K (or num_lv), " *
        join(string.(_PER_COLUMN_KWARGS), ", ") * "."))
    if num_lv !== nothing
        K !== nothing && K != num_lv && throw(ArgumentError(
            "fit_gllvm: K=$K and num_lv=$num_lv disagree; pass only one"))
        K = num_lv
    end
    K === nothing && throw(ArgumentError("fit_gllvm: K (or num_lv) is required"))
    _check_K_argument(K, "fit_gllvm")
    kw = NamedTuple(kwargs)
    # `offset = nothing` means no offset, as on the single-family routes.
    haskey(kw, :offset) && kw.offset === nothing &&
        (kw = Base.structdiff(kw, NamedTuple{(:offset,)}))
    return fit_mixed_gllvm(Y; families = family, K = K, kw...)
end

# `K` (or `num_lv`) must be an integer. Below zero it used to surface as "invalid Array
# dimensions" from inside a fitter, and a non-integer as a `TypeError` on the fitter's
# keyword. `K = 0` is a valid GLM fit and is not touched here; `K > p` keeps the
# range message of the fitter (`_check_lambda_rank`). A negative Gaussian `K` is left to
# the Gaussian fitter, whose message already states its own range (`1:p`). Multinomial
# refuses any `K` other than 0 with its own message, which says why, so it is skipped too,
# except for a `Bool`: `false == 0`, so `K = false` would pass that gate.
function _check_K_argument(K, caller::AbstractString; family = nothing)
    K === nothing && return nothing
    family isa Multinomial && !(K isa Bool) && return nothing
    K isa Integer && !(K isa Bool) || throw(ArgumentError(
        "$caller: K must be a non-negative integer (got K = $K of type $(typeof(K)))"))
    (K >= 0 || family isa Normal) || throw(ArgumentError(
        "$caller: K must be a non-negative integer (got K = $K)"))
    return nothing
end

# A response matrix with no sites or no species is refused up front (P81 ZERO-SITES,
# issue #1188). Before, `p x 0` returned `logLik = 0.0` (`converged = true` for several
# families) and `0 x n` ended in a raw `BoundsError` or an empty-reduction error from
# inside the fitter. The message names the empty dimension.
function _check_nonempty_Y(Y::AbstractMatrix, caller::AbstractString)
    p, n = size(Y)
    (p > 0 && n > 0) && return nothing
    empty = p == 0 && n == 0 ? "no species and no sites" :
            p == 0 ? "no species (0 rows)" : "no sites (0 columns)"
    throw(ArgumentError(
        "$caller: Y has $empty; Y is $p x $n and a fit needs at least one species and one site"))
end

"""
    fit_gllvm(Y; family = Normal(), K = nothing, num_lv = nothing, Kmax = nothing,
              row_eff = :none, disp_group = nothing, pervar = false,
              priors = nothing, kwargs...)

Fit a GLLVM, dispatching on the response `family` — a Distributions.jl
distribution used as a marker (the GLM.jl convention):

On ordinary Gaussian, Poisson Laplace, and NB2 Laplace routes, `optimizer`
accepts `:lbfgs`, `:bfgs`, or a configured `Optim.LBFGS()` / `Optim.BFGS()`
object. `nothing` keeps the existing default. The formula interface's default
per-trait NB2 route is included; this changes only the solver, not the dispersion
specification. Use [`optimizer_info`](@ref) to inspect the methods actually run.
Nested and other family routes reject explicit selection.

- `Normal()`   → [`fit_gaussian_gllvm`](@ref) — closed-form Gaussian marginal. Without `X`,
  one intercept per trait is estimated (`pars.β`); `fit_gaussian_gllvm` itself treats
  `X = nothing` as a zero mean. An explicit `X` defines the complete mean.
  `missing` entries in `Y` derive an observation mask and emit one `@info`.
- `Binomial()` → [`fit_binomial_gllvm`](@ref) — Laplace marginal (binary / binomial)
- `Poisson()`  → [`fit_poisson_gllvm`](@ref) — Laplace marginal (counts)
- `TruncatedPoisson()` → [`fit_truncated_poisson_gllvm`](@ref) — zero-truncated Poisson
- `CensoredPoisson()` → [`fit_censored_poisson_gllvm`](@ref) — right-censored Poisson
- `Lognormal()` → [`fit_lognormal_gllvm`](@ref) — one-part lognormal (twin fid 3)
- `TruncatedNegBin2()` → [`fit_truncated_nbinom2_gllvm`](@ref) — zero-truncated NB2 (shared `r`)
- `TruncatedNegBin1()` → [`fit_truncated_nbinom1_gllvm`](@ref) — zero-truncated NB1 (shared `φ`)
- `NegativeBinomial()` → [`fit_nb_gllvm`](@ref) with one shared `r` (default since
  #615); per-species `r` (gllvmTMB's estimand) via `disp_group = :species`
- `Beta()`     → [`fit_beta_gllvm_grouped`](@ref) with per-species `φ`
  (twin-aligned default; shared-`φ` via [`fit_beta_gllvm`](@ref))
- `NB1()`      → [`fit_nb1_gllvm_grouped`](@ref) with per-species linear-variance `φ`
  (twin-aligned default; shared-`φ` via [`fit_nb1_gllvm`](@ref)). The marker's `φ`
  field is a tag payload — it is never read here; `φ` is always estimated.
- `BetaBinom()` → [`fit_beta_binomial_gllvm_grouped`](@ref) with per-species Beta
  precision `φ` (twin-aligned default; shared-`φ` via
  [`fit_beta_binomial_gllvm`](@ref)). The marker's `φ` field is a tag payload, as for
  `NB1`. The p×n trial counts `N` are **required** on this route: at `N = 1` the
  beta-binomial collapses to `Bernoulli(μ)` and `φ` is unidentifiable, so the named
  fitter's all-ones default is not inherited here and a missing `N` errors.
- `Ordinal()`  → [`fit_ordinal_gllvm_pertrait`](@ref) — Laplace marginal (ordered categories)
- `Gamma()`    → [`fit_gamma_gllvm`](@ref) — Laplace marginal (positive continuous; shared shape)
- `Exponential()` → [`fit_exponential_gllvm`](@ref) — Laplace marginal
- `StudentTFamily(ν)` → [`fit_studentt_gllvm`](@ref) — Laplace marginal (heavy-tailed
  continuous; location–scale t, identity link). Like `ZIB`, this is not a zero-payload
  marker: the FIXED degrees of freedom `ν` is structural and travels on the family
  instance, forwarded here as the fitter's `nu`, so passing `nu` as a separate keyword
  is an error. The marker's `σ` field is a tag payload — the scale is always estimated.
- `DeltaLogNormal()` → [`fit_delta_lognormal_gllvm`](@ref) — two-part Laplace (Bernoulli
  occurrence × positive lognormal). The marker's `σ` is a tag payload — always estimated.
- `DeltaGamma()` → [`fit_delta_gamma_gllvm`](@ref) — two-part Laplace (Bernoulli occurrence
  × positive Gamma). The marker's `α` is a tag payload — always estimated.
- `HurdlePoisson()` → [`fit_hurdle_poisson_gllvm`](@ref) — two-part Laplace (Bernoulli
  occurrence × zero-truncated Poisson). Empty marker; no payload.
- `HurdleNB()` → [`fit_hurdle_nb_gllvm`](@ref) — two-part Laplace (Bernoulli
  occurrence × zero-truncated NB2). The marker's `r` field is a tag payload —
  it is never read here; `r` is always estimated. There is no `r_init`.
- `BetaHurdle()` → [`fit_beta_hurdle_gllvm`](@ref) — two-part Laplace (Bernoulli
  occurrence × positive Beta). The marker's `φ` field is a tag payload — it is
  never read here; `φ` is always estimated. There is no `φ_init`.
- `COMPoisson()` → [`fit_compoisson_gllvm`](@ref) — Laplace marginal (CMP counts;
  under- or over-dispersion). The marker's `ν` field is a tag payload — it is
  never read here; `ν` is always estimated. This is the opposite of
  `StudentTFamily(ν)`, where numeric degrees of freedom are fixed and `nothing` requests estimation.
- `OrderedBeta()` → [`fit_ordered_beta_gllvm`](@ref) — Laplace marginal
  (proportions / cover with point masses at 0 and 1). The marker's `c0`, `c1`,
  and `φ` fields are tag payloads — they are never read here; all three are
  always estimated. They are not used as `c0_init` / `c1_init` / `φ_init`.
  This is the opposite of `StudentTFamily(ν)` (structural pin) and of Ordinal's
  `τ₁ = 0` pin.
- `Multinomial()` → [`fit_multinomial_gllvm`](@ref) — fixed-effect softmax
  (twin fid 16; v1, no LV). `K` / `num_lv` must be omitted or 0. A separate
  EXPERIMENTAL d = 1 Laplace route is [`fit_multinomial_gllvm_latent`](@ref).
  Not a capability-table admit; ledger stays `missing`.
- `GeneralizedPoisson1(α)` → [`fit_gp1_gllvm`](@ref) — Laplace marginal (GP-1 counts, signed dispersion)
- `ZIB(N)` → [`fit_zib_gllvm`](@ref) — zero-inflated binomial (Julia-forward). Unlike the
  other markers, `ZIB` carries the shared trials count, so `N` travels on the family
  instance rather than as a keyword argument.

`K` is the latent dimension; the gllvm-style alias `num_lv` is accepted as a synonym
for `K` (gllvm uses `num.lv`). On the default family route you may omit `K`: the
dispatcher then sweeps `K = 1:Kmax` through [`select_lv`](@ref) (failed, unconverged,
and runaway fits are skipped) and returns the chosen fit. A finished fit at a limit of the
model, for example with a species that has only zeros, can be chosen; it then has
`converged = false`. `Kmax` defaults to
`min(5, p - 1)` when omitted; it cannot be combined with an explicit `K`. Estimating
`K` is unavailable with `row_eff` or `pervar` (pass `K` or call `select_lv` directly).
Family-specific keyword arguments (`link`, `N`, `Σ_phy`, …) pass through to the
underlying fitter.

`priors` accepts a Tables.jl table. A Binomial loading row
`(class="loading", coef="all", prior="ridge(lambda)", dpar="mu",
scale="loading_coef")` maps to `loading_ridge = 1/sqrt(lambda)` on the Binomial
Laplace route; `lambda = 0` disables the penalty. Binomial and intercept-only
Gaussian (`K = 0`) fits also accept fixed-effect rows. The fit's `loglik`
remains the unpenalized likelihood evaluated at the penalized estimate.

`control = gllvmTMBcontrol(fixed_effect_priors=..., priors=...)` is the
experimental twin of those two R control fields. `priors` is forwarded to the
table above. `fixed_effect_priors` (see [`fixed_effect_priors`](@ref))
converts each finite-SD row into that table. `family = Normal()` still
requires `K = 0` and no covariates. `family = Binomial()` uses the Binomial
Laplace prior route, including `K = 0`. The same binomial intercept priors also
run under an eligible loadings-only `aghq` node count (for example `aghq = 9`).
This AGHQ route is EXPERIMENTAL. The penalty is added outside the quadrature, and
`loglik` is then the unpenalised AGHQ marginal at that point, compared only with the
same node count. It was checked against one gllvmTMB fit (three traits, `K = 1`, logit):
the log-likelihood, the penalised objective, the loadings, the standard errors and two of
the three intercepts agree within 1e-4 relative. The third intercept, near zero (-0.02),
differs by 5.4e-6, more than the 3.0e-6 the check allows there, and is not compared. A request that would retain Laplace (`aghq = 1`, `K = 0`, an
unsupported link, or a declined automatic rule) throws; omit `aghq` for the
Laplace prior route. Other families still refuse priors together with AGHQ.
A coefficient that is not a response
intercept is resolved only when the design names it, which for a shared slope
is the formula path [`gllvm`](@ref) (`@formula(y ~ 1 + x)`); this dispatcher
still rejects `X` on a prior-table fit. `loglik` is still the unpenalized
likelihood at the penalized point.

`offset` is the known additive term in `η = β + offset + Λz` (for example log-exposure);
`β` is the offset-free intercept, so a constant offset is absorbed by the intercepts (same
`loglik`, `β` shifted by minus the constant). It may be

- a real scalar, broadcast to every cell as R's `offset(log(2))` is;
- a `p×n` matrix (traits × units, the layout of `Y`). A `p×n` matrix is always read this
  way, so when `p == n` an `n×p` (units × traits) matrix is read transposed: pass
  `transpose(O)` if yours is laid out units × traits;
- a `1×n` matrix (one offset per unit) or a `p×1` matrix (one offset per trait);
- a length-`p` vector (one offset per trait). When `p == n` a bare vector cannot be told
  from a per-unit vector, and reading it per trait would let the intercepts absorb it
  silently, so it throws an `ArgumentError`: pass `reshape(o, 1, n)` for one offset per unit
  or `reshape(o, p, 1)` for one per trait.

That is Julia's own broadcast rule. Any other shape (a length-`n` vector when `p ≠ n`, an
`n×p` matrix when `p ≠ n`, a non-finite scalar) throws an `ArgumentError` that names the
accepted shapes, instead of returning a `-Inf`, unconverged fit. A non-finite entry (`NaN`,
`Inf`, `missing`) in a matrix or vector offset throws too when it sits at an observed cell;
at a cell that is not observed (`mask` is `false` there, or `Y` is `missing` there) it is
ignored, and `missing` there is read as `NaN`. Only the families that take a `mask` can have
such a cell: `Lognormal` and the two-part and zero-inflated families have no `mask`, so every
cell is observed and a non-finite offset anywhere is refused. The check happens once here,
so every family route below sees a `p×n` matrix; the named fitters (`fit_poisson_gllvm`,
`fit_zip_gllvm`, `fit_delta_lognormal_gllvm`, ...) run the same check on entry, so a direct
call gets the same rules, and the same `ArgumentError`, as a call through `fit_gllvm`.

Routes that take no offset throw an `ArgumentError` ("offset is not supported for ...") for
any offset other than `nothing`: the families `StudentTFamily`, `Ordinal` / `OrdinalLogit`
(also with `aghq`), `COMPoisson`, `BetaBinom`, `BetaHurdle`, `OrderedBeta`, `Multinomial`
and the gllvmTMB-twin zero-inflated markers `ZiPoisson` / `ZiNbinom2` / `ZiBinomial`, and
the `pervar`, `row_eff`, `grouping` and `phylo` routes. Every other family listed above takes
an offset. `gllvm(@formula(...))` applies the same rules; with covariates in the formula
only `Normal()` takes one.

# Observation weights

`weights` multiplies each observed cell's conditional log-density by its weight, as
gllvmTMB's `weights` argument does (a weight of 0 drops the cell; fractional weights are
allowed). The weight enters inside the Laplace marginal over each site's latent scores, so
its meaning depends on `K`. With `K = 0` there is no latent term: integer site weights on
a column-stacked duplicate design match repeating each site that many times, and scaling
every weight by a constant `c` scales the fit's `loglik` by `c`. With `K ≥ 1` the weight
multiplies the conditional log-density inside the integral over `z`, so integer weights are
**not** frequency weights (one weighted site is not the same as stacking that unit `w`
times), and a constant weight does **not** scale `loglik` by that constant. The fit then
maximises this weighted objective; the fit's `loglik` field holds it. `loglikelihood`, `aic` and `bic` refuse a fit with weights other than 0 and 1, because that
objective is not a log-likelihood. With weights that are all exactly 0 or 1 they return
values, and `bic(fit, Y)` counts the weight-1 cells only. `confint` and `latent_score_sd`
refuse every weighted fit. Accepted:

- `nothing` (the default): unweighted, bit-identical to a call without the keyword;
- a real scalar, applied to every cell;
- a length-`n` vector: one weight per unit (site), applied to every trait, as gllvmTMB's
  length-`nrow(Y)` vector;
- a `p×n` matrix (traits × units) of per-cell weights, or a `1×n` / `p×1` matrix stretched
  along its length-1 side. A units × traits matrix is passed as `permutedims(w)`.

Weights must be finite and non-negative at observed cells. At unobserved cells (`mask` false
or `missing` in `Y`) the weight is never read, so any value, including `NaN` or `missing`, is
accepted there. Weights are supported on the Poisson Laplace route only
(`family = Poisson()`, `K` given, no `row_eff`, `disp_group`, `pervar`, `grouping`, `phylo`,
`X_lv` or `aghq`); every other route throws an `ArgumentError` naming what blocks it. For
`Binomial()` gllvmTMB reads `weights` as trial counts; pass those as `N` instead.

# Per-column families

`family` may be a length-`p` vector, one family per row of `Y` (`Normal()`, `Poisson()`,
`Binomial()`, `NegativeBinomial()`, `Gamma()`, `Beta()`); the fit shares one `K`-dimensional
latent block across the rows and is [`fit_mixed_gllvm`](@ref), which it returns
(`MixedFamilyFit`). A homogeneous vector gives the single-family fit. Accepted keywords:
`K` (or `num_lv`), `links`, `N`, `offset`, and the optimiser controls of `fit_mixed_gllvm`;
`row_eff`, `disp_group`, `pervar`, `grouping`, `phylo`, `weights` and the like throw an
`ArgumentError`.

# Structural / dispersion variants (gllvm-style keyword routing)

These keyword arguments route to the corresponding specialised fitter while keeping
the plain-call behaviour when they are at their defaults (regression safe):

- `row_eff::Symbol = :none` — community / random row effect (gllvm's `row.eff`):
  - `:none`   → no row effect (the standard dispatch above).
  - `:fixed`  → [`fit_roweffect_gllvm`](@ref) — per-site fixed intercept `ρ_s`.
  - `:random` → [`fit_row_random_gllvm`](@ref) — per-site random intercept `ρ_s ~ N(0, σ_row²)`.

- `disp_group` — grouped / species-specific dispersion (gllvm's `disp.group`). A vector
  of group ids may be integers or whole-valued reals (`Float64[1, 1, 2]`); a fractional or
  non-finite id is an `ArgumentError`.
  For `Beta`, `NB1`, and `BetaBinom`, `disp_group = nothing` is coerced to `:species`
  (per-trait φ, matching gllvmTMB). For `NegativeBinomial`, `disp_group = nothing` fits
  one shared `r` ([`fit_nb_gllvm`](@ref); maintainer decision 2026-10-01, #615); pass
  `disp_group = :species` for per-trait `r` as in gllvmTMB. `gllvm(@formula(...))` and the
  R bridge keep per-trait `r`. Pass a length-`p` integer vector of group ids for custom
  grouping, or `:species` explicitly. Routes to:
  - `NegativeBinomial` → [`fit_nb_gllvm_grouped`](@ref) (per-group `r`)
  - `Beta`             → [`fit_beta_gllvm_grouped`](@ref) (per-group `φ`)
  - `Gamma`            → [`fit_gamma_gllvm_grouped`](@ref) (per-species shape `α`; opt-in only)
  - `NB1`              → [`fit_nb1_gllvm_grouped`](@ref) (per-species linear-variance `φ`)
  - `BetaBinom`        → [`fit_beta_binomial_gllvm_grouped`](@ref) (per-group Beta
    precision `φ`; the p×n `N` keyword is required)
  - `GLLVModels.TweedieED`  → [`fit_tweedie_gllvm_grouped`](@ref) (per-species `φ`, shared power)
  - `TruncatedNegBin2` → [`fit_truncated_nbinom2_gllvm_pertrait`](@ref) with explicit
    `:species` or distinct positive group IDs; partial grouping is unsupported.
    Omitting `disp_group` preserves the shared-`r` default for this family.
  Families without a grouped fitter throw a clear `ArgumentError`. Shared
  dispersion for NB/Beta/NB1/BetaBinom remains available via the named fitters
  [`fit_nb_gllvm`](@ref) / [`fit_beta_gllvm`](@ref) / [`fit_nb1_gllvm`](@ref) /
  [`fit_beta_binomial_gllvm`](@ref).
  For `DeltaLogNormal` / `DeltaGamma`, `disp_group` is not a grouping — it
  selects the two-part fitter's own dispersion parameterisation
  (`:species`/`:shared`, see [`fit_delta_lognormal_gllvm`](@ref) /
  [`fit_delta_gamma_gllvm`](@ref)); `disp_group = nothing` is likewise
  coerced to `:species` (per-trait σ/α, matching gllvmTMB's per-trait
  dispersion), with `:shared` available as an explicit opt-in.

- `pervar::Bool = false` — heteroscedastic (per-species variance) Gaussian. Only valid
  for `family = Normal()`; `true` routes to [`fit_gaussian_pervar_gllvm`](@ref).

## Precedence and unsupported combinations

`grouping=[GroupingTerm(...), ...]` selects jointly fitted named
random effects. Supply `unit`, `unit_obs`, `cluster`, and/or `cluster2` labels
for selected terms; labels alone never add a random effect. Do not also supply
`K`, `num_lv`, `row_eff`, `disp_group`, or `pervar`. Each term owns its covariance
and rank. Gaussian models have one shared residual variance and return
`GroupedGaussianFit`. With `reml = true` (experimental) a Gaussian model with groupings is fitted by
restricted maximum likelihood and returns a [`GaussianREMLTermsFit`](@ref); `algorithm` is then
`:ai_reml` (the default) or `:lbfgs`, missing responses and a `mask` are allowed, and `start` and `g_tol`
are not available. REML refuses a model in which a variance cannot be estimated, for example a
grouping with one group, or an `:indep`, `:dep` or `unique = true` term with one column in every
group. For a known relatedness matrix between the columns of `Y`, use
[`fit_gaussian_sources`](@ref) with `reml = true`. `phylo = PrecisionPhy` takes `reml = true` too,
with or without groupings; it returns the same type (`model = :phylo`), with one residual SD per
trait unless `residual_mode = :shared`. Poisson-log, Binomial-logit, Beta-logit and NB2-log return
`GroupedNonGaussianFit` from one joint Laplace objective. Beta and NB2 estimate
trait-specific dispersion by default; use `dispersion=:shared` for a shared
value. Binomial requires a response-shaped trials matrix `N`. These development
routes have explicit fit/interval diagnostics; full parity qualification remains
in progress, and unsupported family/link/grouping combinations are not implied.

`phylo=precision` selects an explicit `PrecisionPhy` source for Gaussian data.
Use `phylo_rank` (default one), `phylo_mode` (default `:barelowrank`) and
`species_id` (observation-to-tip indices). Without grouping this returns a
`PrecisionMultivariateFit`; with grouping it returns a
`JointPhyloGroupedGaussianFit` from one joint marginal likelihood. The first
joint ordinary-term scope is `mode=:indep, common=false`. Precision-only fitting
and joint grouping both accept `residual_mode=:trait` (default, one residual
variance per trait) or `:shared` (one for all traits). Phylogenetic scale is fixed
at one and is not separately estimated alongside free trait loadings. Precision
options without `phylo`, non-Gaussian families and the legacy shortcuts below
are rejected. Native scaling and public R bridge admission are unchanged.

The legacy variants below route to single specialised fitters; no single underlying fitter combines
two of them. Therefore at most one of `row_eff != :none`, effective
`disp_group !== nothing` (including the NB/Beta default coerce), and
`pervar == true` may be active. Any other combination throws an `ArgumentError`
("combination not yet supported") rather than silently ignoring a request.

```julia
fit_gllvm(Y; family = Normal(),   K = 2)                          # Gaussian
fit_gllvm(Y; family = Binomial(), K = 2, link = LogitLink())      # binary
fit_gllvm(Y; family = Poisson(),  K = 2, n_init = 5)               # best of 5 starts (Poisson Laplace route; default 1)
fit_gllvm(Y; family = NegativeBinomial(), K = 2, n_init = 5)     # best of 5 starts (NB2 Laplace routes, shared or per-species r; default 1)
fit_gllvm(Y; family = StudentTFamily(), K = 2, n_init = 5)     # best of 5 starts (Student-t; default 1)
fit_gllvm(Y; family = Poisson(),  K = 2, row_eff = :random)       # random row effect
fit_gllvm(Y; family = NegativeBinomial(1.0, 0.5), K = 2)          # shared r (default)
fit_gllvm(Y; family = NegativeBinomial(), K = 2, disp_group = :species)  # per-species r
fit_gllvm(Y; family = Beta(), K = 2)                              # per-species φ (default)
fit_gllvm(Y; family = NB1(),  K = 2)                              # per-species linear-variance φ
fit_gllvm(Y; family = BetaBinom(), K = 2, N = trials)             # per-species φ; N is p×n, required
fit_gllvm(Y; family = StudentTFamily(4.0), K = 2)                 # heavy-tailed continuous, ν fixed
fit_gllvm(Y; family = COMPoisson(), K = 2)                        # CMP counts; ν estimated (tag payload)
fit_gllvm(Y; family = OrderedBeta(), K = 2)                       # 0/1 masses + Beta interior; tags estimated
fit_gllvm(Y; family = DeltaLogNormal(), K = 2)                    # two-part: occurrence × lognormal
fit_gllvm(Y; family = DeltaGamma(), K = 2)                        # two-part: occurrence × Gamma
fit_gllvm(Y; family = Normal(), K = 2, pervar = true)             # per-species variance
```

With `family = Normal()`, a `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds real numbers (and `missing`) is narrowed to its concrete type; a cell that is not a number is an `ArgumentError` naming the cell.
"""
function fit_gllvm(Y::AbstractMatrix; family = Normal(), K = nothing,
                   num_lv = nothing, row_eff::Symbol = :none,
                   disp_group = nothing, pervar::Bool = false,
                   grouping=nothing, unit=nothing, unit_obs=nothing,
                   cluster=nothing, cluster2=nothing,
                   phylo=nothing, phylo_rank=nothing, phylo_mode=nothing,
                   species_id=nothing, Kmax=nothing, weights=nothing,
                   priors=nothing, response_names=nothing, kwargs...)
    # Gaussian grouping terms and `phylo =` are the routes here with REML.
    (grouping !== nothing || phylo !== nothing) && family isa Normal ||
        _refuse_reml_route("fit_gllvm", kwargs; family)
    Y = _ordinary_response(Y; caller = "fit_gllvm")
    _check_nonempty_Y(Y, "fit_gllvm")
    family isa Normal && (Y = _narrow_loose_response(Y, "fit_gllvm"; allow_missing = true))
    priors, response_names, kwargs = _apply_gllvm_tmb_control(
        priors, response_names, kwargs; p=size(Y, 1), family=family)
    family isa Binomial && _validate_binomial_family_trials(
        family, Y; N = get(kwargs, :N, nothing), mask = get(kwargs, :mask, nothing), caller = "fit_gllvm")
    if priors !== nothing
        K !== nothing && num_lv !== nothing && K != num_lv && throw(ArgumentError(
            "fit_gllvm: K=$K and num_lv=$num_lv disagree; pass only one"))
        selected_k = K === nothing ? num_lv : K
        selected_k === nothing && throw(ArgumentError(
            "fit_gllvm: prior-table fits require an explicit K"))
        selected_k isa Integer && selected_k >= 0 || throw(ArgumentError(
            "fit_gllvm: prior-table fits require a non-negative integer K"))
        unsupported_structure = grouping !== nothing || phylo !== nothing ||
            phylo_rank !== nothing || phylo_mode !== nothing || species_id !== nothing ||
            row_eff !== :none || disp_group !== nothing || pervar || weights !== nothing ||
            any(x -> x !== nothing, (unit, unit_obs, cluster, cluster2))
        unsupported_structure && throw(ArgumentError(
            "fit_gllvm prior tables currently require an ordinary ungrouped and unweighted route"))
        (haskey(kwargs, :X) || haskey(kwargs, :X_lv) || haskey(kwargs, :offset) ||
         haskey(kwargs, :mask)) && throw(ArgumentError(
            "fit_gllvm prior tables require complete intercept-only responses without X, X_lv, offset, or mask"))
        response_names === nothing || length(response_names) == size(Y, 1) || throw(ArgumentError(
            "response_names must contain one name for each response row"))
        if _aghq_request(get(kwargs, :aghq, false)) !== :off
            (family isa Binomial && selected_k >= 1) || throw(ArgumentError(
                "fit_gllvm prior tables are not supported with AGHQ"))
            allowed = (:link, :iterations, :newton_maxiter, :newton_tol, :g_tol,
                       :aghq, :aghq_control)
            unsupported = filter(k -> !(k in allowed), keys(kwargs))
            isempty(unsupported) || throw(ArgumentError(
                "fit_gllvm: the Binomial prior-table route does not accept: $(join(string.(unsupported), ", "))"))
            return _fit_binomial_gllvm_aghq_priors(Y, priors, response_names, selected_k, kwargs)
        end
        if family isa Binomial
            allowed = (:link, :iterations, :newton_maxiter, :newton_tol, :g_tol)
            unsupported = filter(k -> !(k in allowed), keys(kwargs))
            isempty(unsupported) || throw(ArgumentError(
                "fit_gllvm: the Binomial prior-table route does not accept: $(join(string.(unsupported), ", "))"))
            X0 = zeros(Float64, size(Y, 1), size(Y, 2), 0)
            return fit_gllvm_cov(Y; family=family, X=X0, K=selected_k,
                priors=priors, response_names=response_names, kwargs...)
        elseif family isa Normal
            selected_k == 0 || throw(ArgumentError(
                "fit_gllvm: Gaussian prior tables currently require the intercept-only K=0 route"))
            allowed = (:g_tol, :iterations, :optimizer)
            unsupported = filter(k -> !(k in allowed), keys(kwargs))
            isempty(unsupported) || throw(ArgumentError(
                "fit_gllvm: the Gaussian prior-table route does not accept: $(join(string.(unsupported), ", "))"))
            resolution = _resolve_gaussian_intercept_prior_table(priors, size(Y, 1);
                response_names=response_names)
            return _fit_gaussian_intercept_prior_table(Y, resolution;
                g_tol=get(kwargs, :g_tol, 1e-6),
                iterations=get(kwargs, :iterations, 500),
                optimizer=get(kwargs, :optimizer, nothing))
        end
        throw(ArgumentError(
            "fit_gllvm: prior tables currently support Binomial Laplace and intercept-only Gaussian K=0 fits"))
    elseif response_names !== nothing
        throw(ArgumentError("response_names is available only with `priors`"))
    end
    if family isa AbstractVector
        return _fit_gllvm_per_column(Y, family; K = K, num_lv = num_lv, row_eff = row_eff,
            disp_group = disp_group, pervar = pervar, grouping = grouping, unit = unit,
            unit_obs = unit_obs, cluster = cluster, cluster2 = cluster2, phylo = phylo,
            phylo_rank = phylo_rank, phylo_mode = phylo_mode, species_id = species_id,
            Kmax = Kmax, weights = weights, kwargs = kwargs)
    end
    if family isa GenGamma
        throw(ArgumentError(
            "fit_gllvm: family gengamma() is experimental; this slice fits independent " *
            "traits only (no latent variable). Call fit_gengamma_independent(Y; link = family.link)."))
    end
    if haskey(kwargs, :optimizer) && kwargs[:optimizer] !== nothing
        requested = kwargs[:optimizer]
        _optimizer_method(requested, Optim.LBFGS(); route = "fit_gllvm")
        aghq = get(kwargs, :aghq, false)
        _aghq_request(aghq) === :off || _refuse_optimizer(requested, "fit_gllvm",
            "AGHQ integration")
        (grouping === nothing && phylo === nothing && row_eff === :none && !pervar) ||
            _refuse_optimizer(requested, "fit_gllvm", "grouped, phylogenetic, row-effect, or pervar fits")
        if family isa Normal
            disp_group === nothing || _refuse_optimizer(requested, "fit_gllvm", "dispersion variants")
        elseif family isa Poisson
            disp_group === nothing || _refuse_optimizer(requested, "fit_gllvm", "grouped Poisson dispersion")
            haskey(kwargs, :X) && _refuse_optimizer(requested, "fit_gllvm", "Poisson covariates")
        elseif family isa NegativeBinomial
            haskey(kwargs, :X) && _refuse_optimizer(requested, "fit_gllvm", "NB2 covariates")
        else
            _refuse_optimizer(requested, "fit_gllvm", "this response family")
        end
    end
    # `offset = nothing` means no offset; drop it so a route without an offset keyword
    # does not reject it. Any other offset is checked below (or refused on the routes
    # that take none).
    if haskey(kwargs, :offset) && kwargs[:offset] === nothing
        kwargs = Base.structdiff(NamedTuple(kwargs), NamedTuple{(:offset,)})
    end
    # `X = nothing` means no site design; drop it so a route without an `X` keyword does
    # not reject it. Any other `X` goes on, and is refused below on the plain routes.
    if haskey(kwargs, :X) && kwargs[:X] === nothing
        kwargs = Base.structdiff(NamedTuple(kwargs), NamedTuple{(:X,)})
    end
    # Observation weights: `nothing` never reaches a fitter (every route sees the kwargs it
    # saw before weights existed). Any other value is admitted on the Poisson Laplace route
    # only, normalised here once, and refused with an ArgumentError everywhere else.
    if weights !== nothing
        blocked = _weights_blocked_route(family; phylo = phylo, grouping = grouping,
            row_eff = row_eff, disp_group = disp_group, pervar = pervar, K = K,
            num_lv = num_lv, kwargs = kwargs)
        blocked === nothing || _refuse_weights("fit_gllvm", blocked)
        kwargs = merge(NamedTuple(kwargs), (weights = _normalize_weights(weights,
            size(Y, 1), size(Y, 2); Y = Y, mask = get(kwargs, :mask, nothing)),))
    end
    if phylo !== nothing
        haskey(kwargs, :offset) && _refuse_offset("fit_gllvm",
            "explicit precision (phylo = PrecisionPhy) fits")
        phylo isa PrecisionPhy || throw(ArgumentError("phylo must be a PrecisionPhy"))
        family isa Normal || throw(ArgumentError("explicit precision fitting currently requires Gaussian responses"))
        K === nothing && num_lv === nothing || throw(ArgumentError(
            "use phylo_rank for the precision source; do not also supply K or num_lv"))
        row_eff === :none && disp_group === nothing && !pervar || throw(ArgumentError(
            "explicit precision fitting cannot be combined with row_eff, disp_group or pervar"))
        rank = phylo_rank === nothing ? 1 : phylo_rank
        mode = phylo_mode === nothing ? :barelowrank : phylo_mode
        rank isa Integer || throw(ArgumentError("phylo_rank must be an integer"))
        mode isa Symbol || throw(ArgumentError("phylo_mode must be a Symbol"))
        mapping = species_id === nothing ? collect(1:phylo.n_leaves) : species_id
        mapping isa AbstractVector{<:Integer} || throw(ArgumentError("species_id must be an integer vector"))
        if grouping === nothing
            all(isnothing, (unit, unit_obs, cluster, cluster2)) || throw(ArgumentError(
                "group identifiers do not add random effects; supply explicit grouping terms"))
        end
        if get(kwargs, :reml, false) === true
            rest = Base.structdiff(NamedTuple(kwargs), NamedTuple{(:reml,)})
            _phylo_reml_keywords("fit_gllvm", rest)
            return _fit_phylo_reml("fit_gllvm", Y, phylo; rank=rank, mode=mode,
                species_id=mapping, terms=grouping, unit=unit, unit_obs=unit_obs,
                cluster=cluster, cluster2=cluster2, rest...)
        end
        if grouping === nothing
            return fit_precision_multivariate(Y, phylo; rank=rank, mode=mode,
                species_id=mapping, kwargs...)
        end
        return fit_joint_phylo_grouped_gaussian(Y, phylo; rank=rank, phylo_mode=mode,
            species_id=mapping, terms=grouping, unit=unit, unit_obs=unit_obs,
            cluster=cluster, cluster2=cluster2, kwargs...)
    end
    all(isnothing, (phylo_rank, phylo_mode, species_id)) || throw(ArgumentError(
        "phylo_rank, phylo_mode and species_id require an explicit phylo=PrecisionPhy"))
    if grouping !== nothing
        haskey(kwargs, :offset) && _refuse_offset("fit_gllvm", "explicit grouping terms")
        (K === nothing && num_lv === nothing) || throw(ArgumentError(
            "explicit grouping terms own their ranks; do not also supply K or num_lv"))
        (row_eff === :none && disp_group === nothing && !pervar) || throw(ArgumentError(
            "explicit grouping cannot be combined with row_eff, disp_group or pervar"))
        if family isa Normal
            return fit_grouped_gaussian(Y; terms=grouping, unit=unit, unit_obs=unit_obs,
                cluster=cluster, cluster2=cluster2, kwargs...)
        elseif family isa Union{Poisson,Binomial,Beta,NegativeBinomial}
            return fit_grouped_nongaussian(Y; family=family, terms=grouping,
                unit=unit, unit_obs=unit_obs, cluster=cluster, cluster2=cluster2, kwargs...)
        end
        throw(ArgumentError("explicit grouping supports Gaussian, Poisson-log, Binomial-logit, Beta-logit and NB2-log only"))
    end
    all(isnothing, (unit, unit_obs, cluster, cluster2)) || throw(ArgumentError(
        "group identifiers do not add random effects; supply explicit grouping=[GroupingTerm(...)]"))
    # Offset, once, for every route below: refuse it on the routes whose fitter takes none
    # (before any shape check, so the message names the real problem), otherwise broadcast
    # a scalar, expand a length-p vector or refuse an unusable shape (`_normalize_offset`).
    if haskey(kwargs, :offset)
        pervar && _refuse_offset("fit_gllvm", "pervar = true")
        row_eff in (:fixed, :random) && _refuse_offset("fit_gllvm", "row_eff = :$row_eff")
        _offset_unsupported(family) && _refuse_offset("fit_gllvm",
            "family $(nameof(typeof(family)))")
        kwargs = _normalize_offset_kwargs(kwargs, Y; maskable = !_offset_maskless(family))
    end
    # gllvm's `num.lv` alias for K. If both given they must agree.
    if num_lv !== nothing
        if K !== nothing && K != num_lv
            throw(ArgumentError("fit_gllvm: K=$K and num_lv=$num_lv disagree; pass only one"))
        end
        K = num_lv
    end
    _check_K_argument(K, "fit_gllvm"; family = family)

    # --- K omitted: estimate it (lane auto-d-20260926; docs/design/74). -------
    # Sweep K = 1:Kmax through `select_lv` (guarded: failed, unconverged,
    # non-monotone and runaway fits are never chosen; a finished fit at a limit of the model
    # can be, #1464) and return the chosen fit.
    # Multinomial v1 has no latent variables, so it keeps its own K-free route.
    Kmax === nothing || K === nothing || throw(ArgumentError(
        "fit_gllvm: Kmax is used only when K is omitted (K is estimated); got K=$K and Kmax=$Kmax"))
    if K === nothing && !(family isa Multinomial)
        (row_eff === :none && !pervar) || throw(ArgumentError(
            "fit_gllvm: estimating K is available for the default family route only; " *
            "supply K with row_eff or pervar (or call select_lv directly)"))
        p = size(Y, 1)
        kmax = Kmax === nothing ? min(5, p - 1) : Int(Kmax)
        kmax >= 1 || throw(ArgumentError("fit_gllvm: cannot estimate K with p = $p response(s)"))
        sel = select_lv(Y; family = family, Kmax = kmax, disp_group = disp_group, kwargs...)
        crit = get(kwargs, :criterion, :bic_sites)
        @info "fit_gllvm: K not supplied; chose K = $(sel.best_k) by $(crit) over K = 1:$kmax " *
              "(call select_lv for the full comparison). Intervals from this fit are " *
              "conditional on the chosen K." sel
        return sel.best
    end

    # API B (Curie): NB/Beta/NB1/BetaBinom public default matches gllvmTMB per-trait
    # φ — the estimand already shipped on the R bridge and on `@formula` with X, so
    # the unified entry point must not default to a shared scalar instead. Shared-φ
    # engines remain `fit_nb_gllvm` / `fit_beta_gllvm` / `fit_nb1_gllvm` /
    # `fit_beta_binomial_gllvm`. The NB1 and BetaBinom markers' `φ` fields are never
    # read: φ is always estimated. Gamma unchanged.
    # DeltaLogNormal / DeltaGamma joined this coerce on `accept delta dispersion A`
    # (maintainer paste, 2026-09-24; docs/dev-log/decisions/2026-09-15-delta-dispersion-
    # alignment-pending.md): their public default now matches gllvmTMB's per-trait
    # `log_sigma_lognormal_delta` / `log_phi_gamma_delta` too. Shared dispersion
    # remains available via `disp_group = :shared` on either the named fitters or here.
    # NB2 is the exception (maintainer decision 2026-10-01, #615): bare
    # `fit_gllvm(Y; family = NegativeBinomial())` fits one shared `r` (fit_nb_gllvm).
    # On the #615 grid shared r recovered r better whenever r was common, and per-species
    # r cost 110 to 260 times the time; per-species r stays one keyword away
    # (`disp_group = :species`). The R bridge and `@formula` keep per-trait r (gllvmTMB's
    # estimand): the formula front-end passes `disp_group = :species` itself.
    if disp_group === nothing &&
       (family isa Beta || family isa NB1 ||
        family isa BetaBinom || (family isa StudentTFamily && family.ν === nothing) ||
        family isa DeltaLogNormal || family isa DeltaGamma)
        disp_group = :species
    end

    # --- Multinomial v1: FE softmax only (no LV). ----------------------------
    # Must run before row_eff / disp_group / pervar routes (those require K).
    if family isa Multinomial
        row_eff === :none || throw(ArgumentError(
            "fit_gllvm: Multinomial v1 is fixed-effects softmax only — " *
            "row_eff is not supported"))
        disp_group === nothing || throw(ArgumentError(
            "fit_gllvm: Multinomial has no dispersion — disp_group is not supported"))
        pervar && throw(ArgumentError(
            "fit_gllvm: Multinomial v1 is fixed-effects softmax only — pervar is not supported"))
        (K !== nothing && K != 0) && throw(ArgumentError(
            "fit_gllvm: Multinomial v1 is fixed-effects softmax only — no LV " *
            "(got K=$K). Leave K / num_lv unset. " *
            "d = 1 Laplace with a site id is fit_multinomial_gllvm_latent."))
        return fit_multinomial_gllvm(Y; kwargs...)
    end

    # Count how many structural/dispersion variants are active. At most one is
    # supported, since each routes to a distinct single-purpose fitter.
    nvariants = (row_eff !== :none) + (disp_group !== nothing) + pervar
    if nvariants > 1
        throw(ArgumentError(
            "fit_gllvm: combination of row_eff=:$(row_eff), " *
            "disp_group=$(disp_group === nothing ? "nothing" : "set"), pervar=$pervar " *
            "is not yet supported — at most one of row_eff / disp_group / pervar may be active"))
    end

    # --- pervar: heteroscedastic Gaussian. -----------------------------------
    if pervar
        family isa Normal || throw(ArgumentError(
            "fit_gllvm: pervar=true is only supported for family=Normal() " *
            "(got $(nameof(typeof(family))))"))
        K === nothing && throw(ArgumentError("fit_gllvm: K (or num_lv) is required"))
        # the pervar fitter has no `link` keyword (#1631): same identity-only rule as the shared-σ route
        return fit_gaussian_pervar_gllvm(Y; K = K,
            _peel_gaussian_link(kwargs; route = "fit_gllvm(pervar = true)")...)
    end

    # --- row_eff: community (fixed) or random row effect. --------------------
    if row_eff !== :none
        K === nothing && throw(ArgumentError("fit_gllvm: K (or num_lv) is required"))
        family isa Normal && throw(ArgumentError(
            "fit_gllvm: row_eff is not supported for family=Normal() (Gaussian responses); " *
            "row community effects are implemented for GLM response families with a link " *
            "scale (e.g. Poisson(), Binomial())."))
        if row_eff === :fixed
            return fit_roweffect_gllvm(Y; family = family, K = K, kwargs...)
        elseif row_eff === :random
            return fit_row_random_gllvm(Y; family = family, K = K, kwargs...)
        else
            throw(ArgumentError(
                "fit_gllvm: row_eff must be :none, :fixed, or :random (got :$(row_eff))"))
        end
    end

    # --- Site covariates: every route below ends in a fitter without an `X` keyword,
    # except Normal and Lognormal. ----------------------------------------------
    _refuse_site_covariates("fit_gllvm", family, get(kwargs, :X, nothing))

    # --- Delta two-part: disp_group is shared vs per-trait σ/α (not NB grouped routing). ---
    if disp_group !== nothing && (family isa DeltaLogNormal || family isa DeltaGamma)
        K === nothing && throw(ArgumentError("fit_gllvm: K (or num_lv) is required"))
        disp_group in (:shared, :species) || throw(ArgumentError(
            "fit_gllvm: Delta disp_group must be :shared or :species (got :$disp_group)"))
        return _fit_gllvm(family, Y; K = K, disp_group = disp_group, kwargs...)
    end

    # --- disp_group: grouped / species-specific dispersion. ------------------
    if disp_group !== nothing
        K === nothing && throw(ArgumentError("fit_gllvm: K (or num_lv) is required"))
        p = size(Y, 1)
        group = if disp_group === :species
            collect(1:p)
        elseif disp_group isa AbstractVector{<:Real}
            collect(_whole_ids(disp_group, "disp_group"))
        else
            throw(ArgumentError(
                "fit_gllvm: disp_group must be :species or a length-p vector of whole-number ids " *
                "(got $(typeof(disp_group)))"))
        end
        return _fit_gllvm_grouped(family, Y; K = K, group = group, kwargs...)
    end

    # --- default: family dispatch (unchanged behaviour). ---------------------
    if family isa Binomial
        p, n = size(Y)
        Nkw = get(kwargs, :N, nothing)
        if Nkw !== nothing && !(Nkw isa AbstractMatrix)
            throw(ArgumentError(
                "fit_gllvm: family Binomial needs `N` as a $(p)×$(n) matrix, got " *
                "$(typeof(Nkw))"))
        end
    end
    K === nothing ? _fit_gllvm(family, Y; kwargs...) :
                    _fit_gllvm(family, Y; K = K, kwargs...)
end

_fit_gllvm(::Normal,   Y::AbstractMatrix; kwargs...) = _fit_gaussian_trait_intercepts(Y; kwargs...)
function _fit_gllvm(family::Binomial, Y::AbstractMatrix; N = nothing, kwargs...)
    return fit_binomial_gllvm(Y; N = N, kwargs...)
end
_fit_gllvm(::Poisson,  Y::AbstractMatrix; kwargs...) = fit_poisson_gllvm(Y; kwargs...)
_fit_gllvm(::TruncatedPoisson, Y::AbstractMatrix; kwargs...) =
    fit_truncated_poisson_gllvm(Y; kwargs...)
_fit_gllvm(::CensoredPoisson, Y::AbstractMatrix; kwargs...) =
    fit_censored_poisson_gllvm(Y; kwargs...)
_fit_gllvm(::Lognormal, Y::AbstractMatrix; kwargs...) =
    fit_lognormal_gllvm(Y; kwargs...)
_fit_gllvm(::TruncatedNegBin2, Y::AbstractMatrix; kwargs...) =
    fit_truncated_nbinom2_gllvm(Y; kwargs...)
_fit_gllvm(::TruncatedNegBin1, Y::AbstractMatrix; kwargs...) =
    fit_truncated_nbinom1_gllvm(Y; kwargs...)
_fit_gllvm(::NegativeBinomial, Y::AbstractMatrix; kwargs...) = fit_nb_gllvm(Y; kwargs...)
_fit_gllvm(::Beta,     Y::AbstractMatrix; kwargs...) = fit_beta_gllvm(Y; kwargs...)
# `aghq` / `aghq_control` are peeled here so the Laplace fitter's keyword set is
# untouched; `aghq = false` (default) is exactly the previous call.
function _fit_ordinal_route(Y::AbstractMatrix; aghq = false, aghq_control = (;), kwargs...)
    _aghq_request(aghq) === :off && return fit_ordinal_gllvm_pertrait(Y; kwargs...)
    return fit_ordinal_gllvm_pertrait_aghq(Y; aghq = aghq, aghq_control = aghq_control, kwargs...)
end
_fit_gllvm(::Ordinal,  Y::AbstractMatrix; kwargs...) = _fit_ordinal_route(Y; kwargs...)
# ordinal_logit(): same fitter as Ordinal(), but the marker pins the link —
# refuse an explicit non-logit `link` instead of silently overriding it.
function _fit_gllvm(::OrdinalLogit, Y::AbstractMatrix; kwargs...)
    _check_ordinal_logit_link(kwargs)
    return _fit_ordinal_route(Y; kwargs...)
end
_fit_gllvm(::Gamma,    Y::AbstractMatrix; kwargs...) = fit_gamma_gllvm(Y; kwargs...)
_fit_gllvm(::Exponential, Y::AbstractMatrix; kwargs...) = fit_exponential_gllvm(Y; kwargs...)
_fit_gllvm(::TweedieED, Y::AbstractMatrix; kwargs...) = fit_tweedie_gllvm(Y; kwargs...)
# `StudentTFamily` carries the degrees-of-freedom policy: numeric ν is fixed;
# nothing requests estimation. This model control travels on
# the family instance (as `ZIB`'s trials count does) and is forwarded as `nu`. A
# separate `nu` keyword would silently win over the marker (Julia resolves a
# duplicated keyword in favour of the splatted one), so it is rejected rather than
# left to contradict `family` in silence. The marker's `σ` is a tag payload: the
# scale is always estimated, seeded only by `σ_init`.
function _fit_gllvm(family::StudentTFamily, Y::AbstractMatrix; kwargs...)
    haskey(kwargs, :nu) && throw(ArgumentError(
        "fit_gllvm: the Student-t degrees of freedom travels on the family marker — " *
        "pass family = StudentTFamily($(kwargs[:nu])) rather than a separate nu keyword"))
    return fit_studentt_gllvm(Y; nu = family.ν, kwargs...)
end
# Delta markers are tag-payload markers: σ / α are always estimated by the named
# fitters and are never read from the family instance (same pattern as NB1(φ)).
# The coerce block above already turns a `nothing` disp_group into `:species`
# before either Delta family reaches this dispatch via `fit_gllvm`, so this
# default only matters for a direct `_fit_gllvm` call; kept in sync with the
# named fitters' own `:species` default (`accept delta dispersion A`, 2026-09-24).
_fit_gllvm(::DeltaLogNormal, Y::AbstractMatrix; disp_group = :species, kwargs...) =
    fit_delta_lognormal_gllvm(Y; disp_group = disp_group, kwargs...)
# `aghq` / `aghq_control` are peeled here so the Laplace fitter's keyword set is
# untouched; `aghq = false` (default) is exactly the previous call.
function _fit_delta_gamma_route(Y::AbstractMatrix; disp_group = :species, aghq = false,
        aghq_control = (;), kwargs...)
    _aghq_request(aghq) === :off &&
        return fit_delta_gamma_gllvm(Y; disp_group = disp_group, kwargs...)
    return fit_delta_gamma_gllvm_aghq(Y; disp_group = disp_group, aghq = aghq,
                                      aghq_control = aghq_control, kwargs...)
end
_fit_gllvm(::DeltaGamma, Y::AbstractMatrix; kwargs...) = _fit_delta_gamma_route(Y; kwargs...)
_fit_gllvm(::GeneralizedPoisson1, Y::AbstractMatrix; kwargs...) = fit_gp1_gllvm(Y; kwargs...)
_fit_gllvm(::ZIPoisson, Y::AbstractMatrix; kwargs...) = fit_zip_gllvm(Y; kwargs...)
_fit_gllvm(::ZINegBin, Y::AbstractMatrix; kwargs...) = fit_zinb_gllvm(Y; kwargs...)
# `ZIB` is not a zero-arg marker: the shared scalar trials count travels on the
# family instance (`ZIB(N)`), so it is forwarded here rather than taken as a kwarg.
_fit_gllvm(family::ZIB, Y::AbstractMatrix; kwargs...) =
    fit_zib_gllvm(Y; N = family.N, kwargs...)
# Empty two-part marker (same shape as `ZIPoisson`): no payload to forward.
_fit_gllvm(::HurdlePoisson, Y::AbstractMatrix; kwargs...) =
    fit_hurdle_poisson_gllvm(Y; kwargs...)
# Hurdle-NB marker is a tag-payload marker: r is always estimated by the
# named fitter and is never read from the family instance (same pattern as
# COMPoisson(ν) / DeltaGamma(α); opposite of StudentTFamily(ν)).
_fit_gllvm(::HurdleNB, Y::AbstractMatrix; kwargs...) =
    fit_hurdle_nb_gllvm(Y; kwargs...)
# Beta-hurdle marker is a tag-payload marker: φ is always estimated by the
# named fitter and is never read from the family instance (same pattern as
# HurdleNB(r) / COMPoisson(ν); opposite of StudentTFamily(ν)).
_fit_gllvm(::BetaHurdle, Y::AbstractMatrix; kwargs...) =
    fit_beta_hurdle_gllvm(Y; kwargs...)
# COM-Poisson marker is a tag-payload marker: ν is always estimated by the
# named fitter and is never read from the family instance (same pattern as
# NB1(φ) / DeltaGamma(α); opposite of StudentTFamily(ν), which is structural).
_fit_gllvm(::COMPoisson, Y::AbstractMatrix; kwargs...) =
    fit_compoisson_gllvm(Y; kwargs...)
# Ordered-beta marker is a three-field tag-payload marker: c0, c1, and φ are
# always estimated by the named fitter and are never read from the family
# instance (same pattern as COMPoisson(ν) / BetaHurdle(φ); opposite of
# StudentTFamily(ν) and of Ordinal's τ₁ = 0 pin).
_fit_gllvm(::OrderedBeta, Y::AbstractMatrix; kwargs...) =
    fit_ordered_beta_gllvm(Y; kwargs...)
_fit_gllvm(::Multinomial, Y::AbstractMatrix; kwargs...) =
    fit_multinomial_gllvm(Y; kwargs...)

# No `_fit_gllvm(::NB1, …)` / `_fit_gllvm(::BetaBinom, …)` arms: the per-trait
# coerce above always sets `disp_group`, so both reach `_fit_gllvm_grouped`
# instead. A bare arm here would be unreachable and would advertise the shared-φ
# estimand, which is available only through the named `fit_nb1_gllvm` /
# `fit_beta_binomial_gllvm`.

# Clear error for families not yet implemented.
_fit_gllvm(family, Y::AbstractMatrix; kwargs...) = throw(ArgumentError(
    "fit_gllvm: family $(nameof(typeof(family))) is not implemented yet " *
    "(available: Normal, Binomial, Poisson, TruncatedPoisson, CensoredPoisson, TruncatedNegBin2, TruncatedNegBin1, Lognormal, Multinomial, NegativeBinomial, NB1, Beta, BetaBinom, Ordinal, Gamma, Exponential, TweedieED, StudentTFamily, DeltaLogNormal, DeltaGamma, HurdlePoisson, HurdleNB, BetaHurdle, COMPoisson, OrderedBeta, GeneralizedPoisson1, ZIPoisson, ZINegBin, ZIB)"))

# --- grouped-dispersion routing keyed on the family marker. ------------------
function _fit_gllvm_grouped(::TruncatedNegBin2, Y::AbstractMatrix; group, kwargs...)
    p = size(Y, 1)
    length(group) == p || throw(ArgumentError(
        "fit_gllvm: TruncatedNegBin2 needs one dispersion group ID per trait (length $p)"))
    all(>(0), group) || throw(ArgumentError(
        "fit_gllvm: TruncatedNegBin2 dispersion group IDs must be positive"))
    length(unique(group)) == p || throw(ArgumentError(
        "fit_gllvm: TruncatedNegBin2 supports only distinct per-trait dispersion groups; " *
        "use disp_group = :species, or omit disp_group for shared dispersion"))
    return fit_truncated_nbinom2_gllvm_pertrait(Y; kwargs...)
end

# `aghq` / `aghq_control` are peeled here so the Laplace fitter's keyword set is
# untouched; `aghq = false` (default) is exactly the previous call.
function _fit_gllvm_grouped(::NegativeBinomial, Y::AbstractMatrix; aghq = false,
        aghq_control = (;), kwargs...)
    _aghq_request(aghq) === :off && return fit_nb_gllvm_grouped(Y; kwargs...)
    get(kwargs, :n_init, 1) > 1 && throw(ArgumentError(
        "fit_gllvm: n_init > 1 is not available with aghq; use aghq_control=(multistart=true,)"))
    return fit_nb_gllvm_grouped_aghq(Y; aghq = aghq, aghq_control = aghq_control, kwargs...)
end
_fit_gllvm_grouped(::Beta,  Y::AbstractMatrix; kwargs...) = fit_beta_gllvm_grouped(Y; kwargs...)
_fit_gllvm_grouped(::Gamma, Y::AbstractMatrix; kwargs...) = fit_gamma_gllvm_grouped(Y; kwargs...)
_fit_gllvm_grouped(::NB1,   Y::AbstractMatrix; kwargs...) = fit_nb1_gllvm_grouped(Y; kwargs...)
# `aghq` / `aghq_control` are peeled here so the Laplace fitter's keyword set is
# untouched; `aghq = false` (default) is exactly the previous call.
function _fit_gllvm_grouped(::TweedieED, Y::AbstractMatrix; aghq = false,
        aghq_control = (;), kwargs...)
    _aghq_request(aghq) === :off && return fit_tweedie_gllvm_grouped(Y; kwargs...)
    return fit_tweedie_gllvm_grouped_aghq(Y; aghq = aghq, aghq_control = aghq_control, kwargs...)
end
# `fit_studentt_gllvm` has two scale layouts only: one shared σ, or one σ per trait.
# The front door turns `disp_group = :species` into `group = 1:p`; any other vector that
# reaches here asks for scales shared within groups of traits, which no Student-t fitter
# provides. It used to be dropped and fitted as one σ per trait, with no message.
function _fit_gllvm_grouped(family::StudentTFamily, Y::AbstractMatrix; group = nothing, kwargs...)
    if group !== nothing
        p = size(Y, 1)
        length(group) == p || throw(ArgumentError(
            "fit_gllvm: disp_group must have one entry per trait (p = $p); got length $(length(group))"))
        allunique(group) || throw(ArgumentError(
            "fit_gllvm: family StudentTFamily fits one shared scale (the default) or one " *
            "scale per trait (disp_group = :species). A disp_group vector that puts " *
            "several traits in one group is not supported for this family; got " *
            "$(length(unique(group))) groups for $p traits."))
    end
    return fit_studentt_gllvm(Y; nu = family.ν, disp_group = :species, kwargs...)
end

# Beta-binomial: the trial counts are required here, unlike in the named fitter.
# `fit_beta_binomial_gllvm_grouped` defaults `N === nothing` to all-ones, but at
# N = 1 the beta-binomial collapses to `Bernoulli(μ)` and φ is unidentifiable —
# the log-density is flat in φ to roundoff. Inheriting that default at a public
# entry point would hand back a per-trait φ vector the likelihood cannot inform,
# with no warning, so a missing `N` is an error naming the keyword. A scalar `N`
# is likewise rejected rather than broadcast: shaping data is the family file's
# job, not the dispatcher's.
function _fit_gllvm_grouped(::BetaBinom, Y::AbstractMatrix; N = nothing, kwargs...)
    p, n = size(Y)
    N === nothing && throw(ArgumentError(
        "fit_gllvm: family BetaBinom requires the trial counts `N` as a $(p)×$(n) " *
        "matrix (φ is unidentifiable at N = 1, so there is no safe default) — " *
        "call fit_gllvm(Y; family = BetaBinom(), K = …, N = N)"))
    N isa AbstractMatrix || throw(ArgumentError(
        "fit_gllvm: family BetaBinom needs `N` as a $(p)×$(n) matrix, got " *
        "$(typeof(N)); a scalar is not broadcast here — pass fill(N, $p, $n)"))
    return fit_beta_binomial_gllvm_grouped(Y; N = N, kwargs...)
end

# Families without a grouped-dispersion fitter.
_fit_gllvm_grouped(family, Y::AbstractMatrix; kwargs...) = throw(ArgumentError(
    "fit_gllvm: disp_group (grouped dispersion) is not supported for family " *
    "$(nameof(typeof(family))) — available: NegativeBinomial, Beta, Gamma, NB1, BetaBinom, Tweedie (TweedieED), StudentTFamily, TruncatedNegBin2 (per-trait only)"))
