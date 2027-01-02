# Confidence intervals for the non-Gaussian (Laplace) family fitters.
#
# The Gaussian path (src/confint.jl / confint_profile.jl / confint_bootstrap.jl)
# is tightly coupled to GllvmFit and the legacy θ_packed layout. The family
# fitters (Poisson / Binomial / NB / Beta / Gamma) each carry their own struct
# and a `[β; pack_lambda(Λ); (log-dispersion)]` working vector, so this file
# provides a SINGLE generic CI layer over a small per-family adapter, exposing
# all three R-style methods through one entry point:
#
#     confint(fit, Y; method = :wald | :profile | :bootstrap, ...)
#
# - :wald      — observed-information (finite-difference Hessian) → inv → SEs →
#                θ̂ ± z·SE, with an exp() back-transform for log-scale dispersion.
# - :profile   — invert the LRT: D(c) = 2(ℓ̂ − ℓ_p(c)) ~ χ²₁; bracket-then-bisect
#                each side (reuses `_profile_bisect_side` from confint_profile.jl).
# - :bootstrap — parametric: simulate Yᵇ ~ fitted model, refit, take percentiles.
#                Embarrassingly parallel — `parallel = true` runs the replicates
#                over `Threads.@threads`; each replicate seeds its own RNG
#                (`seed + b`) so results are independent of thread scheduling
#                (identical single- vs multi-core).
#
# The family fitters use finite-difference gradients (the Laplace inner
# mode-finder is not forward-AD-friendly), so the Hessian here is a
# central-difference one rather than ForwardDiff — consistent with how the
# fitters themselves are optimised.

using Distributions: Normal, Chisq, TDist, quantile
using Random: AbstractRNG, MersenneTwister, randn

# Families handled by this layer (single latent block, optional scalar dispersion).
const _FamilyFit = Union{PoissonFit, BinomialFit, NBFit, NB1Fit, GP1Fit, BetaFit, GammaFit, ExponentialFit,
                         TweedieFit, BetaBinomialFit, RowRandomFit, LognormalFit, TruncatedPoissonFit,
                         TruncatedNegBin2Fit, StudentTFit, CensoredPoissonFit}

# Two-part families ([βz; βc; pack_lambda(Λc); (log-dispersion)] layout).
const _TwoPartFit = Union{DeltaLogNormalFit, DeltaGammaFit, HurdlePoissonFit,
                          HurdleNBFit, ZIPFit, ZINBFit, ZIBFit, BetaHurdleFit}

# Everything the unified confint(fit, Y; method=…) entry accepts.
const _GroupedDispersionFit = Union{NBGroupedFit, NB1GroupedFit, BetaGroupedFit, GammaGroupedFit,
                                    BetaBinomialGroupedFit, TweedieGroupedFit, TweediePerTraitPowerFit}
const _GroupedDispersionCovFit = Union{NBGroupedCovFit, NB1GroupedCovFit, BetaGroupedCovFit, GammaGroupedCovFit,
                                       BetaBinomialGroupedCovFit}

const _CIFit = Union{_FamilyFit, _TwoPartFit, _GroupedDispersionFit, _GroupedDispersionCovFit,
                     OrdinalFit, OrdinalPerTraitFit, OrdinalPerTraitCovFit, MultinomialFit,
                     GllvmCovFit, ZIPCovFit, ZINBCovFit, OrderedBetaFit, QuadraticFit, RowEffectFit,
                     TruncatedNegBin2PerTraitFit, ZiFit,
                     MixedFamilyFit, COMPoissonFit, GaussianPerVarFit}

# Fit types whose `_family_ci` adapter has no `mask` keyword at all: it arrived in the
# adapter's `kwargs...` and was dropped, so `confint(fit, Y; mask = M)` returned the intervals
# of the all-cells objective with no message (a ZIP fit, p = 4, n = 60, five cells masked: the
# standard errors were equal to the unmasked ones to the last digit). The interval code has no
# mask route for these types, whether or not a fitter does (`fit_delta_gamma_gllvm_va` takes a
# mask and returns a `DeltaGammaFit`), so the keyword is refused as for the types that call
# `_ci_refuse_mask` themselves. A mask with no `false` entry still passes.
const _NoMaskKeywordCIFit = Union{LognormalFit, StudentTFit, RowRandomFit, DeltaLogNormalFit, DeltaGammaFit,
                                  BetaHurdleFit, QuadraticFit, HurdlePoissonFit, HurdleNBFit, ZIPFit,
                                  ZIPCovFit, ZINBFit, ZINBCovFit, ZIBFit, ZiFit, MultinomialFit}

# The `_CIFit` types whose likelihood always needs the design `X` again.
const _DesignCIFit = Union{_GroupedDispersionCovFit, OrdinalPerTraitCovFit, GllvmCovFit, ZIPCovFit,
                           ZINBCovFit}

# ---------------------------------------------------------------------------
# Per-family adapter. Bundles everything the generic routines need:
#   θ        — MLE working vector (matches the fitter's negll layout)
#   nll      — negative Laplace log-likelihood as a function of that vector
#   names    — term names in θ order
#   kinds    — :linear (β, Λ) or :log (a log-scale dispersion: r / φ / α)
#   simulate — rng -> Yᵇ (a fresh parametric draw from the fitted model)
#   refit    — Yᵇ -> working vector θ̂ᵇ (or `nothing` on refit failure)
#   boundary — per-parameter KNOWN-boundary flag (T14 F1, 2026-09-02): true at
#              positions carried over from a fit's own `dispersion_boundary`
#              (grouped NB2/NB1/Beta/Gamma). Defaults to all-`false` via the
#              6-arg constructor below, so every pre-existing `_FamilyCI(...)`
#              call site is unaffected.
#   grad     — optional exact ∇nll (θ -> vector, or `nothing` where it fails).
#              When set, the Wald Hessian is the central difference of this
#              gradient (2m gradient calls) instead of the O(m²)-call
#              `_fd_hessian` of `nll` (#552). `nothing` by default.
#   flat_size — per-parameter flag: true for a `log r` that the fitter also tests by its
#              curvature (ZINB, ZINB with covariates, hurdle NB). When its Wald SE is above
#              `NB2_SIZE_LOGSE_FLAT` the entry is treated as `boundary`. All-`false` by default.
# ---------------------------------------------------------------------------
struct _FamilyCI
    θ::Vector{Float64}
    nll::Function
    names::Vector{String}
    kinds::Vector{Symbol}
    simulate::Function
    refit::Function
    boundary::Vector{Bool}
    grad::Union{Nothing, Function}
    flat_size::Vector{Bool}
end

_FamilyCI(θ, nll, names, kinds, simulate, refit) =
    _FamilyCI(θ, nll, names, kinds, simulate, refit, falses(length(θ)))
_FamilyCI(θ, nll, names, kinds, simulate, refit, boundary) =
    _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary, nothing)
_FamilyCI(θ, nll, names, kinds, simulate, refit, boundary, grad) =
    _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary, grad, falses(length(θ)))

# Errors swallowed by the `catch` sites below (an objective that returns the 1e12 sentinel,
# a refit that returns `nothing`, a failed Hessian inverse). A bare `catch` swallowed
# InterruptException (Ctrl-C) and gave NaN intervals with no trace of the cause (#774).
# `_ci_swallowed(e)` is called first in every such `catch`: it rethrows an interrupt and
# otherwise records the error, so the public `confint*` entry points can report
# `first_error` and warn once. The log is module-level (the adapter closures have nowhere
# to carry it), so two `confint` calls running concurrently in different tasks share it.
mutable struct _CIErrorLog
    first::Union{Nothing, String}
    n::Int
end

const _CI_ERRLOG = Ref{Union{Nothing, _CIErrorLog}}(nothing)
const _CI_ERRLOCK = ReentrantLock()

@inline function _ci_swallowed(e)
    e isa InterruptException && rethrow()
    log = _CI_ERRLOG[]
    log === nothing && return nothing
    lock(_CI_ERRLOCK) do
        log.n += 1
        log.first === nothing && (log.first = sprint(showerror, e))
    end
    return nothing
end

# Run `f` with a fresh error log and return `(f(), log)`. Counts are passed up to an
# enclosing log, so a `confint*` entry point that calls another still reports every error.
function _ci_collect(f)
    log = _CIErrorLog(nothing, 0)
    prev = _CI_ERRLOG[]
    _CI_ERRLOG[] = log
    res = try
        f()
    finally
        _CI_ERRLOG[] = prev
        if prev !== nothing && log.n > 0
            lock(_CI_ERRLOCK) do
                prev.n += log.n
                prev.first === nothing && (prev.first = log.first)
            end
        end
    end
    return res, log
end

# Warn once per call when any evaluation errored. `what` names the entry point.
function _ci_warn_swallowed(log::_CIErrorLog, what::AbstractString)
    log.n > 0 || return nothing
    @warn "$what: $(log.n) evaluation(s) threw and were treated as failed (objective " *
          "sentinel 1e12, failed refit or failed inverse); intervals may be NaN or " *
          "wider as a result. First error: $(log.first)"
    return nothing
end

# `confint*` result with the first swallowed error attached (`nothing` when none) and the
# one-per-call warning.
function _ci_finish(result::NamedTuple, log::_CIErrorLog, what::AbstractString)
    _ci_warn_swallowed(log, what)
    return merge(result, (first_error = log.first,))
end

# `confint_lv_effects` methods: a thin public wrapper around `_confint_lv_effects` so the
# whole body (Hessian, profile, bootstrap) runs under one error log.
function _ci_lv_effects(impl, fit, Y, X_lv; kwargs...)
    res, elog = _ci_collect(() -> impl(fit, Y, X_lv; kwargs...))
    return _ci_finish(res, elog, "confint_lv_effects")
end

@inline function _family_catch_or(f, barrier)
    try
        return f()
    catch e
        _ci_swallowed(e)
        return barrier
    end
end

# Shared GLM term names: β[t] for t in 1:p, then Λ[i,k] in pack_lambda order.
_glm_lin_names(p::Integer, K::Integer) =
    vcat(["beta[$t]" for t in 1:p], _confint_lambda_term_names("Lambda", p, K))

function _ci_mask(mask, Y::AbstractMatrix)
    mask === nothing && return nothing
    M = Matrix{Bool}(mask)
    size(M) == size(Y) || throw(ArgumentError(
        "confint mask must have size $(size(Y)); got $(size(M))"))
    all(M) && return nothing
    any(M) || throw(ArgumentError("confint mask has no observed cells"))
    return M
end

# Response for an adapter whose fitter ignores masked cells: the cells `M` marks unobserved
# are replaced by `placeholder` BEFORE any integer conversion or objective call, so the value
# held there (a `NaN`, say) never decides whether `confint` runs (the fitters drop those cells
# the same way, `_sanitize_unobserved`). `placeholder` must be valid for the family (1 for the
# zero-truncated counts, 0 for the other counts); the objective skips masked cells and never
# reads it. A `NaN` in an OBSERVED cell is left in place and still fails, as before (#730);
# `confint` marks `missing` cells unobserved first (`_ci_missing_as_mask`). With no
# mask the response is returned unchanged.
function _ci_fill_masked(Y::AbstractMatrix, M, placeholder::Real)
    M === nothing && return Y
    Yc = copy(Y)
    @inbounds for I in eachindex(Yc)
        M[I] || (Yc[I] = placeholder)
    end
    return Yc
end

_ci_count_matrix(Y::AbstractMatrix, M, placeholder::Integer = 1) =
    round.(Int, _ci_fill_masked(Y, M, placeholder))

# A fit made from a `Y` with `missing` cells, for the fit types whose adapter reads `mask`.
# The fitters read `missing` as unobserved (`_resolve_obs_mask`). The adapters did not: they
# passed `Y` on as it was, and `confint` / `stderror` / `vcov` stopped with a raw
# `MissingException` or `MethodError` from an `Int.(Y)` / `Float64.(Y)` (the grouped and
# truncated fits), or with the offset-mismatch message of `_check_ci_objective` (NB2,
# Exponential, generalised Poisson), although the same call with the cells marked by `mask`
# returned the intervals. The pair is resolved here once, before any adapter runs: the
# `missing` cells are unobserved, as in the fitters, whatever a `mask` given with them says
# (the two are intersected, so `mask = trues(p, n)` cannot bring a `missing` cell back), and
# those cells hold a placeholder inside the family's support that the masked objective never
# reads. A `Y` without `missing`
# is returned as it came, so every other call is unchanged. `PoissonFit` resolves `missing`
# in its own adapter and is not listed; the fit types without a mask route are not listed either.
const _MissingAsMaskCIFit = Union{BinomialFit, NBFit, NB1Fit, GP1Fit, BetaFit, GammaFit, ExponentialFit,
                                  TruncatedPoissonFit, TruncatedNegBin2Fit, TruncatedNegBin2PerTraitFit,
                                  NBGroupedFit, NB1GroupedFit, BetaGroupedFit, GammaGroupedFit,
                                  BetaBinomialGroupedFit, TweedieGroupedFit, TweediePerTraitPowerFit,
                                  NBGroupedCovFit, NB1GroupedCovFit, BetaGroupedCovFit, GammaGroupedCovFit,
                                  BetaBinomialGroupedCovFit, CensoredPoissonFit}

_ci_missing_placeholder(::Union{TruncatedPoissonFit, TruncatedNegBin2Fit, TruncatedNegBin2PerTraitFit}) = 1
_ci_missing_placeholder(::Union{BetaFit, BetaGroupedFit, BetaGroupedCovFit}) = 0.5
_ci_missing_placeholder(::Union{GammaFit, GammaGroupedFit, GammaGroupedCovFit, ExponentialFit,
                                TweedieGroupedFit, TweediePerTraitPowerFit}) = 1.0
_ci_missing_placeholder(fit) = 0

function _ci_missing_as_mask(fit, Y::AbstractMatrix, mask)
    fit isa _MissingAsMaskCIFit || return Y, mask
    (Missing <: eltype(Y) && any(ismissing, Y)) || return Y, mask
    M = Matrix{Bool}(observed_mask(Y))
    if mask !== nothing
        size(mask) == size(Y) || throw(ArgumentError(
            "confint mask must have size $(size(Y)); got $(size(mask))"))
        M .&= Matrix{Bool}(mask)
    end
    any(M) || throw(ArgumentError("confint: Y has no observed cell (every cell is `missing` or masked out)"))
    return _sanitize_unobserved(Y, M, _ci_missing_placeholder(fit)), M
end

# Fit types whose `_family_ci` adapter builds its objective, simulator and refit from the
# full `Y` and has no mask route. Silently ignoring a mask would return intervals for an
# objective other than the one that produced the masked fit (#775), so refuse it. An
# all-observed mask is the unmasked fit (`_ci_mask` returns `nothing`) and passes.
function _ci_refuse_mask(fit, mask, Y::AbstractMatrix)
    _ci_mask(mask, Y) === nothing && return nothing
    # Only `_MissingCellsCIFit` reads `missing` cells of `Y`; for the other types that advice
    # would end in another error.
    fit isa _MissingCellsCIFit && throw(ArgumentError(
        "confint: mask is not supported for $(nameof(typeof(fit))): its confidence-interval " *
        "adapter uses every cell of Y that is not `missing`, so the intervals would not be those of " *
        "the masked fit. Pass a Y with `missing` in the cells the mask leaves out, without the mask keyword."))
    throw(ArgumentError(
        "confint: mask is not supported for $(nameof(typeof(fit))): its confidence-interval " *
        "adapter uses every cell of Y, so the intervals would not be those of the masked fit. " *
        "Drop the mask keyword; intervals for a fit made with a mask are not available for this fit type."))
end

# Ordinal fits made from a `Y` with `missing` cells. The ordinal fitters read `missing` as
# unobserved (`_ordinal_resolve_integer_y`), but the adapters passed `Y` on as it was: the
# marginal threw on the first `missing`, the adapter's `catch` turned that into its 1e12
# sentinel, the finite-difference Hessian of a constant was all NaN, and `stderror` /
# `confint` returned NaN for every term with no message. The same `Y` is now resolved as
# the fitter resolves it: the observation mask comes from the `missing` cells, and those
# cells hold a valid placeholder level that the masked marginal never reads. A `Y` with no
# `missing` and no mask returns `(Y, nothing)`, so that call is unchanged. An explicit `mask`
# (the `mask` the fitter was given) is combined with the `missing` cells, so a fit made from
# a completed `Y` plus `mask = M` and one made from `Y` with `missing` at those cells are the
# same fit and get the same intervals.
function _ci_ordinal_missing(Y::AbstractMatrix, mask = nothing)
    Mx = _ci_mask(mask, Y)                       # explicit mask (`nothing` when all observed)
    if !any(ismissing, Y)
        Mx === nothing && return Y, nothing
        return _sanitize_unobserved(Y, Mx, 1), Mx
    end
    M = Matrix{Bool}(observed_mask(Y))
    Mx === nothing || (M .&= Mx)                 # explicit mask and `missing` cells combine
    any(M) || throw(ArgumentError("confint: every cell of Y is missing or masked"))
    return _sanitize_unobserved(Y, M, 1), M
end

# The same fault as `_ci_ordinal_missing` describes, in the six adapters that refuse an
# explicit `mask` (`_ci_refuse_mask`): `TweedieFit`, `BetaBinomialFit`, `OrderedBetaFit`,
# `RowEffectFit`, `GllvmCovFit` and `OrdinalPerTraitCovFit`. Their fitters read a `missing`
# cell of `Y` as unobserved and return a fit, but these adapters passed `Y` on as it was. The
# marginal threw on the first `missing`, the adapter's `catch` returned its 1e12 sentinel at
# every point, `_fd_hessian` reads that value as a failed evaluation, and `stderror` /
# `confint` / `vcov` returned NaN for every term with no message. The `missing` cells are
# resolved here as the fitter resolves them: they are unobserved, and hold `placeholder` (a
# value inside the family's support, which the masked marginal never reads). The mask goes to
# the marginal, so to the Wald Hessian and the profile, and to the bootstrap refits, which
# ignore the simulated values in those cells (`RowEffectFit` has no bootstrap). A refit on
# complete simulated data would give intervals that are too narrow. A `Y` with no `missing` cell
# returns `(Y, nothing)`, the arguments of the call as it was, so that call is unchanged. An
# explicit `mask` is still refused by `_ci_refuse_mask`.
function _ci_missing_cells(Y::AbstractMatrix, placeholder)
    (Missing <: eltype(Y) && any(ismissing, Y)) || return Y, nothing
    M = Matrix{Bool}(observed_mask(Y))
    any(M) || throw(ArgumentError("confint: every cell of Y is missing"))
    return _sanitize_unobserved(Y, M, placeholder), M
end

# The only unobserved cells the six adapters can honour are the `missing` cells of `Y`, and
# apart from `TweedieFit` their fits are not in `_OffsetCIFit`, so `_check_ci_objective` never
# compares the rebuilt objective with `fit.loglik` (it does for a `TweedieFit` with an offset,
# and then refuses before this check). A `Y` whose `missing` cells are not the cells the fit left out
# (a fit made with `mask` on top of `missing` cells, or a `Y` with more cells blanked than the
# fit saw) would get finite intervals that belong to another model. The same holds for a fit
# made with `mask` and a complete `Y`, so the comparison runs for every `Y`. It runs for the
# bootstrap too, whose refits leave out the `missing` cells of `Y`.
#
# A complete `Y` of a continuous response is the exception: a mismatch there warns and does not
# stop. A `Y` rounded after the fit (read back from a file, say) misses `_CI_OBJECTIVE_RTOL` as
# well, and its intervals are fine. Measured on 20 data sets each of Tweedie, ordered-beta and
# Beta and Gamma covariate fits (5 x 100), the limit passed 7 of 80 rounded to 3 significant
# digits and 78 of 80 rounded to 6. Counts, trials and categories have no rounding, so there a
# mismatch is always other data.
const _MissingCellsCIFit = Union{TweedieFit, BetaBinomialFit, OrderedBetaFit, RowEffectFit,
                                 GllvmCovFit, OrdinalPerTraitCovFit}

_ci_whole_response(fit) = true
_ci_whole_response(::Union{TweedieFit, OrderedBetaFit}) = false
_ci_whole_response(fit::Union{RowEffectFit, GllvmCovFit}) = !(fit.family isa Union{Beta, Gamma, Exponential})

function _ci_check_missing_cells(fit, ad, Y::AbstractMatrix)
    fit isa _MissingCellsCIFit || return nothing
    ll = fit.loglik
    isfinite(ll) || return nothing
    rebuilt = -ad.nll(ad.θ)
    _ci_reproduces(rebuilt, ll) && return nothing
    if !_ci_whole_response(fit) && !any(ismissing, Y)
        @warn "confint: Y does not reproduce the fit's log-likelihood ($(round(rebuilt; digits = 4)) " *
              "against $(round(ll; digits = 4))). A small difference is expected if Y was rounded after " *
              "the fit. If the fit left cells out with the `mask` keyword, the intervals are wrong: pass " *
              "a Y with `missing` in those cells."
        return nothing
    end
    throw(ArgumentError(
        "confint: the objective rebuilt from Y (any `missing` cell read as unobserved) at the fitted " *
        "values gives log-likelihood $(round(rebuilt; digits = 4)), but the fit reports " *
        "$(round(ll; digits = 4)), so intervals computed on it would belong to a different " *
        "model. Pass the Y (and N, X) the fit was made from. If the fit left cells out with the " *
        "`mask` keyword, pass a Y with `missing` in those cells."))
end

# ---------------------------------------------------------------------------
# Offsets (known additive term in η = β + offset + Λz, e.g. log-exposure).
#
# `confint` rebuilds the objective from the data, exactly as it does for `mask`, `N` and
# `X`, so the same `offset` the fitter received must be passed again:
# `confint(fit, Y; offset = O)`. It does so even for fit types that keep their training
# offset in `fit.offset` for `predict` and `getLV`. The exceptions, which need no keyword,
# are `TweedieFit` (uses `fit.offset`), the AGHQ Poisson / binomial fits
# (`fit.integration`) and the Gaussian record route (`fit.integration.data`).
#
# That would still leave one silent failure, a fit made with an offset and a `confint`
# call that omits it (or passes another). `_check_ci_objective` closes it: the rebuilt
# objective must reproduce `fit.loglik` at the fitted values, which it does only for the
# objective the fit was made with. Otherwise it refuses.
#
# "The objective the fit was made with" is not always the one the adapter builds by default,
# and the check compares like with like. A variational fit (`fit_<family>_gllvm_va`) stores
# its ELBO in `loglik`, so it is compared with the variational objective (a variational
# fitter takes no offset, so only an offset-free call can be one). The Laplace curvature
# (`hessian = :observed` or `:fisher`) is part of the fit struct, so the adapter rebuilds the
# one the fit used and needs no separate comparison (#778 closed the last three types that did
# not record it).
# ---------------------------------------------------------------------------

# Fit types whose fitter takes an `offset` keyword (verified per fitter). For any other
# type an offset was never part of the fit, so a non-`nothing` offset is refused rather
# than ignored.
const _OffsetCIFit = Union{PoissonFit, BinomialFit, NBFit, NB1Fit, GP1Fit, BetaFit, GammaFit,
                           ExponentialFit, TruncatedPoissonFit, TruncatedNegBin2Fit,
                           TruncatedNegBin2PerTraitFit, CensoredPoissonFit,
                           NBGroupedFit, NB1GroupedFit,
                           BetaGroupedFit, GammaGroupedFit, TweedieGroupedFit,
                           TweediePerTraitPowerFit, DeltaLogNormalFit, DeltaGammaFit,
                           HurdlePoissonFit, HurdleNBFit, ZIPFit, ZINBFit, ZIBFit,
                           LognormalFit, MixedFamilyFit, TweedieFit}

# Offset column for unit `s` in a simulation (0 when there is no offset).
_ci_offcol(::Nothing, s::Integer) = 0.0
_ci_offcol(O::AbstractMatrix, s::Integer) = view(O, :, s)

# The same shapes `fit_gllvm` stretches to p×n: a real scalar, a p×n matrix, a 1×n or p×1
# matrix, a length-p vector (one per trait). A bare vector when p == n is ambiguous (one
# per trait or one per unit) and refused. Non-finite values are refused at observed cells.
function _ci_offset(offset, Y::AbstractMatrix, mask)
    offset === nothing && return nothing
    p, n = size(Y)
    O = nothing
    if offset isa Real
        isfinite(offset) || throw(ArgumentError(
            "confint: a scalar offset must be finite; got $offset"))
        O = fill(float(offset), p, n)
    elseif offset isa AbstractMatrix
        r, c = size(offset)
        if (r == p || r == 1) && (c == n || c == 1)
            O = Matrix{Float64}(r == p && c == n ? offset : repeat(offset, r == p ? 1 : p, c == n ? 1 : n))
        end
    elseif offset isa AbstractVector
        if p == n && length(offset) == p
            throw(ArgumentError(
                "confint: a bare length-$p offset vector is ambiguous when the number of traits " *
                "equals the number of units (p = n = $p). Pass reshape(o, 1, $n) for one offset " *
                "per unit, or reshape(o, $p, 1) for one per trait."))
        elseif length(offset) == p
            O = repeat(Vector{Float64}(offset), 1, n)
        end
    end
    O === nothing && throw(ArgumentError(
        "confint: offset must be the offset given to the fitter: a real scalar, a $(p)×$(n) " *
        "matrix (traits × units, the layout of Y), a $(p)×1 or 1×$(n) matrix, or a length-$(p) " *
        "vector (one per trait); got " *
        (offset isa AbstractArray ? "an array of size $(size(offset))" : "a value of type $(typeof(offset))") * "."))
    @inbounds for s in 1:n, t in 1:p
        (mask === nothing || mask[t, s]) && !isfinite(O[t, s]) && throw(ArgumentError(
            "confint: offset must be finite at every observed cell; got $(O[t, s]) at trait $t, unit $s."))
    end
    return O
end

# Whether `confint(fit, Y; method = :bootstrap)` has a route for this fit. `QuadraticFit`,
# `RowEffectFit` and `CensoredPoissonFit` have no simulator, and a Student-t fit with
# estimated ν is refused in `confint`.
_ci_has_bootstrap(fit) = !(fit isa Union{QuadraticFit, RowEffectFit, CensoredPoissonFit} ||
                           (fit isa StudentTFit && fit.estimated_nu))

# The adapter's objective must be computable at the fitted values. Every adapter wraps its
# marginal in a `try` and returns the barrier 1e12 when the marginal throws or is not finite,
# which is right inside an optimiser or a profile search but wrong at the estimates themselves:
# the finite-difference Hessian of a constant is all NaN, so `confint`, `stderror` and `vcov`
# returned NaN for every term with `pd_hessian = false` and no message. One way there is a `Y`
# with `missing` cells on a fit type whose adapter has no route for unobserved cells: the
# marginal throws on the first `missing`. (The adapters of `GllvmCovFit`, `RowEffectFit`,
# `OrdinalPerTraitCovFit`, `BetaBinomialFit`, `TweedieFit` and `OrderedBetaFit` have had that
# route since `_ci_missing_cells`.) It is refused here, with the count of `missing` cells when
# there are any.
# Wald and profile only: the bootstrap does not need the objective on `Y`. (For the six
# `_MissingCellsCIFit` types `_ci_check_missing_cells` evaluates it for every method.)
function _ci_require_objective(fit, ad::_FamilyCI, Y::AbstractMatrix)
    v = try
        ad.nll(ad.θ)
    catch e
        e isa InterruptException && rethrow()
        NaN
    end
    (isfinite(v) && v != 1e12) && return nothing
    T = nameof(typeof(fit))
    nmiss = Missing <: eltype(Y) ? count(ismissing, Y) : 0
    nmiss > 0 && throw(ArgumentError(
        "confint: Y has $nmiss `missing` cell(s), and the interval code for $T has no route for " *
        "unobserved cells, so the log-likelihood of the fit cannot be evaluated and every standard " *
        "error would be NaN. Wald and profile intervals for a fit made from a Y with missing cells " *
        "are not available for this fit type." *
        (_ci_has_bootstrap(fit) ?
         " method = :bootstrap still works; the data sets it simulates have no missing cells." : "")))
    throw(ArgumentError(
        "confint: the log-likelihood of this $T cannot be evaluated at the fitted values on the " *
        "data given (the marginal threw or was not finite), so every standard error would be NaN. " *
        "Pass the Y (and N, X, offset, mask) the fit was made from."))
end

# The objective `ad` rebuilds must be the fit's own. At the fitted values it reproduces the
# fit's log-likelihood only if the same data and the same offset went in; a fit made with
# an offset, checked without it (or with another), is off by tens of log-likelihood units
# (Poisson, p = 5, n = 80, offset 0.5 * randn: 45 to 130 over 30 seeds), far beyond the
# optimiser and mode-search noise this tolerance allows for. AGHQ fits are not compared
# here: their log-likelihood is another integral, and the AGHQ route already checks its
# stored input digest.
const _CI_OBJECTIVE_RTOL = 1e-5

# Fit types with a variational fitter (`fit_<family>_gllvm_va`): the ELBO it maximises is
# what `fit.loglik` holds, and the fitter takes no offset.
const _VACIFit = Union{PoissonFit, NBFit, BinomialFit, BetaFit, GammaFit, ExponentialFit, DeltaGammaFit}

# Beta-binomial fits: the trial counts `N` are data the fit does not store, and the adapters
# default them to one trial per cell. These types take no offset, so `_check_ci_objective`
# does not run for them, and nothing looked at `N`: omitting it on a fit made with `N = 10`
# put every `y > 1` outside its support, and a matrix of the wrong size was read out of
# bounds inside the objective's `try`; both came back as the failure sentinel, hence all-NaN
# standard errors and bounds with `pd_hessian = false` and no message. Checked here, at
# observed cells only (a masked cell may hold anything).
const _TrialsCIFit = Union{BetaBinomialFit, BetaBinomialGroupedFit, BetaBinomialGroupedCovFit}

function _ci_check_trials(N, Y::AbstractMatrix, M)
    p, n = size(Y)
    N === nothing || size(N) == (p, n) || throw(ArgumentError(
        "confint: N must be the $(p)×$(n) matrix of trial counts given to the fitter (the layout of Y); " *
        "got an array of size $(size(N))."))
    @inbounds for s in 1:n, t in 1:p
        (M === nothing || M[t, s]) || continue
        y = Y[t, s]; m = N === nothing ? 1 : N[t, s]
        (y isa Real && m isa Real && y > m) || continue
        throw(ArgumentError(N === nothing ?
            "confint: Y[$t, $s] = $y exceeds one trial, the default when `N` is not passed. A " *
            "beta-binomial fit does not store its trial counts: pass the `N` given to the fitter, " *
            "confint(fit, Y; N = N)." :
            "confint: Y[$t, $s] = $y exceeds N[$t, $s] = $m. `N` must be the trial counts the fit " *
            "was made with."))
    end
    return nothing
end

_ci_reproduces(rebuilt::Real, ll::Real) =
    isfinite(rebuilt) && abs(rebuilt - ll) <= _CI_OBJECTIVE_RTOL * max(1.0, abs(ll))

# Beta fits with a link other than logit and Gamma fits with a link other than log:
# `fit_beta_gllvm` / `fit_gamma_gllvm` optimise the default-link objective (their marginal
# call carries no `link`), so the fit's own objective cannot be rebuilt from its `link`.
# Known issue, tracked outside this file; refused rather than computed on the wrong objective.
_ci_nondefault_link(fit) = (fit isa BetaFit && !(fit.link isa LogitLink)) ||
                           (fit isa GammaFit && !(fit.link isa LogLink))

# `alt(kind)` returns the log-likelihood of another objective at the fitted values:
# `:va` (the variational one).
function _check_ci_objective(fit, ad::_FamilyCI, Y::AbstractMatrix, offset, objective::Symbol, alt)
    objective === :va && return nothing
    fit isa _OffsetCIFit || return nothing
    # A `TweedieFit` is checked only when an offset is involved. Without one, its unmasked
    # call on a fit made with a `mask` keeps working, as before the fitter took an offset.
    fit isa TweedieFit && offset === nothing && fit.offset === nothing && return nothing
    hasproperty(fit, :loglik) || return nothing
    ll = fit.loglik
    isfinite(ll) || return nothing
    rebuilt = -ad.nll(ad.θ)
    _ci_reproduces(rebuilt, ll) && return nothing
    # A variational fit: its `loglik` is the ELBO. It never had an offset, so only an
    # offset-free call can be one (a variational fit given an offset stays refused).
    offset === nothing && fit isa _VACIFit && _ci_reproduces(alt(:va), ll) && return nothing
    rr = round(rebuilt; digits = 4); lr = round(ll; digits = 4)
    if _ci_nondefault_link(fit)
        throw(ArgumentError(
            "confint: could not reproduce this fit's own objective: rebuilt from Y it gives " *
            "log-likelihood $rr at the fitted values, but the fit reports $lr. This is a known " *
            "issue with a non-default link on $(nameof(typeof(fit))) (the fitter and `confint` do not " *
            "build the same objective for it), so intervals would belong to a different model and " *
            "none are returned. A fit with the default link ($(fit isa BetaFit ? "LogitLink" : "LogLink")) " *
            "is not affected."))
    end
    given = offset !== nothing ? "the offset you passed" :
            fit isa TweedieFit && fit.offset !== nothing ? "the offset stored in the fit" : "no offset"
    throw(ArgumentError(
        "confint: the objective rebuilt from Y with $given gives log-likelihood $rr at the fitted " *
        "values, but the fit reports $lr, so intervals computed on it would belong to a different " *
        "model. Possible causes: the fit was made with an `offset` that was not passed " *
        "(confint(fit, Y; offset = O)), or with a different one; `N`, `X` or `mask` differ from " *
        "those used in the fit; the fit used another objective than the Laplace marginal rebuilt " *
        "here (a variational fit, or a fit object built by hand with a `hessian` field that is " *
        "not the curvature it was optimised with); the fit has a non-default `link` on a Beta or Gamma family (a known issue); or " *
        "`newton_maxiter` / `newton_tol` differ from the fit's."))
end

# `confint` on these fits takes the trial counts `N` and the design `X` from the call; it does
# not read the trial counts some of them store. The adapters below read both inside the
# objective's `try`, where a mistake cannot surface: an omitted `N` on a Binomial fit made
# with several trials puts every `y > 1` outside its support, and an `N` or `X` that is too
# small is read out of bounds. Both came back as the failure sentinel, hence all-NaN standard
# errors and bounds with `pd_hessian = false` and no message. A larger `N` or `X` did not
# fail: its leading p×n block was read, so it worked only if that block was the fitted data.
# All are checked up front. These fit types have no mask route (`_ci_refuse_mask`, or a
# fitter that refuses a mask), so every cell is observed.
function _ci_check_cov_trials(fit, N, Y::AbstractMatrix)
    fit.family isa Binomial || return nothing
    p, n = size(Y)
    N === nothing || size(N) == (p, n) || throw(ArgumentError(
        "confint: N must be the $(p)×$(n) matrix of trial counts given to the fitter (the layout of Y); " *
        "got an array of size $(size(N))."))
    @inbounds for s in 1:n, t in 1:p
        y = Y[t, s]; m = N === nothing ? 1 : N[t, s]
        (y isa Real && m isa Real && y > m) || continue
        throw(ArgumentError(N === nothing ?
            "confint: Y[$t, $s] = $y exceeds one trial, the default when `N` is not passed. A " *
            "confint on a Binomial $(nameof(typeof(fit))) does not take the trial counts from the " *
            "fit: pass the `N` given to the fitter, confint(fit, Y; N = N)." :
            "confint: Y[$t, $s] = $y exceeds N[$t, $s] = $m. `N` must be the trial counts the fit " *
            "was made with."))
    end
    return nothing
end

function _ci_check_design(fit, X::AbstractArray{<:Real, 3}, Y::AbstractMatrix, p::Integer)
    size(Y, 1) == p || throw(ArgumentError(
        "confint: Y has $(size(Y, 1)) rows but this $(nameof(typeof(fit))) has p = $p traits; pass the " *
        "response the fit was made with."))
    n = size(Y, 2)
    (size(X, 1) == p && size(X, 2) == n) || throw(ArgumentError(
        "confint: X must be the $(p)×$(n)×q design given to the fitter (traits × units × covariates, " *
        "matching Y); got an array of size $(size(X))."))
    return nothing
end

# --- Poisson ---------------------------------------------------------------
function _family_ci(fit::PoissonFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    objective::Symbol = :fit,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    fit.weights === nothing || throw(ArgumentError(
        "confint: this Poisson fit was weighted; a weighted objective is not an ordinary " *
        "likelihood, so likelihood-based intervals are not available (gllvmTMB likewise " *
        "asks for unit weights before likelihood inference). Refit without weights."))
    if _is_poisson_aghq(fit)
        objective in (:fit,:aghq) || throw(ArgumentError("AGHQ inference must use objective=:fit; Laplace/VA would change the estimator"))
        q,_=_poisson_aghq_problem(fit,Y;mask=mask,offset=offset,require_identity=true)
        i=fit.integration;p,K=size(fit.Λ);n=size(Y,2)
        theta=copy(fit.theta_packed);nll=t->q.objective(t,i.caches)
        draw=rng->_poisson_aghq_simulate(fit,n;rng=rng)
        refit=function(Yb)
            fb=try
                fit_poisson_gllvm(Yb;_poisson_aghq_refit_kwargs(fit)...,_warn_zero_columns=false)
            catch e
                _ci_swallowed(e)
                return nothing
            end
            return _is_poisson_aghq(fb) && fb.converged ? copy(fb.theta_packed) : nothing
        end
        return _FamilyCI(theta,nll,_glm_lin_names(p,K),fill(:linear,length(theta)),draw,refit)
    end
    objective===:fit && (objective=:laplace)
    fit.alpha_lv === nothing || throw(ArgumentError(
        "confint for fit_poisson_gllvm(...; X_lv=...) is not carried by confint(fit, Y); " *
        "use confint_lv_effects(fit, Y, X_lv) for Wald intervals on B_lv, " *
        "or extract_lv_effects(fit) for point estimates"))
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    Y, Mraw = _laplace_count_postfit(Y; mask = mask)
    M = _ci_mask(Mraw, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        v = try
            objective === :va ?
                -poisson_marginal_loglik_va(Y, Λ, β; maxiter = newton_maxiter, tol = newton_tol) :
                -poisson_marginal_loglik_laplace(Y, Λ, β, link; mask = M, offset = offset, hessian = fit.hessian,
                                                 maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = rng -> _glm_simulate_counts(rng, fit.β, fit.Λ, link, n, offset,
                                           (r, μ) -> Poisson(max(μ, 1e-12)))
    refit = function (Yb)
        # Refits are silent about all-zero columns: the user's own fit already warned, and simulated
        # data can grow new all-zero columns, which would each print a message per replicate.
        fb = try fit_poisson_gllvm(Yb; K = K, link = link, mask = M, offset = offset, hessian = fit.hessian,
                                   _warn_zero_columns = false, _laplace_audit = false) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ)), converged = fb.converged, loglik = fb.loglik)
    end
    return _FamilyCI(θ, nll, _glm_lin_names(p, K), fill(:linear, length(θ)), simulate, refit)
end

# --- Binomial --------------------------------------------------------------
# A loading-ridge fit is a penalised (MAP) estimate: the unpenalised objective used
# below is not stationary there, and a bootstrap refit without the ridge is a
# different estimator. Refuse rather than return intervals for neither.
function _binomial_ridge_ci_guard(fit::BinomialFit)
    isfinite(fit.loading_ridge) && throw(ArgumentError(
        "intervals are not available for a fit with a finite loading_ridge " *
        "(loading_ridge = $(fit.loading_ridge)); this fit is a penalised estimate. " *
        "select_lv and fit_gllvm with K omitted add this ridge to single-trial binary data " *
        "(binary_ridge = 2). The point estimates and the chosen K stand; for intervals, refit " *
        "at that K with loading_ridge = Inf and check that the fit is not a runaway."))
    # On this route `integration.penalised` is set only when a fixed-effect
    # prior was added outside the quadrature. Loading ridge with AGHQ is refused
    # before a fit exists, so the flag is not a ridge marker here.
    fit.integration !== nothing && fit.integration.penalised && throw(ArgumentError(
        "confint is not calibrated for a binomial AGHQ fit with fixed-effect priors; refit without priors for ordinary intervals"))
    return nothing
end
function _family_ci(fit::BinomialFit, Y::AbstractMatrix;
                    offset = nothing,
                    N::Union{Nothing, AbstractMatrix} = nothing,
                    mask = nothing,
                    objective::Symbol = :fit,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    _binomial_ridge_ci_guard(fit)
    if _is_binomial_aghq(fit)
        objective in (:fit,:aghq) || throw(ArgumentError("AGHQ inference must use objective=:fit; Laplace/VA would change the estimator"))
        q,_=_binomial_aghq_problem(fit,Y;N=N,mask=mask,offset=offset,require_identity=true)
        i=fit.integration;p,K=size(fit.Λ);n=size(Y,2)
        theta=copy(fit.theta_packed);nll=t->q.objective(t,i.caches)
        draw=rng->_binomial_aghq_simulate(fit,n;rng=rng)
        refit=function(Yb)
            fb=try
                fit_binomial_gllvm(Yb;_binomial_aghq_refit_kwargs(fit)...)
            catch e
                _ci_swallowed(e)
                return nothing
            end
            return _is_binomial_aghq(fb) && fb.converged ? copy(fb.theta_packed) : nothing
        end
        return _FamilyCI(theta,nll,_glm_lin_names(p,K),fill(:linear,length(theta)),draw,refit)
    end
    objective===:fit && (objective=:laplace)
    fit.alpha_lv === nothing || throw(ArgumentError(
        "confint for fit_binomial_gllvm(...; X_lv=...) is not carried by confint(fit, Y); " *
        "use confint_lv_effects(fit, Y, X_lv) for Wald intervals on B_lv, " *
        "or extract_lv_effects(fit) for point estimates"))
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    Nm = Matrix{Int}(_binomial_trials(fit, n, N, "confint"))
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        v = try
            objective === :va ?
                -binomial_marginal_loglik_va(Y, Nm, Λ, β; maxiter = newton_maxiter, tol = newton_tol) :
                -binomial_marginal_loglik_laplace(Y, Nm, Λ, β, link; mask = M, offset = offset, hessian = fit.hessian,
                                                  maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = clamp(linkinv(link, _clamp_eta(η[t])), 1e-12, 1 - 1e-12)
                Yb[t, s] = rand(rng, Binomial(Nm[t, s], μ))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_binomial_gllvm(Yb; K = K, link = link, N = Nm, mask = M, offset = offset, hessian = fit.hessian, _laplace_audit = false) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ)), converged = fb.converged, loglik = fb.loglik)
    end
    return _FamilyCI(θ, nll, _glm_lin_names(p, K), fill(:linear, length(θ)), simulate, refit)
end

# --- Negative binomial -----------------------------------------------------
# `upper_boundary` flags for an NB2 refit (#504; the #542 option-3 contract, see
# `_bootstrap_upper_boundary`): the last `nr` entries of `θ` are `log r`. Flag those past the
# upper end of `_dispersion_group_boundary` (`r > 1e6`, the Poisson limit, where the likelihood
# is flat in `r`), with the same comparison so the bootstrap and the grouped point-fit verdict
# agree. The lower boundary (`r < 1e-6`) is not flagged; such a refit is reported as not
# converged by the grouped fitters and is simply left out.
_nb_r_upper_boundary(θ::AbstractVector, nr::Integer) =
    [i > length(θ) - nr && exp(θ[i]) > 1e6 for i in eachindex(θ)]

# The same flags for a ZINB or hurdle NB refit, whose size `r` (the last entry) is tested by its
# curvature as well (`_nb2_size_logse`): `nll` is the objective on the data of that refit.
_nb2_flat_size_boundary(nll, θ::AbstractVector) =
    vcat(falses(length(θ) - 1), _nb2_size_logse(nll, θ) > NB2_SIZE_LOGSE_FLAT)

# Wald boundary flags for the covariate-route fits with one shared dispersion as the last
# parameter: true for an NB2 size at the Poisson limit, the case in which these fitters report
# `converged = false` (`_cov_disp_upper_verdict`). The other families are never flagged.
_cov_disp_boundary(fit, m::Integer) =
    vcat(falses(m - 1), _cov_nb2_at_poisson_limit(fit.family, fit.dispersion))

function _family_ci(fit::NBFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    objective::Symbol = :laplace,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    fit.alpha_lv === nothing || throw(ArgumentError(
        "confint for fit_nb_gllvm(...; X_lv=...) is not carried by confint(fit, Y); " *
        "use confint_lv_effects(fit, Y, X_lv) for Wald intervals on B_lv, " *
        "or extract_lv_effects(fit) for point estimates"))
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.r))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K); r = exp(θv[p + rr + 1])
        v = try
            objective === :va ?
                -nb_marginal_loglik_va(Y, Λ, β, r; maxiter = newton_maxiter, tol = newton_tol) :
                -nb_marginal_loglik_laplace(Y, Λ, β, r; link = link, mask = M, offset = offset, hessian = fit.hessian,
                                            maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = rng -> _glm_simulate_counts(rng, fit.β, fit.Λ, link, n, offset,
                                           (rg, μ) -> _nb2_draw_dist(fit.r, max(μ, 1e-12)))
    refit = function (Yb)
        fb = try fit_nb_gllvm(Yb; K = K, link = link, mask = M, offset = offset, hessian = fit.hessian) catch e; _ci_swallowed(e); return nothing end
        θb = vcat(fb.β, pack_lambda(fb.Λ), log(fb.r))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = _nb_r_upper_boundary(θb, 1))
    end
    names = vcat(_glm_lin_names(p, K), "r")
    kinds = vcat(fill(:linear, length(θ) - 1), :log)
    # T14 F1: an r at the Poisson limit (or the opposite end) is conditioned out of the
    # Wald Hessian, as for NBGroupedFit. Without the flag the outcome followed the sign of a
    # finite-difference curvature near zero: NaN with `boundary_terms` when it came out
    # negative, `pd_hessian = true` and the interval [0, Inf] when it came out positive.
    boundary = vcat(falses(length(θ) - 1), _dispersion_group_boundary([fit.r]))
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# --- Negative binomial type-1 (NB1, linear variance Var = μ(1+φ)) -----------
function _family_ci(fit::NB1Fit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    M = _ci_mask(mask, Y)
    Yn = _ci_fill_masked(Y, M, 0)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.φ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K); φ = exp(θv[p + rr + 1])
        v = try
            -nb1_marginal_loglik_laplace(Yn, Λ, β, φ; link = link, mask = M, offset = offset, hessian = fit.hessian,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = rng -> _glm_simulate_counts(rng, fit.β, fit.Λ, link, n, offset,
                                           (rg, μ) -> _nb1_draw_dist(fit.φ, max(μ, 1e-12)))
    refit = function (Yb)
        fb = try fit_nb1_gllvm(Yb; K = K, link = link, mask = M, offset = offset, hessian = fit.hessian) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log(fb.φ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_glm_lin_names(p, K), "phi")
    kinds = vcat(fill(:linear, length(θ) - 1), :log)
    # T14 F1, as for NB1GroupedFit: phi below 1e-6 is the Poisson limit (see the NB2 adapter).
    boundary = vcat(falses(length(θ) - 1), _dispersion_group_boundary([fit.φ]))
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# --- Generalized Poisson type-1 (GP-1, Var = μ(1+α μ)², signed dispersion α) ----
function _family_ci(fit::GP1Fit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ), fit.α)            # α packed RAW (signed, not log)
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K); α = θv[p + rr + 1]
        v = try
            -gp1_marginal_loglik_laplace(Y, Λ, β, α; link = link, mask = M, offset = offset, hessian = fit.hessian,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        fam = GeneralizedPoisson1(fit.α)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                Yb[t, s] = _rand_gp1(rng, fam, linkinv(link, _clamp_eta(link, η[t])))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_gp1_gllvm(Yb; K = K, link = link, mask = M, offset = offset, hessian = fit.hessian) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), fb.α), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_glm_lin_names(p, K), "alpha")
    kinds = fill(:linear, length(θ))                      # α is raw/linear, not log
    return _FamilyCI(θ, nll, names, kinds, simulate, refit)
end

# --- Beta ------------------------------------------------------------------
function _family_ci(fit::BetaFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    objective::Symbol = :laplace,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    fit.alpha_lv === nothing || throw(ArgumentError(
        "confint for fit_beta_gllvm(...; X_lv=...) is not carried by confint(fit, Y); " *
        "use confint_lv_effects(fit, Y, X_lv) for Wald intervals on B_lv, " *
        "or extract_lv_effects(fit) for point estimates"))
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.φ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K); φ = exp(θv[p + rr + 1])
        v = try
            objective === :va ?
                -beta_marginal_loglik_va(Y, Λ, β, φ; maxiter = newton_maxiter, tol = newton_tol) :
                -beta_marginal_loglik_laplace(Y, Λ, β, φ; link = link, mask = M, offset = offset, hessian = fit.hessian,
                                              maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n); φ = fit.φ
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = clamp(linkinv(link, _clamp_eta(η[t])), 1e-6, 1 - 1e-6)
                Yb[t, s] = clamp(rand(rng, Beta(μ * φ, (1 - μ) * φ)), 1e-6, 1 - 1e-6)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_beta_gllvm(Yb; K = K, link = link, mask = M, offset = offset, hessian = fit.hessian) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log(fb.φ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_glm_lin_names(p, K), "phi")
    kinds = vcat(fill(:linear, length(θ) - 1), :log)
    return _FamilyCI(θ, nll, names, kinds, simulate, refit)
end

# --- Gamma -----------------------------------------------------------------
function _family_ci(fit::GammaFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    objective::Symbol = :laplace,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    fit.alpha_lv === nothing || throw(ArgumentError(
        "confint for fit_gamma_gllvm(...; X_lv=...) is not carried by confint(fit, Y); " *
        "use confint_lv_effects(fit, Y, X_lv) for Wald intervals on B_lv, " *
        "or extract_lv_effects(fit) for point estimates"))
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.α))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K); α = exp(θv[p + rr + 1])
        v = try
            objective === :va ?
                -gamma_marginal_loglik_va(Y, Λ, β, α; maxiter = newton_maxiter, tol = newton_tol) :
                -gamma_marginal_loglik_laplace(Y, Λ, β, α; link = link, mask = M, offset = offset, hessian = fit.hessian,
                                               maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n); α = fit.α
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                Yb[t, s] = rand(rng, Gamma(α, μ / α))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_gamma_gllvm(Yb; K = K, link = link, mask = M, offset = offset, hessian = fit.hessian, _shape_limit = false) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log(fb.α)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_glm_lin_names(p, K), "alpha")
    kinds = vcat(fill(:linear, length(θ) - 1), :log)
    return _FamilyCI(θ, nll, names, kinds, simulate, refit)
end

# One-part lognormal: packing [β; pack(Λ); log σ]; closed-form y-scale NLL
# (`lognormal_marginal_loglik`). No public docstring — keeps Documenter
# `:missing_docs` clean (adapters are internal).
#
# `offset` is the fit's offset (p×n, or `nothing`): `log(y) = β + offset + Λz + ε`, so the
# objective is that of the offset-removed response `y · exp(−offset)`, whose own Jacobian
# term `Σ(log y − offset)` is brought back to the y scale by subtracting `Σ offset`. The
# parametric bootstrap draws with the offset and refits with it.
function _family_ci(fit::LognormalFit, Y::AbstractMatrix; offset = nothing, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.σ))
    Yo = offset === nothing ? Y : Y ./ exp.(offset)
    sumO = offset === nothing ? 0.0 : sum(offset)
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        σ = exp(θv[p + rr + 1])
        v = try
            -(lognormal_marginal_loglik(Yo, Λ, β, σ) - sumO)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        σ = fit.σ
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                Yb[t, s] = exp(η[t] + σ * randn(rng))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_lognormal_gllvm(Yb; K = K, offset = offset, _flag_limits = false) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log(fb.σ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_glm_lin_names(p, K), "sigma")
    kinds = vcat(fill(:linear, length(θ) - 1), :log)
    return _FamilyCI(θ, nll, names, kinds, simulate, refit)
end

# Student-t Wald packing matches fit_studentt_gllvm.
# Fixed ν: [β; pack(Λ); log σ…] with ν a plug-in.
# Estimated ν: the same block plus log(ν − 1), so the reported standard errors
# for β, Λ and σ are not conditional on an interior ν. ν itself is not reported
# (`_studentt_wald_sel`). A component with ν > 1e6 (the fitter's Gaussian-limit
# flag) is marked `boundary` and conditioned out: the joint Hessian is singular
# there, and inverting it poisons every other standard error.
function _family_ci(fit::StudentTFit, Y::AbstractMatrix;
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    link = fit.link; hess = fit.hessian
    shared = fit.disp_group === :shared
    ndisp = shared ? 1 : p
    logσ = shared ? [log(fit.σ)] : log.(fit.σ)
    estimated = fit.estimated_nu
    logν = estimated ? (fit.ν isa Real ? [log(float(fit.ν) - 1)] : log.(float.(fit.ν) .- 1)) : Float64[]
    θ = vcat(fit.β, pack_lambda(fit.Λ), logσ, logν)
    ν_flat = estimated ? ((fit.ν isa Real ? [fit.ν] : fit.ν) .> 1e6) : Bool[]
    boundary = vcat(falses(p + rr + ndisp), ν_flat)
    if estimated
        @warn "StudentTFit Wald CI: estimated ν is excluded from the reported intervals. Standard errors cover the fixed effects, loadings and scales; ν has no reported standard error. A component with ν > 1e6 is conditioned out of the Hessian (flat Gaussian limit). An interior ν stays in the curvature, so those standard errors are not conditional on it." maxlog=1
    end
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        σ = shared ? exp(θv[p + rr + 1]) : exp.(θv[(p + rr + 1):(p + rr + ndisp)])
        ν = if estimated
            shared ? (1.0 + exp(θv[p + rr + ndisp + 1])) :
                     (1.0 .+ exp.(θv[(p + rr + ndisp + 1):(p + rr + 2 * ndisp)]))
        else
            fit.ν
        end
        v = try
            -studentt_marginal_loglik_laplace(Y, Λ, β, σ; ν = ν, link = link,
                                              hessian = hess,
                                              maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = linkinv(link, _clamp_eta(link, η[t]))
                σ_t = shared ? fit.σ : fit.σ[t]
                ν_t = fit.ν isa Real ? fit.ν : fit.ν[t]
                Yb[t, s] = μ + σ_t * rand(rng, TDist(ν_t))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_studentt_gllvm(Yb; K = K, nu = estimated ? nothing : fit.ν,
                               link = link, hessian = hess,
                               disp_group = fit.disp_group)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        logσb = shared ? [log(fb.σ)] : log.(fb.σ)
        logνb = estimated ? (fb.ν isa Real ? [log(fb.ν - 1)] : log.(fb.ν .- 1)) : Float64[]
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), logσb, logνb), converged = fb.converged,
                loglik = fb.loglik)
    end
    σ_names = shared ? ["sigma"] : ["sigma[$t]" for t in 1:p]
    ν_names = estimated ? (shared ? ["nu"] : ["nu[$t]" for t in 1:ndisp]) : String[]
    names = vcat(_glm_lin_names(p, K), σ_names, ν_names)
    kinds = vcat(fill(:linear, p + rr), fill(:log, ndisp), fill(:linear, length(ν_names)))
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# Estimated ν is in the Wald curvature (so β / Λ / σ standard errors are not
# conditional on an interior ν) but is not a reported interval. Profile and
# bootstrap stay refused: those refits are a different inference claim.
function _studentt_wald_sel(fit, names::Vector{String}, sel::Vector{Int})
    (fit isa StudentTFit && fit.estimated_nu) || return sel
    kept = [i for i in sel if !startswith(names[i], "nu")]
    isempty(kept) && throw(ArgumentError(
        "StudentTFit Wald CI: estimated ν is excluded from the reported intervals " *
        "(no standard error is returned for ν). Select a fixed effect, loading or scale."))
    return kept
end

# Exact zero-truncated Poisson draw with no unbounded loop (#782). For μ ≥ 1 the
# zero mass e^-μ ≤ 0.37, so invert the CDF on the remaining (1 - e^-μ) mass; for
# μ < 1 (where 1 - e^-μ loses precision) walk the truncated pmf
# P(Y=k | Y≥1) = μ^k / (k! expm1(μ)) from k = 1 (tail beyond k = 64 is < 1e-80).
function _rand_truncpois(rng::AbstractRNG, μ::Real)
    μ = max(μ, 1e-12)
    if μ >= 1
        p0 = exp(-μ)
        u = min(p0 + rand(rng) * (1 - p0), prevfloat(1.0))
        return max(1, Int(quantile(Poisson(μ), u)))
    end
    u = rand(rng)
    pk = μ / expm1(μ)
    c = pk
    k = 1
    while c < u && k < 64
        k += 1
        pk *= μ / k
        c += pk
    end
    return k
end

# Zero-truncated Poisson: packing [β; pack(Λ)]; Laplace NLL via
# truncated_poisson_marginal_loglik_laplace. Bridge ci_method guard stays
# until after foreign #357.
function _family_ci(fit::TruncatedPoissonFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    M = _ci_mask(mask, Y)
    Yi = _ci_count_matrix(Y, M)
    θ = vcat(fit.β, pack_lambda(fit.Λ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        v = try
            -truncated_poisson_marginal_loglik_laplace(Yi, Λ, β, link;
                mask = M, offset = offset, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                Yb[t, s] = _rand_truncpois(rng, μ)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_truncated_poisson_gllvm(Yb; K = K, link = link, mask = M, offset = offset) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ)), converged = fb.converged, loglik = fb.loglik)
    end
    return _FamilyCI(θ, nll, _glm_lin_names(p, K), fill(:linear, length(θ)), simulate, refit)
end

# Right-censored Poisson: packing [β; pack(Λ)]; censor design is stored on the fit (`Yc`, `Nc`).
function _family_ci(fit::CensoredPoissonFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    fit.link isa LogLink || throw(ArgumentError(
        "confint for CensoredPoissonFit supports LogLink only (Identity lock on censored η-derivatives)"))
    p, K = size(fit.Λ); rr = rr_theta_len(p, K); link = fit.link
    size(Y) == size(fit.Yc) || throw(ArgumentError(
        "confint: Y must have size $(size(fit.Yc)); got $(size(Y))"))
    M = _ci_mask(mask, Y)
    Yc, Nc = fit.Yc, fit.Nc
    θ = vcat(fit.β, pack_lambda(fit.Λ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        v = _family_catch_or(1e12) do
            -censored_poisson_marginal_loglik_laplace(Yc, Nc, Λ, β, link;
                mask = M, offset = offset, maxiter = newton_maxiter, tol = newton_tol)
        end
        return isfinite(v) ? v : 1e12
    end
    # No bootstrap: only the limits of the censored cells are known, so a simulated data set
    # cannot be censored the way the observed one was. `_family_bootstrap` turns this
    # "not supported" error into an ArgumentError before the replicate loop.
    simulate = _ -> error(
        "confint: method = :bootstrap is not supported for CensoredPoissonFit: the censoring " *
        "limits of the uncensored cells are not known, so censored data cannot be simulated " *
        "from the fit. Use method = :wald or method = :profile.")
    return _FamilyCI(θ, nll, _glm_lin_names(p, K), fill(:linear, length(θ)), simulate, _ -> nothing)
end

# Zero-truncated NB2 (shared r): packing [β; pack(Λ); log r]. The curvature defaults to the
# one the fit recorded (`fit.hessian`), so a `hessian = :fisher` fit is rebuilt as such (#778).
# NOTE: this adapter has the same T14 F1 boundary gap as the per-trait one below
# had before pr-493's review (uses the 6-arg `_FamilyCI(...)`, so `boundary` is
# all-false): a shared `r` at the Poisson limit is not conditioned out of the
# joint Wald Hessian. Left unfixed here; tracked in #499.
function _family_ci(fit::TruncatedNegBin2Fit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    hessian::Symbol = fit.hessian,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    M = _ci_mask(mask, Y)
    Yi = _ci_count_matrix(Y, M)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.r))
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        r = exp(θv[p + rr + 1])
        v = try
            -truncated_nbinom2_marginal_loglik_laplace(Yi, Λ, β, r;
                link = link, mask = M, offset = offset, hessian = hessian,
                maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                Yb[t, s] = _rand_ztnb(rng, fit.r, μ)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_truncated_nbinom2_gllvm(Yb; K = K, link = link, mask = M, offset = offset, hessian = hessian)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log(fb.r)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_glm_lin_names(p, K), "r")
    kinds = vcat(fill(:linear, length(θ) - 1), :log)
    # T14 F1, as for the per-trait adapter below: an r at the Poisson limit is conditioned
    # out of the Wald Hessian instead of getting a meaningless finite SE.
    boundary = vcat(falses(p + rr), _dispersion_group_boundary([fit.r]))
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# Zero-truncated NB2 (per-trait r): packing [β; pack(Λ); log r_1 … log r_p].
# Twin of the shared-r `TruncatedNegBin2Fit` route above, but `r` is already a
# length-p vector on the fit — no group-index indirection is needed (twin
# `log_phi_truncnb2[t]`, matching gllvmTMB's default per-trait dispersion).
function _family_ci(fit::TruncatedNegBin2PerTraitFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    hessian::Symbol = fit.hessian,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    M = _ci_mask(mask, Y)
    Yi = _ci_count_matrix(Y, M)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(fit.r))
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        rvec = exp.(θv[(p + rr + 1):(p + rr + p)])
        v = try
            -truncated_nbinom2_pertrait_marginal_loglik_laplace(Yi, Λ, β, rvec;
                link = link, mask = M, offset = offset, hessian = hessian,
                maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                Yb[t, s] = _rand_ztnb(rng, fit.r[t], μ)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_truncated_nbinom2_gllvm_pertrait(Yb; K = K, link = link, mask = M, offset = offset, hessian = hessian)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log.(fb.r)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_glm_lin_names(p, K), ["r[$t]" for t in 1:p])
    kinds = vcat(fill(:linear, p + rr), fill(:log, p))
    # T14 F1: flag a per-trait r at the Poisson-limit boundary so it is conditioned
    # out of the joint Wald Hessian, same as the grouped NB2/NB1/Beta/Gamma adapters
    # above. Without this, a boundary trait's SE depends on where the optimizer
    # happened to stop (seed 62/n150: pd_hessian = true, upper bound = Inf; seed
    # 58/n120: the greedy eigen fallback catches it) instead of being conditioned
    # out consistently (pr-493 review).
    boundary = vcat(falses(p + rr), _dispersion_group_boundary(fit.r))
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# --- Grouped / per-trait dispersion bridge families -----------------------
_grouped_dispersion_names(p::Integer, K::Integer, parameter::AbstractString, G::Integer) =
    vcat(_glm_lin_names(p, K), ["$(parameter)[$g]" for g in 1:G])

function _family_ci(fit::NBGroupedFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.r_group)
    M = _ci_mask(mask, Y)
    Yi = _ci_count_matrix(Y, M, 0)   # masked cells never reach the objective; a NaN there must not throw
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(fit.r_group))
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        rg = exp.(θv[(p + rr + 1):(p + rr + G)])
        rvec = [rg[group[t]] for t in 1:p]
        v = try
            -nb_grouped_marginal_loglik_laplace(Yi, Λ, β, rvec; link = link,
                                                mask = M, offset = offset, hessian = fit.hessian,
                                                maxiter = newton_maxiter,
                                                tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                r = fit.r_group[group[t]]
                Yb[t, s] = rand(rng, NegativeBinomial(r, r / (r + μ)))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_nb_gllvm_grouped(Yb; K = K, group = group, link = link, mask = M, offset = offset, hessian = fit.hessian) catch e; _ci_swallowed(e); return nothing end
        θb = vcat(fb.β, pack_lambda(fb.Λ), log.(fb.r_group))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = _nb_r_upper_boundary(θb, length(fb.r_group)))
    end
    names = _grouped_dispersion_names(p, K, "r", G)
    kinds = vcat(fill(:linear, p + rr), fill(:log, G))
    boundary = vcat(falses(p + rr), fit.dispersion_boundary)   # T14 F1: trailing G entries are r[1..G]
    # Exact ∇nll for the Wald Hessian (#552); the fitter's no-covariate case (q = 0).
    X0 = zeros(p, n, 0)
    # Only a p×n offset (what the stored-offset route passes) is used; any other
    # form keeps the `_fd_hessian` route the objective above already handles.
    grad_ok = link isa LogLink && (offset === nothing ||
                                   (offset isa AbstractMatrix && size(offset) == (p, n)))
    O0 = offset === nothing ? nothing : offset
    grad = grad_ok ?
        (θv -> _nb_grouped_cov_negll_grad(Yi, X0, θv, p, 0, K, rr, G, group, link, M,
                                          fit.hessian, newton_maxiter, newton_tol;
                                          offset = O0)) : nothing
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary, grad)
end

function _family_ci(fit::NB1GroupedFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.φ)
    M = _ci_mask(mask, Y)
    Yi = _ci_count_matrix(Y, M, 0)   # masked cells never reach the objective; a NaN there must not throw
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(fit.φ))
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        φg = exp.(θv[(p + rr + 1):(p + rr + G)])
        φvec = [φg[group[t]] for t in 1:p]
        v = try
            -nb1_grouped_marginal_loglik_laplace(Yi, Λ, β, φvec; link = link,
                                                 mask = M, offset = offset, hessian = fit.hessian,
                                                 maxiter = newton_maxiter,
                                                 tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                φ = fit.φ[group[t]]
                Yb[t, s] = rand(rng, NegativeBinomial(μ / φ, 1 / (1 + φ)))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_nb1_gllvm_grouped(Yb; K = K, group = group, link = link, mask = M, offset = offset, hessian = fit.hessian) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log.(fb.φ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = _grouped_dispersion_names(p, K, "phi", G)
    kinds = vcat(fill(:linear, p + rr), fill(:log, G))
    boundary = vcat(falses(p + rr), fit.dispersion_boundary)   # T14 F1: trailing G entries are phi[1..G]
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

function _family_ci(fit::BetaGroupedFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.φ)
    # Not clamped here: the Beta grouped kernel clamps y at [1e-12, 1 - 1e-12] itself (gllvmTMB's
    # y_safe), so the objective the fitter optimised is rebuilt only if `Y` reaches it as given (#1155).
    Yf = Float64.(Y)
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(fit.φ))
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        φg = exp.(θv[(p + rr + 1):(p + rr + G)])
        φvec = [φg[group[t]] for t in 1:p]
        v = try
            -beta_grouped_marginal_loglik_laplace(Yf, Λ, β, φvec; link = link,
                                                  mask = M, offset = offset, hessian = fit.hessian,
                                                  maxiter = newton_maxiter,
                                                  tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = clamp(linkinv(link, _clamp_eta(η[t])), 1e-6, 1 - 1e-6)
                φ = fit.φ[group[t]]
                Yb[t, s] = clamp(rand(rng, Beta(μ * φ, (1 - μ) * φ)), 1e-6, 1 - 1e-6)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_beta_gllvm_grouped(Yb; K = K, group = group, link = link, mask = M, offset = offset, hessian = fit.hessian, _flag_runaway = false) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log.(fb.φ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = _grouped_dispersion_names(p, K, "phi", G)
    kinds = vcat(fill(:linear, p + rr), fill(:log, G))
    boundary = vcat(falses(p + rr), fit.dispersion_boundary)   # T14 F1: trailing G entries are phi[1..G]
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# --- Grouped dispersion + shared site-X (NB2 / Beta API B under X) ---------
function _family_ci(fit::NBGroupedCovFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    X === nothing && throw(ArgumentError(
        "confint on an NBGroupedCovFit needs the design `X`: confint(fit, Y; method=…, X=X)"))
    p, K = size(fit.Λ); n = size(Y, 2); q_full = length(fit.γ); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.r_group)
    Xfit, γ_free_idx = _slice_fixed_X(X, fit.γ_fixed)
    q = length(γ_free_idx)
    M = _ci_mask(mask, Y)
    Yi = _ci_count_matrix(Y, M, 0)   # masked cells never reach the objective; a NaN there must not throw
    γ_free = fit.γ[γ_free_idx]
    θ = vcat(fit.β, γ_free, pack_lambda(fit.Λ), log.(fit.r_group))
    nll = function (θv)
        β = θv[1:p]; γ = θv[(p + 1):(p + q)]
        Λ = unpack_lambda(θv[(p + q + 1):(p + q + rr)], p, K)
        rg = exp.(θv[(p + q + rr + 1):(p + q + rr + G)])
        rvec = [rg[group[t]] for t in 1:p]
        O = _build_offset(Xfit, γ)
        v = try
            -nb_grouped_marginal_loglik_laplace(Yi, Λ, β, rvec; link = link,
                                                mask = M, offset = O, hessian = fit.hessian,
                                                maxiter = newton_maxiter,
                                                tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        O = _build_offset(X, fit.γ)
        @inbounds for s in 1:n
            η = fit.β .+ view(O, :, s) .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                r = fit.r_group[group[t]]
                Yb[t, s] = rand(rng, NegativeBinomial(r, r / (r + μ)))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_nb_gllvm_grouped_cov(Yb; X = X, K = K, group = group, link = link,
                                     mask = M, γ_fixed = fit.γ_fixed, hessian = fit.hessian)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        θb = vcat(fb.β, fb.γ[γ_free_idx], pack_lambda(fb.Λ), log.(fb.r_group))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = _nb_r_upper_boundary(θb, length(fb.r_group)))
    end
    names = vcat(["beta[$t]" for t in 1:p], ["gamma[$k]" for k in γ_free_idx],
                 _confint_lambda_term_names("Lambda", p, K),
                 ["r[$g]" for g in 1:G])
    kinds = vcat(fill(:linear, p + q + rr), fill(:log, G))
    boundary = vcat(falses(p + q + rr), fit.dispersion_boundary)   # T14 F1
    # Exact ∇nll (the fitter's own gradient) for the Wald Hessian (#552).
    grad = link isa LogLink ?
        (θv -> _nb_grouped_cov_negll_grad(Yi, Xfit, θv, p, q, K, rr, G, group, link, M,
                                          fit.hessian, newton_maxiter, newton_tol)) : nothing
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary, grad)
end

function _family_ci(fit::NB1GroupedCovFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    X === nothing && throw(ArgumentError(
        "confint on an NB1GroupedCovFit needs the design `X`: confint(fit, Y; method=…, X=X)"))
    p, K = size(fit.Λ); n = size(Y, 2); q_full = length(fit.γ); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.φ)
    Xfit, γ_free_idx = _slice_fixed_X(X, fit.γ_fixed)
    q = length(γ_free_idx)
    M = _ci_mask(mask, Y)
    Yi = _ci_count_matrix(Y, M, 0)   # masked cells never reach the objective; a NaN there must not throw
    γ_free = fit.γ[γ_free_idx]
    θ = vcat(fit.β, γ_free, pack_lambda(fit.Λ), log.(fit.φ))
    nll = function (θv)
        β = θv[1:p]; γ = θv[(p + 1):(p + q)]
        Λ = unpack_lambda(θv[(p + q + 1):(p + q + rr)], p, K)
        φg = exp.(θv[(p + q + rr + 1):(p + q + rr + G)])
        φvec = [φg[group[t]] for t in 1:p]
        O = _build_offset(Xfit, γ)
        v = try
            -nb1_grouped_marginal_loglik_laplace(Yi, Λ, β, φvec; link = link,
                                                 mask = M, offset = O, hessian = fit.hessian,
                                                 maxiter = newton_maxiter,
                                                 tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        O = _build_offset(X, fit.γ)
        @inbounds for s in 1:n
            η = fit.β .+ view(O, :, s) .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                φ = fit.φ[group[t]]
                Yb[t, s] = rand(rng, NegativeBinomial(μ / φ, 1 / (1 + φ)))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_nb1_gllvm_grouped_cov(Yb; X = X, K = K, group = group, link = link,
                                      mask = M, γ_fixed = fit.γ_fixed, hessian = fit.hessian)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        return (θ = vcat(fb.β, fb.γ[γ_free_idx], pack_lambda(fb.Λ), log.(fb.φ)),
                converged = fb.converged, loglik = fb.loglik)
    end
    names = vcat(["beta[$t]" for t in 1:p], ["gamma[$k]" for k in γ_free_idx],
                 _confint_lambda_term_names("Lambda", p, K),
                 ["phi[$g]" for g in 1:G])
    kinds = vcat(fill(:linear, p + q + rr), fill(:log, G))
    boundary = vcat(falses(p + q + rr), fit.dispersion_boundary)   # T14 F1
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

function _family_ci(fit::BetaGroupedCovFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    X === nothing && throw(ArgumentError(
        "confint on a BetaGroupedCovFit needs the design `X`: confint(fit, Y; method=…, X=X)"))
    p, K = size(fit.Λ); n = size(Y, 2); q_full = length(fit.γ); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.φ)
    Xfit, γ_free_idx = _slice_fixed_X(X, fit.γ_fixed)
    q = length(γ_free_idx)
    # Not clamped here: the Beta grouped kernel clamps y at [1e-12, 1 - 1e-12] itself (gllvmTMB's
    # y_safe), so the objective the fitter optimised is rebuilt only if `Y` reaches it as given (#1155).
    Yf = Float64.(Y)
    M = _ci_mask(mask, Y)
    γ_free = fit.γ[γ_free_idx]
    θ = vcat(fit.β, γ_free, pack_lambda(fit.Λ), log.(fit.φ))
    nll = function (θv)
        β = θv[1:p]; γ = θv[(p + 1):(p + q)]
        Λ = unpack_lambda(θv[(p + q + 1):(p + q + rr)], p, K)
        φg = exp.(θv[(p + q + rr + 1):(p + q + rr + G)])
        φvec = [φg[group[t]] for t in 1:p]
        O = _build_offset(Xfit, γ)
        v = try
            -beta_grouped_marginal_loglik_laplace(Yf, Λ, β, φvec; link = link,
                                                  mask = M, offset = O, hessian = fit.hessian,
                                                  maxiter = newton_maxiter,
                                                  tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        O = _build_offset(X, fit.γ)
        @inbounds for s in 1:n
            η = fit.β .+ view(O, :, s) .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = clamp(linkinv(link, _clamp_eta(η[t])), 1e-6, 1 - 1e-6)
                φ = fit.φ[group[t]]
                Yb[t, s] = clamp(rand(rng, Beta(μ * φ, (1 - μ) * φ)), 1e-6, 1 - 1e-6)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_beta_gllvm_grouped_cov(Yb; X = X, K = K, group = group, link = link,
                                       mask = M, γ_fixed = fit.γ_fixed, hessian = fit.hessian,
                                       _flag_runaway = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        return (θ = vcat(fb.β, fb.γ[γ_free_idx], pack_lambda(fb.Λ), log.(fb.φ)),
                converged = fb.converged, loglik = fb.loglik)
    end
    names = vcat(["beta[$t]" for t in 1:p], ["gamma[$k]" for k in γ_free_idx],
                 _confint_lambda_term_names("Lambda", p, K),
                 ["phi[$g]" for g in 1:G])
    kinds = vcat(fill(:linear, p + q + rr), fill(:log, G))
    boundary = vcat(falses(p + q + rr), fit.dispersion_boundary)   # T14 F1
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# `upper_boundary` flags for a beta-binomial refit (#542, option 3): the last `nφ` entries of
# `θ` are `log φ`; flag those at or past the `_BB_PHI_STABLE` boundary, where the log-pmf is
# exactly Binomial and `φ` is not identified (see `_bootstrap_upper_boundary`).
_bb_phi_upper_boundary(θ::AbstractVector, nφ::Integer) =
    [i > length(θ) - nφ && θ[i] >= log(_BB_PHI_STABLE) for i in eachindex(θ)]

function _family_ci(fit::BetaBinomialGroupedFit, Y::AbstractMatrix;
                    N::Union{Nothing, AbstractMatrix} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.φ)
    Nm = N === nothing ? fill(1, p, n) : Matrix{Int}(N)
    M = _ci_mask(mask, Y)
    Yi = _ci_count_matrix(Y, M, 0)   # masked cells never reach the objective; a NaN there must not throw
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(fit.φ))
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        φg = exp.(θv[(p + rr + 1):(p + rr + G)])
        φvec = [φg[group[t]] for t in 1:p]
        v = try
            -betabinomial_grouped_marginal_loglik_laplace(Yi, Nm, Λ, β, φvec; link = link,
                                                          mask = M,
                                                          maxiter = newton_maxiter,
                                                          tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = clamp(linkinv(link, _clamp_eta(η[t])), 1e-12, 1 - 1e-12)
                φ = fit.φ[group[t]]
                pdraw = clamp(rand(rng, Beta(μ * φ, (1 - μ) * φ)), 1e-12, 1 - 1e-12)
                Yb[t, s] = rand(rng, Binomial(Nm[t, s], pdraw))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_beta_binomial_gllvm_grouped(Yb; K = K, N = Nm, group = group,
                                            link = link, mask = M, _warn_negative_weights = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        θb = vcat(fb.β, pack_lambda(fb.Λ), log.(fb.φ))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = _bb_phi_upper_boundary(θb, G))
    end
    names = _grouped_dispersion_names(p, K, "phi", G)
    kinds = vcat(fill(:linear, p + rr), fill(:log, G))
    return _FamilyCI(θ, nll, names, kinds, simulate, refit)
end

function _family_ci(fit::BetaBinomialGroupedCovFit, Y::AbstractMatrix;
                    N::Union{Nothing, AbstractMatrix} = nothing,
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    X === nothing && throw(ArgumentError(
        "confint on a BetaBinomialGroupedCovFit needs the design `X`: confint(fit, Y; method=…, X=X)"))
    p, K = size(fit.Λ); n = size(Y, 2); q_full = length(fit.γ); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.φ)
    Xfit, γ_free_idx = _slice_fixed_X(X, fit.γ_fixed)
    q = length(γ_free_idx)
    Nm = N === nothing ? fill(1, p, n) : Matrix{Int}(N)
    M = _ci_mask(mask, Y)
    Yi = _ci_count_matrix(Y, M, 0)   # masked cells never reach the objective; a NaN there must not throw
    γ_free = fit.γ[γ_free_idx]
    θ = vcat(fit.β, γ_free, pack_lambda(fit.Λ), log.(fit.φ))
    nll = function (θv)
        β = θv[1:p]; γ = θv[(p + 1):(p + q)]
        Λ = unpack_lambda(θv[(p + q + 1):(p + q + rr)], p, K)
        φg = exp.(θv[(p + q + rr + 1):(p + q + rr + G)])
        φvec = [φg[group[t]] for t in 1:p]
        O = _build_offset(Xfit, γ)
        v = try
            -betabinomial_grouped_marginal_loglik_laplace(Yi, Nm, Λ, β, φvec; link = link,
                                                          mask = M, offset = O,
                                                          maxiter = newton_maxiter,
                                                          tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        O = _build_offset(X, fit.γ)
        @inbounds for s in 1:n
            η = fit.β .+ view(O, :, s) .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = clamp(linkinv(link, _clamp_eta(η[t])), 1e-12, 1 - 1e-12)
                φ = fit.φ[group[t]]
                pdraw = clamp(rand(rng, Beta(μ * φ, (1 - μ) * φ)), 1e-12, 1 - 1e-12)
                Yb[t, s] = rand(rng, Binomial(Nm[t, s], pdraw))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_beta_binomial_gllvm_grouped_cov(Yb; X = X, K = K, N = Nm, group = group,
                                                link = link, mask = M, γ_fixed = fit.γ_fixed,
                                                _warn_negative_weights = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        θb = vcat(fb.β, fb.γ[γ_free_idx], pack_lambda(fb.Λ), log.(fb.φ))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = _bb_phi_upper_boundary(θb, G))
    end
    names = vcat(["beta[$t]" for t in 1:p], ["gamma[$k]" for k in γ_free_idx],
                 _confint_lambda_term_names("Lambda", p, K),
                 ["phi[$g]" for g in 1:G])
    kinds = vcat(fill(:linear, p + q + rr), fill(:log, G))
    return _FamilyCI(θ, nll, names, kinds, simulate, refit)
end

function _family_ci(fit::GammaGroupedFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.α)
    # Not floored here: the Gamma grouped kernel and fitter use `Y` as given (the fitter refuses y <= 0), so the
    # objective the fitter optimised is rebuilt only if `Y` reaches the kernel unchanged (refs #1155).
    Yf = Float64.(Y)
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(fit.α))
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        αg = exp.(θv[(p + rr + 1):(p + rr + G)])
        αvec = [αg[group[t]] for t in 1:p]
        v = try
            -gamma_grouped_marginal_loglik_laplace(Yf, Λ, β, αvec; link = link,
                                                   mask = M, offset = offset, hessian = fit.hessian,
                                                   maxiter = newton_maxiter,
                                                   tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                α = fit.α[group[t]]
                Yb[t, s] = rand(rng, Gamma(α, μ / α))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_gamma_gllvm_grouped(Yb; K = K, group = group, link = link, mask = M, offset = offset, hessian = fit.hessian, _flag_runaway = false) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log.(fb.α)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = _grouped_dispersion_names(p, K, "alpha", G)
    kinds = vcat(fill(:linear, p + rr), fill(:log, G))
    boundary = vcat(falses(p + rr), fit.dispersion_boundary)   # T14 F1
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

function _family_ci(fit::GammaGroupedCovFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    X === nothing && throw(ArgumentError(
        "confint on a GammaGroupedCovFit needs the design `X`: confint(fit, Y; method=…, X=X)"))
    p, K = size(fit.Λ); n = size(Y, 2); q_full = length(fit.γ); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.α)
    Xfit, γ_free_idx = _slice_fixed_X(X, fit.γ_fixed)
    q = length(γ_free_idx)
    # Not floored here: the Gamma grouped kernel and fitter use `Y` as given (the fitter refuses y <= 0), so the
    # objective the fitter optimised is rebuilt only if `Y` reaches the kernel unchanged (refs #1155).
    Yf = Float64.(Y)
    M = _ci_mask(mask, Y)
    γ_free = fit.γ[γ_free_idx]
    θ = vcat(fit.β, γ_free, pack_lambda(fit.Λ), log.(fit.α))
    nll = function (θv)
        β = θv[1:p]; γ = θv[(p + 1):(p + q)]
        Λ = unpack_lambda(θv[(p + q + 1):(p + q + rr)], p, K)
        αg = exp.(θv[(p + q + rr + 1):(p + q + rr + G)])
        αvec = [αg[group[t]] for t in 1:p]
        O = _build_offset(Xfit, γ)
        v = try
            -gamma_grouped_marginal_loglik_laplace(Yf, Λ, β, αvec; link = link,
                                                   mask = M, offset = O, hessian = fit.hessian,
                                                   maxiter = newton_maxiter,
                                                   tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        O = _build_offset(X, fit.γ)
        @inbounds for s in 1:n
            η = fit.β .+ view(O, :, s) .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                α = fit.α[group[t]]
                Yb[t, s] = rand(rng, Gamma(α, μ / α))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_gamma_gllvm_grouped_cov(Yb; X = X, K = K, group = group, link = link,
                                        mask = M, γ_fixed = fit.γ_fixed, hessian = fit.hessian,
                                        _flag_runaway = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        return (θ = vcat(fb.β, fb.γ[γ_free_idx], pack_lambda(fb.Λ), log.(fb.α)),
                converged = fb.converged, loglik = fb.loglik)
    end
    names = vcat(["beta[$t]" for t in 1:p], ["gamma[$k]" for k in γ_free_idx],
                 _confint_lambda_term_names("Lambda", p, K),
                 ["alpha[$g]" for g in 1:G])
    kinds = vcat(fill(:linear, p + q + rr), fill(:log, G))
    boundary = vcat(falses(p + q + rr), fit.dispersion_boundary)   # T14 F1
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# Compound Poisson–Gamma draw from a Tweedie (1 < p < 2) with mean μ, dispersion
# φ: N ~ Poisson(λ), λ = μ^{2-p}/(φ(2-p)); Y = Σᵢ Gammaᵢ(shape=(2-p)/(p-1),
# scale=φ(p-1)μ^{p-1}); N = 0 ⇒ exact zero (Dunn & Smyth 2005). No dedicated
# Tweedie sampler ships with the family pieces, so the bootstrap draws here.
function _rand_tweedie(rng::AbstractRNG, μ, φ, p)
    μ = max(float(μ), 1e-12)
    λ = μ^(2.0 - p) / (φ * (2.0 - p))
    N = rand(rng, Poisson(λ))
    N == 0 && return 0.0
    shape = (2.0 - p) / (p - 1.0)
    scale = φ * (p - 1.0) * μ^(p - 1.0)
    s = 0.0
    @inbounds for _ in 1:N
        s += rand(rng, Gamma(shape, scale))
    end
    return s
end

# --- Tweedie (compound Poisson–Gamma, power p ∈ (1,2) fixed at the fit) ------
# The fitter jointly estimates φ and the power p, but the CI layer profiles only
# the dispersion φ here (one log-scale term, like NB's r / Gamma's α); the power
# is held fixed at its fitted value `fit.p` throughout the Hessian / profile, so
# the working vector is [β; pack_lambda(Λ); log φ]. Bootstrap refits estimate it again.
function _family_ci(fit::TweedieFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    _ci_refuse_mask(fit, mask, Y)
    Y, M = _ci_missing_cells(Y, 0)   # `missing` cells are unobserved, as in the fitter
    # The fit stores the offset it was made with, so the keyword may be left out. An offset
    # that is passed is used, and `_check_ci_objective` refuses it when it is not the fit's.
    offset === nothing && (offset = fit.offset)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    pw = fit.p
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.φ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K); φ = exp(θv[p + rr + 1])
        v = try
            -tweedie_marginal_loglik_laplace(Y, Λ, β, φ, pw; link = link, hessian = fit.hessian,
                                             mask = M, offset = offset,
                                             maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n); φ = fit.φ
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                Yb[t, s] = _rand_tweedie(rng, μ, φ, pw)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_tweedie_gllvm(Yb; K = K, link = link, mask = M, offset = offset,
                                   hessian = fit.hessian) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log(fb.φ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_glm_lin_names(p, K), "phi")
    kinds = vcat(fill(:linear, length(θ) - 1), :log)
    return _FamilyCI(θ, nll, names, kinds, simulate, refit)
end

# --- Tweedie grouped dispersion (shared power held at fit; φ per group) -----
# Mirrors `TweedieFit`: the CI layer profiles only the group φ's on the log
# scale; `fit.power` is fixed for Hessian / profile (bootstrap refits estimate it again
# unless `fit.power_fixed`). Estimated
# shared power on the fitter is therefore treated as a plug-in (same contract
# as shared-φ Tweedie). `TweediePerTraitPowerFit` stays out of `_CIFit`.
function _family_ci(fit::TweedieGroupedFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.φ)
    pw = fit.power
    Yf = max.(Float64.(Y), 0.0)   # Tweedie allows exact zeros
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(fit.φ))
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        φg = exp.(θv[(p + rr + 1):(p + rr + G)])
        φvec = [φg[group[t]] for t in 1:p]
        v = try
            -tweedie_grouped_marginal_loglik_laplace(Yf, Λ, β, φvec, pw; link = link,
                                                     mask = M, offset = offset, hessian = fit.hessian,
                                                     maxiter = newton_maxiter,
                                                     tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                Yb[t, s] = _rand_tweedie(rng, μ, fit.φ[group[t]], pw)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            if fit.power_fixed
                fit_tweedie_gllvm_grouped(Yb; K = K, group = group, power = pw,
                                          link = link, mask = M, offset = offset, hessian = fit.hessian)
            else
                fit_tweedie_gllvm_grouped(Yb; K = K, group = group, power_group = :shared,
                                          link = link, mask = M, offset = offset, hessian = fit.hessian)
            end
        catch e
            _ci_swallowed(e)
            return nothing
        end
        fb isa TweedieGroupedFit || return nothing
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log.(fb.φ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = _grouped_dispersion_names(p, K, "phi", G)
    kinds = vcat(fill(:linear, p + rr), fill(:log, G))
    # No T14 `dispersion_boundary` field on TweedieGroupedFit yet — treat all φ free.
    boundary = falses(p + rr + G)
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# --- Tweedie per-trait estimated power (φ per group; power plug-in) --------
# Same contract as `TweedieGroupedFit`: profile only group φ on the log scale;
# each `fit.power[t]` is held fixed for Wald / profile; bootstrap refits estimate it again.
function _family_ci(fit::TweediePerTraitPowerFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    link = fit.link; group = collect(Int, fit.group); G = length(fit.φ)
    pw = collect(fit.power)
    Yf = max.(Float64.(Y), 0.0)
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(fit.φ))
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        φg = exp.(θv[(p + rr + 1):(p + rr + G)])
        φvec = [φg[group[t]] for t in 1:p]
        v = try
            -tweedie_grouped_marginal_loglik_laplace(Yf, Λ, β, φvec, pw; link = link,
                                                     mask = M, offset = offset, hessian = fit.hessian,
                                                     maxiter = newton_maxiter,
                                                     tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                μ = max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)
                Yb[t, s] = _rand_tweedie(rng, μ, fit.φ[group[t]], pw[t])
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_tweedie_gllvm_grouped(Yb; K = K, group = group, power_group = :species,
                                      link = link, mask = M, offset = offset, hessian = fit.hessian)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        fb isa TweediePerTraitPowerFit || return nothing
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), log.(fb.φ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = _grouped_dispersion_names(p, K, "phi", G)
    kinds = vcat(fill(:linear, p + rr), fill(:log, G))
    boundary = falses(p + rr + G)
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, boundary)
end

# --- Exponential (positive continuous, no dispersion) ----------------------
function _family_ci(fit::ExponentialFit, Y::AbstractMatrix;
                    offset = nothing,
                    mask = nothing,
                    objective::Symbol = :laplace,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    # The variational marginal is written for the log link only; at another link's
    # coefficients it is not this fit's likelihood.
    objective === :va && _va_require_canonical_link("confint(objective = :va)", link, LogLink())
    # It takes no offset either, so at coefficients fitted with one it is another model's.
    objective === :va && fit.offset !== nothing && throw(ArgumentError(
        "confint: objective = :va has no offset route (the variational marginal takes no offset), " *
        "and this ExponentialFit was made with an offset; use objective = :laplace with the offset"))
    M = _ci_mask(mask, Y)
    θ = vcat(fit.β, pack_lambda(fit.Λ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        v = try
            objective === :va ?
                -exponential_marginal_loglik_va(Y, Λ, β; maxiter = newton_maxiter, tol = newton_tol) :
                -exponential_marginal_loglik_laplace(Y, Λ, β; link = link, mask = M, offset = offset, hessian = fit.hessian, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                Yb[t, s] = rand(rng, Exponential(max(linkinv(link, _clamp_eta(link, η[t])), 1e-12)))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_exponential_gllvm(Yb; K = K, link = link, mask = M, offset = offset, hessian = fit.hessian) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    return _FamilyCI(θ, nll, _glm_lin_names(p, K), fill(:linear, length(θ)), simulate, refit)
end

# --- Beta-binomial (overdispersed binomial; one Beta-precision φ) -----------
# Working vector [β; pack_lambda(Λ); log φ] — the NB/Beta scalar-dispersion
# template. Like the Binomial CIs, the trial counts N are NOT stored in the fit,
# so they are taken as data through the `N` kwarg (default all-ones / Bernoulli-
# overdispersed) and threaded through the marginal, the bootstrap draw, and the
# refit exactly as families/binomial.jl threads them.
function _family_ci(fit::BetaBinomialFit, Y::AbstractMatrix;
                    N::Union{Nothing, AbstractMatrix} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    _ci_refuse_mask(fit, mask, Y)
    Y, M = _ci_missing_cells(Y, 0)   # `missing` cells are unobserved, as in the fitter
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); link = fit.link
    Nm = N === nothing ? fill(1, p, n) : Matrix{Int}(N)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.φ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K); φ = exp(θv[p + rr + 1])
        v = try
            -betabinomial_marginal_loglik_laplace(Y, Nm, Λ, β, φ; link = link, mask = M,
                                                  maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Int}(undef, p, n); φ = fit.φ
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = clamp(linkinv(link, _clamp_eta(η[t])), 1e-12, 1 - 1e-12)
                # beta-binomial draw: success prob ~ Beta(μφ, (1−μ)φ), then Binomial(N, ·).
                pdraw = clamp(rand(rng, Beta(μ * φ, (1 - μ) * φ)), 1e-12, 1 - 1e-12)
                Yb[t, s] = rand(rng, Binomial(Nm[t, s], pdraw))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_beta_binomial_gllvm(Yb; K = K, link = link, N = Nm, mask = M,
                                         _warn_negative_weights = false) catch e; _ci_swallowed(e); return nothing end
        θb = vcat(fb.β, pack_lambda(fb.Λ), log(fb.φ))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = _bb_phi_upper_boundary(θb, 1))
    end
    names = vcat(_glm_lin_names(p, K), "phi")
    kinds = vcat(fill(:linear, length(θ) - 1), :log)
    return _FamilyCI(θ, nll, names, kinds, simulate, refit)
end

# --- Random row effect (per-site random intercept σ_row, + family dispersion) ---
# Working vector [β; pack_lambda(Λ); log σ_row; (log-dispersion)] — `σ_row` is the
# row-effect SD on the log scale (it stays ≥ 0), and the underlying family's
# dispersion (NB `r` / Beta `φ` / Gamma `α`) is the optional trailing log-scale
# term, exactly as the fitter lays it out. The marginal is the augmented
# (K+1)-latent reparameterisation `Λ̃ = [Λ | σ_row·𝟙_p]`; the bootstrap draws
# z_s ~ N(0,I_K) and ρ_s ~ N(0, σ_row²) then the per-family response.
function _family_ci(fit::RowRandomFit, Y::AbstractMatrix;
                    N::Union{Nothing, AbstractMatrix} = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    lk = fit.link; fam0 = fit.family; hasd = _cov_has_disp(fam0)
    _ci_check_cov_trials(fit, N, Y)
    Nm = N === nothing ? fill(1, p, n) : N
    θ = hasd ? vcat(fit.β, pack_lambda(fit.Λ), log(fit.σ_row), log(fit.dispersion)) :
               vcat(fit.β, pack_lambda(fit.Λ), log(fit.σ_row))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        σ_row = exp(θv[p + rr + 1])
        disp = hasd ? exp(θv[p + rr + 2]) : NaN
        fam = _cov_family(fam0, disp)
        v = try
            -row_random_marginal_loglik_laplace(fam, Y, Nm, Λ, β, σ_row; link = lk,
                                                maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    simulate = function (rng)
        Yb = Matrix{Float64}(undef, p, n); fam = _cov_family(fam0, fit.dispersion)
        @inbounds for s in 1:n
            ρ = fit.σ_row * randn(rng)                       # per-site random intercept
            η = fit.β .+ ρ .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = linkinv(lk, _clamp_eta(lk, η[t]))
                Yb[t, s] = _cov_sample(fam, μ, Nm[t, s], rng)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_row_random_gllvm(Yb; family = fam0, K = K, link = lk,
                                 N = fam0 isa Binomial ? Nm : nothing, _flag_flat_size = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        θb = hasd ? vcat(fb.β, pack_lambda(fb.Λ), log(fb.σ_row), log(fb.dispersion)) :
                    vcat(fb.β, pack_lambda(fb.Λ), log(fb.σ_row))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = _nb_r_upper_boundary(θb, fam0 isa NegativeBinomial ? 1 : 0))
    end
    names = vcat(_glm_lin_names(p, K), "sigma_row")
    kinds = vcat(fill(:linear, p + rr), :log)
    if hasd
        push!(names, _cov_dispname(fam0)); push!(kinds, :log)
    end
    return _FamilyCI(θ, nll, names, kinds, simulate, refit, _cov_disp_boundary(fit, length(θ)))
end

# Count-family simulation (Poisson / NB share the loop; `make` builds the
# per-cell Distributions sampler from (rng, μ)).
function _glm_simulate_counts(rng::AbstractRNG, β::AbstractVector, Λ::AbstractMatrix,
                              link::Link, n::Integer, offset, make)
    p, K = size(Λ)
    Yb = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n
        η = β .+ Λ * randn(rng, K) .+ _ci_offcol(offset, s)
        for t in 1:p
            μ = linkinv(link, _clamp_eta(link, η[t]))
            Yb[t, s] = rand(rng, make(rng, μ))
        end
    end
    return Yb
end

# ---------------------------------------------------------------------------
# Two-part family adapters. Shared layout [βz; βc; pack_lambda(Λc); (log-disp)];
# βz are occurrence/zero-inflation logits, βc the positive/count log-(or log-mean)
# intercepts. `make_nll` closes over the family's marginal; `sim` draws Yᵇ; `refit`
# returns the working vector or `nothing`.
# ---------------------------------------------------------------------------
_twopart_lin_names(p::Integer, K::Integer) =
    vcat(["betaz[$t]" for t in 1:p], ["betac[$t]" for t in 1:p],
         _confint_lambda_term_names("Lambda", p, K))

# gllvmTMB twin-identity mode (`predictor = :shared`): one η = β + Λz for both parts.
_twopart_shared_lin_names(p::Integer, K::Integer) =
    vcat(["beta[$t]" for t in 1:p], _confint_lambda_term_names("Lambda", p, K))

# Zero-truncated count samplers (rejection; rare fall-through returns 1).
function _rand_ztpois(rng::AbstractRNG, μ)
    d = Poisson(max(μ, 1e-12))
    for _ in 1:10_000
        y = rand(rng, d); y > 0 && return y
    end
    return 1
end
function _rand_ztnb(rng::AbstractRNG, r, μ)
    # `_nb2_draw_dist`: at the Poisson limit the plain NB2 sampler returns 0 on every draw, so
    # this loop ran its 10,000 rejections and returned 1 for every cell.
    d = _nb2_draw_dist(r, max(μ, 1e-12))
    for _ in 1:10_000
        y = rand(rng, d); y > 0 && return y
    end
    return 1
end

# --- Delta-lognormal -------------------------------------------------------
# Shared-σ packing (#347) plus per-trait σ packing for Option A twin alignment
# (`disp_group=:species`). Public fitter default is `:species` since
# `accept delta dispersion A` (maintainer paste, 2026-09-24); `:shared` remains
# an explicit opt-in and both branches below stay exercised.
function _family_ci(fit::DeltaLogNormalFit, Y::AbstractMatrix;
                    offset = nothing,
                    hessian::Symbol = :observed,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K)
    shared = fit.disp_group === :shared
    fit.disp_group in (:shared, :species) || throw(ArgumentError(
        "DeltaLogNormalFit Wald CI: disp_group must be :shared or :species; got :$(fit.disp_group)"))
    ndisp = shared ? 1 : p
    if shared
        fit.σ isa Real || throw(ArgumentError(
            "DeltaLogNormalFit Wald CI: disp_group=:shared requires scalar σ"))
        logσ = [log(fit.σ)]
    else
        fit.σ isa AbstractVector || throw(ArgumentError(
            "DeltaLogNormalFit Wald CI: disp_group=:species requires length-p σ"))
        length(fit.σ) == p || throw(ArgumentError(
            "DeltaLogNormalFit Wald CI: length(σ)=$(length(fit.σ)) must equal p=$p"))
        logσ = log.(fit.σ)
    end
    σ_names = shared ? ["sigma"] : ["sigma[$t]" for t in 1:p]
    if fit.predictor === :shared
        β = fit.βc
        θ = vcat(β, pack_lambda(fit.Λc), logσ)
        nll = function (θv)
            βv = θv[1:p]
            Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
            σv = shared ? exp(θv[p + rr + 1]) : exp.(θv[(p + rr + 1):(p + rr + ndisp)])
            v = try
                -delta_lognormal_marginal_loglik_laplace(Y, Λ, βv, βv, σv; Λz = Λ,
                    offsetz = offset, offsetc = offset, hessian = hessian, maxiter = newton_maxiter, tol = newton_tol)
            catch e
                _ci_swallowed(e)
                return 1e12
            end
            return isfinite(v) ? v : 1e12
        end
        sim = function (rng)
            Yb = zeros(Float64, p, n)
            @inbounds for s in 1:n
                η = β .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
                for t in 1:p
                    π = inv(1 + exp(-η[t]))
                    σt = shared ? fit.σ : fit.σ[t]
                    rand(rng) < π && (Yb[t, s] = exp(η[t] + σt * randn(rng)))
                end
            end
            return Yb
        end
        refit = function (Yb)
            nomax = Int[]
            fb = try
                fit_delta_lognormal_gllvm(Yb; K = K, predictor = :shared,
                    disp_group = fit.disp_group, offset = offset, _unbounded_species = nomax)
            catch e
                _ci_swallowed(e)
                return nothing
            end
            logσb = shared ? (fb.σ isa Real ? [log(fb.σ)] : nothing) : (fb.σ isa AbstractVector ? log.(fb.σ) : nothing)
            logσb === nothing && return nothing
            return (θ = vcat(fb.βc, pack_lambda(fb.Λc), logσb), converged = fb.converged,
                    loglik = fb.loglik, no_maximum = nomax)
        end
        names = vcat(_twopart_shared_lin_names(p, K), σ_names)
        return _FamilyCI(θ, nll, names, vcat(fill(:linear, p + rr), fill(:log, ndisp)), sim, refit)
    end
    θ = vcat(fit.βz, fit.βc, pack_lambda(fit.Λc), logσ)
    nll = function (θv)
        βz = θv[1:p]; βc = θv[(p + 1):(2p)]
        Λc = unpack_lambda(θv[(2p + 1):(2p + rr)], p, K)
        σv = shared ? exp(θv[2p + rr + 1]) : exp.(θv[(2p + rr + 1):(2p + rr + ndisp)])
        v = try
            -delta_lognormal_marginal_loglik_laplace(Y, Λc, βz, βc, σv; offsetc = offset, hessian = hessian,
                maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Float64, p, n)
        @inbounds for s in 1:n
            ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                π = inv(1 + exp(-fit.βz[t]))
                σt = shared ? fit.σ : fit.σ[t]
                rand(rng) < π && (Yb[t, s] = exp(ηc[t] + σt * randn(rng)))
            end
        end
        return Yb
    end
    refit = function (Yb)
        nomax = Int[]
        fb = try
            fit_delta_lognormal_gllvm(Yb; K = K, disp_group = fit.disp_group, offset = offset,
                                      _unbounded_species = nomax)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        logσb = shared ? (fb.σ isa Real ? [log(fb.σ)] : nothing) : (fb.σ isa AbstractVector ? log.(fb.σ) : nothing)
        logσb === nothing && return nothing
        return (θ = vcat(fb.βz, fb.βc, pack_lambda(fb.Λc), logσb), converged = fb.converged,
                loglik = fb.loglik, no_maximum = nomax)
    end
    names = vcat(_twopart_lin_names(p, K), σ_names)
    return _FamilyCI(θ, nll, names, vcat(fill(:linear, 2p + rr), fill(:log, ndisp)), sim, refit)
end

# --- Delta-Gamma -----------------------------------------------------------
function _family_ci(fit::DeltaGammaFit, Y::AbstractMatrix;
                    offset = nothing,
                    objective::Symbol = :laplace,
                    hessian::Symbol = fit.hessian,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K)
    shared = fit.disp_group === :shared
    fit.disp_group in (:shared, :species) || throw(ArgumentError(
        "DeltaGammaFit Wald CI: disp_group must be :shared or :species; got :$(fit.disp_group)"))
    ndisp = shared ? 1 : p
    if shared
        fit.α isa Real || throw(ArgumentError(
            "DeltaGammaFit Wald CI: disp_group=:shared requires scalar α"))
        logα = [log(fit.α)]
    else
        fit.α isa AbstractVector || throw(ArgumentError(
            "DeltaGammaFit Wald CI: disp_group=:species requires length-p α"))
        length(fit.α) == p || throw(ArgumentError(
            "DeltaGammaFit Wald CI: length(α)=$(length(fit.α)) must equal p=$p"))
        logα = log.(fit.α)
    end
    α_names = shared ? ["alpha"] : ["alpha[$t]" for t in 1:p]
    if fit.predictor === :shared
        β = fit.βc
        θ = vcat(β, pack_lambda(fit.Λc), logα)
        nll = function (θv)
            βv = θv[1:p]
            Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
            αv = shared ? exp(θv[p + rr + 1]) : exp.(θv[(p + rr + 1):(p + rr + ndisp)])
            v = try
                objective === :va ?
                    -delta_gamma_marginal_loglik_va(Y, Λ, βv, βv, αv; Λz = Λ,
                        maxiter = newton_maxiter, tol = newton_tol) :
                    -delta_gamma_marginal_loglik_laplace(Y, Λ, βv, βv, αv; Λz = Λ,
                        offsetz = offset, offsetc = offset, hessian = hessian, maxiter = newton_maxiter, tol = newton_tol)
            catch e
                _ci_swallowed(e)
                return 1e12
            end
            return isfinite(v) ? v : 1e12
        end
        sim = function (rng)
            Yb = zeros(Float64, p, n)
            @inbounds for s in 1:n
                η = β .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
                for t in 1:p
                    π = inv(1 + exp(-η[t]))
                    if rand(rng) < π
                        αt = shared ? fit.α : fit.α[t]
                        μ = exp(η[t]); Yb[t, s] = rand(rng, Gamma(αt, μ / αt))
                    end
                end
            end
            return Yb
        end
        refit = function (Yb)
            fb = try
                fit_delta_gamma_gllvm(Yb; K = K, predictor = :shared,
                    disp_group = fit.disp_group, offset = offset, hessian = hessian)
            catch e
                _ci_swallowed(e)
                return nothing
            end
            logαb = shared ? (fb.α isa Real ? [log(fb.α)] : nothing) : (fb.α isa AbstractVector ? log.(fb.α) : nothing)
            logαb === nothing && return nothing
            return (θ = vcat(fb.βc, pack_lambda(fb.Λc), logαb), converged = fb.converged,
                    loglik = fb.loglik)
        end
        names = vcat(_twopart_shared_lin_names(p, K), α_names)
        return _FamilyCI(θ, nll, names, vcat(fill(:linear, p + rr), fill(:log, ndisp)), sim, refit)
    end
    θ = vcat(fit.βz, fit.βc, pack_lambda(fit.Λc), logα)
    nll = function (θv)
        βz = θv[1:p]; βc = θv[(p + 1):(2p)]
        Λc = unpack_lambda(θv[(2p + 1):(2p + rr)], p, K)
        αv = shared ? exp(θv[2p + rr + 1]) : exp.(θv[(2p + rr + 1):(2p + rr + ndisp)])
        v = try
            objective === :va ?
                -delta_gamma_marginal_loglik_va(Y, Λc, βz, βc, αv; maxiter = newton_maxiter, tol = newton_tol) :
                -delta_gamma_marginal_loglik_laplace(Y, Λc, βz, βc, αv; offsetc = offset, hessian = hessian,
                    maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Float64, p, n)
        @inbounds for s in 1:n
            ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                π = inv(1 + exp(-fit.βz[t]))
                if rand(rng) < π
                    αt = shared ? fit.α : fit.α[t]
                    μ = exp(ηc[t]); Yb[t, s] = rand(rng, Gamma(αt, μ / αt))
                end
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_delta_gamma_gllvm(Yb; K = K, disp_group = fit.disp_group, offset = offset, hessian = hessian)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        logαb = shared ? (fb.α isa Real ? [log(fb.α)] : nothing) : (fb.α isa AbstractVector ? log.(fb.α) : nothing)
        logαb === nothing && return nothing
        return (θ = vcat(fb.βz, fb.βc, pack_lambda(fb.Λc), logαb), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_twopart_lin_names(p, K), α_names)
    return _FamilyCI(θ, nll, names, vcat(fill(:linear, 2p + rr), fill(:log, ndisp)), sim, refit)
end

# --- Beta-hurdle (Bernoulli occurrence × positive Beta) --------------------
function _family_ci(fit::BetaHurdleFit, Y::AbstractMatrix;
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K)
    θ = vcat(fit.βz, fit.βc, pack_lambda(fit.Λc), log(fit.φ))
    nll = function (θv)
        βz = θv[1:p]; βc = θv[(p + 1):(2p)]
        Λc = unpack_lambda(θv[(2p + 1):(2p + rr)], p, K); φ = exp(θv[2p + rr + 1])
        v = try
            -beta_hurdle_marginal_loglik_laplace(Y, Λc, βz, βc, φ;
                                                 maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Float64, p, n)
        @inbounds for s in 1:n
            ηc = fit.βc .+ fit.Λc * randn(rng, K)
            for t in 1:p
                π = inv(1 + exp(-fit.βz[t]))
                if rand(rng) < π
                    μ = clamp(inv(1 + exp(-ηc[t])), 1e-6, 1 - 1e-6)
                    # A Float64 Beta draw can round to exactly 1 (or 0) at small (1−μ)φ (or μφ).
                    # The fitter refuses 1 and reads 0 as an absence, so keep it interior.
                    Yb[t, s] = clamp(rand(rng, Beta(μ * fit.φ, (1 - μ) * fit.φ)),
                                     nextfloat(0.0), prevfloat(1.0))
                end
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_beta_hurdle_gllvm(Yb; K = K) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.βz, fb.βc, pack_lambda(fb.Λc), log(fb.φ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_twopart_lin_names(p, K), "phi")
    return _FamilyCI(θ, nll, names, vcat(fill(:linear, length(θ) - 1), :log), sim, refit)
end

# --- Ordered-beta (proportions with point masses at 0 and 1) ---------------
function _family_ci(fit::OrderedBetaFit, Y::AbstractMatrix;
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    _ci_refuse_mask(fit, mask, Y)
    Y, M = _ci_missing_cells(Y, 0.5)   # `missing` cells are unobserved, as in the fitter
    p, K = size(fit.Λ); rr = rr_theta_len(p, K)
    θ = vcat(fit.β, pack_lambda(fit.Λ), fit.c0, fit.c1, log(fit.φ))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        c0 = θv[p + rr + 1]; c1 = θv[p + rr + 2]; φ = exp(θv[p + rr + 3])
        v = try
            -ordered_beta_marginal_loglik_laplace(Y, Λ, β, c0, c1, φ; mask = M,
                                                  maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    # Draws from exactly the law `ordered_beta_logp` scores (src/families/ordered_beta.jl):
    # z ~ N(0, I_K), η = β + Λz; P(y=0) = σ(c0 − η), P(y=1) = σ(η − c1), otherwise
    # y ~ Beta(μφ, (1−μ)φ) with μ = σ(η) clamped to (_OB_MU_LO, _OB_MU_HI) as there.
    # σ(c0 − η) + σ(η − c1) < 1 because c0 < c1, so one uniform picks the region.
    sim = function (rng)
        n = size(Y, 2); c0 = fit.c0; c1 = fit.c1; φ = fit.φ
        Yb = zeros(Float64, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K)
            for t in 1:p
                p0 = _ob_logistic(c0 - η[t]); p1 = _ob_logistic(η[t] - c1)
                u = rand(rng)
                if u < p0
                    Yb[t, s] = 0.0
                elseif u < p0 + p1
                    Yb[t, s] = 1.0
                else
                    μ = clamp(_ob_logistic(η[t]), _OB_MU_LO, _OB_MU_HI)
                    y = rand(rng, Beta(μ * φ, (1 - μ) * φ))
                    # A Float64 Beta draw can round to exactly 0 or 1 at extreme μφ; the
                    # likelihood would then score it as a point mass, so keep it interior.
                    Yb[t, s] = clamp(y, nextfloat(0.0), prevfloat(1.0))
                end
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_ordered_beta_gllvm(Yb; K = K, mask = M) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), fb.c0, fb.c1, log(fb.φ)), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_glm_lin_names(p, K), "cut0", "cut1", "phi")
    kinds = vcat(fill(:linear, p + rr + 2), :log)
    return _FamilyCI(θ, nll, names, kinds, sim, refit)
end

# ---------------------------------------------------------------------------
# Structural models (quadratic, RRR, row-effects, species-cov, fourth-corner,
# concurrent/constrained). Each adapter mirrors that fitter's own negll layout
# and reconstructs the dispersion via _cov_family (covariates.jl). Bootstrap is
# unsupported (sim stub errors); Wald + profile work. Dispersion (when present)
# is the last θ entry on the log scale.
# ---------------------------------------------------------------------------
function _family_ci(fit::QuadraticFit, Y::AbstractMatrix;
                    N::Union{Nothing, AbstractMatrix} = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); pK = p * K
    lk = fit.link; fam0 = fit.family; hasd = _cov_has_disp(fam0)
    _ci_check_cov_trials(fit, N, Y)
    Nm = N === nothing ? fill(1, p, n) : N
    θ = hasd ? vcat(fit.β, pack_lambda(fit.Λ), vec(fit.D), log(fit.dispersion)) :
               vcat(fit.β, pack_lambda(fit.Λ), vec(fit.D))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        D = reshape(θv[(p + rr + 1):(p + rr + pK)], p, K)
        disp = hasd ? exp(θv[p + rr + pK + 1]) : NaN
        v = try
            -quadratic_marginal_loglik_laplace(_cov_family(fam0, disp), Y, Nm, Λ, D, β, lk;
                                               maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    names = vcat(_glm_lin_names(p, K), ["D[$t,$k]" for k in 1:K for t in 1:p])
    kinds = fill(:linear, p + rr + pK)
    hasd && (push!(names, "dispersion"); push!(kinds, :log))
    return _FamilyCI(θ, nll, names, kinds,
                     _ -> error("bootstrap not supported for quadratic CIs"), _ -> nothing)
end

# Mixed-family Wald / profile: packed θ = [β; pack(Λ); log-dispersion slots].
function _family_ci(fit::MixedFamilyFit, Y::AbstractMatrix;
                    N::Union{Nothing, AbstractMatrix} = nothing,
                    offset = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    _ci_refuse_mask(fit, mask, Y)
    p, K = size(fit.Λ); rr = rr_theta_len(p, K)
    Nm = _mixed_resolve_N(fit, N, Y, "confint")
    O = offset === nothing ? fit.offset : offset
    logdisp = zeros(Float64, fit.n_disp)
    @inbounds for t in 1:p
        fit.disp_index[t] > 0 && (logdisp[fit.disp_index[t]] = log(fit.dispersion[t]))
    end
    θ = vcat(fit.β, pack_lambda(fit.Λ), logdisp)
    nll = function (θv)
        v = try
            -_mixed_marginal_loglik_packed(θv, Y, Nm, p, K, fit.families, fit.links,
                                           fit.disp_index; offset = O,
                                           maxiter = newton_maxiter, tol = newton_tol)
        catch
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    disp_names = String[]
    disp_kinds = Symbol[]
    @inbounds for t in 1:p
        if fit.disp_index[t] > 0
            push!(disp_names, "dispersion[$t]")
            push!(disp_kinds, :log)
        end
    end
    names = vcat(_glm_lin_names(p, K), disp_names)
    kinds = vcat(fill(:linear, p + rr), disp_kinds)
    return _FamilyCI(θ, nll, names, kinds,
                     _ -> error("bootstrap not supported for mixed-family CIs"), _ -> nothing)
end

# Conway–Maxwell–Poisson: [β; pack(Λ); log ν]
function _family_ci(fit::COMPoissonFit, Y::AbstractMatrix;
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); rr = rr_theta_len(p, K)
    msk = mask
    Yc = Y
    if mask !== nothing || (Missing <: eltype(Y) && any(ismissing, Y))
        msk = mask === nothing ? observed_mask(Y) : mask
        Yc = Integer.(_sanitize_unobserved(Y, msk, 0))
    else
        Yc = Integer.(Y)
    end
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.ν))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        ν = exp(θv[p + rr + 1])
        v = try
            -compoisson_marginal_loglik_laplace(Yc, Λ, β, ν; mask = msk, link = fit.link,
                                                maxiter = newton_maxiter, tol = newton_tol)
        catch
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    names = vcat(_glm_lin_names(p, K), "nu")
    kinds = vcat(fill(:linear, p + rr), :log)
    return _FamilyCI(θ, nll, names, kinds,
                     _ -> error("bootstrap not supported for COM-Poisson CIs"), _ -> nothing)
end

# Per-species Gaussian: [β; pack(Λ); log ψ²]. `X` is required when the fit used one.
function _family_ci(fit::GaussianPerVarFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    mask = nothing, kwargs...)
    fit.has_X && X === nothing && throw(ArgumentError(
        "confint(::GaussianPerVarFit) needs the design `X` used at fit time: confint(fit, Y; X = X)"))
    p, K = size(fit.Λ); rr = rr_theta_len(p, K)
    msk = _resolve_obs_mask_cells(mask, Y)
    Yf = Matrix{Float64}(undef, size(Y))
    @inbounds for i in eachindex(Y)
        Yf[i] = ismissing(Y[i]) ? NaN : Float64(Y[i])
    end
    c² = fit.fixed_residual_sd^2
    nb = length(fit.β)
    θ = vcat(fit.β, pack_lambda(fit.Λ), log.(max.(fit.ψ², eps())))
    nll = function (θv)
        β = θv[1:nb]
        Λ = unpack_lambda(θv[(nb + 1):(nb + rr)], p, K)
        ψ² = exp.(θv[(nb + rr + 1):end])
        φ² = ψ² .+ c²
        v = try
            if X === nothing
                Yc = Yf .- reshape(β, p, 1)
                -gaussian_pervar_marginal_loglik(Yc, Λ, φ²; mask = msk)
            else
                -gaussian_pervar_marginal_loglik(Yf, Λ, φ²; X = X, β = β, mask = msk)
            end
        catch
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    names = vcat(["beta[$t]" for t in 1:length(fit.β)],
                 _confint_lambda_term_names("Lambda", p, K),
                 ["psi2[$t]" for t in 1:p])
    kinds = vcat(fill(:linear, length(fit.β) + rr), fill(:log, p))
    return _FamilyCI(θ, nll, names, kinds,
                     _ -> error("bootstrap not supported for GaussianPerVar CIs"), _ -> nothing)
end

function _family_ci(fit::RowEffectFit, Y::AbstractMatrix;
                    N::Union{Nothing, AbstractMatrix} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    _ci_refuse_mask(fit, mask, Y)
    Y, M = _ci_missing_cells(Y, _cov_placeholder(fit.family))   # `missing` cells are unobserved, as in the fitter
    # rho[1] = 0 is the reference. With no observed cell in that column, shifting beta by c and
    # every other rho by -c leaves the likelihood unchanged: the Hessian is singular in that
    # direction and the finite-difference noise in it gave finite, arbitrary errors for beta.
    M === nothing || any(view(M, :, 1)) || throw(ArgumentError(
        "confint: the first column of Y, the reference of the row effects (rho[1] = 0), has no " *
        "observed cell, so beta and rho are not identified. Drop that column and refit."))
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); nfree = n - 1
    lk = fit.link; fam0 = fit.family; hasd = _cov_has_disp(fam0)
    _ci_check_cov_trials(fit, N, Y)
    Nm = N === nothing ? fill(1, p, n) : N
    ρfree0 = fit.ρ[2:end]                       # ρ_1 ≡ 0 reference
    θ = hasd ? vcat(fit.β, ρfree0, pack_lambda(fit.Λ), log(fit.dispersion)) :
               vcat(fit.β, ρfree0, pack_lambda(fit.Λ))
    nll = function (θv)
        β = θv[1:p]; ρfree = θv[(p + 1):(p + nfree)]
        Λ = unpack_lambda(θv[(p + nfree + 1):(p + nfree + rr)], p, K)
        disp = hasd ? exp(θv[p + nfree + rr + 1]) : NaN
        ρ = vcat(zero(eltype(ρfree)), ρfree); O = _build_offset_row(ρ, p)
        v = try
            -_marginal_loglik_offset(_cov_family(fam0, disp), Y, Nm, Λ, β, O, lk;
                                     mask = M, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    names = vcat(["beta[$t]" for t in 1:p], ["rho[$(s + 1)]" for s in 1:nfree],
                 _confint_lambda_term_names("Lambda", p, K))
    kinds = fill(:linear, p + nfree + rr)
    hasd && (push!(names, "dispersion"); push!(kinds, :log))
    return _FamilyCI(θ, nll, names, kinds,
                     _ -> error("bootstrap not supported for row-effect CIs"), _ -> nothing,
                     _cov_disp_boundary(fit, length(θ)))
end

# The covariate structural models need their design matrix (not stored in the fit),
# so they get dedicated Wald entries (like confint_spde_latent), reusing _family_wald.

# Argument checks shared by the four entries below. They do not go through
# `_family_confint_setup`, so `level` was never validated (a negative level returned
# lower > upper, level = 1 infinite bounds, level > 1 a raw DomainError), and a design whose
# shape differs from the fit's was sliced as if it matched: another number of covariate
# columns than the fit ended in a raw BoundsError, and a wrong number of sites gave all-NaN
# intervals with no message.
function _structural_ci_check(fn::AbstractString, level::Real, Y::AbstractMatrix, p::Integer, N)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    size(Y, 1) == p || throw(ArgumentError(
        "$fn: Y has $(size(Y, 1)) rows but the fit has p = $p traits; pass the response the fit was made with"))
    N === nothing || size(N) == size(Y) || throw(ArgumentError(
        "$fn: N must be $(size(Y, 1))×$(size(Y, 2)) like Y; got $(size(N))"))
    return nothing
end
_structural_ci_design(fn::AbstractString, what::AbstractString, got, need) =
    got == need || throw(ArgumentError(
        "$fn: $what must have size $need to match Y and the fit; got $got. Pass the design the fit was made with."))

"""
    confint_speciescov(fit::GllvmSpeciesCovFit, Y, X; level=0.95, parm=nothing, N=nothing) -> NamedTuple

Wald CIs for the species-specific-covariate GLLVM. `X` is the p×n×q design used in the fit.
An NB2 size above 1e6 (the Poisson limit) has `NaN` for its standard error and limits; the other
terms are computed with the size held at its estimate.
"""
function confint_speciescov(fit::GllvmSpeciesCovFit, Y::AbstractMatrix, X::AbstractArray{<:Real,3};
        level::Real = 0.95, parm = nothing, N::Union{Nothing,AbstractMatrix} = nothing,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); q = size(X, 3); pq = p * q
    _structural_ci_check("confint_speciescov", level, Y, p, N)
    _structural_ci_design("confint_speciescov", "X", size(X), (p, n, size(fit.B, 2)))
    lk = fit.link; fam0 = fit.family; hasd = _cov_has_disp(fam0)
    Nm = N === nothing ? fill(1, p, n) : N
    θ = hasd ? vcat(fit.β, vec(fit.B), pack_lambda(fit.Λ), log(fit.dispersion)) :
               vcat(fit.β, vec(fit.B), pack_lambda(fit.Λ))
    nll = function (θv)
        β = θv[1:p]; B = reshape(θv[(p + 1):(p + pq)], p, q)
        Λ = unpack_lambda(θv[(p + pq + 1):(p + pq + rr)], p, K)
        disp = hasd ? exp(θv[p + pq + rr + 1]) : NaN
        v = try
            -_marginal_loglik_offset(_cov_family(fam0, disp), Y, Nm, Λ, β,
                                     _build_offset_species(X, B), lk;
                                     maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    names = vcat(["beta[$t]" for t in 1:p], ["B[$t,$j]" for j in 1:q for t in 1:p],
                 _confint_lambda_term_names("Lambda", p, K))
    kinds = fill(:linear, p + pq + rr)
    hasd && (push!(names, "dispersion"); push!(kinds, :log))
    ad = _FamilyCI(θ, nll, names, kinds, _ -> error("bootstrap unsupported"), _ -> nothing,
                   _cov_disp_boundary(fit, length(θ)))
    sel = _family_select(parm, ad.names)
    isempty(sel) && throw(ArgumentError("parm selector matched no parameters"))
    res, elog = _ci_collect(() -> _family_wald(ad, sel, level))
    return _ci_finish(res, elog, "confint_speciescov")
end

"""
    confint_fourthcorner(fit::FourthCornerFit, Y, Xenv, TR; level=0.95, parm=nothing, N=nothing) -> NamedTuple

Wald CIs for the fourth-corner trait–environment GLLVM (`Xenv` n×q, `TR` p×r).
An NB2 size above 1e6 (the Poisson limit) has `NaN` for its standard error and limits; the other
terms are computed with the size held at its estimate.
"""
function confint_fourthcorner(fit::FourthCornerFit, Y::AbstractMatrix,
        Xenv::AbstractMatrix, TR::AbstractMatrix;
        level::Real = 0.95, parm = nothing, N::Union{Nothing,AbstractMatrix} = nothing,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    q = size(Xenv, 2); r = size(TR, 2); qr = q * r
    _structural_ci_check("confint_fourthcorner", level, Y, p, N)
    _structural_ci_design("confint_fourthcorner", "Xenv", size(Xenv), (n, size(fit.C, 1)))
    _structural_ci_design("confint_fourthcorner", "TR", size(TR), (p, size(fit.C, 2)))
    lk = fit.link; fam0 = fit.family; hasd = _cov_has_disp(fam0)
    Nm = N === nothing ? fill(1, p, n) : N
    θ = hasd ? vcat(fit.β, vec(fit.C), pack_lambda(fit.Λ), log(fit.dispersion)) :
               vcat(fit.β, vec(fit.C), pack_lambda(fit.Λ))
    nll = function (θv)
        β = θv[1:p]; C = reshape(θv[(p + 1):(p + qr)], q, r)
        Λ = unpack_lambda(θv[(p + qr + 1):(p + qr + rr)], p, K)
        disp = hasd ? exp(θv[p + qr + rr + 1]) : NaN
        v = try
            -_marginal_loglik_offset(_cov_family(fam0, disp), Y, Nm, Λ, β,
                                     _build_offset_fourthcorner(Xenv, TR, C), lk;
                                     maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    names = vcat(["beta[$t]" for t in 1:p], ["C[$i,$j]" for j in 1:r for i in 1:q],
                 _confint_lambda_term_names("Lambda", p, K))
    kinds = fill(:linear, p + qr + rr)
    hasd && (push!(names, "dispersion"); push!(kinds, :log))
    ad = _FamilyCI(θ, nll, names, kinds, _ -> error("bootstrap unsupported"), _ -> nothing,
                   _cov_disp_boundary(fit, length(θ)))
    sel = _family_select(parm, ad.names)
    isempty(sel) && throw(ArgumentError("parm selector matched no parameters"))
    res, elog = _ci_collect(() -> _family_wald(ad, sel, level))
    return _ci_finish(res, elog, "confint_fourthcorner")
end

"""
    confint_rrr(fit::RRRFit, Y, X; level=0.95, parm=nothing, N=nothing) -> NamedTuple

Wald CIs for the reduced-rank-regression (constrained) ordination (`X` n×q).
"""
function confint_rrr(fit::RRRFit, Y::AbstractMatrix, X::AbstractMatrix;
        level::Real = 0.95, parm = nothing, N::Union{Nothing,AbstractMatrix} = nothing)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); q = size(X, 2); qK = q * K
    _structural_ci_check("confint_rrr", level, Y, p, N)
    _structural_ci_design("confint_rrr", "X", size(X), (n, size(fit.B, 1)))
    lk = fit.link; fam0 = fit.family; hasd = _cov_has_disp(fam0)
    Nm = N === nothing ? fill(1, p, n) : N
    θ = hasd ? vcat(fit.β, pack_lambda(fit.Λ), vec(fit.B), log(fit.dispersion)) :
               vcat(fit.β, pack_lambda(fit.Λ), vec(fit.B))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        B = reshape(θv[(p + rr + 1):(p + rr + qK)], q, K)
        disp = hasd ? exp(θv[p + rr + qK + 1]) : NaN
        v = try
            -rrr_marginal_loglik(_cov_family(fam0, disp), Y, Nm, Λ, B, β, X, lk)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    names = vcat(_glm_lin_names(p, K), ["B[$i,$k]" for k in 1:K for i in 1:q])
    kinds = fill(:linear, p + rr + qK)
    hasd && (push!(names, "dispersion"); push!(kinds, :log))
    ad = _FamilyCI(θ, nll, names, kinds, _ -> error("bootstrap unsupported"), _ -> nothing)
    sel = _family_select(parm, ad.names)
    isempty(sel) && throw(ArgumentError("parm selector matched no parameters"))
    res, elog = _ci_collect(() -> _family_wald(ad, sel, level))
    return _ci_finish(res, elog, "confint_rrr")
end

"""
    confint_constrained(fit::ConstrainedOrdinationFit, Y, X; level=0.95, parm=nothing, N=nothing) -> NamedTuple

Wald CIs for the concurrent / constrained ordination (`X` n×q).
An NB2 size above 1e6 (the Poisson limit) has `NaN` for its standard error and limits; the other
terms are computed with the size held at its estimate.
"""
function confint_constrained(fit::ConstrainedOrdinationFit, Y::AbstractMatrix, X::AbstractMatrix;
        level::Real = 0.95, parm = nothing, N::Union{Nothing,AbstractMatrix} = nothing,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); q = size(X, 2); qK = q * K
    _structural_ci_check("confint_constrained", level, Y, p, N)
    _structural_ci_design("confint_constrained", "X", size(X), (n, size(fit.B, 1)))
    lk = fit.link; fam0 = fit.family; hasd = _cov_has_disp(fam0)
    Nm = N === nothing ? fill(1, p, n) : N
    θ = hasd ? vcat(fit.β, pack_lambda(fit.Λ), vec(fit.B), log(fit.dispersion)) :
               vcat(fit.β, pack_lambda(fit.Λ), vec(fit.B))
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        B = reshape(θv[(p + rr + 1):(p + rr + qK)], q, K)
        disp = hasd ? exp(θv[p + rr + qK + 1]) : NaN
        v = try
            -_marginal_loglik_offset(_cov_family(fam0, disp), Y, Nm, Λ, β,
                                     _build_offset_constrained(Λ, B, X), lk;
                                     maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    names = vcat(_glm_lin_names(p, K), ["B[$i,$k]" for k in 1:K for i in 1:q])
    kinds = fill(:linear, p + rr + qK)
    hasd && (push!(names, "dispersion"); push!(kinds, :log))
    ad = _FamilyCI(θ, nll, names, kinds, _ -> error("bootstrap unsupported"), _ -> nothing,
                   _cov_disp_boundary(fit, length(θ)))
    sel = _family_select(parm, ad.names)
    isempty(sel) && throw(ArgumentError("parm selector matched no parameters"))
    res, elog = _ci_collect(() -> _family_wald(ad, sel, level))
    return _ci_finish(res, elog, "confint_constrained")
end

# --- Hurdle-Poisson --------------------------------------------------------
function _family_ci(fit::HurdlePoissonFit, Y::AbstractMatrix;
                    offset = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K)
    θ = vcat(fit.βz, fit.βc, pack_lambda(fit.Λc))
    nll = function (θv)
        βz = θv[1:p]; βc = θv[(p + 1):(2p)]
        Λc = unpack_lambda(θv[(2p + 1):(2p + rr)], p, K)
        v = try
            -hurdle_poisson_marginal_loglik_laplace(Y, Λc, βz, βc; offsetc = offset, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Int, p, n)
        @inbounds for s in 1:n
            ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                π = inv(1 + exp(-fit.βz[t]))
                rand(rng) < π && (Yb[t, s] = _rand_ztpois(rng, exp(ηc[t])))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_hurdle_poisson_gllvm(Yb; K = K, offset = offset, _warn_zero_columns = false) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.βz, fb.βc, pack_lambda(fb.Λc)), converged = fb.converged,
                loglik = fb.loglik)
    end
    return _FamilyCI(θ, nll, _twopart_lin_names(p, K), fill(:linear, length(θ)), sim, refit)
end

# --- Hurdle-NB -------------------------------------------------------------
function _family_ci(fit::HurdleNBFit, Y::AbstractMatrix;
                    offset = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K)
    θ = vcat(fit.βz, fit.βc, pack_lambda(fit.Λc), log(fit.r))
    nll = function (θv, Yd = Y)       # `Yd`: a bootstrap refit passes its own data
        βz = θv[1:p]; βc = θv[(p + 1):(2p)]
        Λc = unpack_lambda(θv[(2p + 1):(2p + rr)], p, K); r = exp(θv[2p + rr + 1])
        v = try
            -hurdle_nb_marginal_loglik_laplace(Yd, Λc, βz, βc, r; offsetc = offset, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Int, p, n)
        @inbounds for s in 1:n
            ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                π = inv(1 + exp(-fit.βz[t]))
                rand(rng) < π && (Yb[t, s] = _rand_ztnb(rng, fit.r, exp(ηc[t])))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_hurdle_nb_gllvm(Yb; K = K, offset = offset, _flag_flat_size = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        θb = vcat(fb.βz, fb.βc, pack_lambda(fb.Λc), log(fb.r))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = fb.converged ? _nb2_flat_size_boundary(θv -> nll(θv, Yb), θb) : nothing)
    end
    names = vcat(_twopart_lin_names(p, K), "r")
    # T14 F1: an r at the Poisson limit (or the opposite end) is conditioned out of the
    # Wald Hessian, as for NBGroupedFit and the truncated NB2 fits. Without the flag the
    # flat direction passed the PD test and r got a finite SE of tens of log units.
    boundary = vcat(falses(length(θ) - 1), _dispersion_group_boundary([fit.r]))
    return _FamilyCI(θ, nll, names, vcat(fill(:linear, length(θ) - 1), :log), sim, refit, boundary, nothing,
                     vcat(falses(length(θ) - 1), true))
end

# --- Zero-inflated Poisson -------------------------------------------------
# The Laplace curvature a ZIP fit was made with. For ZIP, `hessian = :observed` (the default
# of `fit_zip_gllvm`) and `:fisher` are two different objectives (#739), and `ZIPFit` does not
# record which one the fitter used. It is read off the fit: of the curvatures whose marginal
# reproduces `fit.loglik` at the fitted values (`_ci_reproduces`), the one that comes closer.
# On large data both can pass, because the tolerance is relative: with 12 traits and 1500
# sites the two marginals differed by 0.19 at a `:fisher` fit, inside the tolerance of 0.32.
# `:observed` wins a tie up to rounding (no loadings, where the two coincide), and is kept
# when neither passes, so that `_check_ci_objective` still refuses a call whose data are not
# the fit's (an offset that was not passed, another `Y`). Before this, the adapter always
# rebuilt the `:observed` objective: a fit made with `hessian = :fisher`, which the fitter's
# own warning recommends when the observed-curvature surface has no interior maximum, had
# every interval call refused with a message about an offset, `N`, `X` or a mask, and its
# bootstrap refits would have been `:observed` fits.
function _zip_fit_curvature(fit::ZIPFit, Y::AbstractMatrix, offset, maxiter::Integer, tol::Real)
    ll = fit.loglik
    isfinite(ll) || return :observed
    # Distance from the fit's log-likelihood; Inf when it is not reproduced.
    gap = function (h)
        v = try
            zip_marginal_loglik_laplace(Y, fit.Λc, fit.βz, fit.βc; offsetc = offset, hessian = h,
                                        maxiter = maxiter, tol = tol)
        catch e
            e isa InterruptException && rethrow()
            NaN
        end
        return _ci_reproduces(v, ll) ? abs(v - ll) : Inf
    end
    return gap(:fisher) < gap(:observed) - 1e-10 * max(1.0, abs(ll)) ? :fisher : :observed
end

function _family_ci(fit::ZIPFit, Y::AbstractMatrix;
                    offset = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K)
    θ = vcat(fit.βz, fit.βc, pack_lambda(fit.Λc))
    hess = _zip_fit_curvature(fit, Y, offset, newton_maxiter, newton_tol)
    nll = function (θv)
        βz = θv[1:p]; βc = θv[(p + 1):(2p)]
        Λc = unpack_lambda(θv[(2p + 1):(2p + rr)], p, K)
        v = try
            -zip_marginal_loglik_laplace(Y, Λc, βz, βc; offsetc = offset, hessian = hess,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Int, p, n)
        @inbounds for s in 1:n
            ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                π = inv(1 + exp(-fit.βz[t]))
                Yb[t, s] = rand(rng) < π ? 0 : rand(rng, Poisson(exp(ηc[t])))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_zip_gllvm(Yb; K = K, offset = offset, hessian = hess, _warn_zero_columns = false) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.βz, fb.βc, pack_lambda(fb.Λc)), converged = fb.converged,
                loglik = fb.loglik)
    end
    return _FamilyCI(θ, nll, _twopart_lin_names(p, K), fill(:linear, length(θ)), sim, refit)
end

# --- Zero-inflated Poisson + shared site-X (dual γz/γc; Λz=0) ---------------
function _family_ci(fit::ZIPCovFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    X === nothing && throw(ArgumentError(
        "confint on a ZIPCovFit needs the design `X`: confint(fit, Y; method=…, X=X)"))
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K)
    Xfit, γ_free_idx = _slice_fixed_X(X, fit.γ_fixed)
    _ci_check_design(fit, X, Y, p)
    q = length(γ_free_idx)
    γz_free = fit.γz[γ_free_idx]
    γc_free = fit.γc[γ_free_idx]
    θ = vcat(fit.βz, γz_free, fit.βc, γc_free, pack_lambda(fit.Λc))
    nll = function (θv)
        βz = θv[1:p]
        γz = θv[(p + 1):(p + q)]
        βc = θv[(p + q + 1):(2p + q)]
        γc = θv[(2p + q + 1):(2p + 2q)]
        Λc = unpack_lambda(θv[(2p + 2q + 1):(2p + 2q + rr)], p, K)
        Oz = _build_offset(Xfit, γz)
        Oc = _build_offset(Xfit, γc)
        v = try
            -zip_marginal_loglik_laplace(Y, Λc, βz, βc;
                                         offsetz = Oz, offsetc = Oc,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Int, p, n)
        Oz = _build_offset(X, fit.γz)
        Oc = _build_offset(X, fit.γc)
        @inbounds for s in 1:n
            ηc = fit.βc .+ view(Oc, :, s) .+ fit.Λc * randn(rng, K)
            for t in 1:p
                π = inv(1 + exp(-(fit.βz[t] + Oz[t, s])))
                Yb[t, s] = rand(rng) < π ? 0 : rand(rng, Poisson(exp(ηc[t])))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_zip_gllvm_cov(Yb; X = X, K = K, γ_fixed = fit.γ_fixed, _warn_zero_columns = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        return (θ = vcat(fb.βz, fb.γz[γ_free_idx], fb.βc, fb.γc[γ_free_idx], pack_lambda(fb.Λc)),
                converged = fb.converged, loglik = fb.loglik)
    end
    names = vcat(["betaz[$t]" for t in 1:p],
                 ["gammaz[$k]" for k in γ_free_idx],
                 ["betac[$t]" for t in 1:p],
                 ["gammac[$k]" for k in γ_free_idx],
                 _confint_lambda_term_names("Lambda", p, K))
    return _FamilyCI(θ, nll, names, fill(:linear, length(θ)), sim, refit)
end

# --- Zero-inflated NB ------------------------------------------------------
function _family_ci(fit::ZINBFit, Y::AbstractMatrix;
                    offset = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K)
    θ = vcat(fit.βz, fit.βc, pack_lambda(fit.Λc), log(fit.r))
    nll = function (θv, Yd = Y)       # `Yd`: a bootstrap refit passes its own data
        βz = θv[1:p]; βc = θv[(p + 1):(2p)]
        Λc = unpack_lambda(θv[(2p + 1):(2p + rr)], p, K); r = exp(θv[2p + rr + 1])
        v = try
            -zinb_marginal_loglik_laplace(Yd, Λc, βz, βc, r; offsetc = offset, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Int, p, n)
        @inbounds for s in 1:n
            ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                π = inv(1 + exp(-fit.βz[t])); μ = exp(ηc[t])
                Yb[t, s] = rand(rng) < π ? 0 : rand(rng, _nb2_sampler(μ, fit.r))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_zinb_gllvm(Yb; K = K, offset = offset, _warn_zero_columns = false,
                           _flag_flat_size = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        θb = vcat(fb.βz, fb.βc, pack_lambda(fb.Λc), log(fb.r))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = fb.converged ? _nb2_flat_size_boundary(θv -> nll(θv, Yb), θb) : nothing)
    end
    names = vcat(_twopart_lin_names(p, K), "r")
    # T14 F1: an r at the Poisson limit (or the opposite end) is conditioned out of the
    # Wald Hessian, as for NBGroupedFit and the truncated NB2 fits. Without the flag the
    # flat direction passed the PD test and r got a finite SE of tens of log units.
    boundary = vcat(falses(length(θ) - 1), _dispersion_group_boundary([fit.r]))
    return _FamilyCI(θ, nll, names, vcat(fill(:linear, length(θ) - 1), :log), sim, refit, boundary, nothing,
                     vcat(falses(length(θ) - 1), true))
end

# --- Zero-inflated NB + shared site-X (dual γz/γc; Λz=0; shared scalar r) ---
function _family_ci(fit::ZINBCovFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    X === nothing && throw(ArgumentError(
        "confint on a ZINBCovFit needs the design `X`: confint(fit, Y; method=…, X=X)"))
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K)
    Xfit, γ_free_idx = _slice_fixed_X(X, fit.γ_fixed)
    _ci_check_design(fit, X, Y, p)
    q = length(γ_free_idx)
    γz_free = fit.γz[γ_free_idx]
    γc_free = fit.γc[γ_free_idx]
    θ = vcat(fit.βz, γz_free, fit.βc, γc_free, pack_lambda(fit.Λc), log(fit.r))
    nll = function (θv, Yd = Y)       # `Yd`: a bootstrap refit passes its own data
        βz = θv[1:p]
        γz = θv[(p + 1):(p + q)]
        βc = θv[(p + q + 1):(2p + q)]
        γc = θv[(2p + q + 1):(2p + 2q)]
        Λc = unpack_lambda(θv[(2p + 2q + 1):(2p + 2q + rr)], p, K)
        r = exp(θv[2p + 2q + rr + 1])
        Oz = _build_offset(Xfit, γz)
        Oc = _build_offset(Xfit, γc)
        v = try
            -zinb_marginal_loglik_laplace(Yd, Λc, βz, βc, r;
                                         offsetz = Oz, offsetc = Oc,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Int, p, n)
        Oz = _build_offset(X, fit.γz)
        Oc = _build_offset(X, fit.γc)
        @inbounds for s in 1:n
            ηc = fit.βc .+ view(Oc, :, s) .+ fit.Λc * randn(rng, K)
            for t in 1:p
                π = inv(1 + exp(-(fit.βz[t] + Oz[t, s])))
                μ = exp(ηc[t])
                Yb[t, s] = rand(rng) < π ? 0 : rand(rng, _nb2_sampler(μ, fit.r))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_zinb_gllvm_cov(Yb; X = X, K = K, γ_fixed = fit.γ_fixed, _warn_zero_columns = false,
                               _flag_flat_size = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        θb = vcat(fb.βz, fb.γz[γ_free_idx], fb.βc, fb.γc[γ_free_idx], pack_lambda(fb.Λc), log(fb.r))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik,
                upper_boundary = fb.converged ? _nb2_flat_size_boundary(θv -> nll(θv, Yb), θb) : nothing)
    end
    names = vcat(["betaz[$t]" for t in 1:p],
                 ["gammaz[$k]" for k in γ_free_idx],
                 ["betac[$t]" for t in 1:p],
                 ["gammac[$k]" for k in γ_free_idx],
                 _confint_lambda_term_names("Lambda", p, K),
                 "r")
    boundary = vcat(falses(length(θ) - 1), _dispersion_group_boundary([fit.r]))   # T14 F1
    return _FamilyCI(θ, nll, names, vcat(fill(:linear, length(θ) - 1), :log), sim, refit, boundary, nothing,
                     vcat(falses(length(θ) - 1), true))
end

# --- Zero-inflated binomial ------------------------------------------------
function _family_ci(fit::ZIBFit, Y::AbstractMatrix;
                    offset = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λc); n = size(Y, 2); rr = rr_theta_len(p, K); Ntr = fit.N
    θ = vcat(fit.βz, fit.βc, pack_lambda(fit.Λc))
    nll = function (θv)
        βz = θv[1:p]; βc = θv[(p + 1):(2p)]
        Λc = unpack_lambda(θv[(2p + 1):(2p + rr)], p, K)
        v = try
            -zib_marginal_loglik_laplace(Y, Λc, βz, βc, Ntr; offsetc = offset, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Int, p, n)
        @inbounds for s in 1:n
            ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
            for t in 1:p
                π = inv(1 + exp(-fit.βz[t])); μ = inv(1 + exp(-ηc[t]))
                Yb[t, s] = rand(rng) < π ? 0 : rand(rng, Binomial(Ntr, μ))
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_zib_gllvm(Yb; K = K, N = Ntr, offset = offset) catch e; _ci_swallowed(e); return nothing end
        return (θ = vcat(fb.βz, fb.βc, pack_lambda(fb.Λc)), converged = fb.converged,
                loglik = fb.loglik)
    end
    return _FamilyCI(θ, nll, _twopart_lin_names(p, K), fill(:linear, length(θ)), sim, refit)
end

# --- gllvmTMB zi_* twin (ZiFit) ---------------------------------------------
function _family_ci(fit::ZiFit, Y::AbstractMatrix;
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K)
    fam = _zi_marker(fit.family)
    isnb = fit.family === :zi_nbinom2
    # Same intercept order as `coef` and the other two-part adapters: zero-inflation
    # logits, then count intercepts. The fitter's own Optim vector is the reverse.
    θ = isnb ? vcat(fit.logit_zi, fit.β, pack_lambda(fit.Λ), log.(fit.phi)) :
                vcat(fit.logit_zi, fit.β, pack_lambda(fit.Λ))
    trials = fit.trials
    floor = fit.eigmin_floor
    nll = function (θv)
        lz = θv[1:p]; β = θv[(p + 1):(2p)]
        Λ = unpack_lambda(θv[(2p + 1):(2p + rr)], p, K)
        phi = isnb ? exp.(θv[(2p + rr + 1):(3p + rr)]) : nothing
        v = try
            -zi_marginal_loglik_laplace(fam, Y, Λ, β, lz; phi = phi, trials = trials,
                                        eigmin_floor = floor,
                                        maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = zeros(Int, p, n)
        @inbounds for s in 1:n
            ηc = fit.β .+ fit.Λ * randn(rng, K)
            for t in 1:p
                π = inv(1 + exp(-fit.logit_zi[t]))
                if rand(rng) < π
                    Yb[t, s] = 0
                elseif fit.family === :zi_poisson
                    Yb[t, s] = rand(rng, Poisson(exp(ηc[t])))
                elseif fit.family === :zi_nbinom2
                    φ = fit.phi[t]
                    μ = exp(ηc[t])
                    Yb[t, s] = rand(rng, _nb2_sampler(μ, φ))
                else
                    Nt = trials[t, s]
                    μ = inv(1 + exp(-ηc[t]))
                    Yb[t, s] = rand(rng, Binomial(Nt, μ))
                end
            end
        end
        return Yb
    end
    refit = function (Yb)
        kw = (K = K, iterations = 400, eigmin_floor = floor)
        fb = try
            if fit.family === :zi_poisson
                fit_zi_gllvm(Yb; family = ZiPoisson(), kw...)
            elseif fit.family === :zi_nbinom2
                fit_zi_gllvm(Yb; family = ZiNbinom2(), kw...)
            else
                fit_zi_gllvm(Yb; family = ZiBinomial(), trials = trials, kw...)
            end
        catch e
            _ci_swallowed(e)
            return nothing
        end
        θb = isnb ? vcat(fb.logit_zi, fb.β, pack_lambda(fb.Λ), log.(fb.phi)) :
                    vcat(fb.logit_zi, fb.β, pack_lambda(fb.Λ))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik)
    end
    names = vcat(["betaz[$t]" for t in 1:p],
                 ["betac[$t]" for t in 1:p],
                 _confint_lambda_term_names("Lambda", p, K))
    isnb && append!(names, ["phi[$t]" for t in 1:p])
    kinds = vcat(fill(:linear, 2p + rr), isnb ? fill(:log, p) : Symbol[])
    # A `phi[t]` at the Poisson limit (or the opposite end) is conditioned out of the Wald
    # Hessian, as `r` is for ZINBFit (T14 F1).
    boundary = vcat(falses(2p + rr), isnb ? _dispersion_group_boundary(fit.phi) : Bool[])
    return _FamilyCI(θ, nll, names, kinds, sim, refit, boundary)
end

# Working vector [pack_lambda(Λ); τ] in the NATURAL cutpoint parameterisation
# (the fitter optimises ψ-increments, but the MLE τ̂ is strictly ordered, so the
# Wald Hessian / profile / bootstrap all run directly in τ-space — the
# interpretable scale). The ordinal marginal clamps category probabilities at
# 1e-12, so the small perturbations used by the Hessian / refits stay finite even
# if a τ momentarily loses ordering.
function _family_ci(fit::OrdinalFit, Y::AbstractMatrix;
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    fit.alpha_lv === nothing || throw(ArgumentError(
        "confint for fit_ordinal_gllvm(...; X_lv=...) is not carried by confint(fit, Y); " *
        "use confint_lv_effects(fit, Y, X_lv) for Wald intervals on B_lv, " *
        "or extract_lv_effects(fit) for point estimates"))
    Yo, M = _ci_ordinal_missing(Y, mask) # `missing` cells are unobserved, as in the fitter
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); C = fit.C
    θ = vcat(pack_lambda(fit.Λ), fit.τ)
    nll = function (θv)
        Λ = unpack_lambda(θv[1:rr], p, K)
        τ = θv[(rr + 1):(rr + C - 1)]
        v = try
            -ordinal_marginal_loglik_laplace(Yo, Λ, τ; link = fit.link, mask = M,
                                             _ordered_cutpoints = false,
                                             maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.Λ * randn(rng, K)
            for t in 1:p
                u = rand(rng); cum = 0.0; cat = C
                for c in 1:C
                    cum += _ord_prob(c, η[t], fit.τ, fit.link)
                    if u <= cum
                        cat = c; break
                    end
                end
                Yb[t, s] = cat
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_ordinal_gllvm(Yb; K = K, link = fit.link, mask = M, C = C,
                                   _warn_empty_categories = false) catch e; _ci_swallowed(e); return nothing end
        fb.C == C || return nothing                 # category-count mismatch ⇒ drop replicate
        return (θ = vcat(pack_lambda(fb.Λ), fb.τ), converged = fb.converged,
                loglik = fb.loglik)
    end
    names = vcat(_confint_lambda_term_names("Lambda", p, K), ["tau[$c]" for c in 1:(C - 1)])
    return _FamilyCI(θ, nll, names, fill(:linear, length(θ)), sim, refit)
end

# Per-trait ordinal cutpoints (twin τ₁=0): free natural-scale entries are
# τ[t,c] for c = 2:(C[t]−1). Wald / profile / bootstrap run in that τ-space
# (same natural-scale choice as shared-cutpoint OrdinalFit). Bridge ci_method
# guards stay until a separate bridge lift (do not edit bridge.jl here).
function _pack_free_tau_pertrait(τ::AbstractMatrix, C::AbstractVector{<:Integer})
    pieces = Float64[]
    @inbounds for t in eachindex(C)
        for c in 2:(C[t] - 1)
            push!(pieces, Float64(τ[t, c]))
        end
    end
    return pieces
end

function _unpack_free_tau_pertrait(θτ::AbstractVector, C::AbstractVector{<:Integer})
    p = length(C)
    Cmax = maximum(C)
    τ = fill(NaN, p, max(Cmax - 1, 0))
    pos = 1
    @inbounds for t in 1:p
        m = C[t] - 1
        m >= 1 || continue
        τ[t, 1] = 0.0
        for c in 2:m
            τ[t, c] = θτ[pos]
            pos += 1
        end
    end
    return τ
end

function _free_tau_pertrait_names(C::AbstractVector{<:Integer})
    names = String[]
    @inbounds for t in eachindex(C)
        for c in 2:(C[t] - 1)
            push!(names, "tau[$t,$c]")
        end
    end
    return names
end

# Working vector [β; pack_lambda(Λ); free τ] — τ₁ fixed at 0 per trait.
function _family_ci(fit::OrdinalPerTraitFit, Y::AbstractMatrix;
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    Yo, M = _ci_ordinal_missing(Y, mask) # `missing` cells are unobserved, as in the fitter
    p, K = size(fit.Λ); n = size(Y, 2); rr = rr_theta_len(p, K); C = fit.C
    ncut = sum(C .- 2)
    τ_free = _pack_free_tau_pertrait(fit.τ, C)
    length(τ_free) == ncut || throw(ArgumentError(
        "OrdinalPerTraitFit free cutpoint length $(length(τ_free)) ≠ sum(C−2)=$ncut"))
    θ = vcat(fit.β, pack_lambda(fit.Λ), τ_free)
    nll = function (θv)
        β = θv[1:p]
        Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        τ = _unpack_free_tau_pertrait(θv[(p + rr + 1):(p + rr + ncut)], C)
        v = try
            -ordinal_marginal_loglik_laplace_pertrait(Yo, Λ, β, τ, C;
                link = fit.link, mask = M, _ordered_cutpoints = false,
                maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        @inbounds for s in 1:n
            η = fit.β .+ fit.Λ * randn(rng, K)
            for t in 1:p
                τt = _trait_cutpoints(fit.τ, C, t)
                u = rand(rng); cum = 0.0; cat = C[t]
                for c in 1:C[t]
                    cum += _ord_prob(c, η[t], τt, fit.link)
                    if u <= cum
                        cat = c; break
                    end
                end
                Yb[t, s] = cat
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try fit_ordinal_gllvm_pertrait(Yb; K = K, link = fit.link, mask = M, C = C,
                                            _warn_empty_categories = false) catch e; _ci_swallowed(e); return nothing end
        fb.C == C || return nothing
        return (θ = vcat(fb.β, pack_lambda(fb.Λ), _pack_free_tau_pertrait(fb.τ, C)),
                converged = fb.converged, loglik = fb.loglik)
    end
    names = vcat(["beta[$t]" for t in 1:p],
                 _confint_lambda_term_names("Lambda", p, K),
                 _free_tau_pertrait_names(C))
    return _FamilyCI(θ, nll, names, fill(:linear, length(θ)), sim, refit)
end

# Working vector [β; γ_free; pack_lambda(Λ); free τ]. Needs design `X`.
function _family_ci(fit::OrdinalPerTraitCovFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    _ci_refuse_mask(fit, mask, Y)
    X === nothing && throw(ArgumentError(
        "confint on an OrdinalPerTraitCovFit needs the design `X` " *
        "(the same array passed to fit_ordinal_gllvm_pertrait_cov): " *
        "confint(fit, Y; method=…, X=X)"))
    Y, M = _ci_missing_cells(Y, 1)   # `missing` cells are unobserved, as in the fitter
    p, K = size(fit.Λ); n = size(Y, 2); q_full = length(fit.γ); rr = rr_theta_len(p, K)
    C = fit.C; ncut = sum(C .- 2)
    length(fit.γ_fixed) == q_full || throw(ArgumentError(
        "fit.γ_fixed length ($(length(fit.γ_fixed))) must equal length(fit.γ) = $q_full"))
    Xfit, γ_free_idx = _slice_fixed_X(X, fit.γ_fixed)
    _ci_check_design(fit, X, Y, p)
    q = length(γ_free_idx)
    γ_free = fit.γ[γ_free_idx]
    τ_free = _pack_free_tau_pertrait(fit.τ, C)
    length(τ_free) == ncut || throw(ArgumentError(
        "OrdinalPerTraitCovFit free cutpoint length $(length(τ_free)) ≠ sum(C−2)=$ncut"))
    θ = vcat(fit.β, γ_free, pack_lambda(fit.Λ), τ_free)
    nll = function (θv)
        β = θv[1:p]
        γ = θv[(p + 1):(p + q)]
        Λ = unpack_lambda(θv[(p + q + 1):(p + q + rr)], p, K)
        τ = _unpack_free_tau_pertrait(θv[(p + q + rr + 1):(p + q + rr + ncut)], C)
        O = _build_offset(Xfit, γ)
        v = try
            -ordinal_marginal_loglik_laplace_pertrait(Y, Λ, β, τ, C;
                link = fit.link, mask = M, offset = O, _ordered_cutpoints = false,
                maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = Matrix{Int}(undef, p, n)
        O = _build_offset(X, fit.γ)
        @inbounds for s in 1:n
            η = fit.β .+ view(O, :, s) .+ fit.Λ * randn(rng, K)
            for t in 1:p
                τt = _trait_cutpoints(fit.τ, C, t)
                u = rand(rng); cum = 0.0; cat = C[t]
                for c in 1:C[t]
                    cum += _ord_prob(c, η[t], τt, fit.link)
                    if u <= cum
                        cat = c; break
                    end
                end
                Yb[t, s] = cat
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_ordinal_gllvm_pertrait_cov(Yb; X = X, K = K, link = fit.link,
                                           mask = M, γ_fixed = fit.γ_fixed, C = C)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        fb.C == C || return nothing
        return (θ = vcat(fb.β, fb.γ[γ_free_idx], pack_lambda(fb.Λ),
                         _pack_free_tau_pertrait(fb.τ, C)),
                converged = fb.converged, loglik = fb.loglik)
    end
    names = vcat(["beta[$t]" for t in 1:p],
                 ["gamma[$k]" for k in γ_free_idx],
                 _confint_lambda_term_names("Lambda", p, K),
                 _free_tau_pertrait_names(C))
    return _FamilyCI(θ, nll, names, fill(:linear, length(θ)), sim, refit)
end

# Unordered categorical FE softmax (v1; twin fid 16): packing
# [β₂…β_K; γ₂ (p); …; γ_K (p)] with η₁≡0. No LV / no φ. Design `X` is n×p
# (site covariates), not the 3-array GllvmCovFit layout — pass via kwargs as
# AbstractMatrix. No-X fits omit X.
function _multinomial_ci_names(n_categories::Integer, n_covariates::Integer)
    names = String["beta[$k]" for k in 2:n_categories]
    @inbounds for k in 2:n_categories
        for j in 1:n_covariates
            push!(names, "gamma[$k,$j]")
        end
    end
    return names
end

function _family_ci(fit::MultinomialFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                    kwargs...)
    K = fit.n_categories
    p = size(fit.γ, 2)
    n = size(Y, 2)
    if p == 0
        X === nothing || throw(ArgumentError(
            "MultinomialFit was fit without covariates; omit X in confint"))
    else
        X === nothing && throw(ArgumentError(
            "confint on a covariate MultinomialFit needs the design `X` " *
            "(the same n×p matrix passed to fit_multinomial_gllvm): " *
            "confint(fit, Y; method=…, X=X)"))
        size(X) == (n, p) || throw(DimensionMismatch(
            "multinomial confint X must be n×p = ($n, $p); got $(size(X))"))
    end
    θ = copy(fit.theta_packed)
    length(θ) == multinomial_pack_len(K, p) || throw(DimensionMismatch(
        "MultinomialFit.theta_packed length $(length(θ)) ≠ (K-1)(1+p) = " *
        "$(multinomial_pack_len(K, p))"))
    nll = function (θv)
        v = try
            -multinomial_loglik(Y, θv; X = X, n_categories = K)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = Matrix{Int}(undef, 1, n)
        xbuf = p == 0 ? Float64[] : Vector{Float64}(undef, p)
        @inbounds for i in 1:n
            if p > 0
                for j in 1:p
                    xbuf[j] = X[i, j]
                end
            end
            η = multinomial_eta(fit.β, fit.γ, xbuf)
            # Softmax draw (η₁≡0 already in multinomial_eta).
            m = η[1]
            for k in 2:K
                η[k] > m && (m = η[k])
            end
            s = 0.0
            for k in 1:K
                s += exp(η[k] - m)
            end
            u = rand(rng) * s
            cum = 0.0
            cat = K
            for k in 1:K
                cum += exp(η[k] - m)
                if u <= cum
                    cat = k
                    break
                end
            end
            Yb[1, i] = cat
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_multinomial_gllvm(Yb; X = X, n_categories = K, link = fit.link,
                                  _flag_empty = false)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        fb.n_categories == K || return nothing
        size(fb.γ, 2) == p || return nothing
        return (θ = copy(fb.theta_packed), converged = fb.converged, loglik = fb.loglik)
    end
    return _FamilyCI(θ, nll, _multinomial_ci_names(K, p), fill(:linear, length(θ)),
                     sim, refit)
end

# --- Covariate fit (GllvmCovFit: β + Xγ + Λz) ------------------------------
# Working vector [β; γ_free; pack_lambda(Λ); (log-dispersion)]. Fixed-zero γ
# entries are structural constraints, not free Hessian/profile/bootstrap terms.
# Requires the full (p,n,q) design `X` (and Binomial trial counts `N`) via
# confint(...; X=…, N=…); the free-column slice is reconstructed from fit.γ_fixed.
function _family_ci(fit::GllvmCovFit, Y::AbstractMatrix;
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    N::Union{Nothing, AbstractMatrix} = nothing,
                    mask = nothing,
                    newton_maxiter::Integer = 100, newton_tol::Real = 1e-9, kwargs...)
    fit.prior_metadata === nothing || throw(ArgumentError(
        "confint is not calibrated for prior-penalized GllvmCovFit estimates; refit without priors for ordinary ML intervals"))
    _ci_refuse_mask(fit, mask, Y)
    X === nothing && throw(ArgumentError("confint on a GllvmCovFit needs the design `X` (the same array passed to fit_gllvm_cov): confint(fit, Y; method=…, X=X)"))
    Y, M = _ci_missing_cells(Y, _cov_placeholder(fit.family))   # `missing` cells are unobserved, as in the fitter
    p, K = size(fit.Λ); n = size(Y, 2); q_full = length(fit.γ); rr = rr_theta_len(p, K)
    length(fit.γ_fixed) == q_full || throw(ArgumentError(
        "fit.γ_fixed length ($(length(fit.γ_fixed))) must equal length(fit.γ) = $q_full"))
    Xfit, γ_free_idx = _slice_fixed_X(X, fit.γ_fixed)
    _ci_check_design(fit, X, Y, p)
    _ci_check_cov_trials(fit, N, Y)
    q = length(γ_free_idx)
    lk = fit.link; has_disp = !isnan(fit.dispersion)
    Nm = N === nothing ? fill(1, p, n) : N
    γ_free = fit.γ[γ_free_idx]
    θ = has_disp ? vcat(fit.β, γ_free, pack_lambda(fit.Λ), log(fit.dispersion)) :
                   vcat(fit.β, γ_free, pack_lambda(fit.Λ))
    nll = function (θv)
        β = θv[1:p]; γ = θv[(p + 1):(p + q)]
        Λ = unpack_lambda(θv[(p + q + 1):(p + q + rr)], p, K)
        disp = has_disp ? exp(θv[p + q + rr + 1]) : NaN
        O = _build_offset(Xfit, γ)
        v = try
            # Inside the `try`: exp(log-dispersion) can underflow to 0.0 (see fit_gllvm_cov).
            fam = _cov_family(fit.family, disp)
            -_marginal_loglik_offset(fam, Y, Nm, Λ, β, O, lk; mask = M, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    sim = function (rng)
        Yb = Matrix{Float64}(undef, p, n)
        O = _build_offset(X, fit.γ); fam = _cov_family(fit.family, fit.dispersion)
        @inbounds for s in 1:n
            η = fit.β .+ view(O, :, s) .+ fit.Λ * randn(rng, K)
            for t in 1:p
                μ = linkinv(lk, _clamp_eta(lk, η[t]))
                Yb[t, s] = _cov_sample(fam, μ, Nm[t, s], rng)
            end
        end
        return Yb
    end
    refit = function (Yb)
        fb = try
            fit_gllvm_cov(Yb; family = fit.family, X = X, K = K, link = lk,
                          N = fit.family isa Binomial ? Nm : nothing,
                          mask = M, γ_fixed = fit.γ_fixed)
        catch e
            _ci_swallowed(e)
            return nothing
        end
        fb_γ_free = fb.γ[γ_free_idx]
        θb = has_disp ? vcat(fb.β, fb_γ_free, pack_lambda(fb.Λ), log(fb.dispersion)) :
                        vcat(fb.β, fb_γ_free, pack_lambda(fb.Λ))
        return (θ = θb, converged = fb.converged, loglik = fb.loglik)
    end
    names = vcat(["beta[$t]" for t in 1:p], ["gamma[$k]" for k in γ_free_idx],
                 _confint_lambda_term_names("Lambda", p, K))
    kinds = fill(:linear, length(names))
    if has_disp
        names = vcat(names, _cov_dispname(fit.family)); kinds = vcat(kinds, :log)
    end
    return _FamilyCI(θ, nll, names, kinds, sim, refit)
end

# ---------------------------------------------------------------------------
# Generic numerics
# ---------------------------------------------------------------------------

# Objectives in this package return a large FINITE penalty (`_PHYLO_PENALTY`,
# `_TWEEDIE_FAIL_PENALTY`, the bare 1e12 in constrained_ordination.jl) when they cannot be
# evaluated — near a domain edge, for instance. Differencing such an arm is not a curvature
# measurement: it produces enormous apparent curvature and therefore a VANISHING standard
# error. The failure direction is toward false certainty, which is the dangerous one.
#
# Measured before this guard existed: `fit_gp1_gllvm(fill(600, 40, 5); K = 1)` put α̂ about
# 0.05·h from the GP-1 domain edge, 17 stencil arms returned the sentinel, and the reported
# 95% interval for α was 4.8e-10 wide on an estimate of 1.7e-3 — with `pd_hessian` true.
const _FD_FAIL_THRESHOLD = 1e11

_fd_failed(v) = !isfinite(v) || abs(v) >= _FD_FAIL_THRESHOLD

# The default difference steps below are absolute for a parameter smaller than 1
# (`eps^(1/4) ≈ 1.2e-4` for `_fd_hessian`, `cbrt(eps) ≈ 6e-6` for `_grad_fd_hessian`).
# That is far too long for a sharply determined parameter: the coefficient of a
# covariate recorded in large units (elevation in metres, area in m², income) has a
# standard error of 1e-4 or less, so the stencil left the quadratic region of the
# objective and the differences measured something other than the curvature at the
# optimum. Measured on a Poisson fit with one covariate (p = 3, n = 80): the same data
# with the covariate multiplied by 1e4 gave slope standard errors 42%, 66% and 9% too
# large (`pd_hessian = true`); shifted by five of its standard deviations as well, they
# came out six times too small or `NaN`.
#
# The step length that matters is the step in units of the parameter's own curvature,
# `c = h * sqrt(H_ii)`: moving one coordinate by `h` raises a quadratic objective by
# `c² / 2`. When the default step has `c` above `_FD_CURV_STEP_MAX` the step is shortened
# to `c ≈ _FD_CURV_STEP_TARGET` and the diagonal entry recomputed (repeated, because the
# first curvature estimate is itself taken with the over-long step). A step is only ever
# shortened, and only when the measured curvature is finite and positive, so a
# well-scaled problem (`c ≤ _FD_CURV_STEP_MAX` at the default step) keeps the default
# step and its results bit for bit; failed arms still give `NaN` as before.
const _FD_CURV_STEP_MAX = 0.05
const _FD_CURV_STEP_TARGET = 0.01

# Step and diagonal second difference for coordinate `i`. Returns `(h, H_ii)`; `(h0, d0)`
# (the default step and its value, possibly `NaN`) whenever no shorter step applies.
function _fd_curvature_step(f, x::AbstractVector, i::Integer, h0::Real, f0::Real)
    second = function (h)
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        fp = f(xp); fm = f(xm)
        # NB `2 * f0`, not `2f0`: the latter lexes as the Float32 literal 2.0f0,
        # dropping the central term and corrupting every observed-information SE.
        return (_fd_failed(fp) || _fd_failed(fm)) ? NaN : (fp - 2 * f0 + fm) / h^2
    end
    d0 = second(h0)
    (isfinite(d0) && d0 > 0 && h0 * sqrt(d0) > _FD_CURV_STEP_MAX) || return (h0, d0)
    d = d0
    for _ in 1:20
        h = min(h0, _FD_CURV_STEP_TARGET / sqrt(d))
        d = second(h)
        (isfinite(d) && d > 0) || return (h0, d0)
        (h == h0 || 0.5 <= h * sqrt(d) / _FD_CURV_STEP_TARGET <= 2.0) && return (h, d)
    end
    return (h0, d0)
end

# Central-difference Hessian of `f` at `x`. Step ∝ eps^(1/4) (the optimum for
# the 3-point second derivative, balancing O(h²) truncation against O(eps/h²)
# rounding), shortened per coordinate by `_fd_curvature_step` where that step is long
# against the coordinate's own curvature. O(m²) function evaluations.
#
# Any entry whose stencil touches a failed arm is `NaN`. Callers already treat a non-finite
# Hessian as "not positive definite" and report `NaN` intervals, so a failure surfaces as
# "no interval" rather than as a confident wrong one.
function _fd_hessian(f, x::AbstractVector)
    m = length(x)
    h = [eps()^(1 / 4) * max(abs(x[i]), 1.0) for i in 1:m]
    H = Matrix{Float64}(undef, m, m)
    f0 = f(x)
    f0_bad = _fd_failed(f0)
    @inbounds for i in 1:m
        if f0_bad
            H[i, i] = NaN
        else
            h[i], H[i, i] = _fd_curvature_step(f, x, i, h[i], f0)
        end
    end
    @inbounds for i in 1:m, j in (i + 1):m
        xpp = copy(x); xpp[i] += h[i]; xpp[j] += h[j]
        xpm = copy(x); xpm[i] += h[i]; xpm[j] -= h[j]
        xmp = copy(x); xmp[i] -= h[i]; xmp[j] += h[j]
        xmm = copy(x); xmm[i] -= h[i]; xmm[j] -= h[j]
        a = f(xpp); b = f(xpm); c = f(xmp); d = f(xmm)
        H[i, j] = H[j, i] = any(_fd_failed, (a, b, c, d)) ? NaN :
                            (a - b - c + d) / (4 * h[i] * h[j])
    end
    return H
end

# Observed information from an exact gradient: central difference of `g` (∇nll),
# column by column, symmetrised. 2m gradient calls, against the 2m² objective calls
# of `_fd_hessian`; on the #552 NB2 + covariates fit (m = 71) that is 142 calls
# instead of about 10,000 Laplace evaluations. Step ∝ eps^(1/3), the optimum for a
# central first difference. Returns `nothing` when any gradient call fails (returns
# `nothing` or a non-finite entry), so the caller falls back to `_fd_hessian`.
# The step is shortened for a sharply determined coordinate by the rule of
# `_fd_curvature_step` (see the note above `_FD_CURV_STEP_MAX`); a coordinate whose
# default step is short enough keeps it, and its column, unchanged.
function _grad_fd_hessian(g, x::AbstractVector)
    m = length(x)
    H = Matrix{Float64}(undef, m, m)
    column = function (i, h)
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        gp = g(xp); gp === nothing && return nothing
        gm = g(xm); gm === nothing && return nothing
        (all(isfinite, gp) && all(isfinite, gm)) || return nothing
        return (gp .- gm) ./ (2h)
    end
    @inbounds for i in 1:m
        h = cbrt(eps()) * max(abs(x[i]), 1.0)
        col = column(i, h)
        col === nothing && return nothing
        for _ in 1:20
            d = col[i]
            (isfinite(d) && d > 0 && h * sqrt(d) > _FD_CURV_STEP_MAX) || break
            hn = _FD_CURV_STEP_TARGET / sqrt(d)
            cn = column(i, hn)
            (cn === nothing || !(isfinite(cn[i]) && cn[i] > 0)) && break
            col, h = cn, hn
        end
        H[:, i] .= col
    end
    return (H .+ H') ./ 2
end

# The Wald Hessian of an adapter: from its exact gradient when it has one (falling
# back to `_fd_hessian` if that fails), else `_fd_hessian` of its objective.
function _family_hessian(ad::_FamilyCI)
    if ad.grad !== nothing
        H = _grad_fd_hessian(ad.grad, ad.θ)
        H === nothing || return H
    end
    return _fd_hessian(ad.nll, ad.θ)
end

# Resolve a `parm` selector against the term names. `nothing` → all; an exact
# name, a group prefix ("beta", "Lambda"), a dispersion name ("r"/"phi"/"alpha"),
# or a vector of any of these.
function _family_select(parm, names::Vector{String})
    parm === nothing && return collect(eachindex(names))
    sels = parm isa AbstractVector ? parm : [parm]
    idx = Int[]
    for s in sels
        # `String(3)` is a MethodError; a position is not a selector here (R's `parm = 1` habit).
        s isa Union{AbstractString, Symbol} || throw(ArgumentError(
            "parm must be a term name, a group (\"beta\", \"Lambda\"), a dispersion name, or a vector " *
            "of these; got $(repr(s)) of type $(typeof(s)). Positions are not accepted: use the names " *
            "in the `term` column."))
        ss = String(s)
        exact = findall(==(ss), names)
        if !isempty(exact)
            append!(idx, exact)
        elseif ss in ("beta", "Lambda")
            pref = ss == "beta" ? "beta[" : "Lambda["
            append!(idx, findall(n -> startswith(n, pref), names))
        else
            grp = findall(n -> startswith(n, ss), names)
            isempty(grp) && throw(ArgumentError("parm selector \"$ss\" matched no terms"))
            append!(idx, grp)
        end
    end
    return unique(idx)
end

# Natural-scale point estimate for entry i (exp() for log-scale dispersion).
_family_estimate(ad::_FamilyCI, i::Integer) = ad.kinds[i] === :log ? exp(ad.θ[i]) : ad.θ[i]

# T14 F1 (docs/dev-log/core070/t14-nb2-wald-nan-diagnosis.md), per-parameter Wald
# degradation. When the FULL joint Hessian is not usable (Cholesky fails, or any
# resulting variance is non-finite/non-positive), the previous behaviour NaN'd
# EVERY parameter — including well-identified β/γ/Λ entries sharing a joint
# Hessian with one degenerate direction (e.g. a grouped-dispersion trait at the
# Poisson/near-Bernoulli/near-deterministic boundary, `dispersion_boundary`).
# R's `sdreport` degrades per-block instead. This conditions the KNOWN-boundary
# parameters (`known::Vector{Int}`, from a fit's own `dispersion_boundary` via
# `ad.boundary`) out of the joint Hessian and, if the remaining sub-Hessian is
# still not PD, greedily removes the remaining direction whose eigenvector has
# the largest weight on the smallest eigenvalue — the same numerical PD test
# (`isposdef`, a Cholesky attempt under the hood, i.e. the same machine-epsilon-
# scale tolerance already used above) applied to a shrinking index set, rather
# than a hand-rolled eigenvalue cutoff. Bounded to at most `m` iterations (can
# drop at most every parameter, at which point the old all-NaN behaviour is
# recovered exactly).
function _wald_boundary_indices(Hsym::Symmetric, known::Vector{Int})
    m = size(Hsym, 1)
    idx = Set(known)
    for _ in 1:m
        rem = sort(setdiff(1:m, idx))
        isempty(rem) && break
        Hsub = Symmetric(Hsym[rem, rem])
        isposdef(Hsub) && return sort(collect(idx))
        vals, vecs = eigen(Hsub)
        j = argmin(vals)
        worst_local = argmax(abs.(view(vecs, :, j)))
        push!(idx, rem[worst_local])
    end
    return sort(collect(idx))
end

# ---------------------------------------------------------------------------
# Wald
# ---------------------------------------------------------------------------
# `covariance = true` additionally returns `covariance`, the full inverse
# observed information over `sel` (used by `vcov(fit, Y)`). It is built from
# the same factorisation as the SEs and never regularised: when the joint
# Hessian is PD it is the full inverse; otherwise it is the inverse of the
# conditioned sub-Hessian on the retained indices. Rows/columns of any entry
# whose SE is NaN are NaN, off-diagonals are symmetrised (the solve is
# symmetric only up to rounding), and the diagonal is set to se.^2 so diag(vcov) is
# bit-identical to the squared SEs reported here.
function _family_wald(ad::_FamilyCI, sel::Vector{Int}, level::Real; hessian=nothing, covariance::Bool=false)
    m = length(ad.θ)
    H = hessian===nothing ? _family_hessian(ad) : hessian
    size(H)==(m,m) || throw(DimensionMismatch("Wald Hessian dimension mismatch"))
    se=fill(NaN,m);pd=false
    V=fill(NaN,m,m)
    boundary = copy(ad.boundary)
    boundary_terms = String[]
    if all(isfinite,H)
        Hsym = Symmetric((H .+ H') ./ 2)
        factor=try
            cholesky(Hsym;check=true)
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
        if factor!==nothing
            Σfull=factor \ Matrix{Float64}(I,m,m)
            variances=diag(Σfull)
            pd=all(v->isfinite(v) && v>0,variances)
            pd && (se .= sqrt.(variances); V .= Σfull)
        end
        # A size `r` in the flat region below 1e6 is a boundary too, by the rule its fitter
        # uses for `converged` (`_nb2_size_flat_verdict`): no standard error for `r`.
        pd && (boundary .|= ad.flat_size .& (se .> NB2_SIZE_LOGSE_FLAT))
        # T14 F1 (2026-09-03): a parameter the FIT flags as at a boundary
        # (`dispersion_boundary`) is conditioned out even when the joint
        # Hessian happens to be barely positive definite — otherwise a
        # Poisson-limit dispersion gets a meaningless huge "finite" SE and an
        # `Inf` bound, and the outcome flips with the optimizer's stopping
        # point (the seed-523 regime A/B knife edge). `pd_hessian` is `false`
        # whenever any term is conditioned out; R's sdreport NaNs that block.
        if pd && any(boundary)
            pd = false
            se .= NaN
        end
        if !pd
            # `pd_hessian` keeps its existing meaning below (true only when the
            # FULL joint Hessian's Cholesky succeeded with all-positive
            # variances) — this branch only fills in what it can on top of the
            # NaN default, it never flips `pd` back to true.
            for _ in 1:2      # the second pass only when a flat size `r` shows up in the first
                bidx = _wald_boundary_indices(Hsym, findall(boundary))
                rem = setdiff(1:m, bidx)
                se .= NaN
                V .= NaN
                if !isempty(rem)
                    Hsub = Symmetric((H[rem, rem] .+ H[rem, rem]') ./ 2)
                    if isposdef(Hsub)
                        Σsub = inv(Hsub)
                        V[rem, rem] .= Σsub
                        dΣ = diag(Σsub)
                        for (k, i) in enumerate(rem)
                            v = dΣ[k]
                            (isfinite(v) && v > 0) && (se[i] = sqrt(v))
                        end
                    end
                end
                boundary_terms = ad.names[bidx]
                flat = ad.flat_size .& (se .> NB2_SIZE_LOGSE_FLAT)
                any(flat) || break
                boundary .|= flat
            end
        end
    end
    z = quantile(Normal(), 0.5 + level / 2)
    term = String[]; est = Float64[]; lo = Float64[]; hi = Float64[]; ses = Float64[]
    for i in sel
        push!(term, ad.names[i]); push!(ses, se[i])
        θi = ad.θ[i]; sei = se[i]
        if ad.kinds[i] === :log
            push!(est, exp(θi))
            push!(lo, isfinite(sei) ? exp(θi - z * sei) : NaN)
            push!(hi, isfinite(sei) ? exp(θi + z * sei) : NaN)
        else
            push!(est, θi)
            push!(lo, isfinite(sei) ? θi - z * sei : NaN)
            push!(hi, isfinite(sei) ? θi + z * sei : NaN)
        end
    end
    result = (term = term, estimate = est, lower = lo, upper = hi, se = ses,
              method = :wald, pd_hessian = pd, boundary_terms = boundary_terms)
    covariance || return result
    bad = findall(!isfinite, se)
    V[bad, :] .= NaN
    V[:, bad] .= NaN
    V .= (V .+ V') ./ 2   # the solve is symmetric only up to rounding
    for i in 1:m
        isfinite(se[i]) && (V[i, i] = se[i]^2)
    end
    return merge(result, (covariance = V[sel, sel],))
end

# ---------------------------------------------------------------------------
# Profile likelihood
# ---------------------------------------------------------------------------

# Constrained refit: minimise nll over θ_{-i} with θ_i fixed at c. Returns
# (ℓ_profile, ok, θ_red_solution). Finite-difference gradient (nll is not
# AD-friendly through the Laplace mode-finder).
#
# `ok` requires BOTH `Optim.converged(res)` and a non-sentinel minimum (`_fit_verdict`,
# shared with the point-fit path — fit_verdict.jl). Checking `Optim.converged` alone is not
# enough: when `nll_red` lands on the `1e12` failure plateau its finite-difference gradient
# is exactly zero, so `Optim.converged` reports `g_converged = true` at iteration 0 even
# though nothing was actually minimised (#504).
function _family_profile_refit(ad::_FamilyCI, i::Integer, c::Real, θ_red_warm::AbstractVector;
                               g_tol::Real = 1e-4,
                               iterations::Integer = 200)
    m = length(ad.θ)
    cf = float(c)
    full = function (θr)
        θf = Vector{Float64}(undef, m)
        @inbounds for j in 1:(i - 1); θf[j] = θr[j]; end
        θf[i] = cf
        @inbounds for j in (i + 1):m; θf[j] = θr[j - 1]; end
        return θf
    end
    nll_red = θr -> ad.nll(full(θr))
    res = try
        Optim.optimize(nll_red, collect(Float64, θ_red_warm),
                       Optim.LBFGS(), Optim.Options(g_tol = g_tol, iterations = iterations);
                       autodiff = :finite)
    catch e
        _ci_swallowed(e)
        return (NaN, false, collect(Float64, θ_red_warm))
    end
    ll, converged, _ = _fit_verdict(res)
    converged || return (NaN, false, collect(Float64, θ_red_warm))
    return (ll, true, Optim.minimizer(res))
end

function _family_profile(ad::_FamilyCI, sel::Vector{Int}, level::Real;
                         profile_iterations::Integer = 200,
                         profile_g_tol::Real = 1e-4,
                         profile_max_expand::Integer = 20,
                         profile_max_bisect::Integer = 30)
    profile_iterations > 0 ||
        throw(ArgumentError("profile_iterations must be positive; got $profile_iterations"))
    isfinite(profile_g_tol) && profile_g_tol > 0 ||
        throw(ArgumentError("profile_g_tol must be positive and finite; got $profile_g_tol"))
    profile_max_expand > 0 ||
        throw(ArgumentError("profile_max_expand must be positive; got $profile_max_expand"))
    profile_max_bisect > 0 ||
        throw(ArgumentError("profile_max_bisect must be positive; got $profile_max_bisect"))
    m = length(ad.θ)
    cutoff = quantile(Chisq(1), level)
    ll_full = -ad.nll(ad.θ)
    warned_better = Ref(false)
    # Wald SEs to seed the bracket steps (cheap relative to the refits).
    H = _family_hessian(ad)
    se_all = fill(NaN, m)
    if all(isfinite, H)
        Σ = try inv(Symmetric((H .+ H') ./ 2)) catch e; _ci_swallowed(e); nothing end
        if Σ !== nothing
            for i in 1:m
                v = Σ[i, i]; (isfinite(v) && v > 0) && (se_all[i] = sqrt(v))
            end
        end
    end

    term = String[]; est = Float64[]; lo = Float64[]; hi = Float64[]; meth = Symbol[]
    for i in sel
        θi = float(ad.θ[i])
        sei = (isnan(se_all[i]) || se_all[i] ≤ 0) ? max(abs(θi) / 2, 0.1) : se_all[i]
        warm_lo = vcat(ad.θ[1:(i - 1)], ad.θ[(i + 1):m])
        warm_hi = copy(warm_lo)
        cold = copy(warm_lo)                       # the fitted values, never updated
        # One profile-deviance evaluation. The refit starts from the previous solution on this
        # side (`warm`). That start can sit in another local optimum: the outer bracket point is
        # far from θ̂, its solution can be a different basin (runaway loadings on binary, Beta
        # and ordinal fits), and every later refit started from it stayed there and reported a
        # deviance above the cutoff all the way back to the inner end. The root search then
        # collapsed onto that end, which is the Wald bound, and returned it as a profile bound
        # (Bernoulli probit, p = 4, n = 60: upper bound 0.7371 where the profile deviance is
        # 2.99; the crossing is near 0.812). The profile deviance is a minimum over the other
        # parameters, so a value below the cutoff is safe as it stands, and a value at or above
        # it (or a failed refit) is checked by a second refit from the fitted values; the better
        # optimum is kept. A start that gains less than rounding level changes nothing, so a
        # search that never leaves the basin of θ̂ takes the same path as before.
        function profile_dev(c, warm)
            ll, ok, sol = _family_profile_refit(ad, i, c, warm;
                                                g_tol = profile_g_tol,
                                                iterations = profile_iterations)
            if !(ok && 2 * (ll_full - ll) < cutoff)
                ll2, ok2, sol2 = _family_profile_refit(ad, i, c, cold;
                                                       g_tol = profile_g_tol,
                                                       iterations = profile_iterations)
                if ok2 && (!ok || ll2 > ll + 1e-8 * max(1.0, abs(ll)))
                    ll, ok, sol = ll2, true, sol2
                end
            end
            ok || return NaN, warm
            return _profile_deviance(ll_full, ll, "confint(method = :profile)", warned_better), sol
        end
        function dev_lo(c)
            dv, warm_lo = profile_dev(c, warm_lo)
            return dv
        end
        function dev_hi(c)
            dv, warm_hi = profile_dev(c, warm_hi)
            return dv
        end
        # Seed the first candidate near the Wald bound (θ̂ ± √cutoff·SE) so the
        # bracket is found in ~1 refit; false-position root-finding does the rest.
        # The step and the root finder's tolerances follow the parameter's own scale
        # (`_profile_step_init`, `_profile_tolerances`, as `profile_ci`): an absolute floor
        # of 1e-3 and an absolute x tolerance of 1e-4 are many SEs for a coefficient of a
        # covariate in large units.
        step = _profile_step_init(cutoff, Inf, sei)
        tol_x, tol_D = _profile_tolerances(cutoff, step)
        # Open lower end (2026-09-28). A log-scale parameter's profile deviance can
        # level off below the cutoff as the parameter goes to 0 (zero-truncated NB2
        # r on the #581 fixture draw 104: D ≈ 2.35 as r → 0), so no lower crossing
        # exists and the interval is open at 0. Check that first, with one refit at
        # 1e-6 × the estimate, so the lower bracket search (a refit per expansion
        # step; 583 s on draw 104) is not walked for nothing. The probe uses its own
        # warm start, so a floor far from θ̂ cannot degrade the search's start. Only
        # a refit that converges with D below the cutoff claims the open end; a
        # failed or non-finite one falls through to the search as before.
        lower = NaN
        open_lower = false
        if ad.kinds[i] === :log
            ll_f, ok_f, _ = _family_profile_refit(ad, i, θi + log(1e-6), copy(warm_lo);
                                                  g_tol = profile_g_tol,
                                                  iterations = profile_iterations)
            D_floor = ok_f ? _profile_deviance(ll_full, ll_f, "confint(method = :profile)", warned_better) : NaN
            open_lower = isfinite(D_floor) && D_floor < cutoff
            open_lower && (lower = -Inf)
        end
        open_lower || (lower = _profile_bisect_side(dev_lo, θi, -step, cutoff;
                                                    max_expand = profile_max_expand,
                                                    max_bisect = profile_max_bisect,
                                                    tol_x = tol_x, tol_D = tol_D))
        upper = _profile_bisect_side(dev_hi, θi,  step, cutoff;
                                     max_expand = profile_max_expand,
                                     max_bisect = profile_max_bisect,
                                     tol_x = tol_x, tol_D = tol_D)
        if ad.kinds[i] === :log
            lower = isnan(lower) ? NaN : exp(lower)
            upper = isnan(upper) ? NaN : exp(upper)
        end
        push!(term, ad.names[i]); push!(est, _family_estimate(ad, i))
        push!(lo, lower); push!(hi, upper)
        push!(meth, (isnan(lower) && isnan(upper)) ? :failed :
                    (isnan(lower) || isnan(upper)) ? :partial : :profile)
    end
    return (term = term, estimate = est, lower = lo, upper = hi, status = meth, method = :profile)
end

# ---------------------------------------------------------------------------
# Parametric bootstrap (optionally threaded)
# ---------------------------------------------------------------------------
# `ad.refit(Yb)` returns one of:
#   - `nothing`                — refit failed outright (an exception, or the per-family
#                                 adapter already screened it out, as the AGHQ adapters do).
#   - a bare parameter vector   — legacy contract: only `isfinite` is checked. A refit that
#                                 stopped early or silently landed on the fitter's `1e12`/`-Inf`
#                                 failure sentinel is NOT caught by this path (#504); families
#                                 are migrated to the richer contract below one at a time.
#   - `(θ = ..., converged = ..., loglik = ...)` — the per-family adapter's own convergence
#                                 verdict. `loglik` is optional (default: assume finite). A
#                                 `false` `converged`, or a sentinel-valued `loglik`, is
#                                 rejected even though `θ` itself is finite (#504).
function _bootstrap_refit_ok(raw, m::Integer)
    raw === nothing && return (nothing, false)
    if raw isa AbstractVector
        return (raw, length(raw) == m && all(isfinite, raw))
    end
    θb = raw.θ
    ok = raw.converged && !_nll_failed(-float(get(raw, :loglik, 0.0))) &&
         length(θb) == m && all(isfinite, θb)
    return (θb, ok)
end

# Optional `upper_boundary` field on the richer contract (#542, option 3): a length-`m` Bool
# vector marking the parameters this refit ran to their upper numerical boundary (for the
# beta-binomial fitters, a Beta precision `φ >= _BB_PHI_STABLE`). Such a replicate is left
# out of the FLAGGED parameters' quantiles only: a converged refit with one dispersion at
# its limit is still a valid draw for every other parameter, as the point fit is. (It was
# once dropped from every quantile; where a per-group dispersion sits at the limit on most
# draws, that left no usable replicate and made the β and Λ intervals NaN too, #645.) The
# flag is informative: it says the sampling distribution of that parameter has mass at the
# boundary. When the flagged share of usable replicates (converged plus boundary) exceeds
# the upper tail `(1 - level)/2`, that parameter's upper bound is reported as `Inf` instead
# of a quantile of the interior draws. Adapters that never set the field are unaffected.
function _bootstrap_upper_boundary(raw, m::Integer)
    (raw === nothing || raw isa AbstractVector) && return nothing
    ub = get(raw, :upper_boundary, nothing)
    (ub === nothing || length(ub) != m || !any(ub)) && return nothing
    return ub
end

# Optional `no_maximum` field on the richer contract: the species (rows of `Y`) for which the
# fitter reported that the likelihood of this draw has no finite maximum. Such a refit has
# `converged = false` and is left out. The refit itself stays silent, and one warning after the
# loop says how many draws that was, how many were kept, and which species caused it. Each
# element of `nomax` belongs to one draw; `kept` is the result's `n_converged`.
function _warn_bootstrap_no_maximum(nomax::Vector{Vector{Int}}, kept::Integer)
    nout = count(!isempty, nomax)
    nout == 0 && return nothing
    n_boot = length(nomax)
    all_sp = reduce(vcat, nomax)
    sp = sort!(unique(all_sp))
    ndraws = [count(==(t), all_sp) for t in sp]
    ord = sortperm(ndraws; rev = true)                   # most frequent first, then by row
    which = join(("$(sp[i]) ($(ndraws[i]))" for i in first(ord, 10)), ", ") *
            (length(sp) > 10 ? " and $(length(sp) - 10) more" : "")
    few = kept < 10 ? " At least 10 are needed, so every bound is NaN." : ""
    nother = n_boot - kept - nout
    other = nother > 0 ? " In $nother more the refit failed or did not converge." : ""
    @warn "confint(method = :bootstrap): $kept of $n_boot draws were kept.$few " *
          (nout == 1 ? "1 was" : "$nout were") * " left out because the likelihood of the " *
          "simulated table has no finite maximum: a species has only one positive value, or " *
          "positive values that are all equal (with one common sdlog: every species is like " *
          "that). Species (row of Y, with its number of such draws in brackets): $which.$other " *
          "Intervals from few draws are unreliable: raise `n_boot`, or leave these species out " *
          "of the fit."
    return nothing
end

function _family_bootstrap(ad::_FamilyCI, sel::Vector{Int}, level::Real,
                           n_boot::Integer, seed::Integer, parallel::Bool; retain_replicates::Bool=false)
    # Same rule and message as the Gaussian route (confint_bootstrap.jl); n_boot = 0 used to
    # return all-NaN intervals with n_converged = 0 and no message.
    n_boot ≥ 1 || throw(ArgumentError("n_boot must be ≥ 1; got $n_boot"))
    # Surface a deliberate "not supported" error before the replicate loop.
    # A stub simulate used to become n_converged = 0 and all-NaN intervals.
    try
        ad.simulate(MersenneTwister(seed))
    catch e
        _ci_swallowed(e)
        msg = sprint(showerror, e)
        occursin("not supported", msg) && throw(ArgumentError(msg))
    end
    m = length(ad.θ)
    reps = fill(NaN, n_boot, m)
    ok = fill(false, n_boot)   # Vector{Bool} (one byte/elt) — safe for concurrent distinct-index writes (a BitVector is not)
    bnd = fill(false, n_boot, m)   # per-replicate `upper_boundary` flags (Matrix{Bool}, same reason)
    nomax = [Int[] for _ in 1:n_boot]   # per-replicate `no_maximum` species
    work = function (b)
        rng = MersenneTwister(seed + b)
        raw = _family_catch_or(nothing) do
            ad.refit(ad.simulate(rng))     # guard both sim + refit so one bad replicate can't crash the run
        end
        raw isa NamedTuple && (nomax[b] = get(raw, :no_maximum, nomax[b]))
        θb, good = _bootstrap_refit_ok(raw, m)
        ub = _bootstrap_upper_boundary(raw, m)
        if ub !== nothing
            @inbounds bnd[b, :] .= ub   # counted below for the Inf upper-bound rule
            if good                     # a converged refit still informs the other parameters
                @inbounds for j in 1:m
                    ub[j] || (reps[b, j] = θb[j])
                end
            end
        elseif good
            @inbounds reps[b, :] .= θb
            ok[b] = true
        end
        return nothing
    end
    if parallel
        Threads.@threads for b in 1:n_boot
            work(b)
        end
    else
        for b in 1:n_boot
            work(b)
        end
    end
    _warn_bootstrap_no_maximum(nomax, count(ok))

    _align_bootstrap_lambda_blocks!(reps, _lambda_bootstrap_blocks_from_names(ad.names, ad.θ))

    a = (1 - level) / 2
    n_use = count(ok) + count(b -> any(view(bnd, b, :)), 1:n_boot)
    term = String[]; est = Float64[]; lo = Float64[]; hi = Float64[]
    for i in sel
        col = Float64[]
        for b in 1:n_boot
            isnan(reps[b, i]) || push!(col, ad.kinds[i] === :log ? exp(reps[b, i]) : reps[b, i])
        end
        push!(term, ad.names[i]); push!(est, _family_estimate(ad, i))
        if length(col) ≥ 10
            push!(lo, quantile(col, a)); push!(hi, quantile(col, 1 - a))
        else
            push!(lo, NaN); push!(hi, NaN)
        end
        # More than the upper tail of usable replicates sat at this parameter's upper
        # boundary: the bound is not finite (#542, option 3; see `_bootstrap_upper_boundary`).
        n_use > 0 && count(view(bnd, :, i)) / n_use > a && (hi[end] = Inf)
    end
    result=(term = term, estimate = est, lower = lo, upper = hi,
            n_converged = count(ok), method = :bootstrap)
    return retain_replicates ? merge(result,(replicates=reps,converged=ok,seed=seed,)) : result
end

# The variational marginals (`<family>_marginal_loglik_va`) take no `link`: each is derived
# for its family's canonical link, and the variational fitters refuse any other
# (`_va_require_canonical_link`). `objective = :va` on a fit made with another link therefore
# differenced the canonical-link ELBO at the estimates of a different model, and returned
# its standard errors with no message (probit binomial, p = 4, n = 120: 0.21 against the
# fit's own 0.15, `pd_hessian = true`). Refused here for the same reason the fitters refuse.
_ci_va_canonical_link(::Union{PoissonFit, NBFit, GammaFit, DeltaGammaFit}) = LogLink()
_ci_va_canonical_link(::Union{BinomialFit, BetaFit}) = LogitLink()
_ci_va_canonical_link(fit) = nothing

function _ci_va_require_canonical_link(fit)
    canonical = _ci_va_canonical_link(fit)
    (canonical === nothing || !hasproperty(fit, :link)) && return nothing
    typeof(fit.link) === typeof(canonical) || throw(ArgumentError(
        "confint: objective = :va is derived for the $(nameof(typeof(canonical))) only, and this " *
        "$(nameof(typeof(fit))) was made with link = $(nameof(typeof(fit.link))); the variational " *
        "standard errors would be those of a different model. Use objective = :laplace (the default)."))
    return nothing
end

# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
# Refuse Wald intervals and `vcov` on a fit whose `converged` flag is false (refs #780).
function _require_converged_for_wald!(fit, context::AbstractString)
    # The Student-t fitter sets `converged = false` when an estimated ν reaches its Gaussian
    # limit. The Wald route conditions such a ν out, so that alone is not a reason to refuse.
    fit isa StudentTFit && fit.nu_boundary && return nothing
    # The same for an NB2 size the data cannot estimate (ZINB, hurdle NB2, row effects): when it
    # is the only fault, only `r` loses its standard error and limits (#2020, #2046).
    hasproperty(fit, :size_flagged) && fit.size_flagged && return nothing
    hasproperty(fit, :converged) && !fit.converged &&
        throw(ArgumentError(
            "$context: the supplied fit did not converge (fit.converged = false); " *
            "Wald intervals and vcov need a converged maximum"))
end

# Argument validation and `_FamilyCI` adapter construction shared by
# `confint(fit::_CIFit, Y)` and `vcov(fit::_CIFit, Y)`.
function _family_confint_setup(fit, Y; method, level, N, X, mask, objective, newton_maxiter, newton_tol,
                               offset = nothing)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    Y, mask = _ci_missing_as_mask(fit, Y, mask)   # `missing` cells are unobserved, as in the fitter
    is_aghq=_is_aghq_fit(fit)
    objective===:fit && (objective=is_aghq ? :aghq : :laplace)
    is_aghq && objective!==:aghq && throw(ArgumentError("AGHQ intervals require the fitted frozen objective; use objective=:fit"))
    objective in (:laplace, :va, :aghq) && (objective!==:aghq || is_aghq) ||
        throw(ArgumentError("objective must select :fit or an available estimator; got :$objective"))
    if objective === :va && !(fit isa Union{PoissonFit, NBFit, BinomialFit, BetaFit, GammaFit, ExponentialFit, DeltaGammaFit})
        throw(ArgumentError("objective=:va is only available for Poisson/NB/Binomial/Beta/Gamma/Exponential/Delta-Gamma fits"))
    end
    if objective === :va && method !== :wald
        throw(ArgumentError("objective=:va currently supports method=:wald only"))
    end
    objective === :va && _ci_va_require_canonical_link(fit)
    if objective === :va && mask !== nothing
        throw(ArgumentError("objective=:va is not routed for masked confidence intervals; use objective=:laplace"))
    end
    objective === :va && _va_check_response("confint(objective = :va)", Y)
    fit isa _NoMaskKeywordCIFit && _ci_refuse_mask(fit, mask, Y)
    O = nothing
    if offset !== nothing
        fit isa _OffsetCIFit || throw(ArgumentError(
            "confint: offset is not supported for $(nameof(typeof(fit))): its fitter takes no offset, so " *
            "a fit of this type was not made with one. Drop the offset keyword."))
        objective === :va && throw(ArgumentError(
            "confint: objective = :va has no offset route (the variational marginal takes no offset); " *
            "use objective = :laplace with the offset"))
        O = _ci_offset(offset, Y, mask === nothing ? nothing : _ci_mask(mask, Y))
    end
    fit isa _TrialsCIFit && _ci_check_trials(N, Y, mask === nothing ? nothing : _ci_mask(mask, Y))
    ad = _family_ci(fit, Y; N = N, X = X, objective = objective,
                    mask = mask, offset = O,
                    newton_maxiter = newton_maxiter, newton_tol = newton_tol)
    if !is_aghq
        # Log-likelihood of the variational objective at the fitted values, for the fits that
        # legitimately differ from the adapter's default (see `_check_ci_objective`).
        alt = function (kind::Symbol)
            try
                a = _family_ci(fit, Y; N = N, X = X, objective = :va, mask = nothing, offset = nothing,
                               newton_maxiter = newton_maxiter, newton_tol = newton_tol)
                return -a.nll(a.θ)
            catch e
                e isa InterruptException && rethrow()
                return NaN
            end
        end
        _check_ci_objective(fit, ad, Y, O, objective, alt)
    end
    method === :bootstrap || _ci_require_objective(fit, ad, Y)
    _ci_check_missing_cells(fit, ad, Y)
    return ad, is_aghq
end

function _family_inference_requires_y(caller::AbstractString, kwargs)
    hint = haskey(kwargs, :y) ?
        " It is the second positional argument, not the keyword y used on Gaussian " *
        "GllvmFit (confint(fit; y = y))." : ""
    throw(ArgumentError(
        "$caller requires the response matrix `Y` (the same matrix passed to the fitter): " *
        "$caller(fit, Y). A covariate fit also needs its design, X = X.$hint"))
end

"""
    confint(fit, Y; method = :wald, level = 0.95, parm = nothing, N = nothing,
            mask = nothing, offset = nothing,
            n_boot = 200, seed = 0, parallel = false, objective = :fit,
            newton_maxiter = 100, newton_tol = 1e-9,
            profile_iterations = 200, profile_g_tol = 1e-4,
            profile_max_expand = 20, profile_max_bisect = 30) -> NamedTuple

Confidence intervals for a non-Gaussian family GLLVM fit — the scalar-μ GLM
families (`PoissonFit`, `BinomialFit`, `NBFit`, `BetaFit`, `GammaFit`,
`TweedieFit`, `BetaBinomialFit`, `LognormalFit`, `TruncatedPoissonFit`,
`TruncatedNegBin2Fit`, `CensoredPoissonFit`, `StudentTFit`), shared-cutpoint `OrdinalFit`, per-trait
cutpoint `OrdinalPerTraitFit` / `OrdinalPerTraitCovFit` (free `tau[t,c]` for
`c≥2`; `τ₁=0` fixed; CovFit needs `X`), FE softmax `MultinomialFit`
(contrast `beta[k]` / `gamma[k,j]` for categories `k≥2`; `η₁≡0`; n×p `X` when
covariates were fit), the random-row-effect fit (`RowRandomFit`,
which adds a `sigma_row` term plus the underlying family's dispersion), and the
two-part families (`DeltaLogNormalFit`, `DeltaGammaFit`, `HurdlePoissonFit`,
`HurdleNBFit`, `ZIPFit`, `ZIPCovFit`, `ZINBFit`, `ZINBCovFit`, `ZIBFit`). `Y` is the same
response matrix passed to the fitter; it is needed to reconstruct the marginal
likelihood. For `BetaBinomialFit` (and a `Binomial`-family `RowRandomFit`) supply the
trial counts via `N` (default all-ones); a `BinomialFit` uses the trial counts it was
made with when `N` is not given. For
`ZIPCovFit` / `ZINBCovFit` (and other covariate fits) supply the design via `X`. For
`MultinomialFit` with covariates, `X` is the same n×p matrix passed to the fitter
(not the 3-array `GllvmCovFit` layout). For
response-mask fits, pass the same Boolean `mask` matrix used by the fitter;
masked cells are ignored by the likelihood and by bootstrap refits. A fit made from a `Y`
with `missing` cells takes that same `Y` here, with no `mask`: for the fit types whose
adapter has a mask route the `missing` cells are unobserved, as in the fitter, and the
result is that of the call with `mask`. A `mask` given as well is intersected with the
observed cells, so it cannot bring a `missing` cell back; a Laplace `PoissonFit` instead throws an
`ArgumentError` when the `mask` marks a `missing` cell as observed. A mask is refused
with an `ArgumentError` for the fit types whose adapter has no mask route (`TweedieFit`,
`BetaBinomialFit`, `OrderedBetaFit`, `RowEffectFit`, `GllvmCovFit`,
`OrdinalPerTraitCovFit`, `LognormalFit`, `StudentTFit`, `RowRandomFit`,
`DeltaLogNormalFit`, `DeltaGammaFit`, `BetaHurdleFit`, `QuadraticFit`, `HurdlePoissonFit`,
`HurdleNBFit`, `ZIPFit`, `ZIPCovFit`, `ZINBFit`, `ZINBCovFit`, `ZIBFit`, `ZiFit`, `MultinomialFit`),
rather than ignored; `OrdinalFit` and `OrdinalPerTraitFit` accept
it, combine it with any `missing` cells of `Y`, and pass it to bootstrap refits; an all-`true` mask
is the unmasked call. The first six types of that list (`TweedieFit` to
`OrdinalPerTraitCovFit`) do read the `missing` cells of `Y` as unobserved, as their fitters
do, in the Wald Hessian, the profile and the bootstrap refits. For these six, a `Y` that does
not reproduce `fit.loglik` is refused with an `ArgumentError`, for example the complete `Y` of
a fit made with `mask`. A complete `Y` of a continuous response (Tweedie, ordered beta, and Beta,
Gamma or Exponential row-effect and covariate fits) gets a warning instead, because rounding `Y`
after the fit has the same effect on a smaller scale.
`StudentTFit` with `ν` pinned at fit time reports Wald intervals for `β`, `Λ`
and `σ`. When `ν` was estimated, the same intervals are returned and `ν` itself
is excluded: a component with `ν > 1e6` is conditioned out of the Hessian (flat
Gaussian limit), and an interior `ν` stays in the curvature so the reported
standard errors are not conditional on it. Profile and bootstrap intervals are
still refused for an estimated `ν`.

**Offsets.** A fit made with an `offset` (the known additive term in
`η = β + offset + Λz`, such as log-exposure) is inferred on that offset: pass the same
`offset` you gave the fitter, `confint(fit, Y; offset = O)`, as you pass `N`, `X` and
`mask`. It may be a real scalar, a `p×n` matrix (traits × units, the layout of `Y`), a
`p×1` or `1×n` matrix, or a length-`p` vector (one per trait); a bare vector is refused
when `p == n` because it cannot be told from a per-unit vector. The Wald Hessian, the
profile refits and the bootstrap draws and refits all use it. For a `TweedieFit` the
keyword may be left out: `confint` then uses the offset stored in the fit. For the other
types below it does not use a stored offset. `confint` checks that the objective it
rebuilds reproduces `fit.loglik` at the fitted values and throws an `ArgumentError`
otherwise (a `TweedieFit` gets this refusal only when it has, or is given, an offset; without
one it is compared as above, so a complete `Y` that does not fit gets a warning): a fit made with an offset and a call without it (or with a different one) is
refused instead of returning the intervals of an offset-free model. On these fit types
the same check also refuses a wrong `N` or a dropped `mask`. The check compares like with
like: a variational fit (`fit_*_gllvm_va`, whose `loglik` is the ELBO) is compared with
the variational objective, and every other fit is rebuilt with the Laplace curvature it
recorded (`fit.hessian`), so a `hessian = :fisher` fit is differenced on the Fisher objective
it was maximised on. A Beta fit with a
link other than logit, or a Gamma fit with a link other than log, is refused with a
message saying that the fit's own objective could not be reproduced (a known issue with
non-default links: the fitter and `confint` do not build the same objective for them).
The check cannot see a wrong offset at cells that do not enter the likelihood (masked
cells; the `y = 0` cells of a hurdle or separate-predictor delta fit, where the offset
sits on the positive part only), and an offset error below about `3e-4` per cell passes;
the bootstrap draws do use the offset at those cells. AGHQ Poisson / binomial fits
keep their offset and need no keyword. Offsets are accepted for the fit types whose
fitters take one (`PoissonFit`, `BinomialFit`, `NBFit`, `NB1Fit`, `GP1Fit`, `BetaFit`,
`GammaFit`, `ExponentialFit`, `LognormalFit`, `TweedieFit`, the NB2 / NB1 / Beta / Gamma / Tweedie grouped-dispersion
fits without covariates, `TruncatedPoissonFit`, `TruncatedNegBin2Fit` and its per-trait
form, `CensoredPoissonFit`, and the delta, hurdle and zero-inflated families `DeltaLogNormalFit`,
`DeltaGammaFit`, `HurdlePoissonFit`, `HurdleNBFit`, `ZIPFit`, `ZINBFit`, `ZIBFit`). Any
other fit type refuses a non-`nothing` offset, and `objective = :va` has no offset route.

Term names are `beta[t]` / `Lambda[i,k]` (+ a dispersion `r`/`phi`/`alpha`/`sigma`) for
the GLM families, `beta[k]` / `gamma[k,j]` (category indices `k≥2`) for
`MultinomialFit`, `... + phi` for `BetaBinomialFit` (the Beta precision) and
`... + sigma_row (+ r/phi/alpha)` for `RowRandomFit`, and `betaz[t]` (occurrence / zero-inflation logits) / `betac[t]`
(positive / count intercepts) / `Lambda[i,k]` (+ `sigma`/`alpha`/`r`) for the
two-part families. `ZIPCovFit` / `ZINBCovFit` add free dual slopes `gammaz[k]` / `gammac[k]`
between the intercept blocks (`ZINBCovFit` also reports shared scalar `r` on the
`:log` scale). For `TweedieFit` the dispersion term is `phi`; the
power `p ∈ (1,2)` is held fixed at its fitted value, so only `phi` is profiled.
Wald and profile intervals of the Tweedie fits (this one and the grouped ones) therefore
leave out the uncertainty of an estimated power; bootstrap refits estimate it again
(a power fixed in the fit stays fixed).

`method` selects the inference:

  - `:wald`      — observed-information Wald intervals. The Hessian of the
                   negative Laplace log-likelihood is formed by central finite
                   differences at the MLE, inverted for the asymptotic
                   covariance. Returns an extra `pd_hessian::Bool`, and
                   `boundary_terms`: the terms held at their estimates because
                   they sit at a boundary, such as an NB2 size `r` that the data
                   cannot estimate. Those terms have `NaN` for `se`, `lower` and
                   `upper`, the others keep theirs, and `pd_hessian` is `false`.
                   Refused with an `ArgumentError` when `fit.converged` is
                   `false`, except for a `StudentTFit` with `fit.nu_boundary`
                   and a zero-inflated, hurdle NB2 or row-effect fit whose only
                   fault is a flagged NB2 size (`fit.size_flagged`).
  - `:profile`   — profile-likelihood intervals: invert `D(c)=2(ℓ̂−ℓ_p(c)) ~ χ²₁`
                   by bracket-then-bisection on each side (a constrained refit
                   per candidate). Returns an extra per-term `status` vector
                   (`:profile` / `:partial` / `:failed`). For a log-scale
                   parameter (dispersion, SD) whose deviance stays below the
                   cutoff down to 1e-6 × the estimate, the interval is open
                   at 0 and `lower = 0`. `profile_iterations`,
                   `profile_g_tol`, `profile_max_expand`, and
                   `profile_max_bisect` tune the constrained refits and
                   bracketing budget without changing the default route.
  - `:bootstrap` — parametric bootstrap: simulate `n_boot` datasets from the
                   fitted model, refit each, take percentile bounds. Set
                   `parallel = true` to run replicates over `Threads.@threads`
                   (each replicate seeds its own RNG `seed + b`, so multi-core
                   and single-core give identical results). A replicate whose
                   refit reports non-convergence, or a sentinel-valued
                   objective, on adapters that expose that signal, is
                   excluded from the percentile bounds (#504). Returns an
                   extra `n_converged::Int` (`n_boot - n_converged` were
                   rejected). For a `DeltaLogNormalFit` this includes the draws
                   that [`fit_delta_lognormal_gllvm`](@ref) reports as having no
                   finite maximum; one warning per call then gives their number,
                   the number of draws kept and the species. Not available for
                   `CensoredPoissonFit`, which throws an `ArgumentError`: use
                   `:wald` or `:profile`.

All methods return `term`, `estimate` (dispersion on its natural scale),
`lower`, `upper`, `method`, and `first_error`. `first_error` is `nothing` when no
objective evaluation or refit stopped with an error; otherwise it is the message of the
first error that was caught and turned into a failed evaluation (a `1e12` objective or a
failed refit), and `confint` gives one warning per call with the number of such errors.
Ctrl-C (`InterruptException`) stops the call; it is never counted as a failed evaluation.
With `parallel = true` on Julia 1.10 the call ends only when the other threads have
finished their replicates, with a `CompositeException`. Dispersion parameters (`r`, `phi`, `alpha`)
are parameterised on the log scale internally; their bounds are reported on the natural
(positive) scale.

`parm` subsets the terms by name: an exact name (`"beta[1]"`, `"Lambda[2,1]"`,
`"r"`), a group (`"beta"`, `"Lambda"`), or a vector of these. `N` supplies the
Binomial trial counts (default: those a `BinomialFit` was made with, otherwise all-ones).

`objective` selects which marginal the Hessian is taken from. The default
`:fit` uses the fitted AGHQ frozen-node objective for public Poisson AGHQ fits,
and the existing Laplace objective otherwise. AGHQ Wald uses automatic
second derivatives; profiles hold the final adaptation fixed, and bootstrap
refits use the stored AGHQ controls. AGHQ results identify their objective;
bootstrap additionally returns every packed replicate (NaN on failed refits)
and convergence flag. These are functional inference routes, not a coverage
validation. AGHQ rejects requests for Laplace or VA intervals to avoid changing
the estimator silently. `:laplace` explicitly selects Laplace for other fits. `:va` instead uses the negative variational (ELBO) marginal and is
available only for the scalar-μ GLM families (`PoissonFit`, `NBFit`,
`BinomialFit`, `BetaFit`, `GammaFit`, `ExponentialFit`) and `DeltaGammaFit` with
`method = :wald`; combine it with a VA fit (e.g. `fit_poisson_gllvm_va`) for
VA-consistent standard errors. Masked
confidence intervals currently require `objective = :laplace`.

```julia
fit = fit_poisson_gllvm(Y; K = 2)
confint(fit, Y; method = :wald)
confint(fit, Y; method = :profile, parm = "beta[1]")
confint(fit, Y; method = :bootstrap, n_boot = 500, parallel = true)
```
"""
confint(fit::_CIFit; kwargs...) = _family_inference_requires_y("confint", kwargs)
StatsAPI.vcov(fit::_CIFit; kwargs...) = _family_inference_requires_y("vcov", kwargs)
StatsAPI.coeftable(fit::_CIFit; kwargs...) = _family_inference_requires_y("coeftable", kwargs)

function confint(fit::_CIFit, Y::AbstractMatrix;
                 method::Symbol = :wald,
                 level::Real = 0.95,
                 parm = nothing,
                 N::Union{Nothing, AbstractMatrix} = nothing,
                 X::Union{Nothing, AbstractMatrix{<:Real}, AbstractArray{<:Real, 3}} = nothing,
                 mask = nothing,
                 offset = nothing,
                 n_boot::Integer = 200,
                 seed::Integer = 0,
                 parallel::Bool = false,
                 objective::Symbol = :fit,
                 newton_maxiter::Integer = 100,
                 newton_tol::Real = 1e-9,
                 profile_iterations::Integer = 200,
                 profile_g_tol::Real = 1e-4,
                 profile_max_expand::Integer = 20,
                 profile_max_bisect::Integer = 30)
    if fit isa StudentTFit && fit.estimated_nu && method !== :wald
        throw(ArgumentError(
            "StudentTFit: profile and bootstrap intervals are not available when ν was estimated. " *
            "Wald intervals cover the fixed effects, loadings and scales; ν is excluded."))
    end
    method in (:profile, :bootstrap) &&
        _check_optimizer_refit(fit, "confint(method=:$method)")
    ad, is_aghq = _family_confint_setup(fit, Y; method = method, level = level, N = N, X = X,
                                        mask = mask, objective = objective, offset = offset,
                                        newton_maxiter = newton_maxiter, newton_tol = newton_tol)
    sel = _studentt_wald_sel(fit, ad.names, _family_select(parm, ad.names))
    isempty(sel) && throw(ArgumentError("parm selector matched no parameters"))
    res, elog = _ci_collect() do
        if method === :wald
            _require_converged_for_wald!(fit, "confint")
            result=_family_wald(ad,sel,level;hessian=is_aghq ? ForwardDiff.hessian(ad.nll,ad.θ) : nothing)
            return is_aghq ? merge(result,(objective=:aghq,gradient_kind=:frozen_surrogate,)) : result
        elseif method === :profile
            result = _family_profile(ad, sel, level;
                                   profile_iterations = profile_iterations,
                                   profile_g_tol = profile_g_tol,
                                   profile_max_expand = profile_max_expand,
                                   profile_max_bisect = profile_max_bisect)
            return is_aghq ? merge(result,(objective=:aghq,gradient_kind=:frozen_surrogate,)) : result
        elseif method === :bootstrap
            result=_family_bootstrap(ad,sel,level,n_boot,seed,parallel;retain_replicates=is_aghq)
            return is_aghq ? merge(result,(objective=:aghq,gradient_kind=:frozen_surrogate,)) : result
        else
            throw(ArgumentError("method must be :wald, :profile, or :bootstrap; got :$method"))
        end
    end
    return _ci_finish(res, elog, "confint")
end

# Same keyword surface and validation as `confint(fit::_CIFit, Y)`; only the
# Wald method has a covariance.
function StatsAPI.vcov(fit::_CIFit, Y::AbstractMatrix;
                       method::Symbol = :wald,
                       level::Real = 0.95,
                       parm = nothing,
                       N::Union{Nothing, AbstractMatrix} = nothing,
                       X::Union{Nothing, AbstractMatrix{<:Real}, AbstractArray{<:Real, 3}} = nothing,
                       mask = nothing,
                       offset = nothing,
                       n_boot::Integer = 200,
                       seed::Integer = 0,
                       parallel::Bool = false,
                       objective::Symbol = :fit,
                       newton_maxiter::Integer = 100,
                       newton_tol::Real = 1e-9,
                       profile_iterations::Integer = 200,
                       profile_g_tol::Real = 1e-4,
                       profile_max_expand::Integer = 20,
                       profile_max_bisect::Integer = 30)
    method === :wald || throw(ArgumentError("vcov is the Wald (observed-information) covariance; method must be :wald"))
    # Without this the shared adapter refuses the call with a message that names `confint`.
    X === nothing && fit isa _DesignCIFit && throw(ArgumentError(
        "vcov: a $(nameof(typeof(fit))) needs the design `X` it was fitted with: vcov(fit, Y; X=X)"))
    ad, is_aghq = _family_confint_setup(fit, Y; method = method, level = level, N = N, X = X,
                                        mask = mask, objective = objective, offset = offset,
                                        newton_maxiter = newton_maxiter, newton_tol = newton_tol)
    sel = _studentt_wald_sel(fit, ad.names, _family_select(parm, ad.names))
    isempty(sel) && throw(ArgumentError("parm selector matched no parameters"))
    _require_converged_for_wald!(fit, "vcov")
    res, elog = _ci_collect() do
        _family_wald(ad, sel, level; hessian = is_aghq ? ForwardDiff.hessian(ad.nll, ad.θ) : nothing,
                     covariance = true)
    end
    _ci_warn_swallowed(elog, "vcov")
    return res.covariance
end

# ---------------------------------------------------------------------------
# Wald CIs for the SPDE-latent model. It needs the observation locations (not
# stored in the fit) to rebuild the projector, so it gets a dedicated entry
# rather than the generic confint(fit, Y) dispatch — but reuses the same Wald
# machinery (_FamilyCI + _family_wald).
# ---------------------------------------------------------------------------
"""
    confint_spde_latent(fit::SPDELatentFit, Y, locs; level=0.95, parm=nothing,
                        α=nothing, N=nothing, newton_maxiter=50, newton_tol=1e-9) -> NamedTuple

Wald confidence intervals for the SPDE-latent GLLVM. `Y` (p×M) and `locs` (M×2) must
match the fit. `α` is the SPDE order; it defaults to the one stored in the fit
(`fit.α`). `N` is the p×M trial-count matrix (as in `fit_spde_latent_gllvm`); when
omitted the trials stored in the fit are used, and a Binomial fit with no recorded
trials and any `Y > 1` throws an `ArgumentError`. Before the Hessian is taken, the
objective is evaluated at the fitted parameters and must reproduce `fit.loglik`
(to a loose tolerance); otherwise an `ArgumentError` is thrown, which catches a `Y`
or `locs` that differ from the fit. The check is skipped when an explicit `α` or
`N` differs from the fit's own, since that asks for a different model. β and Λ are reported on their natural scale; κ, τ, and any dispersion
on the positive scale. SEs come from the observed information (finite-difference
Hessian of the θ-marginal, which rebuilds the Matérn precision each evaluation).

The field enters only through `Lambda * u` with precision scaling `tau`, so
`(Lambda, tau)` and `(c * Lambda, c * tau)` have the same likelihood: only the ratio
`Lambda / tau` is identified. The `Lambda` rows and the `tau` row therefore keep their
estimates with `NaN` for the standard error and both bounds, and a warning says so. The
rows for `beta`, `kappa` and the dispersion come from the observed information with `tau`
held at its estimate; their standard errors do not depend on where `tau` is held.
`pd_hessian` is the positive-definiteness of that information, without `tau`.
"""
function confint_spde_latent(fit::SPDELatentFit, Y::AbstractMatrix, locs::AbstractMatrix;
                             level::Real = 0.95, parm = nothing,
                             α::Union{Nothing, Integer} = nothing,
                             N::Union{Nothing, AbstractMatrix} = nothing,
                             newton_maxiter::Integer = 50, newton_tol::Real = 1e-9)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    p, K = size(fit.Λ); rr = rr_theta_len(p, K)
    Cdiag, G = spde_fem(fit.nodes, fit.tris)
    A = spde_projector(fit.nodes, fit.tris, locs)
    αv = α === nothing ? fit.α : Int(α)
    other_model = αv != fit.α
    if N !== nothing
        size(N) == size(Y) ||
            throw(ArgumentError("N must be $(size(Y, 1))×$(size(Y, 2)) like Y; got $(size(N))"))
        Ntr = N
        other_model |= size(fit.N) == size(N) && fit.N != N
    elseif size(fit.N) == size(Y)
        Ntr = fit.N
    else
        fit.family isa Binomial && any(>(1), Y) &&
            throw(ArgumentError("Binomial SPDE-latent fit with Y > 1 needs the trial counts: pass N (p×M) to confint_spde_latent"))
        Ntr = ones(eltype(Y), size(Y))
    end
    nd = _spde_latent_disp_len(fit.family)
    dbase = p + rr + 2
    θ = vcat(fit.β, pack_lambda(fit.Λ), log(fit.κ), log(fit.τ),
             nd == 0 ? Float64[] : [log(fit.dispersion)])
    nll = function (θv)
        β = θv[1:p]; Λ = unpack_lambda(θv[(p + 1):(p + rr)], p, K)
        κ = exp(θv[p + rr + 1]); τ = exp(θv[p + rr + 2])
        fam = _spde_latent_make_family(fit.family, view(θv, (dbase + 1):(dbase + nd)))
        v = try
            Q = spde_precision(Cdiag, G, κ, τ; α = αv)
            -spde_latent_marginal_loglik(fam, Y, Ntr, Λ, β, fit.link, A, Q;
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            _ci_swallowed(e)
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    if !other_model
        # Guard against a Y, locs (or trials) that are not the ones the fit saw:
        # the Hessian would be taken at a point that is not this objective's optimum.
        ll = -nll(θ)
        isfinite(ll) && abs(ll - fit.loglik) ≤ 1e-4 * max(1.0, abs(fit.loglik)) ||
            throw(ArgumentError("the SPDE-latent objective at the fitted parameters is " *
                "$ll, not fit.loglik = $(fit.loglik): Y, locs (and N) must be the data " *
                "the fit was made with"))
    end
    names = vcat(["beta[$t]" for t in 1:p],
                 _confint_lambda_term_names("Lambda", p, K), "kappa", "tau")
    kinds = vcat(fill(:linear, p + rr), :log, :log)
    if nd > 0
        push!(names, "dispersion"); push!(kinds, :log)
    end
    sim   = _ -> error("bootstrap is not supported for SPDE-latent CIs")
    refit = _ -> nothing
    sel = _family_select(parm, names)
    isempty(sel) && throw(ArgumentError("parm selector matched no parameters"))
    # The likelihood is the same at (Λ, τ) and (cΛ, cτ), so the full Hessian is singular in
    # that direction and rounding alone decided whether it factored (#1228). τ is held at its
    # estimate and the information is taken in the other parameters. That is a choice of
    # scale only: the standard errors of β, κ and the dispersion are the same for every τ.
    iτ = p + rr + 2
    keep = setdiff(1:length(θ), iτ)
    full(θr) = vcat(θr[1:(iτ - 1)], θ[iτ], θr[iτ:end])
    ad = _FamilyCI(θ[keep], θr -> nll(full(θr)), names[keep], kinds[keep], sim, refit)
    res, elog = _ci_collect(() -> _family_wald(ad, collect(1:length(keep)), level))
    ci = _ci_finish(res, elog, "confint_spde_latent")
    unidentified = vcat((p + 1):(p + rr), iτ)
    any(in(unidentified), sel) &&
        @warn "confint_spde_latent: Lambda and tau are scale-identified as a ratio only, so their rows have NaN standard errors and bounds. The beta, kappa and dispersion rows are not affected." maxlog = 1
    row(col, i) = i in unidentified ? NaN : col[i < iτ ? i : i - 1]
    return (term = names[sel],
            estimate = [kinds[i] === :log ? exp(θ[i]) : θ[i] for i in sel],
            lower = [row(ci.lower, i) for i in sel], upper = [row(ci.upper, i) for i in sel],
            se = [row(ci.se, i) for i in sel], method = :wald, pd_hessian = ci.pd_hessian,
            boundary_terms = ci.boundary_terms,
            first_error = ci.first_error)
end

# ---------------------------------------------------------------------------
# Wald CIs for the predictor-informed latent-score trait effects B_lv = Λ·α'.
#
# The X_lv fitters (fit_*_gllvm(...; X_lv=...)) carry the packed working vector
# θ = [β; vec(α_lv); pack_lambda(Λ); (log-dispersion)] in `fit.theta_packed`,
# with objective `*_lv_nll_packed`. The user-facing estimand is the rotation-/
# sign-stable B_lv = Λ·α' — a DERIVED quantity, not a raw θ entry — so this entry
# takes the observed-information covariance Σ = inv(H) of θ̂ (finite-difference
# Hessian, as everywhere else in this file) and pushes it through the delta
# method onto B_lv: J = ∂vec(B_lv)/∂θ (finite difference of a cheap algebraic
# map), Cov(B_lv) = J Σ Jᵀ. B_lv is rotation-invariant for ANY K (Λ→ΛQ, α→αQ
# leaves Λα' fixed), so the interval is well-posed at K ≥ 1; at K = 1 it is also
# sign-identified. Profile and bootstrap paths are below.
# ---------------------------------------------------------------------------

# vec(B_lv) = vec(Λ(θ)·α_lv(θ)ᵀ) from the packed X_lv working vector.
function _lv_effects_from_packed(θ::AbstractVector, p::Integer, K::Integer, q_lv::Integer)
    rr = rr_theta_len(p, K)
    a  = reshape(θ[(p + 1):(p + q_lv * K)], q_lv, K)
    Λ  = unpack_lambda(θ[(p + q_lv * K + 1):(p + q_lv * K + rr)], p, K)
    return vec(Λ * a')
end

# Forward/central finite-difference Jacobian of a cheap vector map g: ℝᵐ → ℝⁿ.
function _fd_jacobian(g::Function, x::AbstractVector)
    f0 = g(x); m = length(x); nout = length(f0)
    J = Matrix{Float64}(undef, nout, m)
    @inbounds for j in 1:m
        h = eps()^(1 / 3) * max(abs(x[j]), 1.0)
        xp = copy(x); xp[j] += h
        xm = copy(x); xm[j] -= h
        J[:, j] = (g(xp) .- g(xm)) ./ (2h)
    end
    return J
end

# Shared post-Hessian delta-method core over the p·q_lv entries of vec(B_lv)
# (column-major: entry (t, c) at index t + (c−1)·p). `extractor(θ, p, K, q_lv)`
# maps the packed vector to vec(B_lv) (the layout differs Gaussian vs GLM).
function _lv_wald_t_unit_df(n_units::Integer, K::Integer)
    return max(Int(n_units) - Int(K) - 1, 1)
end

function _lv_wald_critical(level::Real, method::Symbol, critical_df::Union{Nothing, Integer})
    if method === :wald
        return quantile(Normal(), 0.5 + level / 2)
    elseif method === :wald_t_unit
        critical_df === nothing &&
            throw(ArgumentError("method=:wald_t_unit requires a unit-level degrees-of-freedom value"))
        return quantile(TDist(max(Int(critical_df), 1)), 0.5 + level / 2)
    end
    throw(ArgumentError("unknown LV Wald method :$method"))
end

function _lv_wald_from_hessian(H::AbstractMatrix, x::AbstractVector, p::Integer,
                               K::Integer, q_lv::Integer, level::Real, extractor;
                               method::Symbol = :wald,
                               critical_df::Union{Nothing, Integer} = nothing)
    # The observed information must be positive definite for inv(H) to be a covariance. A bare
    # `inv` succeeds on any nonsingular symmetric matrix, so an indefinite Hessian (a saddle, or a
    # fit that stopped early) used to be reported as `pd_hessian = true` with standard errors
    # read off a matrix that is not a covariance. Same test as `_family_wald`: a Cholesky attempt.
    Σ = nothing
    if all(isfinite, H)
        Hs = Symmetric((H .+ H') ./ 2)
        F = cholesky(Hs; check = false)
        Σ = issuccess(F) ? inv(F) : nothing
    end
    b̂ = extractor(x, p, K, q_lv)
    nb = length(b̂); se = fill(NaN, nb); pd = Σ !== nothing
    if pd
        J = _fd_jacobian(t -> extractor(t, p, K, q_lv), x)
        C = J * Σ * J'
        @inbounds for i in 1:nb
            v = C[i, i]
            (isfinite(v) && v > 0) && (se[i] = sqrt(v))
        end
    end
    crit = _lv_wald_critical(level, method, critical_df)
    term = ["B_lv[$t,$c]" for c in 1:q_lv for t in 1:p]
    lo = [isfinite(se[i]) ? b̂[i] - crit * se[i] : NaN for i in 1:nb]
    hi = [isfinite(se[i]) ? b̂[i] + crit * se[i] : NaN for i in 1:nb]
    return (term = term, estimate = b̂, lower = lo, upper = hi, se = se,
            level = level, method = method, pd_hessian = pd)
end

# GLM families: finite-difference observed-information Hessian of the packed
# objective (the Laplace marginal is not AD-friendly through its inner solve).
function _lv_effect_wald(nll::Function, θ::AbstractVector, p::Integer, K::Integer,
                         q_lv::Integer, level::Real)
    x = collect(Float64, θ)
    safenll = function (v)
        val = try nll(v) catch e; _ci_swallowed(e); return 1e12 end
        return isfinite(val) ? val : 1e12
    end
    return _lv_wald_from_hessian(_fd_hessian(safenll, x), x, p, K, q_lv, level,
                                 _lv_effects_from_packed)
end

# Gaussian packed layout is [β(q); vec(α_lv); log σ; pack_lambda(Λ)] — α_lv FIRST,
# then a scalar log σ, then Λ; no per-trait β for the centred unit-tier X_lv fit.
function _lv_effects_from_packed_gaussian(θ::AbstractVector, p::Integer, K::Integer, q_lv::Integer)
    rr = rr_theta_len(p, K)
    a  = reshape(θ[1:(q_lv * K)], q_lv, K)
    Λ  = unpack_lambda(θ[(q_lv * K + 2):(q_lv * K + 1 + rr)], p, K)   # skip log σ
    return vec(Λ * a')
end

# Per-family packed-objective closure for the observed-information Hessian.
_lv_packed_nll(fit::PoissonFit, Y, X_lv, q_lv, N, offset = nothing) =
    θ -> poisson_lv_nll_packed(θ, Y, size(fit.Λ, 1), size(fit.Λ, 2), fit.link; X_lv = X_lv, q_lv = q_lv,
                               offset = offset)
function _lv_packed_nll(fit::BinomialFit, Y, X_lv, q_lv, N, offset = nothing)
    Nm = Matrix{Int}(_binomial_trials(fit, size(Y, 2), N, "confint_lv_effects"))
    return θ -> binomial_lv_nll_packed(θ, Y, Nm, size(fit.Λ, 1), size(fit.Λ, 2), fit.link;
                                       X_lv = X_lv, q_lv = q_lv, offset = offset)
end
_lv_packed_nll(fit::NBFit, Y, X_lv, q_lv, N, offset = nothing) =
    θ -> nb_lv_nll_packed(θ, Y, size(fit.Λ, 1), size(fit.Λ, 2), fit.link; X_lv = X_lv, q_lv = q_lv,
                          offset = offset)
_lv_packed_nll(fit::GammaFit, Y, X_lv, q_lv, N, offset = nothing) =
    θ -> gamma_lv_nll_packed(θ, Y, size(fit.Λ, 1), size(fit.Λ, 2), fit.link; X_lv = X_lv, q_lv = q_lv,
                             offset = offset)
_lv_packed_nll(fit::BetaFit, Y, X_lv, q_lv, N, offset = nothing) =
    θ -> beta_lv_nll_packed(θ, Y, size(fit.Λ, 1), size(fit.Λ, 2), fit.link; X_lv = X_lv, q_lv = q_lv,
                            offset = offset)

function _lv_effects_from_packed_ordinal(θ::AbstractVector, p::Integer, K::Integer,
                                         q_lv::Integer)
    rr = rr_theta_len(p, K)
    a = reshape(θ[1:(q_lv * K)], q_lv, K)
    Λ = unpack_lambda(θ[(q_lv * K + 1):(q_lv * K + rr)], p, K)
    return vec(Λ * a')
end

_lv_packed_nll(fit::OrdinalFit, Y, X_lv, q_lv, N) =
    θ -> ordinal_lv_nll_packed(θ, Y, size(fit.Λ, 1), size(fit.Λ, 2), fit.link, fit.C;
                               X_lv = X_lv, q_lv = q_lv)

# Profile-likelihood CIs for each entry of vec(B_lv). For entry `idx` the profile
# deviance D(c) = 2[ℓ_constrained(B_lv[idx]=c) − ℓ̂] is inverted against the χ²₁
# cutoff: CI = {c : D(c) ≤ qchisq(level, 1)}. The constraint B_lv[idx]=c is imposed
# by an escalating quadratic penalty and ALL OTHER parameters are RE-MAXIMISED at
# each c — a genuine profile, NOT the nuisance-fixed "estimated likelihood" (ELR)
# shortcut, which under-covers when the target correlates with the nuisances.
# `wald_se` (from a prior Wald pass) sets the per-entry stepping scale. `ad=true`
# (Gaussian, AD-friendly objective) uses LBFGS; GLM Laplace objectives are not
# AD-friendly through the inner solve, so `ad=false` uses derivative-free
# NelderMead. NOTE: χ²₁ is the interior asymptotic reference; the boundary
# chi-bar-square correction (variance→0, |ρ|→1, loading→0) is a separate,
# not-yet-implemented refinement.
function _lv_profile_entry_indices(indices, nb::Integer)
    if indices === nothing
        return collect(1:nb)
    end
    idx = collect(Int, indices)
    isempty(idx) && throw(ArgumentError("profile indices must not be empty"))
    for i in idx
        1 <= i <= nb || throw(ArgumentError("profile index $i outside 1:$nb"))
    end
    length(unique(idx)) == length(idx) ||
        throw(ArgumentError("profile indices must be unique"))
    return idx
end

function _profile_positive_integer(name::AbstractString, value::Integer)
    value > 0 || throw(ArgumentError("$name must be positive; got $value"))
    return Int(value)
end

function _profile_positive_real(name::AbstractString, value::Real)
    isfinite(value) && value > 0 ||
        throw(ArgumentError("$name must be positive and finite; got $value"))
    return float(value)
end

function _lv_effect_profile(nll::Function, x̂::AbstractVector, p::Integer, K::Integer,
                            q_lv::Integer, level::Real, extractor, wald_se::AbstractVector;
                            ad::Bool = false, maxstep::Integer = 40,
                            indices = nothing,
                            profile_indices = nothing,
                            profile_iterations::Union{Nothing, Integer} = nothing,
                            profile_g_tol::Real = 1e-8,
                            profile_max_expand::Union{Nothing, Integer} = nothing,
                            profile_max_bisect::Integer = 40,
                            hessian_pd::Bool = true)
    x  = collect(Float64, x̂)
    b̂  = extractor(x, p, K, q_lv)
    nb = length(b̂)
    ℓ0 = nll(x)
    cutoff = quantile(Chisq(1), level)
    selected = profile_indices === nothing ? indices : profile_indices
    profile_idx = _lv_profile_entry_indices(selected, nb)
    iterations_eff = profile_iterations === nothing ? (ad ? 1000 : 3000) :
                     _profile_positive_integer("profile_iterations", profile_iterations)
    profile_g_tol_eff = _profile_positive_real("profile_g_tol", profile_g_tol)
    profile_max_expand_eff = _profile_positive_integer(
        "profile_max_expand", profile_max_expand === nothing ? maxstep : profile_max_expand)
    profile_max_bisect_eff = _profile_positive_integer("profile_max_bisect", profile_max_bisect)
    term_all = ["B_lv[$t,$c]" for c in 1:q_lv for t in 1:p]
    lo = fill(NaN, length(profile_idx)); hi = fill(NaN, length(profile_idx))

    # Constrained re-optimisation at B_lv[idx] = c → unpenalised deviance 2(ℓc − ℓ̂).
    constrained_dev = function (idx, c, start)
        g = θ -> extractor(θ, p, K, q_lv)[idx]
        θc = copy(start)
        for w in (1e2, 1e3, 1e4, 1e5, 1e6)
            obj = function (θ)
                val = try nll(θ) catch e; _ci_swallowed(e); return 1e12 end
                isfinite(val) || return 1e12
                return val + 0.5 * w * (g(θ) - c)^2
            end
            res = try
                if ad
                    Optim.optimize(obj, θc, Optim.LBFGS(),
                                   Optim.Options(g_tol = profile_g_tol_eff,
                                                 iterations = iterations_eff);
                                   autodiff = :forward)
                else
                    # GLM Laplace objective is not AD-friendly through the inner
                    # solve, so use derivative-free NelderMead. This re-optimises
                    # the marginal at every grid point and is EXPENSIVE — GLM
                    # profile is best reserved for small problems or a few entries;
                    # Wald and bootstrap are the practical GLM defaults.
                    Optim.optimize(obj, θc, Optim.NelderMead(),
                                   Optim.Options(iterations = iterations_eff))
                end
            catch e
                _ci_swallowed(e)
                nothing
            end
            res === nothing && break
            θc = Optim.minimizer(res)
        end
        return 2 * (nll(θc) - ℓ0), θc
    end

    # Step out in SE units to bracket the D = cutoff crossing on side `dir` (±1),
    # then bisect. Returns NaN if the profile does not close within `maxstep`.
    crossing = function (idx, dir, s)
        c0 = b̂[idx]; clo = c0; chi = NaN
        θlo = copy(x)
        θhi = copy(x)
        for k in 1:profile_max_expand_eff
            c = c0 + dir * s * k
            D, θc = constrained_dev(idx, c, θlo)
            if isfinite(D) && D >= cutoff
                chi = c; θhi = θc; break
            end
            clo = c
            θlo = θc
        end
        isnan(chi) && return NaN
        for _ in 1:profile_max_bisect_eff
            cm = (clo + chi) / 2
            start = abs(cm - clo) <= abs(chi - cm) ? θlo : θhi
            Dm, θm = constrained_dev(idx, cm, start)
            if isfinite(Dm) && Dm >= cutoff
                chi = cm
                θhi = θm
            else
                clo = cm
                θlo = θm
            end
            abs(chi - clo) < 1e-6 * max(1.0, abs(c0)) && break
        end
        return (clo + chi) / 2
    end

    for (j, idx) in pairs(profile_idx)
        s = (isfinite(wald_se[idx]) && wald_se[idx] > 0) ? wald_se[idx] :
            max(0.1, 0.1 * abs(b̂[idx]))
        lo[j] = crossing(idx, -1, s)
        hi[j] = crossing(idx, +1, s)
    end
    endpoints_ok = all(isfinite, lo) && all(isfinite, hi)
    return (term = term_all[profile_idx], estimate = b̂[profile_idx],
            lower = lo, upper = hi, se = fill(NaN, length(profile_idx)),
            level = level, method = :profile,
            pd_hessian = endpoints_ok && hessian_pd)
end

"""
    confint_lv_effects(fit, Y, X_lv; N=nothing, offset=nothing, level=0.95,
                       method=:wald, n_boot=200, seed=0, bootstrap_iterations=nothing,
                       profile_indices=nothing, profile_iterations=nothing,
                       profile_g_tol=1e-8, profile_max_expand=nothing,
                       profile_max_bisect=40) -> NamedTuple

Wald confidence intervals for the predictor-informed latent-score trait-effect
matrix `B_lv = Λ·α'` of an `X_lv` fit (`fit_*_gllvm(...; X_lv=...)` for Poisson,
Binomial, NB2, Gamma, or Beta). `Y` and `X_lv` must match the fit; `N` is the
binomial trial-count matrix. SEs come from the observed-information covariance of
the packed MLE pushed through the delta method onto `B_lv`, returning
`(term, estimate, lower, upper, se, level, method, pd_hessian)` over the `p·q_lv`
entries of `vec(B_lv)`. `method = :wald` (delta method), `:profile` (invert the
likelihood-ratio statistic by constrained refit — asymmetry- and
boundary-respecting; `se` is `NaN` since the interval need not be symmetric), or
`:bootstrap` (percentiles of `B_lv`). A fit made with an `offset` needs the same
`offset` here (`method = :wald` or `:profile`; the bootstrap has no offset route
and refuses one); the objective is checked against `fit.loglik` for every method, the
bootstrap included, and a mismatch throws, as in [`confint`](@ref): a fit made with an
offset is refused when bootstrapped without it. For `method = :profile`,
`profile_indices` selects entries of `vec(B_lv)` in column-major order; `nothing`
profiles every entry. `profile_iterations`, `profile_g_tol` (default `1e-8`),
`profile_max_expand` and `profile_max_bisect` (default `40`) tune the constrained
refits and the endpoint search; `nothing` keeps the family default. For
`method = :bootstrap`, `n_boot` (default `200`) refits are drawn with `seed`
(default `0`). Bootstrap refits use each family's default optimiser
iteration cap unless `bootstrap_iterations` is supplied.
Admitted for `K ≥ 1` (`B_lv` is rotation-invariant), complete responses, single
ordinary latent block. Shared-cutpoint Julia-side `OrdinalFit` is admitted
through its own method; per-trait ordinal bridge CIs stay gated. Every other
structure (masks, `X` + `X_lv`, mixed-family, W-tier,
phylo/animal/spatial/kernel sources) stays gated.
"""
confint_lv_effects(fit::Union{PoissonFit, BinomialFit, NBFit, GammaFit, BetaFit},
                            Y::AbstractMatrix, X_lv::AbstractMatrix;
                            N::Union{Nothing, AbstractMatrix} = nothing, offset = nothing,
                            level::Real = 0.95,
                            method::Symbol = :wald, n_boot::Integer = 200,
                            seed::Integer = 0,
                            bootstrap_iterations::Union{Nothing, Integer} = nothing,
                            profile_indices = nothing,
                            profile_iterations::Union{Nothing, Integer} = nothing,
                            profile_g_tol::Real = 1e-8,
                            profile_max_expand::Union{Nothing, Integer} = nothing,
                            profile_max_bisect::Integer = 40) =
    _ci_lv_effects(_confint_lv_effects, fit, Y, X_lv; N = N, offset = offset, level = level, method = method,
                   n_boot = n_boot, seed = seed, bootstrap_iterations = bootstrap_iterations,
                   profile_indices = profile_indices, profile_iterations = profile_iterations,
                   profile_g_tol = profile_g_tol, profile_max_expand = profile_max_expand,
                   profile_max_bisect = profile_max_bisect)

function _confint_lv_effects(fit::Union{PoissonFit, BinomialFit, NBFit, GammaFit, BetaFit},
                            Y::AbstractMatrix, X_lv::AbstractMatrix;
                            N::Union{Nothing, AbstractMatrix} = nothing, offset = nothing,
                            level::Real = 0.95,
                            method::Symbol = :wald, n_boot::Integer = 200,
                            seed::Integer = 0,
                            bootstrap_iterations::Union{Nothing, Integer} = nothing,
                            profile_indices = nothing,
                            profile_iterations::Union{Nothing, Integer} = nothing,
                            profile_g_tol::Real = 1e-8,
                            profile_max_expand::Union{Nothing, Integer} = nothing,
                            profile_max_bisect::Integer = 40)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    fit.alpha_lv === nothing && throw(ArgumentError(
        "confint_lv_effects requires an X_lv fit (fit_*_gllvm(...; X_lv=...)); this fit has none"))
    fit isa BinomialFit && _binomial_ridge_ci_guard(fit)
    p, K = size(fit.Λ)
    # B_lv = Λ·α' is invariant under the K×K orthogonal rotation Λ→ΛQ, α→αQ, so
    # the interval is well-posed for any K (not just K = 1).
    K >= 1 || throw(ArgumentError("confint_lv_effects requires K >= 1; got K = $K"))
    q_lv = size(X_lv, 2)
    size(X_lv, 1) == size(Y, 2) || throw(ArgumentError(
        "X_lv must have one row per site: got $(size(X_lv, 1)), need $(size(Y, 2))"))
    size(fit.alpha_lv) == (q_lv, K) || throw(ArgumentError(
        "X_lv has $(q_lv) column(s) but the fit carries α_lv of size $(size(fit.alpha_lv))"))
    method in (:wald, :bootstrap, :profile) ||
        throw(ArgumentError("method must be :wald, :bootstrap, or :profile; got :$method"))
    profile_indices === nothing || method === :profile ||
        throw(ArgumentError("profile_indices is only supported with method=:profile"))
    O = _ci_offset(offset, Y, nothing)
    method === :bootstrap && O !== nothing && throw(ArgumentError(
        "confint_lv_effects: method = :bootstrap has no offset route (its refits are " *
        "offset-free); use method = :wald or :profile with the offset"))
    nll = _lv_packed_nll(fit, Y, X_lv, q_lv, N, O)
    # Same rule as `confint(fit, Y)`, and it runs for every method: the rebuilt objective must
    # reproduce the fit's own log-likelihood, or the fit used an offset (or N) that was not
    # given here. The bootstrap refits the offset-free model, so an offset
    # fit has to be refused there too, not only on the Wald and profile routes.
    let rebuilt = -nll(fit.theta_packed)
        if !_ci_reproduces(rebuilt, fit.loglik)
            throw(ArgumentError(
                "confint_lv_effects: the objective rebuilt from Y " *
                (O === nothing ? "with no offset" : "with the offset you passed") *
                " gives log-likelihood $(round(rebuilt; digits = 4)) at the fitted values, but the fit " *
                "reports $(round(fit.loglik; digits = 4)), so intervals computed on it would belong to a " *
                "different model. Possible causes: the fit was made with an `offset` that was not passed " *
                "(confint_lv_effects(fit, Y, X_lv; offset = O)), or with a different one; `N` or " *
                "`X_lv` differ from those used in the fit."))
        end
    end
    method === :bootstrap &&
        return _lv_bootstrap(fit, Y, X_lv, N, q_lv, level, n_boot, seed;
                             bootstrap_iterations = bootstrap_iterations)
    if method === :profile
        wald = _lv_effect_wald(nll, fit.theta_packed, p, K, q_lv, level)
        return _lv_effect_profile(nll, fit.theta_packed, p, K, q_lv, level,
                                  _lv_effects_from_packed, wald.se; ad = false,
                                  profile_indices = profile_indices,
                                  profile_iterations = profile_iterations,
                                  profile_g_tol = profile_g_tol,
                                  profile_max_expand = profile_max_expand,
                                  profile_max_bisect = profile_max_bisect,
                                  hessian_pd = wald.pd_hessian)
    end
    return _lv_effect_wald(nll, fit.theta_packed, p, K, q_lv, level)
end

# The Gaussian and ordinal `confint_lv_effects` methods rebuilt their objective from `Y` and
# `X_lv` with no check that these are the fit's data (the GLM method above has had the
# check since offsets were added). A response or an `X_lv` that is not the fit's gave a
# Hessian at a point that is not that objective's optimum: finite intervals,
# `pd_hessian = true`, no message. `rebuilt` is `NaN` when the objective cannot be evaluated
# at all (a `Y` of another shape), which is refused the same way.
function _lv_check_fit_data(rebuilt::Real, ll::Real)
    _ci_reproduces(rebuilt, ll) && return nothing
    throw(ArgumentError(
        "confint_lv_effects: the objective rebuilt from Y and X_lv gives log-likelihood " *
        "$(round(rebuilt; digits = 4)) at the fitted values, but the fit reports " *
        "$(round(ll; digits = 4)), so intervals computed on it would belong to a different model. " *
        "Either Y and X_lv are not the data the fit was made with, or the fit was made with a " *
        "mask or missing cells, which this interval does not support."))
end

confint_lv_effects(fit::OrdinalFit, Y::AbstractMatrix, X_lv::AbstractMatrix;
                            N::Union{Nothing, AbstractMatrix} = nothing, level::Real = 0.95,
                            method::Symbol = :wald, n_boot::Integer = 200,
                            seed::Integer = 0,
                            bootstrap_iterations::Union{Nothing, Integer} = nothing,
                            profile_indices = nothing,
                            profile_iterations::Union{Nothing, Integer} = nothing,
                            profile_g_tol::Real = 1e-8,
                            profile_max_expand::Union{Nothing, Integer} = nothing,
                            profile_max_bisect::Integer = 40) =
    _ci_lv_effects(_confint_lv_effects, fit, Y, X_lv; N = N, level = level, method = method,
                   n_boot = n_boot, seed = seed, bootstrap_iterations = bootstrap_iterations,
                   profile_indices = profile_indices, profile_iterations = profile_iterations,
                   profile_g_tol = profile_g_tol, profile_max_expand = profile_max_expand,
                   profile_max_bisect = profile_max_bisect)

function _confint_lv_effects(fit::OrdinalFit, Y::AbstractMatrix, X_lv::AbstractMatrix;
                            N::Union{Nothing, AbstractMatrix} = nothing, level::Real = 0.95,
                            method::Symbol = :wald, n_boot::Integer = 200,
                            seed::Integer = 0,
                            bootstrap_iterations::Union{Nothing, Integer} = nothing,
                            profile_indices = nothing,
                            profile_iterations::Union{Nothing, Integer} = nothing,
                            profile_g_tol::Real = 1e-8,
                            profile_max_expand::Union{Nothing, Integer} = nothing,
                            profile_max_bisect::Integer = 40)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    fit.alpha_lv === nothing && throw(ArgumentError(
        "confint_lv_effects requires an X_lv fit (fit_ordinal_gllvm(...; X_lv=...)); this fit has none"))
    p, K = size(fit.Λ)
    K >= 1 || throw(ArgumentError("confint_lv_effects requires K >= 1; got K = $K"))
    q_lv = size(X_lv, 2)
    size(X_lv, 1) == size(Y, 2) || throw(ArgumentError(
        "X_lv must have one row per site: got $(size(X_lv, 1)), need $(size(Y, 2))"))
    size(fit.alpha_lv) == (q_lv, K) || throw(ArgumentError(
        "X_lv has $(q_lv) column(s) but the fit carries α_lv of size $(size(fit.alpha_lv))"))
    method in (:wald, :bootstrap, :profile) ||
        throw(ArgumentError("method must be :wald, :bootstrap, or :profile; got :$method"))
    profile_indices === nothing || method === :profile ||
        throw(ArgumentError("profile_indices is only supported with method=:profile"))
    nll = _lv_packed_nll(fit, Y, X_lv, q_lv, N)
    # Runs for every method: the bootstrap simulates from the fit but its percentiles are
    # reported as intervals for this (Y, X_lv), so the same data rule applies there.
    _lv_check_fit_data(_family_catch_or(() -> -float(nll(fit.theta_packed)), NaN), fit.loglik)
    method === :bootstrap &&
        return _lv_bootstrap(fit, Y, X_lv, N, q_lv, level, n_boot, seed;
                             bootstrap_iterations = bootstrap_iterations)
    x = collect(Float64, fit.theta_packed)
    safenll = function (v)
        val = try nll(v) catch e; _ci_swallowed(e); return 1e12 end
        return isfinite(val) ? val : 1e12
    end
    H = _fd_hessian(safenll, x)
    if method === :profile
        wald = _lv_wald_from_hessian(H, x, p, K, q_lv, level,
                                     _lv_effects_from_packed_ordinal)
        return _lv_effect_profile(nll, x, p, K, q_lv, level,
                                  _lv_effects_from_packed_ordinal, wald.se; ad = false,
                                  profile_indices = profile_indices,
                                  profile_iterations = profile_iterations,
                                  profile_g_tol = profile_g_tol,
                                  profile_max_expand = profile_max_expand,
                                  profile_max_bisect = profile_max_bisect,
                                  hessian_pd = wald.pd_hessian)
    end
    return _lv_wald_from_hessian(H, x, p, K, q_lv, level,
                                 _lv_effects_from_packed_ordinal)
end

"""
    confint_lv_effects(fit::GllvmFit, Y, X_lv; N=nothing, level=0.95,
                       method=:wald, n_boot=200, seed=0, bootstrap_iterations=nothing,
                       profile_indices=nothing, profile_iterations=nothing,
                       profile_g_tol=1e-8, profile_max_expand=nothing,
                       profile_max_bisect=40) -> NamedTuple

Wald intervals for `B_lv = Λ·α'` of a Gaussian `X_lv` fit
(`fit_gaussian_gllvm(...; X_lv=...)`). The Gaussian marginal is closed-form, so
the observed information is the **exact ForwardDiff Hessian** of
`gaussian_lv_nll_packed` at the packed MLE (no finite differencing). `method =
:wald`, `:wald_t_unit` (same delta-method SE with a unit-df t critical,
`df = max(n_sites - K - 1, 1)`), `:profile` (LR inversion via constrained refit;
the Gaussian objective is AD-friendly so the constrained refits use LBFGS), or
`:bootstrap`. For `method = :profile`, `profile_indices` selects entries of
`vec(B_lv)` in column-major order; `nothing` profiles every entry;
`profile_iterations`, `profile_g_tol` (default `1e-8`), `profile_max_expand` and
`profile_max_bisect` (default `40`) tune the constrained refits and the endpoint
search. For `method = :bootstrap`, `n_boot` (default `200`) refits are drawn with
`seed` (default `0`). Bootstrap refits use the Gaussian fitter's default optimiser
iteration cap unless `bootstrap_iterations` is supplied. `N` is accepted for
signature parity with the other families and is unused for a Gaussian fit. `K ≥ 1` (`B_lv` rotation-invariant),
complete responses, single unit-tier latent block, no fixed-effect `X`.
"""
confint_lv_effects(fit::GllvmFit, Y::AbstractMatrix, X_lv::AbstractMatrix;
                            N::Union{Nothing, AbstractMatrix} = nothing, level::Real = 0.95,
                            method::Symbol = :wald, n_boot::Integer = 200,
                            seed::Integer = 0,
                            bootstrap_iterations::Union{Nothing, Integer} = nothing,
                            profile_indices = nothing,
                            profile_iterations::Union{Nothing, Integer} = nothing,
                            profile_g_tol::Real = 1e-8,
                            profile_max_expand::Union{Nothing, Integer} = nothing,
                            profile_max_bisect::Integer = 40) =
    _ci_lv_effects(_confint_lv_effects, fit, Y, X_lv; N = N, level = level, method = method,
                   n_boot = n_boot, seed = seed, bootstrap_iterations = bootstrap_iterations,
                   profile_indices = profile_indices, profile_iterations = profile_iterations,
                   profile_g_tol = profile_g_tol, profile_max_expand = profile_max_expand,
                   profile_max_bisect = profile_max_bisect)

function _confint_lv_effects(fit::GllvmFit, Y::AbstractMatrix, X_lv::AbstractMatrix;
                            N::Union{Nothing, AbstractMatrix} = nothing, level::Real = 0.95,
                            method::Symbol = :wald, n_boot::Integer = 200,
                            seed::Integer = 0,
                            bootstrap_iterations::Union{Nothing, Integer} = nothing,
                            profile_indices = nothing,
                            profile_iterations::Union{Nothing, Integer} = nothing,
                            profile_g_tol::Real = 1e-8,
                            profile_max_expand::Union{Nothing, Integer} = nothing,
                            profile_max_bisect::Integer = 40)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    fit.pars.alpha_lv === nothing && throw(ArgumentError(
        "confint_lv_effects requires a Gaussian X_lv fit (fit_gaussian_gllvm(...; X_lv=...)); this fit has none"))
    isempty(fit.pars.β) || throw(ArgumentError(
        "confint_lv_effects supports X_lv-only Gaussian fits (no fixed-effect X); got q = $(length(fit.pars.β))"))
    p, K = size(fit.pars.Λ)
    # B_lv = Λ·α' is invariant under the K×K orthogonal rotation Λ→ΛQ, α→αQ, so
    # the interval is well-posed for any K (not just K = 1).
    K >= 1 || throw(ArgumentError("confint_lv_effects requires K >= 1; got K = $K"))
    q_lv = size(X_lv, 2)
    size(X_lv, 1) == size(Y, 2) || throw(ArgumentError(
        "X_lv must have one row per site: got $(size(X_lv, 1)), need $(size(Y, 2))"))
    size(fit.pars.alpha_lv) == (q_lv, K) || throw(ArgumentError(
        "X_lv has $(q_lv) column(s) but the fit carries α_lv of size $(size(fit.pars.alpha_lv))"))
    method in (:wald, :wald_t_unit, :bootstrap, :profile) ||
        throw(ArgumentError("method must be :wald, :wald_t_unit, :bootstrap, or :profile; got :$method"))
    profile_indices === nothing || method === :profile ||
        throw(ArgumentError("profile_indices is only supported with method=:profile"))
    x = collect(Float64, fit.pars.θ_packed)
    # Model A: carry any phylo block so the observed-information Hessian is built
    # on the SAME augmented objective the fit used. The B_lv extractor is unchanged
    # (the phylo tail is appended after Λ_B), and the delta method correctly uses
    # only the α/Λ block of Σ = inv(H), inflated by the phylo params being estimated.
    K_phy = fit.model.K_phy
    has_phy_unique = fit.model.has_phy_unique
    Σ_phy = hasproperty(fit.pars, :Σ_phy) ? fit.pars.Σ_phy : nothing
    nll = θv -> gaussian_lv_nll_packed(θv, Y, p, K; X_lv = X_lv, q_lv = q_lv,
                                       K_phy = K_phy, has_phy_unique = has_phy_unique,
                                       Σ_phy = Σ_phy)
    # Runs for every method, the bootstrap included (see the ordinal method).
    _lv_check_fit_data(_family_catch_or(() -> -float(nll(x)), NaN), fit.logLik)
    method === :bootstrap &&
        return _lv_bootstrap(fit, Y, X_lv, N, q_lv, level, n_boot, seed;
                             bootstrap_iterations = bootstrap_iterations)
    H = try
        ForwardDiff.hessian(nll, x)
    catch e
        _ci_swallowed(e)
        safenll = function (v)
            val = try nll(v) catch e; _ci_swallowed(e); return 1e12 end
            return isfinite(val) ? val : 1e12
        end
        _fd_hessian(safenll, x)
    end
    if method === :profile
        wald = _lv_wald_from_hessian(H, x, p, K, q_lv, level, _lv_effects_from_packed_gaussian)
        return _lv_effect_profile(nll, x, p, K, q_lv, level,
                                  _lv_effects_from_packed_gaussian, wald.se; ad = true,
                                  profile_indices = profile_indices,
                                  profile_iterations = profile_iterations,
                                  profile_g_tol = profile_g_tol,
                                  profile_max_expand = profile_max_expand,
                                  profile_max_bisect = profile_max_bisect,
                                  hessian_pd = wald.pd_hessian)
    end
    df = method === :wald_t_unit ? _lv_wald_t_unit_df(size(X_lv, 1), K) : nothing
    return _lv_wald_from_hessian(H, x, p, K, q_lv, level, _lv_effects_from_packed_gaussian;
                                 method = method, critical_df = df)
end

# ---------------------------------------------------------------------------
# Parametric bootstrap for B_lv. Percentiles of the DERIVED B_lv = Λ·α' across
# refits of simulate(fit; X_lv) draws — a useful complement to Wald because B_lv
# is a product of parameters whose finite-sample distribution can be skewed. Per
# family: (simfn(rng) -> Y^b, refitfn(Y^b) -> fit^b or nothing).
# ---------------------------------------------------------------------------
function _lv_boot_kwargs(bootstrap_iterations::Union{Nothing, Integer})
    bootstrap_iterations === nothing && return NamedTuple()
    n = Int(bootstrap_iterations)
    n > 0 || throw(ArgumentError("bootstrap_iterations must be positive; got $bootstrap_iterations"))
    return (; iterations = n)
end

function _lv_boot_fns(fit::PoissonFit, Y, X_lv, N,
                      bootstrap_iterations::Union{Nothing, Integer})
    K = size(fit.Λ, 2); n = size(Y, 2); link = fit.link
    boot_kwargs = _lv_boot_kwargs(bootstrap_iterations)
    return (rng -> simulate(fit, n; X_lv = X_lv, rng = rng),
            Yb -> (try fit_poisson_gllvm(Yb; K = K, link = link, X_lv = X_lv,
                                         boot_kwargs..., _warn_zero_columns = false) catch e; _ci_swallowed(e); nothing end))
end
function _lv_boot_fns(fit::BinomialFit, Y, X_lv, N,
                      bootstrap_iterations::Union{Nothing, Integer})
    K = size(fit.Λ, 2); n = size(Y, 2); link = fit.link
    Nm = Matrix{Int}(_binomial_trials(fit, n, N, "confint_lv_effects"))
    boot_kwargs = _lv_boot_kwargs(bootstrap_iterations)
    return (rng -> simulate(fit, n; N = Nm, X_lv = X_lv, rng = rng),
            Yb -> (try fit_binomial_gllvm(Yb; K = K, N = Nm, link = link, X_lv = X_lv,
                                          boot_kwargs...) catch e; _ci_swallowed(e); nothing end))
end
function _lv_boot_fns(fit::NBFit, Y, X_lv, N,
                      bootstrap_iterations::Union{Nothing, Integer})
    K = size(fit.Λ, 2); n = size(Y, 2); link = fit.link
    boot_kwargs = _lv_boot_kwargs(bootstrap_iterations)
    return (rng -> simulate(fit, n; X_lv = X_lv, rng = rng),
            Yb -> (try fit_nb_gllvm(Yb; K = K, link = link, X_lv = X_lv,
                                    boot_kwargs...) catch e; _ci_swallowed(e); nothing end))
end
function _lv_boot_fns(fit::GammaFit, Y, X_lv, N,
                      bootstrap_iterations::Union{Nothing, Integer})
    K = size(fit.Λ, 2); n = size(Y, 2); link = fit.link
    boot_kwargs = _lv_boot_kwargs(bootstrap_iterations)
    return (rng -> simulate(fit, n; X_lv = X_lv, rng = rng),
            Yb -> (try fit_gamma_gllvm(Yb; K = K, link = link, X_lv = X_lv,
                                       boot_kwargs..., _shape_limit = false) catch e; _ci_swallowed(e); nothing end))
end
function _lv_boot_fns(fit::BetaFit, Y, X_lv, N,
                      bootstrap_iterations::Union{Nothing, Integer})
    K = size(fit.Λ, 2); n = size(Y, 2); link = fit.link
    boot_kwargs = _lv_boot_kwargs(bootstrap_iterations)
    return (rng -> simulate(fit, n; X_lv = X_lv, rng = rng),
            Yb -> (try fit_beta_gllvm(Yb; K = K, link = link, X_lv = X_lv,
                                      boot_kwargs...) catch e; _ci_swallowed(e); nothing end))
end
function _lv_boot_fns(fit::OrdinalFit, Y, X_lv, N,
                      bootstrap_iterations::Union{Nothing, Integer})
    K = size(fit.Λ, 2); n = size(Y, 2); link = fit.link
    boot_kwargs = _lv_boot_kwargs(bootstrap_iterations)
    return (rng -> simulate(fit, n; X_lv = X_lv, rng = rng),
            Yb -> (try fit_ordinal_gllvm(Yb; K = K, link = link, X_lv = X_lv,
                                         boot_kwargs..., _warn_empty_categories = false) catch e; _ci_swallowed(e); nothing end))
end
function _lv_boot_fns(fit::GllvmFit, Y, X_lv, N,
                      bootstrap_iterations::Union{Nothing, Integer})
    p, K = size(fit.pars.Λ); n = size(Y, 2)
    boot_kwargs = _lv_boot_kwargs(bootstrap_iterations)
    Λ = fit.pars.Λ; Zmean = X_lv * fit.pars.alpha_lv; σ = fit.pars.σ_eps  # n×K score mean (α_lv is q_lv×K)
    # Model A: simulate + refit must carry the phylo block. φ ~ N(0, B) is the
    # shared species random effect (B = (Λ_phy_aug Λ_phy_aug') .* Σ_phy); the refit
    # must re-estimate the same phylo structure. No-phylo fits → all nothing/0 → unchanged.
    Λ_phy = fit.pars.Λ_phy; σ_phy = fit.pars.σ_phy
    Σ_phy = hasproperty(fit.pars, :Σ_phy) ? fit.pars.Σ_phy : nothing
    K_phy = Λ_phy === nothing ? 0 : size(Λ_phy, 2)
    has_phy_unique = σ_phy !== nothing
    L_phy = if Σ_phy !== nothing && (Λ_phy !== nothing || σ_phy !== nothing)
        aug = (Λ_phy !== nothing && σ_phy !== nothing) ? hcat(Λ_phy, σ_phy) :
              (Λ_phy !== nothing ? Λ_phy : reshape(σ_phy, p, 1))
        cholesky(Symmetric((aug * aug') .* Σ_phy + 1e-10 * I)).L
    else
        nothing
    end
    simfn = function (rng)
        φ = L_phy === nothing ? zeros(p) : L_phy * randn(rng, p)
        Λ * (Zmean .+ randn(rng, n, K))' .+ φ .+ σ .* randn(rng, p, n)
    end
    refitfn = Yb -> (try _gaussian_bootstrap_refit(Yb; K = K, X_lv = X_lv, K_phy = K_phy,
                                            has_phy_unique = has_phy_unique, Σ_phy = Σ_phy,
                                            boot_kwargs...)
                     catch e; _ci_swallowed(e); nothing end)
    return (simfn, refitfn)
end

function _lv_bootstrap(fit, Y, X_lv, N, q_lv::Integer, level::Real,
                       n_boot::Integer, seed::Integer;
                       bootstrap_iterations::Union{Nothing, Integer} = nothing)
    n_boot ≥ 1 || throw(ArgumentError("n_boot must be ≥ 1; got $n_boot"))
    simfn, refitfn = _lv_boot_fns(fit, Y, X_lv, N, bootstrap_iterations)
    b̂ = vec(extract_lv_effects(fit)); nb = length(b̂); p = nb ÷ q_lv
    reps = Vector{Vector{Float64}}()
    for b in 1:n_boot
        rng = MersenneTwister(seed + b)
        Bb = try
            fb = refitfn(simfn(rng))
            # A refit that did not converge is not a draw from the estimator's sampling
            # distribution. It used to be kept, and counted in `n_converged`: with every
            # refit stopped at its iteration cap the result still said all had converged.
            # Same rule as `_bootstrap_refit_ok` on the `confint(fit, Y)` route (#504).
            (fb === nothing || !fb.converged) ? nothing : vec(extract_lv_effects(fb))
        catch e
            _ci_swallowed(e)
            nothing
        end
        (Bb === nothing || length(Bb) != nb || any(!isfinite, Bb)) && continue
        # B_lv = Lambda * alpha' is already rotation/sign stable; flipping
        # bootstrap replicates would hide failed refits instead of diagnosing them.
        push!(reps, Bb)
    end
    nconv = length(reps); a = (1 - level) / 2
    lo = fill(NaN, nb); hi = fill(NaN, nb)
    if nconv >= 10
        M = reduce(hcat, reps)    # nb × nconv
        @inbounds for i in 1:nb
            lo[i] = quantile(view(M, i, :), a); hi[i] = quantile(view(M, i, :), 1 - a)
        end
    end
    term = ["B_lv[$t,$c]" for c in 1:q_lv for t in 1:p]
    return (term = term, estimate = b̂, lower = lo, upper = hi,
            level = level, method = :bootstrap, n_converged = nconv)
end

# ---------------------------------------------------------------------------
# bootstrap_ci twin for Laplace zero-inflated fits (#1549 / #1494 pattern).
# ---------------------------------------------------------------------------

"""
    bootstrap_ci(fit::Union{ZIPFit, ZINBFit}, Y; parm = nothing, method::Symbol = :bootstrap, kwargs...) -> NamedTuple

Parametric bootstrap confidence intervals for [`ZIPFit`](@ref) and
[`ZINBFit`](@ref): a thin wrapper around
[`confint`](@ref)(`fit`, `Y`; `method = :bootstrap`, …) with the same keywords
(`n_boot`, `seed`, `level`, `parallel`, `offset`, …). `method` must be
`:bootstrap`; any other value raises `ArgumentError`.

```julia
ci = bootstrap_ci(fit, Y; parm = "betac[1]", n_boot = 200, seed = 1)
```
"""
function bootstrap_ci(fit::Union{ZIPFit, ZINBFit}, Y::AbstractMatrix;
                      parm = nothing, method::Symbol = :bootstrap, kwargs...)
    # `method` is an explicit keyword so it cannot ride in `kwargs` and
    # override the bootstrap route (Julia keeps the rightmost keyword).
    method === :bootstrap || throw(ArgumentError(
        "bootstrap_ci is the parametric bootstrap; method must be :bootstrap, got $(repr(method))"))
    return confint(fit, Y; parm = parm, kwargs..., method = :bootstrap)
end

"""
    bootstrap_ci(fit, args...; kwargs...)

`bootstrap_ci` has a route for a Gaussian [`GllvmFit`](@ref) (`bootstrap_ci(fit; y = Y, …)`)
and for a [`ZIPFit`](@ref) or [`ZINBFit`](@ref) (`bootstrap_ci(fit, Y; …)`). For every other
fit type that `confint(fit, Y)` accepts, this method throws an `ArgumentError` that names the
call to use: `confint(fit, Y; method = :bootstrap)`, or `method = :wald` when that fit has no
bootstrap intervals.
"""
function bootstrap_ci(fit::_CIFit, args...; kwargs...)
    # Less specific than the ZIP / ZINB method above, so `bootstrap_ci(fit, Y)` still runs
    # there. Only a call without the matrix `Y` reaches this method for those two.
    T = nameof(typeof(fit))
    fit isa Union{ZIPFit, ZINBFit} && throw(ArgumentError(
        "bootstrap_ci: for a $T pass the response as the second argument: " *
        "bootstrap_ci(fit, Y; n_boot = ..., seed = ...)"))
    _ci_has_bootstrap(fit) || throw(ArgumentError(
        "bootstrap_ci: this $T has no bootstrap intervals; use confint(fit, Y; method = :wald)"))
    throw(ArgumentError(
        "bootstrap_ci has no method for a $T; use " *
        "confint(fit, Y; method = :bootstrap, n_boot = ..., seed = ...), with the N, X, offset " *
        "or mask of the fit if it had one"))
end
