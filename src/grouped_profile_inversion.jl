# Callback-only LR inversion. Model construction and nuisance optimisation are
# separate: every numerical point must arrive with an accepted refit receipt.

function _profile_variance_float(v::Real)
    value = Float64(v)
    isfinite(value) && v >= 0 && (iszero(v) || value > 0) ||
        throw(ArgumentError("profile variance must be finite and nonnegative without underflow to zero"))
    return value
end

function _profile_lr_refit(baseline_nll::Real, fixed_variance::Real, refit;
        tol_D::Real=1e-4, tol_neg=nothing, stage::Symbol=:evaluate)
    baseline = Float64(baseline_nll)
    v = _profile_variance_float(fixed_variance)
    isfinite(baseline) && !_fd_failed(baseline) ||
        throw(ArgumentError("profile baseline must be a finite valid objective"))
    isfinite(tol_D) && tol_D > 0 || throw(ArgumentError("tol_D must be positive and finite"))
    tol_neg === nothing || (tol_neg isa Real && isfinite(tol_neg) && tol_neg >= 0) ||
        throw(ArgumentError("tol_neg must be nothing or finite and nonnegative"))
    receipt = refit(v, stage)
    all(name -> hasproperty(receipt, name), (:accepted, :objective_nll, :status, :provenance)) ||
        throw(ArgumentError("profile refit callback returned an incomplete receipt"))
    receipt.accepted isa Bool || throw(ArgumentError("refit accepted must be Boolean"))
    receipt.objective_nll isa Real || throw(ArgumentError("refit objective must be real"))
    for metadata in (receipt, receipt.provenance)
        !hasproperty(metadata, :fixed_variance) ||
            (metadata.fixed_variance isa Real && metadata.fixed_variance == v) ||
            throw(ArgumentError("refit receipt is bound to a different variance"))
    end
    value = Float64(receipt.objective_nll)
    snapshot = deepcopy(receipt)
    base = (fixed_variance=v, refit_accepted=receipt.accepted, objective_nll=value,
        provenance=snapshot.provenance, refit_receipt=snapshot, stage=stage)
    receipt.accepted || return merge(base, (status=receipt.status, raw_lr=NaN,
        lr=NaN, tol_neg=NaN))
    receipt.status === :accepted || return merge(base, (status=receipt.status,
        raw_lr=NaN, lr=NaN, tol_neg=NaN))
    _fd_failed(value) && return merge(base, (status=:invalid_objective, raw_lr=NaN,
        lr=NaN, tol_neg=NaN))
    raw = 2 * (value - baseline)
    allowance = min(Float64(tol_D), 64eps(Float64) * max(1.0, abs(baseline), abs(value)))
    tol_neg === nothing || (allowance = min(allowance, Float64(tol_neg)))
    isfinite(raw) || return merge(base, (status=:invalid_objective, raw_lr=raw,
        lr=NaN, tol_neg=allowance))
    raw < -allowance && return merge(base, (status=:baseline_not_maximized,
        raw_lr=raw, lr=NaN, tol_neg=allowance))
    return merge(base, (status=raw < 0 ? :roundoff_adjusted : receipt.status,
        raw_lr=raw, lr=max(raw, 0.0), tol_neg=allowance))
end

_profile_point_usable(point) = point.refit_accepted && isfinite(point.lr) &&
    point.status in (:accepted, :roundoff_adjusted)

function _profile_provenance_identity(provenance)
    provenance isa NamedTuple || throw(ArgumentError("profile provenance must be a NamedTuple"))
    names = filter(name -> name ∉ (:stage, :fixed_variance, :side), keys(provenance))
    isempty(names) && throw(ArgumentError("profile provenance needs an invariant model identity"))
    return NamedTuple{names}(Tuple(getproperty(provenance, name) for name in names))
end

function _profile_trace_reenters(points, origin, side, cutoff, tolerance)
    # Compare variances directly. Distances from a large center can round to
    # the same number, and contradictory refits at one variance must fail in
    # either evaluation order.
    lower = side === :lower
    first_outside = lower ? -Inf : Inf
    last_inside = lower ? Inf : -Inf
    for point in points
        hasproperty(point, :fixed_variance) && hasproperty(point, :lr) || continue
        ok = hasproperty(point, :refit_accepted) ? point.refit_accepted :
            hasproperty(point, :accepted) && point.accepted
        v = point.fixed_variance
        ok && isfinite(v) && isfinite(point.lr) &&
            (lower ? 0 <= v <= origin : v >= origin) || continue
        if point.lr > cutoff && point.lr - cutoff > tolerance
            first_outside = lower ? max(first_outside, v) : min(first_outside, v)
        elseif point.lr < cutoff && cutoff - point.lr > tolerance
            last_inside = lower ? min(last_inside, v) : max(last_inside, v)
        end
    end
    return lower ? last_inside <= first_outside : last_inside >= first_outside
end

"""
    _profile_invert_callback(baseline_nll, refit; side, inside_v, outside_v,
        cutoff, center_v=inside_v, tol_D=1e-4, tol_neg=nothing, maxiter=60,
        observed=NamedTuple[])

Invert one finite accepted LR bracket on the nonnegative variance scale. The
callback `refit(v, stage)` supplies accepted objective values and provenance;
failed refits are never outside-bracket evidence. Retain raw LR values, verify
the final endpoint by refitting, and refuse observed outward re-entry. This
helper neither expands a bracket nor proves global optimality or coverage.
`maxiter` limits midpoint evaluations. An existing bracket root still requires
a verification refit even when no midpoint evaluations are allowed.
`center_v` is the fitted variance: supply it explicitly when `inside_v` is a
later bracket point. Historical points require complete objective/provenance
receipts and are revalidated; the entire observed path from the center counts.
"""
function _profile_invert_callback(baseline_nll::Real, refit; side::Symbol,
        inside_v::Real, outside_v::Real, cutoff::Real, tol_D::Real=1e-4,
        center_v::Real=inside_v, tol_neg=nothing, maxiter::Integer=60,
        observed::AbstractVector=NamedTuple[])
    side in (:lower, :upper) || throw(ArgumentError("side must be :lower or :upper"))
    isfinite(cutoff) && cutoff > 0 || throw(ArgumentError("cutoff must be positive and finite"))
    isfinite(tol_D) && 0 < tol_D < cutoff ||
        throw(ArgumentError("tol_D must be positive, finite, and smaller than cutoff"))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    origin, edge = _profile_variance_float(inside_v), _profile_variance_float(outside_v)
    (side === :lower ? edge < origin : edge > origin) ||
        throw(ArgumentError("outside_v must lie outward from inside_v"))
    center = _profile_variance_float(center_v)
    (side === :lower ? origin <= center : origin >= center) ||
        throw(ArgumentError("inside_v must lie on the requested side of center_v"))
    points = Any[]
    active_identity = Ref{Any}(nothing)
    inside = nothing
    outside = nothing
    finish(status; endpoint=NaN, at_boundary=false, endpoint_check=nothing) =
        (status=status, endpoint=endpoint, at_boundary=at_boundary,
         bracket=(inside=inside, outside=outside), points=copy(points),
         endpoint_check=endpoint_check)
    evaluate(v, stage) = begin
        point = _profile_lr_refit(baseline_nll, v, refit; tol_D=tol_D,
            tol_neg=tol_neg, stage=stage)
        if _profile_point_usable(point) && active_identity[] !== nothing
            isequal(_profile_provenance_identity(point.provenance), active_identity[]) ||
                throw(ArgumentError("refit callback changed profile identity"))
        end
        push!(points, point)
        point
    end
    refusal(point) = point.status === :baseline_not_maximized ?
        :baseline_not_maximized : :invalid_refit
    reentry() = _profile_trace_reenters(points, center, side, cutoff, tol_D)
    inside = evaluate(origin, :bracket_inside)
    _profile_point_usable(inside) || return finish(refusal(inside))
    inside.lr <= cutoff || return finish(:invalid_bracket)
    identity = _profile_provenance_identity(inside.provenance)
    active_identity[] = identity
    # Historical expansion points are evidence, not trusted LR inputs. Rebuild
    # each statistic from its retained objective and preserve failed attempts.
    for prior in observed
        all(name -> hasproperty(prior, name), (:fixed_variance, :objective_nll,
            :raw_lr, :status, :provenance, :refit_accepted)) ||
            throw(ArgumentError("observed profile point is missing objective or provenance fields"))
        receipt = hasproperty(prior, :refit_receipt) ? prior.refit_receipt :
            (accepted=prior.refit_accepted, objective_nll=prior.objective_nll,
             status=prior.status, provenance=prior.provenance)
        point = _profile_lr_refit(baseline_nll, prior.fixed_variance,
            (v, stage) -> receipt; tol_D=tol_D, tol_neg=tol_neg, stage=:observed_verify)
        # A retained receipt preserves its original numeric type. A point made
        # by _profile_lr_refit stores the converted Float64 objective.
        (isequal(receipt.objective_nll, prior.objective_nll) ||
            (prior.objective_nll isa Float64 && isequal(point.objective_nll, prior.objective_nll))) &&
            isequal(receipt.provenance, prior.provenance) &&
            receipt.accepted === prior.refit_accepted ||
            throw(ArgumentError("observed profile point disagrees with its retained receipt"))
        push!(points, point)
        _profile_point_usable(point) || return finish(refusal(point))
        prior.status in (:accepted, :roundoff_adjusted) || return finish(refusal(prior))
        hasproperty(receipt.provenance, :fixed_variance) &&
            receipt.provenance.fixed_variance == prior.fixed_variance ||
            throw(ArgumentError("historical provenance must match its fixed variance"))
        !hasproperty(receipt, :fixed_variance) || receipt.fixed_variance == prior.fixed_variance ||
            throw(ArgumentError("historical receipt fixed variance was changed"))
        isequal(_profile_provenance_identity(receipt.provenance), identity) ||
            throw(ArgumentError("historical receipt belongs to another profile"))
    end
    reentry() && return finish(:nonmonotone_profile)
    outside = evaluate(edge, :bracket_outside)
    _profile_point_usable(outside) || return finish(refusal(outside))
    reentry() && return finish(:nonmonotone_profile)
    # Adding the tolerance to the cutoff can round outward by an ulp.
    residual = outside.lr - cutoff
    if side === :lower && iszero(edge) && residual <= tol_D
        status = abs(residual) <= tol_D ? :boundary_crossing : :boundary_inside
        return finish(status; endpoint=0.0, at_boundary=true, endpoint_check=outside)
    end
    outside.lr >= cutoff || return finish(:invalid_bracket)
    function verify(trial)
        final = evaluate(trial.fixed_variance, :endpoint_verify)
        _profile_point_usable(final) || return finish(refusal(final); endpoint_check=final)
        reentry() && return finish(:nonmonotone_profile; endpoint_check=final)
        abs(final.lr-cutoff) <= tol_D || return finish(:root_not_verified; endpoint_check=final)
        return finish(:root_verified; endpoint=final.fixed_variance, endpoint_check=final)
    end
    residual <= tol_D && return verify(outside)
    inside.lr == cutoff && return verify(inside)
    for _ in 1:maxiter
        lo, hi = minmax(inside.fixed_variance, outside.fixed_variance)
        mid = lo + (hi - lo) / 2
        lo < mid < hi || break
        trial = evaluate(mid, :root_iteration)
        _profile_point_usable(trial) || return finish(refusal(trial))
        reentry() && return finish(:nonmonotone_profile)
        abs(trial.lr-cutoff) <= tol_D && return verify(trial)
        if trial.lr < cutoff
            inside = trial
        else
            outside = trial
        end
    end
    return finish(:root_not_verified)
end
