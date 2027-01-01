# Screen Optim's raw result before it becomes user-visible fields.
#
# THE DEFECT THIS EXISTS TO PREVENT. Objective closures across this package return a large
# FINITE sentinel when they cannot be evaluated (`catch; return 1e12`, or
# `isfinite(v) ? v : 1e12`). That is correct *inside* the closure — it is a barrier keeping
# the line search out of a bad region. The defect is what happens next:
# `Optim.minimum(res)` carries the sentinel out, the finite-difference gradient of the flat
# plateau is exactly zero so `Optim.converged(res)` fires `g_converged` at iteration 0, and
# the constructor stores `-1.0e12` as `loglik` with `converged = true`. `Base.show` gates
# its NOT-CONVERGED tag on `converged == false`, so it prints as a clean fit, and
# `aic`/`bic` turn it into a finite ~2e12 criterion.
#
# Measured before this helper existed:
#   * one zero cell in Gamma data       → converged=true, loglik=-1.0e12, aic=2.0e12
#   * NB grouped_cov with a non-LogLink → converged=true, loglik=-1.0e12, iterations=0,
#     100% of calls under the documented default `hessian = :observed` — and the package's
#     own `ArgumentError("hessian=:observed is currently supported only for NB2 with
#     LogLink()")` was being swallowed to produce it.
#
# WHY ONE SHARED HELPER rather than a verdict function per fitter. `_tweedie_verdict`
# (families/tweedie.jl:186) and `_phylo_verdict` (fit_phylo.jl:92) are family-specific
# because they carry extra tests — Tweedie's ξ-boundary and gradient-scale checks, for
# instance. These sites need only one question: "is this the plateau?". Copying ninety
# hand-written verdict functions is the drift machine that produced this class in the first
# place.
#
# CONVENTION: failure reports `loglik = -Inf` and `converged = false`, matching
# `_phylo_verdict`. `-Inf` cannot masquerade as a finite AIC and it trips every downstream
# `isfinite` check — including existing test assertions that currently pass on −1e12.

const _NLL_SENTINEL = 1e12

# A decade below the sentinel and far above any reachable real negative log-likelihood.
# Matches `_FD_FAIL_THRESHOLD` (confint_family.jl:1865) so one threshold covers both the
# fitting and the interval machinery. Also catches near-plateau stalls and clamped values
# well above 1e11 that are equally not log-likelihoods.
const _NLL_FAIL_THRESHOLD = 1e11

_nll_failed(nll::Real) = !isfinite(nll) || nll >= _NLL_FAIL_THRESHOLD

"""Diagnostics used by the staged fit-convergence contract.

`objective` is maximised and equals `logLik + log_prior`; `logLik` is always
the unpenalised data objective. `pd_hessian` describes the objective used for
the fit, while `pd_hessian_unpenalised` records data-only curvature. A fit can
remain converged when only the penalised Hessian is positive definite; in that
case `prior_held_params` names the prior targets that supplied the missing
curvature.
"""
struct FitConvergence
    status::Symbol
    optimizer_finished::Bool
    relative_gradient::Float64
    raw_relative_gradient::Float64
    pd_hessian::Bool
    penalized::Bool
    objective::Float64
    logLik::Float64
    log_prior::Float64
    pd_hessian_unpenalised::Bool
    prior_held_params::Vector{String}
    se_type::Symbol
    boundary_check_available::Bool
    boundary_params::Vector{String}
end

const _GLLVM_CONVERGENCE_PROPERTIES = (:status, :optimizer_finished, :relative_gradient,
    :raw_relative_gradient, :pd_hessian, :penalized, :objective, :logLik, :log_prior,
    :pd_hessian_unpenalised, :prior_held_params, :se_type,
    :boundary_check_available, :boundary_params)

# Used only by legacy/approximate result constructors that cannot supply the
# optimizer, gradient, boundary scan, and Hessian evidence. Their convergence
# is therefore unavailable and must fail closed.
_fit_unavailable_convergence(logLik::Real) = FitConvergence(:degenerate, false,
    Inf, Inf, false, false, Float64(logLik), Float64(logLik), 0.0, false,
    String[], :ml, false, String[])

"""Project a minimization gradient onto lower/upper-bound KKT cones.

`lower` and `upper` contain one-based gradient indices at active bounds. For a
lower bound the valid score is nonnegative; for an upper bound it is
nonpositive. `lower_scores` and `upper_scores` optionally provide the score in
the natural constrained coordinate when the optimizer uses a transformation
(for example, a log-SD coordinate).
"""
function _fit_projected_gradient(gradient::AbstractVector; lower = (), upper = (),
        lower_scores = Dict(), upper_scores = Dict())
    projected = Float64.(gradient)
    lower_indices = Int.(collect(lower))
    upper_indices = Int.(collect(upper))
    all(i -> 1 <= i <= length(projected), vcat(lower_indices, upper_indices)) ||
        throw(ArgumentError("boundary gradient index is out of range"))
    isempty(intersect(lower_indices, upper_indices)) ||
        throw(ArgumentError("a boundary gradient index cannot be both lower and upper"))
    for (indices, scores, project) in ((lower_indices, lower_scores, min),
                                        (upper_indices, upper_scores, max))
        for index in indices
            score = Float64(get(scores, index, projected[index]))
            # Preserve non-finite evidence so `_fit_convergence` classifies it
            # as degenerate instead of throwing from the fit path.
            projected[index] = project(score, 0.0)
        end
    end
    return projected
end

"""Convert a log-coordinate score to a finite natural-positive-coordinate score."""
function _fit_natural_positive_score(log_score::Real, value::Real)
    isfinite(log_score) || return Float64(log_score)
    value > 0 || return iszero(log_score) ? NaN :
        copysign(floatmax(Float64), Float64(log_score))
    score = Float64(log_score) / Float64(value)
    return isfinite(score) ? score : copysign(floatmax(Float64), Float64(log_score))
end

"""Return whether a finite symmetric Hessian is positive definite."""
function _fit_hessian_pd(H)
    H === nothing && return false
    H isa AbstractMatrix || return false
    size(H, 1) == size(H, 2) || return false
    all(isfinite, H) || return false
    isapprox(H, H'; rtol = 1e-8, atol = 1e-10) || return false
    try
        cholesky(Symmetric((H + H') / 2); check = true)
        return true
    catch e
        e isa PosDefException || rethrow()
        return false
    end
end

"""Central finite-difference gradient for a scalar objective."""
function _fit_fd_gradient(objective, θ::AbstractVector; step::Float64 = 1e-5)
    g = Vector{Float64}(undef, length(θ))
    for j in eachindex(θ)
        h = step * max(1.0, abs(Float64(θ[j])))
        plus = Float64.(θ); minus = Float64.(θ)
        plus[j] += h; minus[j] -= h
        fp, fm = objective(plus), objective(minus)
        (fp isa Real && fm isa Real && isfinite(fp) && isfinite(fm)) || return fill(NaN, length(θ))
        g[j] = (fp - fm) / (2h)
    end
    return g
end

"""Finite-difference a gradient to obtain a symmetric Hessian."""
function _fit_fd_hessian_from_gradient(gradient, θ::AbstractVector; step::Float64 = 1e-4)
    d = length(θ)
    H = Matrix{Float64}(undef, d, d)
    for j in eachindex(θ)
        h = step * max(1.0, abs(Float64(θ[j])))
        plus = Float64.(θ); minus = Float64.(θ)
        plus[j] += h; minus[j] -= h
        gp, gm = gradient(plus), gradient(minus)
        (gp isa AbstractVector && gm isa AbstractVector && length(gp) == d &&
            length(gm) == d && all(isfinite, gp) && all(isfinite, gm)) ||
            return fill(NaN, d, d)
        H[:, j] .= (gp .- gm) ./ (2h)
    end
    return (H + H') / 2
end

function _fit_hessian_from_gradient(gradient, θ::AbstractVector; fd_step::Float64 = 1e-4)
    H = try
        ForwardDiff.jacobian(gradient, Float64.(θ))
    catch _e
        _e isa InterruptException && rethrow()
        nothing
    end
    if H === nothing || size(H) != (length(θ), length(θ)) || !all(isfinite, H)
        H = _fit_fd_hessian_from_gradient(gradient, θ; step = fd_step)
    else
        H = (H + H') / 2
    end
    return H
end

function _fit_objective_gradient(objective, θ::AbstractVector)
    g = try
        ForwardDiff.gradient(objective, Float64.(θ))
    catch _e
        _e isa InterruptException && rethrow()
        nothing
    end
    if g === nothing || length(g) != length(θ) || !all(isfinite, g)
        return _fit_fd_gradient(objective, θ)
    end
    return g
end

function _fit_fd_hessian(objective, θ::AbstractVector; step::Float64 = 1e-4)
    d = length(θ)
    H = Matrix{Float64}(undef, d, d)
    x = Float64.(θ)
    f0 = objective(x)
    f0 isa Real && isfinite(f0) || return fill(NaN, d, d)
    hs = step .* max.(1.0, abs.(x))
    for i in 1:d
        xp, xm = copy(x), copy(x)
        xp[i] += hs[i]; xm[i] -= hs[i]
        fp, fm = objective(xp), objective(xm)
        (fp isa Real && fm isa Real && isfinite(fp) && isfinite(fm)) || return fill(NaN, d, d)
        H[i, i] = (fp - 2 * f0 + fm) / hs[i]^2
        for j in (i + 1):d
            xpp, xpm, xmp, xmm = copy(x), copy(x), copy(x), copy(x)
            xpp[i] += hs[i]; xpp[j] += hs[j]
            xpm[i] += hs[i]; xpm[j] -= hs[j]
            xmp[i] -= hs[i]; xmp[j] += hs[j]
            xmm[i] -= hs[i]; xmm[j] -= hs[j]
            vals = (objective(xpp), objective(xpm), objective(xmp), objective(xmm))
            all(v -> v isa Real && isfinite(v), vals) || return fill(NaN, d, d)
            Hij = (vals[1] - vals[2] - vals[3] + vals[4]) / (4hs[i] * hs[j])
            H[i, j] = Hij
            H[j, i] = Hij
        end
    end
    return H
end

function _fit_objective_hessian(objective, θ::AbstractVector)
    H = try
        ForwardDiff.hessian(objective, Float64.(θ))
    catch _e
        _e isa InterruptException && rethrow()
        nothing
    end
    if H !== nothing && size(H) == (length(θ), length(θ)) && all(isfinite, H) &&
       isapprox(H, H'; rtol = 1e-8, atol = 1e-10)
        return Matrix(Symmetric((H + H') / 2))
    end
    return _fit_fd_hessian(objective, θ)
end

"""Create one fit verdict from objective, gradient, curvature and boundary evidence.

This is the common gate for fitters that provide those quantities. Missing or
invalid curvature is classified as `:degenerate`; it is never silently treated
as a successful fit. `relative_gradient` is max-absolute gradient divided by
`max(1, abs(objective))`, using `projected_gradient` when supplied. The raw
optimizer-coordinate norm remains available as `raw_relative_gradient`.
"""
function _fit_convergence(; optimizer_finished::Bool, objective::Real, logLik::Real,
        log_prior::Real = 0.0, penalized::Bool = !iszero(log_prior),
        gradient, projected_gradient = nothing, hessian, hessian_unpenalised = hessian,
        prior_targets = String[], boundary_params = String[],
        boundary_check_available::Bool = false,
        relative_gradient_tol::Real = 1e-5)
    isfinite(relative_gradient_tol) && relative_gradient_tol > 0 ||
        throw(ArgumentError("relative_gradient_tol must be positive and finite"))
    grad = try Float64.(gradient) catch _e; _e isa InterruptException && rethrow(); Float64[] end
    projected = projected_gradient === nothing ? grad :
        try Float64.(projected_gradient) catch _e; _e isa InterruptException && rethrow(); Float64[] end
    finite = isfinite(objective) && isfinite(logLik) && isfinite(log_prior) &&
        !isempty(grad) && all(isfinite, grad) && length(projected) == length(grad) &&
        all(isfinite, projected)
    scale = max(1.0, abs(Float64(objective)))
    raw_relative_gradient = finite ? maximum(abs, grad) / scale : Inf
    relative_gradient = finite ? maximum(abs, projected) / scale : Inf
    pd = _fit_hessian_pd(hessian)
    pd0 = _fit_hessian_pd(hessian_unpenalised)
    held = pd && !pd0 && penalized ? String.(prior_targets) : String[]
    boundary = String.(boundary_params)
    status = if !finite
        :degenerate
    elseif !optimizer_finished || relative_gradient > relative_gradient_tol
        :not_converged
    elseif !isempty(boundary)
        :boundary
    elseif !boundary_check_available
        :degenerate
    elseif !pd && isempty(held)
        :degenerate
    else
        :converged
    end
    return FitConvergence(status, optimizer_finished, relative_gradient,
        raw_relative_gradient, pd, penalized,
        Float64(objective), Float64(logLik), Float64(log_prior), pd0, held,
        penalized ? :penalised : :ml, boundary_check_available, boundary)
end

"""
    _fit_verdict(res) -> (loglik, converged, iterations)
    _fit_verdict(nll, converged, iterations) -> (loglik, converged, iterations)

Convert an `Optim` result into user-visible fields, refusing to report a failure sentinel
as a log-likelihood. A run that ended on the penalty plateau returns
`(-Inf, false, iterations)` regardless of what `Optim.converged` claims — the optimiser
cannot tell the difference, because the gradient of a constant is exactly zero.

The three-argument form is for fitters that construct their result without an `Optim`
object (an `iterations = 0` early return, or a grid search keeping a best record).
"""
function _fit_verdict(res)
    return _fit_verdict(Optim.minimum(res), Optim.converged(res), Optim.iterations(res))
end

"""Evaluate the universal convergence contract when a fitter supplies its objective.

Routes that call `_fit_verdict(res)` without their objective can only retain the
legacy optimizer/sentinel check. New and migrated fitters should pass the exact
minimization objective here, plus their route-specific boundary evidence.
"""
function _fit_objective_verdict(res, objective; boundary_params = String[],
        boundary_check_available::Bool = false, relative_gradient_tol::Real = 1e-5)
    diagnostics = _fit_objective_diagnostics(Optim.minimizer(res), Optim.converged(res),
        Optim.iterations(res), objective; boundary_params = boundary_params,
        boundary_check_available = boundary_check_available,
        relative_gradient_tol = relative_gradient_tol)
    return diagnostics.logLik, diagnostics.status === :converged, Optim.iterations(res)
end

function _fit_objective_diagnostics(θ̂::AbstractVector, optimizer_finished::Bool,
        iterations::Integer, objective; boundary_params = String[],
        boundary_check_available::Bool = false, relative_gradient_tol::Real = 1e-5)
    nll = try objective(θ̂) catch _e; _e isa InterruptException && rethrow(); Inf end
    failed = !(nll isa Real) || _nll_failed(nll)
    gradient = failed ? fill(NaN, length(θ̂)) : _fit_objective_gradient(objective, θ̂)
    hessian = failed ? fill(NaN, length(θ̂), length(θ̂)) :
        _fit_objective_hessian(objective, θ̂)
    ll = failed ? -Inf : -Float64(nll)
    diagnostics = _fit_convergence(optimizer_finished = optimizer_finished,
        objective = ll, logLik = ll, gradient = gradient, hessian = hessian,
        boundary_params = boundary_params,
        boundary_check_available = boundary_check_available,
        relative_gradient_tol = relative_gradient_tol)
    return diagnostics
end

function _fit_objective_verdict(θ̂::AbstractVector, optimizer_finished::Bool,
        iterations::Integer, objective; boundary_params = String[],
        boundary_check_available::Bool = false, relative_gradient_tol::Real = 1e-5)
    diagnostics = _fit_objective_diagnostics(θ̂, optimizer_finished, iterations, objective;
        boundary_params = boundary_params, boundary_check_available = boundary_check_available,
        relative_gradient_tol = relative_gradient_tol)
    return diagnostics.logLik, diagnostics.status === :converged, Int(iterations)
end

# Largest absolute gradient of the optimiser's objective at the returned optimum
# (`Optim.g_residual`), stored as `gradient_norm` on fit types. `Inf` when it is not finite or the
# search ended on the failure sentinel, whose flat plateau has gradient 0 and would look like a
# perfect optimum; the fit types use `NaN` for "not recorded". It never feeds `converged`.
function _fit_gradient_norm(res)
    g = Float64(Optim.g_residual(res))
    return isfinite(g) && !_nll_failed(Optim.minimum(res)) ? g : Inf
end

function _fit_verdict(nll::Real, converged::Bool, iterations::Integer)
    _nll_failed(nll) && return (-Inf, false, Int(iterations))
    return (-Float64(nll), converged, Int(iterations))
end

# An all-zero `Λ_init` (K >= 1) is a stationary point of every latent-variable objective:
# each site's mode stays at 0, so the gradient with respect to the loadings is exactly 0 and
# the optimiser stops at once with `Optim.converged = true` (Poisson, Binomial and GP-1
# measured: loglik -633.40 against -592.07 from the default start, and so on). The numbers
# are kept; the fit is reported as not converged, with one warning that names `Λ_init`.
# Only fires when the caller supplied the zero start AND every fitted loading is exactly 0,
# so a default start, or a zero start the optimiser moved off, is untouched.
function _zero_lambda_init_verdict(conv::Bool, Λ_init, Λ̂::AbstractMatrix; caller::AbstractString)
    (Λ_init === nothing || isempty(Λ̂)) && return conv
    (all(iszero, Λ_init) && all(iszero, Λ̂)) || return conv
    @warn string(caller, ": the supplied Λ_init is all zeros and the fit ended with every loading ",
        "exactly zero. Zero loadings are a stationary point (the gradient with respect to the ",
        "loadings is zero there), so the optimiser stopped at its start. Returning converged = ",
        "false; pass a non-zero Λ_init (for example 0.01 in every entry) or leave Λ_init unset.")
    return false
end

# ---------------------------------------------------------------------------------------
# Is the stopping point a real optimum?  Maths: docs/dev-log/decisions/
# convergence-verdict-stationarity.md.
#
# `Optim.converged` is true when the search stopped because `x` or the objective no longer
# changed, whatever the gradient is. A line search that cannot move therefore reads as
# convergence. The test below asks the scale-free question instead: how far below `f(x)`
# can the objective still be taken? That attainable decrease is `g' H^-1 g / 2`, the
# gradient measured against the curvature, and it is compared with a tolerance in
# log-likelihood units and with the rounding error of the objective itself.

# Largest attainable decrease, in log-likelihood units, that still counts as an optimum.
# A decrease `D` puts every estimate within `sqrt(2D)` standard errors of the optimum, so
# 1e-3 means within 0.045 standard errors.
const _STATIONARITY_ETA = 1e-3

# A decrease below `kappa` times the measured rounding error of the objective cannot be
# told from rounding and also counts as an optimum.
const _STATIONARITY_KAPPA = 100.0

# The rounding term never lifts the threshold above this. A larger change under a move of
# a few units in the last place is a jump in the objective, not rounding, and a jump next
# to `x` must not hide a better point.
const _STATIONARITY_MAX_FLOOR = 1e-2

function _stationarity_value(objective, x)
    v = try
        objective(x)
    catch err
        err isa InterruptException && rethrow()
        NaN
    end
    return v isa Real ? Float64(v) : NaN
end

"""
    _fit_stationarity(objective, x; eta, kappa, full = false) -> NamedTuple

Test whether `x` is a minimum of `objective`, using objective values only.

The largest decrease found near `x` is compared with
`threshold = max(eta, min(kappa * noise, 1e-2))`. `noise` is the measured rounding error of the
objective at `x`: the largest of `16 eps() max(1, |f|)`, the change when `x` moves by a
few units in the last place, and the change when `x` is evaluated a second time.

Each coordinate is probed at `x - h` and `x + h`. The parabola through the three values
has its lowest point `c1^2 / (8 c2)` below `f(x)`, where `c1 = f(x+h) - f(x-h)` and
`c2 = f(x+h) - 2 f(x) + f(x-h)`; that is `g_i^2 / (2 H_ii)`, and the step cancels. A joint
step follows and, when the slopes that are left could matter, up to six conjugate
directions for valleys that run across the axes. The verdict uses the decrease that was
actually found, so `stationary = false` always comes with a point `x_better` whose
objective is lower than `f(x)` by more than `threshold`. `stationary = true` means that no
such point was found, not that there is none.

Returns `(stationary, decrease, threshold, noise, x_better, evaluations)`. The search
stops at the first point that is low enough unless `full = true`. The last evaluation is
at `x`. Cost: about four to ten evaluations per parameter, and at most ten more per
parameter plus thirty when conjugate directions are tried.
"""
function _fit_stationarity(objective, x::AbstractVector; eta::Real = _STATIONARITY_ETA,
        kappa::Real = _STATIONARITY_KAPPA, full::Bool = false)
    x0 = collect(Float64, x)
    d = length(x0)
    evaluations = Ref(0)
    value(z) = (evaluations[] += 1; _stationarity_value(objective, z))
    f0 = value(x0)
    _nll_failed(f0) && return (stationary = false, decrease = NaN, threshold = NaN,
        noise = NaN, x_better = x0, evaluations = evaluations[])
    u = eps(Float64)
    # Rounding error of the objective at x.
    noise = 16 * u * max(1.0, abs(f0))
    for j in 1:4
        z = [x0[i] * (1 + (isodd((i - 1) ÷ j) ? -2 : 2) * j * u) for i in 1:d]
        v = value(z)
        _nll_failed(v) || (noise = max(noise, abs(v - f0)))
    end
    v = value(x0)
    _nll_failed(v) || (noise = max(noise, abs(v - f0)))
    threshold = max(Float64(eta), min(Float64(kappa) * noise, _STATIONARITY_MAX_FLOOR))
    # The second difference aimed for: a move of about 0.01 standard errors, and well
    # clear of the rounding error.
    target = max(1e-4, 1e3 * noise)
    clear = 10 * noise
    best = f0
    x_better = copy(x0)
    low_enough() = !full && f0 - best > threshold
    unit = zeros(d)     # one standard error of each coordinate, the others held fixed
    slope = zeros(d)    # the gradient in those units
    move = zeros(d)
    z = copy(x0)
    for i in 1:d
        low_enough() && break
        scale = max(1.0, abs(x0[i]))
        h = cbrt(u) * scale
        h_used = h
        fp = NaN; fm = NaN; c1 = NaN; c2 = NaN
        away = 0.0
        for stage in 1:4
            z[i] = x0[i] + h; fp_try = value(z)
            z[i] = x0[i] - h; fm_try = value(z)
            z[i] = x0[i]
            if _nll_failed(fp_try) || _nll_failed(fm_try)
                # A probe point is in a failure region: note the other side when it is
                # lower, and come closer.
                if away == 0
                    !_nll_failed(fp_try) && fp_try < f0 && (away = h)
                    !_nll_failed(fm_try) && fm_try < f0 && (away = -h)
                end
                h /= 30
                continue
            end
            fp = fp_try; fm = fm_try; h_used = h
            fp < best && (best = fp; x_better = copy(x0); x_better[i] = x0[i] + h)
            fm < best && (best = fm; x_better = copy(x0); x_better[i] = x0[i] - h)
            c1 = fp - fm
            c2 = fp - 2 * f0 + fm
            if c2 > clear
                if c2 < target / 30 && h < scale
                    h = min(h * sqrt(target / c2), h * 1e3, scale)
                elseif c2 > target * 30
                    h = max(h * sqrt(target / c2), h / 1e3)
                else
                    break
                end
            else
                h < scale || break
                h = min(h * 100, scale)
            end
        end
        # Next to a failure region the pairs are too short to show what is to be gained:
        # walk along this coordinate, away from the region, while the objective falls.
        last = f0
        while away != 0 && abs(away) <= scale && !low_enough()
            z[i] = x0[i] + away; v = value(z); z[i] = x0[i]
            (_nll_failed(v) || v >= last) && break
            last = v
            v < best && (best = v; x_better = copy(x0); x_better[i] = x0[i] + away)
            away *= 4
        end
        isfinite(c1) || continue
        if c2 > clear
            unit[i] = h_used / sqrt(c2)
            slope[i] = c1 / (2 * h_used) * unit[i]
            lowest = -h_used * c1 / (2 * c2)
            move[i] = clamp(lowest, -10 * h_used, 10 * h_used)
            # Confirm the lowest point of the parabola when it could matter: the point
            # itself, however far it is, then the shorter move.
            for m in (lowest, move[i])
                (c1^2 / (8 * c2) > threshold / 4 && !low_enough()) || break
                z[i] = x0[i] + m; fc = value(z); z[i] = x0[i]
                if !_nll_failed(fc) && fc < best
                    best = fc; x_better = copy(x0); x_better[i] = x0[i] + m
                end
            end
        elseif min(fp, fm) < f0
            # Flat or concave along this coordinate: the lower end is the move.
            move[i] = fp < fm ? h_used : -h_used
        end
    end
    # Joint step: every coordinate to the lowest point of its own parabola.
    if !low_enough() && any(!iszero, move)
        whole = NaN
        for t in (1.0, 0.5, 0.25, 0.1)
            zz = x0 .+ t .* move
            v = value(zz)
            t == 1.0 && (whole = v)
            (!_nll_failed(v) && v < best) && (best = v; x_better = zz)
            low_enough() && break
        end
        # A valley that runs across the axes, or a stop next to a failure region: the
        # coordinate moves are far too short. Keep going the same way while the objective
        # keeps falling, without leaving the range of the coordinate probes.
        reach = minimum(max(1.0, abs(x0[i])) / abs(move[i]) for i in 1:d if move[i] != 0)
        t = 1.0
        last = whole
        while !low_enough() && !_nll_failed(last) && last < f0 && 4 * t <= reach
            t *= 4
            zz = x0 .+ t .* move
            v = value(zz)
            (_nll_failed(v) || v >= last) && break
            last = v
            v < best && (best = v; x_better = zz)
        end
    end
    # Conjugate directions, every coordinate in its own standard errors. A valley that runs
    # across the axes, such as the one between the intercepts and the slope of an uncentred
    # covariate, hides a large decrease behind small slopes, and the steps above show little
    # of it. At an optimum no slope is left and this is skipped.
    here = copy(x0)
    f_here = f0
    dir = -slope
    small = sqrt(target)
    rounds = sum(abs2, slope) / 2 > threshold / 1000 ? 6 : 0
    for round in 1:rounds
        along = dot(slope, dir)
        (along < 0 && !low_enough()) || break
        # The lowest point along `dir`, from the slope and one more value.
        t = small / norm(dir)
        v = value(here .+ t .* unit .* dir)
        _nll_failed(v) && break
        bend = 2 * (v - f_here - along * t) / t^2
        step = bend > 0 ? -along / bend : 1 / norm(dir)
        f_next = f_here
        for part in (1.0, 0.25, 0.05, 0.01)
            zz = here .+ (part * step) .* unit .* dir
            v = value(zz)
            (!_nll_failed(v) && v < f_here) && (f_next = v; here = zz; break)
        end
        f_next < f_here || break
        f_here = f_next
        f_here < best && (best = f_here; x_better = copy(here))
        (low_enough() || round == rounds) && break
        previous = slope
        slope = zeros(d)
        z .= here
        for i in 1:d
            unit[i] > 0 || continue
            z[i] = here[i] + small * unit[i]; fp = value(z)
            z[i] = here[i] - small * unit[i]; fm = value(z)
            z[i] = here[i]
            _nll_failed(fp) || _nll_failed(fm) || (slope[i] = (fp - fm) / (2 * small))
        end
        dir = -slope .+ max(0.0, dot(slope, slope .- previous) / sum(abs2, previous)) .* dir
    end
    # A lower value has to be seen twice, and the search ends at x.
    if best < f0
        v = value(x_better)
        best = _nll_failed(v) ? f0 : max(best, v)
    end
    v = value(x0)
    base = _nll_failed(v) ? f0 : min(f0, v)
    decrease = max(base - best, 0.0)
    decrease > 0 || (x_better = x0)
    return (stationary = decrease <= threshold, decrease = decrease, threshold = threshold,
        noise = noise, x_better = x_better, evaluations = evaluations[])
end

"""
    _fit_verdict(res, objective; eta, kappa) -> (loglik, converged, iterations)

The shared convergence rule for a fitter that passes the objective it minimised:

    converged = Optim.converged(res)
                and the objective is not the failure sentinel
                and (the optimiser met its gradient test
                     or the stopping point passes `_fit_stationarity`).

A fit that stopped on its gradient test is not examined and costs nothing extra. Only a
stop on "no change" or "small change" in `x` or in the objective is tested. Estimates,
log-likelihood and iteration count are never changed.
"""
function _fit_verdict(res, objective; eta::Real = _STATIONARITY_ETA,
        kappa::Real = _STATIONARITY_KAPPA)
    loglik, converged, iterations = _fit_verdict(res)
    (converged && !Optim.g_converged(res)) || return (loglik, converged, iterations)
    x = Optim.minimizer(res)
    x isa AbstractVector || return (loglik, converged, iterations)
    stationary = _fit_stationarity(objective, x; eta = eta, kappa = kappa).stationary
    return (loglik, stationary, iterations)
end

# Finished at a limit, or not finished? Both give `converged = false`, and most result types
# do not say which it was. `select_lv` has to know: a finished fit at a limit of the model has a
# log-likelihood that can be compared, a failed search has not. The rules that judge a limit
# call `_note_fit_at_limit` when they turn a good verdict into `false`; `_with_limit_note` runs
# a fit and returns it with that note. A limit at which the likelihood itself has no upper bound
# (constant responses) leaves no note.
const _LIMIT_NOTE_KEY = :GLLVModels_fit_at_limit

function _note_fit_at_limit()
    note = get(task_local_storage(), _LIMIT_NOTE_KEY, nothing)
    note === nothing || (note[] = true)
    return nothing
end

function _with_limit_note(run_fit)
    note = Ref(false)
    fit = task_local_storage(run_fit, _LIMIT_NOTE_KEY, note)
    return fit, note[]
end

# Whether a likelihood with no residual variance left for the traits in the rows of `R` still has
# an upper bound. `R` holds their responses minus the fitted mean, on the scale of the linear
# predictor. It has one when no row is constant and no row is a combination of the others: the
# latent variables then carry all the variance of these traits. Otherwise the fitted covariance
# is singular and the likelihood grows without limit. Unobserved cells are zero in `R`.
# `size_y` is the size of each trait's own values, against which a constant row is judged.
function _zero_residual_bounded(R::AbstractMatrix, size_y::AbstractVector)
    all(isfinite, R) || return false
    len = vec(sqrt.(sum(abs2, R; dims = 2)))
    any(len .<= 1e-10 .* max.(size_y, floatmin(Float64))) && return false
    return rank(R ./ len; rtol = 1e-8) == size(R, 1)
end

# Dispersion-bound honesty. Responses with no or almost no spread (constant, or one site) leave a
# dispersion parameter nothing to describe: the likelihood rises without bound as a Gamma
# shape, a Beta precision or a lognormal log-scale sigma runs to its edge, and the
# optimiser's zero-length last step reads as converged. `value` is the estimate on its own
# scale; `runaway` says whether it has passed `bound`. The estimate and the log-likelihood
# are returned as they are; only the verdict changes, with one warning naming the parameter.
function _disp_bound_verdict(conv::Bool, caller::AbstractString, name::AbstractString,
                             value::Real, bound::Real, runaway::Bool)
    conv && runaway || return conv
    @warn "$caller: the dispersion estimate $name = $(value) ran past the bound $(bound) (the responses show no or almost no spread for it to describe, for example constant responses), so the likelihood has no maximum and the reported loglik is not one. The fit is reported as not converged."
    return false
end

# A phylogenetic variance that ended at zero (#1645). The species effects of a non-Gaussian fit
# are on the link scale, so their standard deviation at the tips, sqrt(σ² × tree height), is
# read as it is; below 1e-3 the effect counts as zero. For a Normal response it is compared
# with the residual standard deviation instead (`reference` is the residual variance).
const _PHYLO_ZERO_VARIANCE = 1e-6

function _phylo_variance_at_zero(σ²_phy::Real, phy; reference::Real = 1.0)
    isfinite(σ²_phy) && σ²_phy >= 0 || return false
    height = mean(_phylo_root_to_tip_heights(phy)[phy.leaf_indices])
    return σ²_phy * height < _PHYLO_ZERO_VARIANCE * reference
end

# Verdict of a phylogenetic fit with one variance `σ²_phy`. `converged` is the fitter's own
# verdict on the stop. When that is good but the variance ended at zero, the numbers are kept,
# `converged` becomes false and one warning says so. Curvature is not measured here.
function _phylo_zero_variance_verdict(caller::AbstractString, σ²_phy::Real, phy, loglik::Real,
        converged::Bool, gres::Real; reference::Real = 1.0)
    at_zero = converged && _phylo_variance_at_zero(σ²_phy, phy; reference = reference)
    at_zero && @warn string(caller, ": the phylogenetic variance ended at zero (σ²_phy = ",
        round(σ²_phy; sigdigits = 3), "), so this is the model without the phylogenetic ",
        "effect. The estimates are kept and the fit is reported as not converged ",
        "(convergence.status = :boundary).")
    status = at_zero ? :boundary : converged ? :converged : :not_converged
    rel = isfinite(gres) && isfinite(loglik) ? abs(gres) / max(1.0, abs(loglik)) : Inf
    record = FitConvergence(status, converged, rel, rel, false, false, Float64(loglik),
        Float64(loglik), 0.0, false, String[], :ml, true, at_zero ? ["σ²_phy"] : String[])
    return (converged = status === :converged, convergence = record)
end
