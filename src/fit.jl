# Optim.jl-driven L-BFGS minimisation of the Gaussian GLLVM marginal
# negative log-likelihood. Matches the R engine's initial values and
# convergence tolerances; the head-to-head benchmark depends on this.
#
# Speed pass (MixedModels.jl-style):
#   - σ²_eps is profiled out analytically. The optimisation parameter
#     vector drops `log_σ_eps`. All other variance components are
#     reparameterised in σ²_eps units (Λ = σ_eps · L, etc.) so that the
#     profile NLL only depends on the rescaled parameters.
#   - At the optimum, σ̂²_eps = Q̃ / (n·p) where Q̃ is the quadratic form
#     computed with the rescaled (σ_eps = 1) covariance.
#   - ForwardDiff stays the AD backend for now. At the parameter counts
#     used by the benchmark grid (< 70 params), ForwardDiff's chunked
#     dual evaluation is competitive with or faster than ReverseDiff
#     for our hot path, which is dominated by p × n matrix ops with
#     cholesky on a small (K × K) matrix. The reverse-mode advantage
#     only kicks in at much larger param counts than this engine sees.

"""
    GllvmModel(p, K; K_W=0, has_diag=false, K_phy=0, has_phy_unique=false)

Immutable spec describing a Gaussian GLLVM. `p` traits, `K` (= `K_B`)
unit-tier latent factors, plus optional W tier (`K_W`), per-trait
diagonal random effects (`has_diag`), and phylogenetic block
(`K_phy` axes of `Λ_phy` and/or per-trait `σ_phy` when
`has_phy_unique`). The single-tier J1 case is the default
`K_W = 0`, `has_diag = false`, `K_phy = 0`, `has_phy_unique = false`.
"""
struct GllvmModel
    p::Int
    K::Int          # K_B (unit-tier rank); name kept for backward compatibility
    K_W::Int
    has_diag::Bool
    K_phy::Int
    has_phy_unique::Bool
end

GllvmModel(p::Integer, K::Integer) = GllvmModel(Int(p), Int(K), 0, false, 0, false)
GllvmModel(p::Integer, K::Integer, K_W::Integer, has_diag::Bool) =
    GllvmModel(Int(p), Int(K), Int(K_W), has_diag, 0, false)
GllvmModel(p::Integer, K::Integer, K_W::Integer, has_diag::Bool,
           K_phy::Integer, has_phy_unique::Bool) =
    GllvmModel(Int(p), Int(K), Int(K_W), has_diag, Int(K_phy), has_phy_unique)

abstract type AbstractIntegrationInfo end

"""
    GllvmFit

Result of `fit_gaussian_gllvm`. Holds the fitted parameters, the
converged log-likelihood, convergence info, and the raw Optim result.
"""
struct GllvmFit
    model::GllvmModel
    pars::NamedTuple
    logLik::Float64
    n_iter::Int
    converged::Bool
    optim_result
    cputime::Float64
    integration::Union{Nothing,AbstractIntegrationInfo}
    optimizer_info::Union{Nothing,OptimizerRecord}
    convergence::FitConvergence
    coefficient_names::Vector{String}   # names from `gllvm(@formula...)`; empty otherwise (#1189)
    species_names::Vector{String}       # species labels of a long-table formula fit; empty otherwise
end
# Compat tier without the formula names (#1189).
GllvmFit(model, pars, logLik, n_iter, converged, optim_result, cputime, integration,
         optimizer_info, convergence) =
    GllvmFit(model, pars, logLik, n_iter, converged, optim_result, cputime, integration,
             optimizer_info, convergence, String[], String[])
GllvmFit(model, pars, logLik, n_iter, converged, optim_result, cputime,
        integration, optimizer_info) =
    GllvmFit(model, pars, logLik, n_iter, converged, optim_result, cputime,
        integration, optimizer_info, _fit_unavailable_convergence(logLik))
GllvmFit(model,pars,logLik,n_iter,converged,optim_result,cputime)=
    GllvmFit(model,pars,logLik,n_iter,converged,optim_result,cputime,nothing,nothing)
GllvmFit(model,pars,logLik,n_iter,converged,optim_result,cputime,integration)=
    GllvmFit(model,pars,logLik,n_iter,converged,optim_result,cputime,integration,nothing)

function Base.getproperty(f::GllvmFit, name::Symbol)
    name === :convergence && return getfield(f, :convergence)
    if name === :prior_metadata
        pars = getfield(f, :pars)
        return hasproperty(pars, :prior_metadata) ? getproperty(pars, :prior_metadata) : nothing
    end
    name in _GLLVM_CONVERGENCE_PROPERTIES &&
        return getproperty(getfield(f, :convergence), name)
    return getfield(f, name)
end

function Base.propertynames(::GllvmFit, private::Bool = false)
    fields = fieldnames(GllvmFit)
    return (fields..., :prior_metadata, _GLLVM_CONVERGENCE_PROPERTIES...)
end

# Warn once per Julia session per key: refits inside bootstrap and profile
# loops call the fitter many times and must not repeat the message.
const _UNIDENTIFIED_WARNED = Set{Symbol}()

# The check-and-push is under a lock: threaded bootstrap refits (bootstrap_Sigma_r with n_cores > 1) call this
# concurrently, and an unguarded Set both races (double warning) and is not safe to mutate from several tasks.
const _UNIDENTIFIED_LOCK = ReentrantLock()

function _warn_unidentified_once(key::Symbol, msg::AbstractString)
    first = lock(_UNIDENTIFIED_LOCK) do
        key in _UNIDENTIFIED_WARNED && return false
        push!(_UNIDENTIFIED_WARNED, key)
        return true
    end
    first && @warn msg
    return nothing
end

_reset_unidentified_warnings!() = (lock(() -> empty!(_UNIDENTIFIED_WARNED), _UNIDENTIFIED_LOCK); nothing)

# Zero-mean route (`X = nothing`, no phylogenetic or animal block): warn when per-trait
# means are large relative to within-trait SD so users know to use `fit_gllvm(Normal())` or an intercept design.
const _ZERO_MEAN_MEAN_SD_RATIO = 3.0

# Only observed cells count, and a supplied offset is part of the mean, so it is subtracted first.
function _warn_zero_mean_large_trait_means!(y::AbstractMatrix, mask = nothing, offset = nothing)
    p, n = size(y)
    max_ratio = 0.0
    worst = 0
    @inbounds for t in 1:p
        μ = 0.0
        m2 = 0.0
        cnt = 0
        for s in 1:n
            (mask === nothing || mask[t, s]) || continue
            v = offset === nothing ? y[t, s] : y[t, s] - offset[t, s]
            (v isa Real && isfinite(v)) || continue
            cnt += 1
            δ = v - μ
            μ += δ / cnt
            m2 += δ * (v - μ)
        end
        cnt < 2 && continue
        σ = sqrt(m2 / (cnt - 1))
        σ = max(σ, eps(Float64))
        r = abs(μ) / σ
        if r > max_ratio
            max_ratio = r
            worst = t
        end
    end
    max_ratio > _ZERO_MEAN_MEAN_SD_RATIO || return nothing
    _warn_unidentified_once(:zero_mean_large_trait_mean,
        "fit_gaussian_gllvm with X = nothing fits a zero-mean Gaussian GLLVM: per-trait " *
        "intercepts are not estimated, and dof/aic/bic omit those p parameters (unlike " *
        "fit_gllvm(Y; family = Normal(), K), which matches gllvmTMB's 0 + trait latent block). " *
        "Large trait means relative to within-trait SD (largest |mean|/sd ≈ " *
        "$(round(max_ratio, sigdigits = 4)) on trait $worst) can make the optimiser stop at a " *
        "spurious optimum while converged = true; the fitter does not centre Y. For per-trait " *
        "intercepts and comparable model comparison to gllvmTMB, use fit_gllvm(Y; family = " *
        "Normal(), K) or pass an explicit trait-intercept X design. Issued once per Julia session.")
    return nothing
end

# A trait whose observed cells are all equal (all zero, for example) shows nothing about how the traits vary
# together (#1568). If the model can fit the value (it is 0, or the trait has an intercept), the trait pulls a
# residual variance towards zero; if not, the value goes into the loadings and the residual SD. The fit still
# runs, so this is a warning; `consequence` says what the calling fitter does with such a trait. An offset is
# subtracted first, as it is part of the mean.
function _warn_constant_traits!(key::Symbol, y::AbstractMatrix, mask, offset; caller::AbstractString,
                                consequence::AbstractString)
    p, n = size(y)
    constant = Int[]
    for t in 1:p
        first_value = nothing
        cnt = 0
        varies = false
        for s in 1:n
            (mask === nothing || mask[t, s]) || continue
            v = offset === nothing ? y[t, s] : y[t, s] - offset[t, s]
            cnt += 1
            if first_value === nothing
                first_value = v
            elseif v != first_value
                varies = true
                break
            end
        end
        cnt > 1 && !varies && push!(constant, t)
    end
    isempty(constant) && return nothing
    shown = join(first(constant, 5), ", ") * (length(constant) > 5 ? ", ..." : "")
    _warn_unidentified_once(key,
        "$caller: $(length(constant)) trait(s) have the same value in every observed cell (row(s) $shown of Y" *
        (offset === nothing ? "" : ", after the offset is taken off") * "). " *
        consequence * " Check these rows, or leave them out of Y. The fit is not changed by this warning. " *
        "Issued once per Julia session.")
    return nothing
end

# Log-likelihood still to gain at a stopping point `x` of the objective `nll`, as the
# local quadratic model predicts it: g' |H|^-1 g / 2 (the Newton decrement when H is
# positive definite). Unlike a gradient norm it is in log-likelihood units whatever the
# units of the response, of a covariate or of a parameter: every coordinate is first scaled
# by its own curvature, 1 / sqrt|H_ii|, so rescaling a parameter changes nothing.
#
# Two forms, because the dense Hessian costs about as much as the fit itself:
#   - diagonal: sum(g_i^2 / |H_ii|) / 2, from one second derivative per parameter (a few
#     gradients' worth of work). It ignores the correlation between parameters, so along a
#     narrow valley the true gain can be many times larger.
#   - dense: the eigen-decomposition of the scaled Hessian. Directions of negative or zero
#     curvature (a variance at its boundary, an unidentified split) enter with |eigenvalue|,
#     floored relative to the largest one; the gradient along them is what counts, so a
#     flat direction with no slope adds nothing.
# `_gaussian_stop_gain` returns (gain, scale, dense): the diagonal gain when that is at
# most `_GAUSSIAN_STOP_GAIN_FAST` (almost every fit at its optimum, which then pays no
# Hessian) or when there are more than `_GAUSSIAN_STOP_GAIN_DENSE_MAX` parameters; the
# dense gain otherwise. `Inf` when the derivatives are not finite. Both read the slope
# only: a saddle with a zero gradient predicts no gain.
#
# The verdict (`_gaussian_stop_ok`): a dense gain of at most `_GAUSSIAN_STOP_GAIN_TOL`, or
# a diagonal gain of at most `_GAUSSIAN_STOP_GAIN_FAST`, the factor between the two being
# the allowance for the correlation the diagonal form cannot see. One exception: where a
# stop is not continued (the `X_lv` route) and no Hessian is taken, the diagonal gain is held
# to `_GAUSSIAN_STOP_GAIN_TOL` (see `_gaussian_stop_ok`).
#
# That allowance (1e6) is not enough for regression coefficients: a covariate with a large
# offset (a year, a Julian day, a UTM northing) is collinear with the intercepts to about
# (spread / offset)^2, so the diagonal gain of a slope stopped short was up to 2e12 times too
# small and passed with no Hessian taken, and the dense gain met its eigenvalue floor
# (measured on 48 such stops, 23 Dec 2026: all 48 passed on the diagonal, 22 to 23 would
# also have passed the floored dense form). Stops are therefore judged, and continued, in
# coordinates where each block of regression coefficients is expressed on an orthonormal
# basis of its design (`_gaussian_design_triangle`, `_gaussian_judging_coords`): there the
# collinearity is gone, whatever the offset or the scale of a column.
const _GAUSSIAN_STOP_GAIN_TOL = 1e-6
const _GAUSSIAN_STOP_GAIN_FAST = 1e-12
const _GAUSSIAN_STOP_GAIN_DENSE_MAX = 100
const _GAUSSIAN_SCALED_POLISH_RESTARTS = 2

function _gaussian_stop_curvature(nll, x::AbstractVector)
    x0 = Float64.(x)
    e = zeros(length(x0))
    return map(eachindex(x0)) do i
        e[i] = 1.0
        h = try
            ForwardDiff.derivative(t -> ForwardDiff.derivative(u -> nll(x0 .+ u .* e), t), 0.0)
        catch err
            err isa InterruptException && rethrow()
            NaN
        end
        e[i] = 0.0
        h
    end
end

function _gaussian_stop_gain(nll, x::AbstractVector;
                             dense::Bool = length(x) <= _GAUSSIAN_STOP_GAIN_DENSE_MAX)
    g = _fit_objective_gradient(nll, x)
    h = _gaussian_stop_curvature(nll, x)
    (all(isfinite, g) && all(isfinite, h)) || return Inf, ones(length(x)), false
    s = [v > 0 ? inv(sqrt(v)) : 1.0 for v in abs.(h)]
    gain = sum(abs2, s .* g; init = 0.0) / 2
    (dense && gain > _GAUSSIAN_STOP_GAIN_FAST) || return gain, s, false
    H = _fit_objective_hessian(nll, x)
    all(isfinite, H) || return Inf, s, true
    E = eigen(Symmetric(s .* H .* s'))
    c = E.vectors' * (s .* g)
    lam = abs.(E.values)
    lam_floor = sqrt(eps(Float64)) * max(maximum(lam; init = 0.0), floatmin(Float64))
    return sum(abs2.(c) ./ max.(lam, lam_floor); init = 0.0) / 2, s, true
end

# `diagonal_tol` is the limit for the diagonal gain. A caller that cannot continue a stop
# passes `_GAUSSIAN_STOP_GAIN_TOL`: above `_GAUSSIAN_STOP_GAIN_DENSE_MAX` parameters a fit at
# its optimum can sit just above the stricter limit, and nothing would bring it below.
function _gaussian_stop_ok(nll, x::AbstractVector;
                           diagonal_tol::Real = _GAUSSIAN_STOP_GAIN_FAST)
    gain, scale, dense = _gaussian_stop_gain(nll, x)
    return gain <= (dense ? _GAUSSIAN_STOP_GAIN_TOL : diagonal_tol), scale
end

# Upper-triangular `R` with `D = Q R`, `Q` having orthonormal columns, for a design `D`
# (one row per observation, one column per coefficient). `nothing` when there are more
# columns than rows, or when a column is zero, not finite, or within `sqrt(eps)` of a
# combination of the columns before it (an offset of about 1e8 times the spread of a
# covariate): half the digits of the fitted values are then lost to rounding, and the
# log-likelihood itself is no longer known to `_GAUSSIAN_STOP_GAIN_TOL` (measured: about
# 1e-7 off at 1e8, 1e-5 at 1e10, 1e-3 at 1e12).
function _gaussian_design_triangle(D::AbstractMatrix)
    A = Matrix{Float64}(D)
    size(A, 1) >= size(A, 2) || return nothing
    all(isfinite, A) || return nothing
    w = [norm(c) for c in eachcol(A)]
    all(>(0), w) || return nothing
    R = qr(A ./ w').R
    # with unit columns |R_jj| is the sine of the angle between column j and those before it
    minimum(abs, diag(R); init = 1.0) > sqrt(eps(Float64)) || return nothing
    return R .* w'
end

# Judging coordinates `z` of a fit vector `x`: on each listed range, `z = R x`. `blocks`
# holds `(range, R, inv(R))`; with none the two coincide.
_gaussian_judging_coords(x::AbstractVector, blocks) =
    (z = collect(float.(x)); for (r, R, _) in blocks; z[r] = R * x[r]; end; z)
_gaussian_fit_coords(z::AbstractVector, blocks) =
    (x = collect(z); for (r, _, Rinv) in blocks; x[r] = Rinv * z[r]; end; x)

# One extra solve (a continuation of `_gaussian_judge_stop!`, or the closed-form restart of a
# `has_phy_unique` fit): `nothing` when a trial point has a covariance that cannot be factorised.
function _gaussian_continue(solve)
    try
        return solve()
    catch e
        e isa PosDefException || rethrow()
        return nothing
    end
end

# Verdict on the stop `res` of the objective `nll`, and continuation of a stop that does not
# pass (#1632); see the call in `_fit_gaussian_gllvm_exact` for the sequence. `blocks` are
# the coefficient blocks of `_gaussian_judging_coords`, or `nothing` when a design is
# rank-deficient at working precision: such a stop cannot be judged and is not converged.
# With `continue_stop = false` a stop that does not pass is left where it is.
# The continuation must not lose the fit in hand: when a solve reaches a covariance that
# cannot be factorised, the fit before that solve is returned, not converged.
# Returns the accepted result, its minimizer, the verdict and the iterations of all solves.
function _gaussian_judge_stop!(stages, nll, res, blocks, outer_optimizer, controls;
                               g_tol, iterations, continue_stop::Bool = true,
                               require_gradient::Bool = false)
    params_hat = Optim.minimizer(res)
    n_iter_total = Optim.iterations(res)
    (Optim.converged(res) && blocks !== nothing) ||
        return res, params_hat, false, n_iter_total
    nll_z = isempty(blocks) ? nll : (z -> nll(_gaussian_fit_coords(z, blocks)))
    stop_ok, scale = _gaussian_stop_ok(nll_z, _gaussian_judging_coords(params_hat, blocks);
                                       diagonal_tol = continue_stop ? _GAUSSIAN_STOP_GAIN_FAST :
                                                      _GAUSSIAN_STOP_GAIN_TOL)
    # The phylogenetic verdict also requires the fit-coordinate gradient test.
    stop_ok &= !require_gradient || _masked_gaussian_g_met(res, g_tol)
    (stop_ok || !continue_stop) && return res, params_hat, stop_ok, n_iter_total
    polish_opts = Optim.Options(iterations = iterations, g_tol = g_tol,
                                x_abstol = 0.0, f_reltol = 0.0, show_trace = false)
    polish_controls = merge(controls, (x_abstol = 0.0, f_reltol = 0.0,
                                       optim_options = polish_opts))
    polished = false
    for _ in 1:_MASKED_GAUSSIAN_POLISH_RESTARTS
        _masked_gaussian_g_met(res, g_tol) && break
        start = Optim.minimizer(res)
        nxt = _gaussian_continue(() -> Optim.optimize(nll, start, outer_optimizer,
                                                      polish_opts; autodiff = :forward))
        nxt === nothing && break
        better = Optim.minimum(nxt) <= Optim.minimum(res)
        _optimizer_stage!(stages, :gradient_polish, outer_optimizer, :forwarddiff,
                          polish_controls, nxt; accepted = better)
        n_iter_total += Optim.iterations(nxt)
        better || break
        res = nxt
        params_hat = Optim.minimizer(res)
        polished = true
    end
    if polished
        stop_ok, scale = _gaussian_stop_ok(nll_z, _gaussian_judging_coords(params_hat, blocks))
        stop_ok &= !require_gradient || _masked_gaussian_g_met(res, g_tol)
    end
    # In scaled coordinates a gradient of at most sqrt(2 FAST / n) in every parameter puts
    # the diagonal gain at or below `_GAUSSIAN_STOP_GAIN_FAST`.
    scaled_g_tol = min(g_tol, sqrt(2 * _GAUSSIAN_STOP_GAIN_FAST / max(length(params_hat), 1)))
    scaled_opts = Optim.Options(iterations = iterations, g_tol = scaled_g_tol,
                                x_abstol = 0.0, f_reltol = 0.0, show_trace = false)
    scaled_controls = merge(polish_controls, (g_tol = scaled_g_tol,
                                              optim_options = scaled_opts))
    point_opts = Optim.Options(iterations = 0, g_tol = g_tol, x_abstol = 0.0,
                               f_reltol = 0.0, show_trace = false)
    for _ in 1:_GAUSSIAN_SCALED_POLISH_RESTARTS
        stop_ok && break
        unit = scale
        start = _gaussian_judging_coords(params_hat, blocks) ./ unit
        nxt = _gaussian_continue(() -> Optim.optimize(z -> nll_z(unit .* z), start,
                                                      outer_optimizer, scaled_opts;
                                                      autodiff = :forward))
        nxt === nothing && break
        x = _gaussian_fit_coords(unit .* Optim.minimizer(nxt), blocks)
        point = Optim.minimum(nxt) < Optim.minimum(res) ?
            _gaussian_continue(() -> Optim.optimize(nll, x, outer_optimizer, point_opts;
                                                    autodiff = :forward)) : nothing
        better = point !== nothing
        _optimizer_stage!(stages, :scaled_polish, outer_optimizer, :forwarddiff,
                          scaled_controls, nxt; accepted = better)
        n_iter_total += Optim.iterations(nxt)
        better || break
        params_hat, res = x, point
        stop_ok, scale = _gaussian_stop_ok(nll_z, _gaussian_judging_coords(params_hat, blocks))
        stop_ok &= !require_gradient || _masked_gaussian_g_met(res, g_tol)
    end
    return res, params_hat, stop_ok, n_iter_total
end

# Scale of one phylogenetic draw, for the restart start of a `has_phy_unique`
# fit. With u = σ_phy .* φ and φ ~ N(0, Σ_phy) observed once, and no negative
# entry in Σ_phy, the likelihood of u is maximised at σ_phy = u ./ v, where v > 0
# solves v .* (Σ_phy \ v) = 1 (v = sqrt.(diag(Σ_phy)) when Σ_phy is diagonal,
# larger when the rows are positively correlated). With negative entries v still
# gives the best σ_phy among those with the signs of u. Written for w = 1 ./ v the
# equation is w .* (Σ_phy * w) = 1, the minimum of the convex
# w'Σ_phy w / 2 - sum(log, w). Coordinate descent has a closed-form positive root
# in each coordinate, needs no inverse, and converges fast at high positive
# correlation. It is slow when Σ_phy is nearly singular with negative entries; v
# is then approximate, which is enough for a start that is tested before use.
# A row with zero variance gets v = 0.
function _phy_unique_mean_scale(Σ_phy::AbstractMatrix)
    p = size(Σ_phy, 1)
    S = Matrix{Float64}(Σ_phy)
    w = [S[t, t] > 0 ? 1 / sqrt(S[t, t]) : 0.0 for t in 1:p]
    for _ in 1:100, t in 1:p
        S[t, t] > 0 || continue
        c = dot(view(S, :, t), w) - S[t, t] * w[t]
        w[t] = (sqrt(c^2 + 4 * S[t, t]) - c) / (2 * S[t, t])
    end
    return [w[t] > 0 ? 1 / w[t] : 0.0 for t in 1:p]
end

"""
    fit_gaussian_gllvm(y; K, K_W=0, has_diag=false, K_phy=0,
                       has_phy_unique=false, Σ_phy=nothing, X=nothing,
                       X_lv=nothing,
                       σ_eps_init=1.0, λ_init=nothing, λ_W_init=nothing,
                       λ_phy_init=nothing,
                       σ²_B_init=0.1, σ²_W_init=0.1, σ_phy_init=0.1,
                       β_init=nothing, β_fixed=nothing, alpha_lv_init=nothing,
                       x_tol=1e-8, f_tol=0.0,
                       g_tol=1e-6, iterations=500, optimizer=nothing) -> GllvmFit

L-BFGS minimisation of the closed-form Gaussian marginal NLL via
ForwardDiff gradients. Returns a `GllvmFit` with parameter estimates,
convergence diagnostics, and wall-clock fit time.
Choose an outer method with `optimizer = :lbfgs`, `:bfgs`, `Optim.LBFGS()`, or
`Optim.BFGS()`. `nothing` retains the default L-BFGS method. The fitted object
stores the actual outer attempts; inspect them with [`optimizer_info`](@ref).

Stopping is left to the gradient test (`g_tol`) and the step size (`x_tol`);
the relative objective-change test is off by default (`f_tol = 0.0`, Optim's
own default). A relative `f_tol = 1e-10` stopped iterative fits (phylo-unique,
covariates) with gradients near 3e-3 and Wald SEs up to 0.25% off. Closed-form
single-variance fits take no L-BFGS steps and are unaffected.

A stop of the optimizer is not taken on trust (#1632). On the profile route and on the
`X_lv` route a finished stop is judged by the log-likelihood still to gain there,
predicted from the gradient and the curvature (`g' |H|^-1 g / 2`): the fit is `converged`
only if that is at most `1e-6`. A gradient depends on the units of the response and of
the covariates, so `g_tol` alone called short fits converged and fits at their optimum
not converged. The predicted gain is in log-likelihood units, and it is computed with
the regression coefficients (`β`, and each column of `alpha_lv`) expressed on an
orthonormal basis of their design. Neither the scale of a covariate column nor an offset
in it then changes the verdict; an offset (a year, a Julian day, a UTM coordinate) makes
a slope nearly collinear with the intercepts, which hides a slope stopped short from a
gain computed in the fit's own coordinates. To keep the check cheap the curvature of
each parameter on its own is tried first (a few gradient evaluations): a predicted gain
of at most `1e-12` on that basis passes, the margin being the allowance for correlation
between parameters. Otherwise the full Hessian decides, for up to 100 optimised
parameters; above that the cheap value decides alone, and has to be at most `1e-12` on the
profile route and at most `1e-6` on the `X_lv` route, where a stop is not continued. In so
large an `X_lv` fit a stop short along correlated parameters can therefore still pass.
On the profile route a stop with more to gain is continued from where it stopped: first
on the gradient test alone while that is unmet, then in the coordinates of the verdict
scaled by the curvature of each parameter. `iterations` bounds each of these solves, not
their sum: there can be up to eight (the first, five on the gradient test, two scaled),
and `n_iter` counts the iterations of all of them. A fit whose first stop passes takes no
extra solve. On the `X_lv` route a stop with more to gain is reported as not converged
and left where it is: the same continuation was tried there and did not prove safe (it
ended in a line-search error or at an absurd log-likelihood in 5 of 720 trial fits).

Not continued and not converged: a run that ends on the iteration cap; a run that the
optimizer abandons without meeting any of its stopping tests; and a fit whose design
columns cannot be told apart to half of working precision (for example an offset of about
`1e8` times the spread of a covariate, or a duplicated column of `X_lv`), because rounding
then leaves the log-likelihood itself uncertain by more than `1e-6` and the stop cannot be
judged. Centre such a covariate. A column of `X` that is zero, repeats another or is a sum
of others either stops the fit with a `SingularException` at the starting values or, when
rounding hides the exact singularity, gives `converged = false`. More columns in `X` than
observations give `converged = false`.

Not covered by the verdict: the stop of a fit with a finite `loading_ridge` is judged by the
optimizer's own flag (such a fit is still checked for a Heywood case); a fit resting on a saddle or another local optimum, where the gradient is near
zero, predicts no gain and passes; and with `X_lv`, an offset in a latent covariate
acts on the trait means only through the loadings, so its near-collinearity with trait
intercepts in `X` is not removed by the change of coordinates.

Under the hood the optimisation runs on the profile NLL (σ²_eps and
optionally β profiled out analytically, MixedModels.jl-style). The
public API and parameter recovery semantics are unchanged.

J1 behaviour (`K_W = 0`, `has_diag = false`, `X = nothing`,
`K_phy = 0`, `has_phy_unique = false`, `Σ_phy = nothing`) is preserved
unchanged.

Zero-mean contract (`X = nothing`, no phylogenetic or animal block): this route
estimates a **zero-mean** Gaussian GLLVM — per-trait intercepts are not in the likelihood and
[`dof`](@ref) / [`aic`](@ref) / [`bic`](@ref) omit the `p` intercept
parameters that [`fit_gllvm`](@ref) with `family = Normal()` includes
(gllvmTMB's default `value ~ 0 + trait + latent(...)` unless you use
`y ~ 0` or supply fixed effects). Do not compare AIC/BIC to that route or
to gllvmTMB without accounting for the `p`-parameter gap. When any trait's
`|mean|/sd` exceeds $(_ZERO_MEAN_MEAN_SD_RATIO) the fitter warns once per
session (large means can hurt numerics on this path; Y is never centred
automatically). For estimated intercepts use `fit_gllvm(Y; family = Normal(), K)`.
With a phylogenetic or animal block (`K_phy > 0` or `has_phy_unique`) the mean is
zero too, but the species effect is constant across sites, so large trait means
are part of the signal: there is no warning, and one intercept per trait would
absorb that effect. `fit_gllvm` with `Σ_phy` estimates one common intercept instead.

`K` may be at most `p`. At `K = p` the loadings and the residual SD `σ_eps` are not
separately identified: `σ_eps` can be anywhere from 0 to the square root of the smallest
eigenvalue of `Λ Λᵀ + σ_eps² I` with the same log-likelihood (refs #2326). `K = p - 1`
already fits any positive-definite covariance.

Optional extensions:
- J2-A-WD: `K_W::Integer = 0` (W-tier rank), `has_diag::Bool = false`
  (per-trait diagonal RE `σ²_B`, `σ²_W`). The W-tier scores are shared by all
  traits of a unit, so `Λ_W` adds the full `Λ_W Λ_Wᵀ` block to the per-unit
  covariance, as in gllvmTMB. With one unit per column of `y`, only
  `Λ Λᵀ + Λ_W Λ_Wᵀ` is identified, not the split between the two tiers
  (likewise only `σ²_B + σ²_W + σ²_eps`). A `K_W > 0` fit reaches the same
  log-likelihood and `sigma_y_site` as a single-tier fit with `K + K_W` axes;
  how `Λ` and `Λ_W` share that covariance depends on the starting values, so
  tier-scoped summaries (`communality`, `proportions`, `extract_Sigma` at
  `level = :unit` / `:unit_obs`, `getLV`) and Wald SEs of single `Λ` / `Λ_W`
  entries should not be interpreted. `fit_gaussian_gllvm` warns once per Julia
  session when `has_diag = true` or `K_W > 0` (a second unidentified fit in
  the same session is silent). To separate between-unit from
  within-unit variation, use `fit_twolevel_gaussian` on repeated
  observations per unit.
- J3 phylogenetic: `K_phy::Integer = 0` (`Λ_phy` rank),
  `has_phy_unique::Bool = false` (per-trait `σ_phy`), and
  `Σ_phy::AbstractMatrix` (p × p species covariance, required when
  `K_phy > 0` or `has_phy_unique`).

Optional fixed effects:
- `X::AbstractArray{<:Real, 3}` of shape `(p, n_sites, q)`.
  A zero-column design, or fixing every coefficient to zero, gives the same
  zero-mean model as `X=nothing`.
- `β_init::AbstractVector` of length q (defaults to `zeros(q)`).
- `β_fixed` optionally fixes selected coefficients to zero; pass a Bool vector
  of length q, an integer index vector, or a Dict index=>0.

Optional predictor-informed latent-score mean (C1, ordinary Gaussian unit tier):
- `X_lv::AbstractMatrix` of shape `(n_sites, q_lv)` adds
  `z_total[s, :] = X_lv[s, :] * alpha_lv + z_innovation[s, :]` before the
  unit-tier loadings `Λ` enter the linear predictor.
- `alpha_lv_init::AbstractMatrix` of shape `(q_lv, K)` optionally seeds those
  latent-score predictor coefficients. The fitted `pars.alpha_lv` is
  rotation-dependent; `extract_lv_effects(fit)` returns the rotation-stable
  trait-effect matrix `Λ * alpha_lv'`.
- This C1 path is Gaussian-only. It admits Model A phylogenetic trait-covariance
  blocks (`K_phy > 0` and/or `has_phy_unique`) when `Σ_phy` is supplied, and
  rejects W-tier and diagonal random-effect blocks. Fits that combine fixed
  effects `X` with `X_lv` are point-estimate only for now:
  `confint_lv_effects` currently rejects them until a separate interval
  derivation lands.

With `K_phy > 0`, a fit from the default start that ends with the phylogenetic
loadings `Λ_phy` at zero is restarted four times from lower-triangular loadings
(two of them built from the trait means), and a
restart is kept only if its log-likelihood is higher. An explicit `λ_phy_init`,
`has_phy_unique = true`, `X_lv` and `iterations = 0` are not restarted. The
restarts do not search every point: a fit, restarted or not, can be a local
optimum and still report `converged = true`. Compare a few `λ_phy_init` values
when the phylogenetic loadings matter.

The fit's `pars` NamedTuple always contains
`(σ_eps, Λ, β, β_fixed, alpha_lv, Λ_W, σ²_B, σ²_W, Λ_phy, σ_phy, θ_packed, n_sites)` where
`n_sites` is the training site count `n` (number of columns of `Y`),
`β_fixed` is a Bool vector, `β` is expanded to the full coefficient length
with fixed entries set to zero, `alpha_lv` is a `q_lv × K` matrix or `nothing`,
and `Λ_W`, `σ²_B`, `σ²_W`, `Λ_phy`, `σ_phy` are `nothing` when the
corresponding flag is off.

Note on `σ_phy` (#136; see the gllvmTMB parity page): `σ_phy` is a signed
parameter of the row model. It enters the likelihood only as the last column
of the augmented phylogenetic loading `Λ_phy_aug = hcat(Λ_phy, σ_phy)`,
through `B = (Λ_phy_aug * Λ_phy_aug') .* Σ_phy`. When `K_phy = 0`, signs are
identified only within each group of rows that `Σ_phy` links by nonzero
entries: inside a group the relative signs set the sign of each cross-trait
entry `B[t, t′]`, but each group's sign can flip on its own without changing
the likelihood. For a tree-derived `Σ_phy` the root's daughter clades are
always separate groups, because `sigma_phy_dense` drops the root edge, so the
global sign anchor pins only the clade that holds the largest `abs(σ_phy)`;
the global flip `σ_phy → -σ_phy` is the sole symmetry only for a supplied
`Σ_phy` that links all rows. The magnitudes `abs.(σ_phy)`
are the per-row scales. When `K_phy ≥ 1`, `σ_phy` is not identified
separately from `Λ_phy`, because rotating it together with a column of
`Λ_phy` leaves the likelihood unchanged; read the implied `B`, and do not
interpret per-entry intervals for `sigma_phy[t]`. With `X_lv`, the fitter
skips both its sign-pattern search and its sign anchor, so it can stop at a
sign pattern that is not the best one. gllvmTMB's `phylo_unique` term (now
spelled `phylo_indep()` on its own, or `phylo_latent(..., unique = TRUE)`
when paired with a latent term) is a different model term: an independent
phylogenetic field for each trait with its own scale
(`exp(log_sd_phy_diag[t])` in the `phylo_diag` block of gllvmTMB's
`src/gllvmTMB.cpp`, for the paired form). Compare the fitted models
(log-likelihood, implied covariance), not these parameters, and do not expect
them to agree, even in absolute value. The Julia counterparts of those
gllvmTMB terms are `fit_kernel_indep_gllvm` for a standalone `phylo_indep()`
and `fit_phylo_latent_gllvm(...; unique = true)` for the paired form (the
latter a documented extra, not yet a verified twin).
"""
# Least-squares residuals of `y` on `X` via `A \ yf` (pivoted QR for rectangular
# designs, LU for square designs), avoiding normal-equation squaring of condition numbers.
function _gaussian_ols_resid(y::AbstractMatrix, X::AbstractArray{<:Real, 3}, q::Integer)
    p, n = size(y)
    yf = vec(Matrix{Float64}(y))
    A = reshape(Array{Float64, 3}(X), p * n, Int(q))
    β = try
        A \ yf
    catch err
        err isa Union{LinearAlgebra.LAPACKException,
                      LinearAlgebra.SingularException,
                      DimensionMismatch,
                      DomainError} || rethrow()
        return nothing
    end
    return reshape(yf .- A * β, p, n)
end

# Guard the Gaussian profile objective against exact interpolation / rank-deficient
# residuals where σ²_eps_hat → 0 and log(σ²_eps_hat) → -Inf (causing LineSearches
# `AssertionError: isfinite(phi_c) && isfinite(dphi_c)` instead of an ArgumentError).
function _check_gaussian_profile_support(R::AbstractMatrix, y::AbstractMatrix, K::Integer;
                                         has_X::Bool, has_phy::Bool)
    p, n = size(R)
    all(v -> v isa Real && isfinite(v), R) || return nothing
    all(v -> v isa Real && isfinite(v), y) || return nothing
    if all(iszero, R)
        msg = has_X ?
            "fit_gaussian_gllvm: after subtracting X, the residual matrix is identically zero, " *
            "leaving zero residual variance and an unbounded Gaussian profile likelihood." :
            "fit_gaussian_gllvm: response matrix Y is identically zero with no covariates, " *
            "leaving zero residual variance and an unbounded Gaussian profile likelihood."
        throw(ArgumentError(msg))
    end
    has_phy && return nothing
    Rf = R isa Matrix{Float64} ? R : Matrix{Float64}(R)
    yf = y isa Matrix{Float64} ? y : Matrix{Float64}(y)
    sv = svdvals(Rf)
    tol = max(p, n) * eps(Float64) * max(sv[1], norm(yf))
    idx = K < p ? Int(K) + 1 : Int(p)
    if sv[idx] <= tol
        msg = has_X ?
            "fit_gaussian_gllvm: after subtracting X, the residual matrix has rank below " *
            "$(min(Int(K) + 1, p)) (p = $p, n_sites = $n, K = $K), leaving zero residual " *
            "variance and an unbounded Gaussian profile likelihood." :
            "fit_gaussian_gllvm: response matrix Y has rank below $(min(Int(K) + 1, p)) " *
            "(p = $p, n_sites = $n, K = $K), leaving zero residual variance and an " *
            "unbounded Gaussian profile likelihood."
        throw(ArgumentError(msg))
    end
    return nothing
end

function _fit_gaussian_gllvm_exact(y::AbstractMatrix;
                            K::Integer,
                            K_W::Integer = 0,
                            has_diag::Bool = false,
                            K_phy::Integer = 0,
                            has_phy_unique::Bool = false,
                            Σ_phy::Union{Nothing, AbstractMatrix} = nothing,
                            X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                            X_lv::Union{Nothing, AbstractMatrix} = nothing,
                            σ_eps_init = 1.0,
                            λ_init = nothing,
                            λ_W_init = nothing,
                            λ_phy_init = nothing,
                            σ²_B_init = 0.1,
                            σ²_W_init = 0.1,
                            σ_phy_init = 0.1,
                            β_init = nothing,
                            β_fixed = nothing,
                            alpha_lv_init = nothing,
                            loading_ridge::Real = Inf,
                            x_tol = 1e-8,
                            f_tol = 0.0,
                            g_tol = 1e-6,
                            iterations = 500,
                            optimizer = nothing,
                            _sufficient_stat::Bool = false,
                            _flag_limits::Bool = true)
    p, n = size(y)
    τ_ridge = Float64(loading_ridge)
    (isfinite(τ_ridge) && τ_ridge > 0) || isinf(τ_ridge) ||
        throw(ArgumentError("loading_ridge must be positive finite or Inf"))
    default_optimizer = Optim.LBFGS()
    outer_optimizer = _optimizer_method(optimizer, default_optimizer; route = "fit_gaussian_gllvm")
    stages = OptimizerStage[]
    controls = (x_abstol = x_tol, f_reltol = f_tol, g_tol = g_tol,
                iterations = iterations, show_trace = false)
    1 <= K <= p || throw(ArgumentError("K must lie in 1:p (got K = $K, p = $p)"))
    @assert K_W ≥ 0
    @assert K_phy ≥ 0
    n ≥ p || throw(ArgumentError(
        "fit_gaussian_gllvm needs n_sites ≥ p (got n_sites = $n, p = $p). This " *
        "closed-form Gaussian fitter is used by family = Normal() and by " *
        "family = Lognormal(), which fits a Gaussian GLLVM to log(Y). The " *
        "Laplace-fitted families (Poisson, Binomial, NegativeBinomial and the " *
        "rest) accept n_sites < p."))

    if (K_phy > 0 || has_phy_unique) && Σ_phy === nothing
        throw(ArgumentError(
            "Σ_phy is required when K_phy > 0 or has_phy_unique = true"))
    end
    if Σ_phy !== nothing
        size(Σ_phy, 1) == p && size(Σ_phy, 2) == p ||
            throw(ArgumentError(
                "Σ_phy must be p × p; got $(size(Σ_phy)) for p = $p"))
    end

    # Each column of `y` is one unit observed once, so the unit and within-unit
    # tiers are not separately identified (#702, #792). Warn at the point of use.
    has_diag && _warn_unidentified_once(:has_diag,
        "has_diag = true with one observation per unit (each column of Y is one " *
        "unit observed once): the unit-level variances σ²_B and the within-unit " *
        "variances σ²_W enter the likelihood only through σ²_B + σ²_W + σ²_eps, so " *
        "they are not identified. The fit can look converged while its Hessian is " *
        "not positive definite; do not interpret the σ²_B / σ²_W split or their " *
        "standard errors. The total Σ_y and the log-likelihood are unaffected. For " *
        "a between-unit / within-unit decomposition use fit_twolevel_gaussian on " *
        "repeated observations per unit (refs #792). Issued once per Julia session.")
    K_W > 0 && _warn_unidentified_once(:K_W,
        "K_W > 0: the W-tier loadings carry the full cross-trait covariance, so the " *
        "unit (B) and within-unit (W) tiers are not separately identified and the " *
        "split depends on the starting values. Do not interpret tier-scoped " *
        "communality or proportions, extract_Sigma at :unit / :unit_obs, getLV, the " *
        "kernel-separability verdict, or Wald SEs of single Λ / Λ_W entries. The " *
        "total Σ_y and the log-likelihood are unaffected. See the W-tier note in " *
        "?fit_gaussian_gllvm (refs #702). Issued once per Julia session.")

    # Validate X dims if present, then drop fixed-zero columns for the optimiser.
    q_full = 0
    q = 0
    β_fixed_mask = Bool[]
    X_fit = X
    if X !== nothing
        size(X, 1) == p ||
            throw(ArgumentError("X first dim ($(size(X,1))) must equal p ($p)"))
        size(X, 2) == n ||
            throw(ArgumentError("X second dim ($(size(X,2))) must equal n_sites ($n)"))
        q_full = size(X, 3)
        β_fixed_mask = _fixed_zero_mask(β_fixed, q_full, "β_fixed")
        X_fit, _ = _slice_fixed_X(X, β_fixed_mask)
        q = size(X_fit, 3)
        β_init = _fixed_init_free(β_init, β_fixed_mask, "β_init")
    else
        if !(β_fixed === nothing || (β_fixed isa AbstractVector && isempty(β_fixed)))
            throw(ArgumentError("β_fixed requires X"))
        end
    end

    q_lv = 0
    X_lv_fit = X_lv
    if X_lv !== nothing
        K_W == 0 || throw(ArgumentError(
            "X_lv predictor-informed latent scores do not yet support K_W > 0"))
        !has_diag || throw(ArgumentError(
            "X_lv predictor-informed latent scores do not yet support has_diag = true"))
        # Model A: a phylo trait-covariance block (K_phy > 0 and/or has_phy_unique)
        # composes with the X_lv score mean on orthogonal axes — admitted for the
        # Gaussian path. It requires the species covariance Σ_phy.
        (!((K_phy > 0) || has_phy_unique) || Σ_phy !== nothing) || throw(ArgumentError(
            "X_lv with a phylo block (K_phy > 0 or has_phy_unique) requires Σ_phy"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n_sites ($n)"))
        q_lv = size(X_lv, 2)
        q_lv > 0 || throw(ArgumentError("X_lv must have at least one predictor column"))
        _check_finite_covariates(X_lv, "fit_gaussian_gllvm"; unit = :site, name = "X_lv")
        X_lv_fit = Matrix{Float64}(X_lv)
        if alpha_lv_init !== nothing
            size(alpha_lv_init, 1) == q_lv ||
                throw(ArgumentError(
                    "alpha_lv_init first dim ($(size(alpha_lv_init, 1))) must equal size(X_lv, 2) ($q_lv)"))
            size(alpha_lv_init, 2) == K ||
                throw(ArgumentError(
                    "alpha_lv_init second dim ($(size(alpha_lv_init, 2))) must equal K ($K)"))
        end
    elseif alpha_lv_init !== nothing
        throw(ArgumentError("alpha_lv_init requires X_lv"))
    end

    has_phy_block = (K_phy > 0) || has_phy_unique

    # A finite loading_ridge is gllvmTMB's joint (log σ_eps, Λ) MAP on J1 only.
    # Falling through to the profiled-σ path is not that MAP, so refuse it.
    j1_route = X_lv_fit === nothing && !has_phy_block && K_W == 0 && !has_diag && q == 0
    if isfinite(τ_ridge) && !j1_route
        throw(ArgumentError(
            "finite loading_ridge is only supported on the closed-form Gaussian J1 route " *
            "(no X, no X_lv, no phylogenetic block, K_W = 0, has_diag = false). " *
            "A profiled-σ penalty is not gllvmTMB's MAP."))
    end

    # Build spec for profile NLL
    spec = (q = q, p = Int(p), K_B = Int(K), K_W = Int(K_W),
            has_diag = has_diag, K_phy = Int(K_phy),
            has_phy_unique = has_phy_unique)

    rr_B = rr_theta_len(p, K)
    rr_W = K_W > 0 ? rr_theta_len(p, K_W) : 0
    rr_phy = K_phy > 0 ? rr_theta_len(p, K_phy) : 0

    # ----- Warm-start via PPCA closed-form ML for Λ_B and σ_eps.
    # When the caller did not provide λ_init / σ_eps_init explicitly,
    # use the Tipping & Bishop (1999) closed-form solution as the
    # starting point. This is a multiplicative speedup on top of σ²_eps
    # profile-out: PPCA gives a near-optimal Λ_B for the dominant rank-K
    # piece, so LBFGS converges in a handful of iterations (often 1–5
    # for J1, ~10–20 for J2/J3) instead of 20–50 from the generic init.
    #
    # The PPCA closed form assumes y has zero mean. For the X case we
    # first do an OLS regression to get an initial β̂, then run PPCA on
    # the residuals. The OLS step costs one (q × q) solve and is
    # numerically trivial.
    σ_e₀ = float(σ_eps_init)

    # Default warm-start: only fires when the caller hasn't supplied
    # explicit initial values for Λ_B or σ_eps. This preserves the
    # explicit-init API (tests / experts) while giving the typical
    # caller the PPCA speed-up automatically.
    use_ppca_init = isnothing(λ_init) && (σ_eps_init == 1.0) && K < p
    if use_ppca_init
        # Build "residuals" y_resid for the PPCA: subtract X β̂_OLS if X
        # is provided, else use y directly.
        if X_fit !== nothing && q > 0 && isnothing(β_init)
            # OLS: stack the columns. r_s = y_s - X_s β; minimise sum_s ||r_s||² over β.
            # Build M (q × q) and v (q vec): M = Σ_s X_s' X_s, v = Σ_s X_s' y_s
            M_ols = zeros(Float64, q, q)
            v_ols = zeros(Float64, q)
            for s in 1:n
                Xs = @view X_fit[:, s, :]
                M_ols .+= Xs' * Xs
                v_ols .+= Xs' * @view(y[:, s])
            end
            β_ols = M_ols \ v_ols
            y_resid = similar(y, Float64)
            @inbounds for s in 1:n, t in 1:p
                μ = 0.0
                for k in 1:q
                    μ += X_fit[t, s, k] * β_ols[k]
                end
                y_resid[t, s] = y[t, s] - μ
            end
            if isnothing(X_lv_fit) && !isfinite(τ_ridge)
                _check_gaussian_profile_support(y_resid, y, K; has_X = true, has_phy = has_phy_block)
            end
            Λ_ppca, σ_ppca = ppca_init(y_resid, K)
            σ_e₀ = σ_ppca
            λ_init = Λ_ppca
            if isnothing(β_init)
                β_init = β_ols
            end
        elseif q == 0
            # X === nothing, or X has zero free columns after masking (an
            # all-zero-column X, or every β entry fixed): there is no OLS
            # β̂ to subtract, so PPCA on y directly is the same closed-form
            # warm start as the X === nothing path. Gated on q == 0 rather
            # than X === nothing so a degenerate-but-non-nothing X_fit (a
            # p × n × 0 array from an empty or fully-fixed design) takes
            # the identical warm start as omitting X, instead of silently
            # falling through with no PPCA init at all (default init +
            # σ_eps_init = 1.0), which was the root cause of a ~1e-7
            # divergence in σ_eps / Λ / predict between the two routes
            # despite matching logLik (2026-08-31, S4a).
            if isnothing(X_lv_fit) && !isfinite(τ_ridge)
                _check_gaussian_profile_support(y, y, K; has_X = false, has_phy = has_phy_block)
            end
            Λ_ppca, σ_ppca = ppca_init(y, K)
            σ_e₀ = σ_ppca
            λ_init = Λ_ppca
        end
    elseif isnothing(X_lv_fit) && !isfinite(τ_ridge)
        # Non-PPCA path (e.g. K == p, such as p = n = K = 1 with explicit X):
        # still reject zero/rank-deficient residuals before LBFGS hits log(0).
        if isnothing(λ_init) && (σ_eps_init == 1.0) && (q == 0 || isnothing(β_init))
            R_check = q == 0 ? y : _gaussian_ols_resid(y, X_fit, q)
            R_check === nothing ||
                _check_gaussian_profile_support(R_check, y, K; has_X = (q > 0), has_phy = has_phy_block)
        elseif q == 0 && all(iszero, y)
            _check_gaussian_profile_support(y, y, K; has_X = false, has_phy = has_phy_block)
        elseif q > 0 && p * n <= q
            R_check = _gaussian_ols_resid(y, X_fit, q)
            R_check === nothing ||
                _check_gaussian_profile_support(R_check, y, K; has_X = true, has_phy = has_phy_block)
        end
    end

    # β initial values: only included when β is NOT profiled out (phy path
    # or X-less case). For the non-phy + X case we profile β out via GLS
    # only when the per-evaluation cost is worth it; for q ≤ p we instead
    # keep β in the param vector (cheaper per gradient call at our sizes).
    # The decision: profile β when q ≤ small_threshold. Currently we keep
    # β in the param vector (profile_beta = false) because empirical
    # timing shows it dominates when q is small.
    profile_beta = false  # MixedModels-style β profile-out (off by default)

    do_profile_beta = profile_beta && !has_phy_block && q > 0
    β_in_params = !do_profile_beta && q > 0

    β₀ = if q > 0
        if isnothing(β_init)
            zeros(Float64, q)
        else
            length(β_init) == q ||
                throw(ArgumentError("β_init length ($(length(β_init))) must equal q ($q)"))
            collect(Float64, β_init)
        end
    else
        Float64[]
    end

    # L_B init: if λ_init is on the raw scale, divide by σ_eps_init.
    θ_B₀ = if isnothing(λ_init)
        init_theta_rr(p, K)
    else
        pack_lambda(λ_init ./ σ_e₀)
    end

    θ_W₀ = if K_W > 0
        if isnothing(λ_W_init)
            init_theta_rr(p, K_W)
        else
            pack_lambda(λ_W_init ./ σ_e₀)
        end
    else
        Float64[]
    end

    # C1 predictor-informed latent-score path. We use an explicit Gaussian
    # likelihood instead of the profiled-σ_eps objective because the mean term
    # Λ * alpha_lv' * X_lv depends jointly on Λ and alpha_lv. A separate profile
    # derivation can move this branch onto the fast path later.
    if X_lv_fit !== nothing
        alpha₀ = if alpha_lv_init === nothing
            zeros(Float64, q_lv, K)
        else
            Matrix{Float64}(alpha_lv_init)
        end
        # Model A phylo block init (same packed order as gaussian_lv_nll_packed:
        # σ_phy then θ_rr_phy, appended after Λ_B).
        σ_phy₀ = has_phy_unique ? fill(Float64(σ_phy_init), p) : Float64[]
        θ_phy₀ = K_phy > 0 ? init_theta_rr(p, K_phy) : Float64[]
        params₀ = vcat(β₀, vec(alpha₀), [log(σ_e₀)], θ_B₀, σ_phy₀, θ_phy₀)
        # The explicit (non-profiled) objective carries a free log σ_eps (required
        # because the mean Λ·alpha_lv'·X_lv couples Λ and alpha_lv). With a phylo
        # block the J3 marginal Cholesky can fail when the line search drives
        # σ_eps → 0; return a large finite value there so LBFGS backtracks instead
        # of crashing. AD-safe: a zero-derivative Dual at the rejected point.
        nll = function (params)
            return try
                gaussian_lv_nll_packed(params, y, Int(p), Int(K);
                                       X = X_fit, q = q,
                                       X_lv = X_lv_fit, q_lv = q_lv,
                                       K_phy = Int(K_phy),
                                       has_phy_unique = has_phy_unique,
                                       Σ_phy = Σ_phy)
            catch err
                err isa PosDefException || rethrow(err)
                # _NLL_SENTINEL, not an ad-hoc 1e10: the ad-hoc value sat BELOW
                # the 1e11 screen threshold, so a fit stranded on this penalty
                # plateau would have reported converged=true (the sentinel-escape
                # class, 2026-08-26). Aligned 2026-08-28.
                convert(eltype(params), _NLL_SENTINEL)
            end
        end

        opts = Optim.Options(
            x_abstol = x_tol,
            f_reltol = f_tol,
            g_tol    = g_tol,
            iterations = iterations,
            show_trace = false,
        )
        controls = merge(controls, (optim_options = opts,))

        t0 = time()
        res = Optim.optimize(nll, params₀, outer_optimizer, opts; autodiff = :forward)
        _optimizer_stage!(stages, :primary, outer_optimizer, :forwarddiff, controls, res)
        # The same verdict as on the profile route below (#1632). Judging coordinates: β on
        # an orthonormal basis of the stacked design, each column of alpha_lv on one of
        # X_lv. A stop that does not pass is not continued here. Tried on 360 fits per Julia
        # version (23 Dec 2026): with the response multiplied by 1e-4 and X_lv by 1e4 the
        # continuation solves of this explicit-σ objective ended in a line-search error in
        # 3 fits (1.13.5) and at a log-likelihood of 1e117 and 1e164 in 2 (1.10.12).
        R_X = q > 0 ? _gaussian_design_triangle(reshape(X_fit, p * n, q)) : nothing
        R_lv = _gaussian_design_triangle(X_lv_fit)
        blocks = if (q > 0 && R_X === nothing) || R_lv === nothing
            nothing
        else
            b = Any[((q + (k - 1) * q_lv + 1):(q + k * q_lv), R_lv, inv(R_lv)) for k in 1:K]
            q > 0 && pushfirst!(b, (1:q, R_X, inv(R_X)))
            b
        end
        res, params_hat, stop_ok, n_iter_lv =
            _gaussian_judge_stop!(stages, nll, res, blocks, outer_optimizer, controls;
                                  g_tol = g_tol, iterations = iterations,
                                  continue_stop = false)
        t1 = time()

        cursor = 0
        β_hat_free = if q > 0
            b = collect(params_hat[(cursor + 1):(cursor + q)])
            cursor += q
            b
        else
            Float64[]
        end
        alpha_hat = reshape(collect(params_hat[(cursor + 1):(cursor + q_lv * K)]),
                            q_lv, K)
        cursor += q_lv * K
        σ_eps_hat = exp(params_hat[cursor + 1])
        cursor += 1
        Λ_hat = unpack_lambda(@view(params_hat[(cursor + 1):(cursor + rr_B)]), p, K)
        cursor += rr_B
        # Model A phylo block (same packed order as gaussian_lv_nll_packed).
        σ_phy_hat = if has_phy_unique
            v = collect(params_hat[(cursor + 1):(cursor + p)]); cursor += p; v
        else
            nothing
        end
        Λ_phy_hat = if K_phy > 0
            rr_phy = rr_theta_len(p, K_phy)
            lp = unpack_lambda(@view(params_hat[(cursor + 1):(cursor + rr_phy)]), p, K_phy)
            cursor += rr_phy
            lp
        else
            nothing
        end
        β_full = X !== nothing ? _expand_fixed_zero(β_hat_free, β_fixed_mask) : β_hat_free

        # Keep the explicit packed vector for reproducibility. Interval engines
        # reject alpha_lv fits until the matching observed-information layout is
        # admitted.
        θ_packed_lv = collect(Float64, params_hat)

        model_lv = GllvmModel(Int(p), Int(K), 0, false, Int(K_phy), has_phy_unique)
        pars_lv = (σ_eps = σ_eps_hat,
                   Λ = Λ_hat,
                   β = β_full,
                   β_fixed = collect(Bool, β_fixed_mask),
                   alpha_lv = alpha_hat,
                   Λ_W = nothing,
                   σ²_B = nothing,
                   σ²_W = nothing,
                   Λ_phy = Λ_phy_hat,
                   σ_phy = σ_phy_hat,
                   Σ_phy = Σ_phy,
                   θ_packed = θ_packed_lv,
                   n_sites = n)
        # screened verdict (2026-08-28): a run stranded on the PosDef
        # sentinel plateau must not report converged=true.
        loglik_lv, stop_ok, _ = _fit_verdict(Optim.minimum(res), stop_ok, n_iter_lv)
        # then the limits of the model (`_gaussian_limit_verdict`)
        conv_lv, convergence_lv = _gaussian_limit_verdict(model_lv, pars_lv, loglik_lv, res,
            stop_ok, Σ_phy, y, X, g_tol; nll_lv = nll, flag_limits = _flag_limits)

        return GllvmFit(
            model_lv,
            pars_lv,
            loglik_lv,
            n_iter_lv,
            conv_lv,
            res,
            t1 - t0,
            nothing,
            _optimizer_record(optimizer, stages; controls = controls, derivative = :forwarddiff,
                              actual = outer_optimizer),
            convergence_lv,
        )
    end

    # J1 loading ridge: match gllvmTMB's joint (log σ_eps, Λ) optimisation with
    # the R-level ridge on Λ. Profiling σ_eps out changes the penalised MAP.
    if isfinite(τ_ridge) && j1_route
        θ_rr₀ = isnothing(λ_init) ? init_theta_rr(p, K) : pack_lambda(λ_init)
        params₀ = vcat(log(σ_e₀), θ_rr₀)
        nll = function (params)
            base = gaussian_nll_packed(params, y, p, K)
            Λ = unpack_lambda(@view(params[2:end]), p, K)
            return base + 0.5 * sum(abs2, Λ) / τ_ridge^2
        end
        opts = Optim.Options(
            x_abstol = x_tol, f_reltol = f_tol, g_tol = g_tol,
            iterations = iterations, show_trace = false)
        controls = merge(controls, (optim_options = opts,))
        t0 = time()
        res = Optim.optimize(nll, params₀, outer_optimizer, opts; autodiff = :forward)
        _optimizer_stage!(stages, :primary, outer_optimizer, :forwarddiff, controls, res)
        t1 = time()
        params_hat = Optim.minimizer(res)
        σ_eps_hat = exp(params_hat[1])
        Λ_hat = unpack_lambda(@view(params_hat[2:end]), p, K)
        logLik = gaussian_marginal_loglik(y, Λ_hat, σ_eps_hat)
        θ_packed = collect(Float64, params_hat)
        _, converged, n_iter = _fit_verdict(res)
        fit_ridge = GllvmFit(
            GllvmModel(Int(p), Int(K), 0, false, 0, false),
            (σ_eps = σ_eps_hat, Λ = Λ_hat, β = Float64[], β_fixed = Bool[],
             alpha_lv = nothing, Λ_W = nothing, σ²_B = nothing, σ²_W = nothing,
             Λ_phy = nothing, σ_phy = nothing, θ_packed = θ_packed, n_sites = n,
             loading_ridge = τ_ridge),
            logLik, n_iter, converged, res, t1 - t0, nothing,
            _optimizer_record(optimizer, stages; controls = controls,
                derivative = :forwarddiff, actual = outer_optimizer),
        )
        return _flag_limits ? _gaussian_heywood_screen(fit_ridge;
            log_prior = -0.5 * sum(abs2, Λ_hat) / τ_ridge^2) : fit_ridge
    end

    # τ_B, τ_W on log-SD scale: log_τ = 0.5 * log(σ²_init / σ²_eps_init)
    log_τ_B₀ = has_diag ? fill(0.5 * log(σ²_B_init / σ_e₀^2), p) : Float64[]
    log_τ_W₀ = has_diag ? fill(0.5 * log(σ²_W_init / σ_e₀^2), p) : Float64[]

    # ρ_phy on identity (signed) scale: ρ_phy = σ_phy / σ_eps. Signed because
    # σ_phy now uses an identity link — see src/likelihood.jl, src/profile.jl.
    ρ_phy₀ = has_phy_unique ? fill(σ_phy_init / σ_e₀, p) : Float64[]

    θ_phy₀ = if K_phy > 0
        if isnothing(λ_phy_init)
            init_theta_rr(p, K_phy)
        else
            pack_lambda(λ_phy_init ./ σ_e₀)
        end
    else
        Float64[]
    end

    # Assemble profile params0 in the canonical order:
    # [β (if not profiled), log_τ_B, log_τ_W, θ_B, θ_W, ρ_phy, θ_phy]
    params₀ = if β_in_params
        vcat(β₀, log_τ_B₀, log_τ_W₀, θ_B₀, θ_W₀, ρ_phy₀, θ_phy₀)
    else
        vcat(log_τ_B₀, log_τ_W₀, θ_B₀, θ_W₀, ρ_phy₀, θ_phy₀)
    end

    suff_ss = (_sufficient_stat && !has_phy_block && !do_profile_beta) ? _gaussian_suff(y, X_fit, q) : nothing
    nll = params -> gaussian_profile_nll(params, y;
                                          spec = spec, X = X_fit,
                                          Σ_phy = Σ_phy,
                                          profile_beta = do_profile_beta,
                                          suff = suff_ss,
                                          loading_ridge = τ_ridge)

    opts = Optim.Options(
        x_abstol = x_tol,
        f_reltol = f_tol,
        g_tol    = g_tol,
        iterations = iterations,
        show_trace = false,
    )
    controls = merge(controls, (optim_options = opts,))

    t0 = time()
    res = Optim.optimize(nll, params₀, outer_optimizer, opts; autodiff = :forward)
    _optimizer_stage!(stages, :primary, outer_optimizer, :forwarddiff, controls, res)
    t1 = time()

    params_hat = Optim.minimizer(res)

    # Signed-σ_phy: escape sign-pattern basins via greedy single-flip restarts.
    # The identity-link σ_phy lets the optimisation reach any signed value, but
    # LBFGS is a *smooth* optimiser — to move from one sign pattern to another
    # it would have to pass through a saddle where some |σ_phy[t]| ≈ 0, and
    # in practice it gets trapped in the basin of its initial sign pattern.
    # We restore the discrete moves: at each converged point, evaluate the
    # NLL after flipping the sign of each individual σ_phy[t]; if any flip
    # strictly improves, restart LBFGS from the best single flip. Iterate
    # until no single flip helps. Bounded by O(p) outer iterations (each
    # iteration commits one sign change); in practice 0–2 restarts suffice.
    # Without this loop, LBFGS can stall at sign-pattern-local optima that
    # are *not* the global MLE — exactly the seed-17 / signed-MLE pathology
    # the identity link was introduced to fix.
    if has_phy_unique
        q_in_params = β_in_params ? q : 0
        diag_count = has_diag ? 2 * p : 0
        offset_pre_ρ = q_in_params + diag_count + rr_B + rr_W
        ρ_range = (offset_pre_ρ + 1):(offset_pre_ρ + p)
        # If the primary run collapsed ρ_phy to ~0, negating 0 in the sign-flip
        # loop below cannot escape the saddle. Try one restart with signed ρ_phy
        # seeded from the trait means and dampened Λ_B, keeping it only if it
        # strictly lowers the NLL.
        if maximum(abs, params_hat[ρ_range]) < 1e-3
            params_esc = copy(params₀)
            if rr_B > 0
                b_start = q_in_params + diag_count + 1
                params_esc[b_start:(b_start + rr_B - 1)] .*= 0.1
            end
            y_means = vec(mean(y, dims = 2))
            denom = max(σ_e₀, 1e-3)
            for t in 1:p
                sgn = y_means[t] < 0 ? -1.0 : 1.0
                params_esc[ρ_range[t]] = sgn * max(abs(y_means[t]) / denom, 0.5)
            end
            res_esc = Optim.optimize(nll, params_esc, outer_optimizer, opts;
                                     autodiff = :forward)
            accepted_esc = Optim.minimum(res_esc) < Optim.minimum(res) - 1e-8
            _optimizer_stage!(stages, :phy_saddle_escape, outer_optimizer, :forwarddiff,
                              controls, res_esc; accepted = accepted_esc)
            if accepted_esc
                res = res_esc
                params_hat = Optim.minimizer(res)
            end
        end
        # The restart above needs every ρ_phy at ~0 and starts from the raw trait
        # means. It passes by a partial collapse (the PPCA start on the uncentred
        # y - Xβ₀ puts the trait means into Λ_B, and ρ_phy ends small but not
        # zero), and a sign pattern that the single flips below cannot reach.
        # So after the flips build one more start in closed form, once: take
        # the trait means of y - Xβ₀ out, fit Λ_B and σ_eps to what is left
        # (PPCA), and give the means to ρ_phy, scaled for one draw with
        # covariance Σ_phy. Restart from it only when its NLL is already below
        # the optimum in hand. A fit that needs no restart pays one NLL
        # evaluation and is returned unchanged; an accepted restart is followed
        # by the flips again.
        # The last stage is the mode search (src/phy_unique_modes.jl). With the
        # site covariance held at the fit, the best ρ_phy and β are searched for
        # in closed-form sign patterns by exact coordinate moves, on p × p
        # matrices. A point found below the optimum in hand starts one more run,
        # which is kept only when it ends lower, and the flips and the search
        # are then repeated, at most 5 times. When the search finds nothing at
        # the fitted site covariance it is run once more with the loadings taken
        # from the within-site scatter alone, which the fitted mode does not
        # bend. A fit for which the search finds nothing is returned unchanged.
        phy_patterns = _phy_unique_sign_patterns(Σ_phy)
        closed_form_tried = false
        within_tried = false
        mode_restarts = 0
        # The search is optional and must not lose the fit in hand. When a covariance
        # cannot be factorised from there on (data with almost no noise, a Σ_phy that
        # is not positive definite after rounding), the fit in hand is returned.
        searching = false
        try
            while true
                max_flip_iters = p + 2  # safety cap
                for _ in 1:max_flip_iters
                    nll_current = nll(params_hat)
                    best_drop = 0.0
                    best_idx  = 0
                    for t in 1:p
                        trial = copy(params_hat)
                        trial[ρ_range[t]] = -trial[ρ_range[t]]
                        drop = nll_current - nll(trial)
                        if drop > best_drop + 1e-8
                            best_drop = drop
                            best_idx  = t
                        end
                    end
                    best_idx == 0 && break
                    # Restart LBFGS from the best single-flipped point.
                    params_seed = copy(params_hat)
                    params_seed[ρ_range[best_idx]] = -params_seed[ρ_range[best_idx]]
                    res_flip = Optim.optimize(nll, params_seed, outer_optimizer, opts;
                                               autodiff = :forward)
                    accepted_flip = Optim.minimum(res_flip) < Optim.minimum(res) - 1e-8
                    _optimizer_stage!(stages, :sign_flip, outer_optimizer, :forwarddiff, controls,
                                      res_flip; accepted = accepted_flip)
                    if accepted_flip
                        res = res_flip
                        params_hat = Optim.minimizer(res)
                    else
                        break
                    end
                end
                if !closed_form_tried
                    closed_form_tried = true
                    searching = true
                    # Means of y - Xβ₀, not of y, so that this start does not move with
                    # a constant added to y when X carries an intercept.
                    resid = Matrix{Float64}(y)
                    if q > 0
                        @inbounds for k in 1:q, s in 1:n, t in 1:p
                            resid[t, s] -= X_fit[t, s, k] * β₀[k]
                        end
                    end
                    resid_means = vec(mean(resid, dims = 2))
                    params_cf = copy(params₀)
                    σ_cf = max(σ_e₀, 1e-3)
                    if rr_B > 0
                        b_range = (q_in_params + diag_count + 1):(q_in_params + diag_count + rr_B)
                        if K < p
                            Λ_cf, σ_ppca_cf = ppca_init(resid .- resid_means, K)
                            σ_cf = max(σ_ppca_cf, 1e-3)
                            params_cf[b_range] .= pack_lambda(Λ_cf ./ σ_cf)
                        else
                            params_cf[b_range] .*= 0.1
                        end
                    end
                    v_cf = phy_patterns[1][2]
                    for t in 1:p
                        params_cf[ρ_range[t]] = v_cf[t] > 0 ? resid_means[t] / (σ_cf * v_cf[t]) : 0.0
                    end
                    if nll(params_cf) < Optim.minimum(res) - 1e-8
                        res_cf = Optim.optimize(nll, params_cf, outer_optimizer, opts;
                                                autodiff = :forward)
                        accepted_cf = Optim.minimum(res_cf) < Optim.minimum(res) - 1e-8
                        _optimizer_stage!(stages, :phy_saddle_escape, outer_optimizer, :forwarddiff,
                                          controls, res_cf; accepted = accepted_cf)
                        if accepted_cf
                            res = res_cf
                            params_hat = Optim.minimizer(res)
                            continue
                        end
                    end
                end
                mode_restarts < 5 || break
                params_ms = _phy_unique_mode_candidate(params_hat, y, X_fit, spec, Σ_phy,
                                                       1:q_in_params, ρ_range, phy_patterns)
                if (params_ms === nothing || !(nll(params_ms) < Optim.minimum(res) - 1e-8)) &&
                   !within_tried && rr_B > 0 && K < p
                    within_tried = true
                    params_w = _phy_unique_within_params(
                        params_hat, y, X_fit, K, 1:q_in_params,
                        (q_in_params + diag_count + 1):(q_in_params + diag_count + rr_B))
                    params_ms = _phy_unique_mode_candidate(params_w, y, X_fit, spec, Σ_phy,
                                                           1:q_in_params, ρ_range, phy_patterns)
                end
                (params_ms !== nothing && nll(params_ms) < Optim.minimum(res) - 1e-8) || break
                res_ms = Optim.optimize(nll, params_ms, outer_optimizer, opts;
                                        autodiff = :forward)
                # The optimiser works with dual numbers. Keep a point only when the plain
                # likelihood can be computed there too.
                accepted_ms = Optim.minimum(res_ms) < Optim.minimum(res) - 1e-8 &&
                              isfinite(nll(Optim.minimizer(res_ms)))
                _optimizer_stage!(stages, :phy_mode_search, outer_optimizer, :forwarddiff,
                                  controls, res_ms; accepted = accepted_ms)
                accepted_ms || break
                res = res_ms
                params_hat = Optim.minimizer(res)
                mode_restarts += 1
            end
        catch e
            (searching && e isa PosDefException) || rethrow()
        end
        t1 = time()  # account for sign-exploration time in cputime
    end

    # A finished stop is not taken on trust (#1632). It is judged by the log-likelihood still
    # to gain there (`_gaussian_stop_ok`), which has no units; the fixed gradient limit
    # `g_tol` has: the gradient of a slope grows with the scale of its column, so `g_tol`
    # can be met at the start values (response in large units, covariate in small units) and
    # missed at an optimum reached to rounding (covariate in large units).
    # A stop that does not pass is continued from where it is:
    #   1. on the gradient test alone, while that test is unmet, restarting the selected
    #      outer optimizer (the masked route does the same, #735). A covariate column on a
    #      large scale makes the first LBFGS step tiny in x, so the run stopped on `x_tol`
    #      after two iterations and was reported as converged.
    #   2. if it still does not pass, in coordinates scaled by the curvature of each
    #      parameter, where the gradient test is free of units. The point reached is then
    #      re-expressed as a zero-iteration solve in the fit's own coordinates, so that
    #      `optim_result` describes the reported estimate.
    # Each solve is its own optimizer stage; one that does not lower the objective is
    # recorded with accepted = false and discarded. A stop that passes takes no extra solve,
    # and a run that ended on the iteration cap is reported as it is: not converged, not
    # continued.
    # The stop is judged, and continued, with β on an orthonormal basis of the stacked
    # design (`_gaussian_judging_coords`): a covariate with a large offset is nearly collinear
    # with the intercepts, which hid a slope stopped short from the gain in the fit's own
    # coordinates. A design that is rank-deficient at working precision cannot be judged: not
    # converged, not continued.
    R_X = β_in_params ? _gaussian_design_triangle(reshape(X_fit, p * n, q)) : nothing
    blocks = !β_in_params ? () : R_X === nothing ? nothing : ((1:q, R_X, inv(R_X)),)

    # #1163: the default start can walk to Λ_phy = 0, a stationary point of the
    # objective, far below a point with nonzero loadings. Restart from four sets
    # of lower-triangular loadings in σ_eps units (the scale of θ, so the starts
    # do not move with the units of y): all 1; all 0.5; 2 with each trait's sign
    # taken from its mean over sites; and half the trait means in the first
    # column (0.3 in the others). The last two use the means of y - Xβ₀. The
    # higher optima often need loadings of mixed sign, which the first two miss.
    # Keep a restart only when it is higher and finite. An explicit λ_phy_init
    # is left as the caller set it.
    n_iter_dropped = 0   # runs not kept; `_gaussian_judge_stop!` counts the kept one
    if K_phy > 0 && !has_phy_unique && isnothing(λ_phy_init) && iterations > 0
        at = profile_recover(Optim.minimizer(res), y; spec = spec, X = X_fit,
                             Σ_phy = Σ_phy, profile_beta = do_profile_beta)
        if _gaussian_lambda_phy_at_boundary((Λ = at.Λ_B, Λ_phy = at.Λ_phy, σ_eps = at.σ_eps))
            tril1 = [Float64(i >= k) for i in 1:p, k in 1:K_phy]
            resid_means = [mean(view(y, t, :)) for t in 1:p]
            for k in 1:q
                resid_means .-= vec(mean(view(X_fit, :, :, k), dims = 2)) .* β₀[k]
            end
            signed = [resid_means[i] < 0 ? -2.0 : 2.0 for i in 1:p] .* tril1
            from_means = 0.3 .* tril1
            from_means[:, 1] .= 0.5 .* resid_means ./ σ_e₀
            for loadings in (tril1, 0.5 .* tril1, signed, from_means)
                start = copy(params₀)
                start[(end - rr_phy + 1):end] .= pack_lambda(loadings)
                alt = _gaussian_continue(() -> Optim.optimize(nll, start, outer_optimizer,
                                                              opts; autodiff = :forward))
                alt === nothing && continue
                better = Optim.minimum(alt) < Optim.minimum(res) - 1e-6 &&
                         isfinite(nll(Optim.minimizer(alt)))
                _optimizer_stage!(stages, :phy_boundary_restart, outer_optimizer,
                                  :forwarddiff, controls, alt; accepted = better)
                n_iter_dropped += Optim.iterations(better ? res : alt)
                better && (res = alt)
            end
            params_hat = Optim.minimizer(res)
        end
    end

    res, params_hat, stop_ok, n_iter_total =
        _gaussian_judge_stop!(stages, nll, res, blocks, outer_optimizer, controls;
                              g_tol = g_tol, iterations = iterations, require_gradient = K_phy > 0)
    n_iter_total += n_iter_dropped
    t1 = time()

    # Recover user-facing parameters
    rec = profile_recover(params_hat, y;
                          spec = spec, X = X_fit, Σ_phy = Σ_phy,
                          profile_beta = do_profile_beta)
    β_full = if X !== nothing
        _expand_fixed_zero(rec.β, β_fixed_mask)
    else
        rec.β
    end

    # Post-hoc global sign anchor for σ_phy (identity-link, signed).
    # The marginal likelihood is invariant under the joint flip
    # (σ_phy → -σ_phy, φ → -φ) (cross terms
    # B[t,t'] = σ_phy[t]·σ_phy[t']·Σ_phy[t,t'] are bilinear in σ_phy so a
    # *global* sign flip leaves B unchanged). When K_phy = 0 it is the only
    # such symmetry only if Σ_phy links all rows; with zero blocks in Σ_phy
    # (always the case for a tree-derived Σ_phy, whose root edge is dropped)
    # each block can also flip on its own, and this anchor does not pin those.
    # Convention: flip so the largest-magnitude entry has non-negative
    # sign. Estimates are then deterministic up to the flip.
    if has_phy_unique && rec.σ_phy !== nothing
        i_max = argmax(abs.(rec.σ_phy))
        if rec.σ_phy[i_max] < 0
            σ_phy_anchored = -rec.σ_phy
            rec = (logLik = rec.logLik, σ_eps = rec.σ_eps, β = rec.β,
                   Λ_B = rec.Λ_B, Λ_W = rec.Λ_W,
                   σ²_B = rec.σ²_B, σ²_W = rec.σ²_W,
                   Λ_phy = rec.Λ_phy, σ_phy = σ_phy_anchored)
        end
    end

    # Build θ_packed in the *original* (legacy) layout for backward
    # compatibility with consumers that read .pars.θ_packed:
    # [β; log_σ_eps; (log_σ_B; log_σ_W if has_diag);
    #  θ_rr_B; θ_rr_W; (σ_phy if has_phy_unique, identity link); θ_rr_phy]
    legacy_pieces = Any[]
    if q > 0
        push!(legacy_pieces, rec.β)
    end
    push!(legacy_pieces, [log(rec.σ_eps)])
    if has_diag
        push!(legacy_pieces, log.(sqrt.(rec.σ²_B)))
        push!(legacy_pieces, log.(sqrt.(rec.σ²_W)))
    end
    push!(legacy_pieces, pack_lambda(rec.Λ_B))
    if K_W > 0
        push!(legacy_pieces, pack_lambda(rec.Λ_W))
    end
    if has_phy_unique
        # Identity link: store signed σ_phy values directly (no log).
        push!(legacy_pieces, collect(rec.σ_phy))
    end
    if K_phy > 0
        push!(legacy_pieces, pack_lambda(rec.Λ_phy))
    end
    θ_packed_legacy = reduce(vcat, legacy_pieces)

    model = GllvmModel(Int(p), Int(K), Int(K_W), has_diag,
                       Int(K_phy), has_phy_unique)
    pars = (σ_eps = rec.σ_eps,
            Λ = rec.Λ_B,
            β = β_full,
            β_fixed = collect(Bool, β_fixed_mask),
            alpha_lv = nothing,
            Λ_W = rec.Λ_W,
            σ²_B = rec.σ²_B,
            σ²_W = rec.σ²_W,
            Λ_phy = rec.Λ_phy,
            σ_phy = rec.σ_phy,
            θ_packed = θ_packed_legacy,
            n_sites = n)
    # screened (2026-08-28), defensively: this legacy path's objective
    # (gaussian_profile_nll) has no catch/sentinel return today, so the
    # screen only guards against a future one; logLik stays the
    # recomputed closed-form value.
    stop_ok = _fit_verdict(Optim.minimum(res), stop_ok, n_iter_total)[2]
    # then the limits of the model (`_gaussian_limit_verdict`)
    conv, convergence = _gaussian_limit_verdict(model, pars, rec.logLik, res, stop_ok, Σ_phy,
        y, X, g_tol; flag_limits = _flag_limits)

    return GllvmFit(
        model,
        pars,
        rec.logLik,
        n_iter_total,
        conv,
        res,
        t1 - t0,
        nothing,
        _optimizer_record(optimizer, stages; controls = controls, derivative = :forwarddiff,
                          actual = outer_optimizer),
        convergence,
    )
end
