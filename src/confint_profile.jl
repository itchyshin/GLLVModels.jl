# Profile-likelihood confidence intervals for the Gaussian GLLVM.
#
# For parameter θ_i with MLE θ̂_i and full log-likelihood ℓ̂,
# the profile log-lik at candidate value c is
#     ℓ_p(c) = max_{θ_{-i}} ℓ(c, θ_{-i}),
# i.e., re-optimise over the remaining parameters with θ_i fixed.
# The deviance D(c) = 2(ℓ̂ − ℓ_p(c)) is ~ χ²_1 under the null θ_i = c.
# The 100(1−α)% profile CI is {c : D(c) ≤ qchisq(1−α, df=1)}.
#
# Why profile CIs:
#   For the ADEMP coverage simulation, Wald CIs have poor coverage when
#   σ_eps or σ_phy is near zero (boundary), the likelihood is asymmetric
#   (common for ratios like ICC, H²), or the fit is near-singular.
#   Profile CIs invert the LRT directly — wider tail support, better
#   coverage at boundaries.
#
# Algorithm:
#   1. Build the full negative log-likelihood closure as a function of the
#      legacy-layout θ_packed vector (same NLL used by confint.jl).
#   2. Compute Wald SEs at the MLE via ForwardDiff.hessian. Used only to
#      seed the initial bracket — the SE doesn't enter the final answer.
#   3. For each side (lower and upper) of θ̂_i, expand c outward in steps
#      of grid_extent·SE/n_steps until the deviance D(c) crosses the
#      chisq cutoff. At each candidate c we re-optimise over θ_{-i} via
#      LBFGS (warm-started from the previous solution) and compute
#      D(c) = 2(ℓ̂ − ℓ_p(c)).
#   4. Root-find inside the bracket via false position on √D (≈ linear in c
#      near the MLE, since D ≈ (c−θ̂)²/SE²), with a bisection safeguard — a few
#      refits instead of ~log2(width/tol) bisections, at the same crossing.
#
# The result on log-SD-style parameters (σ_eps, σ_B, σ_W) is converted to
# the raw scale via exp(.) to match the convention of src/confint.jl: bounds
# are reported on the natural (positive) scale. σ_phy is the exception: it is
# packed on an identity (signed) scale, so its bounds stay on that raw scale
# and can be negative (#136).
#
# Constrained-refit mechanics: Optim.jl has no first-class
# "hold parameter k fixed" interface, so we instead define a closure
# over a reduced parameter vector θ_red ∈ R^{N-1} that inserts the
# fixed value c at index i to form θ_full ∈ R^N before calling
# gaussian_nll_packed. This is the standard Julia idiom and keeps
# ForwardDiff happy (the closure is differentiable in θ_red).

using Distributions: Chisq, quantile

# Build the lambda part of the term-name list in pack_lambda order.
# Diagonals (k = 1..K) first, then strict-lower entries column-by-column.
# Mirrors `pack_lambda` / `unpack_lambda` in src/packing.jl.
function _profile_lambda_term_names(prefix::String, p::Integer, K::Integer)
    out = String[]
    for k in 1:K
        push!(out, "$(prefix)[$k,$k]")
    end
    for k in 1:K
        for i in (k + 1):p
            push!(out, "$(prefix)[$i,$k]")
        end
    end
    return out
end

# Build the canonical term-name + kind vectors matching the legacy
# θ_packed layout, identical to the sister Wald confint.jl.
#
#     [β[1..q]; sigma_eps;
#      sigma_B[1..p]; sigma_W[1..p]      (if has_diag)
#      Lambda_B[i,k]                      (pack_lambda order)
#      Lambda_W[i,k]                      (if K_W > 0)
#      sigma_phy[1..p]                    (if has_phy_unique)
#      Lambda_phy[i,k]                    (if K_phy > 0)]
#
# kinds[i] ∈ {:linear, :log_sd} drives the raw-vs-working transform.
function _profile_all_term_names(fit::GllvmFit)
    model = fit.model
    p     = model.p
    K_B   = model.K
    K_W   = model.K_W
    has_diag = model.has_diag
    K_phy    = model.K_phy
    has_phy_unique = model.has_phy_unique
    q_full = fit.pars.β === nothing ? 0 : length(fit.pars.β)
    β_fixed = _pars_fixed_mask(fit.pars, :β_fixed, q_full)
    β_free = _free_coeff_indices(β_fixed)

    terms = String[]
    kinds = Symbol[]

    for j in β_free
        push!(terms, "beta[$j]")
        push!(kinds, :linear)
    end

    push!(terms, "sigma_eps")
    push!(kinds, :log_sd)

    if has_diag
        for t in 1:p
            push!(terms, "sigma_B[$t]")
            push!(kinds, :log_sd)
        end
        for t in 1:p
            push!(terms, "sigma_W[$t]")
            push!(kinds, :log_sd)
        end
    end

    for nm in _profile_lambda_term_names("Lambda_B", p, K_B)
        push!(terms, nm)
        push!(kinds, :linear)
    end

    if K_W > 0
        for nm in _profile_lambda_term_names("Lambda_W", p, K_W)
            push!(terms, nm)
            push!(kinds, :linear)
        end
    end

    if has_phy_unique
        # σ_phy uses an identity (signed) link — profile bounds stay on the raw scale.
        for t in 1:p
            push!(terms, "sigma_phy[$t]")
            push!(kinds, :linear)
        end
    end

    if K_phy > 0
        for nm in _profile_lambda_term_names("Lambda_phy", p, K_phy)
            push!(terms, nm)
            push!(kinds, :linear)
        end
    end

    return terms, kinds
end

# Resolve a parm name (matching the confint() naming convention) to
# the integer index into θ_packed.
function _profile_parm_index(fit::GllvmFit, parm::AbstractString)
    terms, _ = _profile_all_term_names(fit)
    selector = String(parm)
    idx = findfirst(==(selector), terms)
    if !isnothing(idx)
        return idx
    end
    if startswith(selector, "Lambda:")
        return _profile_parm_index(fit, "Lambda_B[" * selector[length("Lambda:") + 1:end] * "]")
    end
    for prefix in ("Lambda_B:", "Lambda_W:", "Lambda_phy:")
        if startswith(selector, prefix)
            base = prefix[1:end-1]
            return _profile_parm_index(fit, "$(base)[" * selector[length(prefix) + 1:end] * "]")
        end
    end
    throw(ArgumentError(
        "Could not resolve parm selector \"$selector\" to a single θ_packed index. " *
        "Use one of the names returned by confint(fit).term."))
end

# Build the spec NamedTuple used by gaussian_nll_packed.
function _profile_spec(fit::GllvmFit)
    model = fit.model
    q_full = fit.pars.β === nothing ? 0 : length(fit.pars.β)
    β_fixed = _pars_fixed_mask(fit.pars, :β_fixed, q_full)
    return (q = count(!, β_fixed), p = model.p, K_B = model.K, K_W = model.K_W,
            has_diag = model.has_diag, K_phy = model.K_phy,
            has_phy_unique = model.has_phy_unique)
end

function _profile_free_X(fit::GllvmFit, X::Union{Nothing, AbstractArray{<:Real, 3}})
    X === nothing && return nothing
    q_full = fit.pars.β === nothing ? 0 : length(fit.pars.β)
    β_fixed = _pars_fixed_mask(fit.pars, :β_fixed, q_full)
    β_free = _free_coeff_indices(β_fixed)
    isempty(β_free) && return nothing
    return Array{Float64,3}(X[:, :, β_free])
end

# The data a profile (or a Wald interval) is taken on must be the data the fit
# was made on. Every deviance is 2(fit.logLik − ℓ_p(c)), with ℓ_p evaluated on the
# supplied `y`, `X` and `Σ_phy`, and the refits swallow their errors, so data of
# the wrong shape or a missing `Σ_phy` gave (NaN, NaN, :failed) with no message,
# and a different `y` of the right shape gave a wrong interval labelled `:profile`.
# `_profile_check_data` checks the shapes, then `_check_data_loglik` evaluates the
# objective once at θ̂, outside any `try`, and refuses in EITHER direction: if the
# log-likelihood of the supplied data at θ̂ differs from `fit.logLik` by more than
# `_PROFILE_DATA_RTOL * max(1, |logLik|)`, they are not the fit's data. Data that
# score below the fit shift every deviance above zero; data that score above it
# (a subset of the sites, say) used to reach only the negative-deviance warning
# (#1185) and still returned a wrong interval. A fit whose `logLik` is not finite
# is left to the walk, which reports `:failed`.
const _PROFILE_DATA_RTOL = 1e-6
function _check_data_loglik(fit::GllvmFit, y::AbstractMatrix,
                            X::Union{Nothing, AbstractArray{<:Real, 3}},
                            Σ_phy::Union{Nothing, AbstractMatrix},
                            caller::AbstractString)
    ll = fit.logLik
    isfinite(ll) || return nothing
    nll_hat = gaussian_nll_packed(fit.pars.θ_packed, y; spec = _profile_spec(fit),
                                  X = _profile_free_X(fit, X), Σ_phy = Σ_phy)
    if !(isfinite(nll_hat) && abs(-nll_hat - ll) ≤ _PROFILE_DATA_RTOL * max(1.0, abs(ll)))
        throw(ArgumentError(
            "$caller: the supplied `y`, `X` and `Σ_phy` give log-likelihood $(-nll_hat) at " *
            "the fitted parameters where the fit reports $(ll). They are not the data " *
            "the fit was made on. Pass the same `y` (and `X`, `Σ_phy`) as in the fit call."))
    end
    return nothing
end

function _profile_check_data(fit::GllvmFit, y::AbstractMatrix,
                             X::Union{Nothing, AbstractArray{<:Real, 3}},
                             Σ_phy::Union{Nothing, AbstractMatrix},
                             caller::AbstractString)
    p = fit.model.p
    size(y, 1) == p || throw(ArgumentError(
        "$caller: `y` has $(size(y, 1)) rows but the fit has p = $p traits; pass the " *
        "data matrix the fit was made on (traits in rows, sites in columns)"))
    if X !== nothing
        (size(X, 1), size(X, 2)) == size(y) || throw(ArgumentError(
            "$caller: `X` is $(size(X, 1)) × $(size(X, 2)) × $(size(X, 3)) but `y` is " *
            "$(size(y, 1)) × $(size(y, 2)); pass the `X` the fit was made with"))
    end
    if fit.model.K_phy > 0 || fit.model.has_phy_unique
        Σ_phy === nothing && throw(ArgumentError(
            "$caller: the fit has a phylogenetic block; pass the `Σ_phy` it was fitted with"))
        size(Σ_phy) == (p, p) || throw(ArgumentError(
            "$caller: `Σ_phy` must be $p × $p; got $(size(Σ_phy, 1)) × $(size(Σ_phy, 2))"))
    end
    return _check_data_loglik(fit, y, X, Σ_phy, caller)
end

# Wald SE at θ̂_i via the observed information matrix. Returns NaN if
# the Hessian is non-finite or the i-th diagonal of inv(H) is ≤ 0. On a
# `lambda_constraint` fit the pinned loadings are not parameters: only the
# free block is inverted (as `confint(...; method = :wald)`), and a pinned
# index gets 0 (refs #794).
function _profile_wald_se(fit::GllvmFit, i::Integer,
                          y::AbstractMatrix,
                          X::Union{Nothing, AbstractArray{<:Real, 3}},
                          Σ_phy::Union{Nothing, AbstractMatrix})
    spec = _profile_spec(fit)
    θ̂ = fit.pars.θ_packed
    X_free = _profile_free_X(fit, X)
    nll = θ -> gaussian_nll_packed(θ, y; spec = spec, X = X_free, Σ_phy = Σ_phy)
    H = try
        ForwardDiff.hessian(nll, θ̂)
    catch e
        e isa InterruptException && rethrow()
        return NaN
    end
    if !all(isfinite, H)
        return NaN
    end
    pins = _lambda_constraint_pinned_theta_indices(fit)
    Σ_inv = try
        Hsym = (H .+ H') ./ 2
        isempty(pins) ? inv(Hsym) : _inv_free_block(Hsym, pins)
    catch e
        e isa InterruptException && rethrow()
        return NaN
    end
    insorted(i, pins) && return 0.0
    v = diag(Σ_inv)[i]
    return (isfinite(v) && v > 0) ? sqrt(v) : NaN
end

# Continue a constrained refit whose Optim stop still has log-likelihood to gain.
# `f_reltol` and a raw `g_tol` both depend on the units of `y`: the Gaussian NLL
# grows when `y` is multiplied by a large constant, and the loading gradient
# shrinks by the same factor, so LBFGS can stop short of the constrained minimum.
# The deviance is then too large and the profile bound lands too close to the
# estimate (refs #2115). The predicted gain `g' |H|^{-1} g / 2` is in
# log-likelihood units, so it does not depend on those units. A stop whose
# diagonal gain is above `_GAUSSIAN_STOP_GAIN_TOL` is continued in curvature-scaled
# coordinates, where the gradient test is free of units.
function _profile_refit_continue_scale_free(nll_red, θ::AbstractVector, nll_val::Real;
                                            g_tol::Real, iterations::Integer)
    θ_best = collect(Float64, θ)
    nll_best = Float64(nll_val)
    gain, scale, _ = try
        _gaussian_stop_gain(nll_red, θ_best; dense = false)
    catch e
        e isa InterruptException && rethrow()
        return θ_best, nll_best
    end
    (isfinite(gain) && gain <= _GAUSSIAN_STOP_GAIN_TOL) && return θ_best, nll_best

    nθ = length(θ_best)
    scaled_g_tol = min(Float64(g_tol), sqrt(2 * _GAUSSIAN_STOP_GAIN_TOL / max(nθ, 1)))
    scaled_opts = Optim.Options(iterations = iterations, g_tol = scaled_g_tol,
                                x_abstol = 0.0, f_reltol = 0.0, show_trace = false)
    for _ in 1:_GAUSSIAN_SCALED_POLISH_RESTARTS
        unit = [u > 0 && isfinite(u) ? Float64(u) : 1.0 for u in scale]
        z0 = θ_best ./ unit
        res_s = try
            Optim.optimize(z -> nll_red(unit .* z), z0, Optim.LBFGS(), scaled_opts;
                           autodiff = :forward)
        catch e
            e isa InterruptException && rethrow()
            break
        end
        θ_s = unit .* Optim.minimizer(res_s)
        nll_s = try
            Float64(nll_red(θ_s))
        catch e
            e isa InterruptException && rethrow()
            break
        end
        if isfinite(nll_s) && nll_s <= nll_best
            θ_best = collect(Float64, θ_s)
            nll_best = nll_s
        else
            break
        end
        gain, scale, _ = try
            _gaussian_stop_gain(nll_red, θ_best; dense = false)
        catch e
            e isa InterruptException && rethrow()
            break
        end
        (isfinite(gain) && gain <= _GAUSSIAN_STOP_GAIN_TOL) && break
    end
    return θ_best, nll_best
end

# Constrained refit: re-optimise the NLL over θ_{-i} with θ_i fixed at c.
# Returns (ll_profile::Float64, success::Bool). On optimisation failure
# returns (NaN, false).
#
# Mechanics — how we "fix" a parameter for Optim:
#   Optim has no first-class held-constant interface, so we wrap the NLL
#   in a closure that maps a reduced (N-1)-vector θ_red to the full
#   N-vector by inserting c at index i, then evaluates gaussian_nll_packed
#   on the full vector. ForwardDiff differentiates through the insertion
#   because it's just an indexing/concat operation.
#
# Stopping: the relative objective test is off by default (`f_tol = 0`), matching
# `fit_gaussian_gllvm`. A stop that still has log-likelihood to gain is continued
# by `_profile_refit_continue_scale_free` (refs #2115).
function _profile_refit_with_fixed(fit::GllvmFit, i::Integer, c::Real,
                                   y::AbstractMatrix,
                                   X::Union{Nothing, AbstractArray{<:Real, 3}},
                                   Σ_phy::Union{Nothing, AbstractMatrix};
                                   θ_red_warm::Union{Nothing, AbstractVector} = nothing,
                                   x_tol::Real = 1e-6,
                                   f_tol::Real = 0.0,
                                   g_tol::Real = 1e-4,
                                   iterations::Integer = 200)
    spec = _profile_spec(fit)
    X_free = _profile_free_X(fit, X)
    θ̂ = fit.pars.θ_packed
    N = length(θ̂)
    1 ≤ i ≤ N || throw(ArgumentError("param_index $i out of range 1:$N"))

    # Reduced warm-start: drop index i.
    θ_red0 = if θ_red_warm === nothing
        vcat(θ̂[1:(i - 1)], θ̂[(i + 1):N])
    else
        collect(Float64, θ_red_warm)
    end

    function _full_from_red(θ_red, c_val)
        # Insert c_val at position i. Preserve eltype for AD.
        T = promote_type(eltype(θ_red), typeof(c_val))
        θ_full = Vector{T}(undef, N)
        @inbounds for j in 1:(i - 1)
            θ_full[j] = θ_red[j]
        end
        θ_full[i] = c_val
        @inbounds for j in (i + 1):N
            θ_full[j] = θ_red[j - 1]
        end
        return θ_full
    end

    c_float = float(c)
    nll_red = θ_red -> gaussian_nll_packed(_full_from_red(θ_red, c_float), y;
                                           spec = spec, X = X_free, Σ_phy = Σ_phy)

    opts = Optim.Options(
        x_abstol = x_tol,
        f_reltol = f_tol,
        g_tol    = g_tol,
        iterations = iterations,
        show_trace = false,
    )

    res = try
        Optim.optimize(nll_red, θ_red0, Optim.LBFGS(), opts; autodiff = :forward)
    catch e
        e isa InterruptException && rethrow()
        return (NaN, false, θ_red0)
    end

    # `ok` is the refit's own verdict (#762): a finite minimum from an
    # iteration-capped LBFGS run is too low, which inflates the deviance and
    # narrows the interval while `profile_ci` still labels it `:profile`. Same
    # rule as `_family_profile_refit` (#504); a failed refit gives NaN so the
    # bracket treats it as failed.
    ll_c, converged, _ = _fit_verdict(res)
    if !(converged && isfinite(ll_c))
        return (NaN, false, θ_red0)
    end
    θ_red = collect(Float64, Optim.minimizer(res))
    nll_c = -ll_c
    θ_red, nll_c = _profile_refit_continue_scale_free(nll_red, θ_red, nll_c;
                                                      g_tol = g_tol, iterations = iterations)
    isfinite(nll_c) || return (NaN, false, θ_red0)
    return (-nll_c, true, θ_red)
end

# A constrained refit that beats the reported log-likelihood gives D < 0, i.e. the
# reported fit is not the maximum of the objective being profiled (#1185). Warn once
# per routine call; the deviance is returned unchanged (existing clamping is kept).
const _PROFILE_BETTER_TOL = 1e-3
function _profile_deviance(ll_full::Real, ll_c::Real, routine::AbstractString,
                           warned::Base.RefValue{Bool})
    D = 2.0 * (ll_full - ll_c)
    if D < -_PROFILE_BETTER_TOL && !warned[]
        warned[] = true
        @warn "$routine: a constrained refit reached log-likelihood $(ll_c), above the reported log-likelihood $(ll_full) (negative profile deviance $(D)). The reported fit is not the maximum of the profiled objective, so the profile interval is unreliable; refit with more starting values and re-profile."
    end
    return D
end


# Constrained refit at `c` that keeps the nuisance parameters on one continuous path.
#
# The profile log-likelihood is an even function of every loading (a column of Λ can
# change sign as a whole), so a refit that starts far from its solution can land on the
# sign-flipped column and return the deviance of the mirrored point (the "bound" is then
# the mirror image of the other one). The refit therefore starts from the solution at the
# NEAREST point already solved on this side (θ̂ itself at c = θ̂_i for the first step), and
# when that point is further than `h` away the walk to `c` is split into steps no longer
# than `h`, each started from the previous one. Every solved point is kept in `store`
# (fields `c` and `θ`) for later calls, so bracket expansion and root finding share one
# path. A failed refit on the way gives a failed result.
const _PROFILE_WALK_SE = 0.125   # step cap, in Wald SEs of the profiled parameter
const _PROFILE_WALK_MAX_STEPS = 40
const _PROFILE_FINE_STEPS = 24   # equal steps of the walk out from θ̂ before it doubles
function _profile_refit_walk(fit::GllvmFit, i::Integer, c::Real, store, h::Real,
                             y::AbstractMatrix,
                             X::Union{Nothing, AbstractArray{<:Real, 3}},
                             Σ_phy::Union{Nothing, AbstractMatrix};
                             x_tol::Real = 1e-6, g_tol::Real, iterations::Integer)
    j = argmin(abs.(store.c .- c))
    c0 = store.c[j]
    warm = store.θ[j]
    nstep = (isfinite(h) && h > 0) ? clamp(ceil(Int, abs(c - c0) / h), 1, _PROFILE_WALK_MAX_STEPS) : 1
    ll = NaN
    for k in 1:nstep
        ck = k == nstep ? float(c) : c0 + (c - c0) * k / nstep
        ll, ok, warm_new = _profile_refit_with_fixed(fit, i, ck, y, X, Σ_phy;
                                                     θ_red_warm = warm, x_tol = x_tol,
                                                     g_tol = g_tol, iterations = iterations)
        ok || return (NaN, false, warm)
        warm = warm_new
        push!(store.c, float(ck)); push!(store.θ, warm)
    end
    return (ll, true, warm)
end

# Bracket-then-root-find on one side (lower if Δ_init < 0, upper if > 0).
#
# Phase 1 (bracket): walk outward from x0 = θ̂_i in geometrically doubling steps
# until the deviance D(c) crosses cutoff or we exhaust max_expand expansions.
#
# Phase 2 (root): locate D(c) = cutoff inside the bracket via false position on
# s(c) = √(max(D(c),0)). Because D(c) ≈ (c−θ̂)²/SE² near the MLE, √D is nearly
# LINEAR in c, so false position converges in a few refits where plain bisection
# needs ~log2(width/tol) (~15). A bisection safeguard — taken whenever a proposal
# lands on a bracket endpoint (one-sided stagnation) or the outer deviance is
# non-finite (singular refit) — keeps it a strict bracketing method with worst-case
# bisection rate. Each D call is one constrained refit (the dominant cost), so this
# minimises refits at identical accuracy.
function _profile_root_falsepos(D::Function, a::Real, b::Real,
                                Da::Real, Db::Real, cutoff::Real;
                                max_iter::Integer = 40, tol_x::Real = 1e-4,
                                tol_D::Real = 1e-3)
    S  = sqrt(cutoff)
    fa = sqrt(max(float(Da), 0.0)) - S          # < 0  (D(a) < cutoff)
    fb = isfinite(Db) ? sqrt(max(float(Db), 0.0)) - S : NaN   # ≥ 0, or NaN if singular
    a  = float(a); b = float(b)
    for _ in 1:max_iter
        w = abs(b - a)
        w < tol_x && break
        lo, hi = minmax(a, b)
        usefp = isfinite(fa) && isfinite(fb) && (fb - fa) != 0
        c = usefp ? b - fb * (b - a) / (fb - fa) : (a + b) / 2
        margin = 1e-3 * w
        if !isfinite(c) || c ≤ lo + margin || c ≥ hi - margin
            c = (a + b) / 2                       # safeguard ⇒ bisection step
        end
        Dc = D(c)
        if !isfinite(Dc)
            b = c; fb = NaN                       # singular outer region: contract in
            continue
        end
        abs(Dc - cutoff) < tol_D && return c      # crossing located ⇒ stop (saves refits)
        fc = sqrt(max(Dc, 0.0)) - S
        if fc ≥ 0
            b = c; fb = fc
        else
            a = c; fa = fc
        end
    end
    # A singular/failed refit is not evidence of a likelihood crossing.
    # Require a finite outer endpoint; otherwise expose the missing bound.
    return isfinite(fb) ? (a + b) / 2 : NaN
end

function _profile_bisect_side(D::Function, x0::Real, step_init::Real,
                              cutoff::Real;
                              max_expand::Integer = 20,
                              max_bisect::Integer = 30,
                              tol_x::Real = 1e-4,
                              tol_D::Real = 1e-3,
                              fine_steps::Integer = 0)
    sign_step = sign(step_init)
    sign_step == 0 && return NaN
    abs_step = abs(step_init)

    # Phase 1 — bracket: find x_out with D(x_out) ≥ cutoff while D(x_in) < cutoff.
    x_in = float(x0)
    D_in = 0.0  # D(θ̂_i) = 0 by construction
    x_out = x_in + sign_step * abs_step
    D_out = NaN
    found_bracket = false
    for k in 1:max_expand
        D_val = D(x_out)
        if !isfinite(D_val)
            # Refit failed: bracket the singular region (root-finder contracts in).
            D_out = Inf
            found_bracket = true
            break
        end
        if D_val ≥ cutoff
            D_out = D_val
            found_bracket = true
            break
        end
        x_in = x_out
        D_in = D_val
        k > fine_steps && (abs_step *= 2)          # geometric expansion ⇒ O(log) refits
                                                   # (after `fine_steps` equal steps, if any)
        x_out = x_in + sign_step * abs_step
    end
    found_bracket || return NaN

    # Phase 2 — root: false position on √D within [x_in, x_out].
    return _profile_root_falsepos(D, x_in, x_out, D_in, D_out, cutoff;
                                  max_iter = max_bisect, tol_x = tol_x, tol_D = tol_D)
end

# First step of the bracket walk and the stopping tolerances of the root finder,
# on the parameter's own scale.
#
# The step used to be `max(min(√cutoff, grid_extent)·SE, 1e-3)` and the root
# finder stopped at a bracket narrower than 1e-4, both absolute. For a parameter
# whose SE is far below 1e-4 on the working scale (a coefficient of a covariate in
# large units, a loading when `y` is in small units) the first candidate was many
# SEs out and the bracket was "narrow enough" while still many SEs wide, so the
# midpoint was returned as the bound: 20% too narrow at SE ≈ 3e-5, 3 times too
# wide at 3e-6, with `method = :profile`. The step is now the Wald step itself
# (1e-3 only when that is not a positive finite number), and the x tolerance is
# capped at 1e-3 of the step. At a step of 0.1 or more the tolerance is the old
# 1e-4. The deviance tolerance stays 1e-3 for cutoffs of 1 or more (levels from
# 0.683) and scales with the cutoff below that. The constrained refits stop on a
# step below `x_tol`, absolute as well; it is 1e-2 of the x tolerance, which is
# the previous 1e-6 at a step of 0.1 or more. The relative objective test is
# off, and a stop that still has log-likelihood to gain is continued in
# curvature-scaled coordinates, so the refit does not depend on the units of `y`
# (refs #2115).
function _profile_step_init(cutoff::Real, grid_extent::Real, se::Real)
    step = min(sqrt(cutoff), grid_extent) * se
    return (isfinite(step) && step > 0) ? float(step) : 1e-3
end

_profile_tolerances(cutoff::Real, step_init::Real) =
    (min(1e-4, 1e-3 * step_init), 1e-3 * min(1.0, cutoff))

"""
    profile_ci(fit::GllvmFit, param_index::Integer;
               level = 0.95, grid_extent = 5, max_expand = 20,
               max_bisect = 30, profile_iterations = 200,
               profile_g_tol = 1e-4, profile_max_expand = nothing,
               profile_max_bisect = nothing, y = nothing, X = nothing,
               Σ_phy = nothing)
        -> NamedTuple{(:lower, :upper, :method)}

Profile-likelihood CI for the parameter at packed position `param_index`
in `fit.pars.θ_packed`.

`grid_extent` controls how far (in Wald SEs from `θ̂_i`, geometrically
expanding) the initial bracket walks before bisection. Larger values
help for asymmetric likelihoods; the geometric expansion keeps the
total number of refits at O(log) even at large `grid_extent`.

`level` is the nominal coverage (default 0.95 → χ²_1 cutoff ≈ 3.841).

`profile_iterations` and `profile_g_tol` control the constrained LBFGS refits.
A refit that still has log-likelihood to gain after that stop is continued in
curvature-scaled coordinates, so the interval does not depend on the units of
`y` (refs #2115).

`profile_max_expand` and `profile_max_bisect` are aliases for the bracketing and
root-finding caps; when omitted they use the legacy `max_expand` and
`max_bisect` values.

The data matrix `y` (the same `y` passed to `fit_gaussian_gllvm`) must
be supplied so this function can reconstruct the NLL closure. `X` and
`Σ_phy` are required iff the fit used them.

Returns a NamedTuple with fields:
  - `lower::Float64` — lower CI bound on the raw scale for SD-style
    parameters (`σ_eps`, `σ_B`, `σ_W`, `σ_phy`), native scale for β / Λ.
    `σ_phy` is a signed parameter (#136), so this interval can cross zero.
    When `K_phy = 0`, the sign of each group of rows that `Σ_phy` links can
    flip on its own (for a tree-derived `Σ_phy`, each daughter clade of the
    root); when `K_phy ≥ 1`, it is not
    identified separately from `Λ_phy` and a per-entry interval is not
    interpretable. It is not gllvmTMB's
    `phylo_unique` scale; see the gllvmTMB parity page.
  - `upper::Float64` — upper CI bound, same scale convention.
  - `method::Symbol` — `:profile` if both bounds were bracketed,
    `:partial` if only one side was found (the other is NaN), or
    `:failed` if neither side could be bracketed (both NaN).

Sign branch of a loading or of `σ_phy[t]`. The profile log-likelihood is an even
function of every loading (a column of `Λ` can change sign as a whole), so the
interval is reported on the fitted sign branch, as `gllvmTMB` reports it: each
constrained refit starts from the solution at the nearest point already solved
on that side (θ̂ for the first step), so the nuisance parameters move
continuously and the search cannot jump to the mirrored column. The same holds
for the signed `σ_phy[t]` (identity link). An interval that reaches zero
means that the sign of that loading (or of that `σ_phy[t]`) is not determined.
This covers the closed-form Gaussian fits only. A fit made with a mask, an offset
or `aghq` is profiled by the route shared with the other families, which does not
follow the fitted branch in this way: there a bound of a loading whose interval
reaches zero can still be the mirror image of the other bound.

Failure modes (each side independently):
  - The bracket never crosses the chisq cutoff within
    `max_expand` geometric expansions → that bound is `NaN`.
  - A constrained refit at a candidate value fails → bracket contracts
    inward on that side, still typically yielding a finite bound.

`confint(fit, y; parm, method = :profile)` calls this function for each selected
term and returns the bounds with the term names and estimates; see
[`confint`](@ref).
"""
function profile_ci(fit::GllvmFit, param_index::Integer;
                    level::Real = 0.95,
                    grid_extent::Real = 5,
                    max_expand::Integer = 20,
                    max_bisect::Integer = 30,
                    profile_iterations::Integer = 200,
                    profile_g_tol::Real = 1e-4,
                    profile_max_expand::Union{Nothing, Integer} = nothing,
                    profile_max_bisect::Union{Nothing, Integer} = nothing,
                    y::Union{Nothing, AbstractMatrix} = nothing,
                    X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                    Σ_phy::Union{Nothing, AbstractMatrix} = nothing)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    profile_iterations > 0 ||
        throw(ArgumentError("profile_iterations must be positive; got $profile_iterations"))
    isfinite(profile_g_tol) && profile_g_tol > 0 ||
        throw(ArgumentError("profile_g_tol must be positive and finite; got $profile_g_tol"))
    max_expand_eff = profile_max_expand === nothing ? max_expand : profile_max_expand
    max_bisect_eff = profile_max_bisect === nothing ? max_bisect : profile_max_bisect
    max_expand_eff > 0 ||
        throw(ArgumentError("profile_max_expand/max_expand must be positive; got $max_expand_eff"))
    max_bisect_eff > 0 ||
        throw(ArgumentError("profile_max_bisect/max_bisect must be positive; got $max_bisect_eff"))
    _check_unpinned_refit(fit, "profile_ci")
    _has_lv_predictor(fit) && throw(ArgumentError(
        "profile_ci for fit_gaussian_gllvm(...; X_lv=...) is not admitted in the C1 predictor-informed latent-score path; use extract_lv_effects for point estimates"))
    y === nothing && throw(ArgumentError(
        "profile_ci requires the data matrix `y` (the same matrix passed to fit_gaussian_gllvm)"))
    _has_gaussian_record(fit) || _require_complete_y("profile_ci", y)
    X = _confint_mean_X(fit, X, size(y, 2), "profile_ci")

    if _has_gaussian_record(fit)
        terms,_=_confint_all_term_names(fit)
        1<=param_index<=length(terms) || throw(ArgumentError("parameter index out of bounds"))
        r=_gaussian_record_confint(fit,y;X=X,Σ_phy=Σ_phy,method=:profile,parm=terms[param_index],level=level,
            profile_iterations=profile_iterations,profile_g_tol=profile_g_tol,
            profile_max_expand=max_expand_eff,profile_max_bisect=max_bisect_eff)
        lo,hi=only(r.lower),only(r.upper)
        return (lower=lo,upper=hi,method=isnan(lo) && isnan(hi) ? :failed : isnan(lo) || isnan(hi) ? :partial : :profile)
    end

    θ̂ = fit.pars.θ_packed
    N = length(θ̂)
    1 ≤ param_index ≤ N ||
        throw(ArgumentError("param_index $param_index out of range 1:$N"))
    _profile_check_data(fit, y, X, Σ_phy, "profile_ci")

    cutoff = quantile(Chisq(1), level)
    θ̂_i = float(θ̂[param_index])
    ll_full = fit.logLik
    warned_better = Ref(false)

    # Wald SE on the working scale; fall back to a heuristic if non-PD.
    se_i = _profile_wald_se(fit, param_index, y, X, Σ_phy)
    if isnan(se_i) || se_i ≤ 0
        se_i = max(abs(θ̂_i) / 2, 0.1)
    end

    # Initial step: aim the first candidate near the Wald bound (θ̂ ± √cutoff·SE),
    # where D ≈ cutoff. It sets the scale of the stopping tolerances and caps the first
    # step of the walk below.
    step_init = _profile_step_init(cutoff, grid_extent, se_i)
    tol_x, tol_D = _profile_tolerances(cutoff, step_init)

    # The refits stop on a step smaller than `x_tol`; that is absolute too, so it
    # follows the same scale (1e-6, the previous value, at ordinary scales).
    refit_x_tol = min(1e-6, 1e-2 * tol_x)

    # Warm-start store for the constrained refits, one per side: solved points (c, θ_red),
    # starting with θ̂ itself at c = θ̂_i. See `_profile_refit_walk`.
    θ_red_hat = vcat(θ̂[1:(param_index - 1)], θ̂[(param_index + 1):N])
    store_lower = (c = Float64[θ̂_i], θ = Vector{Float64}[θ_red_hat])
    store_upper = (c = Float64[θ̂_i], θ = Vector{Float64}[copy(θ_red_hat)])
    h_walk = _PROFILE_WALK_SE * se_i

    function deviance_lower(c)
        ll_c, ok, _ = _profile_refit_walk(fit, param_index, c, store_lower, h_walk, y, X, Σ_phy;
                                          x_tol = refit_x_tol,
                                          g_tol = profile_g_tol, iterations = profile_iterations)
        return ok ? _profile_deviance(ll_full, ll_c, "profile_ci", warned_better) : NaN
    end
    function deviance_upper(c)
        ll_c, ok, _ = _profile_refit_walk(fit, param_index, c, store_upper, h_walk, y, X, Σ_phy;
                                          x_tol = refit_x_tol,
                                          g_tol = profile_g_tol, iterations = profile_iterations)
        return ok ? _profile_deviance(ll_full, ll_c, "profile_ci", warned_better) : NaN
    end

    # The walk out from θ̂ takes equal steps of `h_walk` for its first `_PROFILE_FINE_STEPS`
    # steps and looks at the deviance after each one, so the first crossing of the cutoff on
    # the fitted branch is the one found; geometric expansion takes over beyond that.
    h_first = min(step_init, h_walk)
    # Doubling restarts from `h_first`, not from the Wald step `step_init`, so it gets the
    # extra doublings that take it back to `step_init`. Without them the same `max_expand`
    # reached 16 times less far out, and a small `max_expand` gave NaN for a bound it used
    # to bracket.
    n_expand = max_expand_eff + _PROFILE_FINE_STEPS + max(0, ceil(Int, log2(step_init / h_first)))
    # The bracket is one short step wide, so one interpolation is usually accepted at once,
    # and `tol_D` is then the whole error of the bound (up to 3e-4 SE). Ask for 1e-2 of it,
    # but not for less than the refits resolve.
    tol_D = max(1e-2 * tol_D, min(tol_D, 2e-8 * abs(ll_full)))
    lower = _profile_bisect_side(deviance_lower, θ̂_i, -h_first, cutoff;
                                 fine_steps = _PROFILE_FINE_STEPS,
                                 max_expand = n_expand,
                                 max_bisect = max_bisect_eff,
                                 tol_x = tol_x, tol_D = tol_D)
    upper = _profile_bisect_side(deviance_upper, θ̂_i,  h_first, cutoff;
                                 fine_steps = _PROFILE_FINE_STEPS,
                                 max_expand = n_expand,
                                 max_bisect = max_bisect_eff,
                                 tol_x = tol_x, tol_D = tol_D)

    # Raw-scale conversion for log-SD parameters (σ_eps etc.).
    _, kinds = _profile_all_term_names(fit)
    if kinds[param_index] === :log_sd
        lower = isnan(lower) ? NaN : exp(lower)
        upper = isnan(upper) ? NaN : exp(upper)
    end

    method = if isnan(lower) && isnan(upper)
        :failed
    elseif isnan(lower) || isnan(upper)
        :partial
    else
        :profile
    end
    return (lower = lower, upper = upper, method = method)
end

"""
    profile_ci(fit::GllvmFit, parm::AbstractString; kwargs...)
        -> NamedTuple{(:lower, :upper, :method)}

Convenience method that looks up `parm` by name (e.g., `"sigma_eps"`,
`"Lambda_B[1,1]"`, `"Lambda:1,1"`) and calls the integer-index method.

Naming convention matches `confint(fit)` from src/confint.jl: SDs are
reported on the raw (positive) scale, β and Λ on their native scale.
"""
function profile_ci(fit::GllvmFit, parm::AbstractString; kwargs...)
    idx = _profile_parm_index(fit, parm)
    return profile_ci(fit, idx; kwargs...)
end

function profile_ci(fit::GllvmFit, parm::Symbol; kwargs...)
    return profile_ci(fit, String(parm); kwargs...)
end

# ---------------------------------------------------------------------------
# APPEND (core070 E-cluster, PERF+SE-machinery): bare profile-curve wrappers.
#
# `profile_ci` above reduces the bracket-then-bisect walk to a single
# (lower, upper) bound — the Julia analogue of R's `tmbprofile_wrapper()`
# RETURN VALUE. R's `tmbprofile_wrapper()` gets there by first calling
# `TMB::tmbprofile()`, which returns the raw (parameter value, deviance)
# TRACE, and only then reducing that trace to bounds via `.profile_bounds()`.
# GLLVModels.jl's `profile_ci` never materialises that trace — every constrained
# refit's deviance is used and discarded inside `_profile_bisect_side`.
#
# `tmbprofile_wrapper` here fills that namespace/surface gap: it re-walks
# the SAME bracket-then-expand loop `_profile_bisect_side` uses (reusing its
# helpers `_profile_wald_se` / `_profile_refit_walk` verbatim), but
# records every evaluated `(θ_i value, nll)` pair instead of throwing them
# away, and returns the sorted trace alongside the reduced bound (obtained
# by simply calling `profile_ci` — no need to duplicate the root-finding
# root-finding logic, since only the CURVE was the missing surface, not the
# bound). `profile_curve_targets` batches this over several parameters;
# `profile_phylo_signal` is the phylo_unique-scoped convenience form — see
# its docstring for the honest scope note (packed `sigma_phy[t]`, not the
# composite H²-like `phylo_signal(fit)[t]` derived quantity).
# ---------------------------------------------------------------------------

# Internal: walk outward from θ̂_i on both sides, recording every evaluated
# (θ_i, nll) pair from the constrained refits. Each side ends one point past the
# bound that `profile_ci` found; without a bound it ends once the deviance crosses
# `cutoff` or `max_expand` geometric expansions are exhausted.
function _tmbprofile_curve(fit::GllvmFit, param_index::Integer;
                           level::Real = 0.95,
                           grid_extent::Real = 5,
                           max_expand::Integer = 20,
                           max_bisect::Integer = 30,
                           profile_iterations::Integer = 200,
                           profile_g_tol::Real = 1e-4,
                           y::AbstractMatrix,
                           X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                           Σ_phy::Union{Nothing, AbstractMatrix} = nothing)
    _has_gaussian_record(fit) && throw(ArgumentError(
        "tmbprofile_wrapper/_tmbprofile_curve is not implemented for masked/" *
        "offset/AGHQ Gaussian-record fits: the TRACE walk here always " *
        "evaluates gaussian_nll_packed (the closed-form dense surface), " *
        "while profile_ci routes these fits to the record objective " *
        "(_gaussian_record_confint) for both the cutoff and the bounds — " *
        "mixing the two surfaces silently would put the trace and the " *
        "cutoff on different objectives. Use profile_ci for the bound; a " *
        "record-objective trace is not yet implemented."))
    θ̂ = fit.pars.θ_packed
    N = length(θ̂)
    1 ≤ param_index ≤ N ||
        throw(ArgumentError("param_index $param_index out of range 1:$N"))
    _profile_check_data(fit, y, _mean_X(fit, X, size(y, 2)), Σ_phy, "tmbprofile_wrapper")

    θ̂_i = float(θ̂[param_index])
    ll_full = fit.logLik
    warned_better = Ref(false)
    cutoff = quantile(Chisq(1), level)

    se_i = _profile_wald_se(fit, param_index, y, X, Σ_phy)
    if isnan(se_i) || se_i ≤ 0
        se_i = max(abs(θ̂_i) / 2, 0.1)
    end
    step_init = _profile_step_init(cutoff, grid_extent, se_i)
    refit_x_tol = min(1e-6, 1e-2 * _profile_tolerances(cutoff, step_init)[1])

    theta = Float64[θ̂_i]
    nll   = Float64[-ll_full]
    θ_red0 = vcat(θ̂[1:(param_index - 1)], θ̂[(param_index + 1):N])

    bound = profile_ci(fit, param_index;
                       level = level, grid_extent = grid_extent,
                       max_expand = max_expand, max_bisect = max_bisect,
                       profile_iterations = profile_iterations,
                       profile_g_tol = profile_g_tol,
                       y = y, X = X, Σ_phy = Σ_phy)
    _, kinds = _profile_all_term_names(fit)
    to_working = kinds[param_index] === :log_sd ? log : identity

    # Recorded points on each side: the Wald step, then doubling, up to the bound; then the
    # bound itself and one point a short step past it. (Stopping at the bound matters: past
    # it the deviance can fall below the cutoff again.) A side without a bound stops at the
    # cutoff or after `max_expand` steps. Each point is reached by the same short walk as in
    # `profile_ci` (refits started from the nearest solved point, steps of at most
    # `h_walk`), so the trace stays on the sign branch the bounds are on.
    h_walk = _PROFILE_WALK_SE * se_i
    for (sgn, b) in ((-1.0, to_working(bound.lower)), (1.0, to_working(bound.upper)))
        store = (c = Float64[θ̂_i], θ = Vector{Float64}[copy(θ_red0)])
        x = θ̂_i
        abs_step = step_init
        k = 0
        done = false
        while !done && (isfinite(b) || k < max_expand)
            k += 1
            x += sgn * abs_step
            abs_step *= 2
            done = isfinite(b) && sgn * (x - b) ≥ 0
            for c in (done ? (b, b + sgn * h_walk) : (x,))
                ll_c, ok, _ = _profile_refit_walk(
                    fit, param_index, c, store, h_walk, y, X, Σ_phy;
                    x_tol = refit_x_tol, g_tol = profile_g_tol,
                    iterations = profile_iterations)
                ok || (done = true; break)
                push!(theta, c)
                push!(nll, -ll_c)
                D = _profile_deviance(ll_full, ll_c, "profile curve", warned_better)
                isfinite(b) || (done = isfinite(D) && D ≥ cutoff)
            end
        end
    end

    perm = sortperm(theta)
    theta_sorted = theta[perm]
    nll_sorted   = nll[perm]

    # `estimate` is on the same scale as `lower`/`upper` (card Q-E3): profile_ci
    # back-transforms `:log_sd` bounds with exp, so the estimate is too.
    estimate = kinds[param_index] === :log_sd ? exp(θ̂_i) : θ̂_i

    return (theta = theta_sorted, nll = nll_sorted, estimate = estimate,
            lower = bound.lower, upper = bound.upper, method = bound.method)
end

"""
    tmbprofile_wrapper(fit::GllvmFit, param_index::Integer; level=0.95,
                       grid_extent=5, max_expand=20, max_bisect=30,
                       profile_iterations=200, profile_g_tol=1e-4,
                       y, X=nothing, Σ_phy=nothing)
        -> NamedTuple

Bare profile-CURVE variant of [`profile_ci`](@ref) — the Julia analogue of
R's `tmbprofile_wrapper()`/`TMB::tmbprofile()` pair. `profile_ci` already
reproduces the REDUCED bound R's function returns; this exposes the
underlying `(θ_i value, nll)` TRACE that bound is reduced from (see the
comment block above this method for the derivation).

Returns a NamedTuple:
  - `theta::Vector{Float64}` — evaluated `θ_i` values, sorted ascending
    (including `θ̂_i` itself, whose `nll` equals `-fit.logLik`): on each
    side the Wald step and its doublings up to the bound, the bound, and one
    point just past it. The spacing is wide, so a small second dip of the
    profile between two points does not show
  - `nll::Vector{Float64}` — negative log-likelihood at each constrained
    refit, in the same order as `theta`
  - `estimate::Float64` — `θ̂_i` on the same scale as `lower` and `upper`:
    `exp(θ̂_i)` for `:log_sd` terms (e.g. `"sigma_eps"`), the packed value
    otherwise. `theta` stays on the working scale, so for a `:log_sd` term
    `log(estimate)` is the point of `theta` at the optimum
  - `lower`, `upper`, `method` — identical to `profile_ci(fit, param_index;
    kwargs...)`, i.e. already back-transformed for `:log_sd` terms

`y` is required (the same data matrix passed to `fit_gaussian_gllvm`); `X`
and `Σ_phy` are required iff the fit used them. See [`profile_ci`](@ref)
for the full keyword contract these are forwarded to.
"""
function tmbprofile_wrapper(fit::GllvmFit, param_index::Integer;
                            level::Real = 0.95,
                            grid_extent::Real = 5,
                            max_expand::Integer = 20,
                            max_bisect::Integer = 30,
                            profile_iterations::Integer = 200,
                            profile_g_tol::Real = 1e-4,
                            y::Union{Nothing, AbstractMatrix} = nothing,
                            X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                            Σ_phy::Union{Nothing, AbstractMatrix} = nothing)
    _check_unpinned_refit(fit, "tmbprofile_wrapper")
    _has_lv_predictor(fit) && throw(ArgumentError(
        "tmbprofile_wrapper for fit_gaussian_gllvm(...; X_lv=...) is not admitted in the C1 predictor-informed latent-score path"))
    y === nothing && throw(ArgumentError(
        "tmbprofile_wrapper requires the data matrix `y` (the same matrix passed to fit_gaussian_gllvm)"))
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    # A fit that estimated an intercept design without a caller `X` (`fit_gllvm(Y;
    # family = Normal(), K)`) needs that design in every refit of the trace, as
    # `profile_ci` supplies it for the bounds. Without it each refit threw and was
    # swallowed, and the trace came back as the single point θ̂.
    X = _confint_mean_X(fit, X, size(y, 2), "tmbprofile_wrapper")
    return _tmbprofile_curve(fit, param_index;
                             level = level, grid_extent = grid_extent,
                             max_expand = max_expand, max_bisect = max_bisect,
                             profile_iterations = profile_iterations,
                             profile_g_tol = profile_g_tol,
                             y = y, X = X, Σ_phy = Σ_phy)
end

"""
    tmbprofile_wrapper(fit::GllvmFit, parm::AbstractString; kwargs...) -> NamedTuple

Convenience method resolving `parm` by name (same convention as
[`profile_ci`](@ref), e.g. `"sigma_eps"`, `"Lambda_B[1,1]"`).
"""
function tmbprofile_wrapper(fit::GllvmFit, parm::AbstractString; kwargs...)
    idx = _profile_parm_index(fit, parm)
    return tmbprofile_wrapper(fit, idx; kwargs...)
end

tmbprofile_wrapper(fit::GllvmFit, parm::Symbol; kwargs...) =
    tmbprofile_wrapper(fit, String(parm); kwargs...)

"""
    profile_curve_targets(fit::GllvmFit, targets=nothing; kwargs...)
        -> Dict{String, NamedTuple}

Batch curve wrapper: calls [`tmbprofile_wrapper`](@ref) for every entry of
`targets` (a vector of packed-parameter names or integer indices; default
`nothing` profiles EVERY term in `confint(fit).term` order), returning a
`Dict` keyed by term name.

R's `profile_targets()` is a READINESS REGISTRY (which parameters/targets a
fit COULD be profiled on, without running anything, because
`TMB::tmbprofile()` needs the fit's live `tmb_obj` checkpoint machinery to
run cheaply and reversibly). GLLVModels.jl's `profile_ci` has no comparable
checkpoint/restore step — running it IS the cheap operation — so this
function runs every target's curve directly rather than reporting a
separate readiness flag; a fit for which a given `parm` cannot be resolved
(see [`profile_ci`](@ref)'s parm-name resolution) raises the same
`ArgumentError` that resolution already raises elsewhere in this file,
which is the honest failure mode.

`kwargs` (in particular `y`, and `X`/`Σ_phy` if the fit used them) are
forwarded verbatim to every `tmbprofile_wrapper` call.
"""
function profile_curve_targets(fit::GllvmFit, targets::Union{Nothing, AbstractVector} = nothing;
                         kwargs...)
    terms, _ = _profile_all_term_names(fit)
    targs = targets === nothing ? collect(1:length(terms)) : targets
    # Resolve every target before any curve is run: an integer outside
    # 1:length(terms) used to index `terms` directly (BoundsError), and only after
    # the curves of the targets before it had been computed. An unknown name throws
    # in `_profile_parm_index`.
    names = String[]
    for t in targs
        if t isa Integer
            1 ≤ t ≤ length(terms) || throw(ArgumentError(
                "profile_curve_targets: target index $t out of range 1:$(length(terms))"))
            push!(names, terms[Int(t)])
        elseif t isa Union{AbstractString, Symbol}
            _profile_parm_index(fit, String(t))
            push!(names, String(t))
        else
            throw(ArgumentError(
                "profile_curve_targets: a target must be an integer index or a term " *
                "name (String or Symbol); got $(repr(t)) ($(typeof(t)))"))
        end
    end
    out = Dict{String, NamedTuple}()
    for (t, name) in zip(targs, names)
        out[name] = tmbprofile_wrapper(fit, t; kwargs...)
    end
    return out
end

"""
    profile_phylo_signal(fit::GllvmFit, t::Integer; kwargs...) -> NamedTuple

Bare profile-CURVE variant scoped to the per-trait phylogenetic-unique scale
`sigma_phy[t]` (a raw packed parameter on an identity, signed link — no `exp`
back-transform; present iff the fit used `has_phy_unique = true`).

`σ_phy` is a signed parameter (#136), so this curve can extend below zero.
When `K_phy = 0`, the sign of each group of rows that `Σ_phy` links can flip
on its own (for a tree-derived `Σ_phy`, each daughter clade of the root); when `K_phy ≥ 1`, it is not identified separately from
`Λ_phy` and a per-entry interval is not interpretable. It is not gllvmTMB's `phylo_unique` scale; see the gllvmTMB
parity page.

Honest scope note: this is NOT the composite phylogenetic-SIGNAL summary
`phylo_signal(fit)[t]` (an H²-like ratio of variance components) that
`profile_ci_phylo_signal` (`src/confint_derived.jl`) already profiles via
its own constrained-refit-WITH-PENALTY machinery on that nonlinear derived
quantity. Building a curve variant for THAT quantity needs the identical
penalty-profile plumbing `confint_derived.jl` already owns; duplicating it
here would create two divergent implementations of the same profile, so
this function is deliberately scoped to the packed `sigma_phy[t]` term —
the raw SCALE parameter, not the derived SIGNAL ratio.
"""
function profile_phylo_signal(fit::GllvmFit, t::Integer; kwargs...)
    fit.model.has_phy_unique || throw(ArgumentError(
        "profile_phylo_signal requires a fit with has_phy_unique = true"))
    1 ≤ t ≤ fit.model.p ||
        throw(ArgumentError("t = $t out of range 1:$(fit.model.p)"))
    return tmbprofile_wrapper(fit, "sigma_phy[$t]"; kwargs...)
end

"""
    profile_targets(args...; kwargs...)

Deprecated forwarding shim: renamed to [`profile_curve_targets`](@ref). The
name `profile_targets` is reserved for a future R-style readiness registry,
which would be a different function.
"""
function profile_targets(args...; kwargs...)
    Base.depwarn("profile_targets is deprecated: renamed to profile_curve_targets; the name profile_targets is reserved for a future R-mirroring readiness-registry surface", :profile_targets)
    return profile_curve_targets(args...; kwargs...)
end
