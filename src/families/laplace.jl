# Generic Laplace-approximated marginal log-likelihood for non-Gaussian GLLVM
# families. The family-specific pieces — the Fisher-scoring score and weight, the
# μ clamp, and the conditional log-density — dispatch on the Distributions family
# type, so Binomial, Poisson, … share one mode-finder (no hardcoded family switch).
#
# Model (site s): y_{ts} ~ Family(μ_{ts}[, n_{ts}]),  μ = linkinv(link, η),
#     η = β_t + (Λ z_s)_t,  z_s ~ N(0, I_K).
# The marginal ∫ p(y_s|z) N(z;0,I) dz (non-conjugate) is computed by Laplace:
# find the conditional mode ẑ by Fisher scoring (expected Hessian ⇒ Λ'WΛ + I
# is always SPD), then  log p(y_s) ≈ ℓ(ẑ) − ½ẑ'ẑ − ½ logdet(Λ'WΛ + I).
#
# Each family provides, dispatched on its type:
#   _clamp_mu(family, μ)              domain-safe μ
#   _glm_score(family, μ, n, me, y)   ∂ℓ/∂η contribution (score)
#   _glm_weight(family, μ, n, me)     Fisher information wrt η (≥ 0)
#   _glm_logpdf(family, μ, n, y)      conditional log-density
# (see families/binomial.jl, families/poisson.jl).

# η clamp is family-agnostic; μ clamp dispatches on the family.
const _ETA_CLAMP = 30.0
_clamp_eta(η) = clamp(η, -_ETA_CLAMP, _ETA_CLAMP)
# Link-aware clamp (#1154): under the identity link η is the mean itself, so a ±30 cap
# silently truncates any response of order 30 or more. Overflow protection is only
# needed for exp-type inverse links.
_clamp_eta(::IdentityLink, η) = η
_clamp_eta(::Link, η) = _clamp_eta(η)

# The Laplace core's μ clamp, with the link in hand. A family may skip the clamp for a link
# whose μ cannot leave the domain once η is clamped (Binomial logit).
_clamp_mu(family, μ, ::Link) = _clamp_mu(family, μ)

# log det of the K×K Laplace curvature `Λ'WΛ + I`. With K = 0 the matrix is 0×0 and its log
# det is 0, but Julia 1.12's `logdet(::Symmetric)` throws on an empty matrix (1.10 returns
# 0.0); the fitters' `catch` then turned every K = 0 evaluation into the failure sentinel.
_laplace_logdet(A::AbstractMatrix) = size(A, 1) == 0 ? zero(eltype(A)) : logdet(A)

# η-clamp plateau (#553, #869). Once β_t plus its additive η term is above `_ETA_CLAMP`, a
# log-link objective is exactly flat in β_t (μ is capped at e^30), so a gradient test can
# fire there and report `converged = true` far below the optimum. Two tools, used together:
#   * `_eta_above_clamp` in the objective: return the failure sentinel above the cap, so the
#     line search backtracks instead of settling on the plateau;
#   * `_eta_cap_contact` at the verdict: a fit that ends at (or within the finite-difference
#     step of) the cap is not converged. A backtracking line search can stall on a zero step
#     at the sentinel wall, which Optim reports as converged (x_abstol = 0).
# Upper end only: an all-zero species legitimately heads to the lower cap. The guard is for
# log links (`_eta_cap_guarded`): under logit the upper cap can be a genuine limit.
# `offset` is `nothing` or a p×n matrix of everything added to β (user offset, Xγ, X_lv
# mean); only observed cells with a finite value count, because an unobserved cell may hold
# NaN or ±Inf (`_check_offset_observed`).
_eta_cap_guarded(::Link) = false
_eta_cap_guarded(::LogLink) = true

function _eta_offset_max(offset, t::Integer; mask = nothing)
    offset === nothing && return 0.0
    hi = -Inf
    @inbounds for s in axes(offset, 2)
        (mask === nothing || mask[t, s]) || continue
        o = offset[t, s]
        isfinite(o) && (hi = max(hi, o))
    end
    return hi
end

function _eta_above_clamp(β::AbstractVector, offset; mask = nothing, slack::Real = 0.0)
    @inbounds for t in eachindex(β)
        β[t] + _eta_offset_max(offset, t; mask = mask) > _ETA_CLAMP - slack && return true
    end
    return false
end

# The contact band must exceed the finite-difference step at β_t (cbrt(eps)·|β_t|).
_eta_contact_slack(b::Real) = max(1e-2, 10 * cbrt(eps(Float64)) * max(abs(b), 1.0))

function _eta_cap_contact(β::AbstractVector, offset; mask = nothing)
    @inbounds for t in eachindex(β)
        β[t] + _eta_offset_max(offset, t; mask = mask) >= _ETA_CLAMP - _eta_contact_slack(β[t]) &&
            return true
    end
    return false
end

# `converged` after the contact check; warns once when the check overturns it.
function _eta_cap_verdict(conv::Bool, link::Link, β::AbstractVector, offset; mask = nothing,
                          caller::AbstractString = "fit")
    (conv && _eta_cap_guarded(link) && _eta_cap_contact(β, offset; mask = mask)) || return conv
    @warn "$caller: an intercept ended at the η clamp (β + offset ≈ $(_ETA_CLAMP), a mean of about 1e13), where the objective is flat; converged is false. Rescale the response or the offset if the data really sit there." maxlog = 1
    return false
end

# #874: a user `β_init` entry with β_t + offset above the cap starts on the sentinel above,
# where the optimiser cannot move. Replace each such entry by the default warm start (the
# row mean of the link-scale data `Zemp`, bit-identical to `β_init = nothing`) and warn.
# Not projected onto the cap: at 29 the count objectives already sit at failure-scale
# values (n·e^29 > 1e12). A default that is itself past the cap (data on a 1e14 scale)
# still ends at the sentinel, which is the right outcome there. `guarded` is the fitter's
# objective guard (`_eta_cap_guarded(link)`); a wrong-length `β0` is left to the fitter.
function _rescue_beta_init(β0::AbstractVector, Zemp::AbstractMatrix, offset; mask = nothing,
                           guarded::Bool = true, caller::AbstractString = "fit")
    (guarded && length(β0) == size(Zemp, 1)) || return β0
    bad = [t for t in eachindex(β0) if β0[t] + _eta_offset_max(offset, t; mask = mask) > _ETA_CLAMP]
    isempty(bad) && return β0
    β0[bad] = (vec(sum(Zemp; dims = 2)) ./ size(Zemp, 2))[bad]
    @warn "$caller: β_init puts the intercept of species $bad above the η clamp ($(_ETA_CLAMP)), where the objective is flat; using the default warm start for those entries."
    return β0
end

# Robust linear solve: returns `nothing` if the factorization is singular or
# fails, so the inner Newton can stop gracefully. A = Λ'WΛ + I is SPD by
# construction but can be numerically singular when the Fisher weights blow up
# (huge μ at the η clamp — e.g. a Poisson rate driven to exp(30)).
# `InterruptException` (Ctrl-C) is rethrown, not turned into a graceful stop.
_safe_solve(A, b) = try
    A \ b
catch e
    e isa InterruptException && rethrow()
    nothing
end

_laplace_mode_should_backtrack(family) = false
_laplace_mode_should_backtrack(family::Union{
    Poisson, Binomial, NegativeBinomial, Beta, Gamma, Exponential,
}) = true
# NB1, TweedieED, StudentTFamily and others opt in in their own family files
# (they are defined AFTER this one in the include order; 2026-08-27 audit rider:
# the grouped solver's backtrack gate silently no-opped for them).

# The backtracking merit is the per-site log posterior, and only DIFFERENCES of
# it are compared (q1 >= q0), so a family may drop terms of its log-density that
# do not depend on μ. TweedieED does (#623): its series normaliser c(y, φ) is
# the expensive part and is constant in μ. Default: the full log-density, so
# every other family's search is bit-identical.
_laplace_mode_merit_term(family, μ, n, y) = _glm_logpdf(family, μ, n, y)

# Link-aware hooks for the mode search only. They default to the μ-based pieces above and
# below, so every family that does not opt in is bit-identical. Binomial with a probit or
# cloglog link opts in (families/binomial.jl): once μ is pinned at the `_clamp_mu` bound the
# μ-based score and log-density are flat or wrong (1 - μ rounds to 0 while the exact tail
# probability is still 1e-19 and smaller), which stalled the mode search far from the mode.
_laplace_mode_merit_term_eta(family, μ, n, y, link, η) = _laplace_mode_merit_term(family, μ, n, y)
_glm_score_eta(family, μ, n, me, y, link, η) = _glm_score(family, μ, n, me, y)
# The log-density summed into the final Laplace value, link-aware for the same reason. Default:
# the μ-based `_glm_logpdf`, so every family that does not opt in is bit-identical.
_glm_logpdf_eta(family, μ, n, y, link, η) = _glm_logpdf(family, μ, n, y)

# Robust step control, for families whose log joint in z need not be concave
# (StudentTFamily, #623). Two changes, both only for families that opt in:
# (1) small steps (norm(Δ) <= 1e-3 (1 + norm(z))) no longer skip the line search.
#     Student-t's Fisher weight is (ν+3)/ν times smaller than the observed
#     curvature near the mode, so for ν < 3 even small steps overshoot by more
#     than a factor of 2 and the unchecked search settles into a period-2 cycle.
# (2) an accepted full step is extrapolated (doubled while the log posterior keeps
#     rising, at most 2^10). Residuals beyond σ√ν make the joint non-concave, and
#     there the search crawled along a flat ridge: on the #623 fixture one site's
#     log joint was still 1.9 below its mode after the default 100 iterations.
_laplace_mode_robust(family) = false

# A family whose log joint in z can have more than one peak may search again from
# other starting points and keep the highest peak (#626, StudentTFamily). Default:
# return the mode found, so every other family is unchanged.
_laplace_mode_alt_starts(family, z, y, n, Λ, β, link; kwargs...) = z

# Weight of the mode-search Newton step. Default: the Fisher weight, so the search
# is unchanged for every family that does not override it. TweedieED/log and
# StudentTFamily/identity use max(observed, Fisher) (#623), as the Beta grouped
# kernel does (#503): the observed curvature makes the step a true Newton step near
# the mode (quadratic, not linear, convergence), and taking the larger of the two
# never lengthens a step beyond the Fisher one. Measured on the #623 fixtures with
# the Fisher weight and backtracking only: Student-t sites still needed more than
# 100 iterations (|grad| up to 1.03 at the cap), and one Tweedie site stalled at
# |grad| = 1e-2 after 10,000.
_laplace_mode_step_weight(family, μ, n, me, y, link, η) = _glm_weight(family, μ, n, me)

function _laplace_mode_logpost(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, β::AbstractVector, link::Link, z::AbstractVector;
        mask = nothing, offset = nothing, weights = nothing, link_clamp::Bool = true)
    p = size(Λ, 1)
    off = offset === nothing ? false : offset
    η = _clamp_eta.(Ref(link), β .+ off .+ Λ * z)
    # `link_clamp = false`: the caller takes its score and value from the two-argument
    # `_clamp_mu` (covariates.jl), so under logit the merit must use that clamp as well.
    plain = !link_clamp && link isa LogitLink
    μ = plain ? _clamp_mu.(Ref(family), linkinv.(Ref(link), η)) :
                _clamp_mu.(Ref(family), linkinv.(Ref(link), η), Ref(link))
    term(t) = plain ? _laplace_mode_merit_term(family, μ[t], n[t], y[t]) :
                      _laplace_mode_merit_term_eta(family, μ[t], n[t], y[t], link, η[t])
    q = -0.5 * dot(z, z)
    if weights === nothing
        @inbounds for t in 1:p
            (mask === nothing || mask[t]) || continue
            q += term(t)
        end
    else
        # Observation weights (see `_laplace_mode`): each cell's term scaled by its weight; a
        # zero-weight cell contributes nothing, like a masked one.
        @inbounds for t in 1:p
            (mask === nothing || mask[t]) || continue
            iszero(weights[t]) && continue
            q += weights[t] * term(t)
        end
    end
    return q
end

# R3 workspace (core070 perf repair): the nine buffers `_laplace_mode` needs
# (Λz, η, μ, me, s, W, WΛ, Amat, g) were allocated fresh on EVERY call — one call
# per site per objective/gradient evaluation, measured at 543MB churn for a single
# p=50 gradient (docs/dev-log/core070/poisson-perf-diagnosis.md). `LaplaceModeWorkspace`
# lets a caller that loops over many sites at a FIXED (p, K, T) — e.g. the per-site
# loop inside `marginal_loglik_laplace`/`laplace_loglik_site`, or the R2 mode-hoist
# loop in `poisson_laplace_grad` — allocate the buffers ONCE and reuse them across
# sites. `_laplace_mode` still allocates internally when `ws === nothing` (the
# default) or when its element type/shape doesn't match, so every OTHER call site
# (postfit.jl, cv.jl, the AGHQ/mixed/grouped-dispersion families, …) is unaffected —
# this is purely opt-in. Only the CONCRETE (Float64-ish) solve is ever expected to
# reuse a workspace; a `Dual`-typed call simply falls through to fresh allocation.
"""
    LaplaceModeWorkspace{T}

Reusable buffers for [`_laplace_mode`](@ref) at a fixed `(p, K)` and element type
`T`, avoiding the per-call allocation of its nine internal arrays when the SAME
caller invokes it many times in a row (e.g. once per site in a marginal-likelihood
or gradient loop). Construct with `LaplaceModeWorkspace(T, p, K)` and pass as the
`ws` keyword; a size/type mismatch is ignored (falls back to fresh allocation), so
passing the wrong workspace is safe, just non-optimal.
"""
struct LaplaceModeWorkspace{T}
    Λz::Vector{T}
    η::Vector{T}
    μ::Vector{T}
    me::Vector{T}
    s::Vector{T}
    W::Vector{T}
    WΛ::Matrix{T}
    Amat::Matrix{T}
    g::Vector{T}
end

LaplaceModeWorkspace(::Type{T}, p::Integer, K::Integer) where {T} =
    LaplaceModeWorkspace{T}(Vector{T}(undef, p), Vector{T}(undef, p), Vector{T}(undef, p),
                            Vector{T}(undef, p), Vector{T}(undef, p), Vector{T}(undef, p),
                            Matrix{T}(undef, p, K), Matrix{T}(undef, K, K), Vector{T}(undef, K))

# Inner Laplace mode-finder (Fisher-scoring Newton). Returns the conditional mode
# ẑ (length K) for one site. Shared across families and by getLV (src/postfit.jl).
# `mask` (length-p Bool, or `nothing` = all observed) drops missing responses: a
# masked entry contributes zero score and zero Fisher weight, so it neither pulls
# the mode nor enters the Hessian — exactly the marginal over the observed cells.
# `ws` (optional `LaplaceModeWorkspace`, R3 core070): reuse pre-allocated buffers
# instead of allocating fresh ones; ignored (fresh allocation) on any type/size
# mismatch, so it is always safe to pass.
# `weights` (length-p non-negative reals, or `nothing`): observation weights, the
# continuous form of `mask`. A cell of weight w contributes w × its score, w × its
# Fisher weight and w × its log-density, i.e. its conditional log-density is
# multiplied by w, which is gllvmTMB's `weights_i` (row NLL × weight, src/gllvmTMB.cpp;
# TMB's Laplace differentiates that weighted joint, so the curvature is weighted too).
# A zero weight drops the cell exactly like `mask`. `nothing` takes the unweighted
# statements unchanged (no multiplication by 1.0), so unweighted results are
# bit-identical (test/test_weights_byte_identity.jl).
function _laplace_mode(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, β::AbstractVector, link::Link;
        mask = nothing, offset = nothing, weights = nothing, maxiter::Integer = 100, tol::Real = 1e-9,
        ws = nothing, z0 = nothing, alt_starts::Bool = true, link_clamp::Bool = true)
    p = size(Λ, 1)
    K = size(Λ, 2)
    off = offset === nothing ? false : offset    # additive identity ⇒ no-offset path unchanged
    T = promote_type(Base.nonmissingtype(eltype(y)), eltype(n), eltype(Λ), eltype(β))
    offset === nothing || (T = promote_type(T, Base.nonmissingtype(eltype(offset))))
    z0 === nothing || (T = promote_type(T, eltype(z0)))
    z = z0 === nothing ? zeros(T, K) : convert(Vector{T}, collect(z0))
    # Per-call buffers, reused across Newton iterations. Each is written in place
    # with the SAME broadcast / BLAS expression as the allocating version, so the
    # computed values and FP-operation order are bit-identical.
    Λz, η, μ, me, s, W, WΛ, Amat, g =
        if ws isa LaplaceModeWorkspace{T} && length(ws.Λz) == p && length(ws.g) == K
            ws.Λz, ws.η, ws.μ, ws.me, ws.s, ws.W, ws.WΛ, ws.Amat, ws.g
        else
            Vector{T}(undef, p), Vector{T}(undef, p), Vector{T}(undef, p),
            Vector{T}(undef, p), Vector{T}(undef, p), Vector{T}(undef, p),
            Matrix{T}(undef, p, K), Matrix{T}(undef, K, K), Vector{T}(undef, K)
        end
    plain = !link_clamp && link isa LogitLink   # see `_laplace_mode_logpost`
    restarted = false
    converged = false
    for _ in 1:maxiter
        mul!(Λz, Λ, z)
        η  .= _clamp_eta.(Ref(link), β .+ off .+ Λz)
        if plain
            μ .= _clamp_mu.(Ref(family), linkinv.(Ref(link), η))
        else
            μ .= _clamp_mu.(Ref(family), linkinv.(Ref(link), η), Ref(link))
        end
        me .= mu_eta.(Ref(link), η)
        if plain
            s .= _glm_score.(Ref(family), μ, n, me, y)
        else
            s .= _glm_score_eta.(Ref(family), μ, n, me, y, Ref(link), η)
        end
        W  .= _laplace_mode_step_weight.(Ref(family), μ, n, me, y, Ref(link), η)
        if mask !== nothing
            s .= ifelse.(mask, s, zero(T))        # masked ⇒ no contribution (NaN safe)
            W .= ifelse.(mask, W, zero(T))
        end
        if weights !== nothing                # weighted cell ⇒ w × score, w × weight
            s .= ifelse.(iszero.(weights), zero(T), weights .* s)
            W .= ifelse.(iszero.(weights), zero(T), weights .* W)
        end
        WΛ .= W .* Λ                          # = W .* Λ (p×K)
        mul!(Amat, Λ', WΛ)                     # = Λ' * (W .* Λ)
        @inbounds for d in 1:K
            Amat[d, d] += one(T)              # + I (adds 1 to each diagonal entry)
        end
        A  = Symmetric(Amat)
        mul!(g, Λ', s)                         # = Λ' * s
        g .= g .- z                           # rhs = Λ's − z
        Δ  = _safe_solve(A, g)
        if Δ === nothing || !all(isfinite, Δ)
            if !restarted
                fill!(z, zero(T))
                restarted = true
                continue
            end
            break
        end

        step_taken = 1.0
        robust = _laplace_mode_robust(family)
        small = norm(Δ) <= 1e-3 * (1 + norm(z))
        if !robust && small
            z = z .+ Δ
        elseif !_laplace_mode_should_backtrack(family)
            z = z .+ Δ
        else
            q0 = _laplace_mode_logpost(family, y, n, Λ, β, link, z;
                                       mask = mask, offset = offset, weights = weights,
                                       link_clamp = link_clamp)
            if isfinite(q0)
                accepted = false
                step = 1.0
                # Robust families check small steps too, but a change at rounding
                # level must not reject the final polishing steps (the #612
                # lesson): rejecting them left the mode short and moved the
                # Student-t marginal's FD-vs-AD gradient gap from 8e-9 to 5e-5.
                slack = robust && small ? 1e-10 * (1 + abs(q0)) : zero(q0)
                @inbounds for _half in 1:30
                    ztrial = z .+ step .* Δ
                    q1 = _laplace_mode_logpost(family, y, n, Λ, β, link, ztrial;
                                               mask = mask, offset = offset, weights = weights,
                                               link_clamp = link_clamp)
                    if isfinite(q1) && q1 >= q0 - slack
                        z = ztrial
                        step_taken = step
                        accepted = true
                        # A doubling is kept only when it gains more than rounding
                        # level. At convergence doubling a Newton step gains nothing,
                        # and keeping it on rounding noise would hand ForwardDiff
                        # z + 2Δ instead of z + Δ (the marginal's AD-vs-FD gap rose
                        # from 8e-9 to 6.6e-7). Along a non-concave ridge the gain is
                        # real, and small steps must extrapolate there too.
                        if robust && step == 1.0
                            @inbounds for _dbl in 1:10
                                zx = z .+ step_taken .* Δ   # z + 2^k Δ from the start
                                qx = _laplace_mode_logpost(family, y, n, Λ, β, link, zx;
                                                           mask = mask, offset = offset, weights = weights,
                                                           link_clamp = link_clamp)
                                (isfinite(qx) && qx > q1 + 1e-10 * (1 + abs(q1))) || break
                                z = zx; q1 = qx; step_taken *= 2
                            end
                        end
                        break
                    end
                    step *= 0.5
                end
                accepted || break
            else
                z = z .+ Δ
            end
        end
        if step_taken * maximum(abs, Δ) < tol
            # A halved step can pass this test with the Newton step itself far from zero.
            converged = maximum(abs, Δ) < tol
            break
        end
    end
    if !converged && _laplace_mode_should_backtrack(family) && !_laplace_mode_robust(family)
        z = _laplace_mode_rescue(family, y, n, Λ, β, link, z;
                                 mask = mask, offset = offset, weights = weights,
                                 maxiter = maxiter, tol = tol)
    end
    alt_starts || return z
    # The weighted call passes `weights` on, so a family whose alternative-start search
    # does not take weights fails loudly instead of searching an unweighted objective.
    weights === nothing ||
        return _laplace_mode_alt_starts(family, z, y, n, Λ, β, link;
                                        mask = mask, offset = offset, weights = weights,
                                        maxiter = maxiter, tol = tol)
    return _laplace_mode_alt_starts(family, z, y, n, Λ, β, link;
                                    mask = mask, offset = offset, maxiter = maxiter, tol = tol)
end

# Second stage of `_laplace_mode`, entered only when the Fisher-scoring search above ended
# without a Newton step below `tol`. That search stops off the mode in two ways:
#   * the iteration cap: where the observed curvature is far below the Fisher weight the
#     Fisher step is too short and the search crawls (NB2 with a mean far above the count);
#   * a small-step cycle: steps with norm(Δ) <= 1e-3 (1 + norm(z)) are taken unchecked, and
#     where the observed curvature is more than twice the Fisher weight (Gamma or Exponential
#     with y > 2μ, NB2 with r + y > 2(r + μ)) each such step overshoots past the mode by more
#     than it started with, so the search never gets inside that radius.
# `laplace_loglik_site` then evaluated the Laplace value at a point that is not the mode.
# Here: Newton steps with the observed curvature of every cell where that is positive (the
# Fisher weight elsewhere, so the matrix stays positive definite), every step checked against
# the log posterior, and the search ends on the Newton step itself. Sites the first stage
# already solved never reach this, so their modes are unchanged bit for bit. The start is
# the better of the first stage's end point and z = 0.
# The first stage can end at a point where the log density itself cannot be evaluated (a
# Beta shape that underflowed to 0 throws a DomainError), a point it never evaluated. An
# evaluation that throws counts as -Inf here and a Newton step that cannot be built ends the
# search, so this stage raises nothing the first stage did not: the worst case is the first
# stage's own answer.
function _laplace_mode_rescue(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, β::AbstractVector, link::Link, z::AbstractVector;
        mask = nothing, offset = nothing, weights = nothing, maxiter::Integer = 200,
        tol::Real = 1e-9)
    p = size(Λ, 1)
    off = offset === nothing ? false : offset
    logpost(zz) = try
        _laplace_mode_logpost(family, y, n, Λ, β, link, zz;
                              mask = mask, offset = offset, weights = weights)
    catch err
        err isa InterruptException && rethrow()
        -Inf
    end
    q0 = logpost(z)
    z00 = zero(z)
    q00 = logpost(z00)
    if isfinite(q00) && !(isfinite(q0) && q0 >= q00)
        z, q0 = z00, q00
    end
    isfinite(q0) || return z
    function newton_step(zc)
        η  = _clamp_eta.(β .+ off .+ Λ * zc)
        μ  = _clamp_mu.(Ref(family), linkinv.(Ref(link), η))
        me = mu_eta.(Ref(link), η)
        s  = _glm_score.(Ref(family), μ, n, me, y)
        W  = _glm_weight.(Ref(family), μ, n, me)
        @inbounds for t in 1:p
            # a masked or zero-weight cell holds a placeholder response: not read
            (mask === nothing || mask[t]) || continue
            (weights === nothing || !iszero(weights[t])) || continue
            wo = _glm_obs_weight(family, μ[t], n[t], me[t], y[t], link, η[t])
            (isfinite(wo) && wo > zero(wo)) && (W[t] = wo)
        end
        if mask !== nothing
            s = ifelse.(mask, s, zero(eltype(s)))
            W = ifelse.(mask, W, zero(eltype(W)))
        end
        if weights !== nothing
            s = ifelse.(iszero.(weights), zero(eltype(s)), weights .* s)
            W = ifelse.(iszero.(weights), zero(eltype(W)), weights .* W)
        end
        return _safe_solve(Symmetric(Λ' * (W .* Λ) + I), Λ' * s .- zc)
    end
    for _ in 1:maxiter
        Δ = try
            newton_step(z)
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        (Δ === nothing || !all(isfinite, Δ)) && break
        slack = 1e-12 * (1 + abs(q0))     # rounding must not reject the last polishing steps
        step = 1.0
        accepted = false
        for _half in 1:40
            ztrial = z .+ step .* Δ
            q1 = logpost(ztrial)
            if isfinite(q1) && q1 >= q0 - slack
                z, q0 = ztrial, q1
                accepted = true
                break
            end
            step *= 0.5
        end
        accepted || break
        maximum(abs, Δ) < tol && break
    end
    return z
end

# ===========================================================================
# Curvature role separation (2026-08-25).
#
# `_glm_weight` (documented at the top of this file) is the FISHER (expected)
# information wrt η. It plays TWO roles here, and they have different
# requirements:
#
#   (a) the Fisher-scoring MODE SEARCH (`_laplace_mode`) — expected information
#       is correct here. It solves the same score equation, so the mode is
#       unchanged, and W ≥ 0 keeps Λ'WΛ + I SPD inside Newton.
#   (b) the marginal's LOG-DET — this must be the OBSERVED curvature
#       −∂²ℓ/∂η² to match TMB, which obtains it structurally because
#       `MakeADFun(..., random=)` differentiates the coded joint nll and so
#       never faces this choice.
#
# Conflating the two is a confirmed fault class (see
# `docs/dev-log/plans/2026-08-25-laplace-structural-design.md`).
#
# SCOPE, STATED HONESTLY: this selector reaches THIS kernel only. Other kernels
# build their own Λ'WΛ + I and their own logdet — `grouped_dispersion.jl`,
# `covariates.jl`, `quadratic.jl`, `mixed.jl`, `spde_latent.jl`,
# `aghq_grid.jl`, `phylo_glm.jl`, the `phylo_*_xlv.jl` family, and
# `coevolution_glm.jl`. It is NOT an anti-recurrence guarantee, and must not be
# described as closing the class.

"""
    _glm_weight_matches_observed(family, link) -> Bool

`true` when the existing `_glm_weight` slot already yields the correct log-det
curvature at this `(family, link)` — either because observed ≡ Fisher pointwise
(canonical link, y-free curvature) or because the slot is hand-coded observed.

Trait-true families take the branch containing the UNTOUCHED original code, so
they are bit-for-bit identical under either `hessian` setting. Each family
declares its own method in its own file (this file is included first).
"""
_glm_weight_matches_observed(family, link::Link) = false

"""
    _default_hessian(family, link) -> Symbol

Which curvature the log-det uses when the caller does not choose.

The generic fallback is `:fisher`, but NB2, NB1, Gamma, Beta/logit, Tweedie,
Exponential, truncated NB2, Student-t and Binomial with probit or cloglog
override it to `:observed` (TMB's choice). Changing a family's default must land
together with the coupled analytic-gradient paths in `src/laplace_grad.jl`;
otherwise those gradients stop being the gradient of the objective and degrade
SILENTLY rather than erroring.
"""
_default_hessian(family, link::Link) = :fisher

"""
    _glm_obs_weight(family, μ, n, me, y, link, η) -> −∂²ℓ(y|η)/∂η²

Observed conditional curvature wrt the linear predictor at one cell — the
log-det weight TMB's Laplace uses.

**May be NEGATIVE** (Student-t for |r| > σ√ν; GP-1 where `1 + 2αy − αμ < 0`).
That is not an error: the positive-definiteness guard belongs at the
`Λ'WΛ + I` assembly, never here. Do NOT clamp this to zero — `ordinal.jl`'s
`max(·, 0)` is safe only for log-concave links and would silently diverge from
TMB elsewhere.

Default: nested `ForwardDiff` through the CODED conditional log-density, μ-clamp
included — i.e. the derivative of the function the objective actually sums,
which is TMB's semantics (it differentiates its coded nll, guards and all).

CONVENTION NOTE: where `_clamp_mu` binds, this returns the derivative of the
clamped composition (zero in the saturated region), whereas a hand-derived
analytic override evaluates the unclamped formula at the clamped μ. The two
therefore differ AT THE CLAMP BOUNDARY and agree in the interior. This is a
deliberate choice — the fallback is faithful to the coded objective — so any
override-vs-fallback gate test must be restricted to interior cells.
"""
function _glm_obs_weight(family, μ, n, me, y, link::Link, η)
    f = ηv -> _glm_logpdf(family, _clamp_mu(family, linkinv(link, ηv)), n, y)
    g = ηv -> ForwardDiff.derivative(f, ηv)
    return -ForwardDiff.derivative(g, η)
end

"""
    laplace_loglik_site(family, y, n, Λ, β, link; mask=nothing, maxiter=100, tol=1e-9) -> Float64

Laplace-approximated log-marginal for one site of a non-Gaussian GLLVM. `family`
is a `Distributions` family marker (e.g. `Binomial()`, `Poisson()`); `y`, `n` are
the response and trial counts (length p; `n` is ignored by families without
trials); `Λ` p×K; `β` length-p; `link` a `Link`. `mask` (length-p Bool, or
`nothing`) marks observed responses — masked-out (missing) entries are dropped from
the score, the Hessian weight, and the log-density sum. `weights` (length-p
non-negative reals, or `nothing`) multiplies each observed cell's score, Hessian
weight and log-density by its weight (observation weights; see `_laplace_mode`). Returns
`ℓ(ẑ) − ½ẑ'ẑ − ½logdet(Λ'WΛ + I)`.
"""
function laplace_loglik_site(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, β::AbstractVector, link::Link;
        mask = nothing, offset = nothing, weights = nothing,
        hessian::Symbol = _default_hessian(family, link),
        maxiter::Integer = 100, tol::Real = 1e-9, ws = nothing, z_precomputed = nothing)
    (hessian === :fisher || hessian === :observed) || throw(ArgumentError(
        "hessian must be :fisher or :observed; got :$hessian"))
    p = size(Λ, 1)
    K = size(Λ, 2)
    off = offset === nothing ? false : offset
    # R8 (shared mode solve, S6 item 1): `z_precomputed` (length K), when given,
    # skips the Newton mode-finder here — the caller (e.g. `fg!` in
    # `_fit_poisson_gllvm_laplace`) already solved it at this θ for the
    # gradient path and hands the SAME concrete mode to the value path,
    # instead of each path solving its own copy of the identical fixed point.
    # A length mismatch falls back to solving fresh (never silently wrong).
    z  = if z_precomputed !== nothing && length(z_precomputed) == K
        z_precomputed
    else
        _laplace_mode(family, y, n, Λ, β, link;
                     mask = mask, offset = offset, weights = weights,
                     maxiter = maxiter, tol = tol, ws = ws)
    end
    # Per-call buffers (written in place with the SAME broadcast / BLAS expressions
    # as before ⇒ bit-identical values and FP-operation order).
    Λz = Λ * z                                # Λ*z (one-shot; result reused below)
    η  = _clamp_eta.(Ref(link), β .+ off .+ Λz)         # clamped linear predictor
    μ  = _clamp_mu.(Ref(family), linkinv.(Ref(link), η), Ref(link))  # clamped mean
    me = mu_eta.(Ref(link), η)                # dμ/dη
    # Role (b): the log-det weight. The `:fisher` arm is the ORIGINAL expression,
    # verbatim, so the default path is bit-for-bit unchanged. Trait-true families
    # take it under `:observed` too, because there the two coincide pointwise.
    W  = if hessian === :fisher || _glm_weight_matches_observed(family, link)
        _glm_weight.(Ref(family), μ, n, me)  # Fisher weight wrt η
    else
        # Masked cells carry a PLACEHOLDER response. `_glm_weight` never reads
        # `y`, so placeholders were harmless; the observed weight DOES read it,
        # so it must not be evaluated there — a placeholder can make
        # `_glm_logpdf` throw outright (y = 0 for a zero-truncated family,
        # a non-integral value under `Int(y)`), which masking W afterwards
        # cannot undo. This honours the docstring promise below that the value
        # is invariant to whatever sits in the masked cells of `Y`.
        [(mask === nothing || mask[t]) ?
            _glm_obs_weight(family, μ[t], n[t], me[t], y[t], link, η[t]) : 0.0
         for t in 1:p]
    end
    if mask !== nothing
        W = ifelse.(mask, W, 0.0)
    end
    if weights !== nothing                    # weighted curvature (see `_laplace_mode`)
        W = ifelse.(iszero.(weights), 0.0, weights .* W)
    end
    WΛ = W .* Λ                               # = W .* Λ (p×K)
    Amat = Λ' * WΛ                            # = Λ' * (W .* Λ) (K×K)
    @inbounds for d in 1:K
        Amat[d, d] += 1.0                     # + I (adds 1.0 to each diagonal entry)
    end
    A  = Symmetric(Amat)
    ℓ = 0.0
    if weights === nothing
        @inbounds for t in 1:p
            (mask === nothing || mask[t]) || continue
            ℓ += _glm_logpdf_eta(family, μ[t], n[t], y[t], link, η[t])
        end
    else
        @inbounds for t in 1:p
            (mask === nothing || mask[t]) || continue
            iszero(weights[t]) && continue
            ℓ += weights[t] * _glm_logpdf_eta(family, μ[t], n[t], y[t], link, η[t])
        end
    end
    # PD guard, keyed on the WEIGHT'S SIGN — not on the selector and not on the
    # trait. `A = Λ'WΛ + I` is SPD by construction whenever every `W ≥ 0`, so
    # the factorisation is needed only when a negative weight is actually
    # present. Keying on the sign is both cheaper (the common path skips it
    # entirely) and strictly more correct than keying on a proxy: it fires on
    # the real condition however the weight was produced.
    #
    # Observed curvature is genuinely negative for Beta, Student-t and GP-1
    # (measured, not assumed) — so this is load-bearing, not defensive. The
    # guard lives HERE, at the assembly, never as a clamp on the weight:
    # `ordinal.jl`'s `max(·, 0)` is safe only for log-concave links and would
    # silently diverge from TMB elsewhere.
    #
    # `-Inf` is returned via `oftype(ℓ, …)` so the value carries the caller's
    # numeric type: fitters run ForwardDiff OVER this objective, and a raw
    # `Float64` returned into a `Dual` context is a type error waiting to
    # happen.
    if any(w -> w < zero(w), W)
        F = cholesky(A; check = false)
        issuccess(F) || return oftype(ℓ, -Inf)
    end
    return ℓ - 0.5 * dot(z, z) - 0.5 * _laplace_logdet(A)
end

# Shape check for `marginal_loglik_laplace`. The site loop below takes column views
# under `@inbounds`, so an `N`, `mask`, `offset` or `weights` with fewer columns than `Y`
# (or a short `zs`) was read past its end: the value returned was garbage, with no error,
# and a short `zs` could end the session with a segmentation fault. One with fewer rows
# was read past the end of each column (`mask`, `weights`) or stretched over the traits
# by broadcasting (`N`, `offset`, a length-1 `β`), and extra columns were ignored. Each
# argument must have the shape the docstring gives it.
function _laplace_check_shapes(Y::AbstractMatrix, N::AbstractMatrix, Λ::AbstractMatrix,
        β::AbstractVector, mask, offset, weights, zs)
    p, n = size(Y)
    size(N) == (p, n) || throw(DimensionMismatch(
        "marginal_loglik_laplace: N is $(size(N)); Y is $(size(Y)). `N` must have the shape of Y."))
    size(Λ, 1) == p || throw(DimensionMismatch(
        "marginal_loglik_laplace: Λ has $(size(Λ, 1)) rows; Y has $p (one row of Λ per trait)."))
    length(β) == p || throw(DimensionMismatch(
        "marginal_loglik_laplace: β has length $(length(β)); Y has $p rows (one intercept per trait)."))
    for (name, a) in (("mask", mask), ("offset", offset), ("weights", weights))
        a === nothing && continue
        (a isa AbstractMatrix && size(a) == (p, n)) || throw(DimensionMismatch(
            "marginal_loglik_laplace: $name is $(size(a)); Y is $(size(Y)). " *
            "`$name` must have the shape of Y (traits × units)."))
    end
    if zs !== nothing
        length(zs) == n || throw(DimensionMismatch(
            "marginal_loglik_laplace: zs has $(length(zs)) entries; Y has $n columns (one mode per site)."))
    end
    return nothing
end

"""
    marginal_loglik_laplace(family, Y, N, Λ, β, link; mask=nothing, offset=nothing, kwargs...) -> Float64

Total Laplace log-marginal over the `n` sites (columns) of a non-Gaussian GLLVM.
`Y`, `N` are p×n response and trial-count matrices. `mask` (p×n Bool, or `nothing`)
marks observed cells — missing responses (`mask` false) are dropped per site, so the
marginal is over the observed entries only (gllvm-style NA handling). The value is
invariant to whatever placeholder sits in the masked cells of `Y`.

`offset` (p×n, or `nothing`) is a known additive term in the linear predictor
`η = β + offset + Λz` (e.g. log-exposure/effort/area for counts). A constant
per-species offset is equivalent to shifting that species' intercept (the
offset-absorption identity), which serves as the exact verification anchor.

`weights` (p×n non-negative reals, or `nothing`) are observation weights: each
observed cell's conditional log-density is multiplied by its weight inside the Laplace
marginal over `z` (gllvmTMB's `weights`); a zero weight drops the cell like `mask`.
With `K = 0` the marginal has no latent term, so integer weights act like frequency
weights on a duplicated design and a constant weight scales the returned log-likelihood by
that constant. With `K ≥ 1` they are not frequency weights, and a constant weight does not
scale the marginal by that constant. Weights at masked cells are set to zero before use, so
any value there (including `NaN`) leaves the marginal unchanged. A negative or non-finite
weight at an observed cell is an `ArgumentError`. `nothing` is the unweighted marginal, bit
for bit.

`zs` (optional `Vector` of length-K per-site modes, R8 shared mode solve): when
given, threads `zs[i]` into site `i` as `laplace_loglik_site`'s `z_precomputed`,
skipping that site's own Newton mode solve — see `laplace_loglik_site`.

`N`, `mask`, `offset` and `weights` must each be p×n like `Y`, `Λ` must have p rows,
`β` length p and `zs` length n; any other shape throws a `DimensionMismatch`.
"""
function marginal_loglik_laplace(family, Y::AbstractMatrix, N::AbstractMatrix,
        Λ::AbstractMatrix, β::AbstractVector, link::Link;
        mask = nothing, offset = nothing, weights = nothing, zs = nothing, kwargs...)
    _laplace_check_shapes(Y, N, Λ, β, mask, offset, weights, zs)
    # A masked cell contributes nothing, but `0 * NaN` is NaN in the weighted curvature,
    # so the weight is zeroed there first (the unweighted path is untouched).
    if weights !== nothing && mask !== nothing
        weights = ifelse.(mask, weights, zero(eltype(weights)))
    end
    weights === nothing || _laplace_check_weight_values(weights)
    acc = 0.0
    @inbounds for i in axes(Y, 2)
        mi = mask    === nothing ? nothing : view(mask, :, i)
        oi = offset  === nothing ? nothing : view(offset, :, i)
        wi = weights === nothing ? nothing : view(weights, :, i)
        zi = zs      === nothing ? nothing : zs[i]
        acc += laplace_loglik_site(family, view(Y, :, i), view(N, :, i), Λ, β, link;
                                   mask = mi, offset = oi, weights = wi, z_precomputed = zi, kwargs...)
    end
    return acc
end

# Observation weights must be finite and non-negative at every observed cell, the rule the
# fitters apply to their `weights` keyword (`_normalize_weights`). Called after the weights of
# unobserved cells are zeroed, so only observed cells can be refused.
function _laplace_check_weight_values(weights::AbstractMatrix)
    @inbounds for s in axes(weights, 2), t in axes(weights, 1)
        v = weights[t, s]
        (v isa Real && isfinite(v) && v >= 0) || throw(ArgumentError(
            "marginal_loglik_laplace: weights must be finite and non-negative at every observed cell; got " *
            "$(repr(v)) at trait $t, unit $s"))
    end
    return nothing
end

"""
    observed_mask(Y) -> BitMatrix

Observation mask for a response matrix that may contain `missing`: `true` where the
entry is observed, `false` where missing. Pass the result as the `mask` keyword to
`marginal_loglik_laplace` / the family fitters for gllvm-style NA handling.
"""
observed_mask(Y::AbstractMatrix) = .!ismissing.(Y)

# Replace `missing` with a domain-safe placeholder so the family pieces never see a
# `missing` (the placeholder cells are masked out of every contribution anyway).
function _sanitize_missing(Y::AbstractMatrix, placeholder)
    any(ismissing, Y) || return Y
    return map(y -> ismissing(y) ? placeholder : y, Y)
end

# Integer response matrix and observation mask for Laplace count post-fit (`predict`, `getLV`,
# `residuals`, `confint`) when `Y` still carries `missing` or has a concrete eltype after fit-time
# sanitisation (#1409).
function _laplace_count_postfit(Y::AbstractMatrix; mask = nothing, placeholder::Integer = 0)
    # An explicit mask must have the shape of Y (checked before anything indexes it) and must
    # not mark a `missing` cell observed: the cell holds the placeholder below, so its mode,
    # prediction and residual were those of a count of 0. Same refusals, same messages, as the
    # fitters (`_resolve_obs_mask_cells`, #763).
    mask === nothing || _resolve_obs_mask_cells(mask, Y)
    m = mask
    if m === nothing && Missing <: eltype(Y) && any(ismissing, Y)
        m = observed_mask(Y)
    end
    _require_int_range(Y, "Laplace Poisson post-fit"; mask = m)
    if m !== nothing
        Yc = Integer.(_sanitize_unobserved(Y, m, placeholder))
        all(m) && (m = nothing)
        return Yc, m
    end
    if any(ismissing, Y)
        Y = _sanitize_missing(Y, placeholder)
    end
    Missing <: eltype(Y) && return round.(Int, Y), nothing
    return Y, nothing
end

# Resolve an observation mask: derive it from `missing` entries in `Y` (or `nothing` when `Y` is
# fully observed) when no `mask` is given. An explicit `mask` is returned untouched, but it must not
# mark a `missing` cell as observed (#763): that cell is a placeholder (0 / 1) by the time it reaches
# the likelihood, so it would be fitted as data. Such a mask throws an `ArgumentError` naming the
# first offending cell (row, column) and the count. A mask that marks extra cells unobserved is fine.
function _resolve_obs_mask(mask, Y)
    msk = _resolve_obs_mask_cells(mask, Y)
    _check_every_trait_observed(msk, Y)
    return msk
end

# Retain a training mask on the fit for post-fit `nobs` / `bic`; `nothing` when fully observed.
_stored_obs_mask(msk) = msk === nothing ? nothing : Matrix{Bool}(msk)

# Every trait (row of the p x n response) needs at least one observed cell: its
# intercept is not identified otherwise, and the fit used to keep the start value
# and report convergence. One shared check and message for the Laplace and VA fitters
# (the Gaussian routes refuse the same case with their own messages). Sites (columns)
# with no observed cell are not checked. `mask === nothing` means fully observed.
function _check_every_trait_observed(msk, Y)
    msk === nothing && return nothing
    (ndims(msk) == 2 && size(msk) == size(Y) && size(msk, 2) > 0) || return nothing
    for t in axes(msk, 1)
        any(view(msk, t, :)) && continue
        throw(ArgumentError("trait $t (row $t of `Y`) has no observed cell: every cell is " *
                            "`missing` or masked out, so its parameters are not identified. " *
                            "Drop that trait from `Y` or supply observations for it."))
    end
    return nothing
end

function _resolve_obs_mask_cells(mask, Y)
    mask === nothing && return any(ismissing, Y) ? observed_mask(Y) : nothing
    # A mask of another size was accepted by the Laplace fitters (larger than Y: ignored
    # entries or a -Inf objective; smaller or transposed: a raw BoundsError).
    size(mask) == size(Y) || throw(DimensionMismatch(
        "mask is $(size(mask)); Y is $(size(Y)). `mask` must have the shape of Y " *
        "(traits × units, true = observed)."))
    any(ismissing, Y) || return mask
    bad = [I for I in CartesianIndices(Y) if ismissing(Y[I]) && mask[I]]
    isempty(bad) && return mask
    throw(ArgumentError("`mask` marks $(length(bad)) cell(s) as observed where `Y` is `missing`; " *
                        "first at (row, column) = ($(bad[1][1]), $(bad[1][2])). A `missing` cell " *
                        "cannot be observed: set `mask` to false there, or pass `mask = observed_mask(Y)` " *
                        "(or omit `mask`) to derive it from `missing`."))
end

# Trial counts `N` given as a real matrix (R sends doubles unless the user wrote `6L`), or with
# `missing` / `NaN` at unobserved cells, as data read from a table usually are. Returns a fresh
# Int matrix: an observed cell must pass `_check_binomial_trials` (a finite whole number >= 0);
# an unobserved cell (`mask` false, or `missing` in `Y`) is ignored whatever it holds and filled
# with 1. `nothing` and an Integer matrix come back untouched, so existing fits are
# bit-identical. Shared by the Binomial fitters and post-fit methods.
function _whole_trials(N, Y::AbstractMatrix, mask; caller::AbstractString = "fit")
    (N === nothing || N isa AbstractMatrix{<:Integer}) && return N
    size(N) == size(Y) || throw(DimensionMismatch("N must be $(size(Y, 1))×$(size(Y, 2))"))
    obs = _resolve_obs_mask_cells(mask, Y)
    _check_binomial_trials(N, Y, obs; caller = caller)
    out = ones(Int, size(N))
    for I in CartesianIndices(N)
        (obs === nothing || obs[I]) || continue
        N[I] < 2.0^62 || throw(ArgumentError(
            "$caller: N[$(I[1]), $(I[2])] = $(N[I]) is too large for a trial count."))
        out[I] = Int(N[I])
    end
    return out
end

# Group ids given as whole-valued reals (`[1.0, 1.0, 2.0]`): returns an Int vector. A fractional or
# non-finite id is an `ArgumentError` naming the argument, the position and the value. An Integer
# vector comes back untouched.
function _whole_ids(g::AbstractVector, name::AbstractString)
    g isa AbstractVector{<:Integer} && return g
    out = Vector{Int}(undef, length(g))
    for (j, v) in pairs(g)
        (v isa Real && isfinite(v) && v == round(v) && abs(v) < 2.0^62) ||
            throw(ArgumentError("`$name` must hold whole-number ids; $name[$j] = $v"))
        out[j] = Int(v)
    end
    return out
end

# Mask-respecting warm start: overwrite the masked cells of a link-scale empirical
# matrix `Zemp` with their row's observed mean, so the intercept and SVD loadings
# warm start ignore missing (and placeholder) values — the fit then depends only on
# the observed cells.
function _mask_warmstart!(Zemp::AbstractMatrix, msk)
    msk === nothing && return Zemp
    p, n = size(Zemp)
    @inbounds for t in 1:p
        cnt = count(view(msk, t, :))
        rowmean = cnt > 0 ? sum(Zemp[t, i] for i in 1:n if msk[t, i]) / cnt : 0.0
        for i in 1:n
            msk[t, i] || (Zemp[t, i] = rowmean)
        end
    end
    return Zemp
end
