# Two-part / mixture family substrate for GLLVModels.jl (shared-z, Option A — one
# latent z drives both parts via part-specific loadings Λ_z, Λ_c). Two-part
# observations depend on TWO linear predictors η^z (occurrence/zero) and η^c
# (positive/count), so they do not fit the scalar-μ generic core in
# families/laplace.jl. Each two-part family instead provides, dispatched on its
# marker:
#     _tp_pieces(family, y, η^z, η^c) -> (s^z, s^c, W^z, W^c, logf)
# the per-observation block scores s = ∂logf/∂η, the expected-information Fisher
# weights W = −E[∂²logf/∂η²] (cross term is 0 — the two parts are conditionally
# independent), and the two-part log-density logf. The shared-z mode-finder then
# assembles (spec §2.0):
#     A(z) = Λ_z'diag(W^z)Λ_z + Λ_c'diag(W^c)Λ_c + I       (SPD)
#     g(z) = Λ_z's^z + Λ_c's^c − z
#     z ← z + A(z)⁻¹ g(z)                                  (Fisher scoring)
#     log p(y_s) ≈ ℓ_s(ẑ) − ½ẑ'ẑ − ½logdet A(ẑ).
# `_clamp_eta`/`_safe_solve` are reused from families/laplace.jl. With the v1
# default Λ_z = 0 the occurrence block drops out of A and g (the integral is
# genuinely K-dimensional; β^z carries a per-species occurrence intercept).
#
# Per-trait dispersion (2026-08-28, gllvmTMB.cpp:1195-1196 `log_sigma_lognormal_delta`
# / `log_phi_gamma_delta`, both length n_traits). `family` is broadcast over species
# by `_twopart_mode`/`twopart_loglik_site` via `_tp_pieces_at`/`_tp_observed_Wc_at`
# below: the scalar-marker method is unchanged (bit-identical), and a NEW
# `AbstractVector` method dispatches `fams[t]` per species — the same pattern as
# `grouped_dispersion.jl`'s per-species `fams::AbstractVector`, kept local here since
# the two-part kernel threads `family` through 3 call sites rather than 1.
@inline _tp_pieces_at(family, t, y, ηz, ηc) = _tp_pieces(family, y, ηz, ηc)
@inline _tp_pieces_at(fams::AbstractVector, t, y, ηz, ηc) = _tp_pieces(fams[t], y, ηz, ηc)
@inline _tp_observed_Wc_at(family, t, y, ηc, Wc) = _tp_observed_Wc(family, y, ηc, Wc)
@inline _tp_observed_Wc_at(fams::AbstractVector, t, y, ηc, Wc) = _tp_observed_Wc(fams[t], y, ηc, Wc)

# log(1 − π) for π = logistic(η), i.e. −log(1 + e^η). `log1p(-π)` forms 1 − π first, and
# that difference carries the rounding of π (about 1e-16 absolute), so its error is about
# eps·e^η: 1e-7 at η = 20 and 2e-3 at the η clamp. A site log-posterior that noisy fails
# the mode search's `q1 >= q0` step check, and the site's Laplace value becomes -Inf where
# gllvmTMB returns a finite number. Up to `_TP_LOG1M_STABLE_FROM` the old form is accurate
# to 3e-13 and is kept unchanged, so ordinary fits are bit-identical (the convention of
# `_GAMMA_STIRLING_FROM`); above it the term is −η − log(1 + e^{−η}).
const _TP_LOG1M_STABLE_FROM = 8.0
@inline _tp_log1m_logistic(η, π) = η > _TP_LOG1M_STABLE_FROM ? -(η + log1p(exp(-η))) : log1p(-π)

# Clamp on the positive-part predictor η^c. The ±30 cap suits log/logit links; the
# DeltaLogNormal η^c is an identity-scale meanlog (log y reaches -690 at y = 1e-300), so a
# cap there makes the clamped score unable to vanish at the exact mode and the search
# reports failure (#1243). Families other than DeltaLogNormal keep ±30. The family is
# resolved PER ELEMENT by value (`_tp_fam_at`), never by container type, so a
# `Vector{Any}` / `Vector{<:Abstract...}` of families gets the same cap as a concrete one.
# `m = β^c + offset^c` and `Λz` are the site's fixed inputs (see `_tp_etac_cap`).
_tp_fam_at(fam, t) = fam
_tp_fam_at(fams::AbstractVector, t) = fams[t]
_tp_has_deltaln(fam) = fam isa DeltaLogNormal
_tp_has_deltaln(fams::AbstractVector) = any(f -> f isa DeltaLogNormal, fams)

function _tp_clamp_ηc_vec(family, η, y, m, Λz)
    _tp_has_deltaln(family) || return _clamp_eta.(η)
    c = _tp_etac_cap(family, y, m, Λz)
    return [_tp_fam_at(family, t) isa DeltaLogNormal ? clamp(η[t], -c, c) : _clamp_eta(η[t])
            for t in eachindex(η)]
end

# Site log-posterior q(z) = Σ_t logf_t − ½z'z: the objective the mode search climbs.
function _twopart_logpost(family, y::AbstractVector, Λz::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, offz, offc, z::AbstractVector)
    ηz = _clamp_eta.(βz .+ offz .+ Λz * z)
    ηc = _tp_clamp_ηc_vec(family, βc .+ offc .+ Λc * z, y, βc .+ offc, Λz)
    ℓ = 0.0
    @inbounds for t in eachindex(y)
        ℓ += _tp_pieces_at(family, t, y[t], ηz[t], ηc[t])[5]
    end
    return ℓ - 0.5 * dot(z, z)
end

# Score of the site log-posterior, g(z) = sum of the Lz, Lc score pieces minus z (as in the mode stage).
function _twopart_grad(family, y::AbstractVector, Λz::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, offz, offc, z::AbstractVector)
    ηz = _clamp_eta.(βz .+ offz .+ Λz * z)
    ηc = _clamp_eta.(βc .+ offc .+ Λc * z)
    sz = similar(ηz); sc = similar(ηc)
    @inbounds for t in eachindex(y)
        pc = _tp_pieces_at(family, t, y[t], ηz[t], ηc[t])
        sz[t] = pc[1]; sc[t] = pc[2]
    end
    return Λz' * sz .+ Λc' * sc .- z
end

# Observed positive-part curvature −∂s^c/∂η^c, used ONLY to set the step of the Newton
# fallback in `_twopart_mode_stage` (never the log-det, which keeps `_tp_observed_Wc`).
# Taken by forward-mode AD of the family's own score, so every `_tp_pieces` method gets
# it without a hand-derived formula.
_tp_newton_Wc(family, t, y, ηz, ηc) =
    -ForwardDiff.derivative(e -> _tp_pieces_at(family, t, y, ηz, e)[2], ηc)

# One stage of the per-site mode search (#484). Returns `(z, converged)`.
# `curvature` sets the weight in the step matrix A: `:fisher` (expected information, the
# original search) or `:newton` (observed positive-part curvature). Neither changes the
# mode, which is the zero of g(z) = Λz's^z + Λc's^c − z whatever A is.
#
# Before #484 the search took full Fisher steps and returned whatever `z` it held when
# the loop stopped, converged or not; `twopart_loglik_site` then scored that `z` and the
# value was finite, so the fitters' 1e12 sentinel never fired. At the ZIP seed-101
# truth 9 of 80 sites ran out of iterations and the objective read −10085.3 against
# −930.4 at converged modes. Now a step that lowers q(z) is halved (the rule of the
# generic `_laplace_mode` and of the Gamma fix #481, so small steps and accepted full
# steps are bit-identical to the old loop), and `converged` is true only when the full
# proposed step is below `tol`, the old loop's own stopping test.
function _twopart_mode_stage(family, y::AbstractVector,
        Λz::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, curvature::Symbol;
        z0 = nothing, offsetz = nothing, offsetc = nothing,
        maxiter::Integer = 100, tol::Real = 1e-9)
    p, K = size(Λc)
    offz = offsetz === nothing ? false : offsetz    # additive identity ⇒ no-offset path unchanged
    offc = offsetc === nothing ? false : offsetc
    z = z0 === nothing ? zeros(K) : Vector{Float64}(z0)
    sz = Vector{Float64}(undef, p); sc = Vector{Float64}(undef, p)
    Wz = Vector{Float64}(undef, p); Wc = Vector{Float64}(undef, p)
    # Per-call buffers, reused across Newton iterations. Each is written in place
    # with the SAME broadcast / BLAS expression as the allocating version, so the
    # computed values and FP-operation order are bit-identical.
    Λzz = Vector{Float64}(undef, p)    # Λz*z (occurrence linear-predictor contribution)
    Λcz = Vector{Float64}(undef, p)    # Λc*z (positive-part linear-predictor contribution)
    ηz  = Vector{Float64}(undef, p)    # clamped occurrence predictor
    ηc  = Vector{Float64}(undef, p)    # clamped positive-part predictor
    WzΛz = Matrix{Float64}(undef, p, K)  # Wz .* Λz
    WcΛc = Matrix{Float64}(undef, p, K)  # Wc .* Λc
    Amat = Matrix{Float64}(undef, K, K)  # Λz'(Wz.*Λz) (+ Λc'(Wc.*Λc) and + I in place)
    Atmp = Matrix{Float64}(undef, K, K)  # Λc'(Wc.*Λc) temp before accumulation
    g  = Vector{Float64}(undef, K)     # rhs Λz'sz + Λc'sc − z
    gc = Vector{Float64}(undef, K)     # Λc'sc temp before accumulation
    # #500: whether the small-step fast path below needs the extra q-check at all. The
    # reviewer's own analysis (SHOULD-FIX 1) ties the bug to Λz != 0 specifically: with
    # Λz == 0 (every Hurdle and Delta family, and ZIP/ZINB/ZIB before any occurrence
    # loading is fit) the Newton matrix is the exact Hessian of q or larger after
    # clipping, so a small step is always exact or conservative, same as :fisher.
    Λz_zero = iszero(Λz)
    for _ in 1:maxiter
        mul!(Λzz, Λz, z)
        mul!(Λcz, Λc, z)
        ηz .= _clamp_eta.(βz .+ offz .+ Λzz)
        ηc .= _tp_clamp_ηc_vec(family, βc .+ offc .+ Λcz, y, βc .+ offc, Λz)
        ℓ0 = 0.0
        @inbounds for t in 1:p
            s_z, s_c, W_z, W_c, logf = _tp_pieces_at(family, t, y[t], ηz[t], ηc[t])
            sz[t] = s_z; sc[t] = s_c; Wz[t] = W_z
            Wc[t] = curvature === :newton ? _tp_newton_Wc(family, t, y[t], ηz[t], ηc[t]) : W_c
            ℓ0 += logf
        end
        for attempt in 1:2
            WzΛz .= Wz .* Λz                   # = Wz .* Λz (p×K)
            WcΛc .= Wc .* Λc                   # = Wc .* Λc (p×K)
            mul!(Amat, Λz', WzΛz)              # = Λz' * (Wz .* Λz)
            mul!(Atmp, Λc', WcΛc)              # = Λc' * (Wc .* Λc)
            Amat .+= Atmp                      # = Λz'(Wz.*Λz) + Λc'(Wc.*Λc)
            @inbounds for d in 1:K
                Amat[d, d] += 1.0              # + I (adds 1.0 to each diagonal entry)
            end
            # The observed weight can be negative (a zero count where the zero-inflated
            # mixture bends the wrong way). If that makes A indefinite, drop the negative
            # weights: A is then >= I, so the step is an ascent direction and halving
            # works. Without this, 4 site searches at stress points (loadings x3) failed.
            (curvature === :fisher || attempt == 2 ||
             issuccess(cholesky(Symmetric(Amat); check = false))) && break
            Wc .= max.(Wc, 0.0)
        end
        A = Symmetric(Amat)
        mul!(g, Λz', sz)                        # = Λz' * sz
        mul!(gc, Λc', sc)                       # = Λc' * sc
        g .= g .+ gc .- z                       # rhs = Λz'sz + Λc'sc − z
        Δ = _safe_solve(A, g)
        (Δ === nothing || !all(isfinite, Δ)) && return z, false
        maximum(abs, Δ) < tol && return z .+ Δ, true
        # A step must never be accepted if it lowers the site log-posterior q(z) (#500)
        # when the Newton matrix can actually be wrong: the :newton stage's A mixes the
        # observed Wc with a Fisher Wz and omits the eta_z/eta_c cross-curvature, so for
        # zero-inflated families with Λz != 0 even a "small" Newton step can walk away
        # from a near-converged iterate. With Λz == 0 (Hurdle, Delta, and any :fisher
        # step) that gap does not exist, so the small-step fast path stays exactly the
        # old, reviewer-verified-conservative behaviour; narrowing the extra check to
        # this one case is deliberate; the Λz == 0 fast path is used by every existing
        # fit (Hurdle-Poisson, Hurdle-NB, Delta-Gamma, Delta-lognormal, Beta-hurdle, and
        # ZIP/ZINB/ZIB before any occurrence loading is fit), so widening the check
        # broke `fit_delta_gamma_gllvm(...; disp_group = :species)` (see #500 after-task).
        # ℓ0 above (from the pieces loop already run this iteration) gives q0 without a
        # second `_twopart_logpost` call.
        if norm(Δ) <= 1e-3 * (1 + norm(z))
            if curvature === :fisher || Λz_zero
                z = z .+ Δ
            else
                q0 = ℓ0 - 0.5 * dot(z, z)
                ztrial = z .+ Δ
                q1 = _twopart_logpost(family, y, Λz, Λc, βz, βc, offz, offc, ztrial)
                if isfinite(q1) && q1 >= q0
                    z = ztrial
                elseif maximum(abs, g) < sqrt(tol)
                    # The Newton matrix cannot improve on the current iterate with a step
                    # this small, but the gradient here ALREADY meets a (relaxed)
                    # tolerance before any step is taken: keep the current iterate and
                    # report it converged rather than spend the halving loop chasing an
                    # improvement the (imperfect, cross-curvature-free) matrix cannot
                    # deliver. Checked before halving, not after (#500 R1): near the
                    # mode, q0/q1/q2 differ only at floating-point noise level, so a
                    # halving loop run unconditionally here can "succeed" on a
                    # meaningless sub-tol step, then repeat every following iteration
                    # without ever re-triggering this check, and burn all `maxiter`
                    # iterations before failing outright. Measured on the R1 perturbed-
                    # start probe: routing every q-decreasing small step into halving
                    # FIRST turned 1637 of 4672 correct relaxed-converged sites into
                    # false failures; checking the relaxed exit first, as here, removed
                    # that regression (0 introduced) while still fixing the 35 genuine
                    # R1 sites below (see docstring note on the relaxed tolerance, S1).
                    # At this point the full step changes q by a few ulps, so `q1 < q0`
                    # can be rounding alone. Keeping z then leaves the mode ~1e-8 off on
                    # one side of the rounding and not the other, and the Laplace value
                    # (first order in that error through the log-det) turns jagged at
                    # ~1e-9, enough to bias central-difference Hessians. Take the step
                    # when q fell by no more than its rounding error.
                    # The allowance scales with |q0|, but the family densities (Gamma:
                    # lgamma, alpha*log, (alpha-1)*log y) sum terms far larger than q, so
                    # their rounding error can exceed it. The score has no such
                    # cancellation: a step that also shrinks max|g| is no descent failure.
                    isfinite(q1) && (q1 >= q0 - _tp_q_roundoff(q0, length(y)) ||
                        maximum(abs, _twopart_grad(family, y, Λz, Λc, βz, βc, offz, offc, ztrial)) <
                        maximum(abs, g)) && return ztrial, true
                    return z, true
                else
                    # max|g| >= sqrt(tol): the gradient is NOT already close to
                    # converged, so this is the genuine #500 R1 window -- the full small
                    # step is a real descent step, not noise. Try the same step-halving
                    # loop the large-step branch below uses before giving up.
                    accepted = false
                    step = 0.5
                    for _half in 1:30
                        ztrial2 = z .+ step .* Δ
                        q2 = _twopart_logpost(family, y, Λz, Λc, βz, βc, offz, offc, ztrial2)
                        if isfinite(q2) && q2 >= q0
                            z = ztrial2
                            accepted = true
                            break
                        end
                        step *= 0.5
                    end
                    # Halving failed and the gradient is not small either (possible only
                    # if A is ill-conditioned): this is not a converged point, so fail
                    # honestly instead of silently declaring victory.
                    accepted || return z, false
                end
            end
        else
            q0 = ℓ0 - 0.5 * dot(z, z)
            if isfinite(q0)
                accepted = false
                step = 1.0
                for _half in 1:30
                    ztrial = z .+ step .* Δ
                    q1 = _twopart_logpost(family, y, Λz, Λc, βz, βc, offz, offc, ztrial)
                    if isfinite(q1) && q1 >= q0
                        z = ztrial
                        accepted = true
                        break
                    end
                    step *= 0.5
                end
                accepted || return z, false
            else
                z = z .+ Δ
            end
        end
    end
    return z, false
end

# Rounding error of the site log-posterior q, a sum of p + 1 terms: the slack within which
# a change in q is not evidence of a descent (used only at the relaxed exit above).
_tp_q_roundoff(q0, p) = 4 * (p + 1) * eps(max(abs(q0), 1.0))
# Row check for one site. The site kernels read `y[t]` (and `fams[t]` for a per-species
# family vector) for t in 1:size(Λc, 1) under `@inbounds`, and `_twopart_logpost` walks
# `eachindex(y)` into predictors of length size(Λc, 1). A response with a different number
# of rows was therefore read out of bounds: a `Y` one row short returned a finite value
# built from the next column's first entry, and a `Y` one row long read past the predictor.
# Every site evaluation enters through `_twopart_mode_search`, so the check lives there.
function _check_twopart_site_rows(family, y::AbstractVector, Λc::AbstractMatrix)
    p = size(Λc, 1)
    length(y) == p || throw(DimensionMismatch(
        "two-part Laplace: the response has $(length(y)) rows (traits) but the loadings " *
        "have $p; Y must be p×n with p = size(Λc, 1)."))
    family isa AbstractVector && length(family) != p && throw(DimensionMismatch(
        "two-part Laplace: $(length(family)) per-species family markers for p = $p traits."))
    return nothing
end

# Per-site mode search (#484). Returns `(z, converged)`.
# Fisher scoring runs first, so a site where the old search converged without
# overshooting keeps its exact path and value. Fisher scoring converges only linearly
# here, and slowly wherever the expected information is far from the observed curvature
# (for ZIP, a zero count at a large Poisson mean): with halving alone, 45 of 80 sites at
# the pre-#484 ZIP seed-101 fit still stopped at maxiter. Where it does not converge,
# damped Newton on the observed positive-part curvature continues from where it stopped.
# Measured on the class-audit receipt datasets (ZIP, ZINB, ZIB; 3600 site searches at the
# warm start, the old and new fits, the truth and stress points with loadings x2 and
# x3): Fisher scoring failed at 1327, and the Newton stage converged at every one of
# them, in at most 7 iterations.
function _twopart_mode_search(family, y::AbstractVector,
        Λz::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector;
        offsetz = nothing, offsetc = nothing,
        maxiter::Integer = 100, tol::Real = 1e-9)
    _check_twopart_site_rows(family, y, Λc)
    z, ok = _twopart_mode_stage(family, y, Λz, Λc, βz, βc, :fisher;
                                offsetz = offsetz, offsetc = offsetc, maxiter = maxiter, tol = tol)
    ok && return z, true
    return _twopart_mode_stage(family, y, Λz, Λc, βz, βc, :newton; z0 = z,
                               offsetz = offsetz, offsetc = offsetc, maxiter = maxiter, tol = tol)
end

# Per-site joint mode ẑ over the shared latent z, for callers that need only z (getLV in
# src/postfit.jl and src/families/beta_hurdle.jl). Returns the search's last z whether or
# not it converged; `twopart_loglik_site` is the caller that acts on the flag.
function _twopart_mode(family, y::AbstractVector,
        Λz::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector;
        offsetz = nothing, offsetc = nothing,
        maxiter::Integer = 100, tol::Real = 1e-9)
    return first(_twopart_mode_search(family, y, Λz, Λc, βz, βc; offsetz = offsetz,
                                      offsetc = offsetc, maxiter = maxiter, tol = tol))
end

# ---------------------------------------------------------------------------
# Observed-curvature override for the POSITIVE-part weight (2026-08-24).
#
# `_tp_pieces` returns the Fisher (expected-information) `Wc`, which the two-part
# substrate then uses for BOTH roles: the Fisher-scoring mode search and the Laplace
# log-det. Those roles have different requirements. The mode search may use expected
# information — it solves the same score equation, so the mode is unchanged. The
# log-det must use the OBSERVED curvature to match TMB, which obtains it structurally
# by AD-ing the joint nll (`TMB::MakeADFun(..., random=)`) and so never faces this
# choice at all.
#
# This hook is applied ONLY in `twopart_loglik_site`'s A-matrix, never in the mode
# search. Keeping the Fisher mode search untouched is deliberate: substituting a
# curvature into a mode search that was tuned for a different one is exactly how the
# Exponential fix first went wrong (‖Λ‖ ran away to ~960 against a true 0.38). The
# Newton fallback added for #484 runs only where Fisher scoring did not converge, takes
# its own weight (`_tp_newton_Wc`), and halves any step that lowers the site objective.
#
# Default is identity, so every family not given a method here is bit-for-bit
# unchanged.
_tp_observed_Wc(::Any, y, ηc, Wc) = Wc

# A family whose observed count curvature also depends on η^z (the zero-inflated mixtures:
# at y = 0 the posterior share of structural zeros enters) overrides `_tp_observed_Wc_z`.
# The default forwards to `_tp_observed_Wc`, so every other family is bit-for-bit unchanged.
_tp_observed_Wc_z(family, y, ηz, ηc, Wc) = _tp_observed_Wc(family, y, ηc, Wc)
@inline _tp_observed_Wc_at(family, t, y, ηz, ηc, Wc) = _tp_observed_Wc_z(family, y, ηz, ηc, Wc)
@inline _tp_observed_Wc_at(fams::AbstractVector, t, y, ηz, ηc, Wc) = _tp_observed_Wc_z(fams[t], y, ηz, ηc, Wc)

# Smallest admissible eigenvalue of the site precision A = I + Λ'WΛ under `hessian = :observed`
# (0 = no guard). Where the observed curvature goes negative A can approach singularity while
# the mode search still converges, and -½ logdet A then inflates the Laplace value; see the
# breakdown-guard note above `ZI_LAPLACE_EIGMIN_FLOOR` in zi_twin.jl. Only ZIPoisson sets one.
_tp_eigmin_floor(::Any) = 0.0
_tp_eigmin_floor(fams::AbstractVector) = isempty(fams) ? 0.0 : maximum(_tp_eigmin_floor, fams)

# A shared NB2 size `r` can stop in the flat region of the likelihood below the Poisson limit
# (r = 212 to 802 on zero-inflated Poisson counts) with `converged = true`: the value rule
# (`r > 1e6`) does not see it, but the Wald standard error of `log r` there is 5 to 18, i.e. the
# 95% interval for r spans many orders of magnitude. This flags the size by its curvature,
# whatever its value; above 1e6 (the Poisson limit) the value alone decides, as in the covariate
# fitters (`_cov_disp_upper_verdict`). The fit keeps its numbers; only `converged` and one
# warning change. `confint` applies the same rule and gives `r` no standard error.
#
# Two functions, because the fitters' `negll` closures ASSIGN `βz`, `βc`, `Λc` and `r`, which the
# fitters also assign after the closure is defined, so they are one captured variable: calling
# `negll` after those lines overwrites the fit's own `βz`, `βc`, `Λc` and `r` with the last point
# evaluated. `_nb2_size_logse` must therefore run BEFORE the fitter unpacks `θ̂`; the verdict
# itself evaluates nothing.
#
# The fitters' internal keyword `_flag_flat_size = false` turns the check off. The bootstrap refits
# use it: a refit with a flat size is still a valid draw for every other parameter, so the interval
# code tests the size itself and leaves out `r` only (`upper_boundary`, `confint_family.jl`).
const NB2_SIZE_LOGSE_FLAT = 5.0

# Wald standard error of `log r` (the LAST entry of the packed `θ̂`) from a finite-difference
# Hessian of the fit's objective `negll`. `Inf` above `r = 1e6`, where the size is at the Poisson
# limit whatever the Hessian says (it is rounding error there). `NaN` when the Hessian cannot be
# computed (non-finite or not positive definite): that is no evidence either way.
function _nb2_size_logse(negll, θ̂::AbstractVector)
    θ = collect(Float64, θ̂)
    exp(θ[end]) > 1e6 && return Inf
    H = _fd_hessian(negll, θ)
    all(isfinite, H) || return NaN
    F = cholesky(Symmetric((H .+ H') ./ 2); check = false)
    issuccess(F) || return NaN
    e = zeros(length(θ)); e[end] = 1.0
    v = (F \ e)[end]
    return (isfinite(v) && v > 0) ? sqrt(v) : NaN
end

function _nb2_size_flat_verdict(conv::Bool, se_logr::Real, r::Real; caller::AbstractString)
    conv || return conv
    se_logr > NB2_SIZE_LOGSE_FLAT || return conv          # `NaN` compares false
    why = isfinite(se_logr) ?
        "Wald standard error of log r = $(round(se_logr; sigdigits = 3)), above $(NB2_SIZE_LOGSE_FLAT)" :
        "above 1e6, the Poisson limit"
    @warn "$caller: the NB2 size r = $(round(r; sigdigits = 4)) is not identified ($why); " *
          "the likelihood is flat in r there. Reported as not converged; the estimates are " *
          "kept, and `confint` gives no standard error for r."
    _note_fit_at_limit()       # a finished fit at a limit: `select_lv` can still choose it
    return false
end

"""
    twopart_loglik_site(family, y, Λz, Λc, βz, βc; offsetz=nothing, offsetc=nothing,
                        maxiter=100, tol=1e-9) -> Float64

Two-part Laplace log-marginal for one site: `ℓ_s(ẑ) − ½ẑ'ẑ − ½logdet A(ẑ)`. Optional
`offsetz` / `offsetc` are known additive terms on the occurrence / positive-part
predictors (`η^z = β^z + offsetz + Λ^z z`, similarly `η^c`). If the mode search does
not converge to `tol`, the value is `-Inf`, never a value computed at an unconverged
mode (#484). The search is Fisher scoring with step halving for up to `maxiter` steps
and, where that fails, a damped Newton search of up to `maxiter` more.

For the Newton stage on a family with occurrence loadings (`Λz != 0`), "converge to
`tol`" is relaxed in one narrow case (#500 S1): if a step below the `1e-3*(1+‖z‖)`
small-step threshold does not raise the site log-posterior `q(z)`, and step-halving
also cannot raise it, the search accepts the current iterate as converged whenever
`max|∇q| < sqrt(tol)` there (about 3.2e-5 at the default `tol = 1e-9`), rather than
the documented `tol` itself. On the class-audit natural-search scan this fires at
19 to 92 of 400 sites per family/loading-scale combination, with the value up to
1.7e-6 away from the value at the fully Newton-refined mode (worst case measured:
ZIP at loadings x5). Tightening this to the documented `tol` was tried and reverted:
requiring step-halving to also satisfy `max|∇q| < tol` before accepting a step,
rather than short-circuiting on the relaxed gradient check first, turns floating-
point noise at already-converged sites into outright search failures (measured:
1637 of 4672 relaxed-exit sites on a perturbed-start probe). The relaxed exit is
therefore intentional, not merely undocumented.
"""
function twopart_loglik_site(family, y::AbstractVector,
        Λz::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector;
        offsetz = nothing, offsetc = nothing, hessian::Symbol = :observed,
        maxiter::Integer = 100, tol::Real = 1e-9)
    p = size(Λc, 1)
    offz = offsetz === nothing ? false : offsetz
    offc = offsetc === nothing ? false : offsetc
    K = size(Λc, 2)
    ẑ, ok = _twopart_mode_search(family, y, Λz, Λc, βz, βc;
                                 offsetz = offsetz, offsetc = offsetc, maxiter = maxiter, tol = tol)
    # A search that did not converge must not produce a finite value (#484). -Inf makes
    # the fitters' objective return its 1e12 sentinel instead of a garbage surface.
    ok || return -Inf
    ηz = _clamp_eta.(βz .+ offz .+ Λz * ẑ)
    ηc = _tp_clamp_ηc_vec(family, βc .+ offc .+ Λc * ẑ, y, βc .+ offc, Λz)
    Wz = Vector{Float64}(undef, p); Wc = Vector{Float64}(undef, p)
    ℓ = 0.0
    @inbounds for t in 1:p
        _, _, W_z, W_c, logf = _tp_pieces_at(family, t, y[t], ηz[t], ηc[t])
        # Observed curvature enters HERE ONLY (the log-det), never the mode solve.
        Wz[t] = W_z
        Wc[t] = hessian === :observed ? _tp_observed_Wc_at(family, t, y[t], ηz[t], ηc[t], W_c) : W_c
        ℓ += logf
    end
    # Per-call buffers (written in place with the SAME broadcast / BLAS expressions
    # as before ⇒ bit-identical values and FP-operation order).
    WzΛz = Wz .* Λz                           # = Wz .* Λz (p×K)
    WcΛc = Wc .* Λc                           # = Wc .* Λc (p×K)
    Amat = Λz' * WzΛz                          # = Λz' * (Wz .* Λz) (K×K)
    Atmp = Λc' * WcΛc                          # = Λc' * (Wc .* Λc) (K×K)
    Amat .+= Atmp                              # = Λz'(Wz.*Λz) + Λc'(Wc.*Λc)
    @inbounds for d in 1:K
        Amat[d, d] += 1.0                      # + I (adds 1.0 to each diagonal entry)
    end
    A = Symmetric(Amat)
    floor_ = hessian === :observed ? _tp_eigmin_floor(family) : 0.0
    floor_ > 0 && K > 0 && eigmin(A) < floor_ && return -Inf   # eigmin throws on 0x0 (K = 0)
    return ℓ - 0.5 * dot(ẑ, ẑ) - 0.5 * _laplace_logdet(A)
end

"""
    twopart_marginal_loglik_laplace(family, Y, Λz, Λc, βz, βc;
                                    offsetz=nothing, offsetc=nothing, kwargs...) -> Float64

Total two-part Laplace log-marginal over the `n` sites (columns of `Y`). `offsetz` /
`offsetc` (p×n, or `nothing`) are known additive offsets on the occurrence /
positive-part predictors; a constant per-species `offsetc` is equivalent to shifting
`βc` (the offset-absorption identity). The total is `-Inf` if any site's mode search
fails to converge (see [`GLLVModels.twopart_loglik_site`](@ref)).
"""
function twopart_marginal_loglik_laplace(family, Y::AbstractMatrix,
        Λz::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector;
        offsetz = nothing, offsetc = nothing, kwargs...)
    # Refused here as well as per site, so a Y with no columns is also checked.
    size(Y, 1) == size(Λc, 1) || throw(DimensionMismatch(
        "two-part Laplace: Y has $(size(Y, 1)) rows (traits) but the loadings have " *
        "$(size(Λc, 1)); Y must be p×n with p = size(Λc, 1)."))
    acc = 0.0
    @inbounds for s in axes(Y, 2)
        ozs = offsetz === nothing ? nothing : view(offsetz, :, s)
        ocs = offsetc === nothing ? nothing : view(offsetc, :, s)
        acc += twopart_loglik_site(family, view(Y, :, s), Λz, Λc, βz, βc;
                                   offsetz = ozs, offsetc = ocs, kwargs...)
    end
    return acc
end

# ---------------------------------------------------------------------------
# Delta-lognormal family — occurrence Bernoulli × positive lognormal.
# P(y=0)=1−π, density for y>0 = π·LogNormal(y; meanlog=η^c, sdlog=σ),
# π = logistic(η^z). The positive part is Gaussian in log y, so W^c=1/σ² is the
# exact Hessian and the Laplace marginal is exact (the cleanest substrate check).
# ---------------------------------------------------------------------------

"""
    DeltaLogNormal(σ = 1.0)

Marker for the Delta-lognormal two-part family (Bernoulli occurrence × positive
lognormal). Use with the unified entry point:

```julia
fit_gllvm(Y; family = DeltaLogNormal(), K = 2)
fit_gllvm(Y; family = DeltaLogNormal(0.5), K = 2)   # same fit — σ is a tag payload
gllvm(@formula(y ~ 1), Y, site_data; family = DeltaLogNormal(), K = 2)
```

The marker's `σ` field is a **tag payload** — it is never read by
[`fit_gllvm`](@ref) / [`fit_delta_lognormal_gllvm`](@ref); the shared log-scale
SD is always estimated. The value is only used when the marker is passed into
the Laplace marginal / score kernels during fitting (with the current iterate's
`σ`). Pass `DeltaLogNormal()` so the public call need not invent a scale that
is never read from the family instance.

Named fitter [`fit_delta_lognormal_gllvm`](@ref) remains available. +X,
`disp_group`, and `row_eff` are not admitted on this surface.
"""
struct DeltaLogNormal
    σ::Float64
end

DeltaLogNormal() = DeltaLogNormal(1.0)

# Cap on |η^c| for the DeltaLogNormal traits of a site, chosen so that it contains the exact
# conditional mode. Let P = the DeltaLogNormal traits with y_t > 0 (η^c enters the
# likelihood only there), D = diag(1/σ_t²) on P, m = β^c + offset^c, u = log y − m on P,
# Λ = Λc[P, :], and σ* = max_P σ_t. q(z) is concave, so the mode solves the score equation
#   (I + Λ'DΛ) z = Λ'D u + Λz' s^z,
# where |s^z_t| ≤ 1 for every trait (s^z = 1 − π or −π). Hence
#   η_t − m_t = Λ_t (I + Λ'DΛ)^{-1} [Λ'D u + Λz' s^z].
# (i) D^{1/2}Λ(I + Λ'DΛ)^{-1}Λ'D^{1/2} is symmetric with eigenvalues in [0, 1), so
#     ‖D^{1/2}(η − m)_P‖₂ ≤ ‖D^{1/2}u‖₂ and |η_t − m_t| ≤ σ* ‖u/σ‖₂ for the first part;
# (ii) ‖Λ_t (I + Λ'DΛ)^{-1}‖₂ ≤ σ*/2 (singular values s/(1 + s²/σ*²) ≤ σ*/2) and
#     ‖Λz' s^z‖₂ ≤ Σ_s ‖Λz[s, :]‖₂ bound the occurrence-loading part.
# So |η_t| ≤ |m_t| + σ*‖u/σ‖₂ + (σ*/2) Σ_s‖Λz[s, :]‖₂ at the mode, for every t in P. The
# cap adds the usual 30 on top, so the exact mode is strictly inside it and the clamped
# score equals the exact score there. With no positive cell the cap is just ±30. (The bound
# is for a site whose non-Delta traits, if any, add no η^c score; mixed vectors keep their
# other traits at ±30.)
function _tp_etac_cap(family, y, m, Λz)
    c0 = float(_ETA_CLAMP)
    mmax = 0.0; ss = 0.0; σs = 0.0
    @inbounds for t in eachindex(y)
        f = _tp_fam_at(family, t)
        (f isa DeltaLogNormal && y[t] > 0) || continue
        mmax = max(mmax, abs(m[t])); σs = max(σs, f.σ)
        ss += ((log(y[t]) - m[t]) / f.σ)^2
    end
    σs == 0.0 && return c0
    Λzn = 0.0
    @inbounds for s in axes(Λz, 1)
        Λzn += sqrt(sum(abs2, view(Λz, s, :)))
    end
    return c0 + mmax + σs * sqrt(ss) + 0.5 * σs * Λzn
end

function _tp_pieces(f::DeltaLogNormal, y, ηz, ηc)
    π = inv(one(ηz) + exp(-ηz))                 # occurrence prob = logistic(η^z)
    Wz = π * (one(π) - π)
    if y > 0
        σ = f.σ
        sc = (log(y) - ηc) / σ^2                # ∂logf/∂η^c, θ = η^c (meanlog)
        return (one(π) - π, sc, Wz, inv(σ^2),
                log(π) + logpdf(LogNormal(ηc, σ), y))
    else
        return (-π, zero(ηc), Wz, zero(ηc), _tp_log1m_logistic(ηz, π))
    end
end

"""
    delta_lognormal_marginal_loglik_laplace(Y, Λc, βz, βc, σ; Λz=nothing, kwargs...) -> Float64

Total two-part Laplace log-marginal for a Delta-lognormal GLLVM: occurrence
probability `π = logistic(β^z + Λ_z z)` (intercept-only by default, `Λ_z = 0`)
times a positive lognormal with meanlog `η^c = β^c + Λ_c z` and sdlog `σ`. `Y` is
p×n with `0` for absences and positive reals for the positive part. With `Λ_c = 0`
(and `Λ_z = 0`) this reduces exactly to the independent two-part-regression
log-likelihood.
"""
function delta_lognormal_marginal_loglik_laplace(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, σ::Real;
        Λz::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    p, K = size(Λc)
    _check_twopart_marginal_support(Y, "delta_lognormal_marginal_loglik_laplace")
    Λz_ = Λz === nothing ? zeros(p, K) : Λz
    return twopart_marginal_loglik_laplace(DeltaLogNormal(float(σ)), Y, Λz_, Λc, βz, βc; kwargs...)
end

"""
    delta_lognormal_marginal_loglik_laplace(Y, Λc, βz, βc, σ::AbstractVector; Λz=nothing, kwargs...) -> Float64

Per-trait-dispersion variant (`length(σ) == p`, gllvmTMB's `log_sigma_lognormal_delta`,
`gllvmTMB.cpp:1195-1196`, length `n_traits`): species `t` gets its own sdlog `σ[t]`
rather than one shared scalar. With a constant `σ` this equals the shared-scalar
method above to machine precision (same `_tp_pieces` density per species, only the
dispersion lookup changes).
"""
function delta_lognormal_marginal_loglik_laplace(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, σ::AbstractVector;
        Λz::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    p, K = size(Λc)
    length(σ) == p || throw(ArgumentError("length(σ)=$(length(σ)) must equal p=$p"))
    _check_twopart_marginal_support(Y, "delta_lognormal_marginal_loglik_laplace")
    Λz_ = Λz === nothing ? zeros(p, K) : Λz
    fams = DeltaLogNormal.(float.(σ))
    return twopart_marginal_loglik_laplace(fams, Y, Λz_, Λc, βz, βc; kwargs...)
end

# ---------------------------------------------------------------------------
# Fit driver (Delta-lognormal slice 2).
# ---------------------------------------------------------------------------

"""
    DeltaLogNormalFit

Result of [`fit_delta_lognormal_gllvm`](@ref): occurrence logits `βz` (length p),
positive-part meanlog intercepts `βc` (length p), positive-part loadings `Λc`
(p×K), the log-scale SD `σ` (a `Float64` under `disp_group == :shared`, or a
length-p `Vector{Float64}` under `disp_group == :species`), the maximised
`loglik`, `converged`, `iterations`, `predictor` (`:separate` default or
`:shared`), and `disp_group` (`:species` default, matching R gllvmTMB's
per-trait dispersion — `:shared` remains available as an explicit opt-in).
(`Λz = 0` — occurrence is intercept-only — under `predictor == :separate`.
Under `predictor == :shared` (the gllvmTMB twin-identity mode: one linear
predictor drives both parts, `gllvmTMB.cpp:2816-2830`), `βz === βc` and `Λc`
IS the shared loadings matrix (also equal to `Λz`) — read `f.βc`/`f.Λc` as
"the one shared predictor" in that mode, `f.βz` is the identical array, not
an independent estimate.)
`offset` is the p×n training offset on the positive-part predictor `η^c` (`nothing` when
the fit had none); [`predict`](@ref), [`getLV`](@ref) and `residuals` use it by default.
"""
struct DeltaLogNormalFit
    βz::Vector{Float64}
    βc::Vector{Float64}
    Λc::Matrix{Float64}
    σ::Union{Float64, Vector{Float64}}
    loglik::Float64
    converged::Bool
    iterations::Int
    predictor::Symbol
    disp_group::Symbol
    offset::Union{Nothing,Matrix{Float64}}   # training count offset (p×n); `nothing` = none
end

# Positional-compat constructors (hessian::Symbol precedent, e.g. binomial.jl):
# old 7-/8-arg call sites default the newly-appended trailing field(s).
DeltaLogNormalFit(βz, βc, Λc, σ, loglik, converged, iterations) =
    DeltaLogNormalFit(βz, βc, Λc, σ, loglik, converged, iterations, :separate, :shared)
DeltaLogNormalFit(βz, βc, Λc, σ, loglik, converged, iterations, predictor) =
    DeltaLogNormalFit(βz, βc, Λc, σ, loglik, converged, iterations, predictor, :shared)
# Pre-offset compat tier (9 positional args): no stored training offset.
DeltaLogNormalFit(βz, βc, Λc, σ, loglik, converged, iterations, predictor, disp_group) =
    DeltaLogNormalFit(βz, βc, Λc, σ, loglik, converged, iterations, predictor, disp_group, nothing)

function Base.show(io::IO, f::DeltaLogNormalFit)
    p, K = size(f.Λc)
    σstr = f.σ isa Real ? string(round(f.σ; sigdigits = 4)) : "per-trait"
    print(io, "DeltaLogNormalFit(p=", p, ", K=", K, ", σ=", σstr,
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

# Up-front support check for the two-part fitters. Every `_tp_pieces` branches on
# `y > 0`, so an observed NaN or negative value would take the zero branch and be
# scored as an observed zero (and Beta-hurdle clamps values >= 1 into (0,1)). NaN is
# not a missing-value marker in this package, so such a value is refused here.
# `_tp_count_ok` only refuses NaN and negative values. The count fitters also call
# `_check_twopart_counts`, which refuses a value that is not a whole number (0.5, Inf):
# such a fit used to end on the failure verdict (`loglik = -Inf`, `converged = false`).
# A whole number the family cannot evaluate (1e300, ZIB's N + 1) still ends on that
# verdict, and the #504 bootstrap verdict tests rely on it.
_tp_count_ok(y) = y >= 0                        # false for NaN
_tp_positive_ok(y) = y == 0 || (y > 0 && isfinite(y))
_tp_unit_ok(y) = y == 0 || 0 < y < 1

function _check_twopart_support(fname::AbstractString, Y::AbstractMatrix, ok,
                                support::AbstractString)
    for I in CartesianIndices(Y)
        y = Y[I]
        ok(y) || throw(ArgumentError(
            "$fname: observed Y[$(I[1]), $(I[2])] = $y is outside the family's support " *
            "($support). NaN is not a missing-value marker."))
    end
    return nothing
end

# Stalled-line-search check for the delta fitters' verdict. Where a site's mode search fails
# the objective is the 1e12 sentinel; a backtracking line search that runs into it takes a
# zero step, and Optim then reports `converged = true` (zero change in x) whatever the
# gradient is. On positive data in large units (values near 1e7, `predictor = :shared`) that
# happened after 1 to 3 iterations, with a gradient of 1e4 to 1e5 and a log-likelihood 3e5
# below gllvmTMB's `delta_gamma()` optimum.
#
# The test is on the gradient Optim holds at the last iterate, relative to
# max(1, |objective|) (the scaling of `_fit_convergence` in fit_verdict.jl). The cut is
# 1e-3, not that contract's 1e-5, because this is a stall detector and not a convergence
# certificate: measured on 132 delta fits (both families, both predictor modes, unit-scale
# and large-unit data), every fit that reached an optimum had a relative gradient of at
# most 5.2e-5 (2.2e-6 without the two that stopped at the noise level of a Gamma shape
# near 1e7), and every stalled fit had at least 2.7e-2. A cut at 1e-5 would also have
# flagged the two noise-limited fits, which have no downhill step left.
const _TP_STALL_RELATIVE_GRADIENT = 1e-3

function _tp_stall_verdict(conv::Bool, res; caller::AbstractString)
    conv || return false
    g = Optim.g_residual(res)
    scale = max(1.0, abs(Optim.minimum(res)))
    (isfinite(g) && g <= _TP_STALL_RELATIVE_GRADIENT * scale) && return true
    @warn "$caller: the optimiser stopped on a zero step with a gradient of " *
          "$(round(g; sigdigits = 3)) (log-likelihood $(round(-Optim.minimum(res); sigdigits = 7))); " *
          "this is a stalled line search, not an optimum, and converged is false. " *
          "Rescaling the positive responses to order 1 usually removes it." maxlog = 1
    return false
end

# Support check of the count fitters: non-negative, then whole numbers. The second message
# gives no advice on missing cells or `mask`, which these fitters refuse.
function _check_twopart_counts(fname::AbstractString, Y::AbstractMatrix,
                               support::AbstractString)
    _check_twopart_support(fname, Y, _tp_count_ok, support)
    for I in CartesianIndices(Y)
        y = Y[I]
        isinteger(y) || throw(ArgumentError(
            "$fname: Y[$(I[1]), $(I[2])] = $y; counts must be whole numbers."))
    end
    return nothing
end

# Log sdlog for the occurrence-anchored point of the `:shared` fitter: with the one shared
# predictor held at `β` (the occurrence logits), the sdlog that maximises the lognormal part
# is the root mean square of `log y - β - offset` over the positive cells (per species, or
# pooled under `disp_group = :shared`), floored at 0.1 as the ordinary start is. A species
# with no positive cell keeps its ordinary start.
function _dln_shared_occ_logσ(Y::AbstractMatrix, β::AbstractVector, offset, logσ0, disp_group::Symbol)
    p, n = size(Y)
    ss = zeros(p); np = zeros(Int, p)
    @inbounds for t in 1:p, j in 1:n
        Y[t, j] > 0 || continue
        ss[t] += (log(Y[t, j]) - β[t] - (offset === nothing ? 0.0 : offset[t, j]))^2
        np[t] += 1
    end
    if disp_group === :shared
        return sum(np) > 0 ? [log(max(sqrt(sum(ss) / sum(np)), 0.1))] : logσ0
    end
    return [np[t] > 0 ? log(max(sqrt(ss[t] / np[t]), 0.1)) : logσ0[t] for t in 1:p]
end

# Data for which the delta-lognormal likelihood has no finite maximum. The maths is in
# docs/dev-log/decisions/2026-12-22-delta-lognormal-unbounded-likelihood.md.
#
# Species whose positive values are all equal on the scale the model sees, `log y - offset`
# (one positive value counts). Equal means equal up to rounding, a spread of at most 1e-13: one
# rate times unequal effort, with the log effort as the offset, gives values that differ in
# their last digits (by up to 1.4e-14 in simulations). Returns those species, the number of
# positive values of each, the first value of each, and the number of species whose positive
# values are not all equal.
function _dln_equal_positive_species(Y::AbstractMatrix, offset)
    p, n = size(Y)
    sp = Int[]; np = Int[]; cv = Float64[]; nvar = 0
    @inbounds for t in 1:p
        c = NaN; k = 0; lo = Inf; hi = -Inf
        for j in 1:n
            Y[t, j] > 0 || continue
            u = log(Y[t, j]) - (offset === nothing ? 0.0 : offset[t, j])
            k += 1
            k == 1 && (c = u)
            lo = min(lo, u); hi = max(hi, u)
        end
        k == 0 && continue
        hi - lo <= 1e-13 ? (push!(sp, t); push!(np, k); push!(cv, c)) : (nvar += 1)
    end
    return sp, np, cv, nvar
end

# Slope of the `:shared` objective `negll` at `θ̂` along the path that multiplies
# `β[t] - cv[i]`, row `t` of `Λ` and the sdlog by `exp(τ)` for the species `t = sp[i]`
# (central difference in `τ`). `it` is the species whose own sdlog moves, or 0 for the one
# common sdlog. Along this path the lognormal part of the log-likelihood changes by exactly
# minus the number of positive values per unit of `τ`. NaN if the objective fails beside `θ̂`.
# `Inf` if the sdlog is at the end of the number range: below `sqrt(floatmin)` its square is
# not a normal floating-point number (one factor of 2 further down the reciprocal overflows),
# and near 1e-321 a step of `h` no longer changes the sdlog, so the slope cannot be read.
# Only a search that kept rising along the path gets that far.
function _dln_path_slope(negll, θ̂::AbstractVector, p::Integer, K::Integer, sp, cv,
                         it::Integer; h::Real = 1e-3)
    rr = rr_theta_len(p, K)
    iσ = p + rr + (it == 0 ? 1 : it)
    exp(θ̂[iσ]) < sqrt(floatmin(Float64)) && return Inf
    Λ̂ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
    at = τ -> begin
        a = exp(τ); θ = copy(θ̂); Λ = copy(Λ̂)
        for (i, t) in enumerate(sp)
            θ[t] = cv[i] + a * (θ̂[t] - cv[i])
            Λ[t, :] .*= a
        end
        θ[(p + 1):(p + rr)] = pack_lambda(Λ)
        θ[iσ] += τ
        negll(θ)
    end
    fp = at(h); fm = at(-h)
    return (_nll_failed(fp) || _nll_failed(fm)) ? NaN : (fp - fm) / (2h)
end

# Is the fit to be reported as having no finite maximum? Warns and returns `true` if so. A
# species with its own sdlog and equal positive values (or one common sdlog when every
# species with positive values has them equal) lets that sdlog go to 0 with the
# log-likelihood rising without limit.
# - `predictor = :separate`: multiplying `βc[t] - c`, row `t` of `Λc` and `σ[t]` by `α`
#   changes the log-likelihood by exactly `-n_t log α` at every parameter point, so no point
#   is stationary and the fit is not at a maximum whatever the search reported.
# - `predictor = :shared`: the same path rises in the limit, but the occurrence part also
#   depends on `β[t]` and a proper local maximum can exist beside the path. The fit is
#   reported only if the objective still rises along the path at the estimate, by at least
#   half of the `n_t` per unit of `log α` that the path gains in the limit (0 at a maximum),
#   or if the sdlog has run out of the number range, where that slope cannot be read.
# Pairs and larger groups of species can give the same defect (see the note); they are not
# tested here because the condition holds for most sparse tables.
# `found`: a vector that receives the species instead of the warning. The bootstrap passes one
# per refit and prints one warning for the whole call (`_warn_bootstrap_no_maximum`).
function _dln_unbounded(Y::AbstractMatrix, offset, predictor::Symbol, disp_group::Symbol,
                        negll, θ̂::AbstractVector, K::Integer;
                        found::Union{Nothing, Vector{Int}} = nothing)
    sp, np, cv, nvar = _dln_equal_positive_species(Y, offset)
    (isempty(sp) || (disp_group === :shared && nvar > 0)) && return false
    if predictor === :shared
        p = size(Y, 1)
        if disp_group === :shared
            _dln_path_slope(negll, θ̂, p, K, sp, cv, 0) >= 0.5 * sum(np) || return false
        else
            rising = [_dln_path_slope(negll, θ̂, p, K, sp[i:i], cv[i:i], sp[i]) >= 0.5 * np[i]
                      for i in eachindex(sp)]
            any(rising) || return false
            sp, np = sp[rising], np[rising]
        end
    end
    found === nothing || (append!(found, sp); return true)
    which = join(("$(sp[i]) ($(np[i]))" for i in 1:min(length(sp), 10)), ", ") *
            (length(sp) > 10 ? " and $(length(sp) - 10) more" : "")
    same = offset === nothing ? "equal" : "equal on the scale `log y - offset`"
    how = disp_group === :shared ?
        "Every species with positive values has all of them $same, so the one common sdlog " *
        "(disp_group = :shared) can go to 0" :
        "A species whose positive values are all $same (one positive value counts) lets its " *
        "own sdlog (disp_group = :species) go to 0"
    cure = disp_group === :shared ?
        "No species varies in its positive values, so no sdlog can be estimated." :
        "Leave these species out, or use one common sdlog (disp_group = :shared)."
    @warn "fit_delta_lognormal_gllvm: the likelihood has no finite maximum for these data, " *
          "so `converged` is false. $how, and the log-likelihood then rises without limit. " *
          "Species (row of Y, with its number of positive values in brackets): $which. The " *
          "estimates and `loglik` are where the search stopped, not a maximum. $cure"
    return true
end
# Entry check for the public two-part marginals (Q-F7-1). Every `_tp_pieces` branches on
# `y > 0`, so a NaN or negative entry took the zero branch and was scored as an observed
# zero, giving a finite number. The rule is the loose one the fitters apply to counts
# (`_tp_count_ok`: refuses NaN and negative values, nothing else), so the out-of-support
# draws the #504 bootstrap-verdict tests rely on (0.5, 1e300, N + 1) still fail softly.
_check_twopart_marginal_support(Y::AbstractMatrix, caller::AbstractString) =
    _check_twopart_support(caller, Y, _tp_count_ok, "a non-negative value")

"""
    fit_delta_lognormal_gllvm(Y; K, …) -> DeltaLogNormalFit

Fit a Delta-lognormal two-part GLLVM by L-BFGS on the two-part Laplace marginal
([`delta_lognormal_marginal_loglik_laplace`](@ref)). `Y` is p×n with `0` for
absences and positive reals otherwise. Finite-difference gradient; warm start =
`logit(empirical P(y>0))` occurrence intercepts + mean / SVD of the positive-part
log-responses + `σ₀ = sd(log y_{>0})`.

`predictor` selects the parameterisation (`:separate` default, or `:shared`):
- `:separate` (default, previous/only behaviour before this kwarg existed):
  independent occurrence (`βz`, `Λz = 0`) and positive-part (`βc`, `Λc`)
  predictors; optimises over `[βz; βc; vec(Λc); log σ]`.
- `:shared`: the counterpart's tied-predictor mode — ONE linear predictor
  `η = β + Λz` drives both
  parts (`βz ≡ βc ≡ β`, `Λz ≡ Λc ≡ Λ`), optimising over the smaller
  `[β; vec(Λ); log σ]`. This is a twin-parity-oriented, restrictive
  parameterisation (occurrence log-odds and log-abundance move together by
  construction), not a general-purpose recommendation over `:separate`. A
  supplied `offset` is threaded into BOTH `offsetz` and `offsetc` under
  `:shared` so the tie `ηz ≡ ηc` is preserved. A search that ends below a simple
  reference point is run once more from that point; `iterations` then counts the
  second search only.

`disp_group` selects the dispersion parameterisation (`:species` default, or
`:shared`) for grouped or species-specific dispersion:
- `:species` (default since `accept delta dispersion A`, 2026-09-24): one
  sdlog per species (`length(σ) == p`), matching gllvmTMB's per-trait
  `log_sigma_lognormal_delta`. Adds `p − 1` free parameters relative to
  `:shared`; the two nest (`:shared` is the `:species` model with all p
  sdlogs tied), so `:species` logLik ≥ `:shared` logLik on the same data up
  to optimiser noise. Composes with either `predictor` mode. **Existing code
  that called this fitter without an explicit `disp_group` will see σ change
  from a scalar to a length-p vector** — pass `disp_group = :shared`
  explicitly to keep the old one-scalar-per-model behaviour.
- `:shared` (previous default, before 2026-09-24; still available as an
  explicit opt-in): one scalar sdlog `σ` for every species.

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. For this family the two
curvatures are the same, so both selectors give the identical objective. This
holds under both `predictor` modes.

Data with no finite maximum. If a species has its own sdlog (`disp_group = :species`)
and its positive values are all equal, up to rounding, on the scale the model sees
(`log y - offset`; one positive value counts), the log-likelihood rises without limit
as that sdlog goes to 0. The same holds for one common sdlog when every species with
positive values has them equal. Under `predictor = :separate` such a fit is returned with
`converged = false` and one warning that names the species. Under
`predictor = :shared` a proper local maximum can exist as well, so the fit is reported
that way only if the search was still on the rising path when it stopped, or had run
that sdlog out of the number range (below 1.5e-154). The estimates and `loglik` are
returned as they are. Other data can have the same defect
(for `K >= 1`, two species that are both positive at one site only); those are not
tested.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref).
Start 1 is the usual SVD warm start; starts `2:n_init` use seeded lower-triangular
`0.3 * randn` loadings. Fit time is roughly `n_init` times the single-start time. A start
that throws is skipped; if all of starts `2:n_init` fail, the first fit is returned.
"""
function fit_delta_lognormal_gllvm(Y::AbstractMatrix{<:Real}; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_delta_lognormal_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_delta_lognormal_gllvm_start, Y, K, n_init, kwargs; startkw = :_Λ_init)
end

function _fit_delta_lognormal_gllvm_start(Y::AbstractMatrix{<:Real}; mask = nothing, K::Integer,
        offset = nothing,
        hessian::Symbol = :observed,
        predictor::Symbol = :separate,
        disp_group::Symbol = :species,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _unbounded_species::Union{Nothing, Vector{Int}} = nothing,
        _Λ_init = nothing)
    _refuse_mask_route("fit_delta_lognormal_gllvm", mask)
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = nothing,
                               caller = "fit_delta_lognormal_gllvm", maskable = false)
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_delta_lognormal_gllvm: hessian must be :observed or :fisher; got :$hessian"))
    predictor in (:separate, :shared) || throw(ArgumentError(
        "fit_delta_lognormal_gllvm: predictor must be :separate or :shared; got :$predictor"))
    disp_group in (:shared, :species) || throw(ArgumentError(
        "fit_delta_lognormal_gllvm: disp_group must be :shared or :species; got :$disp_group"))
    _check_twopart_support("fit_delta_lognormal_gllvm", Y, _tp_positive_ok, "0 or a finite positive real")
    rr = rr_theta_len(p, K)

    βz0 = Vector{Float64}(undef, p)
    βc0 = Vector{Float64}(undef, p)
    @inbounds for t in 1:p
        npres = count(>(0), view(Y, t, :))
        pr = clamp((npres + 0.5) / (n + 1), 1e-3, 1 - 1e-3)
        βz0[t] = log(pr / (1 - pr))
        s = 0.0; c = 0
        for j in 1:n
            if Y[t, j] > 0
                s += log(Y[t, j]); c += 1
            end
        end
        βc0[t] = c == 0 ? 0.0 : s / c
    end
    sumsq = 0.0; nres = 0
    sumsq_t = zeros(p); nres_t = zeros(Int, p)
    @inbounds for t in 1:p, j in 1:n
        if Y[t, j] > 0
            r = log(Y[t, j]) - βc0[t]
            sumsq += r^2; nres += 1
            sumsq_t[t] += r^2; nres_t[t] += 1
        end
    end
    σ0 = nres > 1 ? max(sqrt(sumsq / (nres - 1)), 0.1) : 0.5
    # Per-trait warm start (disp_group == :species): per-species sd(log y_{>0}),
    # falling back to the pooled σ0 for species with < 2 positive observations.
    σ0vec = [nres_t[t] > 1 ? max(sqrt(sumsq_t[t] / (nres_t[t] - 1)), 0.1) : σ0 for t in 1:p]
    ndisp = disp_group === :shared ? 1 : p
    Zc = [Y[t, j] > 0 ? log(Y[t, j]) - βc0[t] : 0.0 for t in 1:p, j in 1:n]
    _tp_offset_warmstart!(βc0, Zc, Y, offset)
    F = svd(Zc); kk = min(K, length(F.S))
    Λc0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λc0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end
    Λc0 = _n_init_loading_start(Λc0, _Λ_init, p, K, "fit_delta_lognormal_gllvm")
    logσ0 = disp_group === :shared ? [log(σ0)] : log.(σ0vec)

    if predictor === :separate
        θ0 = vcat(βz0, βc0, pack_lambda(Λc0), logσ0)
        negll = θ -> begin
            βz = θ[1:p]
            βc = θ[(p + 1):(2p)]
            Λc = unpack_lambda(θ[(2p + 1):(2p + rr)], p, K)
            σ = disp_group === :shared ? exp(θ[2p + rr + 1]) : exp.(θ[(2p + rr + 1):(2p + rr + ndisp)])
            _eta_above_clamp(βc, offset) && return 1e12   # #869: η-clamp plateau (log-scale positive part)
            v = try
                -delta_lognormal_marginal_loglik_laplace(Y, Λc, βz, βc, σ; offsetc = offset, hessian = hessian,
                                                         maxiter = newton_maxiter, tol = newton_tol)
            catch e
                e isa InterruptException && rethrow()
                1e12
            end
            isfinite(v) ? v : 1e12
        end
    else # :shared — one η = β + Λz drives both parts; offset threads to both parts symmetrically.
        β0 = 0.5 .* (βz0 .+ βc0)
        θ0 = vcat(β0, pack_lambda(Λc0), logσ0)
        negll = θ -> begin
            β = θ[1:p]
            Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
            σ = disp_group === :shared ? exp(θ[p + rr + 1]) : exp.(θ[(p + rr + 1):(p + rr + ndisp)])
            _eta_above_clamp(β, offset) && return 1e12   # #869: η-clamp plateau (log-scale positive part)
            v = try
                -delta_lognormal_marginal_loglik_laplace(Y, Λ, β, β, σ; Λz = Λ,
                        offsetz = offset, offsetc = offset, hessian = hessian,
                        maxiter = newton_maxiter, tol = newton_tol)
            catch e
                e isa InterruptException && rethrow()
                1e12
            end
            isfinite(v) ? v : 1e12
        end
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    if predictor === :shared
        # The shared start `β0` is the midpoint of the occurrence logit and the mean log
        # response. When the two are far apart (responses near 1e-6: logit about 1, mean log
        # about -14) the midpoint fits neither part, the first steps are very long, and the
        # search can stop where the line search cannot move: a point far below the optimum
        # that Optim still reports as converged (no change in x, gradient not small). The
        # optimum for such data has η near the occurrence logit and an sdlog wide enough to
        # reach log y, and that point is known in closed form. A fit that ends below it is
        # not at the maximum, so the search is run again from there. In simulations the second
        # search never ended below that point. A fit at or above it is returned as it was. That
        # does not prove it is at the maximum: the check is one-sided. The reference keeps the
        # loadings start and ignores the offset in the logit, so it is a valid point of the
        # model but not the best one of its kind. A first run
        # that ended on the failure sentinel is left as the failure it is.
        θocc = vcat(βz0, pack_lambda(Λc0), _dln_shared_occ_logσ(Y, βz0, offset, logσ0, disp_group))
        if !_nll_failed(Optim.minimum(res)) && Optim.minimum(res) > negll(θocc)
            res = Optim.optimize(negll, θocc, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                                 autodiff = :finite)
        end
    end
    θ̂ = Optim.minimizer(res)
    # Read here, before the estimates are unpacked: `negll` assigns to the same local names
    # (`β`, `Λc`, `σ`, ...), so a call made after that point would change what is returned.
    unbounded = _dln_unbounded(Y, offset, predictor, disp_group, negll, θ̂, K;
                               found = _unbounded_species)
    if predictor === :separate
        βz = θ̂[1:p]; βc = θ̂[(p + 1):(2p)]
        Λc = unpack_lambda(θ̂[(2p + 1):(2p + rr)], p, K)
        σ = disp_group === :shared ? exp(θ̂[2p + rr + 1]) : exp.(θ̂[(2p + rr + 1):(2p + rr + ndisp)])
    else
        β = θ̂[1:p]
        Λc = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
        σ = disp_group === :shared ? exp(θ̂[p + rr + 1]) : exp.(θ̂[(p + rr + 1):(p + rr + ndisp)])
        βz = β; βc = β
    end
    ll, conv, iters = _fit_verdict(res)
    conv = _eta_cap_verdict(conv, LogLink(), βc, offset; caller = "fit_delta_lognormal_gllvm")
    # A species with no finite maximum is already reported; only the remaining fits can stall.
    conv = !unbounded && _tp_stall_verdict(conv, res; caller = "fit_delta_lognormal_gllvm")
    return DeltaLogNormalFit(βz, βc, Λc, σ, ll, conv, iters, predictor, disp_group,
                             _stored_offset(offset))
end

# ---------------------------------------------------------------------------
# Hurdle-Poisson — occurrence Bernoulli × ZERO-TRUNCATED Poisson count.
# P(y=0)=1−π, P(y=k)=π·Poisson(k;μ)/(1−e^{−μ}) for k≥1, π=logistic(η^z), μ=exp(η^c).
# Positive-block score/weight use the truncated mean μ_tr=μ/(1−e^{−μ}) and its
# variance Var_tr = μ_tr(1+μ−μ_tr): s^c = y−μ_tr, W^c = Var_tr (y>0; 0 for y=0).
# ---------------------------------------------------------------------------

"""
    HurdlePoisson()

Marker for the Hurdle-Poisson two-part family (Bernoulli occurrence × zero-truncated
Poisson count).
"""
struct HurdlePoisson end

function _tp_pieces(::HurdlePoisson, y, ηz, ηc)
    π = inv(one(ηz) + exp(-ηz))
    Wz = π * (one(π) - π)
    if y > 0
        μ = exp(ηc)
        # 1 − e^{−μ} by `expm1`: `1 - exp(-μ)` loses its leading digits for small μ
        # (relative error about eps/μ: 1e-3 at η^c = −30), which gave the score the
        # wrong sign, a negative weight and a log-density error of up to 1.7e-4 per cell.
        nz = -expm1(-μ)
        μtr = μ / nz                             # zero-truncated mean
        Wc = μtr * (1 + μ - μtr)                 # zero-truncated variance ≥ 0
        logf = log(π) + logpdf(Poisson(μ), Int(y)) - log(nz)
        return (one(π) - π, y - μtr, Wz, Wc, logf)
    else
        return (-π, zero(ηc), Wz, zero(ηc), _tp_log1m_logistic(ηz, π))
    end
end

"""
    hurdle_poisson_marginal_loglik_laplace(Y, Λc, βz, βc; Λz=nothing, kwargs...) -> Float64

Total two-part Laplace log-marginal for a Hurdle-Poisson GLLVM (occurrence
`π=logistic(β^z)`, intercept-only by default; zero-truncated Poisson count with
`μ=exp(β^c+Λ_c z)`). `Y` is p×n integer counts (`0`=absence). `Λc=0` ⇒ exact
independent hurdle-Poisson loglik.
"""
function hurdle_poisson_marginal_loglik_laplace(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector;
        Λz::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    p, K = size(Λc)
    _check_twopart_marginal_support(Y, "hurdle_poisson_marginal_loglik_laplace")
    Λz_ = Λz === nothing ? zeros(p, K) : Λz
    return twopart_marginal_loglik_laplace(HurdlePoisson(), Y, Λz_, Λc, βz, βc; kwargs...)
end

"""
    HurdlePoissonFit

Result of [`fit_hurdle_poisson_gllvm`](@ref): occurrence logits `βz`, count log-mean
intercepts `βc`, count loadings `Λc`, `loglik`, `converged`, `iterations`, and
`offset`, the p×n training offset on the count predictor (`nothing` when the fit had
none), which [`predict`](@ref) and [`getLV`](@ref) use by default.
"""
struct HurdlePoissonFit
    βz::Vector{Float64}
    βc::Vector{Float64}
    Λc::Matrix{Float64}
    loglik::Float64
    converged::Bool
    iterations::Int
    offset::Union{Nothing,Matrix{Float64}}   # training count offset (p×n); `nothing` = none
end
# Pre-offset compat tier: no stored training offset.
HurdlePoissonFit(βz, βc, Λc, loglik, converged, iterations) =
    HurdlePoissonFit(βz, βc, Λc, loglik, converged, iterations, nothing)

function Base.show(io::IO, f::HurdlePoissonFit)
    p, K = size(f.Λc)
    print(io, "HurdlePoissonFit(p=", p, ", K=", K,
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_hurdle_poisson_gllvm(Y; K, …) -> HurdlePoissonFit

Fit a Hurdle-Poisson two-part GLLVM by L-BFGS over `[βz; βc; vec(Λc)]` (Λz=0).
`Y` p×n integer counts. Finite-difference gradient; warm start =
`logit(empirical P(y>0))` + `log` mean positive count + SVD loadings.

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. For this family the two
curvatures are the same, so both selectors give the identical objective.

A species with no non-zero count has no finite presence intercept: the fit keeps its
numbers, warns, and is reported `converged = false` (#1466).

A `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds real numbers is narrowed to its concrete type first; a cell that is not a number (a `String`, `nothing`, `missing`) is an `ArgumentError` naming the cell.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref).
Start 1 is the usual SVD warm start; starts `2:n_init` use seeded lower-triangular
`0.3 * randn` loadings. Fit time is roughly `n_init` times the single-start time. A start
that throws is skipped; if all of starts `2:n_init` fail, the first fit is returned.
"""
function fit_hurdle_poisson_gllvm(Y::AbstractMatrix{<:Real}; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_hurdle_poisson_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_hurdle_poisson_gllvm_start, Y, K, n_init, kwargs; startkw = :_Λ_init)
end

function _fit_hurdle_poisson_gllvm_start(Y::AbstractMatrix{<:Real}; mask = nothing, K::Integer,
        offset = nothing,
        hessian::Symbol = :observed,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _warn_zero_columns::Bool = true,
        _Λ_init = nothing)
    Y = _ordinary_response(Y; caller = "fit_hurdle_poisson_gllvm")
    _refuse_mask_route("fit_hurdle_poisson_gllvm", mask)
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = nothing,
                               caller = "fit_hurdle_poisson_gllvm", maskable = false)
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_hurdle_poisson_gllvm: hessian must be :observed or :fisher; got :$hessian"))
    _check_twopart_counts("fit_hurdle_poisson_gllvm", Y, "non-negative integer counts")
    _warn_zero_columns && _warn_all_zero_count_columns(Y, nothing; caller = "fit_hurdle_poisson_gllvm")
    rr = rr_theta_len(p, K)
    βz0 = Vector{Float64}(undef, p); βc0 = Vector{Float64}(undef, p)
    @inbounds for t in 1:p
        npres = count(>(0), view(Y, t, :))
        pr = clamp((npres + 0.5) / (n + 1), 1e-3, 1 - 1e-3)
        βz0[t] = log(pr / (1 - pr))
        s = 0.0; c = 0
        for j in 1:n
            if Y[t, j] > 0
                s += Y[t, j]; c += 1
            end
        end
        βc0[t] = c == 0 ? 0.0 : log(max(s / c, 1.0))
    end
    Zc = [Y[t, j] > 0 ? log(max(Y[t, j], 0.5)) - βc0[t] : 0.0 for t in 1:p, j in 1:n]
    _tp_offset_warmstart!(βc0, Zc, Y, offset)
    F = svd(Zc); kk = min(K, length(F.S))
    Λc0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λc0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end
    Λc0 = _n_init_loading_start(Λc0, _Λ_init, p, K, "fit_hurdle_poisson_gllvm")

    θ0 = vcat(βz0, βc0, pack_lambda(Λc0))
    function negll(θ)
        βz = θ[1:p]; βc = θ[(p + 1):(2p)]
        Λc = unpack_lambda(θ[(2p + 1):(2p + rr)], p, K)
        _eta_above_clamp(βc, offset) && return 1e12   # #869: η-clamp plateau (log-link count part)
        v = try
            -hurdle_poisson_marginal_loglik_laplace(Y, Λc, βz, βc; offsetc = offset, hessian = hessian,
                                                    maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    βz = θ̂[1:p]; βc = θ̂[(p + 1):(2p)]
    Λc = unpack_lambda(θ̂[(2p + 1):(2p + rr)], p, K)
    ll, conv, iters = _fit_verdict(res)
    conv = _eta_cap_verdict(conv, LogLink(), βc, offset; caller = "fit_hurdle_poisson_gllvm")
    conv = _converged_veto_all_zero_columns(conv, Y, nothing, _warn_zero_columns)
    return HurdlePoissonFit(βz, βc, Λc, ll, conv, iters, _stored_offset(offset))
end

# ---------------------------------------------------------------------------
# Hurdle-NB — occurrence Bernoulli × zero-truncated negative-binomial (NB2) count
# with shared dispersion r (Var = μ + μ²/r). p0=(r/(r+μ))^r; μ_tr=μ/(1−p0);
# s^c=y−μ_tr; W^c=(V+μ²)/(1−p0)−μ_tr², V=μ+μ²/r (y>0; 0 for y=0). r→∞ ⇒ Hurdle-Poisson.
# ---------------------------------------------------------------------------

"""
    HurdleNB(r = 10.0)

Marker for the Hurdle-NB family (Bernoulli occurrence × zero-truncated NB2 count,
shared dispersion `r`). Use with the unified entry point:

```julia
fit_gllvm(Y; family = HurdleNB(), K = 2)
fit_gllvm(Y; family = HurdleNB(99.0), K = 2)   # same fit — r is a tag payload
gllvm(@formula(y ~ 1), Y, site_data; family = HurdleNB(), K = 2)
```

The marker's `r` field is a **tag payload** — it is never read by
[`fit_gllvm`](@ref) / [`fit_hurdle_nb_gllvm`](@ref); the shared dispersion is
always estimated. There is no `r_init` keyword. `HurdleNB()` is the public
convenience (`10.0` matches the named fitter's hardcoded start). Named fitter
[`fit_hurdle_nb_gllvm`](@ref) remains available. +X, `disp_group`, and
`row_eff` are not admitted on this surface.
"""
struct HurdleNB
    r::Float64
end

# Public-call convenience (mirrors `NB1()` / `HurdlePoisson()` / `COMPoisson()`):
# r is never read on the `fit_gllvm` route. 10.0 matches the fitter start.
HurdleNB() = HurdleNB(10.0)

function _tp_pieces(f::HurdleNB, y, ηz, ηc)
    π = inv(one(ηz) + exp(-ηz))
    Wz = π * (one(π) - π)
    if y > 0
        μ = exp(ηc); r = f.r
        # Zero-truncated NB2 mean, variance and log-pmf from the `TruncatedNegBin2` kernel
        # (truncated_nbinom2.jl), which forms 1 − p0 as −expm1(−r·log1p(μ/r)) and the pmf
        # from μ/r. The earlier `1 - (r/(r+μ))^r` here lost its leading digits for small μ
        # (score error 1.4e-3 at η^c = −30 against a true value below 1e-13), and
        # `logpdf(NegativeBinomial(r, r/(r+μ)), y)` forms log(1 − p) from a rounded p (an
        # error of about y·eps/μ that the old `log1p(-p0)` happened to cancel).
        μtr, var_tr = _truncnb2_mean_var(μ, r)
        # NB2 chain-rule factor a = r/(r+μ): ∂logf/∂η^c = a·(y − μtr), with expected
        # information a²·Var_tr (as `TruncatedNegBin2`, truncated_nbinom2.jl). Before #484
        # the factor was missing, so the score was not the derivative of `logf` and the
        # mode search converged to a point that is not the posterior mode.
        a = r / (r + μ)
        Wc = a^2 * var_tr
        logf = log(π) + _glm_logpdf(TruncatedNegBin2(r), μ, 1, y)
        return (one(π) - π, a * (y - μtr), Wz, Wc, logf)
    else
        return (-π, zero(ηc), Wz, zero(ηc), _tp_log1m_logistic(ηz, π))
    end
end

"""
    hurdle_nb_marginal_loglik_laplace(Y, Λc, βz, βc, r; Λz=nothing, kwargs...) -> Float64

Two-part Laplace log-marginal for a Hurdle-NB GLLVM. `Λc=0` ⇒ exact independent
hurdle-NB loglik; as `r→∞` tends to the Hurdle-Poisson marginal.
"""
function hurdle_nb_marginal_loglik_laplace(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, r::Real;
        Λz::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    p, K = size(Λc)
    _check_twopart_marginal_support(Y, "hurdle_nb_marginal_loglik_laplace")
    Λz_ = Λz === nothing ? zeros(p, K) : Λz
    return twopart_marginal_loglik_laplace(HurdleNB(float(r)), Y, Λz_, Λc, βz, βc; kwargs...)
end

"""
    HurdleNBFit

Result of [`fit_hurdle_nb_gllvm`](@ref): `βz`, `βc`, `Λc`, dispersion `r`, `loglik`,
`converged`, `iterations`.
`offset` is the p×n training offset on the count / positive-part predictor `η^c` (`nothing`
when the fit had none); [`predict`](@ref), [`getLV`](@ref) and `residuals` use it by default.
"""
struct HurdleNBFit
    βz::Vector{Float64}
    βc::Vector{Float64}
    Λc::Matrix{Float64}
    r::Float64
    loglik::Float64
    converged::Bool
    iterations::Int
    offset::Union{Nothing,Matrix{Float64}}   # training count offset (p×n); `nothing` = none
    size_flagged::Bool   # `converged` is false only because the NB2 size is flagged (#2020, #2046)
end
# Pre-offset compat tier: no stored training offset.
HurdleNBFit(βz, βc, Λc, r, loglik, converged, iterations) =
    HurdleNBFit(βz, βc, Λc, r, loglik, converged, iterations, nothing)
HurdleNBFit(βz, βc, Λc, r, loglik, converged, iterations, offset) =
    HurdleNBFit(βz, βc, Λc, r, loglik, converged, iterations, offset, false)

function Base.show(io::IO, f::HurdleNBFit)
    p, K = size(f.Λc)
    print(io, "HurdleNBFit(p=", p, ", K=", K, ", r=", round(f.r; sigdigits = 4),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_hurdle_nb_gllvm(Y; K, …) -> HurdleNBFit

Fit a Hurdle-NB two-part GLLVM by L-BFGS over `[βz; βc; vec(Λc); log r]` (Λz=0).

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. For this family no observed
count-part weight is implemented yet, so both selectors give the identical
Fisher-weight objective, which differs from TMB's.

The shared NB2 size `r` is checked after the fit: when `r` is above 1e6, or the Wald standard error of
`log r` (from a finite-difference Hessian of the fit's objective) is above 5, the data show no
overdispersion that `r` could measure and the likelihood is flat in `r`. The fit is then reported with
`converged = false` and one warning, every estimate is kept, and `confint` returns `NaN` for the
standard error and Wald limits of `r` only.

A `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds real numbers is narrowed to its concrete type first; a cell that is not a number (a `String`, `nothing`, `missing`) is an `ArgumentError` naming the cell.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref).
Start 1 is the usual SVD warm start; starts `2:n_init` use seeded lower-triangular
`0.3 * randn` loadings. Fit time is roughly `n_init` times the single-start time. A start
that throws is skipped; if all of starts `2:n_init` fail, the first fit is returned.
"""
function fit_hurdle_nb_gllvm(Y::AbstractMatrix{<:Real}; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_hurdle_nb_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_hurdle_nb_gllvm_start, Y, K, n_init, kwargs; startkw = :_Λ_init)
end

function _fit_hurdle_nb_gllvm_start(Y::AbstractMatrix{<:Real}; mask = nothing, K::Integer,
        offset = nothing,
        hessian::Symbol = :observed,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _Λ_init = nothing, _flag_flat_size::Bool = true)
    Y = _ordinary_response(Y; caller = "fit_hurdle_nb_gllvm")
    _refuse_mask_route("fit_hurdle_nb_gllvm", mask)
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = nothing,
                               caller = "fit_hurdle_nb_gllvm", maskable = false)
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_hurdle_nb_gllvm: hessian must be :observed or :fisher; got :$hessian"))
    _check_twopart_counts("fit_hurdle_nb_gllvm", Y, "non-negative integer counts")
    rr = rr_theta_len(p, K)
    βz0 = Vector{Float64}(undef, p); βc0 = Vector{Float64}(undef, p)
    @inbounds for t in 1:p
        npres = count(>(0), view(Y, t, :))
        pr = clamp((npres + 0.5) / (n + 1), 1e-3, 1 - 1e-3)
        βz0[t] = log(pr / (1 - pr))
        s = 0.0; c = 0
        for j in 1:n
            if Y[t, j] > 0
                s += Y[t, j]; c += 1
            end
        end
        βc0[t] = c == 0 ? 0.0 : log(max(s / c, 1.0))
    end
    Zc = [Y[t, j] > 0 ? log(max(Y[t, j], 0.5)) - βc0[t] : 0.0 for t in 1:p, j in 1:n]
    _tp_offset_warmstart!(βc0, Zc, Y, offset)
    F = svd(Zc); kk = min(K, length(F.S))
    Λc0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λc0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end
    Λc0 = _n_init_loading_start(Λc0, _Λ_init, p, K, "fit_hurdle_nb_gllvm")
    θ0 = vcat(βz0, βc0, pack_lambda(Λc0), log(10.0))
    function negll(θ)
        βz = θ[1:p]; βc = θ[(p + 1):(2p)]
        Λc = unpack_lambda(θ[(2p + 1):(2p + rr)], p, K)
        r = exp(θ[2p + rr + 1])
        _eta_above_clamp(βc, offset) && return 1e12   # #869: η-clamp plateau (log-link count part)
        v = try
            -hurdle_nb_marginal_loglik_laplace(Y, Λc, βz, βc, r; offsetc = offset, hessian = hessian,
                                               maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    se_logr = _flag_flat_size && Optim.converged(res) ? _nb2_size_logse(negll, Optim.minimizer(res)) : NaN
    θ̂ = Optim.minimizer(res)
    βz = θ̂[1:p]; βc = θ̂[(p + 1):(2p)]
    Λc = unpack_lambda(θ̂[(2p + 1):(2p + rr)], p, K)
    r = exp(θ̂[2p + rr + 1])
    ll, conv, iters = _fit_verdict(res)
    conv = _eta_cap_verdict(conv, LogLink(), βc, offset; caller = "fit_hurdle_nb_gllvm")
    converged_before_size = conv
    conv = _nb2_size_flat_verdict(conv, se_logr, r; caller = "fit_hurdle_nb_gllvm")
    return HurdleNBFit(βz, βc, Λc, r, ll, conv, iters, _stored_offset(offset),
                       converged_before_size && !conv)
end

# ---------------------------------------------------------------------------
# Delta-Gamma family — occurrence Bernoulli × positive Gamma (log-link mean).
# P(y=0)=1−π, density for y>0 = π·Gamma(y; shape α, scale μ/α), so E[y|y>0]=μ,
# Var[y|y>0]=μ²/α, μ=exp(η^c), π=logistic(η^z). The positive-block score/weight
# are the Gamma GLM pieces (log link, V(μ)=μ²/α): s^c=α(y−μ)/μ, W^c=α (y>0; 0 for
# y=0) — the expected-information weight, exactly as in families/gamma.jl. This is
# the second Delta family: same occurrence block as Delta-lognormal, Gamma swapped
# in for the positive part.
# ---------------------------------------------------------------------------

"""
    DeltaGamma(α = 1.0)

Marker for the Delta-Gamma two-part family (Bernoulli occurrence × positive
Gamma with log-link mean). Use with the unified entry point:

```julia
fit_gllvm(Y; family = DeltaGamma(), K = 2)
fit_gllvm(Y; family = DeltaGamma(4.0), K = 2)   # same fit — α is a tag payload
gllvm(@formula(y ~ 1), Y, site_data; family = DeltaGamma(), K = 2)
```

The marker's `α` field is a **tag payload** — it is never read by
[`fit_gllvm`](@ref) / [`fit_delta_gamma_gllvm`](@ref); the shared shape is
always estimated (`Var = μ²/α`, `μ = exp(η^c)`). Pass `DeltaGamma()` so the
public call need not invent a shape that is never read from the family
instance.

Named fitter [`fit_delta_gamma_gllvm`](@ref) remains available. +X,
`disp_group`, and `row_eff` are not admitted on this surface.
"""
struct DeltaGamma
    α::Float64
end

DeltaGamma() = DeltaGamma(1.0)

function _tp_pieces(f::DeltaGamma, y, ηz, ηc)
    π = inv(one(ηz) + exp(-ηz))                 # occurrence prob = logistic(η^z)
    Wz = π * (one(π) - π)
    if y > 0
        α = f.α
        μ = exp(ηc)                             # mean (log link)
        sc = α * (y - μ) / μ                    # ∂logf/∂η^c (Gamma GLM, log link)
        return (one(π) - π, sc, Wz, α,
                log(π) + logpdf(Gamma(α, μ / α), y))
    else
        return (-π, zero(ηc), Wz, zero(ηc), _tp_log1m_logistic(ηz, π))
    end
end

# DeltaGamma: the positive part is Gamma(α, μ/α) at the log link, whose observed
# curvature is α·y/μ. Rather than re-derive it, reuse the already-verified
# implementation in `grouped_dispersion.jl` (`_gamma_grouped_laplace_weight`), which
# is the same formula under test elsewhere in the package.
function _tp_observed_Wc(f::DeltaGamma, y, ηc, Wc)
    y > 0 || return Wc          # absence cells contribute nothing to the positive part
    μ = exp(ηc)
    return _gamma_grouped_laplace_weight(:observed, Gamma(f.α, 1.0), μ, μ, y, LogLink())
end


"""
    delta_gamma_marginal_loglik_laplace(Y, Λc, βz, βc, α; Λz=nothing, kwargs...) -> Float64

Total two-part Laplace log-marginal for a Delta-Gamma GLLVM: occurrence probability
`π = logistic(β^z + Λ_z z)` (intercept-only by default, `Λ_z = 0`) times a positive
Gamma with mean `μ = exp(β^c + Λ_c z)` and shape `α` (`Var = μ²/α`). `Y` is p×n with
`0` for absences and positive reals for the positive part. With `Λ_c = 0` (and
`Λ_z = 0`) this reduces exactly to the independent two-part-regression log-likelihood.
"""
function delta_gamma_marginal_loglik_laplace(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, α::Real;
        Λz::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    p, K = size(Λc)
    _check_twopart_marginal_support(Y, "delta_gamma_marginal_loglik_laplace")
    Λz_ = Λz === nothing ? zeros(p, K) : Λz
    return twopart_marginal_loglik_laplace(DeltaGamma(float(α)), Y, Λz_, Λc, βz, βc; kwargs...)
end

"""
    delta_gamma_marginal_loglik_laplace(Y, Λc, βz, βc, α::AbstractVector; Λz=nothing, kwargs...) -> Float64

Per-trait-dispersion variant (`length(α) == p`, gllvmTMB's `log_phi_gamma_delta`,
`gllvmTMB.cpp:1195-1196`, length `n_traits`): species `t` gets its own shape `α[t]`
rather than one shared scalar. With a constant `α` this equals the shared-scalar
method above to machine precision (same `_tp_pieces` density per species, only the
dispersion lookup changes).
"""
function delta_gamma_marginal_loglik_laplace(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, α::AbstractVector;
        Λz::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    p, K = size(Λc)
    length(α) == p || throw(ArgumentError("length(α)=$(length(α)) must equal p=$p"))
    _check_twopart_marginal_support(Y, "delta_gamma_marginal_loglik_laplace")
    Λz_ = Λz === nothing ? zeros(p, K) : Λz
    fams = DeltaGamma.(float.(α))
    return twopart_marginal_loglik_laplace(fams, Y, Λz_, Λc, βz, βc; kwargs...)
end

"""
    DeltaGammaFit

Result of [`fit_delta_gamma_gllvm`](@ref): occurrence logits `βz` (length p),
positive-part log-mean intercepts `βc` (length p), positive-part loadings `Λc`
(p×K), the shape `α` (`Var = μ²/α`; a `Float64` under `disp_group == :shared`,
or a length-p `Vector{Float64}` under `disp_group == :species`), the maximised
`loglik`, `converged`, `iterations`, `predictor` (`:separate` default or
`:shared`), and `disp_group` (`:species` default, matching R gllvmTMB's
per-trait dispersion — `:shared` remains available as an explicit opt-in).
(`Λz = 0` —
occurrence is intercept-only — under `predictor == :separate`. Under
`predictor == :shared` (the gllvmTMB twin-identity mode: one linear predictor
drives both parts, `gllvmTMB.cpp:2831-2844`), `βz === βc` and `Λc` IS the
shared loadings matrix (also equal to `Λz`) — read `f.βc`/`f.Λc` as "the one
shared predictor" in that mode, `f.βz` is the identical array, not an
independent estimate.)
`offset` is the p×n training offset on the positive-part predictor `η^c` (`nothing` when
the fit had none); [`predict`](@ref), [`getLV`](@ref) and `residuals` use it by default.
`hessian` is the Laplace log-det curvature the fit was made with (`:observed` or `:fisher`);
`confint` rebuilds the same objective from it.
`variational` is `true` for a fit from [`fit_delta_gamma_gllvm_va`](@ref): its `loglik` is the maximised lower
bound (ELBO) on the marginal log-likelihood, not the log-likelihood itself.
"""
struct DeltaGammaFit
    βz::Vector{Float64}
    βc::Vector{Float64}
    Λc::Matrix{Float64}
    α::Union{Float64, Vector{Float64}}
    loglik::Float64
    converged::Bool
    iterations::Int
    predictor::Symbol
    disp_group::Symbol
    offset::Union{Nothing,Matrix{Float64}}   # training count offset (p×n); `nothing` = none
    hessian::Symbol   # the Laplace log-det curvature this fit's objective used
    variational::Bool   # made by a variational fitter: `loglik` is then a lower bound (ELBO)
end
# Before the `variational` field (11 positional args): not a variational fit.
DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations, predictor, disp_group, offset, hessian) =
    DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations, predictor, disp_group, offset, hessian, false)

# Positional-compat constructors (hessian::Symbol precedent, e.g. binomial.jl):
# old 7-/8-arg call sites default the newly-appended trailing field(s).
DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations) =
    DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations, :separate, :shared)
DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations, predictor) =
    DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations, predictor, :shared)
# Pre-offset compat tier (9 positional args): no stored training offset.
DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations, predictor, disp_group) =
    DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations, predictor, disp_group, nothing)
# Pre-`hessian` compat tier (10 positional args): the default curvature.
DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations, predictor, disp_group, offset) =
    DeltaGammaFit(βz, βc, Λc, α, loglik, converged, iterations, predictor, disp_group, offset, :observed)

function Base.show(io::IO, f::DeltaGammaFit)
    p, K = size(f.Λc)
    αstr = f.α isa Real ? string(round(f.α; sigdigits = 4)) : "per-trait"
    print(io, "DeltaGammaFit(p=", p, ", K=", K, ", α=", αstr,
          f.variational ? ", ELBO=" : ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_delta_gamma_gllvm(Y; K, …) -> DeltaGammaFit

Fit a Delta-Gamma two-part GLLVM by L-BFGS on the two-part Laplace marginal
([`delta_gamma_marginal_loglik_laplace`](@ref)), jointly estimating the shape
`α`. `Y` is p×n with `0` for absences and positive reals otherwise.
Finite-difference gradient; warm start = `logit(empirical P(y>0))` occurrence
intercepts + `log` mean positive value as log-mean intercepts + SVD of
positive-part log-residuals as loadings + a method-of-moments `α₀` from the
standardised positives.

`predictor` selects the parameterisation (`:separate` default, or `:shared`):
- `:separate` (default, previous/only behaviour before this kwarg existed):
  independent occurrence (`βz`, `Λz = 0`) and positive-part (`βc`, `Λc`)
  predictors; optimises over `[βz; βc; vec(Λc); log α]`.
- `:shared`: the counterpart's tied-predictor mode — ONE linear predictor
  `η = β + Λz` drives both
  parts (`βz ≡ βc ≡ β`, `Λz ≡ Λc ≡ Λ`), optimising over the smaller
  `[β; vec(Λ); log α]`. This is a twin-parity-oriented, restrictive
  parameterisation (occurrence log-odds and log-abundance move together by
  construction), not a general-purpose recommendation over `:separate`. A
  supplied `offset` is threaded into BOTH `offsetz` and `offsetc` under
  `:shared` so the tie `ηz ≡ ηc` is preserved.

`disp_group` selects the dispersion parameterisation (`:species` default, or
`:shared`) for grouped or species-specific dispersion:
- `:species` (default since `accept delta dispersion A`, 2026-09-24): one
  shape per species (`length(α) == p`), matching gllvmTMB's per-trait
  `log_phi_gamma_delta`. Adds `p − 1` free parameters relative to `:shared`;
  the two nest (`:shared` is the `:species` model with all p shapes tied), so
  `:species` logLik ≥ `:shared` logLik on the same data up to optimiser
  noise. Composes with either `predictor` mode. **Existing code that called
  this fitter without an explicit `disp_group` will see α change from a
  scalar to a length-p vector** — pass `disp_group = :shared` explicitly to
  keep the old one-scalar-per-model behaviour.
- `:shared` (previous default, before 2026-09-24; still available as an
  explicit opt-in): one scalar shape `α` for every species.

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. The Gamma part has its own
observed weight, so the two selectors genuinely differ here. This holds under both `predictor` modes.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref).
Start 1 is the usual SVD warm start; starts `2:n_init` use seeded lower-triangular
`0.3 * randn` loadings. Fit time is roughly `n_init` times the single-start time. A start
that throws is skipped; if all of starts `2:n_init` fail, the first fit is returned.
"""
function fit_delta_gamma_gllvm(Y::AbstractMatrix{<:Real}; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_delta_gamma_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_delta_gamma_gllvm_start, Y, K, n_init, kwargs; startkw = :_Λ_init)
end

function _fit_delta_gamma_gllvm_start(Y::AbstractMatrix{<:Real}; mask = nothing, K::Integer,
        offset = nothing, hessian::Symbol = :observed,
        predictor::Symbol = :separate,
        disp_group::Symbol = :species,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _Λ_init = nothing)
    _refuse_mask_route("fit_delta_gamma_gllvm", mask)
    # Validated up front: the objective wraps its body in a try/catch that converts any
    # throw into a large penalty, so a typo'd symbol would otherwise be laundered into
    # a converged-looking garbage fit.
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_delta_gamma_gllvm: hessian must be :observed or :fisher; got :$hessian"))
    predictor in (:separate, :shared) || throw(ArgumentError(
        "fit_delta_gamma_gllvm: predictor must be :separate or :shared; got :$predictor"))
    disp_group in (:shared, :species) || throw(ArgumentError(
        "fit_delta_gamma_gllvm: disp_group must be :shared or :species; got :$disp_group"))
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = nothing,
                               caller = "fit_delta_gamma_gllvm", maskable = false)
    _check_twopart_support("fit_delta_gamma_gllvm", Y, _tp_positive_ok, "0 or a finite positive real")
    rr = rr_theta_len(p, K)

    βz0 = Vector{Float64}(undef, p); βc0 = Vector{Float64}(undef, p)
    @inbounds for t in 1:p
        npres = count(>(0), view(Y, t, :))
        pr = clamp((npres + 0.5) / (n + 1), 1e-3, 1 - 1e-3)
        βz0[t] = log(pr / (1 - pr))
        s = 0.0; c = 0
        for j in 1:n
            if Y[t, j] > 0
                s += Y[t, j]; c += 1
            end
        end
        βc0[t] = c == 0 ? 0.0 : log(max(s / c, 1e-6))
    end
    # method-of-moments shape from standardised positives r = y/μ̂ (mean≈1, Var≈1/α)
    sumsq = 0.0; nres = 0
    sumsq_t = zeros(p); nres_t = zeros(Int, p)
    @inbounds for t in 1:p
        μt = exp(βc0[t])
        for j in 1:n
            if Y[t, j] > 0
                r = Y[t, j] / μt - 1.0
                sumsq += r^2; nres += 1
                sumsq_t[t] += r^2; nres_t[t] += 1
            end
        end
    end
    α0 = nres > 1 ? clamp((nres - 1) / sumsq, 0.1, 100.0) : 1.0
    # Per-trait warm start (disp_group == :species): per-species method-of-moments
    # shape, falling back to the pooled α0 for species with < 2 positive observations.
    α0vec = [nres_t[t] > 1 ? clamp((nres_t[t] - 1) / sumsq_t[t], 0.1, 100.0) : α0 for t in 1:p]
    ndisp = disp_group === :shared ? 1 : p
    Zc = [Y[t, j] > 0 ? log(max(Y[t, j], 1e-6)) - βc0[t] : 0.0 for t in 1:p, j in 1:n]
    # Offset (on the positive-part predictor η^c = β^c + offset + Λ^c z): remove it from
    # the intercept start and from the residual the loadings' SVD start sees.
    _tp_offset_warmstart!(βc0, Zc, Y, offset)
    F = svd(Zc); kk = min(K, length(F.S))
    Λc0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λc0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end
    Λc0 = _n_init_loading_start(Λc0, _Λ_init, p, K, "fit_delta_gamma_gllvm")

    logα0 = disp_group === :shared ? [log(α0)] : log.(α0vec)

    if predictor === :separate
        θ0 = vcat(βz0, βc0, pack_lambda(Λc0), logα0)
        negll = θ -> begin
            βz = θ[1:p]; βc = θ[(p + 1):(2p)]
            Λc = unpack_lambda(θ[(2p + 1):(2p + rr)], p, K)
            α = disp_group === :shared ? exp(θ[2p + rr + 1]) : exp.(θ[(2p + rr + 1):(2p + rr + ndisp)])
            _eta_above_clamp(βc, offset) && return 1e12   # #869: η-clamp plateau (log-link positive part)
            v = try
                -delta_gamma_marginal_loglik_laplace(Y, Λc, βz, βc, α; offsetc = offset,
                                                     hessian = hessian,
                                                     maxiter = newton_maxiter, tol = newton_tol)
            catch e
                e isa InterruptException && rethrow()
                1e12
            end
            isfinite(v) ? v : 1e12
        end
    else # :shared — one η = β + Λz drives both parts; offset threads to both parts symmetrically.
        β0 = 0.5 .* (βz0 .+ βc0)
        θ0 = vcat(β0, pack_lambda(Λc0), logα0)
        negll = θ -> begin
            β = θ[1:p]
            Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
            α = disp_group === :shared ? exp(θ[p + rr + 1]) : exp.(θ[(p + rr + 1):(p + rr + ndisp)])
            _eta_above_clamp(β, offset) && return 1e12   # #869: η-clamp plateau (log-link positive part)
            v = try
                -delta_gamma_marginal_loglik_laplace(Y, Λ, β, β, α; Λz = Λ,
                        offsetz = offset, offsetc = offset, hessian = hessian,
                        maxiter = newton_maxiter, tol = newton_tol)
            catch e
                e isa InterruptException && rethrow()
                1e12
            end
            isfinite(v) ? v : 1e12
        end
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    if predictor === :separate
        βz = θ̂[1:p]; βc = θ̂[(p + 1):(2p)]
        Λc = unpack_lambda(θ̂[(2p + 1):(2p + rr)], p, K)
        α = disp_group === :shared ? exp(θ̂[2p + rr + 1]) : exp.(θ̂[(2p + rr + 1):(2p + rr + ndisp)])
    else
        β = θ̂[1:p]
        Λc = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
        α = disp_group === :shared ? exp(θ̂[p + rr + 1]) : exp.(θ̂[(p + rr + 1):(p + rr + ndisp)])
        βz = β; βc = β
    end
    ll, conv, iters = _fit_verdict(res)
    conv = _eta_cap_verdict(conv, LogLink(), βc, offset; caller = "fit_delta_gamma_gllvm")
    conv = _tp_stall_verdict(conv, res; caller = "fit_delta_gamma_gllvm")
    return DeltaGammaFit(βz, βc, Λc, α, ll, conv, iters, predictor, disp_group,
                         _stored_offset(offset), hessian)
end

# ===========================================================================
# Zero-inflated families (ZIP / ZINB) — MIXTURE, not hurdle.
#
# A zero is produced by EITHER a structural-zero process (prob π) OR the count
# process (prob 1−π times the count's own P(0)):
#     P(y=0) = π + (1−π)·p₀,   P(y=k) = (1−π)·count(k)   (k ≥ 1)
# with π = logistic(η^z) and the count mean μ = exp(η^c). Unlike the hurdle
# families the count process is "active" at every observation, so a y=0 carries
# count-part information — its score s^c and Fisher weight W^cc are non-zero.
#
# These DO couple η^z and η^c at y=0 (∂²logf/∂η^z∂η^c ≠ 0). In the v1 convention
# the zero-inflation is per-species intercept-only (Λ_z = 0 — only β^z), so the
# latent z enters ONLY through η^c; the cross-term is multiplied by Λ_z = 0 in
# the shared-z mode-finder and drops out. The integral over z is therefore the
# same K-dimensional Laplace as the hurdle path, and these slot straight onto the
# existing `_tp_pieces` / `_twopart_mode` substrate — provided we supply the
# count-part score s^c, the *expected* Fisher information W^cc (≥ 0 ⇒ SPD), and
# the zero-inflated log-density. (Letting Λ_z load on z would need the 2×2
# cross-term machinery; that is a deliberate future extension.)
#
# W^cc is the expected information E[(s^c)²] in closed form (verified: ZIP → the
# Poisson weight μ as π → 0, ZINB → ZIP as r → ∞).
# ---------------------------------------------------------------------------

# Count-part expected information E[(∂logf/∂η^c)²] for the zero-inflated Poisson.
function _zi_Icc_pois(π, μ)
    e = exp(-μ); P0 = π + (one(π) - π) * e
    Icc = (one(π) - π) * (μ - e * μ^2) + (one(π) - π)^2 * e^2 * μ^2 / P0
    return max(Icc, 1e-12)
end

# A fitted size can run to 1e300 on counts with no overdispersion. The NB2 law is the
# Poisson law to every digit long before that, while r^2 and r * μ overflow (NaN curvature,
# every SE lost), so the kernel reads a larger size as this one.
const _ZINB_R_CAP = 1e100
# The other end: a size of exactly 0 (exp of a log size below about -745) made log P(0) = -r log1p(μ/r)
# a 0 * Inf = NaN, and below about 1e-150 the square of μ/r overflows in the second derivative.
# At 1e-100 log P(0) is already 0 to every digit, so the kernel reads a smaller size as this one.
const _ZINB_R_FLOOR = 1e-100
_zinb_kernel_size(r) = clamp(r, _ZINB_R_FLOOR, _ZINB_R_CAP)

# Mean-size NB2 log P(Y = 0) = -r log1p(μ/r). Writing that as -μ log1p(x)/x
# with x = μ/r tends to -μ as r → ∞ (the Poisson atom). Forming r/(r+μ) rounds
# to 1 once μ is below an ulp of r, and (r/(r+μ))^r is then 1: a point mass at
# zero, with log P0 = 0 instead of -μ. The series for a small x also keeps nested
# forward-mode AD finite (the `zi_nbinom2()` curvature): the derivatives of log1p(x)/x
# divide by x^2 and x^3, which underflow. x = Inf is a size that μ/r overflows.
function _nb2_mean_log_p0(μ, r)
    x = μ / r
    x < 1e-8 && return -μ * (1 - x * (1 / 2 - x / 3))
    isinf(x) && return -r * (log(μ) - log(r))
    return -r * log1p(x)
end

# NB2(mean μ, size r) as a sampler. `NegativeBinomial(r, r / (r + μ))` keeps only the rounded
# p, and its mean r (1 − p) / p is then off by about r / μ ulps: measured worst case 1.5e-8 of
# max(μ, 1) for r just below 1e8 max(μ, 1), 1.5e-6 below 1e10, 1.5e-4 below 1e12, and every
# draw is 0 once r is about 1e16 μ. The Poisson law differs from NB2 by about μ / r, which is
# 1e-8 at r = 1e8 max(μ, 1), so that is where the two errors meet and the Poisson takes over;
# below it the draws are the same as before.
_nb2_sampler(μ, r) = r >= 1e8 * max(μ, 1.0) ? Poisson(μ) : NegativeBinomial(r, r / (r + μ))

# log NB2(y; mean μ, size r). The y > 0 terms match `_nb2_logpdf_mean`, with this
# log P0 so the zero atom and the positive masses share one r → ∞ limit.
function _nb2_mean_log_pmf(μ, r, y::Int)
    logp0 = _nb2_mean_log_p0(μ, r)
    y < 0 && return oftype(logp0, -Inf)
    y == 0 && return logp0
    x = μ / r
    q = isinf(x) ? log(μ) - log(r) : log1p(x)
    rise, admissible = _truncnb2_logrise_series(r, y)
    if admissible
        return rise + y * log(μ) - loggamma(float(y) + 1) + logp0 - y * q
    end
    return logp0 + y * (log(μ) - log(r) - q) -
           log(r + y) - logbeta(r, float(y) + 1)
end

# Count-part expected information for the zero-inflated NB2 (dispersion r).
function _zi_Icc_nb(π, μ, r)
    p0 = exp(_nb2_mean_log_p0(μ, r))
    P0 = π + (one(π) - π) * p0
    Inb = μ * r / (r + μ)                    # = μ / (1 + μ/r), the NB2 info
    c = (r * μ / (r + μ))^2
    Icc = (one(π) - π) * (Inb - π * p0 * c / P0)
    return max(Icc, 1e-12)
end

"""
    ZIPoisson()

Marker for the zero-inflated Poisson family (structural zero prob `π=logistic(η^z)`
mixed with a Poisson count, mean `μ=exp(η^c)`).
"""
struct ZIPoisson end

function _tp_pieces(::ZIPoisson, y, ηz, ηc)
    π = inv(one(ηz) + exp(-ηz))
    μ = exp(ηc)
    Wz = π * (one(π) - π)                     # zero-inflation Fisher weight (unused: Λ_z = 0)
    Wcc = _zi_Icc_pois(π, μ)
    if y > 0
        return (-π, y - μ, Wz, Wcc, _tp_log1m_logistic(ηz, π) + logpdf(Poisson(μ), Int(y)))
    else
        e = exp(-μ)
        P0 = π + (one(π) - π) * e
        g = (one(π) - π) * e / P0             # posterior P(count-zero | y=0)
        sz = π * (one(π) - π) * (one(π) - e) / P0
        return (sz, -g * μ, Wz, Wcc, log(P0))
    end
end

# Observed count curvature -∂² log f / ∂(η^c)² for the zero-inflated Poisson (#739). A positive
# count is Poisson, so it is μ. At y = 0, log f = log(π + (1-π)e^{-μ}) and, with
# g = (1-π)e^{-μ}/P0 the posterior share of count-process zeros, ∂g/∂η^c = -μ g (1-g), so
# the curvature is gμ(1 - μ(1-g)): negative for moderate μ, hence the eigenvalue floor.
function _tp_observed_Wc_z(::ZIPoisson, y, ηz, ηc, Wc)
    μ = exp(ηc)
    y > 0 && return μ
    π = inv(one(ηz) + exp(-ηz))
    e = exp(-μ)
    g = (one(π) - π) * e / (π + (one(π) - π) * e)
    return g * μ * (one(g) - μ * (one(g) - g))
end
_tp_eigmin_floor(::ZIPoisson) = ZI_LAPLACE_EIGMIN_FLOOR

"""
    zip_marginal_loglik_laplace(Y, Λc, βz, βc; Λz=nothing, kwargs...) -> Float64

Two-part Laplace log-marginal for a zero-inflated Poisson GLLVM (structural-zero
`π=logistic(β^z)`, intercept-only by default; Poisson count with `μ=exp(β^c+Λ_c z)`).
`Y` is p×n integer counts. `Λc=0` ⇒ exact independent ZIP loglik; `β^z→−∞` ⇒ the
Poisson marginal.
"""
function zip_marginal_loglik_laplace(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector;
        Λz::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    p, K = size(Λc)
    _check_twopart_marginal_support(Y, "zip_marginal_loglik_laplace")
    Λz_ = Λz === nothing ? zeros(p, K) : Λz
    return twopart_marginal_loglik_laplace(ZIPoisson(), Y, Λz_, Λc, βz, βc; kwargs...)
end

"""
    ZIPFit

Result of [`fit_zip_gllvm`](@ref): structural-zero logits `βz`, count log-mean
intercepts `βc`, count loadings `Λc`, `loglik`, `converged`, `iterations`.
`offset` is the p×n training offset on the count / positive-part predictor `η^c` (`nothing`
when the fit had none); [`predict`](@ref), [`getLV`](@ref) and `residuals` use it by default.
"""
struct ZIPFit
    βz::Vector{Float64}
    βc::Vector{Float64}
    Λc::Matrix{Float64}
    loglik::Float64
    converged::Bool
    iterations::Int
    offset::Union{Nothing,Matrix{Float64}}   # training count offset (p×n); `nothing` = none
end
# Pre-offset compat tier: no stored training offset.
ZIPFit(βz, βc, Λc, loglik, converged, iterations) =
    ZIPFit(βz, βc, Λc, loglik, converged, iterations, nothing)

function Base.show(io::IO, f::ZIPFit)
    p, K = size(f.Λc)
    print(io, "ZIPFit(p=", p, ", K=", K,
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

# Offset-aware warm start for the count / positive part. The start of the count-part
# intercept `βc0` is a (log or logit) mean of the positive responses, which already contains
# the offset, and `Zc` is the residual the loadings' SVD start sees. Take each trait's mean
# offset over its positive cells out of `βc0`, and the offset out of `Zc`, so the start is
# the offset-free start. A constant offset c then leaves the optimiser's path exactly the
# no-offset path shifted by -c, so the maximum is reached at the same logLik (the absorption
# identity); without this the start sat c away from the optimum and some data converged to
# a different local optimum. `nothing` leaves both untouched.
function _tp_offset_warmstart!(βc0::AbstractVector, Zc::AbstractMatrix, Y::AbstractMatrix, offset)
    offset === nothing && return βc0
    p, n = size(Y)
    # The named fitters normalise `offset` to p×n before they get here; this guards the
    # helper itself, because an unchecked `offset[t, j]` read of the wrong shape reaches
    # memory the vector does not own (a NaN start, a throw, or a wrong converged fit).
    size(offset) == (p, n) || throw(ArgumentError(
        "offset must be a $(p)×$(n) matrix (traits × units) here; got " *
        "$(_describe_offset(offset)). Pass a $(p)×$(n) matrix, or use fit_gllvm, which also " *
        "accepts a scalar, a length-$(p) vector and the 1×$(n) / $(p)×1 matrices."))
    for t in 1:p
        s = 0.0; c = 0
        for j in 1:n
            Y[t, j] > 0 && (s += offset[t, j]; c += 1)
        end
        sh = c == 0 ? 0.0 : s / c
        βc0[t] -= sh
        for j in 1:n
            Y[t, j] > 0 && (Zc[t, j] += sh - offset[t, j])
        end
    end
    return βc0
end

# Shared warm start for zero-inflated count fits: structural-zero logits from the
# excess-zero fraction, count log-mean from the positive counts, SVD loadings (offset-aware
# through `_tp_offset_warmstart!`).
function _zi_warmstart(Y::AbstractMatrix, K::Integer; offset = nothing)
    p, n = size(Y)
    βz0 = Vector{Float64}(undef, p); βc0 = Vector{Float64}(undef, p)
    @inbounds for t in 1:p
        nz = count(==(0), view(Y, t, :))
        propzero = nz / n
        s = 0.0; c = 0
        for j in 1:n
            if Y[t, j] > 0
                s += Y[t, j]; c += 1
            end
        end
        μ̂ = c == 0 ? 1.0 : max(s / c, 1.0)
        βc0[t] = log(μ̂)
        excess = clamp(propzero - exp(-μ̂), 1e-3, 0.8)   # structural-zero share
        βz0[t] = log(excess / (1 - excess))
    end
    Zc = [Y[t, j] > 0 ? log(max(Y[t, j], 0.5)) - βc0[t] : 0.0 for t in 1:p, j in 1:n]
    _tp_offset_warmstart!(βc0, Zc, Y, offset)
    F = svd(Zc); kk = min(K, length(F.S))
    Λc0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λc0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end
    return βz0, βc0, Λc0
end

# Nested-model guard for the zero-inflated count fitters (#573). ZIP nests Poisson and
# ZINB nests the shared-r NB2 (π → 0), so a ZI maximum is never below the nested
# maximum. The ZI surface is multimodal, though: from `_zi_warmstart` (π up to 0.8 from
# the excess-zero share) L-BFGS can settle in a basin where structural zeros absorb the
# zeros the latent factors explain elsewhere. On mvabund::spider (12 × 28, K = 2) the
# warm-start ZIP fit stopped at −888.23 (no negative curvature, max|∇| ≈ 0.01) while the
# nested Poisson fit is −845.69, and the same ZIP objective started from the Poisson
# optimum reaches −838.2. So: if the warm-start fit ends below the nested fit, refit
# from the nested optimum with π ≈ 0 (β^z = −10) and keep the better of the two fits.
# A fit already at or above the nested optimum is returned unchanged (bit-identical);
# the cost is one nested fit, plus a refit only when the guard fires.
const _ZI_NESTED_BETAZ = -10.0

function _zi_nested_guard(negll, res, nested_loglik::Real, θ_nested::AbstractVector,
        g_tol::Real, iterations::Integer)
    isfinite(nested_loglik) || return res
    -Optim.minimum(res) >= nested_loglik - 1e-6 && return res
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res2 = Optim.optimize(negll, θ_nested, ls,
                          Optim.Options(g_tol = g_tol, iterations = iterations);
                          autodiff = :finite)
    return Optim.minimum(res2) < Optim.minimum(res) ? res2 : res
end

"""
    fit_zip_gllvm(Y; K, …) -> ZIPFit

Fit a zero-inflated Poisson GLLVM by L-BFGS over `[βz; βc; vec(Λc)]` (Λz=0).
`Y` p×n integer counts. Finite-difference gradient; warm start from the
excess-zero fraction + positive-count log-means + SVD loadings.

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. `:observed` is the exact
second derivative of the ZIP log-density, as gllvmTMB's Laplace uses (#739); before
that fix both selectors gave the Fisher-weight objective, whose maximiser sits
elsewhere and whose logLik was below gllvmTMB's `zi_poisson()` on simulated data.
Where the observed curvature goes negative the site precision can approach
singularity, so a site whose smallest eigenvalue is below `ZI_LAPLACE_EIGMIN_FLOOR`
is a failed evaluation (as on the `zi_poisson()` route), and an optimum within 10%
of the floor is reported `converged = false`. `:fisher` is unchanged and unguarded.
On such data the observed surface keeps rising as the site precision approaches
singularity, so there is no interior maximum to report (gllvmTMB's `zi_poisson()`
also fails there; #1006). `hessian = :fisher` gives a converged Fisher-weight Laplace
fit, whose `loglik` is on that different surface.

With `hessian = :observed` and `K ≥ 1` the fit is also run from the warm start of the
`zi_poisson()` route, and that optimum is kept when it is more than 1e-4 higher in
log-likelihood and clear of the breakdown guard (#739). The extra run makes the fit,
and each bootstrap refit, slower.

A species with no non-zero count has no finite intercept estimate: the fit keeps its
numbers, warns, and is reported `converged = false` (#1464).

A `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds real numbers is narrowed to its concrete type first; a cell that is not a number (a `String`, `nothing`, `missing`) is an `ArgumentError` naming the cell.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref).
Start 1 is the usual SVD warm start; starts `2:n_init` use seeded lower-triangular
`0.3 * randn` loadings. Fit time is roughly `n_init` times the single-start time. A start
that throws is skipped; if all of starts `2:n_init` fail, the first fit is returned.
"""
function fit_zip_gllvm(Y::AbstractMatrix{<:Real}; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_zip_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_zip_gllvm_start, Y, K, n_init, kwargs; startkw = :_Λ_init)
end

function _fit_zip_gllvm_start(Y::AbstractMatrix{<:Real}; mask = nothing, K::Integer,
        offset = nothing,
        hessian::Symbol = :observed,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _warn_zero_columns::Bool = true,
        _Λ_init = nothing)
    Y = _ordinary_response(Y; caller = "fit_zip_gllvm")
    _refuse_mask_route("fit_zip_gllvm", mask)
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = nothing,
                               caller = "fit_zip_gllvm", maskable = false)
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_zip_gllvm: hessian must be :observed or :fisher; got :$hessian"))
    _check_twopart_counts("fit_zip_gllvm", Y, "non-negative integer counts")
    _warn_zero_columns && _warn_all_zero_count_columns(Y, nothing; caller = "fit_zip_gllvm")
    rr = rr_theta_len(p, K)
    βz0, βc0, Λc0 = _zi_warmstart(Y, K; offset = offset)
    Λc0 = _n_init_loading_start(Λc0, _Λ_init, p, K, "fit_zip_gllvm")
    θ0 = vcat(βz0, βc0, pack_lambda(Λc0))
    function negll(θ)
        βz = θ[1:p]; βc = θ[(p + 1):(2p)]
        Λc = unpack_lambda(θ[(2p + 1):(2p + rr)], p, K)
        _eta_above_clamp(βc, offset) && return 1e12   # #869: η-clamp plateau (log-link count part)
        v = try
            -zip_marginal_loglik_laplace(Y, Λc, βz, βc; offsetc = offset, hessian = hessian,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    # #739: the observed surface has a Laplace breakdown wall (the eigenvalue floor), and
    # L-BFGS from the warm start can stall against it far from the maximum. The Fisher
    # optimum sits close to the observed one, so restart from it and keep the better end.
    if hessian === :observed && !_nll_failed(Optim.minimum(res)) && !(Optim.converged(res) &&
                                  _zip_min_site_eigen(Y, unpack_lambda(Optim.minimizer(res)[(2p + 1):(2p + rr)], p, K),
                                                      Optim.minimizer(res)[1:p], Optim.minimizer(res)[(p + 1):(2p)],
                                                      offset, newton_maxiter, newton_tol) >= 1.1 * ZI_LAPLACE_EIGMIN_FLOOR)
        ff = fit_zip_gllvm(Y; K = K, offset = offset, hessian = :fisher, g_tol = g_tol,
                           iterations = iterations, newton_maxiter = newton_maxiter,
                           newton_tol = newton_tol, _warn_zero_columns = false)
        θf = vcat(ff.βz, ff.βc, pack_lambda(ff.Λc))
        res2 = Optim.optimize(negll, θf, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                              autodiff = :finite)
        Optim.minimum(res2) < Optim.minimum(res) && (res = res2)
    end
    # #739: `_zi_warmstart` can also lead to a lower interior optimum, reported converged.
    # Start once more from the warm start of the `zi_poisson()` route (same likelihood) and
    # keep it only if it ends higher and off the breakdown guard. That warm start takes no
    # offset, so each trait's mean offset is taken out of its count intercept: a zero or
    # constant offset is then the same start, and the same model, as no offset.
    if hessian === :observed && K >= 1
        βw, lzw, Λw, _ = _zi_twin_warmstart(ZiPoisson(), Matrix{Float64}(Y), ones(Int, p, n), K)
        offset === nothing || (βw .-= vec(sum(offset; dims = 2)) ./ n)
        res3 = Optim.optimize(negll, vcat(lzw, βw, pack_lambda(Λw)), ls,
                              Optim.Options(g_tol = g_tol, iterations = iterations);
                              autodiff = :finite)
        θ3 = Optim.minimizer(res3)
        if Optim.minimum(res3) < Optim.minimum(res) - 1e-4 && !_nll_failed(Optim.minimum(res3)) &&
           _zip_min_site_eigen(Y, unpack_lambda(θ3[(2p + 1):(2p + rr)], p, K), θ3[1:p],
                               θ3[(p + 1):(2p)], offset, newton_maxiter,
                               newton_tol) >= 1.1 * ZI_LAPLACE_EIGMIN_FLOOR
            res = res3
        end
    end
    # #573: never end below the nested Poisson fit (see `_zi_nested_guard`).
    pf = try fit_poisson_gllvm(Y; K = K, offset = offset, _warn_zero_columns = false,
                               _laplace_audit = false) catch e; e isa InterruptException && rethrow(); nothing end
    if pf !== nothing
        θn = vcat(fill(_ZI_NESTED_BETAZ, p), pf.β, pack_lambda(pf.Λ))
        res = _zi_nested_guard(negll, res, pf.loglik, θn, g_tol, iterations)
    end
    θ̂ = Optim.minimizer(res)
    βz = θ̂[1:p]; βc = θ̂[(p + 1):(2p)]
    Λc = unpack_lambda(θ̂[(2p + 1):(2p + rr)], p, K)
    ll, conv, iters = _fit_verdict(res)
    conv = _eta_cap_verdict(conv, LogLink(), βc, offset; caller = "fit_zip_gllvm")
    # #739: an optimum at the Laplace breakdown guard is not a usable log-likelihood, and
    # Optim reports it converged (a line search into the 1e12 sentinel is a zero step).
    if conv && hessian === :observed
        me = _zip_min_site_eigen(Y, Λc, βz, βc, offset, newton_maxiter, newton_tol)
        if me < 1.1 * ZI_LAPLACE_EIGMIN_FLOOR
            conv = false
            @warn "fit_zip_gllvm: the optimum sits at the Laplace breakdown guard (smallest " *
                  "site precision eigenvalue $(round(me; sigdigits = 3)), floor " *
                  "$(ZI_LAPLACE_EIGMIN_FLOOR)); reported as not converged. The observed-curvature " *
                  "Laplace likelihood still rises toward a singular site precision, so it has no " *
                  "interior maximum on these data (gllvmTMB zi_poisson() shares this surface; #1006). " *
                  "`hessian = :fisher` fits the Fisher-weight Laplace, which has no such wall."
        end
    end
    conv = _converged_veto_all_zero_columns(conv, Y, nothing, _warn_zero_columns)
    return ZIPFit(βz, βc, Λc, ll, conv, iters, _stored_offset(offset))
end

# Smallest per-site Laplace precision eigenvalue I + Λc'(W_obs .* Λc) at given parameters
# (-Inf if a site's mode search fails). `fam` is `ZIPoisson()` or `ZINB(r)`.
# `offsetz` (p×n or `nothing`) is the known term on the structural-zero predictor, which the
# covariate fitters carry (`η^z = β^z + Xγ^z`); the observed weight at a zero count depends on it.
function _zi_min_site_eigen(fam, Y, Λc, βz, βc, offset, maxiter, tol; offsetz = nothing)
    p, n = size(Y); Λz = zeros(p, size(Λc, 2))
    m = Inf
    size(Λc, 2) == 0 && return m               # K = 0: no latent precision to guard (eigmin throws on 0x0)
    for s in 1:n
        oc = offset === nothing ? nothing : view(offset, :, s)
        oz = offsetz === nothing ? nothing : view(offsetz, :, s)
        y = view(Y, :, s)
        ẑ, ok = _twopart_mode_search(fam, y, Λz, Λc, βz, βc;
                                     offsetz = oz, offsetc = oc, maxiter = maxiter, tol = tol)
        ok || return -Inf
        ηc = _clamp_eta.(βc .+ (oc === nothing ? 0.0 : oc) .+ Λc * ẑ)
        ηz = oz === nothing ? βz : _clamp_eta.(βz .+ oz)   # as `twopart_loglik_site` (Λz = 0)
        W = [_tp_observed_Wc_z(fam, y[t], ηz[t], ηc[t], NaN) for t in 1:p]
        m = min(m, eigmin(Symmetric(Λc' * (W .* Λc) + I)))
    end
    return m
end
_zip_min_site_eigen(Y, Λc, βz, βc, offset, maxiter, tol) =
    _zi_min_site_eigen(ZIPoisson(), Y, Λc, βz, βc, offset, maxiter, tol)

# The restart `fit_zip_gllvm` has (#739), for the covariate fitters: when the observed-curvature
# run did not end both converged and clear of the breakdown guard, run again from the
# Fisher-weight optimum (`fisher_start()`) and keep whichever end has the higher observed
# log-likelihood.
function _zi_cov_fisher_restart(negll, res, clear_of_guard, fisher_start, ls, opts)
    _nll_failed(Optim.minimum(res)) && return res
    Optim.converged(res) && clear_of_guard(Optim.minimizer(res)) && return res
    res2 = Optim.optimize(negll, fisher_start(), ls, opts; autodiff = :finite)
    return Optim.minimum(res2) < Optim.minimum(res) ? res2 : res
end

# Verdict of the covariate fitters at the Laplace breakdown guard. As in `fit_zip_gllvm`
# (#739) and `fit_zinb_gllvm` (#932): an optimum whose smallest site precision eigenvalue is
# within 10% of `ZI_LAPLACE_EIGMIN_FLOOR` is stalled against the guard (a line search into
# the 1e12 sentinel is a zero step, which Optim reports as converged), and its Laplace value
# is not a usable log-likelihood. `fit_zip_gllvm_cov` and `fit_zinb_gllvm_cov` did not make
# this check and reported such a fit as `converged = true`.
function _zi_cov_guard_verdict(conv::Bool, fam, Y, Λc, βz, βc, Oz, Oc, hessian::Symbol,
        maxiter, tol; caller::AbstractString)
    (conv && hessian === :observed) || return conv
    me = _zi_min_site_eigen(fam, Y, Λc, βz, βc, Oc, maxiter, tol; offsetz = Oz)
    me < 1.1 * ZI_LAPLACE_EIGMIN_FLOOR || return conv
    @warn "$caller: the optimum sits at the Laplace breakdown guard (smallest site " *
          "precision eigenvalue $(round(me; sigdigits = 3)), floor " *
          "$(ZI_LAPLACE_EIGMIN_FLOOR)), also after a restart from the Fisher-weight fit; " *
          "reported as not converged. The estimates stop at the edge of the region where " *
          "the observed-curvature Laplace likelihood is used, so they are not a maximum " *
          "of it. `hessian = :fisher` fits the Fisher-weight Laplace, which has no such wall."
    return false
end

"""
    ZIPCovFit

Result of [`fit_zip_gllvm_cov`](@ref): ZIP under shared site-X with separate
structural-zero slopes `γz` and count slopes `γc` (Identity 2026-08-09;
`Λ_z = 0`). Fields: `βz`, `γz`, `βc`, `γc`, `γ_fixed` (Bool mask of fixed-zero
covariate columns applied to both parts), count loadings `Λc`, `loglik`,
`converged`, `iterations`.
"""
struct ZIPCovFit
    βz::Vector{Float64}
    γz::Vector{Float64}
    βc::Vector{Float64}
    γc::Vector{Float64}
    γ_fixed::Vector{Bool}
    Λc::Matrix{Float64}
    loglik::Float64
    converged::Bool
    iterations::Int
    coefficient_names::Vector{String}   # names from `gllvm(@formula...)`; empty otherwise (#1189)
    species_names::Vector{String}       # species labels of a long-table formula fit; empty otherwise
end
# Compat tier without the formula names (#1189).
ZIPCovFit(βz, γz, βc, γc, γ_fixed, Λc, loglik, converged, iterations) =
    ZIPCovFit(βz, γz, βc, γc, γ_fixed, Λc, loglik, converged, iterations, String[], String[])

function Base.show(io::IO, f::ZIPCovFit)
    p, K = size(f.Λc); q = length(f.γc)
    print(io, "ZIPCovFit(p=", p, ", q=", q, ", K=", K,
          any(f.γ_fixed) ? ", fixed γ=$(count(f.γ_fixed))" : "",
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_zip_gllvm_cov(Y; X, K, γ_fixed=nothing, …) -> ZIPCovFit

Fit a zero-inflated Poisson GLLVM **with shared site covariates**. It uses
separate occurrence and count coefficients:

- structural-zero logit: `η^z_{ts} = β^z_t + Σ_k X[t,s,k]·γ^z_k` (`Λ_z = 0`)
- count log-mean: `η^c_{ts} = β^c_t + Σ_k X[t,s,k]·γ^c_k + (Λ_c z_s)_t`

Packing is `[βz; γz; βc; γc; pack(Λc)]`. Offsets
`Oz = _build_offset(X, γz)` / `Oc = _build_offset(X, γc)` feed the existing
ZIP Laplace marginal. Finite-difference gradient; warm start from
[`fit_zip_gllvm`](@ref)'s excess-zero / positive-count / SVD start with `γ=0`.

`X` is `(p, n, q)`. `γ_fixed` optionally zeros selected covariate columns for
**both** parts (same contract as [`fit_gllvm_cov`](@ref)). Twin light RCall Δ
is out of scope (twin ZIP cut).

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. As for the no-covariate
fitter, `:observed` is the exact ZIP curvature with the eigenvalue floor (#739). A run
that does not end converged and clear of the floor is restarted from the `:fisher`
optimum, and an optimum still within 10% of the floor is reported `converged = false`
with a warning.
`:fisher` is unguarded.

A species with no non-zero count has no finite intercept estimate: the fit keeps its
numbers, warns, and is reported `converged = false` (#1464).
"""
function fit_zip_gllvm_cov(Y::AbstractMatrix{<:Real}; mask = nothing, X::AbstractArray{<:Real, 3},
        K::Integer, γ_fixed = nothing, hessian::Symbol = :observed,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _warn_zero_columns::Bool = true)
    _refuse_mask_route("fit_zip_gllvm_cov", mask)
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_zip_gllvm_cov: hessian must be :observed or :fisher; got :$hessian"))
    p, n = size(Y)
    size(X, 1) == p && size(X, 2) == n ||
        throw(DimensionMismatch("X must be (p, n, q) = ($p, $n, q); got $(size(X))"))
    q_full = size(X, 3)
    _check_finite_covariates(X, "fit_zip_gllvm_cov")
    γ_fixed_mask = _fixed_zero_mask(γ_fixed, q_full, "γ_fixed")
    X_fit, _ = _slice_fixed_X(X, γ_fixed_mask)
    q = size(X_fit, 3)
    _check_twopart_counts("fit_zip_gllvm_cov", Y, "non-negative integer counts")
    _warn_zero_columns && _warn_all_zero_count_columns(Y, nothing; caller = "fit_zip_gllvm_cov")
    rr = rr_theta_len(p, K)
    βz0, βc0, Λc0 = _zi_warmstart(Y, K)
    θ0 = vcat(βz0, zeros(q), βc0, zeros(q), pack_lambda(Λc0))
    function negll(θ)
        βz = θ[1:p]
        γz = θ[(p + 1):(p + q)]
        βc = θ[(p + q + 1):(2p + q)]
        γc = θ[(2p + q + 1):(2p + 2q)]
        Λc = unpack_lambda(θ[(2p + 2q + 1):(2p + 2q + rr)], p, K)
        Oz = _build_offset(X_fit, γz)
        Oc = _build_offset(X_fit, γc)
        _eta_above_clamp(βc, Oc) && return 1e12   # #869: η-clamp plateau (log-link count part)
        v = try
            -zip_marginal_loglik_laplace(Y, Λc, βz, βc;
                                         offsetz = Oz, offsetc = Oc, hessian = hessian,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    res = Optim.optimize(negll, θ0, ls, opts; autodiff = :finite)
    if hessian === :observed
        clear = θ -> _zi_min_site_eigen(ZIPoisson(), Y,
            unpack_lambda(θ[(2p + 2q + 1):(2p + 2q + rr)], p, K), θ[1:p],
            θ[(p + q + 1):(2p + q)], _build_offset(X_fit, θ[(2p + q + 1):(2p + 2q)]),
            newton_maxiter, newton_tol;
            offsetz = _build_offset(X_fit, θ[(p + 1):(p + q)])) >= 1.1 * ZI_LAPLACE_EIGMIN_FLOOR
        fisher_start = () -> begin
            ff = fit_zip_gllvm_cov(Y; X = X, K = K, γ_fixed = γ_fixed, hessian = :fisher,
                g_tol = g_tol, iterations = iterations,
                newton_maxiter = newton_maxiter, newton_tol = newton_tol,
                _warn_zero_columns = false)
            vcat(ff.βz, ff.γz[.!γ_fixed_mask], ff.βc, ff.γc[.!γ_fixed_mask], pack_lambda(ff.Λc))
        end
        res = _zi_cov_fisher_restart(negll, res, clear, fisher_start, ls, opts)
    end
    θ̂ = Optim.minimizer(res)
    βẑ = θ̂[1:p]
    γz_free = θ̂[(p + 1):(p + q)]
    βĉ = θ̂[(p + q + 1):(2p + q)]
    γc_free = θ̂[(2p + q + 1):(2p + 2q)]
    Λĉ = unpack_lambda(θ̂[(2p + 2q + 1):(2p + 2q + rr)], p, K)
    γẑ = collect(Float64, _expand_fixed_zero(γz_free, γ_fixed_mask))
    γĉ = collect(Float64, _expand_fixed_zero(γc_free, γ_fixed_mask))
    ll, conv, iters = _fit_verdict(res)
    conv = _eta_cap_verdict(conv, LogLink(), βĉ, _build_offset(X_fit, γc_free);
                            caller = "fit_zip_gllvm_cov")
    conv = _zi_cov_guard_verdict(conv, ZIPoisson(), Y, Λĉ, βẑ, βĉ,
                                 _build_offset(X_fit, γz_free), _build_offset(X_fit, γc_free),
                                 hessian, newton_maxiter, newton_tol; caller = "fit_zip_gllvm_cov")
    conv = _converged_veto_all_zero_columns(conv, Y, nothing, _warn_zero_columns)
    # A stop on "no change" is tested for a real optimum (refs #505). This comes last: a fit
    # stalled at the guard fails this test too, and must keep the warning that says why.
    conv = conv && _fit_verdict(res, negll)[2]
    return ZIPCovFit(βẑ, γẑ, βĉ, γĉ, collect(Bool, γ_fixed_mask), Λĉ,
                     ll, conv, iters)
end

# ---------------------------------------------------------------------------
# Zero-inflated NB (ZINB) — structural zero × NB2 count with shared dispersion r.
# ---------------------------------------------------------------------------

"""
    ZINB(r)

Marker for the zero-inflated NB2 family (structural zero prob `π=logistic(η^z)`
mixed with an NB2 count, mean `μ=exp(η^c)`, dispersion `r`). `r→∞ ⇒ ZIP`.
"""
struct ZINB
    r::Float64
end

function _tp_pieces(f::ZINB, y, ηz, ηc)
    π = inv(one(ηz) + exp(-ηz))
    μ = exp(ηc); r = _zinb_kernel_size(f.r)
    Wz = π * (one(π) - π)
    Wcc = _zi_Icc_nb(π, μ, r)
    if y > 0
        sc = r * (y - μ) / (r + μ)
        logf = _tp_log1m_logistic(ηz, π) + _nb2_mean_log_pmf(μ, r, Int(y))
        return (-π, sc, Wz, Wcc, logf)
    else
        p0 = exp(_nb2_mean_log_p0(μ, r))
        P0 = π + (one(π) - π) * p0
        g = (one(π) - π) * p0 / P0
        sz = π * (one(π) - π) * (one(π) - p0) / P0
        return (sz, -g * r * μ / (r + μ), Wz, Wcc, log(P0))
    end
end

# Observed count curvature -∂² log f / ∂(η^c)² for the zero-inflated NB2 (#932). A positive
# count is NB2, so it is rμ(r+y)/(r+μ)². At y = 0, log f = log(π + (1-π)p0) with p0 = (r/(r+μ))^r;
# with u = rμ/(r+μ) (so ∂log p0/∂η^c = -u, ∂u/∂η^c = r²μ/(r+μ)²) and g = (1-π)p0/P0 the posterior
# share of count-process zeros, ∂g/∂η^c = -g(1-g)u, so the curvature is g(u' - (1-g)u²): negative
# for moderate μ, hence the eigenvalue floor. As r → ∞ it is the ZIP weight gμ(1 - μ(1-g)).
function _tp_observed_Wc_z(f::ZINB, y, ηz, ηc, Wc)
    μ = exp(ηc); r = _zinb_kernel_size(f.r)
    y > 0 && return r * μ * (r + y) / (r + μ)^2
    π = inv(one(ηz) + exp(-ηz))
    p0 = exp(_nb2_mean_log_p0(μ, r))
    g = (one(π) - π) * p0 / (π + (one(π) - π) * p0)
    u = r * μ / (r + μ)
    du = r^2 * μ / (r + μ)^2
    return g * (du - (one(g) - g) * u^2)
end
_tp_eigmin_floor(::ZINB) = ZI_LAPLACE_EIGMIN_FLOOR

"""
    zinb_marginal_loglik_laplace(Y, Λc, βz, βc, r; Λz=nothing, kwargs...) -> Float64

Two-part Laplace log-marginal for a zero-inflated NB2 GLLVM. `Λc=0` ⇒ exact
independent ZINB loglik; `r→∞` ⇒ the ZIP marginal.
"""
function zinb_marginal_loglik_laplace(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, r::Real;
        Λz::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    p, K = size(Λc)
    _check_twopart_marginal_support(Y, "zinb_marginal_loglik_laplace")
    Λz_ = Λz === nothing ? zeros(p, K) : Λz
    return twopart_marginal_loglik_laplace(ZINB(float(r)), Y, Λz_, Λc, βz, βc; kwargs...)
end

"""
    ZINBFit

Result of [`fit_zinb_gllvm`](@ref): `βz`, `βc`, `Λc`, dispersion `r`, `loglik`,
`converged`, `iterations`.
`offset` is the p×n training offset on the count / positive-part predictor `η^c` (`nothing`
when the fit had none); [`predict`](@ref), [`getLV`](@ref) and `residuals` use it by default.
"""
struct ZINBFit
    βz::Vector{Float64}
    βc::Vector{Float64}
    Λc::Matrix{Float64}
    r::Float64
    loglik::Float64
    converged::Bool
    iterations::Int
    offset::Union{Nothing,Matrix{Float64}}   # training count offset (p×n); `nothing` = none
    size_flagged::Bool   # `converged` is false only because the NB2 size is flagged (#2020, #2046)
end
# Pre-offset compat tier: no stored training offset.
ZINBFit(βz, βc, Λc, r, loglik, converged, iterations) =
    ZINBFit(βz, βc, Λc, r, loglik, converged, iterations, nothing)
ZINBFit(βz, βc, Λc, r, loglik, converged, iterations, offset) =
    ZINBFit(βz, βc, Λc, r, loglik, converged, iterations, offset, false)

function Base.show(io::IO, f::ZINBFit)
    p, K = size(f.Λc)
    print(io, "ZINBFit(p=", p, ", K=", K, ", r=", round(f.r; sigdigits = 4),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_zinb_gllvm(Y; K, …) -> ZINBFit

Fit a zero-inflated NB2 GLLVM by L-BFGS over `[βz; βc; vec(Λc); log r]` (Λz=0).

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. `:observed` is the exact
second derivative of the ZINB log-density, as gllvmTMB's Laplace uses (#932); before that
fix both selectors gave the Fisher-weight objective, whose maximiser over-estimates the
zero-inflation logit by about +0.16 at π = 0.2, and does not move with `n`. Where the
observed curvature goes negative the site precision can approach singularity, so a site whose
smallest eigenvalue is below `ZI_LAPLACE_EIGMIN_FLOOR` is a failed evaluation (as on the
`zi_nbinom2()` route), and an optimum within 10% of the floor is reported
`converged = false`. `:fisher` is unchanged and unguarded.

A species with no non-zero count has no finite intercept estimate: the fit keeps its
numbers, warns, and is reported `converged = false` (#1464).

The shared NB2 size `r` is checked after the fit: when `r` is above 1e6, or the Wald standard error of
`log r` (from a finite-difference Hessian of the fit's objective) is above 5, the data show no
overdispersion that `r` could measure and the likelihood is flat in `r`. The fit is then reported with
`converged = false` and one warning, every estimate is kept, and `confint` returns `NaN` for the
standard error and Wald limits of `r` only. `confint` always uses the `:observed` objective; after a
`hessian = :fisher` fit its standard error of `log r` can therefore fall on the other side of 5.

A `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds real numbers is narrowed to its concrete type first; a cell that is not a number (a `String`, `nothing`, `missing`) is an `ArgumentError` naming the cell.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref).
Start 1 is the usual SVD warm start; starts `2:n_init` use seeded lower-triangular
`0.3 * randn` loadings. Fit time is roughly `n_init` times the single-start time. A start
that throws is skipped; if all of starts `2:n_init` fail, the first fit is returned.
"""
function fit_zinb_gllvm(Y::AbstractMatrix{<:Real}; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_zinb_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_zinb_gllvm_start, Y, K, n_init, kwargs; startkw = :_Λ_init)
end

function _fit_zinb_gllvm_start(Y::AbstractMatrix{<:Real}; mask = nothing, K::Integer,
        offset = nothing,
        hessian::Symbol = :observed,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _warn_zero_columns::Bool = true, _Λ_init = nothing, _flag_flat_size::Bool = true)
    Y = _ordinary_response(Y; caller = "fit_zinb_gllvm")
    _refuse_mask_route("fit_zinb_gllvm", mask)
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = nothing,
                               caller = "fit_zinb_gllvm", maskable = false)
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_zinb_gllvm: hessian must be :observed or :fisher; got :$hessian"))
    _check_twopart_counts("fit_zinb_gllvm", Y, "non-negative integer counts")
    _warn_zero_columns && _warn_all_zero_count_columns(Y, nothing; caller = "fit_zinb_gllvm")
    rr = rr_theta_len(p, K)
    βz0, βc0, Λc0 = _zi_warmstart(Y, K; offset = offset)
    Λc0 = _n_init_loading_start(Λc0, _Λ_init, p, K, "fit_zinb_gllvm")
    θ0 = vcat(βz0, βc0, pack_lambda(Λc0), log(10.0))
    function negll(θ)
        βz = θ[1:p]; βc = θ[(p + 1):(2p)]
        Λc = unpack_lambda(θ[(2p + 1):(2p + rr)], p, K)
        r = exp(θ[2p + rr + 1])
        _eta_above_clamp(βc, offset) && return 1e12   # #869: η-clamp plateau (log-link count part)
        v = try
            -zinb_marginal_loglik_laplace(Y, Λc, βz, βc, r; offsetc = offset, hessian = hessian,
                                          maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    # #573: never end below the nested shared-r NB2 fit (see `_zi_nested_guard`).
    nb = try fit_nb_gllvm(Y; K = K, offset = offset) catch e; e isa InterruptException && rethrow(); nothing end
    if nb !== nothing
        θn = vcat(fill(_ZI_NESTED_BETAZ, p), nb.β, pack_lambda(nb.Λ), log(nb.r))
        res = _zi_nested_guard(negll, res, nb.loglik, θn, g_tol, iterations)
    end
    se_logr = _flag_flat_size && Optim.converged(res) ? _nb2_size_logse(negll, Optim.minimizer(res)) : NaN
    θ̂ = Optim.minimizer(res)
    βz = θ̂[1:p]; βc = θ̂[(p + 1):(2p)]
    Λc = unpack_lambda(θ̂[(2p + 1):(2p + rr)], p, K)
    r = min(exp(θ̂[2p + rr + 1]), _ZINB_R_CAP)   # past the cap log r is flat and can reach Inf
    ll, conv, iters = _fit_verdict(res)
    conv = _eta_cap_verdict(conv, LogLink(), βc, offset; caller = "fit_zinb_gllvm")
    # #932: as for ZIP (#739), an optimum at the Laplace breakdown guard is not a usable
    # log-likelihood, and Optim reports it converged (a line search into the 1e12 sentinel is a
    # zero step).
    if conv && hessian === :observed
        me = _zi_min_site_eigen(ZINB(r), Y, Λc, βz, βc, offset, newton_maxiter, newton_tol)
        if me < 1.1 * ZI_LAPLACE_EIGMIN_FLOOR
            conv = false
            @warn "fit_zinb_gllvm: the optimum sits at the Laplace breakdown guard (smallest " *
                  "site precision eigenvalue $(round(me; sigdigits = 3)), floor " *
                  "$(ZI_LAPLACE_EIGMIN_FLOOR)); reported as not converged. The observed-curvature " *
                  "Laplace likelihood still rises toward a singular site precision, so it has no " *
                  "interior maximum on these data. `hessian = :fisher` fits the Fisher-weight " *
                  "Laplace, which has no such wall."
        end
    end
    conv = _converged_veto_all_zero_columns(conv, Y, nothing, _warn_zero_columns)
    converged_before_size = conv
    conv = _nb2_size_flat_verdict(conv, se_logr, r; caller = "fit_zinb_gllvm")
    return ZINBFit(βz, βc, Λc, r, ll, conv, iters, _stored_offset(offset),
                   converged_before_size && !conv)
end

"""
    ZINegBin()

Public marker for the zero-inflated NB2 family (ZIP clone of [`ZIPoisson`](@ref)).
The Laplace kernel remains the internal `ZINB(r)` with one shared scalar `r`.
"""
struct ZINegBin end

"""
    ZINBCovFit

Result of [`fit_zinb_gllvm_cov`](@ref): ZINB under shared site-X with separate
structural-zero slopes `γz` and count slopes `γc` (Identity 2026-08-13;
`Λ_z = 0`) and **one shared scalar** NB2 dispersion `r` (packed as `log r`).
Fields: `βz`, `γz`, `βc`, `γc`, `γ_fixed`, count loadings `Λc`, `r`, `loglik`,
`converged`, `iterations`.
"""
struct ZINBCovFit
    βz::Vector{Float64}
    γz::Vector{Float64}
    βc::Vector{Float64}
    γc::Vector{Float64}
    γ_fixed::Vector{Bool}
    Λc::Matrix{Float64}
    r::Float64
    loglik::Float64
    converged::Bool
    iterations::Int
    coefficient_names::Vector{String}   # names from `gllvm(@formula...)`; empty otherwise (#1189)
    species_names::Vector{String}       # species labels of a long-table formula fit; empty otherwise
    size_flagged::Bool   # `converged` is false only because the NB2 size is flagged (#2020, #2046)
end
# Compat tier without the formula names (#1189).
ZINBCovFit(βz, γz, βc, γc, γ_fixed, Λc, r, loglik, converged, iterations) =
    ZINBCovFit(βz, γz, βc, γc, γ_fixed, Λc, r, loglik, converged, iterations, String[],
               String[])
ZINBCovFit(βz, γz, βc, γc, γ_fixed, Λc, r, loglik, converged, iterations, coefficient_names,
           species_names) =
    ZINBCovFit(βz, γz, βc, γc, γ_fixed, Λc, r, loglik, converged, iterations, coefficient_names,
               species_names, false)

function Base.show(io::IO, f::ZINBCovFit)
    p, K = size(f.Λc); q = length(f.γc)
    print(io, "ZINBCovFit(p=", p, ", q=", q, ", K=", K,
          ", r=", round(f.r; sigdigits = 4),
          any(f.γ_fixed) ? ", fixed γ=$(count(f.γ_fixed))" : "",
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_zinb_gllvm_cov(Y; X, K, γ_fixed=nothing, …) -> ZINBCovFit

Fit a zero-inflated NB2 GLLVM **with shared site covariates**. It uses
separate occurrence and count coefficients plus one shared NB2 size:

- structural-zero logit: `η^z_{ts} = β^z_t + Σ_k X[t,s,k]·γ^z_k` (`Λ_z = 0`)
- count log-mean: `η^c_{ts} = β^c_t + Σ_k X[t,s,k]·γ^c_k + (Λ_c z_s)_t`
- **one shared scalar `r`** for all traits, optimised as `log r`

Packing is `[βz; γz; βc; γc; pack(Λc); log r]`. Offsets
`Oz = _build_offset(X, γz)` / `Oc = _build_offset(X, γc)` feed the existing
ZINB Laplace marginal (`r = exp(θ_tail)`). Finite-difference gradient; warm
start from [`fit_zinb_gllvm`](@ref)'s excess-zero / positive-count / SVD start
with `γ=0` and `log r = log(10)`.

`X` is `(p, n, q)`. `γ_fixed` optionally zeros selected covariate columns for
**both** parts (same contract as [`fit_zip_gllvm_cov`](@ref)). `θ_init` is an
optional packed start `[βz; γz; βc; γc; pack(Λc); log r]` (same length as the
free packed vector); every entry must be finite. Twin light RCall Δ is out of
scope (twin ZINB cut). Per-trait `r` is **not** the default.

`iterations <= 0` evaluates the Laplace objective at the start vector and
returns immediately with `converged = false` and `iterations = 0`. That path
is a shared-start / transport check, not a fitted optimum: no L-BFGS step
runs and no gradient is tested.

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. As for the no-covariate
fitter, `:observed` is the exact ZINB curvature with the eigenvalue floor (#932). A run
that does not end converged and clear of the floor is restarted from the `:fisher`
optimum, and an optimum still within 10% of the floor is reported `converged = false`
with a warning.
`:fisher` is unguarded.

A species with no non-zero count has no finite intercept estimate: the fit keeps its
numbers, warns, and is reported `converged = false` (#1464).

The shared NB2 size `r` is checked after the fit: when `r` is above 1e6, or the Wald standard error of
`log r` (from a finite-difference Hessian of the fit's objective) is above 5, the data show no
overdispersion that `r` could measure and the likelihood is flat in `r`. The fit is then reported with
`converged = false` and one warning, every estimate is kept, and `confint` returns `NaN` for the
standard error and Wald limits of `r` only. `confint` always uses the `:observed` objective; after a
`hessian = :fisher` fit its standard error of `log r` can therefore fall on the other side of 5.
"""
function fit_zinb_gllvm_cov(Y::AbstractMatrix{<:Real}; mask = nothing, X::AbstractArray{<:Real, 3},
        K::Integer, γ_fixed = nothing, θ_init = nothing, hessian::Symbol = :observed,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _warn_zero_columns::Bool = true, _flag_flat_size::Bool = true)
    _refuse_mask_route("fit_zinb_gllvm_cov", mask)
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_zinb_gllvm_cov: hessian must be :observed or :fisher; got :$hessian"))
    p, n = size(Y)
    size(X, 1) == p && size(X, 2) == n ||
        throw(DimensionMismatch("X must be (p, n, q) = ($p, $n, q); got $(size(X))"))
    q_full = size(X, 3)
    _check_finite_covariates(X, "fit_zinb_gllvm_cov")
    γ_fixed_mask = _fixed_zero_mask(γ_fixed, q_full, "γ_fixed")
    X_fit, _ = _slice_fixed_X(X, γ_fixed_mask)
    q = size(X_fit, 3)
    _check_twopart_counts("fit_zinb_gllvm_cov", Y, "non-negative integer counts")
    _warn_zero_columns && _warn_all_zero_count_columns(Y, nothing; caller = "fit_zinb_gllvm_cov")
    rr = rr_theta_len(p, K)
    nθ = 2p + 2q + rr + 1
    θ0 = if θ_init === nothing
        βz0, βc0, Λc0 = _zi_warmstart(Y, K)
        vcat(βz0, zeros(q), βc0, zeros(q), pack_lambda(Λc0), log(10.0))
    else
        θin = collect(Float64, θ_init)
        length(θin) == nθ || throw(ArgumentError(
            "θ_init length ($(length(θin))) must equal $nθ = 2p+2q+rr+1"))
        all(isfinite, θin) || throw(ArgumentError(
            "fit_zinb_gllvm_cov: θ_init contains non-finite values"))
        θin
    end
    function negll(θ)
        βz = θ[1:p]
        γz = θ[(p + 1):(p + q)]
        βc = θ[(p + q + 1):(2p + q)]
        γc = θ[(2p + q + 1):(2p + 2q)]
        Λc = unpack_lambda(θ[(2p + 2q + 1):(2p + 2q + rr)], p, K)
        r = exp(θ[2p + 2q + rr + 1])
        Oz = _build_offset(X_fit, γz)
        Oc = _build_offset(X_fit, γc)
        _eta_above_clamp(βc, Oc) && return 1e12   # #869: η-clamp plateau (log-link count part)
        v = try
            -zinb_marginal_loglik_laplace(Y, Λc, βz, βc, r; hessian = hessian,
                                         offsetz = Oz, offsetc = Oc,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    # iterations ≤ 0: evaluate at θ0 only (shared-start / transport checks; no
    # second LBFGS wander on the shared-r ridge). No optimiser ran, so
    # `converged` cannot be true — `_fit_verdict` also refuses a sentinel nll.
    if iterations <= 0
        θ̂ = θ0
        nll0 = negll(θ̂)
        βẑ = θ̂[1:p]
        γz_free = θ̂[(p + 1):(p + q)]
        βĉ = θ̂[(p + q + 1):(2p + q)]
        γc_free = θ̂[(2p + q + 1):(2p + 2q)]
        Λĉ = unpack_lambda(θ̂[(2p + 2q + 1):(2p + 2q + rr)], p, K)
        r̂ = min(exp(θ̂[2p + 2q + rr + 1]), _ZINB_R_CAP)
        γẑ = collect(Float64, _expand_fixed_zero(γz_free, γ_fixed_mask))
        γĉ = collect(Float64, _expand_fixed_zero(γc_free, γ_fixed_mask))
        ll, conv, iters = _fit_verdict(nll0, false, 0)
        conv = _eta_cap_verdict(conv, LogLink(), βĉ, _build_offset(X_fit, γc_free);
                                caller = "fit_zinb_gllvm_cov")
        return ZINBCovFit(βẑ, γẑ, βĉ, γĉ, collect(Bool, γ_fixed_mask), Λĉ, r̂,
                          ll, conv, iters)
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    res = Optim.optimize(negll, θ0, ls, opts; autodiff = :finite)
    if hessian === :observed
        clear = θ -> _zi_min_site_eigen(ZINB(exp(θ[2p + 2q + rr + 1])), Y,
            unpack_lambda(θ[(2p + 2q + 1):(2p + 2q + rr)], p, K), θ[1:p],
            θ[(p + q + 1):(2p + q)], _build_offset(X_fit, θ[(2p + q + 1):(2p + 2q)]),
            newton_maxiter, newton_tol;
            offsetz = _build_offset(X_fit, θ[(p + 1):(p + q)])) >= 1.1 * ZI_LAPLACE_EIGMIN_FLOOR
        fisher_start = () -> begin
            ff = fit_zinb_gllvm_cov(Y; X = X, K = K, γ_fixed = γ_fixed, θ_init = θ_init,
                hessian = :fisher, g_tol = g_tol, iterations = iterations,
                newton_maxiter = newton_maxiter, newton_tol = newton_tol,
                _warn_zero_columns = false, _flag_flat_size = false)
            vcat(ff.βz, ff.γz[.!γ_fixed_mask], ff.βc, ff.γc[.!γ_fixed_mask],
                 pack_lambda(ff.Λc), log(ff.r))
        end
        res = _zi_cov_fisher_restart(negll, res, clear, fisher_start, ls, opts)
    end
    se_logr = _flag_flat_size && Optim.converged(res) ? _nb2_size_logse(negll, Optim.minimizer(res)) : NaN
    θ̂ = Optim.minimizer(res)
    βẑ = θ̂[1:p]
    γz_free = θ̂[(p + 1):(p + q)]
    βĉ = θ̂[(p + q + 1):(2p + q)]
    γc_free = θ̂[(2p + q + 1):(2p + 2q)]
    Λĉ = unpack_lambda(θ̂[(2p + 2q + 1):(2p + 2q + rr)], p, K)
    r̂ = min(exp(θ̂[2p + 2q + rr + 1]), _ZINB_R_CAP)
    γẑ = collect(Float64, _expand_fixed_zero(γz_free, γ_fixed_mask))
    γĉ = collect(Float64, _expand_fixed_zero(γc_free, γ_fixed_mask))
    ll, conv, iters = _fit_verdict(res)
    conv = _eta_cap_verdict(conv, LogLink(), βĉ, _build_offset(X_fit, γc_free);
                            caller = "fit_zinb_gllvm_cov")
    conv = _zi_cov_guard_verdict(conv, ZINB(r̂), Y, Λĉ, βẑ, βĉ,
                                 _build_offset(X_fit, γz_free), _build_offset(X_fit, γc_free),
                                 hessian, newton_maxiter, newton_tol; caller = "fit_zinb_gllvm_cov")
    conv = _converged_veto_all_zero_columns(conv, Y, nothing, _warn_zero_columns)
    converged_before_size = conv
    conv = _nb2_size_flat_verdict(conv, se_logr, r̂; caller = "fit_zinb_gllvm_cov")
    return ZINBCovFit(βẑ, γẑ, βĉ, γĉ, collect(Bool, γ_fixed_mask), Λĉ, r̂,
                      ll, conv, iters, String[], String[], converged_before_size && !conv)
end

# ---------------------------------------------------------------------------
# Zero-inflated binomial (ZIB) — structural zero × Binomial(N, μ) count, with
# μ = logistic(η^c) and a shared scalar number of trials N. π → 0 ⇒ plain
# Binomial; N = 1 is the zero-inflated Bernoulli. Mirrors the ZINB substrate:
# the count-zero score magnitude rμ/(r+μ) is replaced by Nμ, and the NB2 count
# info μr/(r+μ) by the binomial-logit info Nμ(1−μ).
# ---------------------------------------------------------------------------

# Count-part expected information E[(∂logf/∂η^c)²] for the zero-inflated binomial
# (N trials, μ = success prob). As π → 0 this → Nμ(1−μ), the binomial-logit info.
function _zi_Icc_binom(π, μ, N)
    p0 = (one(μ) - μ)^N
    P0 = π + (one(π) - π) * p0
    Ibin = N * μ * (one(μ) - μ)              # = Nμ(1−μ), the binomial-logit info
    c = (N * μ)^2
    Icc = (one(π) - π) * (Ibin - π * p0 * c / P0)
    return max(Icc, 1e-12)
end

"""
    ZIB(N)

Marker for the zero-inflated binomial family: structural zero prob
`π = logistic(η^z)` mixed with a `Binomial(N, μ)` count, success probability
`μ = logistic(η^c)`, shared number of trials `N`. `π → 0 ⇒` plain Binomial;
`N = 1` is the zero-inflated Bernoulli.
"""
struct ZIB
    N::Int
end

function _tp_pieces(f::ZIB, y, ηz, ηc)
    π = inv(one(ηz) + exp(-ηz))
    μ = inv(one(ηc) + exp(-ηc))              # logit link for the count part
    N = f.N
    Wz = π * (one(π) - π)
    Wcc = _zi_Icc_binom(π, μ, N)
    if y > 0
        sc = y - N * μ
        logf = _tp_log1m_logistic(ηz, π) + logpdf(Binomial(N, μ), Int(y))
        return (-π, sc, Wz, Wcc, logf)
    else
        p0 = (one(μ) - μ)^N
        P0 = π + (one(π) - π) * p0
        g = (one(π) - π) * p0 / P0           # posterior P(binomial-zero | y=0)
        sz = π * (one(π) - π) * (one(π) - p0) / P0
        return (sz, -g * N * μ, Wz, Wcc, log(P0))
    end
end

"""
    zib_marginal_loglik_laplace(Y, Λc, βz, βc, N; Λz=nothing, kwargs...) -> Float64

Two-part Laplace log-marginal for a zero-inflated binomial GLLVM (`N` trials).
`Y` is p×n with counts in `0:N`. `Λc = 0` ⇒ exact independent ZIB loglik;
`β^z → −∞` ⇒ the plain Binomial marginal.
"""
function zib_marginal_loglik_laplace(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, N::Integer;
        Λz::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    p, K = size(Λc)
    _check_twopart_marginal_support(Y, "zib_marginal_loglik_laplace")
    Λz_ = Λz === nothing ? zeros(p, K) : Λz
    return twopart_marginal_loglik_laplace(ZIB(Int(N)), Y, Λz_, Λc, βz, βc; kwargs...)
end

"""
    ZIBFit

Result of [`fit_zib_gllvm`](@ref): structural-zero logits `βz`, count success-logit
intercepts `βc`, count loadings `Λc`, the shared number of trials `N`, `loglik`,
`converged`, `iterations`.
`offset` is the p×n training offset on the count / positive-part predictor `η^c` (`nothing`
when the fit had none); [`predict`](@ref), [`getLV`](@ref) and `residuals` use it by default.
"""
struct ZIBFit
    βz::Vector{Float64}
    βc::Vector{Float64}
    Λc::Matrix{Float64}
    N::Int
    loglik::Float64
    converged::Bool
    iterations::Int
    offset::Union{Nothing,Matrix{Float64}}   # training count offset (p×n); `nothing` = none
end
# Pre-offset compat tier: no stored training offset.
ZIBFit(βz, βc, Λc, N, loglik, converged, iterations) =
    ZIBFit(βz, βc, Λc, N, loglik, converged, iterations, nothing)

function Base.show(io::IO, f::ZIBFit)
    p, K = size(f.Λc)
    print(io, "ZIBFit(p=", p, ", K=", K, ", N=", f.N,
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

# Warm start for the zero-inflated binomial fit: success-logit intercept from the
# positive-part success fraction, structural-zero logit from the excess-zero share
# (over the binomial-zero rate), SVD loadings of the logit residuals.
function _zib_warmstart(Y::AbstractMatrix, N::Integer, K::Integer; offset = nothing)
    p, n = size(Y)
    βz0 = Vector{Float64}(undef, p); βc0 = Vector{Float64}(undef, p)
    _logit(x) = (xx = clamp(x, 1e-3, 1 - 1e-3); log(xx / (1 - xx)))
    @inbounds for t in 1:p
        propzero = count(==(0), view(Y, t, :)) / n
        s = 0.0; c = 0
        for j in 1:n
            if Y[t, j] > 0
                s += Y[t, j] / N; c += 1
            end
        end
        μ̂ = c == 0 ? 1.0 / N : clamp(s / c, 1e-3, 1 - 1e-3)
        βc0[t] = _logit(μ̂)
        excess = clamp(propzero - (1 - μ̂)^N, 1e-3, 0.8)
        βz0[t] = log(excess / (1 - excess))
    end
    Zc = [Y[t, j] > 0 ? _logit(Y[t, j] / N) - βc0[t] : 0.0 for t in 1:p, j in 1:n]
    _tp_offset_warmstart!(βc0, Zc, Y, offset)
    F = svd(Zc); kk = min(K, length(F.S))
    Λc0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λc0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end
    return βz0, βc0, Λc0
end

"""
    fit_zib_gllvm(Y; K, N, …) -> ZIBFit

Fit a zero-inflated binomial GLLVM by L-BFGS over `[βz; βc; vec(Λc)]` (Λz=0),
with a shared number of trials `N`. `Y` p×n with counts in `0:N`. Finite-difference
gradient; warm start from the excess-zero share + positive-part success logits +
SVD loadings.

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. For this family no observed
count-part weight is implemented yet, so both selectors give the identical
Fisher-weight objective, which differs from TMB's.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref).
Start 1 is the usual SVD warm start; starts `2:n_init` use seeded lower-triangular
`0.3 * randn` loadings. Fit time is roughly `n_init` times the single-start time. A start
that throws is skipped; if all of starts `2:n_init` fail, the first fit is returned.
"""
function fit_zib_gllvm(Y::AbstractMatrix{<:Real}; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_zib_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_zib_gllvm_start, Y, K, n_init, kwargs; startkw = :_Λ_init)
end

function _fit_zib_gllvm_start(Y::AbstractMatrix{<:Real}; mask = nothing, K::Integer, N::Integer,
        offset = nothing,
        hessian::Symbol = :observed,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _Λ_init = nothing)
    Y = _ordinary_response(Y; caller = "fit_zib_gllvm")
    _refuse_mask_route("fit_zib_gllvm", mask)
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = nothing,
                               caller = "fit_zib_gllvm", maskable = false)
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_zib_gllvm: hessian must be :observed or :fisher; got :$hessian"))
    _check_twopart_counts("fit_zib_gllvm", Y, "integer counts 0..N")
    rr = rr_theta_len(p, K)
    βz0, βc0, Λc0 = _zib_warmstart(Y, N, K; offset = offset)
    Λc0 = _n_init_loading_start(Λc0, _Λ_init, p, K, "fit_zib_gllvm")
    θ0 = vcat(βz0, βc0, pack_lambda(Λc0))
    function negll(θ)
        βz = θ[1:p]; βc = θ[(p + 1):(2p)]
        Λc = unpack_lambda(θ[(2p + 1):(2p + rr)], p, K)
        v = try
            -zib_marginal_loglik_laplace(Y, Λc, βz, βc, N; offsetc = offset, hessian = hessian,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    βz = θ̂[1:p]; βc = θ̂[(p + 1):(2p)]
    Λc = unpack_lambda(θ̂[(2p + 1):(2p + rr)], p, K)
    return ZIBFit(βz, βc, Λc, Int(N), _fit_verdict(res)..., _stored_offset(offset))
end

"""
    ZIBCovFit

Result of [`fit_zib_gllvm_cov`](@ref): ZIB under shared site-X with separate
structural-zero slopes `γz` and count slopes `γc` (Identity 2026-08-15;
`Λ_z = 0`) and fixed trial count `N`. Fields: `βz`, `γz`, `βc`, `γc`,
`γ_fixed` (Bool mask of fixed-zero covariate columns applied to both parts),
count loadings `Λc`, `N`, `loglik`, `converged`, `iterations`.
"""
struct ZIBCovFit
    βz::Vector{Float64}
    γz::Vector{Float64}
    βc::Vector{Float64}
    γc::Vector{Float64}
    γ_fixed::Vector{Bool}
    Λc::Matrix{Float64}
    N::Int
    loglik::Float64
    converged::Bool
    iterations::Int
end

function Base.show(io::IO, f::ZIBCovFit)
    p, K = size(f.Λc); q = length(f.γc)
    print(io, "ZIBCovFit(p=", p, ", q=", q, ", K=", K, ", N=", f.N,
          any(f.γ_fixed) ? ", fixed γ=$(count(f.γ_fixed))" : "",
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_zib_gllvm_cov(Y; X, K, N, γ_fixed=nothing, …) -> ZIBCovFit

Fit a zero-inflated binomial GLLVM **with shared site covariates**. It uses
separate occurrence and success coefficients:

- structural-zero logit: `η^z_{ts} = β^z_t + Σ_k X[t,s,k]·γ^z_k` (`Λ_z = 0`)
- count success logit: `η^c_{ts} = β^c_t + Σ_k X[t,s,k]·γ^c_k + (Λ_c z_s)_t`
- shared fixed trials `N` (same contract as [`fit_zib_gllvm`](@ref))

Packing is `[βz; γz; βc; γc; pack(Λc)]`. Offsets
`Oz = _build_offset(X, γz)` / `Oc = _build_offset(X, γc)` feed the existing
ZIB Laplace marginal. Finite-difference gradient; warm start from
[`fit_zib_gllvm`](@ref)'s excess-zero / positive-success / SVD start with `γ=0`.

`X` is `(p, n, q)`. `γ_fixed` optionally zeros selected covariate columns for
**both** parts (same contract as [`fit_zip_gllvm_cov`](@ref)). Twin light
RCall Δ is out of scope (twin ZIP/ZINB cut; no live twin ZIB).

`hessian` selects the two-part Laplace log-det curvature (`:observed` default /
`:fisher`); the mode search does not depend on it. As for the no-covariate
fitter, no observed count-part weight is implemented yet, so both selectors
give the identical Fisher-weight objective.
"""
function fit_zib_gllvm_cov(Y::AbstractMatrix{<:Real}; mask = nothing, X::AbstractArray{<:Real, 3},
        K::Integer, N::Integer, γ_fixed = nothing, hessian::Symbol = :observed,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    _refuse_mask_route("fit_zib_gllvm_cov", mask)
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_zib_gllvm_cov: hessian must be :observed or :fisher; got :$hessian"))
    p, n = size(Y)
    size(X, 1) == p && size(X, 2) == n ||
        throw(DimensionMismatch("X must be (p, n, q) = ($p, $n, q); got $(size(X))"))
    q_full = size(X, 3)
    _check_finite_covariates(X, "fit_zib_gllvm_cov")
    γ_fixed_mask = _fixed_zero_mask(γ_fixed, q_full, "γ_fixed")
    X_fit, _ = _slice_fixed_X(X, γ_fixed_mask)
    q = size(X_fit, 3)
    _check_twopart_counts("fit_zib_gllvm_cov", Y, "integer counts 0..N")
    rr = rr_theta_len(p, K)
    βz0, βc0, Λc0 = _zib_warmstart(Y, N, K)
    # Search on a centred and scaled copy of the design (an exact reparametrisation of
    # both linear predictors, see `_standardise_cov_design`).
    X_std, x_centre, x_scale = _standardise_cov_design(X_fit)
    θ0 = vcat(βz0, zeros(q), βc0, zeros(q), pack_lambda(Λc0))
    function negll(θ)
        βz = θ[1:p]
        γz = θ[(p + 1):(p + q)]
        βc = θ[(p + q + 1):(2p + q)]
        γc = θ[(2p + q + 1):(2p + 2q)]
        Λc = unpack_lambda(θ[(2p + 2q + 1):(2p + 2q + rr)], p, K)
        Oz = _build_offset(X_std, γz)
        Oc = _build_offset(X_std, γc)
        v = try
            -zib_marginal_loglik_laplace(Y, Λc, βz, βc, N; hessian = hessian,
                                         offsetz = Oz, offsetc = Oc,
                                         maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    # Back to the scale of `X` as supplied.
    γz_free = θ̂[(p + 1):(p + q)] ./ x_scale
    βẑ = θ̂[1:p] .- x_centre * γz_free
    γc_free = θ̂[(2p + q + 1):(2p + 2q)] ./ x_scale
    βĉ = θ̂[(p + q + 1):(2p + q)] .- x_centre * γc_free
    Λĉ = unpack_lambda(θ̂[(2p + 2q + 1):(2p + 2q + rr)], p, K)
    γẑ = collect(Float64, _expand_fixed_zero(γz_free, γ_fixed_mask))
    γĉ = collect(Float64, _expand_fixed_zero(γc_free, γ_fixed_mask))
    return ZIBCovFit(βẑ, γẑ, βĉ, γĉ, collect(Bool, γ_fixed_mask), Λĉ, Int(N),
                     _fit_verdict(res)...)
end
