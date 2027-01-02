# Read-only diagnostics / model-comparison layer over already-fitted GLLVM
# objects. Ports of the gllvmTMB R diagnostics cluster — see each
# docstring for the exact R source file this mirrors
# (`.unlazy/core070-aghq/oracle-source/readback/R/…`). These are
# check/compare/inspect functions only: none of them fit a new model.
#
# Ground rules (see docs/dev-log/core070/diagnostics-slice-notes.md):
#   - loadings comparisons use ΛΛᵀ (tcrossprod) invariants ONLY — never a
#     signed entrywise Λ comparison (rotation/sign are not identified).
#   - where the R diagnostic needs a quantity GLLVModels.jl does not compute
#     (TMB's joint/marginal Laplace random-effect split, a native
#     mixed-family-per-trait surface, a "two-ψ" alternative
#     parameterisation, sdreport SEs for non-Gaussian fits, …) this file
#     implements the subset that exists on GLLVModels.jl fit objects and
#     documents the gap in the docstring. No stub silently claims a
#     result it did not compute.

using Random: AbstractRNG, default_rng

# ---------------------------------------------------------------------
# gllvmTMB_check_consistency — check-consistency.R:131-240
# ---------------------------------------------------------------------

"""
    gllvmTMB_check_consistency(fit::GllvmFit, y::AbstractMatrix;
                                n_sim=100, seed=nothing, X=nothing,
                                Σ_phy=nothing) -> NamedTuple

Port of R's `gllvmTMB_check_consistency()`
(`check-consistency.R:131-240`). R simulates `n_sim` datasets at the
fitted parameters and calls `TMB::checkConsistency()`, which tests
whether the mean *score* (gradient of the negative log-likelihood) at
those parameters is centred at zero — a Laplace/score-non-centring
diagnostic, not an accuracy certificate.

**Gap vs R**: GLLVModels.jl has no TMB joint/marginal Laplace random-effect
split, so this port re-simulates the single-tier (`K_W == 0 &&
!has_diag && K_phy == 0`, `β === nothing`) Gaussian generative model
directly from `fit.pars.Λ` / `fit.pars.σ_eps`, and tests centring of
the packed-NLL score via a Hotelling T² test on the `n_sim` score
vectors (rather than TMB's internal joint/marginal split). `estimate =
TRUE` (the `joint_p_value` re-fit path) is not implemented — that
field is always `missing`. Any other structure (`K_W>0`, `has_diag`,
`K_phy>0`, `has_phy_unique`, fixed-effect `β`) throws `ArgumentError` rather than
silently simulating the wrong generative model. The per-trait intercepts
estimated by `fit_gllvm(Y; family = Normal(), K)` are supported.

Returns a `NamedTuple` with fields mirroring the R object:
`marginal_p_value`, `marginal_bias` (`Dict{String,Float64}` per
parameter), `joint_p_value` (`missing`), `flagged_parameters`
(`Vector{String}`, `|t-stat| > 2` on the per-parameter bias), `n_sim`,
`threshold`, `diagnostics` (`Vector{String}`), `scores` (the raw
`n_sim × n_par` score matrix).
"""
function gllvmTMB_check_consistency(fit::GllvmFit, y::AbstractMatrix;
                                     n_sim::Integer = 100,
                                     seed::Union{Nothing,Integer} = nothing,
                                     X = nothing, Σ_phy = nothing)
    n_sim >= 2 || throw(ArgumentError("n_sim must be >= 2; got $n_sim"))
    m = fit.model
    (m.K_W == 0 && !m.has_diag && m.K_phy == 0 && !m.has_phy_unique) || throw(ArgumentError(
        "gllvmTMB_check_consistency only supports the single-tier Gaussian model " *
        "(K_W == 0, has_diag == false, K_phy == 0, has_phy_unique == false); the " *
        "fitted model has structure " *
        "GLLVModels.jl does not yet re-simulate for this check"))
    isempty(fit.pars.β) || _has_intercept_design(fit) || throw(ArgumentError(
        "gllvmTMB_check_consistency does not support fixed-effect design X yet"))

    rng = seed === nothing ? default_rng() : MersenneTwister(Int(seed))
    Λ = fit.pars.Λ
    σ_eps = fit.pars.σ_eps
    p, K = size(Λ)
    n = size(y, 2)
    θ̂ = fit.pars.θ_packed
    n_par = length(θ̂)
    terms, _ = _confint_all_term_names(fit)

    scores = Matrix{Float64}(undef, n_sim, n_par)
    for s in 1:n_sim
        Z = randn(rng, K, n)
        ysim = Λ * Z .+ σ_eps .* randn(rng, p, n)
        _has_intercept_design(fit) && (ysim .+= _intercept_mean(fit))
        nll_s = _confint_reconstruct_nll(fit, ysim, X, Σ_phy)
        scores[s, :] = ForwardDiff.gradient(nll_s, θ̂)
    end

    marginal_b = vec(Statistics.mean(scores; dims = 1))
    marginal_se = vec(Statistics.std(scores; dims = 1)) ./ sqrt(n_sim)
    tstat = [marginal_se[i] > 0 ? marginal_b[i] / marginal_se[i] : NaN for i in 1:n_par]

    threshold = 2.0
    flagged = String[terms[i] for i in 1:n_par if isfinite(tstat[i]) && abs(tstat[i]) > threshold]

    # Hotelling T² omnibus test that the mean score vector is zero,
    # using the sample covariance of the score rows (drop near-singular
    # directions rather than fail outright — mirrors R's "information
    # matrix singular" defensive path).
    Σ_scores = Statistics.cov(scores)
    marginal_p = NaN
    flags = String[]
    try
        Σreg = Σ_scores + 1e-10 * I
        T2 = n_sim * (marginal_b' * (Σreg \ marginal_b))
        F = T2 * (n_sim - n_par) / (n_par * (n_sim - 1))
        if n_sim > n_par && isfinite(F) && F >= 0
            fd = Distributions.FDist(n_par, n_sim - n_par)
            marginal_p = 1 - cdf(fd, F)
        else
            push!(flags, "information_matrix_singular")
        end
    catch caught_err
        caught_err isa InterruptException && rethrow()
        push!(flags, "information_matrix_singular")
    end

    if !isnan(marginal_p) && marginal_p <= 0.05
        push!(flags, "marginal_score_non_centred")
    end
    if !isempty(flagged) && !("marginal_score_non_centred" in flags)
        push!(flags, "marginal_score_non_centred")
    end
    if isnan(marginal_p) && isempty(flags)
        push!(flags, "marginal_p_value_unavailable")
    end
    if isempty(flags)
        push!(flags, "no_centring_warning")
    end

    return (marginal_p_value = marginal_p,
            marginal_bias = Dict(terms[i] => marginal_b[i] for i in 1:n_par),
            joint_p_value = missing,
            flagged_parameters = flagged,
            n_sim = Int(n_sim),
            threshold = threshold,
            diagnostics = flags,
            scores = scores)
end

# ---------------------------------------------------------------------
# check_auto_residual — check-auto-residual.R
# ---------------------------------------------------------------------

"""
    check_auto_residual(fit) -> NamedTuple

Port of R's `check_auto_residual()` (`check-auto-residual.R`). R flags
two configurations that make `link_residual = "auto"` incoherent:
within-trait family mixing (error) and ordinal-probit traits (warning
— the latent residual is already standardised at 1, so `"auto"` would
over-count).

**Gap vs R**: GLLVModels.jl's fit types are one family per whole model (no
native per-trait mixed-family surface yet), so the family-mixing branch
never fires on the current family surface — `mixed_family = false`
always, documented rather than silently verified. The ordinal-probit
branch is fully checked against `fit.link`.

Returns `(coherent::Bool, mixed_family::Bool, ordinal_probit::Bool,
messages::Vector{String})`.
"""
function check_auto_residual(fit)
    messages = String[]
    mixed_family = false  # gap: no per-trait mixed-family GLLVModels.jl surface yet
    ordinal_probit = false
    if hasfield(typeof(fit), :link) && hasfield(typeof(fit), :C)
        link = fit.link
        if link isa ProbitLink
            ordinal_probit = true
            push!(messages,
                  "ordinal trait uses ProbitLink: link_residual = \"auto\" would add a " *
                  "second unit-variance term over the already-standardised latent residual")
        end
    end
    coherent = !mixed_family && !ordinal_probit
    return (coherent = coherent, mixed_family = mixed_family,
            ordinal_probit = ordinal_probit, messages = messages)
end

# ---------------------------------------------------------------------
# sanity_multi — postfit-2 required surface
# ---------------------------------------------------------------------

"""
    sanity_multi(fit; y=nothing, X=nothing, Σ_phy=nothing, grad_tol=1e-3,
                 gradient_thresh=1e-2, se_thresh=100, io=nothing) -> NamedTuple

Port of R's `sanity_multi()` (`methods-gllvmTMB.R:2362-2487`, gllvmTMB 0.7.1):
the fast first screen after fitting. The result carries R's flags under R's
names and in R's order, followed by the Julia composite verdict:

  - `converged`: `fit.converged` when present (R: `opt\$convergence == 0`),
    `missing` on a fit type that does not record it.
  - `max_gradient`: `max |g|` of the packed-NLL gradient at `θ̂` (R: max
    absolute gradient component of the TMB objective at the optimum). On a
    fit made with `lambda_constraint`, the pinned loadings are not
    parameters and are left out, as R's `map` leaves them out of `opt\$par`;
    the same holds for the Hessian behind `sdreport_ok` and `pd_hessian`.
  - `sdreport_ok`: whether the observed-information Hessian at `θ̂` could be
    computed and is finite (R: `sdreport()` succeeded). When it is `false`,
    `sdreport_error` follows with the reason, as in R.
  - `pd_hessian`: whether that Hessian is positive definite (R: `pdHess`).
  - `max_se`: the largest Wald standard error of the fixed-effect
    coefficients (`confint(fit, y; parm = "beta")`; R: largest `b_fix` SE
    from `sdreport()`), non-finite SEs dropped as R's `na.rm = TRUE` does;
    `missing` (R: `NA`) when no SE is available. On a fit made with `priors` it
    is `missing` and `max_se_reason` follows with the reason.
  - `rr_B_min_loading`: `min |diag(Λ[1:K, 1:K])|` of the unit-tier
    loadings, present only when the fit has a latent term (`K ≥ 1`; R:
    only when `use\$rr_B`).
  - `rr_W_min_loading`: the same for the within-unit loadings `Λ_W`,
    present only on a `GllvmFit` with `K_W ≥ 1` (R: only when `use\$rr_W`).

The quantities that need the objective (`max_gradient`, `sdreport_ok`,
`pd_hessian`, `max_se`) are computed for a `GllvmFit` with `y` supplied
(and `X` / `Σ_phy` when the fit used them) and are `missing` otherwise: the
fit object does not store its data, unlike R's fit, which carries its TMB
object.

The Julia composite verdict follows R's flags:

  - `pass`: `loadings_finite`, convergence not `false`, `pd_hessian` not
    `false` and `gradient_ok` not `false`.
  - `loadings_finite`: every loading entry (`_loadings(fit)`) is finite.
  - `gradient_norm`: Euclidean norm of the packed-NLL gradient at `θ̂`
    (free parameters only, as for `max_gradient`).
  - `gradient_ok` — `gradient_norm < grad_tol` (or `missing`).
  - `messages`: one line per failed check.

`gradient_thresh` and `se_thresh` are R's thresholds and drive only R's
PASS/WARN report lines; `grad_tol` drives `gradient_ok` and `pass`.

R always prints its report and returns the flags invisibly. Here the report
is written only when `io` is an `IO`, in R's layout (`"%-44s %s"`, `%.3g`
for the numbers, same labels and PASS/WARN rules). A check whose quantity is
`missing` reads `NOT CHECKED`, a state R's report does not have. The labels
of the loading lines use R's fallback unit names (`unit`, `site_species`),
since a Julia fit does not record the data's column names.

**Gap vs R**: R withholds the Hessian and SE checks on an MSPL fit and
judges a ridged fit by its penalised gradient; GLLVModels.jl has neither
estimator, so those branches do not exist here.
"""
function sanity_multi(fit; y = nothing, X = nothing, Σ_phy = nothing, grad_tol::Real = 1e-3,
                      gradient_thresh::Real = 1e-2, se_thresh::Real = 100,
                      io::Union{Nothing,IO} = nothing)
    messages = String[]
    converged = hasfield(typeof(fit), :converged) ? fit.converged : missing
    if converged === false
        push!(messages, "optimizer did not report convergence")
    end

    Λ = _loadings(fit)
    loadings_finite = all(isfinite, Λ)
    loadings_finite || push!(messages, "non-finite loadings")

    pd_hessian = missing
    gradient_norm = missing
    gradient_ok = missing
    max_gradient = missing
    sdreport_ok = missing
    max_se = missing
    max_se_reason = nothing
    if fit isa GllvmFit && y !== nothing
        θ̂ = fit.pars.θ_packed
        nll = _confint_reconstruct_nll(fit, y, X, Σ_phy)
        # Loadings pinned by `lambda_constraint` are not parameters (gllvmTMB
        # maps them off, so R's gradient and `pdHess` cover the free vector
        # only): drop them from the gradient and the Hessian (refs #794).
        pins = _lambda_constraint_pinned_theta_indices(fit)
        free = setdiff(eachindex(θ̂), pins)
        g = ForwardDiff.gradient(nll, θ̂)
        isempty(pins) || (g = g[free])
        max_gradient = maximum(abs, g)
        gradient_norm = LinearAlgebra.norm(g)
        gradient_ok = gradient_norm < grad_tol
        gradient_ok || push!(messages, "gradient norm $(round(gradient_norm, digits = 6)) exceeds grad_tol")
        H = try
            ForwardDiff.hessian(nll, θ̂)
        catch caught_err
            caught_err isa InterruptException && rethrow()
            nothing
        end
        H === nothing || isempty(pins) || (H = H[free, free])
        sdreport_ok = H !== nothing && all(isfinite, H)
        pd_hessian = sdreport_ok ? isposdef((H .+ H') ./ 2) : false
        pd_hessian === false && push!(messages, "observed-information Hessian is not positive definite")
        max_se_reason = _prior_refusal(fit, "A standard error or interval")
        if sdreport_ok && max_se_reason === nothing
            ci_kw = Σ_phy === nothing ? (; X = X) : (; X = X, Σ_phy = Σ_phy)
            se = try
                confint(fit, y; method = :wald, parm = "beta", ci_kw...).se
            catch e
                # R: tryCatch(.gllvmTMB_b_fix_se(object), error = function(e) NA_real_)
                @debug "sanity_multi: fixed-effect standard errors unavailable; max_se is missing" exception = e
                Float64[]
            end
            se = filter(isfinite, se)
            max_se = isempty(se) ? missing : maximum(se)
        end
    end

    flags = Pair{Symbol,Any}[:converged => converged, :max_gradient => max_gradient,
                             :sdreport_ok => sdreport_ok]
    sdreport_ok === false && push!(flags, :sdreport_error => "observed-information Hessian unavailable or non-finite")
    push!(flags, :pd_hessian => pd_hessian, :max_se => max_se)
    max_se_reason === nothing || push!(flags, :max_se_reason => max_se_reason)
    K = size(Λ, 2)
    if K >= 1
        push!(flags, :rr_B_min_loading => minimum(abs, diag(Λ[1:K, 1:K])))
    end
    if fit isa GllvmFit && fit.model.K_W >= 1
        ΛW = fit.pars.Λ_W
        push!(flags, :rr_W_min_loading => minimum(abs, diag(ΛW[1:fit.model.K_W, 1:fit.model.K_W])))
    end

    pass = loadings_finite && (converged !== false) &&
           (pd_hessian === missing || pd_hessian) &&
           (gradient_ok === missing || gradient_ok)
    push!(flags, :pass => pass, :loadings_finite => loadings_finite,
          :gradient_norm => gradient_norm, :gradient_ok => gradient_ok, :messages => messages)
    res = NamedTuple(flags)
    io === nothing || _print_sanity_multi(io, res, gradient_thresh, se_thresh)
    return res
end

_sanity_g3(x) = x === missing ? "NA" : Printf.@sprintf("%.3g", x)
_sanity_line(io, label, status) = println(io, rpad(label, 44), " ", status)

# R's report lines (methods-gllvmTMB.R:2369-2483), in R's order and layout.
function _print_sanity_multi(io::IO, r::NamedTuple, gradient_thresh::Real, se_thresh::Real)
    _sanity_line(io, "Optimiser convergence (== 0):",
                 r.converged === missing ? "NOT CHECKED" : r.converged ? "PASS" : "FAIL")
    glabel = Printf.@sprintf("Max |gradient| < %.1e:", gradient_thresh)
    _sanity_line(io, glabel, r.max_gradient === missing ? "NOT CHECKED" :
                 (r.max_gradient < gradient_thresh ? "PASS" : "WARN") * " (max |gr| = $(_sanity_g3(r.max_gradient)))")
    _sanity_line(io, "Hessian positive-definite:",
                 r.pd_hessian === missing ? "NOT CHECKED" : r.pd_hessian ? "PASS" : "WARN")
    r.sdreport_ok === false && _sanity_line(io, "sdreport available:", "WARN ($(r.sdreport_error))")
    selabel = "Max fixed-effect SE < $(Printf.@sprintf("%g", se_thresh)):"
    _sanity_line(io, selabel, r.sdreport_ok === missing ? "NOT CHECKED" :
                 haskey(r, :max_se_reason) ? "NOT CHECKED ($(r.max_se_reason))" :
                 (r.max_se !== missing && r.max_se < se_thresh ? "PASS" : "WARN") * " (max SE = $(_sanity_g3(r.max_se)))")
    if haskey(r, :rr_B_min_loading)
        _sanity_line(io, "latent(unit, d=B) diag loadings non-zero:",
                     (r.rr_B_min_loading > 1e-3 ? "PASS" : "WARN") * " (min |Lambda_B diag| = $(_sanity_g3(r.rr_B_min_loading)))")
    end
    if haskey(r, :rr_W_min_loading)
        _sanity_line(io, "latent(site_species, d=W) diag loadings non-zero:",
                     (r.rr_W_min_loading > 1e-3 ? "PASS" : "WARN") * " (min |Lambda_W diag| = $(_sanity_g3(r.rr_W_min_loading)))")
    end
    return nothing
end

# ---------------------------------------------------------------------
# gllvmTMB_diagnose / check_gllvmTMB — diagnose.R:1548-2213
# ---------------------------------------------------------------------

"""
    gllvmTMB_diagnose(fit; y=nothing, X=nothing, Σ_phy=nothing,
                       var_tol=1e-4, corr_tol=0.995) -> NamedTuple

Port of R's `gllvmTMB_diagnose()` (`diagnose.R:2005-2213`), the
holistic fit-health summary that wraps `check_gllvmTMB()`'s boundary
scan. This port composes [`sanity_multi`](@ref) with a boundary-flag
scan over the implied `Σ_y`: for a `GllvmFit`, [`sigma_y_site`](@ref)
(all non-phylo tiers — `Λ_B`, `Λ_W`, `σ²_B`, `σ²_W`, `σ_eps`); for any other fit
type, `ΛΛᵀ + diag(σ_eps²)` (the only tier those fit types carry), except a
`GaussianPerVarFit`, which uses `ΛΛᵀ + diag(φ²)` with
`φ² = ψ² + fixed_residual_sd²`, its full fitted diagonal:

  - `variance_near_zero` — any of `σ_eps`, `σ_B`, `σ_W`, `σ_phy` within
    `var_tol` of the zero boundary **on the variance scale**: `σ_eps` and
    `σ_phy` are SD-parameterised (`fit.pars`), so they are SQUARED before
    comparison against `var_tol`; `σ²_B` and `σ²_W` are already
    variance-parameterised and compared directly. Mixing an SD-scale and a
    variance-scale threshold under one tolerance would flag inconsistently
    across parameterisations by orders of magnitude; comparing everything
    on the variance scale avoids that.
  - `correlation_near_boundary` — any off-diagonal entry of the
    `Σ_y`-implied correlation matrix with `|ρ| > corr_tol`. Scanned only when
    `Σ_y` has a residual tier. A fit type that carries loadings alone (the
    non-Gaussian families) has `Σ_y = ΛΛᵀ` of rank `K`, whose correlations
    are ±1 for every pair at `K = 1` by construction, so the scan is
    skipped there and raises no flag; [`fit_diagnostic_table`](@ref) reports
    that row as `:unavailable`.

**Gap vs R**: R's `.gllvmTMB_build_fit_health()` (`diagnose.R:15-127`)
also inspects TMB `sdreport` estimability flags, per-family boundary
patterns (binomial-prevalence loading rows, multinomial degeneracy,
ordinal cutpoint span, spatial-domain diameter — `diagnose.R:417-1548`)
that have no GLLVModels.jl equivalent surface yet; those checks are not
ported.

Returns `(pass::Bool, sanity::NamedTuple, boundary_flags::Vector{String},
messages::Vector{String})`.
"""
function gllvmTMB_diagnose(fit; y = nothing, X = nothing, Σ_phy = nothing,
                            var_tol::Real = 1e-4, corr_tol::Real = 0.995)
    sanity = sanity_multi(fit; y = y, X = X, Σ_phy = Σ_phy)
    boundary_flags = String[]
    messages = String[]

    # σ_eps and σ_phy are SD-parameterised; σ²_B and σ²_W are already
    # variance-parameterised. Compare all four on the VARIANCE scale so one
    # var_tol threshold means the same thing for every parameterisation.
    for nm in (:σ_eps, :σ²_B, :σ²_W, :σ_phy)
        if hasfield(typeof(fit), :pars) && haskey(fit.pars, nm) && fit.pars[nm] !== nothing
            is_sd = nm === :σ_eps || nm === :σ_phy
            v = fit.pars[nm]
            vals = v isa AbstractArray ? v : (v,)
            for x in vals
                xvar = is_sd ? x^2 : x
                if isfinite(xvar) && abs(xvar) < var_tol
                    push!(boundary_flags, "variance_near_zero:$(nm)")
                    scale_label = is_sd ? "SD, variance = $(round(xvar, digits = 10))" :
                                           "variance = $(round(xvar, digits = 10))"
                    push!(messages, "$(nm) ($(scale_label)) is within var_tol=$(var_tol) " *
                                     "of the zero boundary (variance scale)")
                    break
                end
            end
        end
    end

    Σy = _implied_Sigma_y(fit)
    d = sqrt.(diag(Σy))
    if _has_residual_tier(fit) && all(isfinite, d) && all(d .> 0)
        R = Σy ./ (d * d')
        pcount = size(R, 1)
        for i in 1:pcount, j in (i + 1):pcount
            if abs(R[i, j]) > corr_tol
                push!(boundary_flags, "correlation_near_boundary:$(i),$(j)")
                push!(messages, "|corr($(i),$(j))| = $(round(R[i, j], digits = 4)) exceeds corr_tol")
            end
        end
    end

    pass = sanity.pass && isempty(boundary_flags)
    return (pass = pass, sanity = sanity, boundary_flags = boundary_flags, messages = messages)
end

"""
    check_gllvmTMB(fit; y=nothing, X=nothing, Σ_phy=nothing, kwargs...) -> NamedTuple

Port of R's `check_gllvmTMB()` (`diagnose.R:1548-2005`), the
umbrella pass/fail gate. This port aggregates
[`sanity_multi`](@ref), [`check_auto_residual`](@ref), and the
boundary scan from [`gllvmTMB_diagnose`](@ref) into a single verdict.

**Gap vs R**: see the gaps documented on `sanity_multi`,
`check_auto_residual`, and `gllvmTMB_diagnose` — this umbrella
inherits all of them (no TMB `sdreport` estimability scan, no
per-family boundary rows beyond the generic variance/correlation
scan, `mixed_family` always `false` on the current GLLVModels.jl family
surface).

Returns `(pass::Bool, sanity::NamedTuple, residual::NamedTuple,
diagnose::NamedTuple, messages::Vector{String})`.
"""
function check_gllvmTMB(fit; y = nothing, X = nothing, Σ_phy = nothing, kwargs...)
    diag = gllvmTMB_diagnose(fit; y = y, X = X, Σ_phy = Σ_phy, kwargs...)
    residual = check_auto_residual(fit)
    messages = vcat(diag.messages, residual.messages)
    pass = diag.pass && residual.coherent
    return (pass = pass, sanity = diag.sanity, residual = residual, diagnose = diag,
            messages = messages)
end

# ---------------------------------------------------------------------
# fit_diagnostic_table (renamed from diagnostic_table) — diagnostic-tables.R:53-151
# ---------------------------------------------------------------------

"""
    fit_diagnostic_table(fit; y=nothing, X=nothing, Σ_phy=nothing, kwargs...) -> NamedTuple

Port of R's `diagnostic_table()` (`diagnostic-tables.R:53-151`), a flat
row-per-check table over [`check_gllvmTMB`](@ref)'s components — the
Julia-idiomatic column-vectors-of-a-NamedTuple shape rather than a
`data.frame`. Renamed from `diagnostic_table` because
R's `diagnostic_table(x, table=)` requires `x` to already carry
`gllvmTMB_diagnostic` metadata attached by a prior call to
`predictive_check()`/`residuals()` — a different call shape from this
function, which takes the raw fit directly.

Returns `(check::Vector{String}, status::Vector{Symbol},
message::Vector{String})` with one row per named check
(`:converged`, `:loadings_finite`, `:pd_hessian`, `:gradient_ok`,
`:variance_boundary`, `:correlation_boundary`, `:auto_residual`); each
`status` is `:pass`, `:fail`, or `:unavailable` (the GLLVModels.jl-gap
cases documented as `missing` upstream). `:correlation_boundary` is
`:unavailable` for a fit with no residual tier (loadings only), where the
correlation scan does not run.
"""
function fit_diagnostic_table(fit; y = nothing, X = nothing, Σ_phy = nothing, kwargs...)
    verdict = check_gllvmTMB(fit; y = y, X = X, Σ_phy = Σ_phy, kwargs...)
    s = verdict.sanity
    _status(x) = x === missing ? :unavailable : (x ? :pass : :fail)

    check = String[]
    status = Symbol[]
    message = String[]

    push!(check, "converged"); push!(status, _status(s.converged))
    push!(message, s.converged === missing ? "not reported on this fit type" : "")

    push!(check, "loadings_finite"); push!(status, _status(s.loadings_finite))
    push!(message, "")

    push!(check, "pd_hessian"); push!(status, _status(s.pd_hessian))
    push!(message, s.pd_hessian === missing ? "no generic Hessian path for this fit type" : "")

    push!(check, "gradient_ok"); push!(status, _status(s.gradient_ok))
    push!(message, s.gradient_ok === missing ? "no generic gradient path for this fit type" : "")

    vboundary = any(f -> startswith(f, "variance_near_zero"), verdict.diagnose.boundary_flags)
    push!(check, "variance_boundary"); push!(status, vboundary ? :fail : :pass)
    push!(message, join(filter(f -> startswith(f, "variance_near_zero"), verdict.diagnose.boundary_flags), "; "))

    cboundary = any(f -> startswith(f, "correlation_near_boundary"), verdict.diagnose.boundary_flags)
    push!(check, "correlation_boundary")
    if _has_residual_tier(fit)
        push!(status, cboundary ? :fail : :pass)
        push!(message, join(filter(f -> startswith(f, "correlation_near_boundary"), verdict.diagnose.boundary_flags), "; "))
    else
        push!(status, :unavailable)
        push!(message, "no residual tier on this fit type: the correlation scan was not run")
    end

    push!(check, "auto_residual"); push!(status, verdict.residual.coherent ? :pass : :fail)
    push!(message, join(verdict.residual.messages, "; "))

    return (check = check, status = status, message = message)
end

# ---------------------------------------------------------------------
# Principal angles between two column spaces. The naive `svd(A'B).S` on
# non-orthonormal A, B is NOT cos(angle) — it conflates the columns'
# norms/skew with the subspace geometry (identical subspaces spanned by
# differently-scaled bases can report a spuriously small max singular
# value, i.e. "separable" when they are the same space). Orthonormalize
# each column space first (thin QR basis), then take the SVD of the
# product of the two orthonormal bases — the textbook principal-angle
# construction (Björck & Golub 1973).
# ---------------------------------------------------------------------
function _principal_angles(A::AbstractMatrix, B::AbstractMatrix)
    QA = Matrix(qr(A).Q)[:, 1:size(A, 2)]
    QB = Matrix(qr(B).Q)[:, 1:size(B, 2)]
    σ = svd(QA' * QB).S
    return acos.(clamp.(σ, 0.0, 1.0))
end

# ---------------------------------------------------------------------
# diagnose_kernel_separability — kernel-helpers.R / kernel-keywords.R
# ---------------------------------------------------------------------

"""
    diagnose_kernel_separability(fit; angle_tol=1e-3) -> NamedTuple

Port of the kernel-separability check in `kernel-helpers.R` /
`kernel-keywords.R`: whether a multi-tier fit's B-tier and W-tier
loading column spaces are identifiably separate. Implemented here as
the smallest principal angle between `range(Λ_B)` and `range(Λ_W)`,
via the textbook principal-angle construction — orthonormalize each
column space first (thin QR basis), then `cos(angle) = σ_max` of the
SVD of the product of the two orthonormal bases (see
[`_principal_angles`](@ref); the naive `svd(Λ_B'Λ_W)` on the raw,
non-orthonormal loadings is NOT `cos(angle)` and can report identical
column spaces as separable). An angle near zero means the two tiers'
latent axes are not separable from the data.

**Fit method.** This method checks the two loading-tier case (`Λ_B` vs
`Λ_W`). Single-tier fits (`K_W == 0`) return `separable = missing` —
there is nothing to separate. Fixed kernel matrices are a different
method (see below): two or more square matrices, a vector of them, or a
`NamedTuple` of them. That result is gllvmTMB's off-diagonal
Frobenius-style similarity (`kernel-helpers.R`), not a principal angle.

**Caveat for `GllvmFit`:** each column of `y` is one unit observed once, so
the data identify only `Λ_B Λ_Bᵀ + Λ_W Λ_Wᵀ`, never the split between the
two tiers (#135). The angle reported for such a fit reflects the
starting values, and `separable = true` does not mean the tiers are
identified.
"""
function diagnose_kernel_separability(fit; angle_tol::Real = 1e-3)
    if !(fit isa GllvmFit) || fit.model.K_W == 0 || fit.pars.Λ_W === nothing
        return (separable = missing, min_principal_angle = missing,
                message = "no W-tier loadings on this fit; nothing to separate")
    end
    Λ_B = fit.pars.Λ
    Λ_W = fit.pars.Λ_W
    angles = _principal_angles(Λ_B, Λ_W)
    angle = isempty(angles) ? 0.0 : minimum(angles)
    separable = angle > angle_tol
    msg = separable ? "" : "smallest principal angle $(round(angle, digits = 6)) rad is below angle_tol"
    return (separable = separable, min_principal_angle = angle, message = msg)
end

# Fixed-kernel separability. Port of gllvmTMB::diagnose_kernel_separability
# and its helpers in R/kernel-helpers.R (.kernel_pair_similarity,
# .kernel_separability_thresholds, .kernel_separability_matrix,
# .kernel_separability_align, .kernel_separability_class). This is a pre-fit
# comparison of square kernel matrices, not the principal-angle fit method above.

const _KERNEL_SEPARABILITY_NOTE =
    "Off-diagonal Frobenius-style similarity between fixed kernel tiers. " *
    "High overlap means component-specific Gamma_shape separation is weak evidence; " *
    "report one network-conditioned covariance unless simulations justify the split."

# True for Float64 / Int and for Union{Missing,Float64}. False for Bool, String,
# Complex, and a bare Missing eltype. Bool is logical in R, not numeric.
function _kernel_numeric_eltype(::Type{Missing})
    return false
end
function _kernel_numeric_eltype(::Type{T}) where {T}
    T <: Bool && return false
    T <: Real && return true
    if T isa Union
        a, b = T.a, T.b
        num_a = a === Missing || _kernel_numeric_eltype(a)
        num_b = b === Missing || _kernel_numeric_eltype(b)
        return num_a && num_b && (a !== Missing || b !== Missing)
    end
    return false
end

function _as_square_kernel(K, name::AbstractString)
    if !(K isa AbstractMatrix) || !_kernel_numeric_eltype(eltype(K)) ||
            size(K, 1) != size(K, 2)
        throw(ArgumentError("Kernel $name must be a numeric square matrix."))
    end
    n = size(K, 1)
    A = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        v = K[i, j]
        if v === missing || ismissing(v) || !isfinite(v)
            throw(ArgumentError("Kernel $name must contain only finite values."))
        end
        A[i, j] = Float64(v)
    end
    return (A .+ transpose(A)) ./ 2
end

function _kernel_pair_similarity(K1::AbstractMatrix{<:Real}, K2::AbstractMatrix{<:Real})
    n = size(K1, 1)
    m = n * (n - 1)
    x = Vector{Float64}(undef, m)
    y = Vector{Float64}(undef, m)
    t = 0
    @inbounds for j in 1:n, i in 1:n
        if i != j
            t += 1
            x[t] = K1[i, j]
            y[t] = K2[i, j]
        end
    end
    # Identical off-diagonal vectors (e.g. level-aligned permutations of the same kernel)
    # should report cosine 1; naive dot/(‖x‖‖y‖) can round 1 ULP below 1.0 in Float64.
    x == y && return 1.0
    denom = sqrt(sum(abs2, x) * sum(abs2, y))
    if isfinite(denom) && denom > 0
        return dot(x, y) / denom
    elseif all(abs.(x) .< 1e-12) && all(abs.(y) .< 1e-12)
        return 1.0
    else
        return 0.0
    end
end

function _kernel_separability_names(n::Integer, names)
    if names === nothing
        return ["K$i" for i in 1:n]
    end
    if !(names isa Union{AbstractVector,Tuple})
        throw(ArgumentError("names must be a vector of kernel names, one per kernel."))
    end
    length(names) == n || throw(ArgumentError(
        "names must have one entry per kernel; got $(length(names)) names for $n kernels."))
    nms = Vector{String}(undef, n)
    for i in 1:n
        nm = names[i]
        if nm isa AbstractArray && !(nm isa AbstractString)
            throw(ArgumentError("names must be a vector of kernel names, one per kernel."))
        end
        if nm === missing || ismissing(nm)
            nms[i] = "K$i"
        else
            s = string(nm)
            nms[i] = isempty(s) ? "K$i" : s
        end
    end
    length(unique(nms)) == n || throw(ArgumentError("Kernel names must be unique."))
    return nms
end

function _threshold_lookup(thresholds::NamedTuple, key::Symbol)
    return haskey(thresholds, key) ? getproperty(thresholds, key) : nothing
end
function _threshold_lookup(thresholds::AbstractDict, key::Symbol)
    if haskey(thresholds, key)
        return thresholds[key]
    elseif haskey(thresholds, String(key))
        return thresholds[String(key)]
    else
        return nothing
    end
end
_threshold_lookup(::Any, ::Symbol) = :not_a_threshold_collection

function _as_threshold_number(x)
    (x isa Real && !(x isa Bool) && !ismissing(x)) || return nothing
    v = Float64(x)
    return isfinite(v) ? v : nothing
end

function _kernel_separability_thresholds(thresholds)
    bad = ArgumentError(
        "thresholds must provide near_orthogonal and high with finite numbers satisfying 0 < near_orthogonal < high < 1.")
    near_raw = _threshold_lookup(thresholds, :near_orthogonal)
    high_raw = _threshold_lookup(thresholds, :high)
    (near_raw === nothing || high_raw === nothing || near_raw === :not_a_threshold_collection ||
        high_raw === :not_a_threshold_collection) && throw(bad)
    near = _as_threshold_number(near_raw)
    high = _as_threshold_number(high_raw)
    (near === nothing || high === nothing || !(0 < near < high < 1)) && throw(bad)
    return (near_orthogonal = near, high = high)
end

function _kernel_overlap_class(similarity::Real, near::Real, high::Real)
    if similarity < near
        return "near_orthogonal"
    elseif similarity < high
        return "moderate"
    else
        return "high"
    end
end

function _kernel_overlap_recommendation(class::AbstractString)
    if class == "near_orthogonal"
        return "separable_candidate"
    elseif class == "moderate"
        return "sensitivity_required"
    else
        return "collapse_or_single_covariance"
    end
end

# `nothing` when the kernel carries no level names. A 2-tuple
# `(rownames, colnames)` when it does (either side may be `nothing`).
function _kernel_supplied_dimnames(K, name::AbstractString)
    if hasproperty(K, :dimnames)
        dns = getproperty(K, :dimnames)
        dns === nothing && return nothing
        if !(dns isa Union{Tuple,AbstractVector}) || length(dns) != 2
            throw(ArgumentError("Row names and column names of kernel $name must match."))
        end
        return (dns[1], dns[2])
    end
    has_rn = hasproperty(K, :rownames)
    has_cn = hasproperty(K, :colnames)
    (has_rn || has_cn) || return nothing
    rn = has_rn ? getproperty(K, :rownames) : nothing
    cn = has_cn ? getproperty(K, :colnames) : nothing
    (rn === nothing && cn === nothing) && return nothing
    return (rn, cn)
end

function _level_label(x, name::AbstractString)
    if x === missing || ismissing(x)
        throw(ArgumentError("Kernel $name has empty or missing level names."))
    end
    # A String is an AbstractArray of Char; level names are strings, not arrays.
    if x isa AbstractArray && !(x isa AbstractString)
        throw(ArgumentError("Kernel $name has empty or missing level names."))
    end
    s = x isa AbstractString ? x : string(x)
    isempty(s) && throw(ArgumentError("Kernel $name has empty or missing level names."))
    return String(s)
end

function _validate_level_vector(labels, name::AbstractString, n::Integer)
    labs = String[_level_label(x, name) for x in labels]
    length(labs) == n || throw(ArgumentError(
        "Kernel $name level names must have one entry per row; got $(length(labs)) names for a $(n)×$(n) kernel."))
    length(unique(labs)) == n || throw(ArgumentError("Kernel $name has duplicated level names."))
    return labs
end

function _validate_dimnames_pair(pair, name::AbstractString, n::Integer)
    rn, cn = pair
    (rn === nothing || cn === nothing) && throw(ArgumentError(
        "Row names and column names of kernel $name must match."))
    (rn isa Union{AbstractVector,Tuple} && cn isa Union{AbstractVector,Tuple}) || throw(ArgumentError(
        "Row names and column names of kernel $name must match."))
    rlabels = String[_level_label(x, name) for x in rn]
    clabels = String[_level_label(x, name) for x in cn]
    rlabels == clabels || throw(ArgumentError(
        "Row names and column names of kernel $name must match."))
    return _validate_level_vector(rlabels, name, n)
end

# `nothing` means "read names off each matrix". Otherwise a length-n collection
# of name vectors (a shared vector is repeated once per kernel).
function _expand_levels_keyword(levels, n_kernels::Integer)
    levels === nothing && return nothing
    if !(levels isa Union{AbstractVector,Tuple}) || isempty(levels)
        throw(ArgumentError(
            "levels must be one name vector for every kernel, or a single name vector shared by every kernel."))
    end
    per_kernel = all(x -> x isa Union{AbstractVector,Tuple} && !(x isa AbstractString), levels)
    if per_kernel
        length(levels) == n_kernels || throw(ArgumentError(
            "levels must be one name vector for every kernel, or a single name vector shared by every kernel."))
        return levels
    end
    return ntuple(_ -> levels, n_kernels)
end

function _align_kernel(K::AbstractMatrix, current::Vector{String}, reference::Vector{String},
                       name::AbstractString, ref_name::AbstractString)
    if sort(current) != sort(reference)
        throw(ArgumentError(
            "Kernel $name must have the same level set as kernel $ref_name."))
    end
    current == reference && return K
    idx = [findfirst(==(lab), current) for lab in reference]
    return K[idx, idx]
end

function _diagnose_fixed_kernels(kernels; names=nothing,
                                 thresholds=(near_orthogonal=0.25, high=0.70),
                                 levels=nothing)
    n = length(kernels)
    n < 2 && throw(ArgumentError("Provide at least two kernel matrices."))
    nms = _kernel_separability_names(n, names)
    thr = _kernel_separability_thresholds(thresholds)
    prepared = Matrix{Float64}[_as_square_kernel(kernels[i], nms[i]) for i in 1:n]
    n0 = size(prepared[1], 1)
    for i in 2:n
        size(prepared[i], 1) == n0 || throw(ArgumentError(
            "All kernels must have the same dimensions."))
    end

    kw_levels = _expand_levels_keyword(levels, n)
    level_names = Vector{Union{Nothing,Vector{String}}}(undef, n)
    for i in 1:n
        if kw_levels !== nothing
            level_names[i] = _validate_level_vector(kw_levels[i], nms[i], n0)
        else
            raw = _kernel_supplied_dimnames(kernels[i], nms[i])
            level_names[i] = raw === nothing ? nothing : _validate_dimnames_pair(raw, nms[i], n0)
        end
    end
    present = [level_names[i] !== nothing for i in 1:n]
    if any(present) && !all(present)
        throw(ArgumentError(
            "All kernels must either carry matching dimnames or all be unnamed."))
    end
    if all(present)
        reference = level_names[1]
        for i in 1:n
            prepared[i] = _align_kernel(prepared[i], level_names[i], reference, nms[i], nms[1])
        end
    end

    sim = Matrix{Float64}(I, n, n)
    PairT = NamedTuple{(:level_1, :level_2, :similarity, :overlap_class, :recommendation),
                       Tuple{String,String,Float64,String,String}}
    pairs = PairT[]
    for i in 1:(n - 1), j in (i + 1):n
        value = _kernel_pair_similarity(prepared[i], prepared[j])
        sim[i, j] = sim[j, i] = value
        class = _kernel_overlap_class(value, thr.near_orthogonal, thr.high)
        push!(pairs, (level_1 = nms[i], level_2 = nms[j], similarity = value,
                      overlap_class = class,
                      recommendation = _kernel_overlap_recommendation(class)))
    end
    return (similarity = sim, names = nms, kernel_names = nms, pairs = pairs,
            thresholds = thr, note = _KERNEL_SEPARABILITY_NOTE)
end

"""
    diagnose_kernel_separability(K1::AbstractMatrix, K2::AbstractMatrix, rest::AbstractMatrix...;
                                 names=nothing,
                                 thresholds=(near_orthogonal=0.25, high=0.70),
                                 levels=nothing) -> NamedTuple
    diagnose_kernel_separability(kernels::AbstractVector{<:AbstractMatrix};
                                 names=nothing,
                                 thresholds=(near_orthogonal=0.25, high=0.70),
                                 levels=nothing) -> NamedTuple
    diagnose_kernel_separability(kernels::NamedTuple;
                                 thresholds=(near_orthogonal=0.25, high=0.70),
                                 levels=nothing) -> NamedTuple

Pre-fit diagnostic for two or more fixed kernel matrices, matching
gllvmTMB's `diagnose_kernel_separability` (`R/kernel-helpers.R`). Each
kernel is checked to be a finite square numeric matrix and replaced by
`(K + K') / 2`. The similarity of a pair is the cosine of the
off-diagonal entries,

```math
\\frac{\\sum_{i \\neq j} K_{1,ij} K_{2,ij}}
      {\\sqrt{\\sum_{i \\neq j} K_{1,ij}^2 \\;\\sum_{i \\neq j} K_{2,ij}^2}},
```

or `1` when both off-diagonals are all below `1e-12` in absolute value,
or `0` when that denominator is not a positive finite number. Values
below `thresholds.near_orthogonal` are `"near_orthogonal"`
(`"separable_candidate"`); values below `thresholds.high` are
`"moderate"` (`"sensitivity_required"`); the rest are `"high"`
(`"collapse_or_single_covariance"`). The comparisons are strict (`<`),
so a similarity equal to a threshold takes the higher class.

`names` defaults to `"K1"`, `"K2"`, …. An empty name is filled with
`"K{index}"` (the kernel's position, as in R). Names must be unique.
A `NamedTuple` such as `(phylo = K1, spatial = K2)` takes its names from
the keys. `thresholds` is a `NamedTuple` or `AbstractDict` with finite
`near_orthogonal` and `high` satisfying `0 < near_orthogonal < high < 1`.

Level names are optional. Pass `levels` as one name vector per kernel,
or one shared name vector. A matrix may also carry them as a `dimnames`
property `(rownames, colnames)` or as matching `rownames` and `colnames`
properties. When any kernel is named, every kernel must be named, the
names must be unique and non-empty, row names must equal column names,
and every kernel must have the same set of names. Each kernel is then
reordered to the first kernel's level order. `levels`, when set, is the
source of those names.

A single matrix, or a collection of fewer than two kernels, raises
`ArgumentError`. This method does not read a fitted model; the `fit`
method above is unchanged.

Returns `(similarity, names, kernel_names, pairs, thresholds, note)`.
`similarity` is symmetric with `1` on the diagonal. `names` and
`kernel_names` are the tier labels. `pairs` has one named tuple per
`i < j`: `(level_1, level_2, similarity, overlap_class, recommendation)`.
`note` is the gllvmTMB claim-boundary sentence.
"""
function diagnose_kernel_separability(K1::AbstractMatrix, K2::AbstractMatrix, rest::AbstractMatrix...;
                                      names=nothing,
                                      thresholds=(near_orthogonal=0.25, high=0.70),
                                      levels=nothing)
    return _diagnose_fixed_kernels(AbstractMatrix[K1, K2, rest...];
                                   names=names, thresholds=thresholds, levels=levels)
end

function diagnose_kernel_separability(kernels::AbstractVector{<:AbstractMatrix};
                                      names=nothing,
                                      thresholds=(near_orthogonal=0.25, high=0.70),
                                      levels=nothing)
    return _diagnose_fixed_kernels(kernels; names=names, thresholds=thresholds, levels=levels)
end

function diagnose_kernel_separability(kernels::NamedTuple;
                                      thresholds=(near_orthogonal=0.25, high=0.70),
                                      levels=nothing)
    n = length(kernels)
    n < 2 && throw(ArgumentError("Provide at least two kernel matrices."))
    mats = Vector{AbstractMatrix}(undef, n)
    for (i, key) in enumerate(keys(kernels))
        K = kernels[i]
        if !(K isa AbstractMatrix)
            throw(ArgumentError("Kernel $(string(key)) must be a numeric square matrix."))
        end
        mats[i] = K
    end
    return _diagnose_fixed_kernels(mats; names=collect(string.(keys(kernels))),
                                   thresholds=thresholds, levels=levels)
end

# A lone matrix must not fall through to the fit method, which would report
# `separable = missing` for any non-GllvmFit.
function diagnose_kernel_separability(K::AbstractMatrix;
                                      names=nothing,
                                      thresholds=(near_orthogonal=0.25, high=0.70),
                                      levels=nothing)
    return _diagnose_fixed_kernels(AbstractMatrix[K];
                                   names=names, thresholds=thresholds, levels=levels)
end

# ---------------------------------------------------------------------
# compare_* — extract-sigma-table.R / extract-two-psi-cross-check.R /
# rotate-loadings.R (compare_loadings)
# ---------------------------------------------------------------------

# Generic σ_eps accessor across the fit types this file touches; returns
# 0.0 (no idiosyncratic-error tier) when the fit has none.
_sigma_eps_or_zero(fit) = (hasfield(typeof(fit), :pars) && haskey(fit.pars, :σ_eps)) ?
                          fit.pars.σ_eps :
                          (hasfield(typeof(fit), :σ_eps) ? fit.σ_eps : 0.0)

# For a GllvmFit, use the full-tier sigma_y_site (Λ_B, Λ_W, σ²_B, σ²_W,
# σ_eps — every non-phylo tier the fit carries), not just Λ (== Λ_B) and
# σ_eps: the naive ΛΛᵀ + diag(σ_eps²) silently drops the W-tier's
# contribution, which can report a spuriously inflated implied correlation
# on a genuinely well-separated multi-tier fit. Other fit types (single-Λ,
# single-σ_eps by construction) keep the exact ΛΛᵀ + diag(σ_eps²) formula.
_implied_Sigma_y(fit::GllvmFit) = sigma_y_site(fit)

# Whether the implied Σ_y has a residual tier on its diagonal. A fit type that carries only
# loadings (the non-Gaussian families: no `σ_eps`) has Σ_y = ΛΛᵀ of rank K < p. Its
# correlations are ±1 for every pair at K = 1, and at K ≥ 2 they pass any `corr_tol`
# whenever two loading rows are nearly parallel. That is the rank of the model, not an
# estimate at a boundary, so the correlation scan of `gllvmTMB_diagnose` does not apply.
_has_residual_tier(fit::GllvmFit) = true
_has_residual_tier(fit) = !all(iszero, _sigma_eps_or_zero(fit))
# A per-trait-variance Gaussian fit keeps its total residual variances in
# `φ² = ψ² + fixed_residual_sd²`; `ψ²` alone leaves out a fixed residual SD.
_has_residual_tier(fit::GaussianPerVarFit) = !all(iszero, fit.φ²)
_implied_Sigma_y(fit::GaussianPerVarFit) = fit.Λ * fit.Λ' + Diagonal(fit.φ²)
_implied_Sigma_y(fit) = begin
    Λ = _loadings(fit)
    σ = _sigma_eps_or_zero(fit)
    Λ * Λ' .+ σ^2 .* Matrix(I, size(Λ, 1), size(Λ, 1))
end

"""
    compare_fits_Sigma_table(fit1, fit2) -> NamedTuple

Port of R's `extract-sigma-table.R` comparison surface. Compares the
implied `Σ_y = ΛΛᵀ + diag(σ_eps²)` of two fits of the same number of
traits `p` (`ΛΛᵀ + diag(φ²)` for a `GaussianPerVarFit`). Rotation/sign of Λ are not identified, so this compares
`Σ_y` itself (a tcrossprod invariant), never signed loading entries.

Renamed from `compare_Sigma_table` because
R's `compare_Sigma_table(x, truth, ...)` compares a fit's implied Σ_y
against a supplied GROUND-TRUTH matrix, not two fits against each other —
a different signature and purpose from this two-fit bridge.

**Gap vs R**: R's `extract_sigma_table()` also reports per-entry
bootstrap or profile SEs for the comparison; GLLVModels.jl's derived-CI
machinery (`confint_derived.jl`) covers single-fit Σ_y CIs but not a
paired-fit comparison SE, so only the point-estimate comparison is
returned here.

Returns `(Sigma1, Sigma2, diff, frobenius_norm::Float64,
max_abs_diff::Float64)`.
"""
function compare_fits_Sigma_table(fit1, fit2)
    Σ1 = _implied_Sigma_y(fit1)
    Σ2 = _implied_Sigma_y(fit2)
    size(Σ1) == size(Σ2) || throw(ArgumentError(
        "compare_fits_Sigma_table requires fits with the same number of traits; got $(size(Σ1)) vs $(size(Σ2))"))
    d = Σ1 .- Σ2
    return (Sigma1 = Σ1, Sigma2 = Σ2, diff = d,
            frobenius_norm = LinearAlgebra.norm(d), max_abs_diff = maximum(abs.(d)))
end

"""
    compare_loadings(fit1, fit2) -> NamedTuple

Port of R's loading-comparison surface (`rotate-loadings.R`). Per the
repo-wide rule, this NEVER compares signed Λ entries (rotation and
sign are not identified). It compares:

  - `frobenius_norm_LLt` — `‖Λ1Λ1ᵀ − Λ2Λ2ᵀ‖_F`, the rotation/sign-free
    tcrossprod invariant.
  - `principal_angles` — proper principal angles (radians) between
    `range(Λ1)` and `range(Λ2)` (see [`_principal_angles`](@ref):
    orthonormalize each column space first, then the SVD of the
    orthonormal-basis product), `0` meaning identical column spaces;
    only defined when both fits share the same latent rank `K`, else
    `missing`.
"""
function compare_loadings(fit1, fit2)
    Λ1 = _loadings(fit1)
    Λ2 = _loadings(fit2)
    size(Λ1, 1) == size(Λ2, 1) || throw(ArgumentError(
        "compare_loadings requires fits with the same number of traits; got $(size(Λ1,1)) vs $(size(Λ2,1))"))
    LLt1 = Λ1 * Λ1'
    LLt2 = Λ2 * Λ2'
    fro = LinearAlgebra.norm(LLt1 .- LLt2)
    angles = missing
    if size(Λ1, 2) == size(Λ2, 2)
        angles = _principal_angles(Λ1, Λ2)
    end
    return (frobenius_norm_LLt = fro, principal_angles = angles)
end

"""
    compare_loadings(Lambda_a::AbstractMatrix, Lambda_b::AbstractMatrix) -> NamedTuple

Port of R's `compare_loadings(Lambda_a, Lambda_b)` (`rotate-loadings.R:428-449`,
gllvmTMB 0.7.1): orthogonal Procrustes alignment of `Lambda_a` onto
`Lambda_b` (two `n_traits × d` loading matrices, e.g. a fitted Λ and a
known or reference Λ). With `M = Lambda_bᵀ Lambda_a = U S Vᵀ`, the rotation
is `R = V Uᵀ` (an orthogonal matrix, so a reflection is allowed, as in R).

Returns, with R's names and in R's order:

  - `R`: the `d × d` orthogonal transform;
  - `Lambda_a_rot`: `Lambda_a * R`;
  - `frobenius`: `‖Lambda_a_rot − Lambda_b‖_F`, the disagreement after
    alignment;
  - `cor_per_factor`: the Pearson correlation of column `k` of
    `Lambda_a_rot` with column `k` of `Lambda_b`, for each factor.

This matrix method is R's surface. The two-fit method
`compare_loadings(fit1, fit2)` is a different, rotation-free
comparison (`ΛΛᵀ` distance and principal angles) of two fitted models.
"""
function compare_loadings(Lambda_a::AbstractMatrix, Lambda_b::AbstractMatrix)
    size(Lambda_a) == size(Lambda_b) || throw(ArgumentError(
        "Lambda_a and Lambda_b must have the same dimensions."))
    A = Matrix{Float64}(Lambda_a)
    B = Matrix{Float64}(Lambda_b)
    F = svd(B' * A)
    R = F.V * F.U'
    A_rot = A * R
    return (R = R, Lambda_a_rot = A_rot,
            frobenius = sqrt(sum(abs2, A_rot .- B)),
            cor_per_factor = [Statistics.cor(A_rot[:, k], B[:, k]) for k in 1:size(A, 2)])
end

"""
    compare_fits_dep_vs_two_psi(fit_dep, fit_alt, n::Integer) -> NamedTuple

Port of R's `extract-two-psi-cross-check.R` dependent-vs-alternative
model-comparison bridge. `fit_dep` is the fit under test; `fit_alt` is
a fitted alternative on the same data; `n` is the shared number of
sites (BIC's sample size — passed explicitly because
`StatsAPI.nobs(fit)` requires the response matrix, which this
comparison does not otherwise need).

Renamed from `compare_dep_vs_two_psi` because
R's `compare_dep_vs_two_psi(fit_two_psi, ...)` takes a SINGLE fitted
phylogenetic "two-ψ" model and internally refits an alternative "dep"
model itself — a phylo-specific identifiability cross-check for a named
reparameterisation GLLVModels.jl does not implement, unlike this generic
two-fit bridge.

**Gap vs R**: R's "two-ψ" alternative is a specific named
reparameterisation (two independent latent-variable blocks) that
GLLVModels.jl does not implement as a distinct family; this port is the
generic bridge — `Σ_y` comparison via [`compare_fits_Sigma_table`](@ref) plus
an information-criterion delta — applicable to any two fits of the
same `p`, not specifically the R "two-ψ" family.

Returns `(sigma_comparison::NamedTuple, loglik_dep::Float64,
loglik_alt::Float64, aic_delta::Float64, bic_delta::Float64)` where
the deltas are `alt − dep` (negative favours `fit_dep`).

A variational fit (`fit_*_gllvm_va`) is an `ArgumentError`: its `loglik` is the ELBO,
so the deltas would not compare likelihoods. [`compare_fits_Sigma_table`](@ref)
accepts it.
"""
function compare_fits_dep_vs_two_psi(fit_dep, fit_alt, n::Integer)
    _refuse_variational_comparison("compare_fits_dep_vs_two_psi / compare_fits_indep_vs_two_psi",
        fit_dep, fit_alt; hint = " To compare only the implied covariances, use `compare_fits_Sigma_table`.")
    sc = compare_fits_Sigma_table(fit_dep, fit_alt)
    ll_dep = _loglik(fit_dep)
    ll_alt = _loglik(fit_alt)
    k_dep = _nparams(fit_dep)
    k_alt = _nparams(fit_alt)
    aic_dep = 2 * k_dep - 2 * ll_dep
    aic_alt = 2 * k_alt - 2 * ll_alt
    bic_dep = k_dep * log(n) - 2 * ll_dep
    bic_alt = k_alt * log(n) - 2 * ll_alt
    return (sigma_comparison = sc, loglik_dep = ll_dep, loglik_alt = ll_alt,
            aic_delta = aic_alt - aic_dep, bic_delta = bic_alt - bic_dep)
end

"""
    compare_fits_indep_vs_two_psi(fit_indep, fit_alt, n::Integer) -> NamedTuple

Independent-vs-alternative counterpart of
[`compare_fits_dep_vs_two_psi`](@ref); same generic Σ_y + information-
criterion bridge and the same "two-ψ" naming gap documented there.
"""
compare_fits_indep_vs_two_psi(fit_indep, fit_alt, n::Integer) = compare_fits_dep_vs_two_psi(fit_indep, fit_alt, n)

# ---------------------------------------------------------------------
# predictive_check — predictive-diagnostics.R:78-229
# ---------------------------------------------------------------------

# Forward only the extras `simulate` actually uses. `mask` is applied to the
# per-trait statistics below; the family simulators do not take a mask.
function _predictive_simulate(fit, n; rng, N = nothing, X_lv = nothing, offset = nothing)
    extras = Pair{Symbol, Any}[]
    N !== nothing && push!(extras, :N => N)
    X_lv !== nothing && push!(extras, :X_lv => X_lv)
    offset !== nothing && push!(extras, :offset => offset)
    isempty(extras) && return simulate(fit, n; rng = rng)
    return simulate(fit, n; rng = rng, extras...)
end

# The statistic is taken on Float64 values. Simulated draws are Float64, so a statistic of a
# Float32 (or other non-Float64, non-integer) observed row computed in its own type differed
# from the simulated one in the last digits (mean 79.42 against 79.41999816894531): exact ties
# with the simulations broke and the p-value moved.
_predictive_f64(x) = x isa Union{Float64, Integer, Missing} ? x : Float64(x)
function _predictive_row_stat(f, row, maskrow)
    if maskrow === nothing
        return float(f(eltype(row) <: Union{Float64, Integer, Missing} ? row : map(_predictive_f64, row)))
    end
    kept = [_predictive_f64(row[j]) for j in eachindex(row) if maskrow[j]]
    isempty(kept) && return NaN
    return float(f(kept))
end

"""
    predictive_check(fit, y::AbstractMatrix; nsim=100, rng=Random.default_rng(),
                      stats=(mean=Statistics.mean, sd=Statistics.std),
                      N=nothing, mask=nothing, X_lv=nothing, offset=nothing) -> NamedTuple

Port of R's `predictive_check()` (`predictive-diagnostics.R:78-229`):
simulate-and-summarise posterior/parametric predictive check. Draws
`nsim` replicate response matrices from the fitted model via the
existing per-family `simulate` (`src/simulate_fit.jl`) and compares
each observed per-trait summary statistic in `stats` against its
simulated reference distribution with a two-sided Bayesian/parametric
p-value `2·min(mean(sim ≤ obs), mean(sim ≥ obs))`.

`N`, `X_lv`, and `offset` are forwarded to `simulate` when supplied.
When `N` is omitted, binomial simulation reuses the fit's stored trial
matrix (Bernoulli when that matrix is all ones or was not retained).
`mask` is applied to both the observed and
simulated row before each statistic; with no `mask`, the `missing` cells of `y`
are the unobserved cells. A non-finite observed statistic
returns `p_value = NaN` rather than `0`.

**Gap vs R**: works on any fit type with a `simulate(fit, n)` method
(the non-Gaussian families in `src/simulate_fit.jl`, plus the
loadings-only `GllvmFit` Gaussian simulator in
`src/families/aghq_gaussian_fit.jl`); other fit shapes throw
`ArgumentError` naming the gap. R's rootogram / rank-residual /
density-overlay *plots* (`predictive-diagnostics.R:933-1253`) are not
ported — this returns the underlying numeric summary only.

Returns `(stat::Vector{String}, trait::Vector{Int}, observed::Vector{Float64},
p_value::Vector{Float64}, sim_mean::Vector{Float64}, sim_sd::Vector{Float64})`.
"""
function predictive_check(fit, y::AbstractMatrix; nsim::Integer = 100,
                           rng::AbstractRNG = default_rng(),
                           stats::NamedTuple = (mean = Statistics.mean, sd = Statistics.std),
                           N = nothing, mask = nothing, X_lv = nothing, offset = nothing)
    nsim >= 2 || throw(ArgumentError("nsim must be >= 2; got $nsim"))
    hasmethod(simulate, Tuple{typeof(fit), Int}) || throw(ArgumentError(
        "predictive_check has no simulate(fit, n) method for $(typeof(fit)); " *
        "see the docstring gap note"))

    p, n = size(y)
    if mask !== nothing
        size(mask) == (p, n) || throw(DimensionMismatch("mask must be $(p)×$(n)"))
    end
    # `missing` cells of `y` are unobserved, as in the fitters. With no `mask` they used to
    # reach the statistic: `mean` of a row with a `missing` is `missing`, and the
    # `isfinite(obs)` test below stopped with a raw `TypeError`.
    mask = _resolve_obs_mask_cells(mask, y)
    draws = Array{Float64}(undef, nsim, p, length(stats))
    for s in 1:nsim
        ysim = _predictive_simulate(fit, n; rng = rng, N = N, X_lv = X_lv, offset = offset)
        for (k, f) in enumerate(stats)
            for t in 1:p
                mrow = mask === nothing ? nothing : view(mask, t, :)
                draws[s, t, k] = _predictive_row_stat(f, view(ysim, t, :), mrow)
            end
        end
    end

    stat_out = String[]
    trait_out = Int[]
    observed_out = Float64[]
    p_out = Float64[]
    sim_mean_out = Float64[]
    sim_sd_out = Float64[]
    stat_names = collect(keys(stats))
    for (k, nm) in enumerate(stat_names)
        f = stats[nm]
        for t in 1:p
            mrow = mask === nothing ? nothing : view(mask, t, :)
            obs = _predictive_row_stat(f, view(y, t, :), mrow)
            sim_col = view(draws, :, t, k)
            if !isfinite(obs)
                pv = NaN
            else
                lo_p = Statistics.mean(sim_col .<= obs)
                hi_p = Statistics.mean(sim_col .>= obs)
                pv = min(2 * min(lo_p, hi_p), 1.0)
            end
            push!(stat_out, String(nm))
            push!(trait_out, t)
            push!(observed_out, obs)
            push!(p_out, pv)
            push!(sim_mean_out, Statistics.mean(sim_col))
            push!(sim_sd_out, Statistics.std(sim_col))
        end
    end

    return (stat = stat_out, trait = trait_out, observed = observed_out,
            p_value = p_out, sim_mean = sim_mean_out, sim_sd = sim_sd_out)
end

# ---------------------------------------------------------------------
# confint_inspect — confint-inspect.R:128-388
# ---------------------------------------------------------------------

"""
    confint_inspect(fit::GllvmFit, y::AbstractMatrix; level=0.95, parm=nothing,
                     X=nothing, Σ_phy=nothing, disagree_frac=0.25, grid_extent=5,
                     max_expand=20, max_bisect=30, profile_iterations=200,
                     profile_g_tol=1e-4) -> NamedTuple
    confint_inspect(fit, y, parm; kwargs...)
    confint_inspect(fit, parm, y; kwargs...)

Port of R's `confint_inspect()` (`confint-inspect.R:128-388`): compares
Wald ([`confint`](@ref)) and profile-likelihood
([`profile_ci`](@ref)) intervals side by side and flags parameters
where the two disagree by more than `disagree_frac` of the Wald
half-width (R's `disagree_flag()`, `confint-inspect.R:297-`).

**Gap vs R**: R's version also supports bootstrap CIs
(`confint_bootstrap.jl` exists in this repo but is not wired into this
comparison to keep the check bounded) and renders a comparison plot
(`.confint_inspect_plot()`, `confint-inspect.R:388-490`); neither is
ported here.

`grid_extent`, `max_expand`, `max_bisect`, `profile_iterations` and `profile_g_tol` go to
[`profile_ci`](@ref). R's `ystep`, `ytol` and `parm_range` have no counterpart here and are
an `ArgumentError`.

Returns `(term::Vector{String}, wald_lower, wald_upper, profile_lower,
profile_upper, disagree::Vector{Bool})`.
"""
function confint_inspect(fit::GllvmFit, y::AbstractMatrix; level::Real = 0.95,
                          parm = nothing, X = nothing, Σ_phy = nothing,
                          disagree_frac::Real = 0.25,
                          grid_extent::Real = 5,
                          max_expand::Integer = 20,
                          max_bisect::Integer = 30,
                          profile_iterations::Integer = 200,
                          profile_g_tol::Real = 1e-4,
                          ystep = nothing,
                          ytol = nothing,
                          parm_range = nothing)
    ystep === nothing || throw(ArgumentError(
        "confint_inspect: R's tmbprofile() keyword ystep is not supported by Julia's " *
        "bracket-and-bisect profile_ci; use grid_extent, max_expand, max_bisect, or profile_g_tol instead"))
    ytol === nothing || throw(ArgumentError(
        "confint_inspect: R's tmbprofile() keyword ytol is not supported by Julia's " *
        "bracket-and-bisect profile_ci; use profile_g_tol, max_expand, or max_bisect instead"))
    parm_range === nothing || throw(ArgumentError(
        "confint_inspect: R's tmbprofile() keyword parm_range is not supported by Julia's " *
        "bracket-and-bisect profile_ci; use grid_extent and max_expand instead"))
    wald = confint(fit; level = level, parm = parm, y = y, X = X, Σ_phy = Σ_phy)
    terms, _ = _confint_all_term_names(fit)
    idx = [findfirst(==(t), terms) for t in wald.term]

    prof_lower = Vector{Float64}(undef, length(idx))
    prof_upper = Vector{Float64}(undef, length(idx))
    disagree = Vector{Bool}(undef, length(idx))
    for (k, i) in enumerate(idx)
        r = profile_ci(fit, i; level = level, y = y, X = X, Σ_phy = Σ_phy,
                       grid_extent = grid_extent, max_expand = max_expand,
                       max_bisect = max_bisect, profile_iterations = profile_iterations,
                       profile_g_tol = profile_g_tol)
        prof_lower[k] = r.lower
        prof_upper[k] = r.upper
        hw = wald.upper[k] - wald.estimate[k]
        if hw > 0 && isfinite(r.lower) && isfinite(r.upper)
            disagree[k] = abs(r.lower - wald.lower[k]) > disagree_frac * hw ||
                          abs(r.upper - wald.upper[k]) > disagree_frac * hw
        else
            disagree[k] = false
        end
    end

    return (term = wald.term, wald_lower = wald.lower, wald_upper = wald.upper,
            profile_lower = prof_lower, profile_upper = prof_upper, disagree = disagree)
end

function confint_inspect(fit::GllvmFit, y::AbstractMatrix,
                          parm::Union{AbstractString, Symbol, AbstractVector}; kwargs...)
    return confint_inspect(fit, y; parm = parm, kwargs...)
end

function confint_inspect(fit::GllvmFit,
                          parm::Union{AbstractString, Symbol, AbstractVector},
                          y::AbstractMatrix; kwargs...)
    return confint_inspect(fit, y; parm = parm, kwargs...)
end

# ---------------------------------------------------------------------
# Deprecated forwarding shims. Renamed per maintainer decision
# docs/dev-log/decisions/2026-09-01-maintainer-decisions-round2-3.md #5:
# each old name shadowed an R function with different semantics (see the
# "Gap vs R" / rename notes on the corresponding new-name docstring above);
# freeing the old name for a future true mirror of R's own surface.
# ---------------------------------------------------------------------

function diagnostic_table(args...; kwargs...)
    Base.depwarn(
        "diagnostic_table is deprecated: renamed to fit_diagnostic_table; the name " *
        "diagnostic_table is reserved for a future R-mirroring surface",
        :diagnostic_table)
    return fit_diagnostic_table(args...; kwargs...)
end

function compare_Sigma_table(args...; kwargs...)
    Base.depwarn(
        "compare_Sigma_table is deprecated: renamed to compare_fits_Sigma_table; the " *
        "name compare_Sigma_table is reserved for a future R-mirroring " *
        "surface", :compare_Sigma_table)
    return compare_fits_Sigma_table(args...; kwargs...)
end

function compare_dep_vs_two_psi(args...; kwargs...)
    Base.depwarn(
        "compare_dep_vs_two_psi is deprecated: renamed to compare_fits_dep_vs_two_psi; " *
        "the name compare_dep_vs_two_psi is reserved for a future " *
        "R-mirroring surface", :compare_dep_vs_two_psi)
    return compare_fits_dep_vs_two_psi(args...; kwargs...)
end

function compare_indep_vs_two_psi(args...; kwargs...)
    Base.depwarn(
        "compare_indep_vs_two_psi is deprecated: renamed to compare_fits_indep_vs_two_psi; " *
        "the name compare_indep_vs_two_psi is reserved for a future " *
        "R-mirroring surface", :compare_indep_vs_two_psi)
    return compare_fits_indep_vs_two_psi(args...; kwargs...)
end
