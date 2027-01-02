# Final missing-surface cluster (core070 §1) — small post-fit tables and
# helpers that did not have a natural home in postfit.jl / extractors.jl.
# Each function documents the R contract it mirrors (file:line in the frozen
# oracle readback) and any deliberate scope reduction.
#
# Item 1.1 — deviance (mirrors methods-gllvmTMB.R:2862-2864).

"""
    deviance(fit) -> Float64
    deviance(fit, Y) -> Float64

`-2 * loglikelihood(fit)`. Mirrors `gllvmTMB`'s `deviance.gllvmTMB_multi`
(`methods-gllvmTMB.R:2862-2864`), which is exactly `-2 * logLik(object)` — no
null/saturated-model comparison, delegating through the same maximised
marginal log-likelihood that a ridged fit reports (R's "unpenalised logLik at
penalised MAP" caveat is inherited unchanged here).

The `deviance(fit, Y)` form checks that `Y` matches the training response shape
(species and site counts) and then returns `deviance(fit)`; a mismatch is an
`ArgumentError`. Only the shape is checked, not the values. A fit from
[`fit_gaussian_gllvm`](@ref) records its site count, and so does a fit made with an
`offset`, `weights` or AGHQ; for a fit that does not record a count, that count cannot
be checked and a warning says so. A fit made from a response vector also takes the
vector.

This calculation does not use [`nobs`](@ref). When comparing [`bic`](@ref)
across R and Julia, check the observation-count convention: site counts and
counts of likelihood-contributing cells can differ.
"""
StatsAPI.deviance(fit::AnyGllvmFit) = -2 * StatsAPI.loglikelihood(fit)
function StatsAPI.deviance(fit::AnyGllvmFit, Y::AbstractMatrix)
    _check_training_response(fit, Y, "deviance")
    return StatsAPI.deviance(fit)
end
StatsAPI.deviance(fit::Union{PhyloGaussianFit, BranchREFit, SPDEGaussianFit, MultinomialFit},
                  y::AbstractVector) = StatsAPI.deviance(fit, reshape(y, :, 1))

# ---------------------------------------------------------------------------
# Item 1.2 — profile_cross_rho_ci (mirrors kernel-helpers.R:294-359; the
# post-verification correction narrows the citation range — :361-372 are
# unrelated cross-kernel helpers).
# ---------------------------------------------------------------------------

# Linear-interpolation crossing of the line through (x1,y1)-(x2,y2) at y=threshold.
# Equal ordinates have no crossing to interpolate: return x1, as R's `interp()` does.
function _cross_rho_interp(x1::Real, y1::Real, x2::Real, y2::Real, threshold::Real)
    y2 == y1 && return x1
    return x1 + (threshold - y1) * (x2 - x1) / (y2 - y1)
end

# Walk the (sorted-by-rho) grid away from `best_i` in direction `dir` (:down
# decreasing index / :up increasing index) looking for the first PAIR of
# neighbours that brackets `threshold` (inner point at or below it, outer point
# at or above it), as R does (`kernel-helpers.R`). Requiring only the outer point
# to be above the threshold extrapolated when the best point itself was above it,
# which gave a bound on the wrong side of the estimate. Returns (bound, bounded::Bool).
function _cross_rho_bracket(r::AbstractVector, dd::AbstractVector, best_i::Integer,
                            threshold::Real, dir::Symbol)
    n = length(r)
    if dir === :down
        j = best_i - 1
        while j >= 1
            if dd[j] >= threshold && dd[j + 1] <= threshold
                return _cross_rho_interp(r[j], dd[j], r[j + 1], dd[j + 1], threshold), true
            end
            j -= 1
        end
        return r[1], false
    else
        j = best_i + 1
        while j <= n
            if dd[j] >= threshold && dd[j - 1] <= threshold
                return _cross_rho_interp(r[j - 1], dd[j - 1], r[j], dd[j], threshold), true
            end
            j += 1
        end
        return r[n], false
    end
end

"""
    profile_cross_rho_ci(rho, delta_deviance; level = 0.95) -> NamedTuple

Confidence interval for the cross-lineage coevolution kernel parameter `rho`
by inverting a `delta_deviance` profile TABLE (as produced by
[`profile_cross_rho`](@ref)) — pure post-processing, no refitting. Mirrors
`gllvmTMB::profile_cross_rho_ci` (`kernel-helpers.R:294-359`).

`rho` and `delta_deviance` are equal-length vectors; non-finite pairs are
dropped, and at least 2 finite points must remain. `level ∈ (0, 1)`. The
threshold is `quantile(Chisq(1), level)` (the standard 1-df LRT cutoff). The
best (`estimate`) point is the grid value with the smallest `delta_deviance`.
Bounds are found by walking outward from the best point and LINEARLY
INTERPOLATING between the two grid points that bracket the threshold
crossing (not a quadratic/bisection refit — this is grid interpolation on an
already-computed table). A side that never crosses the threshold within the
grid returns that side's grid edge with the corresponding `*_bounded = false`
flag. Bounds are clamped to `[-1, 1]` (rho's admissible range).

Returns `(estimate, lower, upper, level, lower_bounded, upper_bounded,
threshold)`.
"""
function profile_cross_rho_ci(rho::AbstractVector{<:Real}, delta_deviance::AbstractVector{<:Real};
                              level::Real = 0.95)
    length(rho) == length(delta_deviance) ||
        throw(ArgumentError("rho and delta_deviance must have equal length."))
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))

    keep = findall(i -> isfinite(rho[i]) && isfinite(delta_deviance[i]), eachindex(rho))
    length(keep) >= 2 ||
        throw(ArgumentError("profile_cross_rho_ci needs >= 2 finite (rho, delta_deviance) points; got $(length(keep))."))

    perm = sortperm(rho[keep])
    r = Float64.(rho[keep][perm])
    dd = Float64.(delta_deviance[keep][perm])

    threshold = quantile(Chisq(1), level)
    best_i = argmin(dd)
    estimate = r[best_i]

    lower, lower_bounded = _cross_rho_bracket(r, dd, best_i, threshold, :down)
    upper, upper_bounded = _cross_rho_bracket(r, dd, best_i, threshold, :up)
    lower = clamp(lower, -1.0, 1.0)
    upper = clamp(upper, -1.0, 1.0)

    return (estimate = estimate, lower = lower, upper = upper, level = level,
            lower_bounded = lower_bounded, upper_bounded = upper_bounded,
            threshold = threshold)
end

# ---------------------------------------------------------------------------
# Item 1.3 — predict_cross_covariance, positional form (mirrors
# extract-sigma.R:1837-1957; kernel from `.kernel_level_matrix`, :1961-2005).
# ---------------------------------------------------------------------------

"""
    predict_cross_covariance(fit, K; row_levels, col_levels, row_traits, col_traits)
        -> NamedTuple of vectors

Cross-lineage predicted covariance table `covariance = kernel_value * gamma_shape`
for every combination of `(row_level, col_level, row_trait, col_trait)`, one row
per combination (nested loop order: `row_levels` outer, `col_levels`, `row_traits`,
`col_traits` inner). Mirrors `gllvmTMB::predict_cross_covariance`
(`extract-sigma.R:1837-1957`), point estimates only.

`K` is the `n × n` cross-lineage kernel (e.g. from [`make_cross_kernel`](@ref));
`row_levels`/`col_levels` are 1-based integer indices into `K`. `gamma_shape`
is `Γ = (Λ_phy Λ_phyᵀ)[row_traits, col_traits]` via [`extract_Gamma`](@ref)
(already on R's "shape" scale) — `row_traits`/`col_traits` are 1-based integer
indices into the stacked two-lineage entity set that `fit` was fitted on.

Returns a `NamedTuple` of equal-length vectors with fields
`row_level, col_level, row_trait, col_trait, kernel_value, gamma_shape,
covariance`, corresponding to the rows of R's table. R's `rho` and
`kernel_includes_rho` metadata columns are not returned: `K` is an unnamed
matrix with no stored `rho`.

Throws `ArgumentError` if any level index falls outside `axes(K)` (mirroring
R's abort at `extract-sigma.R:1885-1908`).
"""
function predict_cross_covariance(fit::GllvmFit, K::AbstractMatrix;
                                  row_levels::AbstractVector{<:Integer},
                                  col_levels::AbstractVector{<:Integer},
                                  row_traits::AbstractVector{<:Integer},
                                  col_traits::AbstractVector{<:Integer})
    nK1, nK2 = size(K)
    all(l -> 1 <= l <= nK1, row_levels) ||
        throw(ArgumentError("row_levels must index 1:$nK1 (rows of K)."))
    all(l -> 1 <= l <= nK2, col_levels) ||
        throw(ArgumentError("col_levels must index 1:$nK2 (columns of K)."))

    Γ = extract_Gamma(fit; row_traits = row_traits, col_traits = col_traits)

    n = length(row_levels) * length(col_levels) * length(row_traits) * length(col_traits)
    row_level = Vector{Int}(undef, n)
    col_level = Vector{Int}(undef, n)
    row_trait = Vector{Int}(undef, n)
    col_trait = Vector{Int}(undef, n)
    kernel_value = Vector{Float64}(undef, n)
    gamma_shape = Vector{Float64}(undef, n)
    covariance = Vector{Float64}(undef, n)

    idx = 0
    for rl in row_levels, cl in col_levels, (ti, rt) in enumerate(row_traits), (tj, ct) in enumerate(col_traits)
        idx += 1
        kv = Float64(K[rl, cl])
        gs = Γ[ti, tj]
        row_level[idx] = rl
        col_level[idx] = cl
        row_trait[idx] = rt
        col_trait[idx] = ct
        kernel_value[idx] = kv
        gamma_shape[idx] = gs
        covariance[idx] = kv * gs
    end

    return (row_level = row_level, col_level = col_level,
            row_trait = row_trait, col_trait = col_trait,
            kernel_value = kernel_value, gamma_shape = gamma_shape,
            covariance = covariance)
end

# ---------------------------------------------------------------------------
# Item 1.4 — predict_missing, explicit-args form (mirrors
# methods-gllvmTMB.R:3948-4085; predict(object, type) restricted to masked
# rows).
# ---------------------------------------------------------------------------

"""
    predict_missing(fit, Y; mask = nothing, type = :link) -> NamedTuple

Predicted values at the MASKED (unobserved) cells only. Mirrors
`gllvmTMB::predict.gllvmTMB_multi` restricted to `which(is_y_observed == 0)`
(`methods-gllvmTMB.R:3948-4085`).

`mask` is a `p × n` `Bool` matrix (`true` = observed, `false` = masked —
`GLLVModels.jl`'s existing mask convention, `src/families/laplace.jl:96-133`);
`mask = nothing` (default) takes the unobserved cells from the `missing` entries
of `Y`; a complete `Y` then gives a zero-row result (R's complete-data
behaviour). `type` is forwarded to `predict`
(`:link` or `:response`; `src/postfit.jl:174-242`). `fit` (and hence
`predict`) must support the `mask` keyword for the masked call to succeed —
currently the AGHQ Gaussian route and the dense-Laplace non-Gaussian
families (e.g. Binomial). GLLVModels.jl's `GllvmFit`/`Y` do not store their own
mask, so the caller must supply it here. The single-argument form
`predict_missing(fit)` is not supported.

Returns `(row, col, est)`: `row`/`col` are the 1-based `(trait, site)`
indices of each masked cell (findall order — column-major, i.e. `row` varies
fastest, matching Julia's native `p × n` layout rather than R's long-format
`original_row`/`model_row` columns), and `est` is `predict(fit, Y; type,
mask)` at that cell.

Deviation from R: the `ordinal_probit` `type = "response"` expected-category
replacement (`methods-gllvmTMB.R:4076-4083`) and the experimental `se=`
routes are not currently available.

A `fit_gaussian_mi_fiml` result is not a response fit. The conditional law of
its modelled missing predictor is the `predict_missing(fit, x; y)` method.
"""
function predict_missing(fit, Y::AbstractMatrix;
                         mask::Union{Nothing, AbstractMatrix{Bool}} = nothing,
                         type::Symbol = :link)
    if fit isa NamedTuple
        throw(ArgumentError(
            "predict_missing(fit, Y) predicts masked response cells and needs a fit " *
            "with a predict method. For a fit_gaussian_mi_fiml result, call " *
            "predict_missing(fit, x; y = Y) with the site-level predictor x."))
    end
    p, n = size(Y)
    mask === nothing || size(mask) == (p, n) ||
        throw(ArgumentError("mask must be p×n = $(p)×$(n); got $(size(mask))."))
    # The unobserved cells are those the mask marks `false` and, as in the fitters and in
    # `predict`, the `missing` cells of `Y`. With no `mask` keyword the `missing` cells used to
    # be ignored here, so a fit made from a `Y` with `missing` returned zero rows.
    m = _resolve_obs_mask_cells(mask, Y)

    est_full = predict(fit, Y; type = type, mask = m)

    idx = m === nothing ? CartesianIndex{2}[] : findall(!, m)
    row = [I[1] for I in idx]
    col = [I[2] for I in idx]
    est = [est_full[I] for I in idx]
    return (row = row, col = col, est = est)
end

# Plug-in conditional Gaussian law of a site-level missing predictor.
# (y_s, x_s) is jointly normal under fit_gaussian_mi_fiml, so
#   E[x_s | y_s] = m_s + b_x σ_x² 1ᵀ Σ_oo⁻¹ (y_o − a_o − b_x m_s)
#   Var(x_s | y_s) = σ_x² − (b_x σ_x²)² 1ᵀ Σ_oo⁻¹ 1
# with m_s = μ_x + Z_s·γ, Σ_oo = Λ_o Λ_oᵀ + σ_eps² I + b_x² σ_x² 11ᵀ, and o the
# traits observed at the site. An observed x is the data (point mass). A site
# with no observed response keeps the covariate-model marginal N(m_s, σ_x²).
_mi_entry_missing(v) = ismissing(v) || (v isa Real && isnan(v))

function _site_gaussian_mi(fit)
    fit isa NamedTuple || return false
    for name in (:eblup_x, :a, :b_x, :μ_x, :γ, :σ_x, :σ_eps, :Λ)
        hasproperty(fit, name) || return false
    end
    return fit.a isa AbstractVector && fit.γ isa AbstractVector &&
           fit.eblup_x isa AbstractVector && fit.Λ isa AbstractMatrix
end

function _gaussian_mi_conditional(fit, y::AbstractMatrix, x::AbstractVector,
                                  Z::Union{Nothing, AbstractMatrix}, level::Real)
    _site_gaussian_mi(fit) || throw(ArgumentError(
        "predict_missing(fit, x; y) is the plug-in conditional Gaussian law of a " *
        "site-level missing predictor from fit_gaussian_mi_fiml (fields eblup_x, a, " *
        "b_x, μ_x, γ, σ_x, σ_eps, Λ). Got $(typeof(fit))."))
    (isfinite(level) && 0 < level < 1) || throw(ArgumentError(
        "level must be a finite probability strictly between 0 and 1; got $level."))
    p, n = size(y)
    length(x) == n || throw(ArgumentError(
        "length(x) = $(length(x)) must equal the number of sites n = $n."))
    length(fit.eblup_x) == n || throw(ArgumentError(
        "length(fit.eblup_x) = $(length(fit.eblup_x)) must equal n = $n. " *
        "Pass y and x on the sites the fit retained."))
    length(fit.a) == p || throw(ArgumentError(
        "length(fit.a) = $(length(fit.a)) must equal the number of traits p = $p."))
    size(fit.Λ, 1) == p || throw(ArgumentError(
        "fit.Λ must have p = $p rows; got $(size(fit.Λ))."))
    q = length(fit.γ)
    if q == 0
        Z === nothing || throw(ArgumentError(
            "this fit has an intercept-only covariate model (γ is empty); pass Z = nothing."))
    else
        Z === nothing && throw(ArgumentError(
            "this fit has $q covariate coefficient(s) in γ; pass Z with $q column(s) " *
            "and no intercept column."))
        size(Z, 1) == n || throw(ArgumentError(
            "Z must have n = $n rows; got $(size(Z, 1))."))
        size(Z, 2) == q || throw(ArgumentError(
            "Z has $(size(Z, 2)) columns; γ has length $q."))
        bad = findfirst(!isfinite, Z)
        bad === nothing || throw(ArgumentError("Z[$bad] = $(Z[bad]) is not finite."))
    end
    params_ok = all(isfinite, fit.a) && isfinite(fit.b_x) && isfinite(fit.μ_x) &&
                all(isfinite, fit.γ) && isfinite(fit.σ_x) && fit.σ_x >= 0 &&
                isfinite(fit.σ_eps) && fit.σ_eps >= 0 && all(isfinite, fit.Λ)
    params_ok || throw(ArgumentError(
        "fit parameters must be finite, with σ_x ≥ 0 and σ_eps ≥ 0."))

    b = Float64(fit.b_x)
    σx2 = Float64(fit.σ_x)^2
    σe2 = Float64(fit.σ_eps)^2
    Λ = Matrix{Float64}(fit.Λ)
    a = Vector{Float64}(fit.a)
    μ = Float64(fit.μ_x)
    γ = Vector{Float64}(fit.γ)

    estimate = Vector{Float64}(undef, n)
    variance = Vector{Float64}(undef, n)
    observed = Vector{Bool}(undef, n)
    for s in 1:n
        m = q == 0 ? μ : μ + dot(view(Z, s, :), γ)
        xi = x[s]
        if !_mi_entry_missing(xi)
            isfinite(xi) || throw(ArgumentError(
                "x[$s] = $xi is not finite; mark a missing predictor value as `missing` or NaN."))
            observed[s] = true
            estimate[s] = Float64(xi)
            variance[s] = 0.0
            continue
        end
        observed[s] = false
        o = Int[]
        for t in 1:p
            yt = y[t, s]
            if !_mi_entry_missing(yt)
                isfinite(yt) || throw(ArgumentError(
                    "y[$t, $s] = $yt is not finite; mark a missing response as `missing` or NaN."))
                push!(o, t)
            end
        end
        if isempty(o)
            estimate[s] = m
            variance[s] = σx2
            continue
        end
        no = length(o)
        Λo = Λ[o, :]
        # Σ_oo = Λ_o Λ_oᵀ + σ_eps² I + b_x² σ_x² 11ᵀ
        S = Λo * Λo' + σe2 * I(no) + (b^2 * σx2) * ones(no, no)
        r = Vector{Float64}(undef, no)
        @inbounds for (k, t) in pairs(o)
            r[k] = Float64(y[t, s]) - (a[t] + b * m)
        end
        SymS = Symmetric(S)
        # σ_eps = 0 is a valid answer of a fit with as many factors as traits. A Λ of lower rank
        # can make Σ_oo singular there, which the solve below can miss through rounding. Each squared
        # pivot is compared with its own variance, so the units of a trait do not matter.
        if σe2 == 0
            C = cholesky(SymS; check = false)
            (issuccess(C) && all(k -> abs2(C.U[k, k]) > 10 * no * eps() * S[k, k], 1:no)) ||
                throw(ArgumentError(
                    "conditional covariance of y at site $s is not positive definite."))
        end
        w = try
            SymS \ r
        catch e
            (e isa SingularException || e isa PosDefException) || rethrow()
            throw(ArgumentError(
                "conditional covariance of y at site $s is not positive definite."))
        end
        vones = try
            SymS \ ones(no)
        catch e
            (e isa SingularException || e isa PosDefException) || rethrow()
            throw(ArgumentError(
                "conditional covariance of y at site $s is not positive definite."))
        end
        estimate[s] = m + (b * σx2) * sum(w)
        v = σx2 - (b * σx2)^2 * sum(vones)
        v < -1e-8 * max(σx2, 1.0) && throw(ArgumentError(
            "conditional variance of x at site $s is $v; the site covariance of y is not positive definite."))
        variance[s] = max(v, 0.0)
    end
    # The fit stores no data. Another x, or another y or Z at a site with a missing
    # x, gives other conditional means, so the supplied ones must give back the
    # fit's own (fit.eblup_x). The tolerance is in units of σ_x, so it does not
    # depend on the units of x.
    for s in 1:n
        e = Float64(fit.eblup_x[s])
        abs(estimate[s] - e) <= 1e-6 * sqrt(σx2) + 1e-12 * abs(e) || throw(ArgumentError(
            "x, y and Z do not reproduce this fit: they give $(estimate[s]) at site $s " *
            "and the fit stores eblup_x[$s] = $e. Pass the x, y and Z the fit was run " *
            "on (the retained sites, in the same order)."))
    end
    return estimate, variance, observed
end

# E[x_s | y_s; θ] as a function of fit_gaussian_mi_fiml's parameter vector
# θ = [a, b_x, μ_x, γ, log σ_x, log σ_eps, vec(Λ)], for the derivative below.
# `ys` are the site's observed responses, `o` their trait indices, `zs` its Z row.
function _mi_conditional_mean(θ::AbstractVector, ys::AbstractVector, o::Vector{Int},
                              zs, p::Int, q::Int, K::Int)
    b = θ[p + 1]
    m = q == 0 ? θ[p + 2] : θ[p + 2] + dot(zs, view(θ, (p + 3):(p + 2 + q)))
    isempty(o) && return m
    base = p + 2 + q
    σx2 = exp(2 * θ[base + 1])
    σe2 = exp(2 * θ[base + 2])
    Λo = reshape(view(θ, (base + 3):(base + 2 + p * K)), p, K)[o, :]
    S = Λo * Λo' + σe2 * I + (b^2 * σx2) * ones(length(o), length(o))
    return m + b * σx2 * sum(S \ (ys .- view(θ, o) .- b * m))
end

# Parameter part of the standard error of an imputed predictor value: g_sᵀ V g_s
# at each site with a missing x (0 where x is observed), with
# g_s = ∂E[x_s | y_s; θ]/∂θ at θ̂ and V the inverse observed information of the
# FIML log-likelihood. gllvmTMB reads the total, Var(x_s | y_s; θ̂) + g_sᵀ V g_s,
# from sdreport's diag.cov.random; the derivation is in
# docs/dev-log/after-task/2026-12-22-imputed-se-parameter-part.md.
# For K ≥ 2 the likelihood and E[x_s | y_s; θ] depend on Λ only through Λ Λᵀ, so
# the information is zero along the K(K−1)/2 rotation directions of Λ and the
# quadratic form is taken on their orthogonal complement. All entries at missing
# sites are NaN when the information there is not positive definite.
# A residual SD of exactly 0 (D-388, item 24) has no log, and the data then settle
# Ω = Λ Λᵀ + σ_eps² I only. With Ω positive definite the information is taken at an
# equal point, with σ_eps > 0 small enough that Ω − σ_eps² I is still positive
# definite and Λ its p × p factor, and that σ_eps is held: Λ then carries all of Ω.
# With a singular Ω the entries are NaN.
function _gaussian_mi_parameter_variance(fit, y::AbstractMatrix, x::AbstractVector,
                                         Z::Union{Nothing, AbstractMatrix})
    p, n = size(y)
    q = length(fit.γ)
    K = size(fit.Λ, 2)
    yobs = [!_mi_entry_missing(v) for v in y]
    y0 = [yobs[t, s] ? Float64(y[t, s]) : 0.0 for t in 1:p, s in 1:n]
    oidx = [findall(view(yobs, :, s)) for s in 1:n]
    isobs = [!_mi_entry_missing(xi) for xi in x]
    xobs = [isobs[s] ? Float64(x[s]) : 0.0 for s in 1:n]
    Zf = q == 0 ? nothing : Matrix{Float64}(Z)
    Λ = Matrix{Float64}(fit.Λ)
    σ_eps = Float64(fit.σ_eps)
    hold_sd = σ_eps == 0
    if hold_sd
        # Through the correlation matrix R of Ω, so that the units of a trait do not matter.
        Ω = Λ * Λ'
        sd = sqrt.(diag(Ω))
        R = Symmetric(Ω ./ (sd * sd'))
        λmin = all(>(0), sd) ? eigmin(R) : 0.0
        λmin > 10 * p * eps() || return [isobs[s] ? 0.0 : NaN for s in 1:n]
        σ_eps = sqrt(λmin / 2) * minimum(sd)
        Λ = sd .* Matrix(cholesky(Symmetric(R - Diagonal((σ_eps ./ sd) .^ 2))).L)
        K = p
    end
    θ = vcat(Vector{Float64}(fit.a), Float64(fit.b_x), Float64(fit.μ_x),
             Vector{Float64}(fit.γ), log(Float64(fit.σ_x)), log(σ_eps), vec(Λ))
    nll(t) = _mi_fiml_nll(t, y0, xobs, isobs, Zf, p, n, K, q, oidx)

    # The information is that of the supplied data, so they must be the fitted
    # data at every site: the log-likelihood at θ̂ has to be the fit's.
    hasproperty(fit, :logLik) || throw(ArgumentError(
        "the standard error of an imputed value needs the fit's logLik field."))
    ll = -nll(θ)
    (isfinite(ll) && abs(ll - fit.logLik) <= 1e-6 * max(1.0, abs(fit.logLik))) ||
        throw(ArgumentError(
            "x, y and Z do not reproduce this fit: they give log-likelihood $ll at the " *
            "fitted parameters and the fit stores logLik = $(fit.logLik). Pass the x, y " *
            "and Z the fit was run on (the retained sites, in the same order)."))

    d = length(θ)
    T = Matrix{Float64}(I, d, d)
    nrot = (K * (K - 1)) ÷ 2
    if nrot > 0 || hold_sd
        # d/dt of Λ exp(tG) at t = 0 for each elementary skew G: Λ[:, k] into
        # column j and −Λ[:, j] into column k.
        base = p + 4 + q          # the position of log σ_eps; Λ follows it
        N = zeros(d, nrot + hold_sd)
        c = 0
        for j in 1:(K - 1), k in (j + 1):K
            c += 1
            N[(base + (j - 1) * p + 1):(base + j * p), c] .= view(Λ, :, k)
            N[(base + (k - 1) * p + 1):(base + k * p), c] .= .-view(Λ, :, j)
        end
        hold_sd && (N[base, end] = 1.0)
        T = nullspace(Matrix(N'))
    end
    H = ForwardDiff.hessian(nll, θ)
    F = all(isfinite, H) ? cholesky(Symmetric(T' * H * T); check = false) : nothing
    usable = F !== nothing && issuccess(F)

    out = zeros(n)
    for s in 1:n
        isobs[s] && continue
        if !usable
            out[s] = NaN
            continue
        end
        o = oidx[s]
        zs = q == 0 ? nothing : Zf[s, :]
        ys = y0[o, s]
        g = ForwardDiff.gradient(t -> _mi_conditional_mean(t, ys, o, zs, p, q, K), θ)
        w = T' * g
        out[s] = dot(w, F \ w)
    end
    return out
end

"""
    predict_missing(fit, x::AbstractVector; y, Z=nothing, level=0.95) -> NamedTuple

Plug-in conditional law of a site-level missing predictor from a
[`fit_gaussian_mi_fiml`](@ref) result.

`x` and `y` (`p × n`) are the predictor and response on the sites the fit
retained (`length(fit.eblup_x)`). `Z` is the same auxiliary covariate matrix
passed to the fit (`nothing` when `γ` is empty), with no intercept column.

At a site where `x` is observed, `estimate` is that value and `se` is 0 (the
predictor is data, not a latent draw). Where `x` is `missing` or `NaN`,
`estimate` is `E[x_s | y_s, θ̂]` and `se` is the square root of
`Var(x_s | y_s, θ̂)` under the fitted Gaussian joint of `(y_s, x_s)`. A site
with no observed response uses the covariate-model marginal `N(μ_x + Z_s·γ, σ_x²)`.
`lower` and `upper` are the equal-tailed normal interval of that conditional
law at `level` (a plug-in posterior interval, not a joint `sdreport` standard
error and not `gllvmTMB`'s experimental `predict_missing(se=)` routes). `se`
leaves out the uncertainty in `θ̂`; [`imputed`](@ref) with `y` adds it.

The fit stores no data, so `x`, `y` and `Z` must be the ones it was run on, at
the retained sites (`fit.kept_sites`). An `ArgumentError` is raised when they do
not give back `fit.eblup_x`. A changed `y` or `Z` at a site where `x` is observed
is not detected here, because it changes none of the returned values.

A residual SD `σ_eps` of exactly 0 is accepted when the covariance of the observed
responses of each site is still positive definite, as it can be with as many factors
as traits (`K = p`). With `K = p` the data settle only the sum
`Λ Λᵀ + σ_eps² I`, not how it splits between the loadings and `σ_eps`; the law of
`x` uses that sum, so it does not depend on the split.

Returns `(index, estimate, se, lower, upper, variance, observed)` with one
entry per site, in input order. `observed` is `true` where `x` was recorded.
"""
function predict_missing(fitmi::NamedTuple, x::AbstractVector;
                         y::Union{Nothing, AbstractMatrix} = nothing,
                         Z::Union{Nothing, AbstractMatrix} = nothing,
                         level::Real = 0.95)
    y === nothing && throw(ArgumentError(
        "predict_missing(fit, x) for a modelled missing predictor needs y, the " *
        "p × n response matrix from the fit."))
    estimate, variance, observed = _gaussian_mi_conditional(fitmi, y, x, Z, level)
    z = quantile(Normal(), 0.5 + level / 2)
    se = sqrt.(variance)
    return (index = collect(1:length(x)), estimate = estimate, se = se,
            lower = estimate .- z .* se, upper = estimate .+ z .* se,
            variance = variance, observed = observed)
end

function predict_missing(fit, x::AbstractVector;
                         y::Union{Nothing, AbstractMatrix} = nothing,
                         Z::Union{Nothing, AbstractMatrix} = nothing,
                         level::Real = 0.95)
    throw(ArgumentError(
        "predict_missing(fit, x::AbstractVector) predicts a modelled missing predictor " *
        "and requires a fit_gaussian_mi_fiml result. For masked response cells, call " *
        "predict_missing(fit, Y; mask). Got $(typeof(fit))."))
end

# ---------------------------------------------------------------------------
# Item 1.5 — simulate_unit_trait (mirrors simulate-unit-trait.R:78-164).
#
# Ownership note: the spec's landing spot is `src/simulate.jl` (the
# designated placeholder for Julia-side simulators); this slice is confined
# to `src/postfit_tables.jl` by lane ownership (see
# docs/dev-log/core070/final-surface-slice-notes.md), so it lands here
# instead — a location deviation, not a scope reduction.
# ---------------------------------------------------------------------------

"""
    simulate_unit_trait([rng]; n_units=50, n_obs_per_unit=3, n_traits=5,
                        K_B=1, K_W=1, alpha=zeros(n_traits),
                        Lambda_B=nothing, Lambda_W=nothing,
                        psi_B=fill(0.5, n_traits), psi_W=fill(0.5, n_traits),
                        sigma2_eps=0.5, r_compat=false)
        -> (Y, individual, truth)      # r_compat = false
        -> (data, truth)               # r_compat = true

Balanced two-level Gaussian DGP, mirroring `gllvmTMB::simulate_unit_trait`
(`simulate-unit-trait.R:78-164`):
`y_uot = α_t + b_ut(Λ_B z + ψ_B) + w_uot(Λ_W z + ψ_W) + N(0, σ²_eps)`, i.e.
`b_u ~ N(0, Σ_B)` (one draw per unit `u`, shared across that unit's
`n_obs_per_unit` observations) and `w_uo ~ N(0, Σ_W)` (one draw per
observation), with `Σ_B = Λ_B Λ_Bᵀ + diag(ψ_B)` and
`Σ_W = Λ_W Λ_Wᵀ + diag(ψ_W .+ σ²_eps)` — this is exactly what
[`fit_twolevel_gaussian`](@ref) fits (its `Σ_W` has no separate
measurement-error term, so `σ²_eps` is folded into `ψ_W`, matching R's own
"psi recycling reflected in truth" note).

`Lambda_B`/`Lambda_W` default to `0.7 .* randn(rng, n_traits, K_B)` /
`0.5 .* randn(rng, n_traits, K_W)` when not supplied.
`psi_B` and `psi_W` are variances: an entry that is negative or not finite throws
an `ArgumentError`.

Output uses a matrix and `NamedTuple` rather than R's long-format
`(data, truth)` data frame:
returns `(Y, individual, truth)` — `Y` is `n_traits × (n_units*n_obs_per_unit)`,
`individual` is the length-matching grouping vector `fit_twolevel_gaussian`
expects, and `truth` is a `NamedTuple` with fields `alpha, Lambda_B, Lambda_W,
psi_B, psi_W, sigma2_eps, Sigma_B, Sigma_W`.

`r_compat = true` follows the argument and output rules of
`gllvmTMB::simulate_unit_trait` instead:

- **Omitted terms.** Without `alpha`, the intercepts are drawn from `N(0, 1)`.
  Without `Lambda_B`, `Lambda_W`, `psi_B` or `psi_W`, that term is left out of
  the model, so a call with none of them has only intercepts and residual noise.
- **Shapes.** The number of latent variables is the number of columns of
  `Lambda_B` and `Lambda_W`; leave `K_B` and `K_W` at 1. `psi_B` and `psi_W` may
  be a single number, and are recycled to length `n_traits`.
- **Output.** `data` is a long table (a `NamedTuple` of columns) with one row per
  unit, observation and trait: `unit`, `observation`, `trait` (`"trait_1"`, ...),
  `value` and `unit_observation` (`"1_1"`, ...). Traits vary fastest, so
  `reshape(data.value, n_traits, :)` is the `Y` matrix.
- **Truth.** Fields `alpha, Lambda_B, Lambda_W, psi_B, psi_W, sigma2_eps`.
  Omitted terms are `nothing`, and `psi_W` does **not** include `sigma2_eps`
  (in the default output it does).

Pass a seeded `rng` for a reproducible data set. R and Julia have different random
number generators, so the same seed does not give the same numbers in both.

```julia
sim = simulate_unit_trait(Random.MersenneTwister(1); n_units = 40, n_traits = 4,
                          psi_W = 0.3, r_compat = true)
sim.data.value
```
"""
function simulate_unit_trait(rng::Random.AbstractRNG = Random.default_rng();
                             n_units::Integer = 50, n_obs_per_unit::Integer = 3,
                             n_traits::Integer = 5, K_B::Integer = 1, K_W::Integer = 1,
                             alpha::Union{Nothing, AbstractVector{<:Real}} = nothing,
                             Lambda_B::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                             Lambda_W::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                             psi_B::Union{Nothing, Real, AbstractVector{<:Real}} = nothing,
                             psi_W::Union{Nothing, Real, AbstractVector{<:Real}} = nothing,
                             sigma2_eps::Real = 0.5, r_compat::Bool = false)
    n_units >= 1 && n_obs_per_unit >= 1 ||
        throw(ArgumentError("n_units and n_obs_per_unit must be ≥ 1."))
    r_compat && return _simulate_unit_trait_r(rng, n_units, n_obs_per_unit, n_traits, K_B, K_W,
                                              alpha, Lambda_B, Lambda_W, psi_B, psi_W, sigma2_eps)
    (psi_B isa Real || psi_W isa Real) &&
        throw(ArgumentError("psi_B and psi_W must be vectors of length n_traits = $n_traits; " *
                            "a single number is accepted only with r_compat = true."))
    alpha === nothing && (alpha = zeros(n_traits))
    psi_B === nothing && (psi_B = fill(0.5, n_traits))
    psi_W === nothing && (psi_W = fill(0.5, n_traits))
    length(alpha) == n_traits ||
        throw(ArgumentError("alpha must have length n_traits = $n_traits."))
    length(psi_B) == n_traits && length(psi_W) == n_traits ||
        throw(ArgumentError("psi_B and psi_W must have length n_traits = $n_traits."))
    sigma2_eps >= 0 || throw(ArgumentError("sigma2_eps must be ≥ 0."))
    # A negative variance was drawn as 0 (the square-root factor clamps it) while `truth`
    # reported the negative value, so the data did not have the covariance `truth` gave.
    all(v -> isfinite(v) && v >= 0, psi_B) && all(v -> isfinite(v) && v >= 0, psi_W) ||
        throw(ArgumentError("psi_B and psi_W are variances: every entry must be finite and ≥ 0."))

    ΛB = Lambda_B === nothing ? 0.7 .* randn(rng, n_traits, K_B) : Matrix{Float64}(Lambda_B)
    ΛW = Lambda_W === nothing ? 0.5 .* randn(rng, n_traits, K_W) : Matrix{Float64}(Lambda_W)
    size(ΛB) == (n_traits, K_B) || throw(ArgumentError("Lambda_B must be n_traits × K_B."))
    size(ΛW) == (n_traits, K_W) || throw(ArgumentError("Lambda_W must be n_traits × K_W."))

    Σ_B = ΛB * ΛB' + Diagonal(collect(Float64, psi_B))
    ψ_W_total = collect(Float64, psi_W) .+ sigma2_eps
    Σ_W = ΛW * ΛW' + Diagonal(ψ_W_total)

    LB = _psd_sqrt_factor(Σ_B)
    LW = _psd_sqrt_factor(Σ_W)

    n_obs = n_units * n_obs_per_unit
    Y = Matrix{Float64}(undef, n_traits, n_obs)
    individual = Vector{Int}(undef, n_obs)
    col = 0
    for u in 1:n_units
        b_u = LB * randn(rng, n_traits)
        for _ in 1:n_obs_per_unit
            col += 1
            individual[col] = u
            Y[:, col] = alpha .+ b_u .+ LW * randn(rng, n_traits)
        end
    end

    truth = (alpha = collect(Float64, alpha), Lambda_B = ΛB, Lambda_W = ΛW,
            psi_B = collect(Float64, psi_B), psi_W = ψ_W_total,
            sigma2_eps = Float64(sigma2_eps), Sigma_B = Matrix(Σ_B), Sigma_W = Matrix(Σ_W))
    return (Y = Y, individual = individual, truth = truth)
end

# `r_compat = true`: gllvmTMB R/simulate-unit-trait.R, drawing the normals in the same order as R
# (test/auto/test_simulate_unit_trait_r_compat_1649.jl replays R's own draws through it).
function _simulate_unit_trait_r(rng, U, O, T, K_B, K_W, alpha, Lambda_B, Lambda_W, psi_B, psi_W, sigma2_eps)
    recycle(::Nothing) = nothing
    function recycle(psi)                                       # R's rep_len(psi, n_traits)
        v = collect(Float64, psi isa Real ? [psi] : psi)
        !isempty(v) && all(x -> isfinite(x) && x >= 0, v) ||
            throw(ArgumentError("psi_B and psi_W must be non-empty, finite and ≥ 0."))
        return [v[mod1(t, length(v))] for t in 1:T]
    end
    function loadings(L, K, nm)
        k = L === nothing ? 0 : size(L, 2)
        L === nothing || size(L, 1) == T || throw(ArgumentError("Lambda_$nm must have n_traits = $T rows."))
        K == 1 || K == k || throw(ArgumentError(
            "with r_compat = true the number of latent variables is the number of columns of " *
            "Lambda_$nm ($k); got K_$nm = $K."))
        return L === nothing ? nothing : Matrix{Float64}(L)
    end
    sigma2_eps >= 0 || throw(ArgumentError("sigma2_eps must be ≥ 0."))
    alpha === nothing || length(alpha) == T || throw(ArgumentError("alpha must have length n_traits = $T."))
    ΛB, ΛW = loadings(Lambda_B, K_B, "B"), loadings(Lambda_W, K_W, "W")
    ψB, ψW = recycle(psi_B), recycle(psi_W)

    α = alpha === nothing ? randn(rng, T) : collect(Float64, alpha)
    b = zeros(U, T)
    ΛB === nothing || (b += randn(rng, U, size(ΛB, 2)) * ΛB')
    ψB === nothing || (b += randn(rng, U, T) .* sqrt.(ψB'))
    value = Float64[]
    for u in 1:U, _ in 1:O
        w = zeros(T)
        ΛW === nothing || (w += ΛW * randn(rng, size(ΛW, 2)))
        ψW === nothing || (w += sqrt.(ψW) .* randn(rng, T))
        append!(value, α .+ b[u, :] .+ w .+ sqrt(sigma2_eps) .* randn(rng, T))
    end

    cells = [(u, o, t) for t in 1:T, o in 1:O, u in 1:U]         # trait fastest, then observation
    data = (unit = [c[1] for c in vec(cells)], observation = [c[2] for c in vec(cells)],
            trait = ["trait_$(c[3])" for c in vec(cells)], value = value,
            unit_observation = ["$(c[1])_$(c[2])" for c in vec(cells)])
    truth = (alpha = α, Lambda_B = ΛB, Lambda_W = ΛW, psi_B = ψB, psi_W = ψW,
             sigma2_eps = Float64(sigma2_eps))
    return (data = data, truth = truth)
end

# ---------------------------------------------------------------------------
# Item 1.6 — profile_cross_rho (mirrors kernel-helpers.R:166-262): a
# fixed-kernel sensitivity driver over the cross-lineage rho, NOT a TMB
# parameter profile. Unblocks §1.2's integration test case.
# ---------------------------------------------------------------------------

# Best-effort duck-typed field lookup on the caller's refit return value.
function _cross_rho_field(f, names::Tuple{Vararg{Symbol}}, default)
    for nm in names
        hasproperty(f, nm) && return getproperty(f, nm)
    end
    return default
end

"""
    profile_cross_rho(A_H, A_P, W, refit; rho_grid = range(-0.9, 0.9; length=19),
                      rho = nothing, eps = 1e-8, metrics = nothing, keep_fits = false)
        -> NamedTuple
    profile_cross_rho(A_H, A_P, W, rho::AbstractVector{<:Real}, refit;
                      eps = 1e-8, metrics = nothing, keep_fits = false)
        -> NamedTuple

Fixed-kernel sensitivity driver over the cross-LINEAGE coevolution kernel
parameter `rho` — mirrors `gllvmTMB::profile_cross_rho`
(`kernel-helpers.R:166-262`). This is NOT a TMB profile likelihood of a
fitted parameter; it re-derives `K = make_cross_kernel(A_H, A_P, W; rho, eps)`
at each grid value and calls the caller-supplied `refit(K, rho)` in a
`try`/`catch` (so one failing grid point does not abort the sweep). `refit`
targets e.g. [`fit_coevolution_gaussian`](@ref) / `fit_coevolution_blockna`,
which take `K_star` directly.

`rho_grid` entries must be finite and in `[-1, 1]`. `metrics`, when given, is
a function `f -> NamedTuple` called on each successful refit result and its
fields are appended as extra table columns (`missing` on rows that errored
or were never reached). `keep_fits::Bool` additionally returns the raw
refit results.

The refit result's fields are read by best-effort duck typing:
log-likelihood from `:logLik` or `:loglik`; convergence from `:converged`
(defaults to `false` when absent); `pd_hessian` from `:pd_hessian` (defaults
to `true` when absent — most refit targets here have no Hessian check yet).
`best_rho` is taken only among `:ok` rows with `converged`, `pd_hessian`, and
a finite `logLik`.

Returns `(table, best_rho, fits)`, `fits === nothing` unless `keep_fits`.
`table` is a `NamedTuple` of equal-length vectors with columns `rho, logLik,
relative_logLik, delta_deviance, is_best, convergence, pd_hessian, status,
error` (+ any `metrics` columns) — `relative_logLik = logLik - max(logLik)`,
`delta_deviance = 2*(max(logLik) - logLik)`, where the maximum is taken over the
eligible refits only (as in gllvmTMB); both columns are `NaN` on rows that are not
eligible (errored, non-finite `logLik`, not converged, or non-PD Hessian), so
`profile_cross_rho_ci(table.rho, table.delta_deviance)` is centred on the eligible
maximiser. `is_best` flags the eligible maximiser,
`status` is `:ok`/`:error`, `error` the caught exception message (empty
string on success).
"""
function profile_cross_rho(A_H, A_P, W, refit;
                           rho_grid::Union{Nothing, AbstractVector{<:Real}} = nothing,
                           rho::Union{Nothing, AbstractVector{<:Real}} = nothing,
                           eps::Real = 1e-8,
                           metrics::Union{Nothing, Function} = nothing,
                           keep_fits::Bool = false)
    rho_grid !== nothing && rho !== nothing &&
        throw(ArgumentError("pass either rho_grid or rho, not both."))
    grid = rho !== nothing ? rho :
           rho_grid !== nothing ? rho_grid :
           range(-0.9, 0.9; length = 19)
    applicable(refit, A_H, 0.0) || throw(ArgumentError("refit must be callable as refit(K, rho)."))
    !isempty(grid) || throw(ArgumentError("rho_grid must be non-empty."))
    all(r -> isfinite(r) && abs(r) <= 1, grid) ||
        throw(ArgumentError("every rho_grid entry must be finite and in [-1, 1]."))

    n = length(grid)
    rho_vals = Float64.(collect(grid))
    logLik = fill(NaN, n)
    convergence = falses(n)
    pd_hessian = falses(n)
    status = Vector{Symbol}(undef, n)
    errmsg = fill("", n)
    fits = Vector{Any}(undef, n)
    metric_cols = Dict{Symbol, Vector{Any}}()

    for i in 1:n
        try
            K = make_cross_kernel(A_H, A_P, W; rho = rho_vals[i], eps = eps)
            f = refit(K, rho_vals[i])
            fits[i] = f
            logLik[i] = Float64(_cross_rho_field(f, (:logLik, :loglik), NaN))
            convergence[i] = Bool(_cross_rho_field(f, (:converged,), false))
            pd_hessian[i] = Bool(_cross_rho_field(f, (:pd_hessian,), true))
            status[i] = :ok
            if metrics !== nothing
                m = metrics(f)
                for k in propertynames(m)
                    col = get!(() -> fill(missing, n), metric_cols, k)
                    col[i] = getproperty(m, k)
                end
            end
        catch e
            fits[i] = nothing
            status[i] = :error
            errmsg[i] = sprint(showerror, e)
        end
    end

    finite_ll = findall(isfinite, logLik)
    isempty(finite_ll) &&
        throw(ArgumentError("every refit failed or returned a non-finite logLik; see the `error` column."))
    eligible = findall(i -> status[i] == :ok && convergence[i] && pd_hessian[i], 1:n)
    eligible = intersect(eligible, finite_ll)
    isempty(eligible) && throw(ArgumentError(
        "no refit with finite logLik, converged=true, and pd_hessian=true; " *
        "see the table columns convergence, pd_hessian, and error"))
    # Reference is the best ELIGIBLE refit (as gllvmTMB kernel-helpers.R); other rows get NaN.
    maxll = maximum(view(logLik, eligible))
    relative_logLik = fill(NaN, n)
    delta_deviance = fill(NaN, n)
    relative_logLik[eligible] = logLik[eligible] .- maxll
    delta_deviance[eligible] = 2 .* (maxll .- logLik[eligible])
    is_best = falses(n)
    is_best[eligible[argmax(view(logLik, eligible))]] = true
    best_rho = rho_vals[findfirst(is_best)]

    table = (rho = rho_vals, logLik = logLik, relative_logLik = relative_logLik,
            delta_deviance = delta_deviance, is_best = is_best,
            convergence = convergence, pd_hessian = pd_hessian,
            status = status, error = errmsg)
    for k in keys(metric_cols)
        table = merge(table, NamedTuple{(k,)}((metric_cols[k],)))
    end

    return (table = table, best_rho = best_rho, fits = keep_fits ? fits : nothing)
end

function profile_cross_rho(A_H, A_P, W, rho::AbstractVector{<:Real}, refit;
                           eps::Real = 1e-8,
                           metrics::Union{Nothing, Function} = nothing,
                           keep_fits::Bool = false)
    return profile_cross_rho(A_H, A_P, W, refit;
                             rho = rho, eps = eps, metrics = metrics, keep_fits = keep_fits)
end

# ---------------------------------------------------------------------------
# Item 1.8 — rotate_loadings (mirrors rotate-loadings.R:90-217).
#
# Scope reduction: `GllvmFit` / `level = :unit` only (the R contract's
# `TwoLevelFit` :unit/:unit_obs level mapping is not built in this slice —
# an honest omission, not a stub). Leaves the existing fixed-canonical
# `_svd_rotation`/`rotation`/`getLoadings(rotate=true)` convention untouched.
# ---------------------------------------------------------------------------

# Fits that `rotate_loadings` / `extract_rotated_loadings_table` accept: the Gaussian
# `GllvmFit` and the one-part non-Gaussian fits that have `sigma_y_site(fit, Y)` in
# src/link_residual.jl (`GammaGroupedFit` among them, #2332). Their loadings and `getLV` scores need nothing family-specific.
const _RotatableFit = Union{GllvmFit, PoissonFit, NBFit, BinomialFit, GammaFit, GammaGroupedFit,
                            BetaFit, OrdinalFit}

# What the scores need besides `Y`, as keywords for this fit's `getLV`: only those the
# caller gave, and by name when the fit has no use for one, so nothing is dropped silently.
function _rotation_getlv_kwargs(fit::_RotatableFit; X, X_lv, N, mask)
    X === nothing || fit isa GllvmFit || throw(ArgumentError(
        "X is for a GllvmFit made with fixed effects; a $(nameof(typeof(fit))) has none."))
    N === nothing || fit isa BinomialFit || throw(ArgumentError(
        "N (trial counts) is for a BinomialFit; got a $(nameof(typeof(fit)))."))
    given = (X = X, X_lv = X_lv, N = N, mask = mask)
    return (; (k => v for (k, v) in pairs(given) if v !== nothing)...)
end

# Kaiser-normalized orthogonal varimax (standard SVD-iteration algorithm).
# Returns (Λ_rotated, T) with T orthogonal, T'T ≈ I.
# Same iteration and stopping rule as R `stats::varimax` (which gllvmTMB's
# rotate_loadings calls), including its default `eps = 1e-5`, so both packages
# stop at the same iterate (card Q-E2).
function _varimax_rotation(Λ::AbstractMatrix; normalize::Bool = true,
                           maxit::Integer = 1000, tol::Real = 1e-5)
    p, k = size(Λ)
    if k <= 1
        return Matrix{Float64}(Λ), Matrix{Float64}(I, k, k)
    end
    h = normalize ? vec(sqrt.(sum(abs2, Λ; dims = 2))) : ones(p)
    h = max.(h, 1e-12)
    Λn = Λ ./ h
    T = Matrix{Float64}(I, k, k)
    d_prev = 0.0
    for _ in 1:maxit
        Λ2 = Λn * T
        colsq = vec(sum(abs2, Λ2; dims = 1)) ./ p
        u = Λ2 .^ 3 .- Λ2 * Diagonal(colsq)
        M = Λn' * u
        F = svd(M)
        T = F.U * F.Vt
        d_new = sum(F.S)
        (d_prev != 0 && d_new < d_prev * (1 + tol)) && break
        d_prev = d_new
    end
    Λrot = normalize ? (Λn * T) .* h : Λ * T
    return Λrot, T
end

# Oblique promax (Hendrickson & White 1964) on top of a varimax start.
# Returns (Λ_rotated, T) with T generally NOT orthogonal.
function _promax_rotation(Λ::AbstractMatrix; m::Real = 4)
    Λv, Tv = _varimax_rotation(Λ)
    k = size(Λ, 2)
    k <= 1 && return Λv, Tv
    Q = Λv .* abs.(Λv) .^ (m - 1)
    U = (Λv' * Λv) \ (Λv' * Q)
    # Column scaling as in R `stats::promax`: d = diag(solve(U'U)). Computed as
    # the squared row norms of inv(U) (identical in exact arithmetic) so the
    # condition number of U is not squared by forming the Gram matrix U'U.
    Uinv = U \ Matrix{Float64}(I, k, k)
    dscale = vec(sum(abs2, Uinv; dims = 2))
    U = U * Diagonal(sqrt.(dscale))
    T = Tv * U
    return Λ * T, T
end

"""
    rotate_loadings(fit, Y; X = nothing, X_lv = nothing, N = nothing, mask = nothing,
                    level = :unit, method = :varimax,
                    order_axes = true, sign_anchor = :auto,
                    anchor_traits = nothing) -> NamedTuple

Rotate a fitted GLLVM's loadings, mirroring `gllvmTMB::rotate_loadings`
(`rotate-loadings.R:90-217`). `method`: `:varimax` (orthogonal, Kaiser-
normalized), `:promax` (oblique, `m = 4`), or `:none` (identity — also the
automatic short-circuit at `d = 1`). Both follow R's `stats::varimax` /
`stats::promax`: the varimax iteration stops when the sum of singular values
grows by less than a factor `1 + 1e-5` (R's `eps = 1e-5`, `maxit = 1000`), and
promax uses the varimax start with power `m = 4` and column scaling
`sqrt(diag(solve(U'U)))`; varimax loadings can therefore differ from R by about
`1e-5` on start-sensitive fits. `order_axes = true` reorders axes by
decreasing loading sum-of-squares (`colSums(Λ²)`, computed on the raw
rotated `Λ` before any standardization); `sign_anchor = :auto` flips each
axis's sign so its anchor trait (the largest-`|loading|` trait, or
`anchor_traits[k]` when supplied) loads positive; `sign_anchor = :none`
skips sign-fixing. Permutation and sign are folded into the returned `T` so
`Λ_rotated ≈ Λ * T` and, for orthogonal `T`, `scores ≈ getLV(fit, Y) * T`
(`scores ≈ getLV(fit, Y) * inv(T)'` for the oblique `:promax` case).

Current scope: `fit` is a `GllvmFit` or a one-part non-Gaussian fit (`PoissonFit`,
`NBFit`, `BinomialFit`, `GammaFit`, `GammaGroupedFit`, `BetaFit`, `OrdinalFit`), at `level = :unit` only — the
R contract's `TwoLevelFit`-level mapping (`:unit`/`:unit_obs`) is not built.
`Y` must match what was passed to the fit (as everywhere else in
`GLLVModels.jl` — the fit does not store its data). For a fit made with fixed
effects (`fit_gaussian_gllvm(y; K, X = X)`), pass the same `X` (a `p × n × q`
array) as the `X` keyword; it is forwarded to `getLV(fit, Y; X = X, rotate = false)`
for the scores only, and the rotated loadings do not depend on it. Without `X`
such a fit throws the `ArgumentError` from `getLV`. The non-Gaussian fits take no `X`.
In the same way, pass the `X_lv`, the `mask` and, for a `BinomialFit`, the trial counts
`N` that the fit was made with; without `N`, `getLV` takes every cell as one trial.

Returns `(Lambda, scores, T, method, axis_variance, axis_order, axis_sign,
anchor_traits)`: `axis_variance` is `colSums(Λ_rotated²)` in the RETURNED
axis order; `axis_order` is the permutation applied (`1:d` when
`order_axes = false`); `axis_sign` is the `±1` applied per axis;
`anchor_traits` is the resolved per-axis anchor trait index (`missing` when
`sign_anchor = :none`).
"""
function rotate_loadings(fit::_RotatableFit, Y::AbstractMatrix;
                         X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                         X_lv::Union{Nothing, AbstractMatrix} = nothing,
                         N::Union{Nothing, AbstractMatrix{<:Integer}} = nothing, mask = nothing,
                         level::Symbol = :unit, method::Symbol = :varimax,
                         order_axes::Bool = true, sign_anchor::Symbol = :auto,
                         anchor_traits::Union{Nothing, AbstractVector{<:Integer}} = nothing)
    level === :unit || throw(ArgumentError(
        "rotate_loadings currently supports level = :unit only " *
        "(TwoLevelFit level mapping is not built — core070 spec §1.8 scope note)."))
    method in (:varimax, :promax, :none) ||
        throw(ArgumentError("method must be :varimax, :promax, or :none; got :$method"))
    sign_anchor in (:auto, :none) ||
        throw(ArgumentError("sign_anchor must be :auto or :none; got :$sign_anchor"))

    Λ = Matrix{Float64}(_loadings(fit))
    p, d = size(Λ)
    S = getLV(fit, Y; _rotation_getlv_kwargs(fit; X = X, X_lv = X_lv, N = N, mask = mask)...,
              rotate = false)   # n×d

    if anchor_traits !== nothing
        length(anchor_traits) == d ||
            throw(ArgumentError("anchor_traits must have length d = $d."))
        all(t -> 1 <= t <= p, anchor_traits) ||
            throw(ArgumentError("anchor_traits must index 1:$p."))
    end

    if method === :none || d <= 1
        Λrot = copy(Λ)
        T = Matrix{Float64}(I, d, d)
        oblique = false
    elseif method === :varimax
        Λrot, T = _varimax_rotation(Λ)
        oblique = false
    else # :promax
        Λrot, T = _promax_rotation(Λ)
        oblique = true
    end
    scores = oblique ? S * inv(T)' : S * T

    axis_order = collect(1:d)
    if order_axes && d > 1
        ss = vec(sum(abs2, Λrot; dims = 1))
        axis_order = sortperm(ss; rev = true)
        Λrot = Λrot[:, axis_order]
        scores = scores[:, axis_order]
        T = T[:, axis_order]
    end

    axis_sign = ones(Int, d)
    resolved_anchor_traits = sign_anchor === :none ? nothing : Vector{Int}(undef, d)
    if sign_anchor === :auto
        for k in 1:d
            # anchor_traits[k], when supplied, names the anchor for the k-th
            # RETURNED axis (i.e. after any order_axes permutation).
            at = anchor_traits === nothing ? argmax(abs.(view(Λrot, :, k))) : anchor_traits[k]
            resolved_anchor_traits[k] = at
            if Λrot[at, k] < 0
                axis_sign[k] = -1
                Λrot[:, k] .*= -1
                scores[:, k] .*= -1
                T[:, k] .*= -1
            end
        end
    end

    axis_variance = vec(sum(abs2, Λrot; dims = 1))
    return (Lambda = Λrot, scores = scores, T = T, method = method,
            axis_variance = axis_variance, axis_order = axis_order,
            axis_sign = axis_sign, anchor_traits = resolved_anchor_traits)
end

# ---------------------------------------------------------------------------
# Item 1.9 — extract_rotated_loadings_table (thin wrapper over §1.8; mirrors
# rotate-loadings.R:282-378 / .standardize_loadings_by_total_variance:381-405).
# ---------------------------------------------------------------------------

"""
    extract_rotated_loadings_table(fit, Y; X = nothing, X_lv = nothing, N = nothing,
        mask = nothing, level = :unit,
        method = :varimax, order_axes = true, sign_anchor = :auto,
        anchor_traits = nothing, loading_scale = :raw) -> NamedTuple

Long (tidy) table of [`rotate_loadings`](@ref)'s output, one row per
`(trait, axis)` (axis-major order: all traits for axis 1, then axis 2, …).
Mirrors `gllvmTMB::extract_rotated_loadings_table`
(`rotate-loadings.R:282-378`). For a fit made with fixed effects, pass the
same `X` as in [`rotate_loadings`](@ref); `X_lv`, `N` and `mask` work the same way.

`loading_scale = :raw` (default) reports the rotated loadings as returned by
`rotate_loadings`. `loading_scale = :standardized` divides each trait's row
by `sqrt(diag(extract_residual_cov(fit; level)))` — the
`.standardize_loadings_by_total_variance` step (`:381-405`) — and throws
`ArgumentError` if any trait's total variance is non-positive. For the non-Gaussian
fits the total variance is `diag(sigma_y_site(fit, Y))`, the latent-scale
`ΛΛᵀ + diag(σ²_d)`.
`axis_variance`/`axis_share` are always computed from the RAW rotated `Λ`
(pre-standardization), matching R.

Returns a `NamedTuple` of equal-length vectors: `level, trait, axis, loading,
abs_loading, axis_variance, axis_share, rotation, order_axes, sign_anchor,
anchor_trait, loading_scale`.
"""
function extract_rotated_loadings_table(fit::_RotatableFit, Y::AbstractMatrix;
                                        X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                                        X_lv::Union{Nothing, AbstractMatrix} = nothing,
                                        N::Union{Nothing, AbstractMatrix{<:Integer}} = nothing, mask = nothing,
                                        level::Symbol = :unit, method::Symbol = :varimax,
                                        order_axes::Bool = true, sign_anchor::Symbol = :auto,
                                        anchor_traits::Union{Nothing, AbstractVector{<:Integer}} = nothing,
                                        loading_scale::Symbol = :raw)
    loading_scale in (:raw, :standardized) ||
        throw(ArgumentError("loading_scale must be :raw or :standardized; got :$loading_scale"))

    rot = rotate_loadings(fit, Y; X = X, X_lv = X_lv, N = N, mask = mask, level = level, method = method, order_axes = order_axes,
                          sign_anchor = sign_anchor, anchor_traits = anchor_traits)
    p, d = size(rot.Lambda)

    Λout = rot.Lambda
    if loading_scale === :standardized
        total_var = fit isa GllvmFit ? diag(extract_residual_cov(fit; level = level)) :
            fit isa BinomialFit ? diag(sigma_y_site(fit, Y; N = N, mask = mask)) :
            diag(sigma_y_site(fit, Y; mask = mask))
        all(v -> v > 0, total_var) ||
            throw(ArgumentError("extract_rotated_loadings_table(loading_scale=:standardized) " *
                "requires strictly positive per-trait total variance."))
        Λout = rot.Lambda ./ sqrt.(total_var)
    end

    total_axis_var = sum(rot.axis_variance)
    n_rows = p * d
    level_c = fill(level, n_rows)
    trait = Vector{Int}(undef, n_rows)
    axis = Vector{Int}(undef, n_rows)
    loading = Vector{Float64}(undef, n_rows)
    abs_loading = Vector{Float64}(undef, n_rows)
    axis_variance = Vector{Float64}(undef, n_rows)
    axis_share = Vector{Float64}(undef, n_rows)
    rotation_c = fill(method, n_rows)
    order_axes_c = fill(order_axes, n_rows)
    sign_anchor_c = fill(sign_anchor, n_rows)
    anchor_trait = Vector{Union{Int, Missing}}(undef, n_rows)
    loading_scale_c = fill(loading_scale, n_rows)

    idx = 0
    for k in 1:d, t in 1:p
        idx += 1
        trait[idx] = t
        axis[idx] = k
        loading[idx] = Λout[t, k]
        abs_loading[idx] = abs(Λout[t, k])
        axis_variance[idx] = rot.axis_variance[k]
        axis_share[idx] = rot.axis_variance[k] / total_axis_var
        anchor_trait[idx] = rot.anchor_traits === nothing ? missing : rot.anchor_traits[k]
    end

    return (level = level_c, trait = trait, axis = axis, loading = loading,
            abs_loading = abs_loading, axis_variance = axis_variance,
            axis_share = axis_share, rotation = rotation_c, order_axes = order_axes_c,
            sign_anchor = sign_anchor_c, anchor_trait = anchor_trait,
            loading_scale = loading_scale_c)
end

# ---------------------------------------------------------------------------
# Item 1.11 — extract_coevolution_modules, core math (mirrors
# extract-sigma.R:2203-2352 / .matrix_inv_sqrt:2355-2377).
#
# Scope now (core070 spec §1.11): `scale = :shape` only (operates directly
# on a shared covariance matrix Λ Λᵀ, already shape-scale — e.g. from
# `fit_coevolution_gaussian`'s `Λ * Λ'` or `extract_Sigma(part = :shared)`),
# positional trait indices. Named kernel-tier levels and `scale = :effect`
# (Γ·ρ, needing a stored ρ) are §2.7, not built.
# ---------------------------------------------------------------------------

# Symmetric pseudo-inverse-square-root: keeps only eigenvalues > eps * scale (a
# Moore-Penrose-style pseudo-inverse for the discarded near-zero subspace),
# throws on a non-PSD matrix or a numerically-zero block. `scale` is
# max(largest |eigenvalue|, 1), as in gllvmTMB's `.matrix_inv_sqrt`: with an absolute
# cutoff the rounding-error eigenvalues of a rank-deficient block (about 1e-16 times the
# largest one) passed `eps` once the block was large, and were either inverted as real
# directions or read as a non-PSD block.
function _matrix_inv_sqrt(A::AbstractMatrix; eps::Real = 1e-8)
    Asym = Symmetric((A .+ A') ./ 2)
    ev = eigen(Asym)
    cut = eps * max(maximum(abs, ev.values), 1.0)
    minimum(ev.values) >= -cut ||
        throw(ArgumentError("block is not positive semidefinite (min eigenvalue $(minimum(ev.values)))."))
    keep = findall(v -> v > cut, ev.values)
    isempty(keep) &&
        throw(ArgumentError("block is numerically zero (max eigenvalue $(maximum(ev.values)) <= $cut, eps=$eps)."))
    V = ev.vectors[:, keep]
    return V * Diagonal(1.0 ./ sqrt.(ev.values[keep])) * V'
end

"""
    extract_coevolution_modules(Sigma_shared; row_traits, col_traits, eps = 1e-8)
        -> NamedTuple

Cross-lineage coevolution "modules" — the SVD decomposition of the
correlation-scaled cross block `R = Σ_row^(-1/2) Γ Σ_col^(-1/2)`. Mirrors
`gllvmTMB::extract_coevolution_modules` (`extract-sigma.R:2203-2352`).

`Sigma_shared` is a shared (`ΛΛᵀ`-type) covariance matrix indexed by the
stacked entity set — e.g. `fit_coevolution_gaussian(...).Λ * Λ'`, or
`extract_Sigma(fit; part = :shared).Sigma` for the phylo-loadings
coevolution fit. `row_traits`/`col_traits` are 1-based positional index
vectors into `Sigma_shared` selecting the host/partner sub-blocks:
`Σ_row = Sigma_shared[row_traits, row_traits]`,
`Σ_col = Sigma_shared[col_traits, col_traits]`,
`Γ = Sigma_shared[row_traits, col_traits]`. `Sigma_shared` must be square, and
finite and symmetric over the traits named (an asymmetry up to `1e-5` of the
largest entry is accepted as rounding); each index vector must be non-empty and
within `1:size(Sigma_shared, 1)` (`ArgumentError` otherwise).

`Σ_row^(-1/2)`/`Σ_col^(-1/2)` use a symmetric pseudo-inverse-square-root
(`eps` floors near-zero eigenvalues out of the pseudo-inverse); throws
`ArgumentError` if a block is not positive semidefinite or is numerically
zero. The cutoff is `eps * max(λmax, 1)` with `λmax` the block's largest absolute
eigenvalue, as in `gllvmTMB`, so `R` does not depend on the units of a block
whose eigenvalues are above 1.

Returns `(R, modules, row_axes, col_axes)`:
- `R` — the `length(row_traits) × length(col_traits)` correlation-scaled
  cross block.
- `modules` — `NamedTuple` of vectors `component, singular_value,
  squared_share` (`squared_share = d_k² / Σd²`), one row per singular value.
- `row_axes`/`col_axes` — long tables `(trait, component, loading)` from the
  left/right singular vectors `U`/`V` (`R = U * Diagonal(d) * V'`).
"""
function extract_coevolution_modules(Sigma_shared::AbstractMatrix;
                                     row_traits::AbstractVector{<:Integer},
                                     col_traits::AbstractVector{<:Integer},
                                     eps::Real = 1e-8)
    p = size(Sigma_shared, 1)
    size(Sigma_shared, 2) == p || throw(ArgumentError(
        "Sigma_shared must be a square matrix; got $(size(Sigma_shared, 1))×$(size(Sigma_shared, 2))."))
    for (name, idx) in (("row_traits", row_traits), ("col_traits", col_traits))
        isempty(idx) && throw(ArgumentError("$name must name at least one trait."))
        all(t -> 1 <= t <= p, idx) || throw(ArgumentError(
            "$name must index 1:$p (the rows of Sigma_shared); got $(collect(idx))."))
    end
    # The blocks Σ_row and Σ_col are symmetrised below but Γ is read as given, so a matrix
    # that is not symmetric (not a covariance) gave an R with singular values above 1.
    # Only the rows and columns of the named traits are read, so only they are checked.
    used = union(row_traits, col_traits)
    S = Sigma_shared[used, used]
    all(isfinite, S) || throw(ArgumentError(
        "Sigma_shared must be finite over the traits in row_traits and col_traits."))
    asym = maximum(abs, S .- S')
    asym <= 1e-5 * maximum(abs, S) || throw(ArgumentError(
        "Sigma_shared must be symmetric (a covariance matrix) over the traits in row_traits " *
        "and col_traits; largest |Σ[i,j] - Σ[j,i]| is $asym."))
    Σ_row = Sigma_shared[row_traits, row_traits]
    Σ_col = Sigma_shared[col_traits, col_traits]
    Γ = Sigma_shared[row_traits, col_traits]

    invsqrt_row = _matrix_inv_sqrt(Σ_row; eps = eps)
    invsqrt_col = _matrix_inv_sqrt(Σ_col; eps = eps)
    R = invsqrt_row * Γ * invsqrt_col

    F = svd(R)
    nc = length(F.S)
    total_sq = sum(abs2, F.S)
    component = collect(1:nc)
    singular_value = collect(F.S)
    squared_share = total_sq > 0 ? (F.S .^ 2) ./ total_sq : fill(NaN, nc)
    modules = (component = component, singular_value = singular_value,
              squared_share = squared_share)

    nrow = length(row_traits)
    row_axes_trait = Vector{Int}(undef, nrow * nc)
    row_axes_component = Vector{Int}(undef, nrow * nc)
    row_axes_loading = Vector{Float64}(undef, nrow * nc)
    idx = 0
    for k in 1:nc, i in 1:nrow
        idx += 1
        row_axes_trait[idx] = row_traits[i]
        row_axes_component[idx] = k
        row_axes_loading[idx] = F.U[i, k]
    end
    row_axes = (trait = row_axes_trait, component = row_axes_component, loading = row_axes_loading)

    ncol = length(col_traits)
    col_axes_trait = Vector{Int}(undef, ncol * nc)
    col_axes_component = Vector{Int}(undef, ncol * nc)
    col_axes_loading = Vector{Float64}(undef, ncol * nc)
    idx = 0
    for k in 1:nc, j in 1:ncol
        idx += 1
        col_axes_trait[idx] = col_traits[j]
        col_axes_component[idx] = k
        col_axes_loading[idx] = F.V[j, k]
    end
    col_axes = (trait = col_axes_trait, component = col_axes_component, loading = col_axes_loading)

    return (R = Matrix(R), modules = modules, row_axes = row_axes, col_axes = col_axes)
end

# ---------------------------------------------------------------------------
# Item 1.12 — imputed, reduced Gaussian-FIML form (mirrors
# missing-predictor.R:2597-2725 / gll_imputed_missing_predictor_se:2731-2755).
# ---------------------------------------------------------------------------

"""
    imputed(fitmi, x::AbstractVector; y=nothing, Z=nothing, level=0.95) -> NamedTuple

Table of imputed/observed values for the missing site-level predictor `x` of
a [`fit_gaussian_mi_fiml`](@ref) result, mirroring `gllvmTMB::imputed`
(`missing-predictor.R:2597-2725`) for the Gaussian-FIML route.

`fitmi` is the `NamedTuple` returned by `fit_gaussian_mi_fiml` (must carry an
`eblup_x` field — a `GllvmFit` or any other fit type throws `ArgumentError`).
`x` is the SAME predictor vector passed to `fit_gaussian_mi_fiml`, at the sites
the fit retained (`fitmi.kept_sites`; the fit does not store it): `estimate` is `fitmi.eblup_x` (the observed value where
`x` is observed, the Gaussian conditional mode `E[x_s | y_s]` given the site's
observed responses where it is `missing`/`NaN`, or the covariate-model mean
`μ_x + Z_s·γ` at a site with no observed response — free from the fit,
`fit_gaussian_mi_fiml` already computes it), and `observed` flags exactly the
non-missing entries of `x`.

Omit `y` and conditional standard errors are not computed — every row reports
`std_error = NaN`, `status = :se_not_computed` (the fit stores neither the data
nor an information matrix). Pass `y`, the response matrix from the fit, to fill
`estimate` from [`predict_missing`](@ref) and `std_error` with gllvmTMB's
`imputed()` standard error (`gll_imputed_missing_predictor_se`, the `x_mis`
entries of `sdreport`'s `diag.cov.random`): the square root of
`Var(x_s | y_s, θ̂) + gᵀ V g`, where the first term is the plug-in conditional
variance `predict_missing` reports, `g` is the gradient of `E[x_s | y_s, θ]` at
`θ̂`, and `V` is the inverse observed information of the fitted log-likelihood
(for two or more latent axes, on the complement of the rotations of `Λ`).
A fit with `σ_eps` exactly 0 is taken with the residual SD held at 0: the second
term then covers the other parameters, with `Λ Λᵀ` as the whole residual
covariance, which must be positive definite (otherwise `:information_not_pd`).
The second term is the uncertainty in `θ̂`, so `std_error` is larger than
`predict_missing(...).se` at a missing entry. `std_error` is 0 where `x` is
observed (gllvmTMB reports `NA` there); `status` is `:observed` or
`:conditional`. If the observed information is not positive definite, missing
entries get `std_error = NaN` and `status = :information_not_pd`. `Z` is
forwarded; `level` is checked when `y` is given but changes nothing in this
table. `x`, `y` and `Z` must be the ones the fit was run on, at the retained
sites: an `ArgumentError` is raised when they do not give back
`fitmi.eblup_x` and `fitmi.logLik`. `fit_gllvm_mi`
(non-Gaussian response) returns no imputed values — out of scope here, and
this method raises `ArgumentError` rather than a `MethodError`.

Returns `(variable, level, estimate, observed, std_error, status)` —
`variable` is `:x` on every row (one predictor is currently supported; the
formula's left-hand side is not stored on the fit);
`level` is the 1-based site index.
"""
function imputed(fitmi, x::AbstractVector;
                 y::Union{Nothing, AbstractMatrix} = nothing,
                 Z::Union{Nothing, AbstractMatrix} = nothing,
                 level::Real = 0.95)
    hasproperty(fitmi, :eblup_x) || throw(ArgumentError(
        "imputed() requires a fit_gaussian_mi_fiml() result (a NamedTuple with an " *
        "`eblup_x` field); got $(typeof(fitmi))."))
    n = length(fitmi.eblup_x)
    length(x) == n || throw(ArgumentError("length(x) = $(length(x)) must equal the fit's n_sites = $n."))

    if y === nothing
        isobs = [!_mi_entry_missing(xi) for xi in x]
        return (variable = fill(:x, n), level = collect(1:n),
                estimate = collect(Float64, fitmi.eblup_x), observed = isobs,
                std_error = fill(NaN, n), status = fill(:se_not_computed, n))
    end
    pred = predict_missing(fitmi, x; y = y, Z = Z, level = level)
    std_error = sqrt.(pred.variance .+ _gaussian_mi_parameter_variance(fitmi, y, x, Z))
    status = [pred.observed[i] ? :observed :
              isnan(std_error[i]) ? :information_not_pd : :conditional for i in 1:n]
    return (variable = fill(:x, n), level = pred.index,
            estimate = pred.estimate, observed = pred.observed,
            std_error = std_error, status = status)
end

# ---------------------------------------------------------------------------
# Item 1.13 — tidy, core tiers (mirrors methods-gllvmTMB.R:1177-1369).
#
# Scope reduction (this slice, tighter than the spec's already-reduced
# "Scope now"): `fit::GllvmFit` (plain Gaussian) ONLY. Non-Gaussian family
# fits, `spde_fit.jl` κ/τ, and rr-implied sds are NOT covered by this
# method — an honest dispatch restriction, not a stub: only the tiers a
# `GllvmFit` fit; `:cutpoint` is always empty-but-typed for `GllvmFit`
# (ordinal cutpoints need `OrdinalFit`/`OrdinalPerTraitFit`, out of scope
# here). Rows are unified across tiers to one schema (`effect, term,
# estimate, std_error, link, conf_low, conf_high`) rather than R's per-tier
# column sets — `link` is `:identity` for `:fixed` rows (the Gaussian
# family) and `missing` for `:ran_pars` rows.
# ---------------------------------------------------------------------------

function _tidy_rows_from_coef_table(ct::GllvmCoefTable, effect::Symbol, link;
                                    conf_int::Bool)
    n = length(ct.term)
    return [(effect = effect, term = ct.term[i], estimate = ct.estimate[i],
            std_error = ct.std_error[i], link = link,
            conf_low = conf_int ? ct.lower[i] : NaN,
            conf_high = conf_int ? ct.upper[i] : NaN) for i in 1:n]
end

# `coef_table` refuses a fit that did not converge (refs #1608) and a prior-table fit. The
# estimates do not need the Wald covariance, so their rows stay, with `NaN` standard errors and
# bounds; the rows of a prior-table fit also say why, in `se_reason`. An `X_lv` fit gets no rows,
# as on a converged fit.
function _tidy_rows_without_se(fit::GllvmFit, parm::AbstractString, effect::Symbol, link;
                               se_reason::Union{Nothing, String} = nothing)
    _has_lv_predictor(fit) && return NamedTuple[]
    terms, kinds = _confint_all_term_names(fit)
    θ̂ = fit.pars.θ_packed
    sel = _confint_select_indices(parm, terms)
    names = se_reason === nothing ? terms : _formula_terms(fit, terms)
    extra = se_reason === nothing ? (;) : (; se_reason = se_reason)
    return NamedTuple[merge((effect = effect, term = names[i],
            estimate = Float64(kinds[i] === :log_sd ? exp(θ̂[i]) : θ̂[i]),
            std_error = NaN, link = link, conf_low = NaN, conf_high = NaN), extra)
            for i in sel]
end

function _tidy_fixed_rows(fit::GllvmFit, Y::AbstractMatrix;
                          conf_int::Bool, conf_level::Real,
                          X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing)
    reason = _prior_refusal(fit, "A standard error or interval")
    (fit.converged && reason === nothing) ||
        return _tidy_rows_without_se(fit, "beta", :fixed, :identity; se_reason = reason)
    try
        ct = coef_table(fit, Y; parm = "beta", level = conf_level, X = X)
        return _tidy_rows_from_coef_table(ct, :fixed, :identity; conf_int = conf_int)
    catch e
        e isa ArgumentError || rethrow()
        return NamedTuple[]   # no fixed-effect coefficients on this fit
    end
end

function _tidy_ran_pars_rows(fit::GllvmFit, Y::AbstractMatrix;
                             conf_int::Bool, conf_level::Real,
                             X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing)
    fit.model.has_diag || return NamedTuple[]
    rows = NamedTuple[]
    for parm in ("sigma_B", "sigma_W")
        if !fit.converged
            append!(rows, _tidy_rows_without_se(fit, parm, :ran_pars, missing))
            continue
        end
        try
            ct = coef_table(fit, Y; parm = parm, level = conf_level, X = X)
            append!(rows, _tidy_rows_from_coef_table(ct, :ran_pars, missing; conf_int = conf_int))
        catch e
            e isa ArgumentError || rethrow()
        end
    end
    return rows
end

"""
    tidy(fit::GllvmFit, Y; effects = (:fixed,), conf_int = false,
        conf_level = 0.95) -> Vector{NamedTuple}

Tidy inference table over one or more parameter TIERS, mirroring
`gllvmTMB::tidy.gllvmTMB_multi` (`methods-gllvmTMB.R:1177-1369`).
`effects` is a `Symbol` or collection of `Symbol`s from `(:fixed,
:ran_pars, :cutpoint)`.

- `:fixed` — the fixed-effect coefficients (`coef_table(fit, Y; parm =
  "beta")`); empty when the fit has no `X`/no free coefficients. `term` is
  `beta[1]` and so on, or the coefficient name for a fit made with `gllvm(@formula...)`.
- `:ran_pars` — per-trait diagonal random-effect SDs (`sigma_B[t]`,
  `sigma_W[t]`, `coef_table(fit, Y; parm = "sigma_B"/"sigma_W")`); empty
  when the fit has no diagonal-RE tier (`has_diag = false`).
- `:cutpoint` — always empty (this `GllvmFit` method has no ordinal
  cutpoints to report; see the scope note above).

`conf_int = true` adds Wald `conf_low`/`conf_high` at `conf_level`
(`estimate ± quantile(Normal(), (1+conf_level)/2) * std_error` for the
LINEAR-scale `:fixed` tier; the log-scale-transformed bound for `:ran_pars`,
via [`confint`](@ref)'s existing back-transform convention). `conf_int =
false` (default) reports `NaN` for both.

`X` is forwarded to `coef_table`/`confint` — REQUIRED (matching what was
passed to `fit_gaussian_gllvm`) whenever the fit has fixed effects, since
`GllvmFit` does not store its own design (as everywhere else in
`GLLVModels.jl`); omitting it silently mismatches the Hessian reconstruction and
returns `NaN` standard errors for the `:fixed` tier.

When `fit.converged` is `false`, the rows carry the estimates with `NaN` standard
errors and bounds, because [`confint`](@ref) refuses Wald intervals on such a fit.

A fit made with `priors` also keeps its estimates, with `NaN` standard errors and bounds,
because [`confint`](@ref) refuses it. Each of its rows has one more field, `se_reason`, the
text of that refusal.

Returns a `Vector{NamedTuple}`, ROW-UNIFIED across tiers: `(effect, term,
estimate, std_error, link, conf_low, conf_high)`, plus `se_reason` on a prior-table fit.
"""
function tidy(fit::GllvmFit, Y::AbstractMatrix;
             effects::Union{Symbol, AbstractVector{Symbol}, NTuple{N, Symbol} where N} = (:fixed,),
             conf_int::Bool = false, conf_level::Real = 0.95,
             X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing)
    effs = effects isa Symbol ? (effects,) : effects
    all(e -> e in (:fixed, :ran_pars, :cutpoint), effs) ||
        throw(ArgumentError("effects entries must be :fixed, :ran_pars, or :cutpoint."))
    # Checked here: the tier builders below read an ArgumentError from `coef_table` as
    # "this fit has no such terms", so a bad level would come back as an empty table.
    0 < conf_level < 1 ||
        throw(ArgumentError("conf_level must be in (0, 1); got $conf_level"))

    rows = NamedTuple[]
    for e in effs
        if e === :fixed
            append!(rows, _tidy_fixed_rows(fit, Y; conf_int = conf_int, conf_level = conf_level, X = X))
        elseif e === :ran_pars
            append!(rows, _tidy_ran_pars_rows(fit, Y; conf_int = conf_int, conf_level = conf_level, X = X))
        end
        # :cutpoint contributes no rows for GllvmFit.
    end
    return rows
end

# ---------------------------------------------------------------------------
# Item 1.14 — summary, core (mirrors methods-gllvmTMB.R:744-863, print :866).
#
# Scope reduction (this slice): `fit::GllvmFit` only (plain Gaussian).
# mspl / likelihood-weights / AGHQ-penalised-MAP annotations have no Julia
# engine counterpart — omitted per core070 spec §3.10 (no stub fields
# without a maintainer yes). The `$missing` block (masked/dropped counts)
# waits on §2.5 (fit-stored mask). Communality is reported as GLLVModels.jl's
# single combined `extract_communality(fit)` vector, NOT R's separate
# `communality_B`/`communality_W` split — `communality_B`/`communality_W`
# exist in this checkout only for `TwoLevelFit`, and `GllvmFit`'s single-tier
# `Σ_y_site`-denominator communality (see `extract_communality`'s own
# docstring deviation note) does not have a natural B/W split to report.
#
# Deviation from the spec's building-block note: the spec's §1.14 "Reuse"
# claims `extract_communality` is `TwoLevelFit`-only and needs extending to
# `GllvmFit` "in this slice (small, implementable-now)". That claim is
# WRONG against this checkout: `extract_communality(fit::GllvmFit)`
# (`src/extractors.jl:262`) already exists and is used directly here — no
# extension needed, and none was added (extending an already-correct method
# would be an unrelated/duplicate change under the surgical-changes rule).
# ---------------------------------------------------------------------------

"""
    GllvmSummary

Classed post-fit summary of a `GllvmFit`, as produced by
[`summary(fit::GllvmFit, Y)`](@ref). Mirrors `gllvmTMB`'s
`summary.gllvmTMB_multi` (`methods-gllvmTMB.R:744-863`) — a plain data
holder, formatting happens only in `Base.show`.

Fields: `p, K_B, K_W, has_diag, K_phy, has_phy_unique` (dims, from
`fit.model`), `estimator` (always `:ML` — `GLLVModels.jl`'s Gaussian path has no
REML variance-component-only estimator distinct from `fit_gaussian_reml`),
`logLik`, `converged`, `n_iter`, `fixef` (`Vector{NamedTuple}`, the `:fixed`
tier of [`tidy`](@ref)), `Sigma_B`/`Sigma_W` (the fitted between-/within-unit
split, which sums to `sigma_y_site(fit)`; equal to `extract_Sigma` at
`level=:unit`/`:unit_obs`, except that `extract_Sigma` at `:unit` is the
identified total when `has_diag = true` and `K_W == 0`), `ICC` ([`extract_ICC_site`](@ref)),
`communality` ([`extract_communality`](@ref)), `se_status`
(`:ok`/`:sdreport_nonfinite`/`:sdreport_error`/`:prior_penalised`, see `Base.summary`
docstring below).
"""
struct GllvmSummary
    p::Int
    K_B::Int
    K_W::Int
    has_diag::Bool
    K_phy::Int
    has_phy_unique::Bool
    estimator::Symbol
    logLik::Float64
    converged::Bool
    n_iter::Int
    fixef::Vector{NamedTuple}
    Sigma_B::Matrix{Float64}
    Sigma_W::Matrix{Float64}
    ICC::Vector{Float64}
    communality::Vector{Float64}
    se_status::Symbol
end

# Three-way se_status classification off a Wald-CI's `se` vector: :ok unless
# EVERY se is non-finite (matching R's "a single NA does NOT trip it").
_gllvm_se_status_from_se(se::AbstractVector) =
    (isempty(se) || any(isfinite, se)) ? :ok : :sdreport_nonfinite

function _gllvm_se_status(fit::GllvmFit, Y::AbstractMatrix;
                          X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing)
    try
        ci = confint(fit, Y; method = :wald, X = X)
        return _gllvm_se_status_from_se(collect(Float64, ci.se))
    catch caught_err
        caught_err isa InterruptException && rethrow()
        return :sdreport_error   # analogue of R's sd_report being NULL
    end
end

"""
    summary(fit::GllvmFit, Y::AbstractMatrix; X = nothing) -> GllvmSummary

Post-fit summary, mirroring `gllvmTMB::summary.gllvmTMB_multi`
(`methods-gllvmTMB.R:744-863`) — see the scope-reduction note above
`GllvmSummary` for the supported output. `Y` must
match what was passed to `fit_gaussian_gllvm` (the fit does not store its
data — as everywhere else in `GLLVModels.jl`). `X` is REQUIRED (matching what
was passed to `fit_gaussian_gllvm`) whenever the fit has fixed effects —
see [`tidy`](@ref)'s equivalent note; omitting it silently degrades
`fixef`'s standard errors and `se_status` to all-`NaN`.

`se_status` is `:prior_penalised` for a fit made with `priors`: `fixef` has the estimates
with `NaN` standard errors and bounds, and the reason in `se_reason` (also printed by
`show`). Otherwise it is the three-way classification R's `.gllvmTMB_se_status`
computes: `:sdreport_error` when the Wald machinery itself fails (the
analogue of R's `sd_report` being `NULL`) or the fit did not converge; `:sdreport_nonfinite` when EVERY
standard error is non-finite (R's non-PD-Hessian signature — one `NaN`
among otherwise-finite SEs does NOT trip this); `:ok` otherwise.
"""
function Base.summary(fit::GllvmFit, Y::AbstractMatrix;
                      X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing)
    m = fit.model
    fixef = _tidy_fixed_rows(fit, Y; conf_int = true, conf_level = 0.95, X = X)
    Sigma_B = _sigma_unit(fit)
    Sigma_W = _sigma_unit_obs(fit)
    ICC = extract_ICC_site(fit)
    comm = extract_communality(fit)
    status = _prior_refusal(fit, "A standard error or interval") === nothing ?
             _gllvm_se_status(fit, Y; X = X) : :prior_penalised
    return GllvmSummary(m.p, m.K, m.K_W, m.has_diag, m.K_phy, m.has_phy_unique,
                        :ML, fit.logLik, fit.converged, fit.n_iter, fixef,
                        Matrix(Sigma_B), Matrix(Sigma_W), collect(Float64, ICC),
                        collect(Float64, comm), status)
end

function Base.show(io::IO, s::GllvmSummary)
    println(io, "GllvmSummary — Gaussian GLLVM (p=$(s.p), K_B=$(s.K_B), K_W=$(s.K_W))")
    println(io, "  estimator: $(s.estimator)   logLik: $(round(s.logLik; sigdigits = 6))" *
                "   converged: $(s.converged) ($(s.n_iter) iters)   se_status: $(s.se_status)")
    println(io, "  fixef: $(length(s.fixef)) coefficient(s)")
    if s.se_status === :prior_penalised
        println(io, "  standard errors and intervals unavailable: ", first(s.fixef).se_reason)
    end
    println(io, "  ICC (per trait): ", round.(s.ICC; sigdigits = 4))
    println(io, "  communality (per trait): ", round.(s.communality; sigdigits = 4))
end


# ---------------------------------------------------------------------------
# simulate_site_trait (mirrors gllvmTMB R/simulate-site-trait.R:78-300).
# ---------------------------------------------------------------------------

function _rep_len_float(x, n::Int, name::AbstractString)
    v = x isa Real ? [Float64(x)] : Float64.(collect(x))
    isempty(v) && throw(ArgumentError("$name must be non-empty."))
    all(y -> isfinite(y) && y >= 0, v) ||
        throw(ArgumentError("$name entries must be finite and >= 0."))
    return [v[mod1(i, length(v))] for i in 1:n]
end

function _sample_without_replacement(rng::Random.AbstractRNG, n::Int, k::Int)
    perm = Random.randperm(rng, n)
    return sort!(perm[1:k])
end

"""
    simulate_site_trait([rng]; n_sites = 50, n_species = 20, n_traits = 3,
                        mean_species_per_site = 5, n_predictors = 2,
                        alpha = nothing, beta = nothing, sigma2_eps = 0.5,
                        Lambda_B = nothing, Lambda_W = nothing,
                        psi_B = nothing, psi_W = nothing,
                        sigma2_phy = nothing, sigma2_sp = nothing, Cphy = nothing,
                        spatial_range = nothing, sigma2_spa = nothing,
                        coords = nothing, seed = nothing) -> NamedTuple

Simulate a multi-trait site-by-species Gaussian community dataset, mirroring
`gllvmTMB::simulate_site_trait()` (`R/simulate-site-trait.R`).

Supports site-level covariates (`env_1`, ...), optional exponential spatial
random effects (`spatial_range` + `sigma2_spa` + `coords`), between-site
reduced-rank (`Lambda_B`) and diagonal (`psi_B`) effects, within-site
(`Lambda_W`, `psi_W`) effects, and phylogenetic (`Cphy`, `sigma2_phy`) plus
non-phylogenetic (`sigma2_sp`) species effects.

Returns `(data, truth, Cphy, coords)` where `data` is a long-format
`NamedTuple` of equal-length columns (`site`, `species`, `site_species`,
`trait`, `value`, optional `env_1..env_k`, and optional `lon`, `lat`).

`truth.z_B` has one row per site. `truth.z_W` has one row per `site_species` in
order of first appearance in `data.site_species` (`unique(data.site_species)`).
R names those rows and orders them by the sorted factor levels of `site_species`
instead, so match rows by label when comparing with R.
"""
function simulate_site_trait(rng::Random.AbstractRNG = Random.default_rng();
                             n_sites::Integer = 50,
                             n_species::Integer = 20,
                             n_traits::Integer = 3,
                             mean_species_per_site::Real = 5,
                             n_predictors::Integer = 2,
                             alpha::Union{Nothing, AbstractVector{<:Real}} = nothing,
                             beta::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                             sigma2_eps::Real = 0.5,
                             Lambda_B::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                             Lambda_W::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                             psi_B = nothing,
                             psi_W = nothing,
                             sigma2_phy = nothing,
                             sigma2_sp = nothing,
                             Cphy::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                             spatial_range::Union{Nothing, Real} = nothing,
                             sigma2_spa = nothing,
                             coords::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                             seed::Union{Nothing, Integer} = nothing)
    n_sites >= 1 && n_species >= 1 && n_traits >= 1 ||
        throw(ArgumentError("n_sites, n_species, and n_traits must be >= 1."))
    n_predictors >= 0 ||
        throw(ArgumentError("n_predictors must be a non-negative integer; got $n_predictors. Use n_predictors = 0 for a covariate-free dataset."))
    isfinite(mean_species_per_site) && mean_species_per_site > 0 ||
        throw(ArgumentError("mean_species_per_site must be finite and > 0."))
    isfinite(sigma2_eps) && sigma2_eps >= 0 ||
        throw(ArgumentError("sigma2_eps must be finite and >= 0."))

    if spatial_range !== nothing && sigma2_spa === nothing
        throw(ArgumentError("spatial_range was supplied but sigma2_spa is nothing; pass sigma2_spa or omit spatial_range."))
    end
    if sigma2_spa !== nothing && spatial_range === nothing
        throw(ArgumentError("sigma2_spa was supplied but spatial_range is nothing; pass spatial_range or omit sigma2_spa."))
    end
    if sigma2_phy !== nothing && Cphy === nothing
        throw(ArgumentError("sigma2_phy was supplied but Cphy is nothing; pass Cphy or omit sigma2_phy."))
    end

    eff_rng = seed === nothing ? rng : Random.MersenneTwister(Int(seed))
    ns = Int(n_sites); nsp = Int(n_species); nt = Int(n_traits); np = Int(n_predictors)

    α = alpha === nothing ? randn(eff_rng, nt) : Float64.(collect(alpha))
    β = beta === nothing ? 0.5 .* randn(eff_rng, nt, np) : Matrix{Float64}(beta)
    length(α) == nt || throw(ArgumentError("alpha must have length n_traits = $nt."))
    size(β) == (nt, np) || throw(ArgumentError("beta must have size ($nt, $np); got $(size(β))."))

    X = randn(eff_rng, ns, np)

    # Spatial r_{st} (exponential kernel exp(-D / spatial_range))
    r_mat = zeros(Float64, ns, nt)
    coords_out = coords === nothing ? nothing : Matrix{Float64}(coords)
    s2_spa_out = nothing
    if spatial_range !== nothing && sigma2_spa !== nothing
        isfinite(spatial_range) && spatial_range > 0 ||
            throw(ArgumentError("spatial_range must be finite and > 0."))
        if coords_out === nothing
            coords_out = rand(eff_rng, ns, 2)
        else
            size(coords_out, 1) == ns && size(coords_out, 2) >= 2 ||
                throw(ArgumentError("coords must have $ns rows and at least 2 columns; got $(size(coords_out))."))
        end
        D = Matrix{Float64}(undef, ns, ns)
        @inbounds for j in 1:ns, i in 1:ns
            D[i, j] = hypot(coords_out[i, 1] - coords_out[j, 1], coords_out[i, 2] - coords_out[j, 2])
        end
        K_spa = exp.(-D ./ Float64(spatial_range))
        s2_spa_out = _rep_len_float(sigma2_spa, nt, "sigma2_spa")
        for t in 1:nt
            C_t = Symmetric(s2_spa_out[t] .* K_spa + 1e-8 * I)
            L = cholesky(C_t).L
            r_mat[:, t] = L * randn(eff_rng, ns)
        end
    end

    # Between-site u_{st}
    u_mat = zeros(Float64, ns, nt)
    ΛB = Lambda_B === nothing ? nothing : Matrix{Float64}(Lambda_B)
    Z_B = nothing
    if ΛB !== nothing
        size(ΛB, 1) == nt || throw(ArgumentError("Lambda_B must have $nt rows; got $(size(ΛB, 1))."))
        Z_B = randn(eff_rng, ns, size(ΛB, 2))
        u_mat .+= Z_B * ΛB'
    end
    ψB_out = psi_B === nothing ? nothing : _rep_len_float(psi_B, nt, "psi_B")
    if ψB_out !== nothing
        for t in 1:nt
            u_mat[:, t] .+= sqrt(ψB_out[t]) .* randn(eff_rng, ns)
        end
    end

    # Species-level p_{it} (phylo) and q_{it} (non-phylo)
    p_mat = zeros(Float64, nsp, nt)
    q_mat = zeros(Float64, nsp, nt)
    Cphy_out = Cphy === nothing ? nothing : Matrix{Float64}(Cphy)
    s2_phy_out = nothing
    if Cphy_out !== nothing
        size(Cphy_out) == (nsp, nsp) ||
            throw(ArgumentError("Cphy must be ($nsp, $nsp); got $(size(Cphy_out))."))
        s2_phy_out = sigma2_phy === nothing ? ones(Float64, nt) : _rep_len_float(sigma2_phy, nt, "sigma2_phy")
        Lphy = cholesky(Symmetric(0.5 .* (Cphy_out .+ Cphy_out') + 1e-8 * I)).L
        for t in 1:nt
            p_mat[:, t] = sqrt(s2_phy_out[t]) .* (Lphy * randn(eff_rng, nsp))
        end
    end
    s2_sp_out = sigma2_sp === nothing ? nothing : _rep_len_float(sigma2_sp, nt, "sigma2_sp")
    if s2_sp_out !== nothing
        for t in 1:nt
            q_mat[:, t] = sqrt(s2_sp_out[t]) .* randn(eff_rng, nsp)
        end
    end

    # Species occurrence per site
    occur = Vector{Vector{Int}}(undef, ns)
    pois_dist = Poisson(Float64(mean_species_per_site))
    for s in 1:ns
        n_obs = clamp(rand(eff_rng, pois_dist), 1, nsp)
        occur[s] = _sample_without_replacement(eff_rng, nsp, n_obs)
    end

    # Build long-format data
    ΛW = Lambda_W === nothing ? nothing : Matrix{Float64}(Lambda_W)
    ΛW !== nothing && size(ΛW, 1) != nt &&
        throw(ArgumentError("Lambda_W must have $nt rows; got $(size(ΛW, 1))."))
    ψW_out = psi_W === nothing ? nothing : _rep_len_float(psi_W, nt, "psi_W")

    n_pairs = sum(length, occur)
    n_rows = n_pairs * nt
    site_v = Vector{Int}(undef, n_rows)
    sp_v = Vector{Int}(undef, n_rows)
    ss_v = Vector{String}(undef, n_rows)
    trait_v = Vector{String}(undef, n_rows)
    value_v = Vector{Float64}(undef, n_rows)
    z_W_draws = Dict{String, Vector{Float64}}()
    ss_order = String[]

    k = 0
    for s in 1:ns
        for sp in occur[s]
            ss_key = string(s, "_", sp)
            push!(ss_order, ss_key)
            e_sit = zeros(Float64, nt)
            if ΛW !== nothing
                z_w = randn(eff_rng, size(ΛW, 2))
                z_W_draws[ss_key] = z_w
                e_sit .+= ΛW * z_w
            end
            if ψW_out !== nothing
                e_sit .+= sqrt.(ψW_out) .* randn(eff_rng, nt)
            end
            noise = sqrt(Float64(sigma2_eps)) .* randn(eff_rng, nt)
            for t in 1:nt
                eta_st = α[t] + (np > 0 ? dot(view(X, s, :), view(β, t, :)) : 0.0)
                eta = eta_st + r_mat[s, t] + u_mat[s, t] + e_sit[t] + p_mat[sp, t] + q_mat[sp, t]
                k += 1
                site_v[k] = s
                sp_v[k] = sp
                ss_v[k] = ss_key
                trait_v[k] = string("trait_", t)
                value_v[k] = eta + noise[t]
            end
        end
    end

    data_nt = (site = site_v, species = sp_v, site_species = ss_v,
               trait = trait_v, value = value_v)
    for j in 1:np
        col_name = Symbol("env_", j)
        col_vals = [X[s, j] for s in site_v]
        data_nt = merge(data_nt, NamedTuple{(col_name,)}((col_vals,)))
    end
    if coords_out !== nothing
        data_nt = merge(data_nt, (lon = [coords_out[s, 1] for s in site_v],
                                  lat = [coords_out[s, 2] for s in site_v]))
    end

    Z_W = nothing
    if ΛW !== nothing && !isempty(z_W_draws)
        Z_W = Matrix{Float64}(undef, length(ss_order), size(ΛW, 2))
        for (idx, key) in enumerate(ss_order)
            Z_W[idx, :] = z_W_draws[key]
        end
    end

    truth = (alpha = α, beta = β, sigma2_eps = Float64(sigma2_eps),
             Lambda_B = ΛB, Lambda_W = ΛW, psi_B = ψB_out, psi_W = ψW_out,
             sigma2_phy = s2_phy_out, sigma2_sp = s2_sp_out,
             sigma2_spa = s2_spa_out, spatial_range = spatial_range,
             z_B = Z_B, z_W = Z_W)
    return (data = data_nt, truth = truth, Cphy = Cphy_out, coords = coords_out)
end
