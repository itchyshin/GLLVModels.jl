# One-part lognormal family (twin gllvmTMB family_id 3).
#
# Model (site s): y_{ts} > 0 with  log(y_{ts}) ~ Normal(η_{ts}, σ²),
#     η_{ts} = β_t + (Λ z_s)_t,  z_s ~ N(0, I_K).
# Equivalently y = exp(η + σ·ε), ε ~ N(0,1). On the LOG (link) scale the model is
# exactly the Gaussian GLLVM, so the closed-form Gaussian machinery
# (likelihood.jl, fit.jl, profile.jl) is REUSED on Z = log(Y); the only extra
# term is the change-of-variables Jacobian −Σ log(y) that converts the log-scale
# Gaussian density to the y-scale lognormal density (twin cpp fid==3).
#
# Distinct from DeltaLogNormal (two-part hurdle, fid 12) in families/twopart.jl.
# Identity: docs/dev-log/decisions/2026-08-15-lognormal-identity.md
#
# AD-clean: `lognormal_marginal_loglik` is `gaussian_marginal_loglik` (already
# ForwardDiff-clean) plus a parameter-free data constant, so Duals flow through.

"""
    Lognormal()

Marker for one-part lognormal (twin `lognormal()`, family_id 3; support `(0,∞)`;
log link on `E[log y] = η`). Distinct from `Distributions.LogNormal` and from
the two-part `DeltaLogNormal` hurdle (fid 12).
"""
struct Lognormal end

default_link(::Lognormal) = LogLink()

"""
    lognormal_marginal_loglik(Y, Λ, β, σ; kwargs...) -> Float64

Marginal log-likelihood (y-scale) of a one-part lognormal GLLVM at explicit
parameters: intercepts `β` (length `p`), loadings `Λ` (`p×K`), and log-scale
residual SD `σ` (`Var(log y) = σ²`). `Y` must be strictly positive.

Computed as the Gaussian marginal of the centred log-responses `log(Y) .- β`
under `ΛΛᵀ + σ²I`, minus the change-of-variables Jacobian `Σ log(y)`. The
Jacobian is part of the reported likelihood (twin parity / light RCall Δ).
"""
function lognormal_marginal_loglik(Y::AbstractMatrix, Λ::AbstractMatrix,
        β::AbstractVector, σ::Real; kwargs...)
    p, n = size(Y)
    length(β) == p || throw(DimensionMismatch(
        "β length ($(length(β))) must equal p ($p)"))
    all(>(0), Y) || throw(ArgumentError(
        "lognormal requires y > 0; found non-positive response"))
    Z = log.(Y)
    R = Z .- β
    gauss = gaussian_marginal_loglik(R, Λ, float(σ); kwargs...)
    return gauss - sum(Z)
end

# Alias for Identity / Laplace-family naming consistency (closed-form, not Laplace).
lognormal_marginal_loglik_laplace(Y, Λ, β, σ; kwargs...) =
    lognormal_marginal_loglik(Y, Λ, β, σ; kwargs...)

"""
    LognormalFit

Result of [`fit_lognormal_gllvm`](@ref): intercepts `β` (length `p`; mean of
`log y`), loadings `Λ` (`p×K`) on the log scale, residual SD `σ`
(`Var(log y) = σ²`), `link` (always `LogLink()`), maximised y-scale `loglik`
(includes Jacobian), `converged`, `iterations`, and free-σ reference packing
`theta_packed = [β; pack(Λ); log σ]` (Identity layout; fit path may profile σ), and
`offset`, the training offset (`p×n`) or `nothing` for a fit made without one.
"""
struct LognormalFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    σ::Float64
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    theta_packed::Vector{Float64}
    offset::Union{Nothing, Matrix{Float64}}   # training offset (p×n); `nothing` = none
    n_sites::Union{Nothing,Int}              # training site count; `nothing` = not recorded
end

# Pre-n_sites compat tier (9 positional args).
LognormalFit(β, Λ, σ, link, loglik, converged, iterations, theta_packed, offset) =
    LognormalFit(β, Λ, σ, link, loglik, converged, iterations, theta_packed, offset, nothing)

# Pre-offset compat tier (8 positional args): no stored training offset.
LognormalFit(β, Λ, σ, link, loglik, converged, iterations, theta_packed) =
    LognormalFit(β, Λ, σ, link, loglik, converged, iterations, theta_packed, nothing)

function Base.show(io::IO, f::LognormalFit)
    p, K = size(f.Λ)
    print(io, "LognormalFit(p=", p, ", K=", K, ", σ=", round(f.σ; sigdigits = 4),
          ", link=", nameof(typeof(f.link)),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    lognormal_response_mean(η, σ) -> Float64

Conditional response mean `E[y | η] = exp(η + σ²/2)` (twin bias correction).
`exp(η)` is the median, not the mean.
"""
lognormal_response_mean(η::Real, σ::Real) = exp(η + σ^2 / 2)

"""
    fit_lognormal_gllvm(Y; K, link=LogLink(), …) -> LognormalFit

Fit a one-part lognormal GLLVM (`log(y) ~ Normal(η, σ²)`, log link only) by
reusing the closed-form Gaussian fitter on centred log-responses. `Y` is a
`p×n` matrix of strictly positive responses; `K` the latent dimension.

Per-trait intercepts `β_t = mean_s (log(Y[t,s]) − offset[t,s])` are removed before
[`fit_gaussian_gllvm`](@ref) estimates `(Λ, σ)` on the centred log scale
(profile-admissible Identity path). Reported `loglik` is the y-scale marginal
at fitted `(β, Λ, σ)` including `−Σ log y`. Remaining keywords pass through to
`fit_gaussian_gllvm`. Because it reuses that fitter, it also inherits its
`n_sites ≥ p` requirement and throws an `ArgumentError` with fewer sites than
traits; the Laplace-fitted families do not have this requirement (#149).

`offset` is the known additive term on the log scale, `log(y) = β + offset + Λz + ε`
(for example log-exposure), as for the other families. It is subtracted from `log(Y)` before
the trait means are taken, so a constant offset is absorbed by the intercepts (same `loglik`,
`β` shifted by `−offset`), and `β` is the offset-free intercept. It takes the shapes
[`fit_gllvm`](@ref) documents (a scalar, a `p×n`, `1×n` or `p×1` matrix, a length-`p` vector;
anything else throws an `ArgumentError`), and a non-finite offset at any cell is refused.
This fitter does not support `mask` (passing one throws an `ArgumentError`): the trait means
and the y-scale `loglik` run over every cell.

`lambda_constraint` is not supported either (passing one throws an `ArgumentError`): a
`LognormalFit` does not record the pins, so its confidence intervals would treat the pinned
loadings as free parameters. Fit the confirmatory model on the log scale with
`fit_gaussian_gllvm(Z .- β; K, lambda_constraint = M)`, `Z = log.(Y)` (minus the offset,
if any) and `β` its trait means, which gives the same `Λ` and `σ`, with Wald intervals
for `Λ` and `σ` from the free-parameter information.

A fit in which a trait keeps almost no residual variance on the log scale (communality above
0.999, a Heywood case) keeps its estimates but has `converged = false`, with a warning.

The training offset is stored in the fit (`fit.offset`, `nothing` without one), so
[`simulate`](@ref) draws with it at the training site count.

A `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds real numbers is narrowed to its concrete type first; a cell that is not a number (a `String`, `nothing`, `missing`) is an `ArgumentError` naming the cell.
"""
function fit_lognormal_gllvm(Y::AbstractMatrix{<:Real}; K::Integer,
        link::Link = LogLink(), offset = nothing, _flag_limits::Bool = true, kwargs...)
    Y = _ordinary_response(Y; caller = "fit_lognormal_gllvm")
    link isa LogLink || throw(ArgumentError(
        "fit_lognormal_gllvm: only LogLink is supported (twin lognormal)"))
    _refuse_na_response("fit_lognormal_gllvm", Y; nan = true)   # Inf passes `> 0` below (#1147)
    # `mask` would reach the Gaussian fit of the centred log-responses but not the trait means
    # or the `-Σ log y` term, which run over every cell, so a masked fit came back with the
    # wrong intercepts and logLik. Refuse it rather than return that.
    get(kwargs, :mask, nothing) === nothing || throw(ArgumentError(
        "fit_lognormal_gllvm: mask is not supported (the trait means and the y-scale " *
        "logLik run over every cell, so a masked fit would be silently wrong); drop the mask"))
    # The Gaussian fitter below would apply the pins, but a `LognormalFit` does not carry
    # them, so its Wald, profile and bootstrap routes would treat the pinned loadings as
    # parameters (#794).
    get(kwargs, :lambda_constraint, nothing) === nothing || throw(ArgumentError(
        "fit_lognormal_gllvm: lambda_constraint is not supported (a LognormalFit does not " *
        "carry the pins, so its confidence intervals would treat the pinned loadings as " *
        "parameters). Fit the confirmatory model on the log scale instead: " *
        "fit_gaussian_gllvm(Z .- β; K, lambda_constraint = M) with Z = log.(Y) (minus " *
        "the offset, if any) and β the trait means of Z, which gives the same Λ and σ"))
    # Keywords that add model terms to the Gaussian fit of the centred log-responses (fixed
    # effects, predictor-informed scores, a within-unit tier, unique variances, phylogenetic
    # terms). The Gaussian fitter would estimate them, but a `LognormalFit` holds only
    # (β, Λ, σ), so the fit came back with the log-likelihood of the larger model next to
    # parameters that do not reproduce it: with `X_lv` the reported value was −167.7 where
    # `lognormal_marginal_loglik` at the returned (β, Λ, σ) is −828.2, and AIC counted the
    # parameters of the plain model. `Σ_phy` without `K_phy` or `has_phy_unique` adds no term.
    for (kw, active) in ((:X, v -> v !== nothing), (:X_lv, v -> v !== nothing),
                         (:alpha_lv_init, v -> v !== nothing),
                         (:K_W, v -> v != 0), (:has_diag, v -> v != false),
                         (:K_phy, v -> v != 0), (:has_phy_unique, v -> v != false))
        haskey(kwargs, kw) && active(kwargs[kw]) && throw(ArgumentError(
            "fit_lognormal_gllvm: $kw is not supported (a LognormalFit holds only β, Λ and σ, " *
            "so the extra term would be estimated and then dropped, leaving a logLik that " *
            "does not belong to the returned parameters). Fit the larger model on the log " *
            "scale with fit_gaussian_gllvm(log.(Y) .- β; K, $kw = …), β the trait means of " *
            "log.(Y)" *
            (kw === :X ? ", with X centred per trait too (X .- mean(X; dims = 2))" :
             kw === :X_lv ? ", with each column of X_lv centred too (X_lv .- mean(X_lv; dims = 1))" : "") *
            ", and subtract sum(log, Y) from its logLik for the y-scale value"))
    end
    p, n = size(Y)
    # `offset` is made a p×n matrix here (see `_normalize_offset`); with no mask every cell is
    # observed, so a non-finite offset anywhere is refused.
    offset = _normalize_offset(offset, p, n; Y = Y, mask = nothing,
                               caller = "fit_lognormal_gllvm", maskable = false)
    all(>(0), Y) || throw(ArgumentError(
        "lognormal requires y > 0; found non-positive response"))
    Z = log.(Y)
    # η = β + offset + Λz is the mean of log(y), so it is log(y) − offset that is centred
    # and fitted; the intercepts then absorb a constant offset exactly.
    Zo = offset === nothing ? Z : Z .- offset
    β̂ = vec(sum(Zo; dims = 2)) ./ n
    R = Zo .- β̂
    gfit = fit_gaussian_gllvm(R; K = K, _flag_limits = false, kwargs...)
    Λ̂ = Matrix{Float64}(gfit.pars.Λ)
    σ̂ = Float64(gfit.pars.σ_eps)
    ll = Float64(gfit.logLik - sum(Z))
    θ = vcat(collect(float.(β̂)), pack_lambda(Λ̂), log(σ̂))
    # σ̂ is on the log scale: below 1e-12 of that scale (at least 1) the responses leave no
    # residual and the likelihood has no maximum.
    σ_floor = 1e-12 * max(sqrt(sum(abs2, R) / length(R)), 1.0)
    # Name a σ̂ past its bound even when the Gaussian search already reports no convergence.
    conv = _disp_bound_verdict(true, "fit_lognormal_gllvm", "log-scale σ", σ̂, σ_floor,
                               σ̂ < σ_floor) && gfit.converged
    # A Heywood case, by the rule of `fit_gaussian_gllvm`.
    heywood = conv && _flag_limits ? heywood_traits(gfit) : Int[]
    if !isempty(heywood)
        conv = false
        _gaussian_residual_left(gfit.pars) && _note_fit_at_limit()
        @warn string("fit_lognormal_gllvm: Heywood boundary: ",
            join((string("trait ", t) for t in heywood), ", "), " has communality above ",
            _HEYWOOD_COMMUNALITY, " on the log scale, so almost no variance is left for the ",
            "residual. The estimates are kept and the fit is reported as not converged.")
    end
    return _with_n_sites(LognormalFit(collect(float.(β̂)), Λ̂, σ̂, LogLink(), ll,
                        conv, gfit.n_iter, θ,
                        offset === nothing ? nothing : Matrix{Float64}(offset)), Y)
end
