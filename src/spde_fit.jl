# Gaussian SPDE spatial-field model + ML fit — the end-to-end "mesh → Q → fit"
# path. This sits on top of the SPDE / Matérn-GMRF FEM machinery in src/spde.jl
# (Lindgren, Rue & Lindström 2011) and the Optim LBFGS fit-driver style used by
# the response families (e.g. src/families/gamma.jl).
#
# Model (M observation sites, N mesh nodes):
#
#     y = μ·1 + A·u + ε,    u ~ N(0, Q⁻¹),   ε ~ N(0, σ²·I_M),
#
# with A the sparse M×N barycentric projector (spde_projector) and Q the sparse
# SPD Matérn precision (spde_precision). Marginalising the latent field gives a
# Gaussian observation law,
#
#     y ~ N(μ·1, Σ_y),    Σ_y = A Q⁻¹ A' + σ²·I_M.
#
# Σ_y is dense and M×M, but we never form it (nor Q⁻¹) in the production path.
# Instead we use the standard INLA-style sparse identities so that every solve
# and log-determinant stays in the sparse N×N world:
#
#   * log-determinant — matrix-determinant lemma:
#         logdet Σ_y = M·log σ² + logdet(Q + σ⁻²·A'A) − logdet Q.
#   * quadratic form — Woodbury, with r = y − μ:
#         Σ_y⁻¹ r = σ⁻²·r − σ⁻⁴·A·( (Q + σ⁻²·A'A) \ (A'·r) ),
#         r' Σ_y⁻¹ r = dot(r, Σ_y⁻¹ r).
#
# Both `Q` and the "capacitance" `Q + σ⁻²·A'A` are sparse SPD, so a single sparse
# Cholesky of each delivers the solve and its logdet. SPD failure (e.g. a θ that
# leaves the feasible region under finite-difference probing) is guarded and maps
# to −Inf loglik / +Inf nll, which the optimiser treats as an infeasible step.
#
# References:
#   - Lindgren, Rue & Lindström 2011 (SPDE ↔ Matérn, JRSSB)
#   - Rue & Held 2005 (GMRFs; sparse-precision Gaussian inference)
#   - the matrix-determinant lemma + Woodbury identity (standard low-rank-update
#     algebra; here applied with the *sparse* precision in the "small" position)

using LinearAlgebra
using SparseArrays

# Exceptions that mean "this parameter value is infeasible" (a non-SPD precision or
# Hessian, a value outside a function's domain). Anything else — a dimension mismatch,
# a bad mesh — is a caller error and must propagate rather than become a sentinel.
_spde_infeasible(err) = err isa PosDefException || err isa SingularException ||
                        err isa DomainError

"""
    spde_gaussian_marginal_loglik(y, A, Q, σ²; μ = 0.0) -> Float64

Gaussian marginal log-likelihood of the SPDE spatial-field model

    y ~ N(μ·1, Σ_y),   Σ_y = A Q⁻¹ A' + σ²·I_M,

evaluated *without* forming `Σ_y` or `Q⁻¹` densely. `y` is the length-M response,
`A` the M×N sparse projector, `Q` the N×N sparse SPD Matérn precision, `σ²` the
i.i.d. observation variance, and `μ` the (scalar) mean.

The marginal is

    ℓ = −½ ( M·log 2π + logdet Σ_y + r' Σ_y⁻¹ r ),    r = y − μ·1,

with `logdet Σ_y` from the matrix-determinant lemma and `r' Σ_y⁻¹ r` from the
Woodbury identity (see the file header), both reduced to sparse Cholesky factor-
isations of `Q` and the capacitance `Q + σ⁻²·A'A`. If either Cholesky fails to be
SPD the model is infeasible and `-Inf` is returned.
"""
function spde_gaussian_marginal_loglik(y::AbstractVector, A::AbstractMatrix,
        Q::AbstractMatrix, σ²::Real; μ::Real = 0.0)
    M = length(y)
    σ2 = float(σ²)
    σ2 > 0 || return -Inf

    r = y .- μ
    invσ2 = 1.0 / σ2

    # Sparse SPD Cholesky of Q and of the capacitance C = Q + σ⁻²·A'A.
    AtA = A' * A
    C = Symmetric(Q + invσ2 .* AtA)

    local cholQ, cholC
    try
        cholQ = cholesky(Symmetric(Q))
        cholC = cholesky(C)
    catch err
        _spde_infeasible(err) || rethrow()
        return -Inf
    end

    # logdet Σ_y = M·log σ² + logdet C − logdet Q   (matrix-determinant lemma).
    logdetΣy = M * log(σ2) + logdet(cholC) - logdet(cholQ)

    # Woodbury: Σ_y⁻¹ r = σ⁻²·r − σ⁻⁴·A·( C \ (A'·r) ).
    Atr = A' * r
    w = cholC \ Vector(Atr)
    Σyinv_r = invσ2 .* r .- (invσ2^2) .* (A * w)
    quad = dot(r, Σyinv_r)

    return -0.5 * (M * log(2π) + logdetΣy + quad)
end

# ---------------------------------------------------------------------------
# Fit driver.
# ---------------------------------------------------------------------------

# A response whose variance is far above the field variance implied by the start
# (1 / (4π κ² τ²) ≈ 0.08 at the default start) puts the start on the
# "no field" plateau: the log-likelihood does not depend on (κ, τ) there, the gradient in
# those two coordinates is below `g_tol`, and the optimiser fits the mean and the nugget,
# leaves (κ, τ) where they started and stops. That fit was reported `converged = true`
# although the Matérn parameters were never estimated (a response with a standard
# deviation in the thousands ended tens of log-likelihood units below the optimum).
# `_spde_no_field_at_start` is true only when both hold: every Matérn coordinate
# (log scale, positions `matern` of θ) is within 1e-4 of its start, and the fitted field
# changes the log-likelihood by less than 1e-3 against the i.i.d. Gaussian law with the
# fitted mean and nugget (`ll_iid`). A fit that moved, and a fit restarted at an optimum
# with a real field, keep their verdict. It changes nothing but the `converged` flag.
_spde_iid_loglik(r, σ2::Real) = -0.5 * (length(r) * log(2π * σ2) + sum(abs2, r) / σ2)

function _spde_no_field_at_start(θ̂::AbstractVector, θ0::AbstractVector, matern,
        ll::Real, ll_iid::Real)
    all(i -> abs(θ̂[i] - θ0[i]) <= 1e-4, matern) || return false
    return isfinite(ll) && isfinite(ll_iid) && abs(ll - ll_iid) <= 1e-3
end

# Narrow "the optimiser ended at its start" test shared by the SPDE fitters. True only when
# Optim accepted no iteration, or returned a parameter vector exactly equal to the start
# vector. It changes nothing but the `converged` flag (see `_spde_fit_verdict`).
_spde_ended_at_start(res, θ0) = Optim.iterations(res) == 0 || Optim.minimizer(res) == θ0

# `_fit_verdict` with `converged = false` when the fit ended at its start: a run that never
# left its start has not shown that the start is a stationary point of the likelihood.
function _spde_fit_verdict(res, θ0)
    ll, conv, it = _fit_verdict(res)
    conv = conv && !_spde_ended_at_start(res, θ0)
    if conv && _spde_stopped_at_cliff(res)
        conv = false
        @warn "SPDE fit: the optimiser stopped with a large gradient, far from a stationary " *
              "point, so it is reported as not converged. For a continuous response, " *
              "rescale it to a standard deviation near 1; check that any explicit " *
              "`κ_init` / `τ_init` suit the coordinate units; then refit."
    end
    return (ll, conv, it)
end

# #1220: Optim also reports success when only the step or the objective stopped changing.
# Beside the region where the objective is the failure value (1e12) that happens far from a
# stationary point: the finite-difference gradient was 1.3e5 or 8e16 in the two cases
# measured. Flag a stop that did not meet the gradient test and whose gradient is larger
# than the negative log-likelihood itself (and than 1), so ordinary step stops are kept.
_spde_stopped_at_cliff(res) =
    !Optim.g_converged(res) &&
    !(Optim.g_residual(res) <= max(1.0, abs(Optim.minimum(res))))

# The start values of the Matérn scales go on the log line. A start of 0, Inf or NaN
# put a non-finite coordinate in the start vector: the objective was infeasible there,
# the optimiser never moved, and the fitters returned a fit object with loglik = -Inf
# and no error. A negative start stopped inside `log` with a raw DomainError.
_spde_check_start_scale(::AbstractString, ::AbstractString, ::Nothing) = nothing  # default
function _spde_check_start_scale(caller::AbstractString, name::AbstractString, value::Real)
    (isfinite(value) && value > 0) || throw(ArgumentError(
        "$caller: $name must be finite and positive; got $value"))
    return nothing
end

# On weak-signal data the optimiser can follow the ridge κ → ∞ with τκ² fixed (independent
# node effects) until the precision is about to overflow, where the finite-difference
# gradient is zero. κ̂ beyond `_SPDE_KAPPA_RIDGE_FACTOR / h` (h the shortest mesh edge) means a
# range far below one mesh edge: neither κ nor τ is estimated. The numbers are kept, the fit
# is reported `converged = false`, and one warning names κ.
const _SPDE_KAPPA_RIDGE_FACTOR = 1e3

function _spde_min_edge(nodes::AbstractMatrix, tris::AbstractMatrix{<:Integer})
    h = Inf
    @inbounds for k in axes(tris, 1), (a, b) in ((1, 2), (2, 3), (3, 1))
        i = tris[k, a]; j = tris[k, b]
        d = hypot(nodes[i, 1] - nodes[j, 1], nodes[i, 2] - nodes[j, 2])
        d > 0 && (h = min(h, d))
    end
    return h
end

function _spde_kappa_ridge_verdict(res, θ0, κ̂::Real, nodes, tris, caller::AbstractString)
    ll, conv, it = _spde_fit_verdict(res, θ0)
    h = _spde_min_edge(nodes, tris)
    if isfinite(h) && κ̂ > _SPDE_KAPPA_RIDGE_FACTOR / h
        @warn ("$caller: κ̂ = $(round(κ̂; sigdigits = 3)) is far beyond the mesh resolution " *
               "(κ > $(round(_SPDE_KAPPA_RIDGE_FACTOR / h; sigdigits = 3)) = $(_SPDE_KAPPA_RIDGE_FACTOR)/h, " *
               "shortest mesh edge h = $(round(h; sigdigits = 3))): the fitted range is far below one " *
               "mesh edge, so κ and τ are not estimated (the likelihood runs along κ → ∞ with τκ² fixed). " *
               "The fit is reported converged = false; its log-likelihood and mean structure are kept.")
        conv = false
    end
    return (ll, conv, it)
end

"""
    SPDEGaussianFit

Result of [`fit_spde_gaussian`](@ref): the estimated Matérn inverse-range `κ` and
precision-scale `τ`, the observation variance `σ2`, the mean `μ`, the maximised
marginal `loglik`, the optimiser `converged` flag and `iterations`, and the mesh
(`nodes`, `tris`) the model was fit on.

`converged` is `false` when the optimiser reported success but `κ` and `τ` stayed at
their start and the fitted field did not change the log-likelihood. Rescale `y`, or
pass `τ_init = extent / std(y)` (`extent` as in [`fit_spde_gaussian`](@ref), α = 2),
and refit before reading `κ` or `τ`.
"""
struct SPDEGaussianFit
    κ::Float64
    τ::Float64
    σ2::Float64
    μ::Float64
    loglik::Float64
    converged::Bool
    iterations::Int
    nodes::Any
    tris::Any
end

function Base.show(io::IO, f::SPDEGaussianFit)
    print(io, "SPDEGaussianFit(κ=", round(f.κ; sigdigits = 4),
          ", τ=", round(f.τ; sigdigits = 4),
          ", σ²=", round(f.σ2; sigdigits = 4),
          ", μ=", round(f.μ; sigdigits = 4),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_spde_gaussian(y, nodes, tris, locs; α = 2, κ_init = nothing, τ_init = nothing,
                      g_tol = 1e-5, iterations = 500, reml = false, algorithm = nothing,
                      mask = nothing) -> SPDEGaussianFit

Maximum-likelihood fit of the Gaussian SPDE spatial-field model

    y = μ·1 + A·u + ε,   u ~ N(0, Q⁻¹),   ε ~ N(0, σ²·I),

to the length-M response `y` observed at the M rows of `locs`, over the triangular
mesh (`nodes`, `tris`). The FEM matrices `(Cdiag, G) = spde_fem(nodes, tris)` and
the sparse projector `A = spde_projector(nodes, tris, locs)` are computed once;
each optimiser evaluation rebuilds only the sparse precision
`Q = spde_precision(Cdiag, G, exp(logκ), exp(logτ); α)` and calls
[`spde_gaussian_marginal_loglik`](@ref).

The parameter vector is `θ = [log κ, log τ, log σ², μ]` (the three positive scales
on the log line, `μ` free). Optimisation is L-BFGS with a BackTracking line search
and a finite-difference gradient (`autodiff = :finite`). Warm start: `κ` from
`κ_init`; `τ` from `τ_init`; `σ²₀ = 0.5·var(y)`; `μ₀ = mean(y)`. When `κ_init` is not given,
`κ` starts at `1 / extent`, where `extent` is the largest side of the box around the mesh nodes
and `locs`, so the start does not depend on the unit of the coordinates. When `τ_init` is not
given, `τ` starts where the field variance is `0.5·var(y)` (`τ₀ = 1 / (κ₀·sqrt(2π·var(y)))`), so
the start also follows the units of `y`. An explicit value is taken as it is.

Check `fit.converged` before reading `κ` or `τ`. It is `false` when both stayed at
their start and the fitted field did not change the log-likelihood. Rescale `y` to a
standard deviation near 1 and refit. If the rescaled fit still reports no field, the
data may contain no detectable spatial field.

`reml = true` maximises the restricted likelihood instead and returns a
[`GaussianREMLTermsFit`](@ref) (`model = :spatial`): `β[1]` is `μ`, `sigma_eps` the residual SD,
and `relation` holds `κ`, `τ` and their standard errors. `y` may then have `missing` cells, or a
Boolean `mask`. `algorithm` is `:ai_reml` (the default) or `:lbfgs`; `κ_init`, `τ_init` and
`g_tol` are not used and must be left out.
"""
function fit_spde_gaussian(y::AbstractVector, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix;
        α::Integer = 2, κ_init::Union{Nothing,Real} = nothing,
        τ_init::Union{Nothing,Real} = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500, reml::Bool = false, algorithm = nothing,
        mask = nothing)

    search = _reml_controls("fit_spde_gaussian", reml, algorithm,
        (; κ_init = (κ_init, nothing), τ_init = (τ_init, nothing), g_tol = (g_tol, 1e-5)))
    if reml
        return _fit_spatial_reml("fit_spde_gaussian", reshape(y, 1, :), nodes, tris, locs;
            mask = mask === nothing ? nothing : reshape(mask, 1, :), α, diag = :common,
            coefficient_names = ["(Intercept)"], algorithm = search, iterations)
    end
    _refuse_mask_route("fit_spde_gaussian", mask)
    yv = collect(float.(y))
    # NaN or Inf in y gave loglik = -Inf, converged = false and no error. No missing-data
    # route here: refuse, as the other Gaussian-field fitters do.
    if !all(isfinite, yv)
        throw(ArgumentError("fit_spde_gaussian: y contains non-finite values at indices " *
                            "$(findall(!isfinite, yv)); this fitter takes complete finite responses"))
    end

    _spde_check_start_scale("fit_spde_gaussian", "κ_init", κ_init)
    τ_init !== nothing && _spde_check_start_scale("fit_spde_gaussian", "τ_init", τ_init)

    # Precompute the mesh-dependent pieces once.
    Cdiag, G = spde_fem(nodes, tris)
    A = spde_projector(nodes, tris, locs)
    _spde_warn_absolute_kappa_tau(nodes, locs, κ_init, τ_init, "fit_spde_gaussian")
    κ0 = _spde_default_start(nodes, locs, α, κ_init, τ_init)[1]

    # Warm start on θ = [log κ, log τ, log σ², μ].
    σ20 = 0.5 * var(yv)
    σ20 = σ20 > 0 ? σ20 : 1.0
    μ0 = mean(yv)
    τ0 = _spde_tau_start(τ_init, κ0, var(yv))
    θ0 = [log(κ0), log(τ0), log(σ20), μ0]

    function negll(θ)
        κ = exp(θ[1])
        τ = exp(θ[2])
        σ2 = exp(θ[3])
        μ = θ[4]
        (isfinite(κ) && isfinite(τ) && κ > 0 && τ > 0) || return Inf
        v = try
            Q = spde_precision(Cdiag, G, κ, τ; α = α)
            -spde_gaussian_marginal_loglik(yv, A, Q, σ2; μ = μ)
        catch err
            _spde_infeasible(err) || rethrow()
            return Inf
        end
        return isfinite(v) ? v : Inf
    end

    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls,
                         Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)

    θ̂ = Optim.minimizer(res)
    κ̂ = exp(θ̂[1])
    τ̂ = exp(θ̂[2])
    σ2̂ = exp(θ̂[3])
    μ̂ = θ̂[4]

    ll, conv, it = _spde_kappa_ridge_verdict(res, θ0, κ̂, nodes, tris, "fit_spde_gaussian")
    if conv && _spde_no_field_at_start(θ̂, θ0, 1:2, ll, _spde_iid_loglik(yv .- μ̂, σ2̂))
        conv = false                       # (κ, τ) never left the no-field plateau
    end
    return SPDEGaussianFit(κ̂, τ̂, σ2̂, μ̂, ll, conv, it, nodes, tris)
end
