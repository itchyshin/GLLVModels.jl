# Faithful cross-lineage coevolution — the Kronecker (matrix-normal) fitter.
#
# Unlike the Hadamard cross-kernel fit (which proves K* is necessary but recovers
# Γ only weakly from one dataset), this trait⊗species form RECOVERS the
# coevolution estimand Γ = Λ_H Λ_Pᵀ, because the trait loadings Λ are identified
# from covariation across the many species — the gllvmTMB identifiability.
#
# Model (complete data, one observation per species):
#   Y (T × n) ~ MN(μ 1ᵀ, Σ_T, K*),  Σ_T = Λ Λᵀ + σ² I_T,  Λ is T×d
#   i.e. Cov(vec Y) = K* ⊗ Σ_T, with one free mean μ_t per trait (profiled out
#   by GLS, below; the fitter no longer assumes mean zero).   K* = make_cross_kernel(A_H, A_P, W, ρ) (n×n).
# Γ = (Λ Λᵀ)[1:T_H, (T_H+1):T] is the host-trait × partner-trait block.
#
# Marginal via the Kronecker eigentrick (validated to machine precision against
# the brute-force K* ⊗ Σ_T density): eigendecompose K* = V diag(d) Vᵀ once; the
# columns of Ỹ = Y V are independent, Ỹ[:,j] ~ N(0, d_j Σ_T), so
#   −2 logL = T n log(2π) + T Σ_j log(d_j) + n logdet(Σ_T)
#             + tr(Σ_T⁻¹ Ỹ diag(1/d_j) Ỹᵀ)
# The GLS trait mean μ̂ = Y K*⁻¹ 1 / (1ᵀ K*⁻¹ 1) does not depend on Σ_T (the mean
# is μ_t 1 for every species), so the profile likelihood is this same expression
# evaluated at the centred Y − μ̂ 1ᵀ. logLik is that profiled ML value, not REML.
# Cost: one n×n eigendecomposition (constant) + a T×T cholesky per NLL eval.
#
# Complete-data slice; block-NA (host species lacking partner traits) and
# replication are deferred — see docs/dev-log/2026-06-13-coevolution-kronecker-design.md.
# Reference: Tolkoff et al. 2018 (phylogenetic factor analysis); the gllvmTMB
# cross-lineage coevolution kernel.

using LinearAlgebra

function _coevolution_kron_precompute(K_star::AbstractMatrix)
    E = eigen(Symmetric(Matrix(K_star)))
    dv = E.values
    minimum(dv) > 0 ||
        throw(ArgumentError("K_star must be positive definite (min eigenvalue $(minimum(dv)))."))
    return E.vectors, dv
end

# params = [vec(Λ) (T*d), log σ]
function _coevolution_kron_nll(params, Y, V, dv, T::Int, n::Int, d::Int)
    Λ = reshape(@view(params[1:(T * d)]), T, d)
    σ2 = exp(2 * params[T * d + 1])
    Σ_T = Λ * Λ' + σ2 * I
    # A trial point whose Σ_T has no Cholesky factor (σ² underflowed to 0, or a
    # line-search step sent Λ to Inf) is infeasible: return +Inf so the line
    # search backs off. This used to throw a raw PosDefException out of the fit.
    cholΣ = cholesky(Symmetric(Σ_T); check = false)
    issuccess(cholΣ) || return convert(eltype(params), Inf)
    Ỹ = Y * V                                   # T×n (Y, V constant data)
    quad = zero(eltype(params))
    @inbounds for j in 1:n
        yj = @view Ỹ[:, j]
        quad += dot(yj, cholΣ \ yj) / dv[j]
    end
    logdetterm = T * sum(log, dv) + n * logdet(cholΣ)
    return 0.5 * (T * n * log(2π) + logdetterm + quad)
end

"""
    fit_coevolution_gaussian(Y, K_star; d, g_tol=1e-8, iterations=1000)
        -> NamedTuple

Fit the matrix-normal cross-lineage coevolution model
`Y (T × n) ~ MN(μ 1ᵀ, Λ Λᵀ + σ² I, K_star)` by maximum likelihood, where `Y` is
`T × n` (stacked traits × stacked species, host block first), `K_star` is the
`n × n` species cross-kernel from `make_cross_kernel`, and `Λ` is the
`T × d` trait loadings. The trait means `μ` (one per row of `Y`) are free: they
are estimated by generalised least squares under `K_star` and profiled out of
the likelihood, so adding a constant to a row of `Y` changes `μ` and nothing
else. Recovers the coevolution estimand
`Γ = (Λ Λᵀ)[1:T_H, (T_H+1):T]` faithfully (the trait⊗species identifiability the
Hadamard fit lacks).

Returns a NamedTuple with `Λ` (`T × d`), `σ`, `logLik`, `converged`, and `mu`
(the length-`T` GLS trait means). `logLik` is the maximum-likelihood value with
`μ` profiled out (not REML): it is the matrix-normal log-density at the fitted
`μ`, `Λ`, `σ`. The `T` means are not counted by any parameter count here (this
fit reports none). Slice the host×partner block of `Λ Λᵀ` for `Γ`. Complete-data
only; block-NA and replication are deferred.
"""
function fit_coevolution_gaussian(Y::AbstractMatrix, K_star::AbstractMatrix;
                                  d::Integer, g_tol::Real = 1e-8,
                                  iterations::Integer = 1000)
    _refuse_na_response("fit_coevolution_gaussian", Y; nan = true)
    Missing <: eltype(Y) && (Y = Matrix{nonmissingtype(eltype(Y))}(Y))   # concrete eltype: BLAS path on Julia 1.10
    T, n = size(Y)
    (size(K_star, 1) == n && size(K_star, 2) == n) ||
        throw(ArgumentError("K_star must be n × n = $n × $n; got $(size(K_star))."))
    d ≥ 1 || throw(ArgumentError("d must be ≥ 1."))
    d ≤ T || throw(ArgumentError("d must be ≤ T = $T."))

    V, dv = _coevolution_kron_precompute(K_star)

    # GLS trait means under K*: μ̂ = Y K⁻¹ 1 / (1ᵀ K⁻¹ 1), K⁻¹ = V diag(1/d) Vᵀ. They
    # do not depend on Σ_T, so centre once and fit the zero-mean likelihood on the
    # residuals (= the profile likelihood).
    w = V * ((V' * ones(n)) ./ dv)                  # K⁻¹ 1
    μ = (Y * w) ./ sum(w)
    s2_raw = sum(abs2, (Y * V) ./ sqrt.(dv)') / (T * n)   # before centring; guard below
    Y = Y .- μ
    # warm start: trait covariance estimate S = Ỹ diag(1/d_j) Ỹᵀ / n, then PCA.
    Ỹ = Y * V
    S0 = (Ỹ * Diagonal(1 ./ dv) * Ỹ') ./ n
    # Fit in units where the kernel-whitened trait covariance has mean variance 1.
    # The start floors (1e-2, 0.1) and `g_tol` below are absolute, so on the raw
    # scale the start and the stopping rule depended on the units of `Y` and on the
    # scale of `K_star`: `0.1 .* Y` already sent the line search to a singular Σ_T
    # (PosDefException). The model is exactly equivariant (Y → cY gives μ → cμ, Λ → cΛ,
    # σ → cσ, logLik → logLik − T n log c), so the estimates are mapped back below.
    # The scale is that of the centred response. A response that is constant within
    # every trait leaves only rounding error after centring, hence the relative guard.
    s2 = tr(S0) / T
    (isfinite(s2) && s2 > (1e3 * eps())^2 * s2_raw) || throw(ArgumentError(
        "fit_coevolution_gaussian: Y has no variation around its trait means to fit " *
        "(kernel-whitened mean square $s2); such a response has an unbounded likelihood."))
    s = sqrt(s2)
    Y = Y ./ s
    S = Symmetric(S0 ./ s2)
    E = eigen(S)
    idx = sortperm(E.values, rev = true)
    σ0 = d < T ? sqrt(max(Statistics.mean(E.values[idx[(d + 1):end]]), 1e-2)) : 0.1
    Λ0 = E.vectors[:, idx[1:d]] .* sqrt.(max.(E.values[idx[1:d]] .- σ0^2, 1e-2))'

    params0 = vcat(vec(Λ0), log(σ0))
    nll(θ) = _coevolution_kron_nll(θ, Y, V, dv, T, n, d)
    res = Optim.optimize(nll, params0, Optim.LBFGS(),
                         Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :forward)
    θ = Optim.minimizer(res)
    Λ = s .* reshape(θ[1:(T * d)], T, d)
    σ = s * exp(θ[T * d + 1])
    _ll, _cv, _it = _fit_verdict(res)
    # `mu` is in the units of `Y` as supplied (computed before the rescaling).
    return (Λ = Λ, σ = σ, logLik = _ll - T * n * log(s), converged = _cv, mu = vec(μ))
end
