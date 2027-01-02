# Species-specific covariate coefficients (a p×q matrix B) for the Laplace families,
# plus `Normal()`, which uses the closed-form Gaussian marginal (#2281).
#
# The shared-coefficient path (src/families/covariates.jl) puts ONE coefficient
# vector γ (length q) in front of the covariates, so every species responds to a
# given environmental gradient identically. This file relaxes that: each species t
# carries its OWN coefficient row B[t, :], so the additive offset becomes
#
#     o_{ts} = Σ_k X[t,s,k]·B[t,k]
#
# and the linear predictor is
#
#     η_{ts} = β_t + Σ_k X[t,s,k]·B[t,k] + (Λ z_s)_t .
#
# This is the species-environment interaction surface gllvmTMB exposes via its
# fourth-corner / species-specific slope terms. The shared-γ path is the special
# case B[t, :] ≡ γ for all t.
#
# Design reuse: the offset is still constant in z, so the offset-aware Laplace
# core `_marginal_loglik_offset` (src/families/covariates.jl) applies verbatim — we
# only change how the (p×n) offset matrix `O` is assembled. Every family-specific
# helper (`_cov_default_link`, `_cov_has_disp`, `_cov_disp_init`, `_cov_family`,
# `_cov_zemp`) is shared with the shared-γ fitter, and the L-BFGS driver mirrors
# `fit_gllvm_cov` exactly, differing only in the θ block that now packs the full
# `vec(B)` (length p·q) in place of γ (length q).

# Offset matrix O[t,s] = Σ_k X[t,s,k]·B[t,k] from X::(p,n,q) and B::(p×q).
# Each species t uses its own coefficient row B[t, :].
function _build_offset_species(X::AbstractArray{<:Real, 3}, B::AbstractMatrix)
    size(X, 1) == size(B, 1) ||
        throw(DimensionMismatch("X has p = $(size(X, 1)) species but B has $(size(B, 1)) rows"))
    size(X, 3) == size(B, 2) ||
        throw(DimensionMismatch("X has q = $(size(X, 3)) covariates but B has $(size(B, 2)) columns"))
    # Broadcast B::(p×q) to (p×1×q) and contract over the covariate axis.
    return dropdims(sum(X .* reshape(B, size(B, 1), 1, size(B, 2)); dims = 3); dims = 3)
end

"""
    GllvmSpeciesCovFit

Result of [`fit_gllvm_speciescov`](@ref): a GLLVM fit with **species-specific**
fixed-effect covariate coefficients. Fields: `family` (the Distributions marker),
per-species intercepts `β` (length p), the species-specific coefficient matrix `B`
(p×q, row `t` are species `t`'s slopes), loadings `Λ` (p×K), `dispersion`
(`r`/`φ`/`α`, the residual SD `σ` for `Normal` (a length-p vector with `pervar = true`),
or `NaN` when the family has none),
`link`, the maximised Laplace (`Normal`: exact) `loglik`, `converged`, and `iterations`.
"""
struct GllvmSpeciesCovFit
    family::Distribution
    β::Vector{Float64}
    B::Matrix{Float64}
    Λ::Matrix{Float64}
    dispersion::Union{Float64, Vector{Float64}}
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
end

function Base.show(io::IO, f::GllvmSpeciesCovFit)
    p, K = size(f.Λ); q = size(f.B, 2)
    print(io, "GllvmSpeciesCovFit(", nameof(typeof(f.family)), ", p=", p, ", q=", q, ", K=", K)
    if f.dispersion isa Vector
        print(io, ", disp=per-species")
    else
        isnan(f.dispersion) || print(io, ", disp=", round(f.dispersion; sigdigits = 4))
    end
    print(io, ", loglik=", round(f.loglik; sigdigits = 7), f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    getLV(fit::GllvmSpeciesCovFit, Y, X; rotate=true, N=nothing, mask=nothing) -> n×K matrix

Conditional latent scores for a species-specific covariate fit: the per-site
offset-aware Laplace mode `ẑₛ` at `η = β + Σ_k X[t,s,k]·B[t,k] + Λz`, with the
species-specific offset `O = _build_offset_species(X, B)`. `rotate=true` applies
the canonical [`rotation`](@ref).
`mask` (a p×n Bool matrix, `true` = observed; default derived from `missing` cells of `Y`)
keeps unobserved cells out of the per-site mode search, as the fitter does; `Y` may hold
`missing` (read as unobserved). With a complete `Y` and no `mask` nothing changes.
"""
function getLV(fit::GllvmSpeciesCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}, X::AbstractArray{<:Real, 3};
               rotate::Bool = true, N::Union{Nothing, AbstractMatrix} = nothing, mask = nothing)
    p, n = size(Y); K = size(fit.Λ, 2)
    Nm = N === nothing ? fill(1, p, n) : N
    gaussian = fit.family isa Normal
    fam = gaussian ? fit.family : _cov_family(fit.family, fit.dispersion)
    Y, msk = _cov_postfit_Y_mask(fam, Y, mask)
    _check_postfit_response(fit.family, Y, N, "getLV(::GllvmSpeciesCovFit)";
                            mask = msk, takes_mask = true)
    O = _build_offset_species(X, fit.B)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        η0 = fit.β .+ view(O, :, s)
        mi = msk === nothing ? nothing : view(msk, :, s)
        Z[:, s] = gaussian ?
            first(_gaussian_site(fit.Λ, fit.dispersion, view(Y, :, s) .- η0, mi)) :
            _laplace_mode_off(fam, view(Y, :, s), view(Nm, :, s), fit.Λ, η0, fit.link; mask = mi)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::GllvmSpeciesCovFit, Y, X; type=:response, N=nothing, mask=nothing) -> p×n matrix

`:link` = the linear predictor `η = β + Σ_k X[t,s,k]·B[t,k] + Λẑ`; `:response`
(= `:mean`) = the mean `μ = linkinv(link, η)`.
`mask` (a p×n Bool matrix, `true` = observed; default derived from `missing` cells of `Y`)
keeps unobserved cells out of the per-site mode search, as the fitter does; `Y` may hold
`missing` (read as unobserved). With a complete `Y` and no `mask` nothing changes. A value is returned at every cell.

For links other than the identity link, the response-scale value is computed from `η` clamped to [-30, 30]; gllvmTMB returns the unclamped inverse link, so the two differ only when |η| > 30.
"""
function predict(fit::GllvmSpeciesCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}, X::AbstractArray{<:Real, 3};
                 type::Symbol = :response, N::Union{Nothing, AbstractMatrix} = nothing, mask = nothing)
    type in (:response, :mean, :link) ||
        throw(ArgumentError("type must be :response, :mean, or :link; got :$type"))
    Z = getLV(fit, Y, X; rotate = false, N = N, mask = mask)
    O = _build_offset_species(X, fit.B)
    η = fit.β .+ O .+ fit.Λ * Z'
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(Ref(fit.link), η))
end

# Gaussian per-site quantities at residuals `r` (length p), over the cells where `obs` is
# true (`nothing` = all), with residual SD `σ` (one value, or one per species). Returns the
# latent conditional mean `z = M⁻¹Λ'Wr` and the exact marginal log-density of
# r ~ N(0, ΛΛ' + W⁻¹), with W = diag(σ⁻²) and M = I + Λ'WΛ (Woodbury, K×K).
function _gaussian_site(Λ::AbstractMatrix, σ, r::AbstractVector, obs)
    o = obs === nothing ? eachindex(r) : findall(obs)
    Λo = view(Λ, o, :); ro = view(r, o)
    σo = σ isa AbstractVector ? σ[o] : fill(σ, length(ro))
    w = inv.(σo .^ 2)
    C = cholesky(Symmetric(Λo' * (w .* Λo) + I))
    b = Λo' * (w .* ro)
    z = C \ b
    ll = -(length(ro) * log(2π) + 2 * sum(log, σo) + logdet(C) +
           dot(ro, w .* ro) - dot(b, z)) / 2
    return z, ll
end

# Post-fit accessors (mirror the covered covariate analogue GllvmCovFit in
# src/postfit.jl): `_loglik`/`_nparams` unlock the generic `aic`/`bic`, and
# `fitted` is the response-scale conditional prediction. (No `residuals`: like
# GllvmCovFit, no family-generic Dunn–Smyth residual is provided for this type.)
_loglik(fit::GllvmSpeciesCovFit) = fit.loglik

# Free parameters: β (p) + vec(B) (p·q) + Λ (modulo K(K−1)/2 rotational df) + dispersion?
function _nparams(fit::GllvmSpeciesCovFit)
    p, K = size(fit.Λ); q = size(fit.B, 2)
    return p + p * q + (p * K - div(K * (K - 1), 2)) + count(!isnan, fit.dispersion)
end

"""
    fitted(fit::GllvmSpeciesCovFit, Y, X; N=nothing, mask=nothing) -> p×n matrix of fitted means.

`mask` and `missing` cells of `Y` follow [`predict`](@ref).
"""
fitted(fit::GllvmSpeciesCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}, X::AbstractArray{<:Real, 3};
       N::Union{Nothing, AbstractMatrix} = nothing, mask = nothing) =
    predict(fit, Y, X; type = :response, N = N, mask = mask)

"""
    fit_gllvm_speciescov(Y; family, X, K, link=nothing, N=nothing, …) -> GllvmSpeciesCovFit

Fit a GLLVM with **species-specific** covariate coefficients, by L-BFGS over
`[β; vec(B); vec(Λ); (log-dispersion)]` on the offset-augmented Laplace marginal
(non-Gaussian families), where the linear predictor is
`η_{ts} = β_t + Σ_k X[t,s,k]·B[t,k] + (Λ z_s)_t`.

This generalises [`fit_gllvm_cov`](@ref): rather than one shared coefficient vector
`γ` (length q), every species `t` gets its own slope row `B[t, :]`. The shared-γ
fit is the special case where all rows of `B` are equal.

`family` is a `Distributions` marker — `Poisson()`, `NegativeBinomial()`,
`Binomial()`, `Beta()`, `Gamma()`, or `Normal()` — and dispatches the marginal (the dispersion,
where present, is jointly estimated). `X` is the `(p, n, q)` covariate array (same
contract as the Gaussian engine); `Y` is `p × n`; `N` supplies Binomial trial counts
(default all-ones). Finite-difference gradient (non-Gaussian families).

`Normal()` fits `y_ts = η_ts + ε_ts` with Gaussian `ε`, through the exact Gaussian
marginal. By default one residual SD is shared by all species (returned as
`dispersion`), as in [`fit_gaussian_gllvm`](@ref), which needs `1 ≤ K ≤ p ≤ n`.
`pervar = true` estimates one residual SD per species (`dispersion` is then a
length-p vector), as in [`fit_gaussian_pervar_gllvm`](@ref) and subject to its
bound on `K`; this is the model gllvmTMB fits for
`y ~ 0 + trait + trait:(x) + latent(1 | unit, d = K)`. The only link is
`IdentityLink()`; `N`, `newton_maxiter` and `newton_tol` are not used.

An NB2 size `r` above 1e6 is at the Poisson limit: the data show no overdispersion and the likelihood
is flat in `r`. The fit then warns and returns `converged = false`; every estimate is kept, and the
Wald standard error of `r` is `NaN`.

```julia
# Poisson abundance with one site covariate, species-specific responses:
X = reshape(repeat(temp', p), p, n, 1)            # X[t,s,1] = temp[s]
fit = fit_gllvm_speciescov(Y; family = Poisson(), X = X, K = 2)
fit.B            # p×1 matrix of per-species environmental slopes
```

Missing data: pass a `mask` (p×n Bool, `false` = unobserved) or simply include
`missing` entries in `Y` — either way the masked cells are dropped from the
marginal *and* from the warm start, so the fit depends only on the observed cells.
"""
function fit_gllvm_speciescov(Y::AbstractMatrix; family, X::AbstractArray{<:Real, 3},
        K::Integer, link::Union{Nothing, Link} = nothing,
        N::Union{Nothing, AbstractMatrix} = nothing, mask = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        pervar::Bool = false)
    p, n = size(Y)
    family isa Binomial &&
        _validate_binomial_family_trials(family, Y; N = N, mask = mask, caller = "fit_gllvm_speciescov")
    size(X, 1) == p && size(X, 2) == n ||
        throw(DimensionMismatch("X must be (p, n, q) = ($p, $n, q); got $(size(X))"))
    q = size(X, 3)
    family isa Normal && return _fit_speciescov_gaussian(family, Y, X, K, link, mask;
        pervar = pervar, g_tol = g_tol, iterations = iterations)
    pervar && throw(ArgumentError(
        "fit_gllvm_speciescov: pervar=true is only supported for family=Normal()"))
    rr = rr_theta_len(p, K)
    lk = link === nothing ? _cov_default_link(family) : link
    Nm = N === nothing ? fill(1, p, n) : N
    has_disp = _cov_has_disp(family)

    # NA handling: derive the observation mask and a sanitized response matrix.
    msk = _resolve_obs_mask(mask, Y)
    _check_finite_covariates(X, "fit_gllvm_speciescov"; obs = msk)
    _refuse_identity_link("fit_gllvm_speciescov", family, link)
    _check_family_response_support(family, Y, msk; caller = "fit_gllvm_speciescov", N = N)
    Yc = _sanitize_missing(Y, _cov_placeholder(family))

    # Warm start: link-scale row means for β, zero species-specific slopes, SVD
    # loadings — identical machinery to fit_gllvm_cov.
    Zemp = _cov_zemp(family, Yc, Nm, lk)
    _mask_warmstart!(Zemp, msk)
    β0 = vec(sum(Zemp; dims = 2)) ./ n
    Zc = Zemp .- β0
    F = svd(Zc); kk = min(K, length(F.S))
    Λ0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λ0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end

    # The search runs on a centred and scaled copy of `X` (an exact reparametrisation,
    # see `_standardise_cov_design`): on the raw scale of a covariate in large units it
    # stopped below the maximum and could still report `converged = true`.
    X_std, x_centre, x_scale = _standardise_cov_design(X, msk)
    θ0 = has_disp ? vcat(β0, zeros(p * q), pack_lambda(Λ0), log(_cov_disp_init(family))) :
                    vcat(β0, zeros(p * q), pack_lambda(Λ0))
    function negll(θ)
        β = θ[1:p]
        B = reshape(θ[(p + 1):(p + p * q)], p, q)
        Λ = unpack_lambda(θ[(p + p * q + 1):(p + p * q + rr)], p, K)
        disp = has_disp ? exp(θ[p + p * q + rr + 1]) : NaN
        O = _build_offset_species(X_std, B)
        v = try
            # Inside the `try`: exp(log-dispersion) can underflow to 0.0 (see fit_gllvm_cov).
            fam = _cov_family(family, disp)
            -_marginal_loglik_offset(fam, Yc, Nm, Λ, β, O, lk;
                                     mask = msk, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    _rescue_disp_start!(negll, θ0, has_disp, family)   # #1200
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    # Back to the scale of `X` as supplied.
    B̂ = reshape(θ̂[(p + 1):(p + p * q)], p, q) ./ reshape(x_scale, 1, q)
    β̂ = θ̂[1:p] .- vec(sum(x_centre .* B̂; dims = 2))
    Λ̂ = unpack_lambda(θ̂[(p + p * q + 1):(p + p * q + rr)], p, K)
    disp̂ = has_disp ? exp(θ̂[p + p * q + rr + 1]) : NaN
    ll, conv, iters = _fit_verdict(res)
    conv = _cov_disp_upper_verdict(conv, family, disp̂; caller = "fit_gllvm_speciescov")
    return GllvmSpeciesCovFit(family, β̂, B̂, Λ̂, disp̂, lk, ll, conv, iters)
end

# Normal(): the model is linear in (β, B), so it is the closed-form Gaussian fit on a
# block design with p trait-intercept columns followed by p columns per covariate
# (column p·k + t holds species t's values of covariate k).
function _fit_speciescov_gaussian(family, Y, X, K, link, mask; pervar, g_tol, iterations)
    link === nothing || link isa IdentityLink || throw(ArgumentError(
        "fit_gllvm_speciescov: Gaussian responses use the identity link (IdentityLink()); " *
        "got $(nameof(typeof(link)))."))
    p, n, q = size(X)
    msk = _resolve_obs_mask(mask, Y)
    _check_finite_covariates(X, "fit_gllvm_speciescov"; obs = msk)
    _check_response_support(:finite, Y, msk; caller = "fit_gllvm_speciescov")
    X_std, x_centre, x_scale = _standardise_cov_design(X, msk)
    D = zeros(p, n, p * (q + 1))
    for k in 1:q, s in 1:n, t in 1:p
        (msk === nothing || msk[t, s]) && (D[t, s, p * k + t] = X_std[t, s, k])
    end
    for s in 1:n, t in 1:p
        D[t, s, t] = 1.0
    end
    Yc = _sanitize_missing(Y, 0.0)
    if pervar
        fit = fit_gaussian_pervar_gllvm(Yc; K = K, X = D, mask = msk, g_tol = g_tol,
                                        iterations = iterations)
        coefs, Λ, σ = fit.β, fit.Λ, sqrt.(fit.φ²)
        ll, iters = fit.loglik, fit.iterations
    else
        fit = fit_gaussian_gllvm(Yc; K = K, X = D, mask = msk, g_tol = g_tol,
                                 iterations = iterations)
        coefs, Λ, σ = fit.pars.β, Matrix(fit.pars.Λ), fit.pars.σ_eps
        ll, iters = fit.logLik, fit.n_iter
    end
    B = reshape(coefs[(p + 1):end], p, q) ./ reshape(x_scale, 1, q)
    β = coefs[1:p] .- vec(sum(x_centre .* B; dims = 2))
    return GllvmSpeciesCovFit(family, β, B, Λ, σ, IdentityLink(), ll, fit.converged, iters)
end
