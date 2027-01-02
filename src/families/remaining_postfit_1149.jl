# Remaining post-fit generics from issue #1149 that were still MethodErrors on
# main after the earlier AIC / residual slices: QuadraticFit and MixedFamilyFit
# StatsAPI methods, residuals for COMPoissonFit / GaussianPerVarFit /
# QuadraticFit and the covariate-grouped fits, and Wald stderror / coeftable
# for COMPoissonFit, GaussianPerVarFit and GllvmSpeciesCovFit.

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

function _i1149_need_x(fit, caller::AbstractString)
    throw(ArgumentError(
        "$caller(::$(nameof(typeof(fit)))) needs the design `X` used at fit time: " *
        "$caller(fit, Y, X) or $caller(fit, Y; X = X)"))
end

function _i1149_check_residual_type(type::Symbol)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    return nothing
end

# One quadratic / mixed GLM cell. `μ` is the fitted mean (success probability
# for Binomial). Continuous families draw nothing.
function _i1149_glm_residual_cell(family, y, μ, N, d, type::Symbol, rng)
    if family isa Poisson
        type === :pearson && return (y - μ) / sqrt(μ)
        return _ds_z_discrete(Poisson(μ), y, rand(rng))
    elseif family isa Binomial
        Nt = Int(N)
        type === :pearson && return (y - Nt * μ) / sqrt(Nt * μ * (1 - μ))
        return _ds_z_discrete(Binomial(Nt, μ), y, rand(rng))
    elseif family isa NegativeBinomial
        type === :pearson && return (y - μ) / sqrt(μ + μ^2 / d)
        return _ds_z_discrete(_NB2Mean(μ, d), y, rand(rng))
    elseif family isa Gamma
        type === :pearson && return (y - μ) / sqrt(μ^2 / d)
        return _ds_z_continuous(Gamma(d, μ / d), max(float(y), 1e-300))
    elseif family isa Beta
        type === :pearson && return (y - μ) / sqrt(μ * (1 - μ) / (1 + d))
        return _ds_z_continuous(Beta(μ * d, (1 - μ) * d), clamp(float(y), 1e-12, 1 - 1e-12))
    end
    throw(ArgumentError(
        "residuals are available for Poisson, Binomial, NegativeBinomial, Gamma and Beta; " *
        "got $(nameof(typeof(family)))"))
end

# CMP pmf on 0:ymax, with the same series / cap as `compoisson_logz`.
function _compoisson_pmf_support(η::Real, ν::Real)
    logλ = float(_clamp_eta(η))
    ν = float(ν)
    logZ = compoisson_logz(logλ, ν)
    masses = Float64[]
    y = 0
    total = 0.0
    @inbounds while y < _CMP_LOGZ_CAP
        mass = exp(y * logλ - ν * loggamma(y + 1) - logZ)
        push!(masses, mass)
        total += mass
        y += 1
        mass < _CMP_LOGZ_TOL * total && y > 1 && break
    end
    return masses
end

function _compoisson_mean_var(η::Real, ν::Real)
    masses = _compoisson_pmf_support(η, ν)
    μ = 0.0
    m2 = 0.0
    @inbounds for (k, mass) in enumerate(masses)
        y = k - 1
        μ += y * mass
        m2 += y * y * mass
    end
    v = max(m2 - μ * μ, 1e-16)
    return μ, v
end

function _compoisson_cdf_bounds(y::Integer, η::Real, ν::Real)
    masses = _compoisson_pmf_support(η, ν)
    ymax = length(masses) - 1
    yy = clamp(Int(y), 0, ymax)
    lo = 0.0
    @inbounds for k in 0:(yy - 1)
        lo += masses[k + 1]
    end
    m = masses[yy + 1]
    hi = lo + m
    chi = 0.0
    @inbounds for k in (yy + 1):ymax
        chi += masses[k + 1]
    end
    clo = chi + m
    lm = yy == Int(y) ? log(max(m, floatmin(Float64))) :
         compoisson_logpdf(y, η, ν)
    return lo, hi, clo, chi, lm
end

# ---------------------------------------------------------------------------
# QuadraticFit
# ---------------------------------------------------------------------------

StatsAPI.coef(fit::QuadraticFit) = copy(fit.β)
StatsAPI.deviance(fit::QuadraticFit) = -2 * StatsAPI.loglikelihood(fit)
function StatsAPI.deviance(fit::QuadraticFit, Y::AbstractMatrix)
    size(Y, 1) == size(fit.Λ, 1) || throw(ArgumentError(
        "deviance: Y has $(size(Y, 1)) rows but the fit has $(size(fit.Λ, 1)) traits"))
    return StatsAPI.deviance(fit)
end

function StatsAPI.stderror(fit::QuadraticFit, Y::AbstractMatrix; kwargs...)
    return copy(confint(fit, Y; method = :wald, kwargs...).se)
end
StatsAPI.coeftable(fit::QuadraticFit, Y::AbstractMatrix; kwargs...) =
    coef_table(fit, Y; kwargs...)

"""
    residuals(fit::QuadraticFit, Y; type=:dunnsmyth, rng=Random.default_rng(),
              N=nothing) -> p×n matrix

Conditional residuals for a quadratic-response fit, using the same cell
formulas as the matching linear family (`PoissonFit`, `BinomialFit`, `NBFit`,
`GammaFit`, `BetaFit`) at the quadratic fitted mean from [`predict`](@ref).
`N` defaults to the trial counts stored in the fit.
"""
function residuals(fit::QuadraticFit, Y::AbstractMatrix{<:Real};
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   N::Union{Nothing, AbstractMatrix} = nothing)
    _i1149_check_residual_type(type)
    _check_trait_rows(fit, Y, "residuals")
    Nm = _quadratic_post_N(fit, Y, N)
    μ = predict(fit, Y; type = :response, N = Nm)
    d = fit.dispersion
    p, n = size(Y)
    R = Matrix{Float64}(undef, p, n)
    fam = fit.family
    @inbounds for s in 1:n, t in 1:p
        R[t, s] = _i1149_glm_residual_cell(fam, Y[t, s], μ[t, s], Nm[t, s], d, type, rng)
    end
    return R
end

# ---------------------------------------------------------------------------
# MixedFamilyFit
# ---------------------------------------------------------------------------

StatsAPI.coef(fit::MixedFamilyFit) = copy(fit.β)
StatsAPI.deviance(fit::MixedFamilyFit) = -2 * StatsAPI.loglikelihood(fit)
function StatsAPI.deviance(fit::MixedFamilyFit, Y::AbstractMatrix)
    size(Y, 1) == size(fit.Λ, 1) || throw(ArgumentError(
        "deviance: Y has $(size(Y, 1)) rows but the fit has $(size(fit.Λ, 1)) traits"))
    return StatsAPI.deviance(fit)
end

"""
    fitted(fit::MixedFamilyFit, Y; N=nothing, offset=nothing) -> p×n matrix

Response-scale conditional fitted means, the same values as
`predict(fit, Y; type = :response)`.
"""
fitted(fit::MixedFamilyFit, Y::AbstractMatrix;
       N::Union{Nothing, AbstractMatrix} = nothing, offset = nothing) =
    predict(fit, Y; type = :response, N = N, offset = offset)

function StatsAPI.stderror(fit::MixedFamilyFit, Y::AbstractMatrix; kwargs...)
    return copy(confint(fit, Y; method = :wald, kwargs...).se)
end
StatsAPI.coeftable(fit::MixedFamilyFit, Y::AbstractMatrix; kwargs...) =
    coef_table(fit, Y; kwargs...)

# ---------------------------------------------------------------------------
# COMPoissonFit residuals + Wald table
# ---------------------------------------------------------------------------

"""
    residuals(fit::COMPoissonFit, Y; type=:dunnsmyth, rng=Random.default_rng(),
              mask=nothing) -> p×n matrix

Conditional residuals for a Conway–Maxwell–Poisson fit. `:dunnsmyth` uses the
CMP CDF at the fitted rate `λ = exp(η)` and dispersion `ν`; `:pearson` uses
the series mean and variance of that distribution (`λ` is not the mean except
at `ν = 1`). Masked cells are `NaN` and consume no random draw.
"""
function residuals(fit::COMPoissonFit, Y::AbstractMatrix;
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   mask = nothing)
    _i1149_check_residual_type(type)
    _check_trait_rows(fit, Y, "residuals")
    msk = _resolve_obs_mask_cells(mask, Y)
    Ys = msk === nothing ? Y : _sanitize_unobserved(Y, msk, 0)
    η = predict(fit, Ys; type = :link, mask = msk)
    p, n = size(Y)
    R = Matrix{Float64}(undef, p, n)
    ν = fit.ν
    @inbounds for s in 1:n, t in 1:p
        if msk !== nothing && !msk[t, s]
            R[t, s] = NaN
            continue
        end
        y = Ys[t, s]
        if type === :pearson
            μ, v = _compoisson_mean_var(η[t, s], ν)
            R[t, s] = (y - μ) / sqrt(v)
        else
            lo, hi, clo, chi, lm = _compoisson_cdf_bounds(Int(y), η[t, s], ν)
            R[t, s] = _ds_z(lo, hi, clo, chi, rand(rng); lmass = lm)
        end
    end
    return R
end

function StatsAPI.stderror(fit::COMPoissonFit, Y::AbstractMatrix; kwargs...)
    return copy(confint(fit, Y; method = :wald, kwargs...).se)
end
StatsAPI.coeftable(fit::COMPoissonFit, Y::AbstractMatrix; kwargs...) =
    coef_table(fit, Y; kwargs...)

# ---------------------------------------------------------------------------
# GaussianPerVarFit residuals + Wald table
# ---------------------------------------------------------------------------

"""
    residuals(fit::GaussianPerVarFit, Y; type=:dunnsmyth, X=nothing, mask=nothing) -> p×n matrix

Conditional Gaussian residuals `(Y − μ) / φ_t` at the per-species residual SD.
For this identity-link family the Dunn–Smyth and Pearson residuals coincide.
When the fit used a design `X`, pass the same `(p, n, q)` array. Masked or
`missing` cells are `NaN`.
"""
function residuals(fit::GaussianPerVarFit, y::AbstractMatrix{<:Union{Missing, Real}};
                   type::Symbol = :dunnsmyth,
                   X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                   mask = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    μ = predict(fit, y; type = :response, X = X, mask = mask)
    msk = _resolve_obs_mask_cells(mask, y)
    p, n = size(y)
    R = Matrix{Float64}(undef, p, n)
    φ = sqrt.(fit.φ²)
    @inbounds for s in 1:n, t in 1:p
        if (msk !== nothing && !msk[t, s]) || ismissing(y[t, s])
            R[t, s] = NaN
        else
            R[t, s] = (y[t, s] - μ[t, s]) / φ[t]
        end
    end
    return R
end

function StatsAPI.stderror(fit::GaussianPerVarFit, Y::AbstractMatrix; kwargs...)
    return copy(confint(fit, Y; method = :wald, kwargs...).se)
end
StatsAPI.coeftable(fit::GaussianPerVarFit, Y::AbstractMatrix; kwargs...) =
    coef_table(fit, Y; kwargs...)

# ---------------------------------------------------------------------------
# Covariate-grouped residuals. `(fit, Y)` asks for `X`; `(fit, Y, X)` computes.
# ---------------------------------------------------------------------------

function residuals(fit::NBGroupedCovFit, Y::AbstractMatrix;
                   X = nothing, kwargs...)
    X === nothing && _i1149_need_x(fit, "residuals")
    Y isa AbstractMatrix{<:Integer} || throw(ArgumentError(
        "residuals(::NBGroupedCovFit): Y must be an integer count matrix"))
    return residuals(fit, Y, X; kwargs...)
end

function residuals(fit::BetaGroupedCovFit, Y::AbstractMatrix{<:Real},
                   X::AbstractArray{<:Real, 3};
                   type::Symbol = :dunnsmyth, mask = nothing)
    _i1149_check_residual_type(type)
    μ = predict(fit, Y, X; type = :response, mask = mask)
    cell = type === :pearson ?
        ((y, m, φ) -> (y - m) / sqrt(m * (1 - m) / (1 + φ))) :
        ((y, m, φ) -> _ds_z_continuous(Beta(m * φ, (1 - m) * φ),
                                       clamp(float(y), 1e-12, 1 - 1e-12)))
    return _grouped_glm_residuals(cell, Y, μ, fit.φ[fit.group], mask)
end
function residuals(fit::BetaGroupedCovFit, Y::AbstractMatrix{<:Real};
                   X = nothing, kwargs...)
    X === nothing && _i1149_need_x(fit, "residuals")
    return residuals(fit, Y, X; kwargs...)
end

function residuals(fit::GammaGroupedCovFit, Y::AbstractMatrix{<:Real},
                   X::AbstractArray{<:Real, 3};
                   type::Symbol = :dunnsmyth, mask = nothing)
    _i1149_check_residual_type(type)
    μ = predict(fit, Y, X; type = :response, mask = mask)
    cell = type === :pearson ?
        ((y, m, α) -> (y - m) / sqrt(m^2 / α)) :
        ((y, m, α) -> _ds_z_continuous(Gamma(α, m / α), max(float(y), 1e-300)))
    return _grouped_glm_residuals(cell, Y, μ, fit.α[fit.group], mask)
end
function residuals(fit::GammaGroupedCovFit, Y::AbstractMatrix{<:Real};
                   X = nothing, kwargs...)
    X === nothing && _i1149_need_x(fit, "residuals")
    return residuals(fit, Y, X; kwargs...)
end

"""
    residuals(fit::OrdinalPerTraitCovFit, Y, X; type=:dunnsmyth,
              rng=Random.default_rng(), mask=nothing) -> p×n matrix

Dunn–Smyth residuals for a per-trait ordinal fit with covariates, at
`η = β + Xγ + Λẑ`.
"""
function residuals(fit::OrdinalPerTraitCovFit, Y::AbstractMatrix,
                   X::AbstractArray{<:Real, 3};
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   mask = nothing)
    Y, mask = _ordinal_prepare_postfit_y(Y, mask, "residuals")
    type === :dunnsmyth ||
        throw(ArgumentError("ordinal residuals support type=:dunnsmyth only; got :$type"))
    p, n = size(Y)
    Z = getLV(fit, Y, X; rotate = false, mask = mask)
    η = fit.β .+ _build_offset(X, fit.γ) .+ fit.Λ * Z'
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if !(mask === nothing || mask[t, s])
            R[t, s] = NaN
            continue
        end
        τt = _trait_cutpoints(fit.τ, fit.C, t)
        c = Int(Y[t, s])
        Fhi = c >= fit.C[t] ? 1.0 : _ord_F(τt[c] - η[t, s], fit.link)
        Flo = c <= 1 ? 0.0 : _ord_F(τt[c - 1] - η[t, s], fit.link)
        chi = c >= fit.C[t] ? 0.0 : _ord_F(η[t, s] - τt[c], fit.link)
        clo = c <= 1 ? 1.0 : _ord_F(η[t, s] - τt[c - 1], fit.link)
        R[t, s] = _ds_z(Flo, Fhi, clo, chi, rand(rng))
    end
    return R
end
function residuals(fit::OrdinalPerTraitCovFit, Y::AbstractMatrix;
                   X = nothing, kwargs...)
    X === nothing && _i1149_need_x(fit, "residuals")
    return residuals(fit, Y, X; kwargs...)
end

function _zi_cov_residuals(π::AbstractMatrix, ηc::AbstractMatrix, Y::AbstractMatrix,
                           rng::AbstractRNG)
    p, n = size(Y)
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        πt = π[t, s]; y = Int(Y[t, s])
        d = Poisson(exp(ηc[t, s]))
        if y == 0
            lo = 0.0
            hi = πt + (1 - πt) * cdf(d, 0)
            clo = 1.0
            chi = (1 - πt) * ccdf(d, 0)
            lm = log(hi)
        else
            lo = πt + (1 - πt) * cdf(d, y - 1)
            hi = πt + (1 - πt) * cdf(d, y)
            clo = (1 - πt) * ccdf(d, y - 1)
            chi = (1 - πt) * ccdf(d, y)
            lm = log1p(-πt) + logpdf(d, y)
        end
        R[t, s] = _ds_z(lo, hi, clo, chi, rand(rng); lmass = lm)
    end
    return R
end

"""
    residuals(fit::ZIPCovFit, Y, X; rng=Random.default_rng()) -> p×n matrix

Dunn–Smyth residuals under the ZIP covariate CDF
`F(k) = π_{ts} + (1 − π_{ts}) F_Poisson(k)`, with
`logit(π) = βz + Xγz` and count mean `exp(βc + Xγc + Λc ẑ)`.
"""
function residuals(fit::ZIPCovFit, Y::AbstractMatrix{<:Real},
                   X::AbstractArray{<:Real, 3};
                   rng::AbstractRNG = Random.default_rng())
    Z = getLV(fit, Y, X; rotate = false)
    Oz = _build_offset(X, fit.γz)
    Oc = _build_offset(X, fit.γc)
    ηc = fit.βc .+ Oc .+ fit.Λc * Z'
    ηz = fit.βz .+ Oz
    π = inv.(1 .+ exp.(-ηz))
    return _zi_cov_residuals(π, ηc, Y, rng)
end
function residuals(fit::ZIPCovFit, Y::AbstractMatrix{<:Real};
                   X = nothing, kwargs...)
    X === nothing && _i1149_need_x(fit, "residuals")
    return residuals(fit, Y, X; kwargs...)
end

# ---------------------------------------------------------------------------
# GllvmSpeciesCovFit: Wald table through the existing species-cov CI entry
# ---------------------------------------------------------------------------

function _i1149_speciescov_confint(fit::GllvmSpeciesCovFit, Y, X;
                                   method::Symbol = :wald, kwargs...)
    method === :wald || throw(ArgumentError(
        "confint(::GllvmSpeciesCovFit) currently supports method = :wald only; got :$method"))
    return confint_speciescov(fit, Y, X; kwargs...)
end
function confint(fit::GllvmSpeciesCovFit, Y::AbstractMatrix,
                 X::AbstractArray{<:Real, 3}; kwargs...)
    return _i1149_speciescov_confint(fit, Y, X; kwargs...)
end
function confint(fit::GllvmSpeciesCovFit, Y::AbstractMatrix; X = nothing, kwargs...)
    X === nothing && throw(ArgumentError(
        "confint(::GllvmSpeciesCovFit) needs the design `X`: confint(fit, Y, X) or confint(fit, Y; X = X)"))
    return _i1149_speciescov_confint(fit, Y, X; kwargs...)
end

function StatsAPI.stderror(fit::GllvmSpeciesCovFit, Y::AbstractMatrix,
                           X::AbstractArray{<:Real, 3}; kwargs...)
    return copy(confint_speciescov(fit, Y, X; kwargs...).se)
end
function StatsAPI.stderror(fit::GllvmSpeciesCovFit, Y::AbstractMatrix; X = nothing, kwargs...)
    X === nothing && throw(ArgumentError(
        "stderror(::GllvmSpeciesCovFit) needs the design `X`: stderror(fit, Y, X) or stderror(fit, Y; X = X)"))
    return StatsAPI.stderror(fit, Y, X; kwargs...)
end

StatsAPI.coeftable(fit::GllvmSpeciesCovFit, Y::AbstractMatrix,
                   X::AbstractArray{<:Real, 3}; kwargs...) =
    coef_table(fit, Y; X = X, kwargs...)
function StatsAPI.coeftable(fit::GllvmSpeciesCovFit, Y::AbstractMatrix; X = nothing, kwargs...)
    X === nothing && throw(ArgumentError(
        "coeftable(::GllvmSpeciesCovFit) needs the design `X`: coeftable(fit, Y; X = X)"))
    return coef_table(fit, Y; X = X, kwargs...)
end

# coef_table forwards kwargs to confint, so X reaches the species-cov method.
