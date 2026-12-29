# Generalised gamma, first slice (scorecard row miss_family_gengamma).
#
# gllvmTMB exports `gengamma()` as a family constructor and documents the
# Prentice (1974) parameterisation: shape `gengamma_Q`, with the lognormal
# as the limit Q → 0. The multivariate fitter rejects the family (FAM-19,
# constructor-only). This slice evaluates the density and fits independent
# traits (no latent variable). The delta, mixture, and latent
# REFERENCE-FORMULA checks are test code, in test/helpers/gengamma_*.jl.
#
# Mean parameterisation. The linear predictor is the mean μ = E[y] > 0
# through the link (`log` default; also `identity` and `inverse`). Scale
# σ > 0 and shape Q are free. The mean exists only when 1 + σ Q > 0;
# otherwise the log-density is NaN. When Q = σ the law is
# Gamma(shape = 1/σ², scale = μ σ²). When Q = 0 it is
# LogNormal(log μ − σ²/2, σ).
#
# Prentice location implied by a fixed mean (k = Q⁻²):
#   location = log μ − log Γ(k + σ/Q) + log Γ(k) + log(k) · (σ/Q)
#   w = (log y − location) / σ
#   log f = log|Q| − log(σ y) + k log k − log Γ(k) + k (Q w − exp(Q w))
#
# Reference: Prentice, R.L. 1974. Biometrika 61(3): 539–544.
# The cutoff `|Q| < 1e-8` switches to the lognormal limit and is shared
# with the R fixture generator.

const _GENGAMMA_Q0 = 1e-8

"""
    GenGamma(link::Link)

Experimental marker for the generalised-gamma family (`gengamma` in
gllvmTMB). Build it with [`gengamma`](@ref). `link` maps the linear
predictor to the mean `E[y]`. Shape `Q` and scale `σ` are estimated by
[`fit_gengamma_independent`](@ref), not stored on the marker.
"""
struct GenGamma{L<:Link}
    link::L
end

"""
    gengamma(; link = "log")
    gengamma(link::Link)
    gengamma(link::AbstractString)

Family constructor matching gllvmTMB's `gengamma(link = "log")`.

The default link is `log`. Documented links are `"log"`, `"identity"`,
and `"inverse"` (or [`LogLink`](@ref), [`IdentityLink`](@ref),
[`InverseLink`](@ref)). The returned value is a [`GenGamma`](@ref).

This export is experimental. `fit_gllvm` does not fit it; use
[`fit_gengamma_independent`](@ref) for the no-latent model. Delta,
mixture, and latent checks are unexported and are not a public fit.

```julia
gengamma()
gengamma(link = "inverse")
gengamma(IdentityLink())
```
"""
function gengamma(; link = "log")
    (link isa Link || (link isa AbstractString && link in ("log", "identity", "inverse"))) ||
        throw(ArgumentError("gengamma: link must be \"log\", \"identity\", \"inverse\" or the corresponding Julia link."))
    return gengamma(link)
end

function gengamma(link::Link)
    link isa Union{LogLink,IdentityLink,InverseLink} || throw(ArgumentError(
        "gengamma: link must be log, identity, or inverse (got $(nameof(typeof(link))))"))
    return GenGamma(link)
end

function gengamma(link::AbstractString)
    key = lowercase(strip(link))
    key == "log" && return gengamma(LogLink())
    key == "identity" && return gengamma(IdentityLink())
    key == "inverse" && return gengamma(InverseLink())
    throw(ArgumentError(
        "gengamma: link must be \"log\", \"identity\", or \"inverse\" (got \"$link\")"))
end

default_link(::GenGamma) = LogLink()

function Base.show(io::IO, family::GenGamma)
    print(io, "gengamma(link = ", nameof(typeof(family.link)), "())")
end

"""
    gengamma_logpdf(y, μ, σ, Q) -> Real

Log-density of one generalised-gamma observation under the Prentice (1974)
mean parameterisation: `μ = E[y] > 0`, scale `σ > 0`, shape `Q`.

Returns `NaN` when `y ≤ 0`, `μ ≤ 0`, `σ ≤ 0`, or the mean does not exist
(`1 + σ Q ≤ 0`). `|Q| < 1e-8` uses the lognormal limit
`log y ~ Normal(log μ − σ²/2, σ²)`. `Q = σ` is `Gamma(shape = 1/σ², scale = μ σ²)`.

Scalar inputs. Broadcast for a vector.
"""
function gengamma_logpdf(y::Real, mean::Real, sigma::Real, Q::Real)
    T = promote_type(typeof(y), typeof(mean), typeof(sigma), typeof(Q))
    (y > 0 && mean > 0 && sigma > 0) || return T(NaN)
    v = one(T) + sigma * Q
    v > 0 || return T(NaN)
    if abs(Q) < _GENGAMMA_Q0
        mlog = log(mean) - sigma^2 / 2
        z = log(y) - mlog
        return -log(y) - log(sigma) - log(sqrt(2 * T(π))) - z^2 / (2 * sigma^2)
    end
    k = inv(Q^2)
    # location = log μ − logΓ(k + σ/Q) + logΓ(k) + log(k)·(σ/Q)
    log_theta = log(mean) - loggamma(k + sigma / Q) + loggamma(k)
    location = log_theta + log(k) * (sigma / Q)
    qw = Q * (log(y) - location) / sigma
    return -log(sigma * y) + log(abs(Q)) * (one(T) - 2 * k) +
           k * (qw - exp(qw)) - loggamma(k)
end

"""
    gengamma_independent_loglik(Y, η, σ, Q; link=LogLink()) -> Real

Sum of [`gengamma_logpdf`](@ref) over a `p × n` response matrix. `η` is the
link-scale intercept (scalar or length `p`); `μ = linkinv(link, η)`. `σ` and
`Q` are scalars or length `p`. A non-finite cell contributes nothing and the
function returns `NaN` if any cell is non-finite.
"""
function gengamma_independent_loglik(Y::AbstractMatrix{<:Real}, η, σ, Q;
        link::Link = LogLink())
    p, n = size(Y)
    ηv = _gengamma_per_trait(η, p, "η")
    σv = _gengamma_per_trait(σ, p, "σ")
    Qv = _gengamma_per_trait(Q, p, "Q")
    s = 0.0
    @inbounds for t in 1:p
        μ = linkinv(link, ηv[t])
        for i in 1:n
            lp = gengamma_logpdf(Y[t, i], μ, σv[t], Qv[t])
            isfinite(lp) || return oftype(s, NaN)
            s += lp
        end
    end
    return s
end

function _gengamma_per_trait(x::Real, p::Integer, name::AbstractString)
    fill(float(x), p)
end

function _gengamma_per_trait(x::AbstractVector{<:Real}, p::Integer, name::AbstractString)
    length(x) == p || throw(DimensionMismatch(
        "$name length ($(length(x))) must equal the number of traits ($p), or be a scalar"))
    collect(float.(x))
end

"""
    GenGammaFit

Independent-trait generalised-gamma fit from [`fit_gengamma_independent`](@ref).

`β` is the link-scale intercept (length `p`), `σ` the per-trait scale, `Q`
the per-trait Prentice shape. `loglik` is the sum of pointwise log-densities
(there is no latent variable). `converged` is true only when every trait's
optimiser finished and passed the shared objective verdict.
"""
struct GenGammaFit
    β::Vector{Float64}
    σ::Vector{Float64}
    Q::Vector{Float64}
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
end

function Base.show(io::IO, fit::GenGammaFit)
    p = length(fit.β)
    print(io, "GenGammaFit(p=", p, ", link=", nameof(typeof(fit.link)),
          ", loglik=", round(fit.loglik; sigdigits = 7),
          fit.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_gengamma_independent(Y; link=LogLink(), g_tol=1e-6, iterations=200) -> GenGammaFit

Fit an independent-trait generalised gamma: each row of `Y` (`p × n`, all
entries `> 0`) has its own mean, scale `σ`, and shape `Q`, and there is no
latent variable. The mean uses `link` (`log` by default). The optimiser runs
on `(log μ, log σ, Q)` from the start `(log(mean(y)), log(0.5), 0.5)`, which
is the start used by the R fixture.

Missing values, masks, offsets, and `K > 0` are not supported. A non-positive
response throws `ArgumentError`.

```julia
Y = [1.2 0.8 1.5 0.9; 2.2 1.7 3.1 2.4]
fit_gengamma_independent(Y)
```
"""
function fit_gengamma_independent(Y::AbstractMatrix{<:Real};
        link::Link = LogLink(),
        g_tol::Real = 1e-6,
        iterations::Integer = 200)
    link isa Union{LogLink,IdentityLink,InverseLink} || throw(ArgumentError(
        "fit_gengamma_independent: link must be log, identity, or inverse " *
        "(got $(nameof(typeof(link))))"))
    p, n = size(Y)
    (p >= 1 && n >= 1) || throw(ArgumentError(
        "fit_gengamma_independent: Y must have at least one trait and one site"))
    _check_response_support(:positive, Y, nothing; caller = "fit_gengamma_independent")
    β = Vector{Float64}(undef, p)
    σ = Vector{Float64}(undef, p)
    Q = Vector{Float64}(undef, p)
    loglik = 0.0
    converged = true
    iters = 0
    for t in 1:p
        y = collect(Float64.(@view Y[t, :]))
        θ0 = [log(mean(y)), log(0.5), 0.5]
        function negll(θ)
            μ = exp(θ[1])
            sig = exp(θ[2])
            q = θ[3]
            s = 0.0
            @inbounds for yi in y
                lp = gengamma_logpdf(yi, μ, sig, q)
                isfinite(lp) || return _NLL_SENTINEL
                s += lp
            end
            return -s
        end
        res = Optim.optimize(negll, θ0, Optim.BFGS(),
            Optim.Options(g_tol = g_tol, iterations = iterations,
                          x_abstol = 1e-12, f_reltol = 1e-14);
            autodiff = :finite)
        θ̂ = Optim.minimizer(res)
        # (log μ, log σ) are unconstrained. Q is free, but the mean exists
        # only for 1 + σ Q > 0; a fit that stops on that edge is not interior.
        on_edge = !(1 + exp(θ̂[2]) * θ̂[3] > 1e-4)
        ll, conv, it = _fit_objective_verdict(res, negll;
            relative_gradient_tol = g_tol,
            boundary_check_available = true,
            boundary_params = on_edge ? String["Q"] : String[])
        μ̂ = exp(θ̂[1])
        β[t] = float(linkfun(link, μ̂))
        σ[t] = exp(θ̂[2])
        Q[t] = θ̂[3]
        loglik += ll
        converged &= conv
        iters += it
    end
    return GenGammaFit(β, σ, Q, link, loglik, converged, iters)
end

function fit_gengamma_independent(Y::AbstractMatrix{<:Union{Missing,Real}}; kwargs...)
    throw(ArgumentError(
        "fit_gengamma_independent: missing values are not supported in this slice; " *
        "Y must be a matrix of positive reals"))
end
