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

# Retained for the frozen R fixture's reference-formula test helpers.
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
    gengamma()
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
gengamma("inverse")
gengamma(IdentityLink())
```
"""
gengamma() = gengamma(LogLink())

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

# Stirling remainder for shape >= 16, expressed in reciprocal shape so
# the normalizer and its derivatives are defined at Q = 0.
function _gengamma_stirling(inverse_shape::T) where {T}
    coefficients = map(T, (1/12, -1/360, 1/1260, -1/1680, 1/1188))
    return inverse_shape * evalpoly(inverse_shape^2, coefficients)
end

function _gengamma_mean_shift(σ::T, Q::T, inverse_shape, mean_domain) where {T}
    if inverse_shape <= min(one(T), mean_domain) / 16
        a = σ * Q
        # Stirling difference at k(1+a) and k, after subtracting (σ/Q) log k.
        # The leading term is k * ((1+a)log1p(a) - a), with k*a^2 = σ^2.
        log_factor = log1p(a)
        leading = if abs(a) <= 1/32
            coefficients = map(T, (1/2, -1/6, 1/12, -1/20, 1/30, -1/42, 1/56, -1/72, 1/90))
            σ^2 * evalpoly(a, coefficients)
        else
            (mean_domain * log_factor - a) / inverse_shape
        end
        return leading - log_factor / 2 +
               _gengamma_stirling(inverse_shape / mean_domain) -
               _gengamma_stirling(inverse_shape)
    end
    k = inv(inverse_shape)
    h = σ / Q
    return loggamma(k * mean_domain) - loggamma(k) - h * log(k)
end

"""
    gengamma_logpdf(y, μ, σ, Q) -> Real

Log-density of one generalised-gamma observation under the Prentice (1974)
mean parameterisation: `μ = E[y] > 0`, scale `σ > 0`, shape `Q`.

Returns `NaN` when `y ≤ 0`, `μ ≤ 0`, `σ ≤ 0`, or the mean does not exist
(`1 + σ Q ≤ 0`). At `Q = 0` the density equals the lognormal limit
`log y ~ Normal(log μ − σ²/2, σ²)`. `Q = σ` is `Gamma(shape = 1/σ², scale = μ σ²)`.

Scalar inputs. Broadcast for a vector.
"""
function gengamma_logpdf(y::Real, mean::Real, sigma::Real, Q::Real)
    y, mean, sigma, Q = map(float, promote(y, mean, sigma, Q))
    T = typeof(y)
    (y > 0 && mean > 0 && sigma > 0) || return T(NaN)
    v = one(T) + sigma * Q
    v > 0 || return T(NaN)
    inverse_shape = Q^2
    shift = _gengamma_mean_shift(sigma, Q, inverse_shape, v)
    z = (log(y) - log(mean) + shift) / sigma
    isinf(z) && return T(-Inf)
    qw = Q * z
    kernel = if abs(qw) <= 1/32
        # k * (exp(qw) - 1 - qw), divided by (qw)^2 first since k*qw^2 = z^2.
        coefficients = map(T, (1/2, 1/6, 1/24, 1/120, 1/720, 1/5040, 1/40320))
        z^2 * evalpoly(qw, coefficients)
    else
        (expm1(qw) - qw) / inverse_shape
    end
    normalizer = if inverse_shape <= 1/16
        -log(T(2π)) / 2 - _gengamma_stirling(inverse_shape)
    else
        k = inv(inverse_shape)
        log(abs(Q)) + k * (log(k) - one(T)) - loggamma(k)
    end
    return normalizer - log(sigma) - log(y) - kernel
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
selected fit passes the convergence check. `iterations` sums the selected
optimiser's iteration count across traits.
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
    fit_gengamma_independent(Y; link=LogLink(), n_init=1, g_tol=1e-6, iterations=200) -> GenGammaFit

Fit an independent-trait generalised gamma: each row of `Y` (`p × n`, all
entries `> 0`) has its own mean, scale `σ`, and shape `Q`, and there is no
latent variable. The mean uses `link` (`log` by default). The optimiser runs
on `(log μ, log σ, Q)` from the start `(log(mean(y)), log(0.5), 0.5)`, which
is the start used by the R fixture. With `n_init > 1`, each trait gets
additional deterministic starts at its observed log-scale spread, alternating
between negative and positive shapes. Each trait keeps the converged result
with the highest log-likelihood, or the highest finite result if every start
fails the convergence check. `iterations` limits each optimiser call. A line
search assertion triggers a backtracking retry from the same start.

Missing values, masks, offsets, and `K > 0` are not supported. A non-positive
response throws `ArgumentError`.

```julia
Y = [1.2 0.8 1.5 0.9; 2.2 1.7 3.1 2.4]
fit_gengamma_independent(Y; n_init = 3)
```
"""
function fit_gengamma_independent(Y::AbstractMatrix{<:Real};
        link::Link = LogLink(),
        n_init::Integer = 1,
        g_tol::Real = 1e-6,
        iterations::Integer = 200)
    link isa Union{LogLink,IdentityLink,InverseLink} || throw(ArgumentError(
        "fit_gengamma_independent: link must be log, identity, or inverse " *
        "(got $(nameof(typeof(link))))"))
    p, n = size(Y)
    (p >= 1 && n >= 1) || throw(ArgumentError(
        "fit_gengamma_independent: Y must have at least one trait and one site"))
    n_init >= 1 || throw(ArgumentError(
        "fit_gengamma_independent: n_init must be at least 1; got $n_init"))
    _check_response_support(:positive, Y, nothing; caller = "fit_gengamma_independent")
    β = Vector{Float64}(undef, p)
    σ = Vector{Float64}(undef, p)
    Q = Vector{Float64}(undef, p)
    loglik = 0.0
    converged = true
    iters = 0
    options = Optim.Options(g_tol = g_tol, iterations = iterations,
                            x_abstol = 1e-12, f_reltol = 1e-14)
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
        function fit_start(start)
            res = try
                Optim.optimize(negll, start, Optim.BFGS(), options; autodiff = :finite)
            catch err
                # HagerZhang can assert on a non-finite trial derivative.
                err isa AssertionError || rethrow()
                method = Optim.BFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
                Optim.optimize(negll, start, method, options; autodiff = :finite)
            end
            θ = Optim.minimizer(res)
            # The mean exists for 1 + σ Q > 0. A stop on that edge is not interior.
            on_edge = !(1 + exp(θ[2]) * θ[3] > 1e-4)
            ll, conv, it = _fit_objective_verdict(res, negll;
                relative_gradient_tol = g_tol,
                boundary_check_available = true,
                boundary_params = on_edge ? String["Q"] : String[])
            return (; θ, ll, conv, it)
        end
        best = fit_start(θ0)
        if n_init > 1
            scale = max(std(log.(y); corrected = false), sqrt(eps(Float64)))
            logscale = log(scale)
            for s in 2:n_init
                magnitude = 0.5 * (s ÷ 2)
                # Negative shape starts stay away from the non-existent-mean boundary.
                q = iseven(s) ? -magnitude / (1 + 2 * scale * magnitude) : magnitude
                trial = fit_start([θ0[1], logscale, q])
                if isfinite(trial.ll) && (trial.conv == best.conv ? trial.ll > best.ll : trial.conv)
                    best = trial
                end
            end
        end
        θ̂ = best.θ
        μ̂ = exp(θ̂[1])
        β[t] = float(linkfun(link, μ̂))
        σ[t] = exp(θ̂[2])
        Q[t] = θ̂[3]
        loglik += best.ll
        converged &= best.conv
        iters += best.it
    end
    return GenGammaFit(β, σ, Q, link, loglik, converged, iters)
end

function fit_gengamma_independent(Y::AbstractMatrix{<:Union{Missing,Real}}; kwargs...)
    throw(ArgumentError(
        "fit_gengamma_independent: missing values are not supported in this slice; " *
        "Y must be a matrix of positive reals"))
end
