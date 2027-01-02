# Response families + link functions.
#
# Response families reuse Distributions.jl distribution types as markers — the
# GLM.jl convention: `family = Normal()` (Gaussian, the default) or `Binomial()`
# (binary), `Poisson()`, … The marginal log-likelihood dispatches on the family
# type via Julia multiple dispatch (Gaussian → closed-form marginal;
# non-Gaussian → Laplace), with no hardcoded family switch. GLLVModels defines only
# the link types below — Distributions provides the distributions, not the links.

abstract type Link end
"""Logit link: `g(μ) = log(μ / (1 - μ))`, inverse `g⁻¹(η) = 1 / (1 + exp(-η))`. Canonical link for `Binomial`. Conventional default (not canonical) for `Beta`."""
struct LogitLink    <: Link end
"""Probit link: `g(μ) = Φ⁻¹(μ)`, inverse `g⁻¹(η) = Φ(η)` (standard-normal CDF)."""
struct ProbitLink   <: Link end
"""Complementary log-log link: `g(μ) = log(-log(1 - μ))`, inverse `g⁻¹(η) = 1 - exp(-exp(η))`."""
struct CLogLogLink  <: Link end
"""Identity link: `g(μ) = μ`. Canonical link for `Normal`."""
struct IdentityLink <: Link end
"""Log link: `g(μ) = log(μ)`, inverse `g⁻¹(η) = exp(η)`. Canonical link for `Poisson`. Default (not canonical) for `Gamma` and `NegativeBinomial`."""
struct LogLink      <: Link end
"""Inverse link: `g(μ) = 1/μ`, inverse `g⁻¹(η) = 1/η`. A documented `gengamma` link, with the log link."""
struct InverseLink  <: Link end

"""
    linkinv(link, η) -> μ

Inverse link `g⁻¹`: map the linear predictor `η` to the mean `μ`.
Like `linkfun` and `mu_eta`, accept a link object or its lowercase R name
as a string or symbol (logit, probit, cloglog, identity, log, inverse).
"""
function linkinv(::LogitLink, η)
    # When exp(-η) overflows, the probability can still be representable. Elsewhere keep
    # the plain form: a different rounding here can change whether a fit converges.
    if η isa Real && isinf(exp(-η))
        e = exp(η)
        return e / (one(e) + e)
    end
    return inv(one(η) + exp(-η))
end
linkinv(::ProbitLink, η)   = cdf(Normal(), η)
function linkinv(::CLogLogLink, η)
    e = exp(η)
    # Avoid multiplying an infinite inner derivative by zero in ForwardDiff.
    return isinf(e) ? one(e) : -expm1(-e)
end
linkinv(::IdentityLink, η) = η
linkinv(::LogLink, η)      = exp(η)
linkinv(::InverseLink, η)  = inv(η)

"""
    mu_eta(link, η) -> dμ/dη

Derivative of the mean with respect to the linear predictor (numerically safe
at large |η|).
"""
mu_eta(::LogitLink, η)    = (e = exp(-abs(η)); e / (one(η) + e)^2)
mu_eta(::ProbitLink, η)   = pdf(Normal(), η)
function mu_eta(::CLogLogLink, η)
    # At +Inf the limiting slope is zero. Avoid Inf - Inf and overflow in AD.
    e = exp(η)
    return isinf(e) ? zero(e) : exp(η - e)
end
mu_eta(::IdentityLink, η) = one(η)
mu_eta(::LogLink, η)      = exp(η)
mu_eta(::InverseLink, η)  = -inv(η)^2

"""
    linkfun(link, μ) -> η

Link `g`: map the mean `μ` to the linear predictor `η` (used for initialisation).
"""
linkfun(::LogitLink, μ)    = log(μ / (one(μ) - μ))
linkfun(::ProbitLink, μ)   = quantile(Normal(), μ)
linkfun(::CLogLogLink, μ)  = log(-log1p(-μ))
linkfun(::IdentityLink, μ) = μ
linkfun(::LogLink, μ)      = log(μ)
linkfun(::InverseLink, μ)  = inv(μ)

# gllvmTMB R/families.R .gllvm_link accepts quoted and bare names.
# Resolve only the links implemented here. Fitters retain their own allow-lists.
function _link_from_name(name::Union{AbstractString,Symbol})
    s = String(name)
    isempty(s) && throw(ArgumentError("requires one link name"))
    s == "logit" && return LogitLink()
    s == "probit" && return ProbitLink()
    s == "cloglog" && return CLogLogLink()
    s == "identity" && return IdentityLink()
    s == "log" && return LogLink()
    s == "inverse" && return InverseLink()
    throw(ArgumentError("does not recognise link $(repr(s)). Expected logit, probit, cloglog, identity, log or inverse."))
end

linkinv(name::Union{AbstractString,Symbol}, η) = linkinv(_link_from_name(name), η)
mu_eta(name::Union{AbstractString,Symbol}, η) = mu_eta(_link_from_name(name), η)

# Give named calls a useful error outside the real domain. Keep make.link's
# infinite endpoint values and leave typed callers' error behaviour intact.
function linkfun(name::Union{AbstractString,Symbol}, μ::Real)
    link = _link_from_name(name)
    if link isa Union{LogitLink,ProbitLink,CLogLogLink} && (μ < 0 || μ > 1)
        throw(ArgumentError("$name link requires 0 ≤ μ ≤ 1, got $μ"))
    elseif link isa LogLink && μ < 0
        throw(ArgumentError("log link requires μ ≥ 0, got $μ"))
    end
    return linkfun(link, μ)
end

"""
    default_link(family) -> Link

Default link for a response family. Methods in this file:

- `Normal` → `IdentityLink` (canonical)
- `Binomial` → `LogitLink` (canonical)
- `Poisson` → `LogLink` (canonical)
- `NegativeBinomial` → `LogLink` (default; not canonical)
- `Beta` → `LogitLink` (conventional default; not a canonical-link GLM)
- `Gamma` → `LogLink` (default; not canonical)
- `Exponential` → `LogLink` (Gamma with shape one)
"""
default_link(::Normal)   = IdentityLink()
default_link(::Binomial) = LogitLink()
default_link(::Poisson)  = LogLink()
default_link(::NegativeBinomial) = LogLink()
default_link(::Beta)     = LogitLink()
default_link(::Gamma)    = LogLink()
default_link(::Exponential) = LogLink()

# Refuse unsupported links before Laplace optimisation (refs #1161).
function _check_laplace_log_link_only(link::Link, caller::AbstractString, family_label::AbstractString)
    link isa LogLink || throw(ArgumentError(
        "$caller: $family_label Laplace fitters support only LogLink; " *
        "got $(nameof(typeof(link)))."))
    return nothing
end

function _check_count_laplace_links(link::Link, caller::AbstractString, family_label::AbstractString;
        allow_identity::Bool = false, allow_inverse::Bool = false)
    link isa LogLink && return nothing
    allow_identity && link isa IdentityLink && return nothing
    allow_inverse && link isa InverseLink && return nothing
    names = ["LogLink"]
    allow_identity && push!(names, "IdentityLink")
    allow_inverse && push!(names, "InverseLink")
    throw(ArgumentError(
        "$caller: $family_label Laplace fitters support only $(join(names, ", ", " and ")); " *
        "got $(nameof(typeof(link)))."))
end

function _check_betabinomial_link(link::Link, caller::AbstractString)
    link isa Union{LogitLink, ProbitLink, CLogLogLink} || throw(ArgumentError(
        "$caller: Beta-binomial fitters support only LogitLink, ProbitLink and CLogLogLink; " *
        "got $(nameof(typeof(link)))."))
    return nothing
end
