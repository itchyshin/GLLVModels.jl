# gllvmTMB's constructor-only families at pin 217a2e6b, R/families.R.
struct _ReferenceFamily{D}
    name::Symbol
    description::D
end

family(x::_ReferenceFamily) = x.description

function Base.show(io::IO, x::_ReferenceFamily)
    info = family(x)
    if hasproperty(info, :clean_name)
        print(io, info.clean_name)
    else
        print(io, x.name, "(link = ", repr(info.link))
        hasproperty(info, :p_extreme) && print(io, ", p_extreme = ", repr(info.p_extreme))
        print(io, ")")
    end
end

struct _ReferenceOccurrenceUnset end
const _REFERENCE_OCCURRENCE_UNSET = _ReferenceOccurrenceUnset()

const _REFERENCE_LINKS = (:log, :identity, :inverse, :logit, :probit, :cloglog,
                          :cauchit, :sqrt, Symbol("1/mu^2"))

function _reference_link(link, name)
    normalized = _delta_link_name(link)
    normalized in _REFERENCE_LINKS || throw(ArgumentError("$name does not recognise link $(repr(string(normalized)))."))
    return string(normalized)
end

function _truncated_family_link(native, name, link, rule)
    if rule === :native
        _check_family_alias_link(link, "log", LogLink, string(name))
        return native
    end
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    normalized = _reference_link(link, name)
    normalized == "log" && return native
    return _ReferenceFamily(name, (; family=string(name), link=normalized))
end

function _reference_mixture_probability(value, name)
    value === nothing && return nothing
    value isa Real && !(value isa Bool) && isfinite(value) && 0 < Float64(value) < 1 ||
        throw(ArgumentError("$name requires p_extreme to be nothing or one finite number strictly between 0 and 1."))
    return Float64(value)
end

function _reference_mixture(name, link, p_extreme)
    return _ReferenceFamily(name, (; family=string(name),
        link=_reference_link(link, name),
        p_extreme=_reference_mixture_probability(p_extreme, name)))
end

"""
    gamma_mix(; link="log", p_extreme=nothing)

Describe a two-mean Gamma mixture with shared scale. A supplied
`p_extreme` fixes the weight of the larger-mean component. Inspect
the constructor fields with `family`. The pinned multivariate fitter
refuses this descriptor, as does ordinary [`gllvm`](@ref).
"""
gamma_mix(; link="log", p_extreme=nothing) = gamma_mix(link, p_extreme)
gamma_mix(link; p_extreme=nothing) = gamma_mix(link, p_extreme)
gamma_mix(link, p_extreme) = _reference_mixture(:gamma_mix, link, p_extreme)

"""
    lognormal_mix(; link="log", p_extreme=nothing)

Describe a two-mean lognormal mixture with shared scale. `p_extreme`
is the weight of the larger-mean component. This descriptor is available
for inspection with `family`. The pinned multivariate fitter refuses it.
"""
lognormal_mix(; link="log", p_extreme=nothing) = lognormal_mix(link, p_extreme)
lognormal_mix(link; p_extreme=nothing) = lognormal_mix(link, p_extreme)
lognormal_mix(link, p_extreme) = _reference_mixture(:lognormal_mix, link, p_extreme)

"""
    nbinom2_mix(; link="log", p_extreme=nothing)

Describe two NB2 means with shared dispersion. `p_extreme` is the
weight of the larger-mean component. The pinned multivariate fitter
and ordinary [`gllvm`](@ref) refuse this descriptor.
"""
nbinom2_mix(; link="log", p_extreme=nothing) = nbinom2_mix(link, p_extreme)
nbinom2_mix(link; p_extreme=nothing) = nbinom2_mix(link, p_extreme)
nbinom2_mix(link, p_extreme) = _reference_mixture(:nbinom2_mix, link, p_extreme)

"""
    truncated_nbinom1(; link="log")

Describe an NB1 count restricted to positive values. The constructor
records the link, while the pinned inverse-link calculation uses the
exponential mean and a supplied dispersion to compute the conditional
mean. The pinned multivariate fitter and ordinary [`gllvm`](@ref) refuse
this family.
"""
truncated_nbinom1(; link="log") = truncated_nbinom1(link)
truncated_nbinom1(link) = _ReferenceFamily(:truncated_nbinom1,
    (; family="truncated_nbinom1", link=_reference_link(link, :truncated_nbinom1)))

function _reference_delta(name, amount, link1, link2;
                          type=nothing,
                          p_extreme=nothing, mixture=false, amount_component=amount)
    mode = type === nothing ? nothing : _delta_type(type)
    occurrence = link1 === _REFERENCE_OCCURRENCE_UNSET ? (mode === :poisson_link_delta ? :log : :logit) : link1
    first = _reference_link(occurrence, name)
    second = _reference_link(link2, name)
    suffix = mode === :poisson_link_delta ? ", type = 'poisson-link'" : ""
    info = (; delta=true, link=(first, second), family=("binomial", amount),
            components=("binomial", amount_component),
            clean_name="$name(link1 = '$first', link2 = '$second'$suffix)")
    mode === nothing || (info = merge(info, (; type=string(mode))))
    mixture && (info = merge(info, (; p_extreme=_reference_mixture_probability(p_extreme, name))))
    return _ReferenceFamily(name, info)
end

"""
    delta_beta(; link1="logit", link2="logit")

Describe a binomial occurrence component and a positive Beta component.
The constructor records both links. The pinned multivariate fitter and
ordinary [`gllvm`](@ref) refuse this descriptor.
"""
delta_beta(; link1="logit", link2="logit") = delta_beta(link1, link2)
delta_beta(link1; link2="logit") = delta_beta(link1, link2)
delta_beta(link1, link2) = _reference_delta(:delta_beta, "Beta", link1, link2)

"""
    delta_gamma_mix(; link1="logit", link2="log", p_extreme=nothing)

Describe binomial occurrence and a positive Gamma mixture. `p_extreme`
specifies the larger-mean weight. This constructor is available for family
inspection, and the pinned multivariate fitter refuses the model.
"""
delta_gamma_mix(; link1="logit", link2="log", p_extreme=nothing) = delta_gamma_mix(link1, link2, p_extreme)
delta_gamma_mix(link1; link2="log", p_extreme=nothing) = delta_gamma_mix(link1, link2, p_extreme)
delta_gamma_mix(link1, link2; p_extreme=nothing) = delta_gamma_mix(link1, link2, p_extreme)
delta_gamma_mix(link1, link2, p_extreme) =
    _reference_delta(:delta_gamma_mix, "gamma_mix", link1, link2; p_extreme, mixture=true)

"""
    delta_gengamma(; link1, link2="log", type="standard")

Describe binomial occurrence and a positive generalized Gamma component.
Omitting the occurrence link selects logit for the standard type and log
for `type="poisson-link"`. Both variants are constructor-only.
"""
delta_gengamma(; link1=_REFERENCE_OCCURRENCE_UNSET, link2="log", type="standard") = delta_gengamma(link1, link2, type)
delta_gengamma(link1; link2="log", type="standard") = delta_gengamma(link1, link2, type)
delta_gengamma(link1, link2; type="standard") = delta_gengamma(link1, link2, type)
delta_gengamma(link1, link2, type) =
    _reference_delta(:delta_gengamma, "gengamma", link1, link2; type=something(type, "standard"))

"""
    delta_lognormal_mix(; link1, link2="log", type="standard", p_extreme=nothing)

Describe binomial occurrence and a positive lognormal mixture with the
recorded larger-mean weight `p_extreme`. The standard type defaults to
logit occurrence, and the Poisson-link type defaults to log occurrence.
The pinned multivariate fitter refuses both variants.
"""
delta_lognormal_mix(; link1=_REFERENCE_OCCURRENCE_UNSET, link2="log", type="standard", p_extreme=nothing) =
    delta_lognormal_mix(link1, link2, type, p_extreme)
delta_lognormal_mix(link1; link2="log", type="standard", p_extreme=nothing) =
    delta_lognormal_mix(link1, link2, type, p_extreme)
delta_lognormal_mix(link1, link2; type="standard", p_extreme=nothing) =
    delta_lognormal_mix(link1, link2, type, p_extreme)
delta_lognormal_mix(link1, link2, type; p_extreme=nothing) =
    delta_lognormal_mix(link1, link2, type, p_extreme)
delta_lognormal_mix(link1, link2, type, p_extreme) =
    _reference_delta(:delta_lognormal_mix, "lognormal_mix", link1, link2;
                     type=something(type, "standard"), p_extreme, mixture=true, amount_component="lognormal")

"""
    delta_truncated_nbinom1(; link1="logit", link2="log")

Describe binomial occurrence and positive NB1 counts. The descriptor
records the two links. The pinned multivariate fitter and ordinary
[`gllvm`](@ref) refuse this family.
"""
delta_truncated_nbinom1(; link1="logit", link2="log") = delta_truncated_nbinom1(link1, link2)
delta_truncated_nbinom1(link1; link2="log") = delta_truncated_nbinom1(link1, link2)
delta_truncated_nbinom1(link1, link2) =
    _reference_delta(:delta_truncated_nbinom1, "truncated_nbinom1", link1, link2)

"""
    delta_truncated_nbinom2(; link1="logit", link2="log")

Describe binomial occurrence and positive NB2 counts. Inspect both links
with `family`. The pinned multivariate fitter and ordinary
[`gllvm`](@ref) refuse this descriptor.
"""
delta_truncated_nbinom2(; link1="logit", link2="log") = delta_truncated_nbinom2(link1, link2)
delta_truncated_nbinom2(link1; link2="log") = delta_truncated_nbinom2(link1, link2)
delta_truncated_nbinom2(link1, link2) =
    _reference_delta(:delta_truncated_nbinom2, "truncated_nbinom2", link1, link2)

_reject_constructor_only_family(family) = nothing
_reject_constructor_only_family(families::AbstractVector) =
    foreach(_reject_constructor_only_family, families)

function _reject_constructor_only_family(descriptor::_ReferenceFamily)
    info = family(descriptor)
    if descriptor.name in (:truncated_poisson, :truncated_nbinom2)
        throw(ArgumentError("$(descriptor.name): only the log link is currently supported."))
    elseif get(info, :type, "standard") != "standard"
        throw(ArgumentError("Only the standard (logit/log) Delta parameterisation is supported. The Poisson-link type is unavailable."))
    elseif get(info, :delta, false)
        throw(ArgumentError("Unsupported delta family: $(repr(join(info.family, '/')))."))
    end
    throw(ArgumentError("Unsupported family: $(repr(info.family))."))
end

_fit_gllvm(family::_ReferenceFamily, Y::AbstractMatrix; kwargs...) =
    _reject_constructor_only_family(family)

_reference_link_object(::Val{:logit}) = LogitLink()
_reference_link_object(::Val{:probit}) = ProbitLink()
_reference_link_object(::Val{:cloglog}) = CLogLogLink()
_reference_link_object(::Val{:log}) = LogLink()
_reference_link_object(::Val{:identity}) = IdentityLink()
_reference_link_object(::Val{:inverse}) = InverseLink()

_reference_forward(link, mean) = linkfun(_reference_link_object(link), mean)
_reference_forward(::Val{:sqrt}, mean) = sqrt(mean)
_reference_forward(::Val{:cauchit}, mean) = quantile(Distributions.Cauchy(), mean)
_reference_forward(::Val{Symbol("1/mu^2")}, mean) = inv(mean)^2

_reference_inverse(link, eta) = linkinv(_reference_link_object(link), eta)
_reference_inverse(::Val{:sqrt}, eta) = eta^2
_reference_inverse(::Val{:cauchit}, eta) = cdf(Distributions.Cauchy(), eta)
_reference_inverse(::Val{Symbol("1/mu^2")}, eta) = inv(sqrt(eta))

function _reference_link_component(descriptor, component)
    info = family(descriptor)
    if hasproperty(info, :delta)
        component in (1, 2) && component isa Integer && !(component isa Bool) ||
            throw(ArgumentError("Select Delta component 1 (occurrence) or 2 (positive response)."))
        return info.family[component], Val(Symbol(info.link[component]))
    end
    component === nothing || throw(ArgumentError("A one-part family takes no component selector."))
    return info.family, Val(Symbol(info.link))
end

function linkfun(descriptor::_ReferenceFamily, mean::Real; component=nothing)
    _, link = _reference_link_component(descriptor, component)
    return _reference_forward(link, mean)
end

function linkinv(descriptor::_ReferenceFamily, eta::Real; component=nothing, phi=nothing)
    name, link = _reference_link_component(descriptor, component)
    if name in ("truncated_nbinom1", "truncated_nbinom2")
        phi isa Real && !(phi isa Bool) && isfinite(phi) && phi > 0 ||
            throw(ArgumentError("Supply positive finite phi for the truncated negative binomial mean."))
        mean = exp(eta)
        log_p_zero = name == "truncated_nbinom1" ?
            -(mean / phi) * log1p(phi) : -phi * log1p(mean / phi)
        return mean / -expm1(log_p_zero)
    end
    phi === nothing || throw(ArgumentError("phi is only used for the truncated negative binomial mean."))
    if name == "truncated_poisson"
        mean = exp(eta)
        return mean / -expm1(-mean)
    end
    return _reference_inverse(link, eta)
end
