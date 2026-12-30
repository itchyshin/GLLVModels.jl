using Printf: @sprintf
import .StatsAPI: dof_residual, modelmatrix

export nbinom1, nbinom2, betabinomial, exponential, truncated_poisson, truncated_nbinom2
export censored_poisson, lognormal, student, tweedie
export delta_lognormal, delta_gamma
export hurdle_poisson, hurdle_nbinom2
export dof_residual, modelmatrix, modelframe, terms, anova

"""
    nbinom1(; link = "log")
    nbinom1(link)

Select the NB1 family with a log link for [`gllvm`](@ref). Returns the
existing `NB1()` marker. The ordinary wide fit and the wide variational
fit estimate a separate dispersion `φ` per response, with variance `μ * (1 + φ)`.
"""
nbinom1(; link = "log") = nbinom1(link)
function nbinom1(link)
    _check_family_alias_link(link, "log", LogLink, "nbinom1")
    return NB1()
end

"""
    nbinom2(; link = "log")
    nbinom2(link)

Select the NB2 family with a log link for [`gllvm`](@ref). This is the
same model marker as `GLLVModels.NegativeBinomial()`.
"""
nbinom2(; link = "log") = nbinom2(link)
function nbinom2(link)
    _check_family_alias_link(link, "log", LogLink, "nbinom2")
    return NegativeBinomial()
end

"""
    betabinomial(; link = "logit")
    betabinomial(link)

Select the beta-binomial family with a logit link for [`gllvm`](@ref).
Supply the binomial trial counts as required by the existing `BetaBinom()`
fitting route.
"""
betabinomial(; link = "logit") = betabinomial(link)
function betabinomial(link)
    _check_family_alias_link(link, "logit", LogitLink, "betabinomial")
    return BetaBinom()
end

"""
    student(; link = "identity", df = nothing)
    student(link; df = nothing)
    student(link, df)

Select the Student-t family with an identity link for [`gllvm`](@ref).
Omit `df` to estimate the degrees of freedom, or supply a finite value
greater than one to fix them. The explicit wide variational route
estimates a separate scale for each response and, when `df` is omitted,
a separate degrees-of-freedom parameter. Returns a `StudentTFamily` marker.
"""
student(; link = "identity", df = nothing) = student(link, df)
student(link; df = nothing) = student(link, df)
function student(link, df)
    _check_family_alias_link(link, "identity", IdentityLink, "student")
    df === nothing || (df isa Real && !(df isa Bool) && isfinite(df) && df > 1) ||
        throw(ArgumentError("student: df must be a finite number greater than one."))
    return StudentTFamily(df)
end

struct _WideTweedieFamily
    link::Symbol
    p::Union{Nothing,Float64}
end

"""
    tweedie(; link = "log", p = nothing)
    tweedie(link; p = nothing)
    tweedie(link, p)

Select a Tweedie compound Poisson–Gamma family for [`gllvm`](@ref).
With `integration = :va`, the log-link fit estimates one dispersion per
response. Omit `p` to estimate a separate power per response, or supply one
finite power strictly between 1 and 2 to fix it for all responses. A fixed
power outside the smooth fitting limits `1 + logistic(±12)` is moved to
the nearest limit with a warning. The constructor also records the
other link names accepted by R's family descriptor. Wide variational
fitting requires the log link.
"""
tweedie(; link = "log", p = nothing) = tweedie(link, p)
tweedie(link; p = nothing) = tweedie(link, p)
function tweedie(link, p)
    name = if link isa Union{Symbol,AbstractString}
        Symbol(link)
    elseif link isa LogLink
        :log
    elseif link isa IdentityLink
        :identity
    elseif link isa LogitLink
        :logit
    elseif link isa ProbitLink
        :probit
    elseif link isa CLogLogLink
        :cloglog
    elseif link isa InverseLink
        :inverse
    else
        nothing
    end
    name in (:log, :identity, :logit, :probit, :cloglog, :cauchit, :sqrt, Symbol("1/mu^2"), :inverse) ||
        throw(ArgumentError("tweedie: unrecognized link."))
    power = if p === nothing
        nothing
    else
        p isa Real && !(p isa Bool) && isfinite(p) && 1 < Float64(p) < 2 ||
            throw(ArgumentError("tweedie: p must be one finite number strictly between 1 and 2."))
        Float64(p)
    end
    return _WideTweedieFamily(name, power)
end

const _WideDeltaMarker = Union{DeltaLogNormal,DeltaGamma}

struct _DeltaFamilyDescriptor{F<:_WideDeltaMarker}
    family::F
    link1::Symbol
    link2::Symbol
    type::Symbol
end

function _delta_link_name(link)
    link isa Symbol && return link
    link isa AbstractString && return Symbol(link)
    link isa LogitLink && return :logit
    link isa LogLink && return :log
    link isa ProbitLink && return :probit
    link isa CLogLogLink && return :cloglog
    link isa IdentityLink && return :identity
    link isa InverseLink && return :inverse
    throw(ArgumentError("Supply a Delta link name."))
end

function _delta_type(type)
    choice = type === nothing ? "standard" : type isa Union{Symbol,AbstractString} ? string(type) : ""
    return if !isempty(choice) && startswith("standard", choice)
        :standard
    elseif !isempty(choice) && startswith("poisson-link", choice)
        :poisson_link_delta
    else
        throw(ArgumentError("Delta type must be standard or poisson-link."))
    end
end

function _delta_family_descriptor(family::_WideDeltaMarker, link1, link2, type)
    mode = _delta_type(type)
    occurrence = link1 === nothing ? (mode === :standard ? :logit : :log) : _delta_link_name(link1)
    amount = _delta_link_name(link2)
    occurrence in (:logit, :probit, :cloglog, :cauchit, :log, :identity) ||
        throw(ArgumentError("Unrecognized binomial link for Delta occurrence."))
    amount_links = family isa DeltaGamma ? (:log, :identity, :inverse) :
        (:log, :identity, :inverse, :logit, :probit, :cloglog, :cauchit, :sqrt, Symbol("1/mu^2"))
    amount in amount_links || throw(ArgumentError("Unrecognized link for the positive Delta component."))
    mode === :standard && occurrence === :logit && amount === :log && return family
    return _DeltaFamilyDescriptor(family, occurrence, amount, mode)
end

"""
    delta_lognormal(; link1 = nothing, link2 = "log", type = "standard")
    delta_lognormal(link1, link2 = "log"; type = "standard")
    delta_lognormal(link1, link2, type)

Select a Delta Lognormal family. The default returns the existing
`DeltaLogNormal()` marker with a logit occurrence link and a lognormal
positive amount. In the wide [`gllvm`](@ref) fit with `integration = :va`,
both parts use one latent predictor and each response has its own log-scale
SD. That fit requires the standard logit/log descriptor.
"""
delta_lognormal(; link1 = nothing, link2 = "log", type = "standard") =
    delta_lognormal(link1, link2, type)
delta_lognormal(link1; link2 = "log", type = "standard") = delta_lognormal(link1, link2, type)
delta_lognormal(link1, link2; type = "standard") = delta_lognormal(link1, link2, type)
delta_lognormal(link1, link2, type) = _delta_family_descriptor(DeltaLogNormal(), link1, link2, type)

"""
    delta_gamma(; link1 = nothing, link2 = "log", type = "standard")
    delta_gamma(link1, link2 = "log"; type = "standard")
    delta_gamma(link1, link2, type)

Select a Delta Gamma family. The default returns the existing
`DeltaGamma()` marker with a logit occurrence link and a log positive-mean
link. In the wide [`gllvm`](@ref) fit with `integration = :va`, both parts
use one latent predictor and the positive Gamma shape for each response
is `1 / φ²`. That fit requires the standard logit/log descriptor.
"""
delta_gamma(; link1 = nothing, link2 = "log", type = "standard") =
    delta_gamma(link1, link2, type)
delta_gamma(link1; link2 = "log", type = "standard") = delta_gamma(link1, link2, type)
delta_gamma(link1, link2; type = "standard") = delta_gamma(link1, link2, type)
delta_gamma(link1, link2, type) = _delta_family_descriptor(DeltaGamma(), link1, link2, type)

"""
    exponential()

Select the exponential family with a log mean for [`gllvm`](@ref).
Measured responses must be positive. The Gamma shape is fixed at one.
The constructor uses the same family marker as `Exponential()`.
"""
exponential() = Exponential()

"""
    truncated_poisson(; link = "log", rule = :native)
    truncated_poisson(link; rule = :native)

Select the zero-truncated Poisson family for [`gllvm`](@ref), with
support on positive counts. The log link refers to the underlying
Poisson rate. Use `predict(fit, Y; type = :mean)` for the mean of
positive counts.
Use `rule = :gllvmtmb` to inspect a non-log link accepted by the R
constructor. Fitting still requires the log link.
"""
truncated_poisson(; link = "log", rule = :native) = truncated_poisson(link; rule)
truncated_poisson(link; rule = :native) =
    _truncated_family_link(TruncatedPoisson(), :truncated_poisson, link, rule)

"""
    truncated_nbinom2(; link = "log", rule = :native)
    truncated_nbinom2(link; rule = :native)

Select the zero-truncated NB2 family for [`gllvm`](@ref), with
support on positive counts. The log link applies to the underlying
NB2 mean. The quoted wide formula estimates one dispersion per
response, as gllvmTMB does. The existing `@formula` and matrix
fitters keep their shared dispersion default. Use
`predict(fit, Y; type = :mean)` for the positive-count mean.
Use `rule = :gllvmtmb` to inspect a non-log link accepted by the R
constructor. Fitting still requires the log link.
"""
truncated_nbinom2(; link = "log", rule = :native) = truncated_nbinom2(link; rule)
truncated_nbinom2(link; rule = :native) =
    _truncated_family_link(TruncatedNegBin2(), :truncated_nbinom2, link, rule)

"""
    censored_poisson(; link = "log")
    censored_poisson(link)

Select right-censored Poisson for [`gllvm`](@ref). For long data use
`censored = :flag` to name a column of observed 0/1 indicators. The measured
column contains the exact count when the flag is 0 and the right-censoring
limit when it is 1. The quoted formula `:(cbind(count, flag) ~ 1)` fits
separate response intercepts with no latent axis.
"""
censored_poisson(; link = "log") = censored_poisson(link)
function censored_poisson(link)
    _check_family_alias_link(link, "log", LogLink, "censored_poisson")
    return CensoredPoisson()
end

"""
    lognormal(; link = "log")
    lognormal(link)

Select the one-part lognormal family for [`gllvm`](@ref). Each response
has its own intercept on the log scale, with a common log-scale residual
standard deviation. Both `responses(a, b) ~ 1` and a formula with one
loadings-only latent term are available for complete wide data.
"""
lognormal(; link = "log") = lognormal(link)
function lognormal(link)
    _check_family_alias_link(link, "log", LogLink, "lognormal")
    return Lognormal()
end

function _check_family_alias_link(link, name, link_type, family)
    (link isa link_type || link === Symbol(name) || (link isa AbstractString && link == name)) ||
        throw(ArgumentError("$family supports only the $name link."))
    return nothing
end


"""
    ordinal_probit(; link = "probit")
    ordinal_probit(link)

Select the cumulative-probit ordinal family for [`gllvm`](@ref).
Accepts `"probit"`, `:probit`, or `ProbitLink()`. The first cutpoint is
fixed at zero within each response. Use [`extract_cutpoints`](@ref)
for the likelihood fits. For a quoted wide fit selected by
`integration = :va`, pass category codes starting at one. The point
summary reports the free log spacings in response order.
"""
ordinal_probit(; link = "probit") = ordinal_probit(link)
function ordinal_probit(link)
    _check_family_alias_link(link, "probit", ProbitLink, "ordinal_probit")
    return OrdinalProbit()
end

function _ordinal_probit_options(kwargs)
    ordinal_probit(get(kwargs, :link, "probit"))
    return merge((; kwargs...), (; link = ProbitLink()))
end

struct _GaussianNamedMatrix{N,T} <: AbstractMatrix{T}
    values::Matrix{T}
    rownames::Vector{String}
    colnames::NTuple{N,String}
end

Base.size(result::_GaussianNamedMatrix) = size(result.values)
Base.getindex(result::_GaussianNamedMatrix, i::Int, j::Int) = result.values[i, j]

function _gaussian_name_index(names, label::AbstractString)
    index = findfirst(==(label), names)
    index === nothing && throw(KeyError(label))
    return index
end

Base.getindex(result::_GaussianNamedMatrix, i, j::AbstractString) =
    result.values[i, _gaussian_name_index(result.colnames, j)]
Base.getindex(result::_GaussianNamedMatrix, i::AbstractString, j) =
    result.values[_gaussian_name_index(result.rownames, i), j]
Base.getindex(result::_GaussianNamedMatrix, i::AbstractString, j::AbstractString) =
    result.values[_gaussian_name_index(result.rownames, i), _gaussian_name_index(result.colnames, j)]

struct WideGaussianFit{F,U}
    fit::F
    responses::Union{Matrix{Float64},Matrix{Union{Missing,Float64}}}
    design::Union{Nothing,Array{Float64,3}}
    traits::Vector{String}
    units::Vector{U}
    unit_key::Symbol
    report_missing::Bool
    common_unique::Bool
end

WideGaussianFit(fit, responses, design, traits, units, unit_key, report_missing) =
    WideGaussianFit(fit, responses, design, traits, units, unit_key, report_missing, false)

WideGaussianFit(fit, responses, design, traits, units) =
    WideGaussianFit(fit, responses, design, traits, units, :unit, true)

function _wide_response_term(arg, family)
    arg isa Symbol && return (; label = arg, success = arg, other = nothing, total = false)
    family isa Union{Binomial,BetaBinom,ZiBinomial} ||
        throw(ArgumentError("Use column names in responses(...). Success/failure pairs require Binomial(), betabinomial(), or zi_binomial()."))
    label = nothing
    if Meta.isexpr(arg, :kw, 2)
        label, arg = arg.args
        label isa Symbol || throw(ArgumentError("Name a binomial response with a symbol."))
        arg isa Symbol && return (; label, success = arg, other = nothing, total = false)
    end
    Meta.isexpr(arg, :call, 3) && first(arg.args) === :cbind && arg.args[2] isa Symbol ||
        throw(ArgumentError("Use cbind(successes, failures) with column names in responses(...)."))
    _, success, other = arg.args
    total = false
    if Meta.isexpr(other, :call, 3) && first(other.args) === :- &&
       other.args[2] isa Symbol && other.args[3] === success
        other = other.args[2]
        total = true
    end
    other isa Symbol ||
        throw(ArgumentError("Supply a failure column or use cbind(successes, trials - successes)."))
    return (; label = isnothing(label) ? success : label, success, other, total)
end

const _WidePositiveResponse = Union{Exponential, TruncatedPoisson, TruncatedNegBin2}

function _wide_latent_terms(formula::Expr, family; allow_retained_intercept::Bool = false,
                            allow_poisson_unique::Bool = false)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        throw(ArgumentError("gllvm expects a quoted formula, for example :(responses(a, b, c) ~ 1 + latent(1 | id))."))
    _, lhs, rhs = formula.args
    Meta.isexpr(lhs, :call) && first(lhs.args) in (:responses, :traits) ||
        throw(ArgumentError("gllvm requires responses(...) on the left-hand side for wide data."))
    responses = [_wide_response_term(arg, family) for arg in lhs.args[2:end]]
    length(responses) >= 2 && allunique(term.label for term in responses) ||
        throw(ArgumentError("responses(...) requires at least two distinct response names."))
    if rhs === 1 && (family isa Union{Normal,_WidePositiveResponse,Lognormal} ||
                     allow_retained_intercept)
        return responses, nothing, 0, false
    end
    Meta.isexpr(rhs, :call, 3) && rhs.args[1:2] == [:+, 1] ||
        throw(ArgumentError("Use an intercept and one unit-level term: 1 + latent(1 | id)."))
    term = rhs.args[3]
    Meta.isexpr(term, :call) && length(term.args) >= 2 && first(term.args) === :latent ||
        throw(ArgumentError("The quoted wide formula requires a single latent(...) term."))
    arguments = term.args[2:end]
    keywords = Any[]
    if Meta.isexpr(first(arguments), :parameters)
        append!(keywords, first(arguments).args)
        arguments = arguments[2:end]
    end
    isempty(arguments) && throw(ArgumentError("latent(...) requires a formula of the form 1 | id."))
    grouping = first(arguments)
    Meta.isexpr(grouping, :call, 3) && grouping.args[1:2] == [:|, 1] &&
        grouping.args[3] isa Symbol ||
        throw(ArgumentError("latent(...) expects a formula of the form 1 | id."))
    group = grouping.args[3]
    any(t -> group in (t.label, t.success, t.other), responses) &&
        throw(ArgumentError("The latent grouping column cannot also be a response column."))
    options = Dict{Symbol,Any}()
    for option in Iterators.flatten((keywords, arguments[2:end]))
        Meta.isexpr(option, :kw, 2) && option.args[1] in (:d, :unique) ||
            throw(ArgumentError("latent(...) supports the d and unique arguments on this route."))
        key, value = option.args
        haskey(options, key) && throw(ArgumentError("latent(...) repeats the $key argument."))
        options[key] = value
    end
    rank = get(options, :d, 1)
    rank isa Real && !(rank isa Bool) && isinteger(rank) && 1 <= rank <= length(responses) ||
        throw(ArgumentError("latent(...) needs a positive integer d no greater than the number of responses."))
    with_unique = get(options, :unique, true)
    with_unique isa Bool || throw(ArgumentError("latent(..., unique=...) must be true or false."))
    p = length(responses)
    d = Int(rank)
    if family isa Union{Poisson,Binomial,BetaBinom,NB1,NegativeBinomial,Beta,Gamma,
                        OrdinalProbit,OrdinalLogit,_WidePositiveResponse,Lognormal,_ZiTwinFamily}
        family_name = nameof(typeof(family))
        with_unique && !(family isa Poisson && allow_poisson_unique) &&
            throw(ArgumentError("The quoted wide $family_name fit requires latent(..., unique = false)."))
    elseif with_unique
        _ledermann_pervar_k_admissible(p, d) || throw(ArgumentError(
            "latent(..., unique = true) requires the Ledermann bound (p - d)^2 >= p + d; got p=$p, d=$d."))
    elseif d == p
        throw(ArgumentError("latent(..., unique = false) requires d < p to identify the shared residual variance."))
    end
    if !haskey(options, :unique)
        @warn "latent() includes a response-specific diagonal variance by default. Use unique = false for a loadings-only term." maxlog = 1
    end
    return responses, group, d, with_unique
end

function _fit_quoted_long_poisson_nested(formula, data; unit, response, trait, aghq,
                                        aghq_control, weights, offset)
    weights === nothing && offset === nothing || throw(ArgumentError(
        "Nested Poisson quadrature on long data requires unweighted counts without an offset."))
    _, lhs, rhs = formula.args
    columns = Tables.columntable(data)
    response_key = _long_column_selector(response, isnothing(trait) ? nothing : Symbol(trait),
        haskey(columns, :response) ? :response : :trait, :response, :trait)
    terms = _flatten_plus(rhs)
    latent = filter(_is_twolevel_latent, terms)
    fixed = filter(!_is_twolevel_latent, terms)
    length(latent) == 1 && length(fixed) == 2 && 0 in fixed && response_key in fixed ||
        throw(ArgumentError("Use value ~ 0 + response + latent(0 + response | unit, d=1, unique=true)."))
    args = copy(only(latent).args[2:end])
    options = !isempty(args) && Meta.isexpr(first(args), :parameters) ? popfirst!(args).args : ()
    isempty(args) && throw(ArgumentError("The nested latent term must group by the unit column."))
    bar = first(args)
    Meta.isexpr(bar, :call, 3) && first(bar.args) === :| && last(bar.args) isa Symbol &&
        bar.args[2] == Expr(:call, :+, 0, response_key) ||
        throw(ArgumentError("Use latent(0 + response | unit) for long nested Poisson quadrature."))
    group = last(bar.args)
    unit === nothing || Symbol(unit) === group ||
        throw(ArgumentError("unit must name the grouping column in latent(...)."))
    frame, measured, response_key, unit_key, _ = _known_sampling_frame(lhs, data, group, response, trait)
    Y, names, _, _ = _gaussian_unit_covariance_long(frame, measured, response_key, unit_key, :dep)
    fake_responses = Expr(:call, :responses, (gensym(:response) for _ in names)...)
    unit_term = Expr(:call, :latent, Expr(:call, :|, 1, group), options..., args[2:end]...)
    fake_wide = Expr(:call, :~, fake_responses, Expr(:call, :+, 1, unit_term))
    _, _, rank, with_unique = _wide_latent_terms(fake_wide, Poisson(); allow_poisson_unique=true)
    with_unique || throw(ArgumentError("Use unique=true for nested quadrature, or use @formula for a loadings-only fit."))
    return _fit_poisson_formula_nested(Y, rank, names; aghq, aghq_control)
end

function _fit_poisson_formula_nested(Y, rank, names; aghq, aghq_control, offset=nothing, weights=nothing)
    nodes = _aghq_request(aghq)
    rank == 1 && nodes isa Int && nodes > 1 && weights === nothing || throw(ArgumentError(
        "Nested Poisson quadrature requires d=1, an explicit AGHQ node count greater than one, and no weights."))
    return fit_poisson_nested_aghq(Y; aghq=nodes, offset, trait_names=names, aghq_control)
end

function _wide_response_columns(data, trait_names, group, unit; allow_missing::Bool = false)
    columns = Tables.columntable(data)
    if unit === nothing
        hasproperty(columns, :site) ||
            throw(ArgumentError("Supply unit with the name of the grouping column."))
        unit = :site
        @warn "Using the site column as unit. Set unit explicitly to select the grouping column." maxlog = 1
    end
    if group === nothing
        unit isa Union{Symbol,AbstractString} ||
            throw(ArgumentError("unit must name a column in the wide data."))
        group = Symbol(unit)
        group in trait_names && throw(ArgumentError("The unit column cannot also be a response column."))
    elseif !(unit === group || (unit isa AbstractString && unit == String(group)))
        throw(ArgumentError("unit must name the grouping column in latent(...)."))
    end
    all(t -> hasproperty(columns, t), [group; trait_names]) ||
        throw(ArgumentError("data is missing a column named in the formula."))
    units = getproperty(columns, group)
    !any(ismissing, units) && allunique(units) ||
        throw(ArgumentError("This gllvm route requires one row per nonmissing unit."))
    length(units) >= 2 || throw(ArgumentError("The quoted wide fit requires at least two units."))
    responses = getproperty.(Ref(columns), trait_names)
    all(col -> length(col) == length(units), responses) ||
        throw(ArgumentError("Each response column must have one value per unit."))
    valid(value) = (allow_missing && ismissing(value)) || (value isa Real && isfinite(value))
    all(col -> all(valid, col), responses) ||
        throw(ArgumentError("Use finite measured responses. Missing values require a wide family and model that support them."))
    return responses, units
end

function _wide_whole_count(value, column)
    0 <= value <= typemax(Int) && isinteger(value) ||
        throw(ArgumentError("Column `$column` must contain nonnegative whole counts representable as Int."))
    return Int(value)
end

function _wide_binomial_counts(specs, columns, n)
    Y = zeros(Int, length(specs), n)
    N = zeros(Int, size(Y))
    for (i, spec) in enumerate(specs)
        successes = columns[spec.success]
        other = isnothing(spec.other) ? nothing : columns[spec.other]
        for j in 1:n
            ismissing(successes[j]) && continue
            y = _wide_whole_count(successes[j], spec.success)
            if isnothing(other)
                y <= 1 || throw(ArgumentError("A single-trial response must contain 0 or 1."))
                trials = 1
            else
                ismissing(other[j]) && continue
                value = _wide_whole_count(other[j], spec.other)
                if spec.total
                    y <= value || throw(ArgumentError("Successes cannot exceed trials."))
                    trials = value
                else
                    value <= typemax(Int) - y ||
                        throw(ArgumentError("Successes plus failures exceed the supported trial count."))
                    trials = y + value
                end
            end
            Y[i, j] = y
            N[i, j] = trials
        end
    end
    mask = N .> 0
    return Y, N, all(mask) ? nothing : mask
end

function _wide_binomial_data(specs, data, group, unit; allow_missing::Bool=true)
    names = unique([Symbol[t.success for t in specs];
                    Symbol[t.other for t in specs if t.other !== nothing]])
    columns, units = _wide_response_columns(data, names, group, unit; allow_missing)
    Y, N, mask = _wide_binomial_counts(specs, Dict(zip(names, columns)), length(units))
    return Y, N, mask, units
end

function _wide_gaussian_responses(responses)
    T = any(col -> any(ismissing, col), responses) ? Union{Missing,Float64} : Float64
    Y = stack((convert.(T, col) for col in responses); dims = 1)
    all(value -> ismissing(value) || isfinite(value), Y) ||
        throw(ArgumentError("Measured responses must be finite on the Float64 fitting scale."))
    return Y
end

"""
    gllvm(:(cbind(count, flag) ~ 1), data; response, unit, family = censored_poisson())

Fit separate censored Poisson intercepts from long data. Use the two
columns for the count or censor limit and its 0/1 indicator.

    gllvm(formula::Expr, data; unit = nothing, family = Normal(), disp_group,
          offset = nothing, weights = nothing)

Fit a wide model with one row per unit, response-specific intercepts and a
single latent term. Supply the formula as a Julia quoted expression and
the data as a table. Supply `unit` to name the grouping column. Omission
uses a literal `site` column when present. The earlier spelling `traits(...)`
still works.

```julia
fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
            data; unit = :unit)
```

For a complete, unweighted Gaussian table, you can combine a rank-one
unit term with one or two independent cluster terms. Use
`latent(1 | unit, d = 1, unique = false)` with `indep(1 | cluster)` and
optionally `indep(1 | cluster2)`. Pass `unit`, `cluster` and, when used,
`cluster2` to name the respective columns. See the [paired grouped
Gaussian example](@ref grouped-gaussian-layouts).

For a standalone Gaussian temporal model, supply `temporal` and use a
wide formula with only the response intercepts. Each row represents one
series and occasion, with an optional replicate identifier.

```julia
fit = gllvm(:(responses(a, b, c) ~ 1), data; unit = :series,
            temporal = temporal_dep(:(1 | series); time = :occasion, structure = :ou))
```

For Gaussian responses, `latent(..., unique = true)` uses response-specific
diagonal variance and sets the observation residual SD to one thousandth of the sample SD of all
responses, floored at `1e-6`, as in gllvmTMB's one-row-per-unit model.
For `p` response columns, the rank `d` must satisfy the Ledermann bound
`(p - d)^2 >= p + d`. Use `unique = false` to fit a shared residual SD
with `d < p`. On that shared-residual Gaussian route, use `missing` for
unmeasured cells to retain their rows and exclude their values from the
likelihood. The Gaussian result retains the response labels and training
data for post-fit calls.

For an intercept-only ordinal fit, use
`gllvm(:(responses(a, b, c) ~ 1), data; unit = :unit, family = ordinal_probit())`
or select `ordinal_logit()`. Add `latent(1 | unit, d = 1, unique = false)`
for a loadings-only latent fit. The ordinary route uses Laplace
integration. Set `integration = :va` for the variational probit model.
Columns contain one-based category codes, and missing cells contribute no
likelihood. Use the original response matrix and formula column names
when requesting cutpoint standard errors.

Use `family = Poisson()` and `unique = false` for counts with a log link. This returns the same Poisson fit as the long formula route.
Set `aghq = 15` to request adaptive quadrature for that loadings-only model.
Unmeasured counts remain on its grid and are excluded from the likelihood.
For conditional predictions and residuals, pass the original
response-by-unit matrix, in the order of the selected columns and rows.
For Poisson exposure, pass the log exposure as `offset` on that same grid.
Supply `weights` as a vector with one weight per row of the wide table.
Each weight multiplies the conditional log density of every response at that
unit. Use `nobs(fit, Y)` with the original response matrix. Ordinary
likelihood criteria require unit weights.
For an ordinary unweighted count model with missing cells, pass
`missing = miss_control(response = "include")` to retain the fitted grid for
[`predict_missing`](@ref). This route also accepts an intercept-only formula.
For NB2, use `family = nbinom2()` and add `keep_data = true` to retain the
row keys. NB2 uses a separate size per response by default. Set
`disp_group = nothing` to fit one shared size. The same retention option
works with NB1, binomial and Gamma. Set `disp_group = :response` to match
the separate R Gamma shapes. A binomial pair with either component
missing contributes no likelihood and is eligible for prediction.
Use `family = Binomial()` and `unique = false` for binomial logit models.
A column supplies 0/1 measurements. For grouped counts, use
`responses(a = cbind(a_success, a_failure), b = cbind(b_success, b_trials - b_success))`.
Single-trial columns and count pairs can appear in the same formula.
Use `response_label = column` to name a single-trial column.
For post-fit methods, supply the successes as `Y` and the corresponding trial
counts as `N` in response-by-unit order. Use `mask = N .> 0` when a pair has zero
trials or a missing count, with zeros in both matrices for those cells.
Use `zi_poisson(link = "log")`, `zi_nbinom2(link = "log")`, or
`zi_binomial(link = "logit")` for complete zero-inflated panels. Supply
`latent(1 | unit, unique = false)` and a count pair for each zero-inflated
binomial response. Link symbols such as `:log` also work.
Use `family = NegativeBinomial()` and `unique = false` for NB2 counts
with a log link and one dispersion per response. Use
`family = Beta()` and `unique = false` for Beta-logit responses in the
open interval (0, 1). Use `family = Gamma()` and `unique = false` for
positive Gamma-log responses. Gamma starts with Julia's shared
dispersion. Set `disp_group = :response` for R's per-response dispersion
in the Gamma model, or `disp_group = nothing` for shared NB2 dispersion.
The legacy `:species` spelling is equivalent to `:response`.
For an intercept-only Gaussian fit, use `responses(...) ~ 1`. It fits
one intercept per response and a shared residual variance. Unmeasured
cells stay in the fitted grid and are excluded from the likelihood.

For a complete Gaussian fit with one dense-kernel term, use
`responses(...) ~ 1 + kernel_latent(group, K, d = 1)` or the long
formula `value ~ 0 + response + kernel_latent(group, K, d = 1)`.
Pass `kernel_env = (K = K,)` and `kernel_labels` in matrix order.
The unit column identifies the measured rows. The kernel grouping
column can repeat across units. Each term owns its rank and, where
available, its fixed `rho` attenuation. A bare wide predictor gets one
slope per response. Use `shared(x)` for one common slope, as in a long
formula with `x`.

For COM-Poisson counts with two named kernels on the unit column,
pass `family = COMPoisson()`, `rank_candidates`,
`rank_criterion = :blocked_cv`, and one `rank_folds` label per row.
All rows for a unit must share a fold. The refit keeps the named
log-rate coefficients and its rank-selection report in `.select_lv`.
Use `loglikelihood(fit)` and `nobs(fit)` for the fitted objective and
measured count. AIC and BIC are unavailable on this route.

For a long Gaussian table, `kernel_coef(1 + x | response, K = K)`
gives response-specific intercepts and slopes with a known kernel over
responses. Supply the matrix in `kernel_env` and its response order in
`kernel_labels`. Pass `rho` to fix attenuation or omit it to estimate
attenuation. Use `kernel_slope(x | response, K = K)` for slopes with the
supplied kernel at full strength. Numeric basis predictors can vary
between responses within a unit.

Wide `responses(...)` formulas also accept `kernel_coef`.
Supply `column_data` with one row per response, keyed by `response`,
to use response metadata in the fixed formula. For example,
`0 + pathway + pathway & x` fits an intercept and slope per pathway.
Use `column_coef(1 + x | response)` for independent response-column
coefficients. This marker fits the same covariance basis without `K`
or `rho`, on both wide and long Gaussian tables.

For related responses in a Gaussian fit, use
`phylo_coef(1 + x | response, vcv = K)` or
`animal_coef(1 + x | response, A = A)`. Supply the source in
`kernel_env`. For matrices, use `kernel_labels` to give the axis
order. For trees and pedigrees, the tip labels and individual IDs
identify the responses. A sparse phylogenetic `vcv` is a precision
matrix. Animal `Ainv` accepts dense and sparse precision matrices.
Phylogenetic strength is estimated by default. Animal strength is
fixed at `rho = 1` by default. Read both covariance factors through
`extract_Sigma(fit; level = :column_coef)`.

For Gaussian coefficients over response locations, use
`spatial_coef(1 + x | response, mesh = column_mesh)`. Build the
mesh with `make_mesh(...; id_col = "response")` and supply it in
`kernel_env`. Read the estimated range and unit-diagonal projected
covariance through `extract_Sigma(fit; level = :column_coef)`.

For slope-only Gaussian deviations in long data, use
`slope(x | response)`, `phylo_slope(x | response, vcv = K)`,
`animal_slope(x | response, A = A)` or
`spatial_slope(x | response, mesh = column_mesh)`. Put intercepts in
the fixed part of the formula. Read covariance across slope predictors
with `extract_Sigma(fit; level = :column_slope)`.

For a full Gaussian unit covariance on a complete grid, use
`dep(1 | unit)` in a wide formula or `dep(0 + response | unit)` in
a long formula with one intercept per response. Supply the positive
observation SD as `known_sigma_eps` to identify the two covariance
components. `extract_Sigma(fit)` returns the unit covariance, and
`GLLVModels.VP(fit)` reports unit and observation variance shares.

For a zero-mean Gaussian fit on complete data, use
`responses(a, b, c) ~ 0 + latent(1 | unit, d = 1, unique = false)`
or the corresponding long formula with `latent(0 + response | unit)`.
To pin loadings, supply a response-by-axis matrix as `lambda_constraint` or
`lambda_constraint = (unit = M,)`. Finite values pin loadings and
`missing` or `NaN` leaves them free. Call `loading_profile(fit)` on
the formula fit to use its retained responses and fitted labels.
Use `loading_ci(fit)` for loading intervals. With `se = false` on the
formula fit, loading profiles use the fallback grid and Wald loading
uncertainty is unavailable.

Use `integration = :va` for the explicit variational route on a
wide Gaussian, Lognormal, Gamma, Beta, Student-t, Binomial, beta-binomial,
Poisson, zero-truncated Poisson, NB2 or zero-truncated NB2 table with one or two latent variables,
`unique = false`, and at least 100 units. Binomial supports both 0/1
columns and grouped count pairs. Use `betabinomial()` with those
same trial formulas to fit a separate precision per response. A
response with only single trials keeps log precision 1, since those
trials provide no dispersion information. For Binomial responses, the
default link is logit. Pass `link = ProbitLink()` or `link = CLogLogLink()`
to select the corresponding link with Gauss–Hermite integration. The
explicit `va_eval_method = :jj` option is available for binomial logit.
Poisson, NB1 and NB2 use
nonnegative integer counts. Use `truncated_poisson()` for strictly
positive integer counts with a log link on the untruncated mean.
Use `truncated_nbinom2()` for the same positive-integer support
with a separate NB2 size for each response. Use `student()`
for a Student-t identity mean with separate scales and degrees of
freedom. Use `student(df = 4.5)` to fix the degrees of freedom.
For nonnegative real Tweedie responses, use `tweedie()` to estimate
one dispersion and power per response, or `tweedie(p = 1.55)`
to fix the power for all responses. Use `delta_lognormal()` or
`delta_gamma()` for measured zeros and positive amounts. Their wide
variational fits share one predictor across occurrence and positive amount.
Use `ordinal_probit()` with integer codes from one for response-specific
ordinal thresholds.
Gaussian and Lognormal fits estimate separate residual variances per
response and require the Ledermann bound `(p - d)^2 >= p + d`.
Gamma and Lognormal responses must be positive when measured.
The Gamma variational fit estimates a separate shape for each response.
Use `family = nbinom1()` for response-specific dispersion in the NB1 variance
`μ * (1 + φ)`. Use `family = nbinom2()` for a separate NB2 size per response.
Use `family = GLLVModels.Beta()` for Beta responses strictly between
zero and one, with a logit mean and a separate precision per response.
The variational fit accepts a vector of unit weights as an unweighted fit. Set `missing = miss_control(response = "include")`
to keep unmeasured responses and zero-trial pairs in the fitted grid.
By default, wholly unmeasured units are dropped and a remaining
incomplete grid is refused. `nobs(fit)` counts fitted grid positions and `summary(fit; format = :table).header.measured`
counts measured cells. The evidence lower bound is `fit.elbo`.
At rank two, each unit has a full variational posterior covariance.
Likelihood criteria are unavailable on this route.

With these coefficient formulas, `missing = miss_control()` drops
unobserved measurements. Use `miss_control(response = "include")`
to retain their positions and calculate conditional `fitted` values.
`modelframe` and `modelmatrix` use the observed rows in either mode.

For `exponential()`, `truncated_poisson()` and `truncated_nbinom2()`, use `responses(...) ~ 1` for
a separate intercept per response or add `latent(1 | unit, d = 1, unique = false)`
for a one-axis fit. These models allow missing responses. Both zero-truncated
count models accept an explicit `offset`. The wide NB2 model estimates one
dispersion per response. Use `disp_group = nothing` for a shared dispersion.

For replicated hurdle ranks, use `hurdle_poisson()`, `hurdle_nbinom2()`
or `BetaHurdle()` with a quoted wide formula containing
`phylo_latent(0 + response | unit, vcv = K, unique = true)` and
`latent(0 + response | unit, unique = true)`. Supply `cluster = :unit`,
`kernel_env = (; K)`, named `rank_candidates`, and `rank_criterion`.
With `rank_criterion = :blocked_cv`, pass one `rank_folds` label per row.
Inspect the selected report in `fit.select_lv`.

With `family = isdm_sources(...)`, a quoted formula fits an integrated
count and detection model from long data. The left side names the measured
value, `response` names the response label column, and `unit` names the unit
ID column. Their defaults on this route are `:response` and `:unit`.
Use `offset(log_support)` in the formula for the observation support.
The fit uses Laplace integration and drops missing measurements. Set
`integration = :laplace` or `missing = miss_control()` to state those
choices explicitly. Use `predict(fit; newdata, re_form = :zero)` for the
fixed effects plus offset. The default prediction uses fitted effects
for known units. Fit with `se = true` to retain fixed-effect covariance
and request training-row standard errors with `predict(fit; se_fit = true)`.

For a Gaussian shared slope with a missing unit-level predictor, use
`:(responses(a, b) ~ 1 + mi(x))` in wide data or
`:(value ~ 0 + response + mi(x))` in long data. Supply
`impute = @formula(x ~ 1)` and
`missing = miss_control(predictor = "model")`. This model uses separate
response intercepts, a common residual variance and no latent factors.
Call `imputed(fit)` to report the fitted values for the missing predictor.
For Gaussian or log-link Poisson known sampling covariance, include `meta_V(V)` in a
quoted formula and supply `known_V = V`. Both matrix axes follow
retained input rows in long data. Wide data use unit first and
the order in `responses(...)` within each unit.

Set `known_sigma_eps = 0` for the exact Gaussian marginal with two named
`kernel_latent(..., unique=true)` terms and response intercepts. The terms
can have different ranks. Supply one weight per input row if using
`weights`. Retained observations require weight one.
Use `kernel_env` and `kernel_labels` to align the raw kernels. Include
`meta_V(V)` when passing an additional `known_V` sampling covariance.
With `missing = miss_control(response = "include")`, supply the full
sampling covariance and keep missing response positions in training
predictions. The likelihood and model matrix use measured responses.

Fit independent Gaussian phylogenetic variances with
`phylo_indep(1 | cluster, vcv = V)` in wide data or
`phylo_indep(0 + response | cluster, vcv = V)` in long data.
Use `A` for covariance or `Ainv` for precision, with the provider bound in
`kernel_env`. See the [paired matrix example](@ref phylo-indep-matrix).
Use `phylo_dep` in the same formula positions to estimate a full response
covariance. See the [paired dependent example](@ref phylo-dep-matrix).
Supply an ultrametric Newick tree as `tree = tree` in either formula,
with the tree bound in `kernel_env`. The tip labels provide the group
order. See the [paired tree example](@ref phylo-intercept-tree).
For labelled related individuals, use `animal_indep` or `animal_dep`.
They accept `A`, `Ainv`, or a `pedigree`. See the
[paired animal example](@ref animal-intercept-matrix).
For independent phylogenetic and animal terms, set `common = true` for a
single shared response variance. The four legacy scalar and unique
relationship terms forward with a compatibility warning. See the
[paired shared-variance example](@ref relationship-intercept-aliases).
Use `phylo(1 | cluster, tree = tree)` for the shared variance in the
unified grammar. Use the response intercept bar and an explicit mode for
independent, dependent or reduced-rank covariance. See the
[paired unified formula](@ref unified-phylogenetic-formula).
Use `phylo_latent(cluster, d = 2, tree = tree)` or
`animal_latent(cluster, d = 2, A = V)` for a reduced-rank response
covariance. The default is one axis. Set `unique = true` to add a
separate variance per response. See the [paired rank example](@ref relationship-latent-rank).

Use `fitted(fit)` for conditional means on the training data. For fresh data,
pass a long table to `predict(fit, grid; format = :table)`. Use
`re_form = :zero` for fixed means. See the
[paired prediction example](@ref gaussian-source-prediction).

For complete replicated Gaussian responses, supply `unit` and `unit_obs`
and one latent term per grouping column. Pass a positive `known_sigma_eps`
to separate a known observation SD from the fitted within-unit covariance.

For complete Gaussian data with one measurement per unit and response,
use `latent(..., lv=~x)` to model the unit scores with predictors.
The default estimates response-specific unit variances. The same
formula is available for complete Poisson and NB2 counts. NB2 estimates
a separate dispersion for each response. See the
[Gaussian example](@ref gaussian-latent-predictor), the
[Poisson example](@ref poisson-latent-predictor), and the
[NB2 example](@ref nb2-latent-predictor).

For fixed-effect recorded cover with exact zeros and ones, use
`family = tab(delta)` or `family = zi_tab(delta)`. See the
[paired cover example](@ref paired-tab-cover).
"""
function gllvm(formula::Expr, data; unit = nothing, family = Normal(),
               disp_group = missing, offset = nothing, weights = nothing, response = nothing,
               kernel_env = NamedTuple(), kernel_labels = nothing, kwargs...)
    _reject_constructor_only_family(family)
    if family isa _TabFamily
        ismissing(disp_group) && isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("The cover formula requires ordinary fixed effects with response-specific precision."))
        return _tab_formula_fit(formula, data; family, response, unit, weights, offset, kwargs...)
    end
    temporal = get(kwargs, :temporal, nothing)
    if temporal !== nothing
        family isa Normal && ismissing(disp_group) && offset === nothing && weights === nothing &&
            response === nothing && isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("Wide temporal formulas require unweighted Gaussian data without offsets, kernels, or a separate response selector."))
        options = Base.structdiff((; kwargs...), NamedTuple{(:temporal,)})
        return _fit_wide_temporal(formula, data, temporal; unit, options...)
    end
    if family isa Normal && haskey(kwargs, :unit_obs) && _is_quoted_twolevel(formula)
        ismissing(disp_group) && offset === nothing &&
            weights === nothing && isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("The replicated Gaussian formula requires a Gaussian family without offsets, weights or kernels."))
        return _fit_quoted_twolevel(formula, data; unit, response, kwargs...)
    end
    if _has_quoted_lv_predictor(formula)
        family isa Union{Normal,Poisson,NegativeBinomial} && ismissing(disp_group) && offset === nothing &&
            weights === nothing && isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("The lv formula uses an ordinary unweighted Gaussian, Poisson or NB2 model."))
        all(key -> key in (:trait, :contrasts, :se, :known_sigma_eps, :iterations, :g_tol), keys(kwargs)) ||
            throw(ArgumentError("The lv formula takes response and unit selectors, contrasts, se, iterations and g_tol. Gaussian fits also take known_sigma_eps."))
        family isa Normal && return _fit_quoted_gaussian_lv(formula, data; unit, response, kwargs...)
        get(kwargs, :known_sigma_eps, nothing) === nothing ||
            throw(ArgumentError("known_sigma_eps is for Gaussian lv formulas."))
        options = Base.structdiff((;kwargs...), NamedTuple{(:known_sigma_eps,)})
        if family isa Poisson
            return _fit_quoted_poisson_lv(formula, data; unit, response, options...)
        end
        return _fit_quoted_nb2_lv(formula, data; unit, response, options...)
    end
    known_sd = get(kwargs, :known_sigma_eps, nothing)
    if known_sd isa Real && !(known_sd isa Bool) && iszero(known_sd)
        family isa Normal && ismissing(disp_group) && offset === nothing ||
            throw(ArgumentError("A zero known observation SD requires a Gaussian exact kernel pair without offsets."))
        all(key -> key in (:known_sigma_eps, :known_V, :trait, :cluster, :contrasts,
                           :integration, :estimator, :REML, :missing), keys(kwargs)) ||
            throw(ArgumentError("The exact pair takes kernel inputs, optional known_V, and Laplace ML controls."))
        options = Base.structdiff((; kwargs...), NamedTuple{(:known_sigma_eps,)})
        return _fit_quoted_exact_pair(formula, data; unit, response, kernel_env, kernel_labels, weights, options...)
    end
    if _has_known_sampling_term(formula) || get(kwargs, :known_V, nothing) !== nothing
        family isa Union{Normal,Poisson} && ismissing(disp_group) && offset === nothing && weights === nothing &&
            isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("The known_V formula requires an ordinary unweighted Gaussian or log-link Poisson model without offsets or kernels."))
        all(key -> key in (:known_V, :trait, :contrasts, :integration, :estimator, :REML, :missing), keys(kwargs)) ||
            throw(ArgumentError("The known_V formula takes only known_V, response and unit selectors, contrasts, and explicit ML controls."))
        return _fit_known_sampling_formula(formula, data; family, unit, response, kwargs...)
    end
    if family isa Normal && (get(kwargs, :lambda_constraint, nothing) !== nothing ||
                             _zero_mean_loading_term(formula) !== nothing)
        ismissing(disp_group) && offset === nothing && weights === nothing &&
            isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("The zero-mean Gaussian formula requires complete unweighted data without offsets or kernels."))
        return _fit_zero_mean_loading_formula(formula, data; unit, response, kwargs...)
    end
    phylo_pair = family isa Normal ? _quoted_phylo_indep_pair(formula) : nothing
    if phylo_pair !== nothing
        ismissing(disp_group) && offset === nothing && weights === nothing ||
            throw(ArgumentError("The paired phylogenetic formula uses unweighted Gaussian data without offsets or dispersion groups."))
        parts, independent_cluster = phylo_pair
        return _fit_quoted_single_kernel(formula.args[2], parts, data, independent_cluster;
            unit, response, kernel_env, kernel_labels, kwargs...)
    end
    diagonal_slope = family isa Normal ? _quoted_per_trait_slope_terms(formula) : nothing
    if diagonal_slope !== nothing
        ismissing(disp_group) && offset === nothing && weights === nothing &&
            isempty(kernel_env) && kernel_labels === nothing &&
            all(key -> key in (:trait, :unit_obs, :se, :iterations, :g_tol), keys(kwargs)) ||
            throw(ArgumentError("Diagonal Gaussian slopes use unweighted complete data and ML."))
        return _fit_quoted_per_trait_slope(diagonal_slope, data; unit, response, kwargs...)
    end
    if family isa Normal && _has_gaussian_unit_covariance_formula(formula, :indep)
        crossed = _wide_gaussian_cluster_terms(formula)
        if crossed !== nothing
            ismissing(disp_group) && offset === nothing && weights === nothing &&
                response === nothing && isempty(kernel_env) && kernel_labels === nothing &&
                all(key -> key in (:cluster, :cluster2), keys(kwargs)) ||
                throw(ArgumentError("The wide Gaussian unit and cluster formula requires complete unweighted data and unit and cluster column selectors."))
            return _fit_wide_gaussian_clusters(formula.args[2], crossed, data; unit, kwargs...)
        end
        ismissing(disp_group) && offset === nothing && weights === nothing &&
            isempty(kernel_env) && kernel_labels === nothing && all(==(:trait), keys(kwargs)) ||
            throw(ArgumentError("The Gaussian indep formula takes complete unweighted data and response and unit selectors."))
        return _fit_independent_gaussian_formula(formula, data; unit, response,
                                                   trait = get(kwargs, :trait, nothing))
    end
    if family isa Normal && haskey(kwargs, :known_sigma_eps) &&
       _has_gaussian_unit_covariance_formula(formula, :dep)
        ismissing(disp_group) && offset === nothing && weights === nothing &&
            isempty(kernel_env) && kernel_labels === nothing &&
            all(key -> key in (:trait, :known_sigma_eps), keys(kwargs)) ||
            throw(ArgumentError("The Gaussian dep formula takes complete unweighted data, response and unit selectors, and known_sigma_eps."))
        return _fit_known_scale_dep_formula(formula, data; unit, response,
            trait = get(kwargs, :trait, nothing), known_sigma_eps = kwargs[:known_sigma_eps])
    end
    if family isa _FormulaMultinomial
        ismissing(disp_group) && offset === nothing && isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("Fixed-effect multinomial formulas do not take offsets or covariance terms."))
        return _fit_multinomial_formula(formula, data; family, response, unit, weights, kwargs...)
    end
    if family isa COMPoisson
        ismissing(disp_group) && offset === nothing && weights === nothing && response === nothing ||
            throw(ArgumentError("COM-Poisson rank selection uses wide counts without offsets, weights or dispersion groups."))
        return _fit_compoisson_formula(formula, data; unit, kernel_env, kernel_labels, kwargs...)
    end
    if family isa _HurdleRankFamily
        ismissing(disp_group) && offset === nothing && weights === nothing && response === nothing ||
            throw(ArgumentError("hurdle rank selection uses wide responses without offsets, weights or dispersion groups"))
        return _fit_hurdle_formula(formula, data; family, unit, kernel_env, kernel_labels, kwargs...)
    end
    if family isa IsdmSources
        isempty(kernel_env) && kernel_labels === nothing && ismissing(disp_group) ||
            throw(ArgumentError("Integrated sources do not accept kernel arguments or dispersion groups."))
        offset === nothing ||
            throw(ArgumentError("Put the integrated-source offset in the formula as offset(column)."))
        integration = get(kwargs, :integration, nothing)
        (integration === nothing || integration === :laplace || isequal(integration, "laplace")) ||
            throw(ArgumentError("Integrated sources use integration = :laplace."))
        policy = get(kwargs, :missing, nothing)
        (policy === nothing || (policy isa MissControl && policy.response == "drop" &&
            policy.predictor == "fail" && policy.engine == "laplace")) ||
            throw(ArgumentError("Integrated sources currently use missing = miss_control(response = \"drop\", predictor = \"fail\")."))
        trait = get(kwargs, :trait, nothing)
        for (name, selector) in ((:response, response), (:trait, trait), (:unit, unit))
            selector isa Union{Nothing,Symbol,AbstractString} ||
                throw(ArgumentError("`$name` must name one column."))
        end
        legacy = trait === nothing ? nothing : Symbol(trait)
        response_col = _long_column_selector(response, legacy, :response, :response, :trait)
        unit_col = unit === nothing ? :unit : Symbol(unit)
        options = Base.structdiff((; kwargs...), NamedTuple{(:trait, :integration, :missing)})
        return fit_isdm_gllvm(formula, data; family, trait=response_col, unit=unit_col,
                              weights, options...)
    end
    policy = get(kwargs, :missing, nothing)
    if haskey(kwargs, :impute) || (policy isa MissControl && policy.predictor == "model")
        covariate = _quoted_phylo_impute(get(kwargs,:impute,nothing))
        if covariate !== nothing
            family isa Normal && ismissing(disp_group) && offset === nothing &&
                weights === nothing && kernel_labels === nothing ||
                throw(ArgumentError("Phylogenetic mi() requires an unweighted Gaussian formula with a labelled tree."))
            return _fit_quoted_phylo_impute(formula,data,covariate; unit,response,kernel_env,kwargs...)
        end
        family isa Normal && ismissing(disp_group) && offset === nothing && weights === nothing &&
            isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("The Gaussian mi() route does not accept offsets, weights, dispersion groups or kernels."))
        return _fit_quoted_gaussian_imputed(formula, data; unit, response, kwargs...)
    end
    _reject_zi_link_descriptor(family)
    integration = get(kwargs, :integration, nothing)
    family isa _DeltaFamilyDescriptor &&
        throw(ArgumentError("The wide Delta fit requires type = \"standard\", link1 = \"logit\" and link2 = \"log\"."))
    if integration === :va || isequal(integration, "va")
        all(key -> key in (:integration, :missing, :link, :va_eval_method), keys(kwargs)) &&
            isempty(kernel_env) && kernel_labels === nothing &&
            ismissing(disp_group) && offset === nothing && response === nothing ||
            throw(ArgumentError("the wide variational route accepts only unit, family, integration, missing, unit weights, link and va_eval_method"))
        haskey(kwargs, :link) && !(family isa Binomial) &&
            throw(ArgumentError("Use link on this route only with Binomial()."))
        return _fit_wide_variational(formula, data, unit, family, get(kwargs, :missing, miss_control()), weights;
                                     link = get(kwargs, :link, nothing),
                                     va_eval_method = get(kwargs, :va_eval_method, :auto))
    end
    family isa _WideTweedieFamily &&
        throw(ArgumentError("For a quoted wide Tweedie fit, specify integration = :va."))
    family isa _WideDeltaMarker &&
        throw(ArgumentError("For a quoted wide Delta fit, specify integration = :va."))
    if family isa Union{OrdinalProbit,OrdinalLogit}
        (integration === nothing || integration === :laplace || isequal(integration, "laplace")) &&
            response === nothing && ismissing(disp_group) && offset === nothing && weights === nothing &&
            isempty(kernel_env) && kernel_labels === nothing &&
            all(==(:integration), keys(kwargs)) ||
            throw(ArgumentError("The wide ordinal Laplace formula accepts unit, family and integration = :laplace."))
        specs, group, rank, _ = _wide_latent_terms(formula, family; allow_retained_intercept = true)
        labels = Symbol[spec.success for spec in specs]
        columns, _ = _wide_response_columns(data, labels, group, unit; allow_missing = true)
        counts = map(zip(labels, columns)) do (label, column)
            map(value -> ismissing(value) ? missing : _wide_whole_count(value, label), column)
        end
        return fit_gllvm(stack(counts; dims = 1); family, K = rank)
    end
    if Meta.isexpr(formula, :call, 3) && first(formula.args) === :~
        parts = _quoted_kernel_parts(formula.args[3])
        if parts !== nothing
            family isa Normal || throw(ArgumentError("quoted single-kernel formulas require Gaussian responses"))
            ismissing(disp_group) && offset === nothing && weights === nothing ||
                throw(ArgumentError("quoted Gaussian kernels do not take dispersion groups, offsets, or weights"))
            return _fit_quoted_single_kernel(formula.args[2], parts, data;
                                             unit, response, kernel_env, kernel_labels, kwargs...)
        end
    end
    if (family isa ZiBinomial || (family isa Binomial && get(kwargs, :keep_data, false) === true)) &&
       Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ &&
       Meta.isexpr(formula.args[2], :call) && first(formula.args[2].args) === :cbind
        ismissing(disp_group) && offset === nothing && weights === nothing &&
            isempty(kernel_env) && kernel_labels === nothing ||
            throw(ArgumentError("The long binomial count-pair formula does not take weights, offsets, dispersion groups or kernels."))
        return _fit_quoted_long_binomial(formula, data; family, response, unit, kwargs...)
    end
    retain_response = family isa _RetainedResponseFamily && get(kwargs, :keep_data, false) === true &&
                      all(key -> key in (:keep_data, :missing), keys(kwargs))
    grouped_missing_policy = family isa Union{NB1,NegativeBinomial,Beta,Gamma} && keys(kwargs) == (:missing,)
    gaussian_missing_policy = family isa Normal && keys(kwargs) == (:missing,)
    poisson_missing_policy = family isa Poisson && keys(kwargs) == (:missing,)
    poisson_quadrature = family isa Poisson && haskey(kwargs, :aghq) &&
                         all(key -> key in (:aghq, :aghq_control), keys(kwargs))
    if family isa Poisson && haskey(kwargs, :aghq) &&
       Meta.isexpr(formula, :call, 3) && formula.args[2] isa Symbol
        all(key -> key in (:aghq, :aghq_control, :trait), keys(kwargs)) &&
            isempty(kernel_env) && kernel_labels === nothing && ismissing(disp_group) ||
            throw(ArgumentError("The long nested Poisson formula uses a single latent term and explicit quadrature settings."))
        return _fit_quoted_long_poisson_nested(formula, data; unit, response,
            trait=get(kwargs, :trait, nothing), aghq=kwargs[:aghq],
            aghq_control=get(kwargs, :aghq_control, (;)), weights, offset)
    end
    isempty(kernel_env) && kernel_labels === nothing &&
        (isempty(kwargs) || grouped_missing_policy || gaussian_missing_policy ||
         poisson_missing_policy || poisson_quadrature || retain_response) ||
        throw(ArgumentError("kernel arguments and fitter options require a quoted single-kernel term"))
    retain_grouped = false
    if grouped_missing_policy
        policy = kwargs[:missing]
        policy isa MissControl && policy.response == "include" && policy.predictor == "fail" ||
            throw(ArgumentError("Use the include response policy to keep the original wide response grid."))
        retain_grouped = true
    end
    if family isa CensoredPoisson
        Meta.isexpr(formula, :call, 3) && formula.args[1] === :~ ||
            throw(ArgumentError("Use a quoted formula cbind(count, flag) ~ 1."))
        _, lhs, rhs = formula.args
        Meta.isexpr(lhs, :call, 3) && lhs.args[1] === :cbind &&
            lhs.args[2] isa Symbol && lhs.args[3] isa Symbol && rhs === 1 ||
            throw(ArgumentError("Use cbind(count, flag) ~ 1 for an intercept-only censored Poisson fit."))
        ismissing(disp_group) && weights === nothing || throw(ArgumentError(
            "The quoted censored Poisson route accepts neither disp_group nor weights."))
        _, count, flag = lhs.args
        return gllvm(StatsModels.Term(count) ~ StatsModels.ConstantTerm(1), data;
                     family, K = 0, response, unit, censored = flag, offset)
    end
    response === nothing || throw(ArgumentError("Use responses(...) to select response columns in wide data."))
    family isa Union{Normal,Poisson,Binomial,NB1,NegativeBinomial,Beta,Gamma,_WidePositiveResponse,Lognormal,_ZiTwinFamily} ||
        throw(ArgumentError("The quoted wide gllvm route supports Gaussian, Poisson, Binomial, NB1, NB2, Beta, Gamma, exponential, lognormal, zero-truncated and zero-inflated fits."))
    if !ismissing(disp_group) && !(family isa Union{NB1,NegativeBinomial,Beta,Gamma,TruncatedNegBin2})
        throw(ArgumentError("disp_group on the quoted wide route requires NB1, NB2, Beta, Gamma or zero-truncated NB2."))
    end
    disp_group === :response && (disp_group = :species)
    family isa Binomial && first(Distributions.params(family)) != 1 &&
        throw(ArgumentError("Use Binomial() and cbind(successes, failures) for grouped trials in wide data."))
    offset !== nothing && !(family isa Union{Poisson,TruncatedPoisson,TruncatedNegBin2}) &&
        throw(ArgumentError("The quoted wide route accepts offsets for Poisson, zero-truncated Poisson and zero-truncated NB2."))
    if weights !== nothing
        family isa Poisson ||
            throw(ArgumentError("The quoted wide gllvm route currently accepts weights only for Poisson."))
        weights isa AbstractVector ||
            throw(ArgumentError("Supply weights as a vector with one entry per row of the wide table."))
    end
    if poisson_missing_policy || retain_response
        (offset === nothing || family isa Poisson) || throw(ArgumentError(
            "Only retained Poisson response reports support offsets."))
        policy = get(kwargs, :missing, miss_control(response = "include"))
        report_missing = _retained_response_policy(policy)
        specs, group, rank, _ = _wide_latent_terms(formula, family; allow_retained_intercept = true)
        labels = Symbol[spec.label for spec in specs]
        unit_key = group === nothing ? Symbol(something(unit, :site)) : group
        if family isa Binomial
            counts, trials, mask, units = _wide_binomial_data(specs, data, group, unit)
            fit = fit_binomial_gllvm(counts; K = rank, N = trials, mask)
            Y = mask === nothing ? counts : ifelse.(mask, counts, missing)
            outcome = any(spec -> spec.other !== nothing, specs) ?
                      _RetainedBinomialOutcome(:successes, :failures, false) : :value
            return _RetainedResponseFit(fit, Y, collect(units), labels, unit_key,
                                        :response, nothing, report_missing, trials, outcome)
        end
        columns, units = _wide_response_columns(data, labels, group, unit; allow_missing = true)
        Y = stack(columns; dims = 1)
        offset_column = nothing
        fit = if family isa Poisson
            O, offset_column = _retained_poisson_offset(offset, Tables.columntable(data), Y)
            offset_column in (unit_key, :response, :trait, :value, Symbol(".y_wide_"), labels...) &&
                throw(ArgumentError("The offset column must be distinct from the unit and response columns."))
            if weights !== nothing
                length(weights) == length(units) || throw(ArgumentError(
                    "Supply one weight per row of the wide table."))
                all(weight -> weight isa Real && isone(weight), weights) && (weights = nothing)
            end
            fit_poisson_gllvm(Y; K = rank, weights, offset=O)
        else
            groups = _retained_dispersion_groups(family, disp_group, length(labels))
            fit_gllvm(Y; family, K = rank, disp_group = groups)
        end
        return _RetainedResponseFit(fit, Y, collect(units), labels, unit_key,
                                    :response, nothing, report_missing, nothing, :value, offset_column)
    end
    nested_poisson = poisson_quadrature && _aghq_request(kwargs[:aghq]) !== :off
    specs, group, rank, with_unique = _wide_latent_terms(formula, family;
                                                        allow_poisson_unique=nested_poisson)
    if family isa ZiBinomial
        all(t -> t.other !== nothing, specs) || throw(ArgumentError(
            "Use cbind(successes, failures) for each response in a wide zi_binomial() fit."))
        Y, trials, _, units = _wide_binomial_data(specs, data, group, unit; allow_missing=false)
        fit = fit_zi_gllvm(Y; family, K=rank, trials)
        return _zi_with_training_grid(fit, Y, [spec.label for spec in specs], units, group)
    end
    if any(t -> t.other !== nothing, specs)
        Y, N, mask, _ = _wide_binomial_data(specs, data, group, unit)
        return fit_binomial_gllvm(Y; K = rank, N, mask)
    end
    trait_names = Symbol[t.success for t in specs]
    allow_missing = (family isa Normal && (!with_unique || gaussian_missing_policy)) ||
                    family isa _WidePositiveResponse || retain_grouped ||
                    (poisson_quadrature && _aghq_request(kwargs[:aghq]) !== :off)
    responses, units = _wide_response_columns(data, trait_names, group, unit; allow_missing)
    if family isa Poisson
        if with_unique
            return _fit_poisson_formula_nested(stack(responses; dims = 1), rank, trait_names;
                aghq=kwargs[:aghq], aghq_control=get(kwargs, :aghq_control, (;)), offset, weights)
        end
        if weights !== nothing
            length(weights) == length(units) ||
                throw(ArgumentError("Supply one weight per row of the wide table."))
            # The R wide route keeps ordinary likelihood reporting for explicit unit weights.
            all(weight -> weight isa Real && isone(weight), weights) && (weights = nothing)
        end
        return fit_poisson_gllvm(stack(responses; dims = 1); K = rank, offset, weights,
                                 aghq = get(kwargs, :aghq, false),
                                 aghq_control = get(kwargs, :aghq_control, (;)))
    elseif family isa Binomial
        return fit_binomial_gllvm(stack(responses; dims = 1); K = rank)
    elseif family isa Union{NB1,NegativeBinomial,Beta,Gamma}
        groups = ismissing(disp_group) ? (family isa Gamma ? nothing : :species) : disp_group
        return fit_gllvm(stack(responses; dims = 1); family, K = rank, disp_group = groups)
    elseif family isa TruncatedNegBin2
        groups = ismissing(disp_group) ? :species : disp_group
        return fit_gllvm(stack(responses; dims = 1); family, K = rank, offset, disp_group = groups)
    elseif family isa Union{_WidePositiveResponse,Lognormal}
        return fit_gllvm(stack(responses; dims = 1); family, K = rank, offset)
    elseif family isa Union{ZiPoisson,ZiNbinom2}
        Y = stack(responses; dims = 1)
        fit = fit_zi_gllvm(Y; family, K=rank)
        return _zi_with_training_grid(fit, Y, [spec.label for spec in specs], units, group)
    end
    report_missing = !gaussian_missing_policy || _gaussian_missing_response_policy(policy)
    unit_key = unit === nothing ? :site : Symbol(unit)
    Y = _wide_gaussian_responses(responses)
    if with_unique
        measured = Missing <: eltype(Y) ? skipmissing(vec(Y)) : vec(Y)
        residual_sd = max(1e-3 * std(measured), 1e-6)
        @info "Fixing the observation residual SD because the unit-level diagonal absorbs the remaining variance." residual_sd maxlog = 1
        fit = fit_gaussian_pervar_gllvm(Y; K = rank, fixed_residual_sd = residual_sd)
        names = string.(trait_names)
        gaussian_missing_policy &&
            return WideGaussianFit(fit, Y, nothing, names, collect(units), unit_key, report_missing)
        return WideGaussianFit(fit, Y, nothing, names, collect(units))
    end
    X = _trait_intercept_design(size(Y)...)
    fit = fit_gaussian_gllvm(Y; K = rank, X)
    return WideGaussianFit(fit, Y, X, string.(trait_names), collect(units), unit_key, report_missing)
end


function _zi_with_training_grid(fit::ZiFit, Y, responses, units, unit_column;
                                is_wide=true, response_column=:response,
                                outcome_key=fit.family === :zi_binomial ?
                                    _RetainedBinomialOutcome(:successes, :failures, false) : :value)
    grid = _ZiTrainingGrid(Matrix{Float64}(Y), string.(collect(responses)),
                           string.(collect(units)), unit_column, response_column, outcome_key, is_wide)
    return ZiFit(fit.family, fit.β, fit.Λ, fit.logit_zi, fit.zi, fit.phi, fit.trials, fit.loglik,
                 fit.converged, fit.iterations, fit.min_site_eigen, fit.eigmin_floor, grid)
end


"""
    select_lv(formula::Expr, data; d_max, unit = nothing, criterion = :bic_sites,
              pd_hessian = false, exclude_nonpd = false, require_converged = false)

Compare latent ranks 1 through `d_max` in a quoted wide Gaussian formula
with `latent(..., unique = false)`. R's default BIC counts observed
response cells. Use `criterion = :bic` for that comparison. The default
counts units, as in Julia's matrix `select_lv` method. Use `criterion = :aicc`
for corrected AIC. Set `exclude_nonpd = true` to use R's Hessian
eligibility rule, which keeps ranks whose Hessian could not be evaluated.

The result uses the Julia rank table and returns the selected fit in
`.best`, retaining its training responses and unit labels for post-fit calls.

For `family = COMPoisson()`, use `ranks`, `criterion = :blocked_cv` and
`folds` with a wide formula containing two named kernels at the same unit
grouping. Supply matrices through `kernel_env` and their matrix order
through `kernel_labels` if needed. Find fold scores in `.attempts` and
the full-data refit in `.best.fit`.

For a replicated hurdle formula, use the same sources and family as in
[`gllvm`](@ref). Name the rank candidates `phy` and `tip` and pass the
criteria directly as `:aic`, `:bic`, `:bic_sites` or `:blocked_cv`.
The formula selector uses cell BIC when the criterion is omitted.
"""
function select_lv(formula::Expr, data; d_max=nothing, unit=nothing, criterion=nothing,
                   pd_hessian::Bool=false, exclude_nonpd::Bool=false, require_converged::Bool=false,
                   family=Normal(), kwargs...)
    if family isa COMPoisson
        d_max === nothing && !pd_hessian && !exclude_nonpd && !require_converged ||
            throw(ArgumentError("use named COM-Poisson ranks and blocked CV instead of Gaussian rank controls"))
        return _select_compoisson_formula(formula, data; unit, criterion, kwargs...)
    end
    if family isa _HurdleRankFamily
        d_max === nothing && !pd_hessian && !exclude_nonpd && !require_converged ||
            throw(ArgumentError("use named hurdle ranks instead of Gaussian rank controls"))
        return _select_hurdle_formula(formula, data; family, unit, criterion, kwargs...)
    end
    family isa Normal && isempty(kwargs) ||
        throw(ArgumentError("the one-source formula selector uses a Gaussian family and d_max"))
    d_max isa Integer || throw(ArgumentError("supply an integer d_max for Gaussian formula rank selection"))
    specs, group, rank, with_unique = _wide_latent_terms(formula, Normal())
    rank > 0 || throw(ArgumentError("select_lv requires a latent term in the wide formula."))
    traits = Symbol[t.success for t in specs]
    with_unique && throw(ArgumentError("This wide Gaussian rank comparison requires latent(..., unique = false)."))
    !(d_max isa Bool) && 1 <= d_max < length(traits) ||
        throw(ArgumentError("d_max must be a positive integer smaller than the number of responses."))
    responses, units = _wide_response_columns(data, traits, group, unit)
    Y = _wide_gaussian_responses(responses)
    return _select_gaussian_formula_ranks(Y, traits, units, :unit;
                                          d_max, criterion, pd_hessian, exclude_nonpd,
                                          require_converged)
end

"""
    select_lv(formula::FormulaTerm, data; d_max, response=:response, unit=:unit,
              criterion=:bic_sites, pd_hessian=false, exclude_nonpd=false,
              require_converged=false)

Compare the same Gaussian ranks from long data. Use `@formula(value ~ 1)`
for a separate intercept per response, with a shared observation residual
SD and a loadings-only latent covariance. Supply one finite measurement
per response and unit pair. The rank table and BIC conventions are the same
as for the quoted wide formula. The selected fit in `.best` retains the
sorted response and unit labels for post-fit calls.
"""
function select_lv(formula::FormulaTerm, data; d_max, response::Union{Symbol,AbstractString}=:response,
                   unit::Union{Symbol,AbstractString}=:unit, criterion=:bic_sites,
                   pd_hessian::Bool=false, exclude_nonpd::Bool=false,
                   require_converged::Bool=false, family=Normal())
    family isa Normal || throw(ArgumentError("The ordinary long formula selector requires a Gaussian family."))
    formula.lhs isa Term && formula.rhs == ConstantTerm(1) ||
        throw(ArgumentError("Use @formula(value ~ 1) for separate response intercepts in long rank selection."))
    unit_key = Symbol(unit)
    Y, labels, units, _ = _gaussian_unit_covariance_long(
        Tables.columntable(data), formula.lhs.sym, Symbol(response), unit_key, :rank_selection)
    d_max isa Integer && !(d_max isa Bool) && 1 <= d_max < length(labels) ||
        throw(ArgumentError("d_max must be a positive integer smaller than the number of responses."))
    return _select_gaussian_formula_ranks(Y, labels, units, unit_key;
                                          d_max, criterion, pd_hessian, exclude_nonpd,
                                          require_converged)
end

function _select_gaussian_formula_ranks(Y, labels, units, unit_key;
                                        d_max, criterion, pd_hessian, exclude_nonpd,
                                        require_converged)
    X = _trait_intercept_design(size(Y)...)
    result = select_lv(Y; Kmax = Int(d_max), criterion = Symbol(something(criterion, :bic_sites)),
                       X, pd_hessian, exclude_nonpd, require_converged)
    best = WideGaussianFit(result.best, Y, X, string.(labels), collect(units), unit_key, true)
    return LVSelection(result.K, result.nparams, result.loglik, result.aic, result.bic,
                       result.bic_sites, result.aicc, result.converged, result.pd_hessian,
                       result.best_k, best, result.attempts, result.criterion)
end


"""
    VP(fit::WideGaussianFit)

Return variance shares for a Gaussian fit from `gllvm`,
with trait names in `rownames` and R's component names in `colnames`.
The columns are `rr_B`, `diag_B` and `residual` when `unique = true`,
or `rr_B` and `residual` when `unique = false`. An `indep` fit has
`diag_B` and `residual`. Select a named column
with, for example, `VP(fit)[:, "residual"]`.
"""
function VP(object::WideGaussianFit{GaussianPerVarFit})
    fit = object.fit
    components = [
        "diag_B" => fit.ψ²,
        "residual" => fill(abs2(fit.fixed_residual_sd), length(object.traits)),
    ]
    size(fit.Λ, 2) > 0 && pushfirst!(components, "rr_B" => vec(sum(abs2, fit.Λ; dims = 2)))
    shares = _variance_share_matrix(length(object.traits), components)
    return _GaussianNamedMatrix(shares, copy(object.traits), Tuple(first.(components)))
end

function VP(object::WideGaussianFit{GllvmFit})
    return _GaussianNamedMatrix(VP(object.fit), copy(object.traits), ("rr_B", "residual"))
end

function _fixed_effect_index(label::AbstractString)
    selector = match(r"^b_fix\[([1-9][0-9]*)\]$", label)
    index = selector === nothing ? nothing : tryparse(Int, only(selector.captures))
    index === nothing && throw(ArgumentError(
        "confint expects a fixed-effect label such as \"b_fix[1]\"; got $(repr(label))"))
    return index
end

function _confidence_matrix(intervals, rownames, level)
    if hasproperty(intervals, :pd_hessian)
        flags = intervals.pd_hessian
        positive_definite = flags isa Bool ? flags : all(flags)
        if !positive_definite
            @warn "The fitted Hessian is not positive definite. Interpret the interval bounds with care."
        end
    end
    unavailable = .!isfinite.(intervals.lower) .| .!isfinite.(intervals.upper)
    if hasproperty(intervals, :status)
        unavailable .|= in.(intervals.status, Ref((:failed, :partial)))
    end
    if any(unavailable)
        @warn "Some confidence intervals have incomplete bounds." parm = rownames[unavailable]
    end
    colnames = (@sprintf("%.1f %%", 50 * (1 - level)), @sprintf("%.1f %%", 50 * (1 + level)))
    return _GaussianNamedMatrix(hcat(intervals.lower, intervals.upper), rownames, colnames)
end

struct _JuliaBridgeCI <: AbstractMatrix{Float64}
    bounds::_GaussianNamedMatrix{2,Float64}
    ci_method::Vector{String}
    ci_status::Vector{String}
    ci_note::Vector{String}
end

Base.size(ci::_JuliaBridgeCI) = size(ci.bounds)
Base.getindex(ci::_JuliaBridgeCI, indices...) = getindex(ci.bounds, indices...)

function Base.getproperty(ci::_JuliaBridgeCI, name::Symbol)
    name in (:rownames, :colnames) && return getproperty(getfield(ci, :bounds), name)
    return getfield(ci, name)
end

Base.propertynames(::_JuliaBridgeCI, private::Bool = false) =
    (:rownames, :colnames, :ci_method, :ci_status, :ci_note, :bounds)

function _julia_bridge_wald_method(method)
    any(option -> isequal(method, option), (:wald, "wald")) && return
    any(option -> isequal(method, option), (:stored, "stored")) && throw(ArgumentError(
        "[GJL-GATE-NO-CI-PAYLOAD] This Julia fit has no stored bridge intervals. Use method = :wald."))
    throw(ArgumentError("The Julia bridge interval rule on this fit supports method = :wald."))
end

function _retained_gaussian_bridge_wald(fit::GllvmFit, parm, method, level)
    _julia_bridge_wald_method(method)
    saved = get(fit.pars, :training_frame, nothing)
    info = saved === nothing ? nothing : get(saved, :comparison, nothing)
    info === nothing && throw(ArgumentError(
        "Julia bridge Wald intervals require a retained long Gaussian formula fit. Use keep_data = true."))
    model = fit.model
    record = _has_gaussian_record(fit) ? fit.integration : nothing
    record !== nothing && !all(record.data.mask) && throw(ArgumentError(
        "Julia bridge Wald intervals require a complete response grid on the retained long Gaussian route."))
    ordinary_laplace = fit.integration === nothing ||
        (record !== nothing && record.actual === :laplace && all(iszero, record.data.offset))
    (info.ordinary && ordinary_laplace && model.K_W == model.K_phy == 0 &&
     !model.has_diag && !model.has_phy_unique &&
     get(fit.pars, :alpha_lv, nothing) === nothing &&
     !any(something(get(fit.pars, :β_fixed, nothing), ()))) ||
        throw(ArgumentError("The retained long Gaussian bridge Wald rule requires an ordinary unpenalized loadings-only fit."))
    data = _gaussian_report_data(fit)
    _require_complete_y("Julia bridge Wald intervals", data.Y)
    ci = confint(fit, data.Y; X = data.X, level)
    rows = findall(term -> !startswith(term, "beta["), ci.term)
    return _julia_bridge_wald_matrix(ci, parm, level; rows)
end

function _julia_bridge_ci_indices(parm, terms)
    parm === nothing && return eachindex(terms)
    selectors = parm isa AbstractVector ? parm : [parm]
    if all(value -> value isa Real && !(value isa Bool), selectors)
        all(value -> isinteger(value) && 1 <= value <= length(terms), selectors) ||
            throw(ArgumentError("Out-of-range parm index for a report with $(length(terms)) rows."))
        return Int.(selectors)
    end
    all(value -> value isa AbstractString, selectors) ||
        throw(ArgumentError("Use exact term names or one-based integer positions for parm."))
    indices = indexin(selectors, terms)
    any(isnothing, indices) && throw(ArgumentError("Unknown parm value. Available terms: $terms"))
    return Int.(indices)
end

function _julia_bridge_wald_matrix(ci, parm, level; rows = eachindex(ci.term))
    terms = ci.term[rows]
    lower, upper = ci.lower[rows], ci.upper[rows]
    selected = _julia_bridge_ci_indices(parm, terms)
    status = all(isfinite, lower) && all(isfinite, upper) ? "available" : "unavailable"
    note = _bridge_ci_all_nan_note("wald", (; lower, upper))
    if isempty(note) && status == "unavailable"
        note = "CI endpoints contain non-finite values"
    end
    labels = (@sprintf("%.1f %%", 50 * (1 - level)), @sprintf("%.1f %%", 50 * (1 + level)))
    bounds = _GaussianNamedMatrix(hcat(lower[selected], upper[selected]), terms[selected], labels)
    isempty(selected) && return _JuliaBridgeCI(bounds, String[], String[], String[])
    return _JuliaBridgeCI(bounds, ["wald"], [status], [note])
end

"""
    confint(fit::WideGaussianFit; parm = nothing, method = :wald, format = :native, rule = :native, kwargs...)
    confint(fit::WideGaussianFit, parm; kwargs...)

Compute intervals using the retained responses and design of a wide Gaussian
fit with `latent(..., unique = false)`. The default is Wald. Choose
`method = :profile` for profile-likelihood intervals. Also accepts the
strings `"wald"` and `"profile"`. Use `rule = :gllvmtmb_julia` on a
complete fit for the R Julia-engine Wald matrix of the observation
residual SD and loadings, with exact term names or one-based positions.

Under the native rule, use a Julia term such as `"beta[1]"` or an R
fixed-effect label such as `"b_fix[1]"` in `parm`. Use `format = :matrix` for a two-column result
with `rownames` and `colnames`. The default returns Julia's interval result.
"""
function confint(object::WideGaussianFit; parm = nothing, kwargs...)
    return confint(object, parm; kwargs...)
end

function confint(object::WideGaussianFit{GllvmFit}, parm;
                 level::Real = 0.95, method = :wald, format::Symbol = :native,
                 rule::Symbol = :native, kwargs...)
    haskey(kwargs, :parm) && throw(ArgumentError("Supply parm either positionally or as a keyword."))
    (haskey(kwargs, :y) || haskey(kwargs, :X)) && throw(ArgumentError(
        "This fit retained its training data. Omit y and X."))
    format in (:native, :matrix) || throw(ArgumentError("format must be :native or :matrix."))
    if rule === :gllvmtmb_julia
        _julia_bridge_wald_method(method)
        isempty(kwargs) || throw(ArgumentError("The Julia bridge Wald rule takes no additional options."))
        _require_complete_y("Julia bridge Wald intervals", object.responses)
        ci = confint(object.fit, object.responses; X = object.design, level)
        rows = findall(term -> !startswith(term, "beta["), ci.term)
        return _julia_bridge_wald_matrix(ci, parm, level; rows)
    end
    rule === :native || throw(ArgumentError("Use rule = :native or :gllvmtmb_julia."))
    if method isa AbstractString
        method in ("profile", "wald", "bootstrap") ||
            throw(ArgumentError("method must be profile, wald or bootstrap."))
        method = Symbol(method)
    end
    labels = parm isa AbstractString ? [parm] : parm
    r_labels = labels isa AbstractVector && any(label -> label isa AbstractString &&
        startswith(label, "b_fix["), labels)
    native_terms = parm
    if r_labels
        all(label -> label isa AbstractString, labels) ||
            throw(ArgumentError("Use only fixed-effect labels of the form b_fix[i]."))
        indices = sort!(unique(_fixed_effect_index.(labels)))
        native_terms = ["beta[$i]" for i in indices]
    end
    intervals = confint(object.fit; parm = native_terms, level, method,
                        y = object.responses, X = object.design, kwargs...)
    if r_labels && intervals.term != native_terms
        throw(ArgumentError("The fitted model did not return all requested fixed-effect intervals."))
    end
    format === :native && return intervals
    rownames = r_labels ? [replace(term, "beta[" => "b_fix[") for term in intervals.term] : string.(intervals.term)
    return _confidence_matrix(intervals, rownames, level)
end

function confint(::WideGaussianFit{GaussianPerVarFit}, parm; kwargs...)
    throw(ArgumentError("Fixed-effect intervals on this wide route require latent(..., unique = false)."))
end

"""
    confint(fit::PoissonFit, y; rule = :native, method = :wald, level = 0.95,
            parm = nothing, mask = nothing, kwargs...)

Compute ordinary Poisson intervals from the training response matrix. Use
`rule = :gllvmtmb_julia` for the checked R Julia-engine Wald report on
unweighted log-link Laplace fits without offsets or predictor-informed
scores. The rule accepts exact term names or one-based positions in `parm`.
Pass the training `mask` for a masked fit. The report is a labeled matrix.
"""
function confint(fit::PoissonFit, y::AbstractMatrix; rule::Symbol = :native,
                 method = :wald, level::Real = 0.95, parm = nothing, mask = nothing,
                 kwargs...)
    if rule === :native
        return invoke(confint, Tuple{_CIFit,AbstractMatrix}, fit, y;
                      method, level, parm, mask, kwargs...)
    end
    rule === :gllvmtmb_julia || throw(ArgumentError("Use rule = :native or :gllvmtmb_julia."))
    _julia_bridge_wald_method(method)
    isempty(kwargs) || throw(ArgumentError("The Julia bridge Wald rule takes no additional options."))
    (fit.link isa LogLink && fit.integration === nothing && fit.alpha_lv === nothing &&
     fit.offset === nothing && fit.weights === nothing) ||
        throw(ArgumentError("The Julia bridge Wald rule requires an unweighted log-link Poisson Laplace fit without offsets or predictor-informed scores."))
    ci = invoke(confint, Tuple{_CIFit,AbstractMatrix}, fit, y; method = :wald, level, mask)
    return _julia_bridge_wald_matrix(ci, parm, level)
end

"""
    confint(fit::PoissonFit; y = nothing, method = :wald, kwargs...)

Compute Wald or profile intervals on the saved responses and mask of an
ordinary Poisson quadrature fit. These use the fitted quadrature objective.
Wald is the default. Supply `y` or use `confint(fit, y)` for an explicit-data
call. Laplace fits and bootstrap intervals require the response matrix.
"""
function confint(fit::PoissonFit; y::Union{Nothing,AbstractMatrix} = nothing,
                 method = :wald, rule::Symbol = :native, mask = nothing, kwargs...)
    if y === nothing
        _is_poisson_aghq(fit) || throw(ArgumentError(
            "Supply the original response matrix as y for this Poisson fit."))
        (method in (:wald, :profile) && rule === :native) || throw(ArgumentError(
            "Saved Poisson quadrature intervals support native Wald and profile methods. Supply y for other methods."))
        mask === nothing || throw(ArgumentError("Supply y to set an explicit mask."))
        data = fit.integration.data
        y, mask = data.responses, data.mask
    end
    return confint(fit, y; method, rule, mask, kwargs...)
end

"""
    standard_errors(fit::PoissonFit)

Return `term`, `estimate`, `se`, and `pd_hessian` from the fitted
quadrature information. This method requires a Poisson quadrature fit
with saved responses.
"""
function standard_errors(fit::PoissonFit)
    result = confint(fit)
    return (; result.term, result.estimate, result.se, result.pd_hessian)
end

"""
    standard_errors(fit::WideGaussianFit)

Return the Wald standard-error table from the retained response matrix and
design of a wide Gaussian fit with `latent(..., unique = false)`.
The result contains `term`, `estimate`, `se`, and `pd_hessian`.
"""
function standard_errors(fit::WideGaussianFit{GllvmFit})
    return standard_errors(fit.fit, fit.responses; X = fit.design)
end

function standard_errors(::WideGaussianFit{GaussianPerVarFit})
    throw(ArgumentError("standard_errors on this wide route requires latent(..., unique = false)."))
end

"""
    predict(object::WideGaussianFit{GllvmFit}; type = :response, re_form = :all,
            format = :native, newdata = nothing,
            se_fit = nothing, var"se.fit" = nothing)

Predict the retained training responses from a wide Gaussian fit with
`latent(..., unique = false)`. Rows follow the response order in
`responses(...)` and columns follow the input unit order. Both `:link`
and `:response` return the Gaussian mean. Use `re_form = :zero` for
fixed effects only, as with `re_form = ~0` in R.

For the R Julia-engine training table, use `format = :r_table` and
`re_form = :all`. The table has the pinned columns `trait`, `unit`
and `est`, with response varying fastest within each unit.
For fresh points, supply a long `newdata` table with a `response` column
(`trait` is accepted) and the fitted unit column. Known units use their
training modes. Unseen units receive population predictions. Use
`re_form = :zero` to omit the random effects and allow an absent unit
column. Fresh points support intercept-only means and a single latent tier.

Use `se_fit = true` to get training estimates and fixed-predictor
standard errors as two response-by-unit matrices. With standard errors,
`format = :r_table` uses the fitted unit column, `trait`, `est` and
`se.fit`, following the fitted response-row policy. The R spelling
`var"se.fit"` is also accepted. Fresh rows support point predictions.
"""
function predict(object::WideGaussianFit{GllvmFit}; type::Union{Symbol,AbstractString} = :response,
                 re_form::Symbol = :all, format = :native, newdata = nothing,
                 se_fit = nothing, var"se.fit" = nothing)
    scale = _bridge_prediction_scale(type, nothing)
    se, se_key = _gaussian_prediction_se_option(se_fit, var"se.fit", newdata, format)
    se && return _wide_gaussian_training_with_se(object, scale, re_form, format, se_key)
    newdata === nothing || return _wide_gaussian_fresh(object, newdata, re_form, format)
    if re_form === :zero
        format === :native || throw(ArgumentError(
            "The R Julia-engine training views require re_form = :all."))
        return _fitted_mean(object.fit, object.responses, object.design)
    end
    re_form === :all || throw(ArgumentError("re_form must be :all or :zero."))
    values = predict(object.fit, object.responses; type = scale, X = object.design)
    format === :native && return values
    return _bridge_prediction_view(values, format, object.traits, string.(object.units))
end

function _gaussian_missing_response_policy(policy)
    policy isa MissControl && policy.predictor == "fail" && policy.engine == "laplace" &&
        policy.response in ("drop", "include") || throw(ArgumentError(
            "Use miss_control(response = \"drop\" or \"include\", predictor = \"fail\") for Gaussian response cells."))
    return policy.response == "include"
end

"""
    predict_missing(fit; type = :link, se = false, se_route = :quad, format = :native,
                    n_sim = 2000, sim_seed = nothing,
                    n_boot = 200, boot_seed = nothing, boot_dgp = :ml)

Report predictions for missing response cells in a retained ordinary Gaussian
or an ordinary retained Poisson, NB1, NB2, binomial or Gamma formula fit. Supply `missing = miss_control(response = "include")` to
retain these cells, or select `"drop"` for an empty report.
Use `keep_data = true` with a long formula to keep the original row keys.
The response and link scales coincide for these Gaussian fits.
For Poisson, NB1 and NB2, `type = :response` returns expected counts.
For binomial and Gamma it returns probabilities and expected measurements,
respectively. These families provide point predictions with `se = false`.

The report includes the source row, model row, unit and response labels.
In wide data, `format = :r_table` uses R's `trait` output label.
For ordinary Gaussian ML, `se = true` reports standard errors for the
estimated mean and a new observation. The default `:quad` combines fixed
effects and the separate score variances. With latent scores, `:joint`
also uses their covariances with each other and the fixed effects.
`:joint_load` additionally propagates the loadings directly. With
`se_route = :sim`, `n_sim` draws give empirical standard errors and 90%
and 95% quantiles for the fitted mean and a new observation. Omit
`sim_seed` for repeatable draws from the same fit, or supply it to
compare simulations across independently fitted R and Julia models.

With `se_route = :boot`, `n_boot` is the number of attempted ML refits.
`boot_dgp = :ml` generates complete responses with the fitted ML model.
Select `:reml` to use an auxiliary restricted fit for data generation.
Both use the original ML prediction as the interval anchor. Set
`boot_seed` to reproduce the draws across engines. The report records
`n_boot_ok` and withholds uncertainty when fewer than half the refits succeed.
"""
function predict_missing(object::WideGaussianFit{GllvmFit}; type = :link, se::Bool = false,
                         se_route = :quad, format = :native,
                         n_sim = 2000, sim_seed = nothing,
                         n_boot = 200, boot_seed = nothing, boot_dgp = :ml)
    response_key = _gaussian_missing_report_format(format) === :r_table ? :trait : :response
    _has_gaussian_record(object.fit) ||
        throw(ArgumentError("The wide Gaussian fit must retain its training integration data."))
    data = object.fit.integration.data
    cells = object.report_missing ? findall(!, data.mask) : CartesianIndex{2}[]
    original = [cell[2] for cell in cells]
    model = LinearIndices(data.mask)[cells]
    labels = (object.units[original], object.traits[[cell[1] for cell in cells]])
    return _gaussian_missing_report(object.fit, data, cells, original, model,
                                    object.unit_key, response_key, labels, object.units, Base.OneTo(length(data.mask));
                                    type, se, se_route, n_sim, sim_seed, n_boot, boot_seed, boot_dgp)
end

function predict_missing(fit::GllvmFit; type = :link, se::Bool = false,
                         se_route = :quad, format = :native,
                         n_sim = 2000, sim_seed = nothing,
                         n_boot = 200, boot_seed = nothing, boot_dgp = :ml)
    _gaussian_missing_report_format(format)
    saved = get(fit.pars, :training_frame, nothing)
    _has_gaussian_record(fit) && saved !== nothing && saved.comparison !== nothing ||
        throw(ArgumentError("Fit a long Gaussian formula with keep_data = true to retain source rows."))
    info = saved.comparison
    data = fit.integration.data
    length(saved.row_order) == length(data.mask) ||
        throw(ArgumentError("The retained Gaussian grid does not match its source rows."))
    cells = get(info, :report_missing, true) ? findall(!, data.mask) : CartesianIndex{2}[]
    source = saved.row_order[LinearIndices(data.mask)[cells]]
    order = sortperm(source)
    cells = cells[order]
    original = source[order]
    labels = (info.units[[cell[2] for cell in cells]], info.responses[[cell[1] for cell in cells]])
    return _gaussian_missing_report(fit, data, cells, original, copy(original),
        get(info, :unit_key, :unit), get(info, :response_key, :response), labels, info.units,
        saved.row_order; type, se, se_route, n_sim, sim_seed, n_boot, boot_seed, boot_dgp)
end

function _gaussian_missing_report_format(format)
    format in (:native, :r_table) || throw(ArgumentError("format must be :native or :r_table."))
    return format
end

function _gaussian_missing_report(fit, data, cells, original, model,
                                  unit_key, response_key, labels, units, source_rows;
                                  type, se, se_route, n_sim, sim_seed, n_boot, boot_seed, boot_dgp)
    scale = _bridge_prediction_scale(type, nothing)
    route = Symbol(se_route)
    route in (:quad, :joint, :joint_load, :sim, :boot) ||
        throw(ArgumentError("Unknown Gaussian missing-response se_route."))
    world = Symbol(boot_dgp)
    world in (:ml, :reml) || throw(ArgumentError("boot_dgp must be :ml or :reml."))
    keys = (:original_row, :model_row, unit_key, response_key, :est)
    allunique(keys) || throw(ArgumentError("The unit and response labels conflict with the report's column names."))
    estimate = isempty(cells) ? Float64[] : predict(fit, data.responses; type = scale)[cells]
    out = NamedTuple{keys}((original, model, labels..., estimate))
    se || return out
    rank = fit.model.K
    route in (:quad, :sim, :boot) || rank > 0 || throw(ArgumentError(
        "The joint uncertainty routes require fitted latent scores. Use se_route = :quad for rank zero."))
    fit.integration.actual === :laplace && all(!, fit.pars.β_fixed) &&
        !haskey(fit.pars, :prior_resolution) || throw(ArgumentError(
            "Missing-response standard errors require ordinary Gaussian ML with free fixed effects."))
    if isempty(cells)
        empty = (; out..., se_confidence = Float64[], se_prediction = Float64[])
        if route in (:sim, :boot)
            empty = (; empty..., _gaussian_missing_sim_quantiles(zeros(0, 0), zeros(0, 0))...)
        end
        return route === :boot ? (; empty..., n_boot_ok = Int[]) : empty
    end
    route ∉ (:sim, :boot) || rank > 0 || throw(ArgumentError(
        "This uncertainty route requires fitted latent scores. Use se_route = :quad for rank zero."))
    covariance = vcov(fit, data.responses)
    all(isfinite, covariance) || throw(ArgumentError(
        "Missing-response standard errors require a positive-definite fitted covariance."))
    if route === :sim
        sim = _gaussian_missing_simulate(fit, data, cells, covariance, estimate,
                                         sortperm(units), n_sim, sim_seed)
        return (; out..., sim...)
    end
    if route === :boot
        boot = _gaussian_missing_bootstrap(fit, data, cells, estimate, sortperm(units),
                                           sortperm(source_rows), n_boot, boot_seed, world)
        return (; out..., boot...)
    end
    variances = _gaussian_missing_mean_variances(fit, data, cells, covariance, route)
    confidence = sqrt.(max.(variances, 0.0))
    return (; out..., se_confidence = confidence,
              se_prediction = hypot.(confidence, fit.pars.σ_eps))
end

function _gaussian_missing_sim_quantiles(eta, observation)
    row_quantile(draws, prob) = Float64[quantile(row, prob) for row in eachrow(draws)]
    return (; q_lo_conf = row_quantile(eta, 0.025), q_hi_conf = row_quantile(eta, 0.975),
            q_lo_pred = row_quantile(observation, 0.025), q_hi_pred = row_quantile(observation, 0.975),
            q_lo_conf90 = row_quantile(eta, 0.05), q_hi_conf90 = row_quantile(eta, 0.95),
            q_lo_pred90 = row_quantile(observation, 0.05), q_hi_pred90 = row_quantile(observation, 0.95))
end

function _gaussian_missing_sim_default_seed(fit, data, unit_order)
    scores = _gaussian_record_predict(fit, data.responses; scores = true)
    theta = fit.pars.θ_packed
    # R orders fixed effects, log residual SD, loadings, then unit scores.
    weight = sum(i * v for (i, v) in enumerate(theta))
    for (i, mode) in enumerate(transpose(scores[unit_order, :]))
        weight += (length(theta) + i) * mode
    end
    return Int(mod(abs(round(weight * 1e6)), typemax(Int32)))
end

function _gaussian_missing_simulate(fit, data, cells, covariance, estimate, unit_order, n_sim, sim_seed)
    n_sim isa Real && !(n_sim isa Bool) && isfinite(n_sim) && 2 <= n_sim <= typemax(Int32) ||
        throw(ArgumentError("n_sim must be a finite number of at least 2."))
    draws = round(Int, n_sim)
    seed = sim_seed === nothing ? _gaussian_missing_sim_default_seed(fit, data, unit_order) :
           _coefficient_seed(sim_seed)
    stream = _RUniformStream(seed)

    pars = fit.pars
    p, rank = size(pars.Λ)
    ncoef = size(data.design, 3)
    fixed = findall(j -> any(cell -> !iszero(data.design[cell[1], cell[2], j]), cells), 1:ncoef)
    affected = Set(cell[2] for cell in cells)
    sites = filter(in(affected), unit_order)
    responses = sort!(unique!([cell[1] for cell in cells]))
    score_rows = Dict(unit => (length(fixed) + (i - 1) * rank + 1):(length(fixed) + i * rank)
                      for (i, unit) in enumerate(sites))
    offset = length(fixed) + rank * length(sites)
    loading_rows = Dict{Int,UnitRange{Int}}()
    for response in responses
        last_row = offset + min(rank, response)
        loading_rows[response] = (offset + 1):last_row
        offset = last_row
    end

    transform = zeros(offset, length(pars.θ_packed))
    conditional = zeros(offset, offset)
    modes = Dict(unit => _gaussian_missing_score_curvature(fit, data, unit) for unit in sites)
    for (i, j) in enumerate(fixed)
        transform[i, j] = 1
    end
    for unit in sites
        rows = score_rows[unit]
        transform[rows, :] = modes[unit].sensitivity
        conditional[rows, rows] = modes[unit].conditional
    end
    for response in responses, (axis, row) in enumerate(loading_rows[response])
        index = axis == response ? axis : _lower_index(p, rank, response, axis)
        transform[row, ncoef + 1 + index] = 1
    end
    marginal = Symmetric(conditional + transform * covariance * transform')
    factor = cholesky(marginal; check = false)
    if !issuccess(factor)
        jitter = 1e-8 * mean(diag(marginal))
        factor = cholesky(Symmetric(marginal + jitter * I); check = false)
    end
    issuccess(factor) || throw(ArgumentError(
        "The missing-response simulation covariance is not positive definite."))

    innovations = [_r_normal!(stream) for _ in 1:offset, _ in 1:draws]
    deviation = factor.L * innovations
    eta = Matrix{Float64}(undef, length(cells), draws)
    for (i, cell) in enumerate(cells)
        response, unit = Tuple(cell)
        x = view(data.design, response, unit, fixed)
        rows = loading_rows[response]
        axes_used = 1:length(rows)
        score = view(modes[unit].score, axes_used)
        loading = view(pars.Λ, response, axes_used)
        for draw in 1:draws
            dz = view(deviation, score_rows[unit][axes_used], draw)
            dl = view(deviation, rows, draw)
            db = view(deviation, 1:length(fixed), draw)
            eta[i, draw] = estimate[i] + dot(x, db) + dot(loading, dz) + dot(dl, score) + dot(dl, dz)
        end
    end
    observation = eta + pars.σ_eps .* [_r_normal!(stream) for _ in axes(eta, 1), _ in axes(eta, 2)]
    return (; se_confidence = vec(std(eta; dims = 2)), se_prediction = vec(std(observation; dims = 2)),
            _gaussian_missing_sim_quantiles(eta, observation)...)
end

function _gaussian_missing_boot_reml(fit, data)
    p, rank = size(fit.pars.Λ)
    ncoef = size(data.design, 3)
    blocks = [(design = data.design[obs, unit, :],
               response = data.responses[obs, unit] - data.offset[obs, unit], obs = obs)
              for (unit, obs) in enumerate(eachcol(data.mask)) if any(obs)]
    nobs = count(data.mask)
    nobs > ncoef || throw(ArgumentError(
        "The auxiliary REML fit needs more measured responses than fixed effects."))
    function restricted(theta)
        T = eltype(theta)
        loading = unpack_lambda(view(theta, 2:length(theta)), p, rank)
        variance = exp(2theta[1])
        isfinite(variance) && variance > 0 || return (; objective = oftype(variance, Inf), beta = T[])
        X = Matrix{T}(undef, nobs, ncoef)
        y = Vector{T}(undef, nobs)
        logdet_covariance = zero(T)
        used = 0
        for block in blocks
            subloading = loading[block.obs, :]
            ch = cholesky(Symmetric(subloading * subloading' + variance * I); check = false)
            issuccess(ch) || return (; objective = oftype(logdet_covariance, Inf), beta = T[])
            rows = (used + 1):(used + length(block.response))
            X[rows, :] = ch.L \ block.design
            y[rows] = ch.L \ block.response
            logdet_covariance += logdet(ch)
            used += length(rows)
        end
        information = cholesky(Symmetric(X' * X); check = false)
        issuccess(information) || return (; objective = oftype(logdet_covariance, Inf), beta = T[])
        beta = information \ (X' * y)
        objective = ((nobs - ncoef) * log(2π) + logdet_covariance +
                     logdet(information) + sum(abs2, y - X * beta)) / 2
        return (; objective, beta)
    end
    start = fit.pars.θ_packed[(ncoef + 1):end]
    result = Optim.optimize(t -> restricted(t).objective, start,
                            Optim.BFGS(linesearch = Optim.LineSearches.BackTracking()),
                            Optim.Options(g_tol = 1e-7, iterations = 1000); autodiff = :forward)
    theta = Optim.minimizer(result)
    fitted = restricted(theta)
    Optim.converged(result) && isfinite(fitted.objective) ||
        throw(ArgumentError("The auxiliary REML fit did not converge. Use boot_dgp = :ml to generate from ML."))
    return (; β = fitted.beta, Λ = unpack_lambda(view(theta, 2:length(theta)), p, rank),
              σ_eps = exp(theta[1]))
end

function _gaussian_missing_bootstrap(fit, data, cells, estimate, unit_order, row_order,
                                     n_boot, boot_seed, world)
    n_boot isa Real && !(n_boot isa Bool) && isfinite(n_boot) && 2 <= n_boot <= typemax(Int32) ||
        throw(ArgumentError("n_boot must be a finite number of at least 2."))
    attempts = round(Int, n_boot)
    seed = boot_seed === nothing ? _gaussian_missing_sim_default_seed(fit, data, unit_order) :
           _coefficient_seed(boot_seed)
    stream = _RUniformStream(seed)
    source = world === :reml ? _gaussian_missing_boot_reml(fit, data) : fit.pars
    p, n = size(data.responses)
    rank = size(source.Λ, 2)
    fixed = reshape(reshape(data.design, p * n, :) * source.β, p, n) + data.offset
    eta_pivot = Matrix{Float64}(undef, length(cells), attempts)
    y_pivot = similar(eta_pivot)
    scores = Matrix{Float64}(undef, rank, n)
    count_ok = 0
    initial = (; λ_init = fit.pars.Λ, β_init = fit.pars.β, σ_eps_init = fit.pars.σ_eps)
    for _ in 1:attempts
        for unit in unit_order, axis in 1:rank
            scores[axis, unit] = _r_normal!(stream)
        end
        eta = fixed + source.Λ * scores
        y = copy(eta)
        for cell in row_order
            y[cell] += source.σ_eps * _r_normal!(stream)
        end
        refit = _gaussian_record_refit(fit, y)
        # A stalled optimizer can converge from the original fit without changing the ML model.
        refit === nothing && (refit = _gaussian_record_refit(fit, y; initial))
        refit === nothing && continue
        predicted = predict(refit, y; mask = data.mask)[cells]
        all(isfinite, predicted) || continue
        count_ok += 1
        eta_pivot[:, count_ok] = predicted - eta[cells]
        y_pivot[:, count_ok] = predicted - y[cells]
    end
    return _gaussian_missing_bootstrap_summary(estimate, eta_pivot, y_pivot, count_ok)
end

function _gaussian_missing_bootstrap_summary(estimate, eta_pivot, y_pivot, count_ok)
    rows, attempts = size(eta_pivot)
    if count_ok < cld(attempts, 2)
        @warn "Only $count_ok of $attempts bootstrap refits converged. Standard errors and quantiles are unavailable."
        empty_quantiles = _gaussian_missing_sim_quantiles(zeros(0, 0), zeros(0, 0))
        unavailable = map(_ -> fill(NaN, rows), empty_quantiles)
        return (; se_confidence = fill(NaN, rows), se_prediction = fill(NaN, rows),
                  unavailable..., n_boot_ok = fill(count_ok, rows))
    end
    eta = estimate .- view(eta_pivot, :, 1:count_ok)
    observation = estimate .- view(y_pivot, :, 1:count_ok)
    return (; se_confidence = vec(std(eta; dims = 2)), se_prediction = vec(std(observation; dims = 2)),
              _gaussian_missing_sim_quantiles(eta, observation)..., n_boot_ok = fill(count_ok, rows))
end

function _gaussian_missing_score_curvature(fit, data, unit)
    p, rank = size(fit.pars.Λ)
    ncoef = size(data.design, 3)
    theta = fit.pars.θ_packed
    observed = findall(view(data.mask, :, unit))
    if isempty(observed)
        return (; conditional = Matrix{Float64}(I, rank, rank),
                  sensitivity = zeros(rank, length(theta)), score = zeros(rank))
    end
    y = data.responses[observed, unit] - data.offset[observed, unit]
    design = data.design[observed, unit, :]
    function conditional_mean(t)
        variance = exp(2t[ncoef + 1])
        loading = unpack_lambda(view(t, (ncoef + 2):length(t)), p, rank)[observed, :]
        residual = y - design * view(t, 1:ncoef)
        return (I + (loading' * loading) / variance) \ ((loading' * residual) / variance)
    end
    loading = fit.pars.Λ[observed, :]
    variance = fit.pars.σ_eps^2
    conditional = _gaussian_ou_conditional_cov(loading, fill(variance, length(observed)))
    score = conditional * (loading' * (y - design * view(theta, 1:ncoef))) / variance
    sensitivity = ForwardDiff.jacobian(conditional_mean, theta)
    return (; conditional, sensitivity, score)
end

function _gaussian_missing_mean_variances(fit, data, cells, covariance, route)
    ncoef = size(data.design, 3)
    fixed_covariance = view(covariance, 1:ncoef, 1:ncoef)
    p, rank = size(fit.pars.Λ)
    rank == 0 && return map(cells) do cell
        x = view(data.design, cell[1], cell[2], :)
        dot(x, fixed_covariance * x)
    end
    sites = unique([cell[2] for cell in cells])
    curvature = Dict(unit => _gaussian_missing_score_curvature(fit, data, unit) for unit in sites)
    if route === :quad
        # TMB's random-effect diagonal includes the effect of fitted parameter uncertainty.
        score_variances = Dict(unit => diag(info.conditional +
            info.sensitivity * covariance * info.sensitivity') for (unit, info) in curvature)
        return map(cells) do cell
            response, unit = Tuple(cell)
            x = view(data.design, response, unit, :)
            loading = view(fit.pars.Λ, response, :)
            dot(x, fixed_covariance * x) + dot(abs2.(loading), score_variances[unit])
        end
    end
    return map(cells) do cell
        response, unit = Tuple(cell)
        x = view(data.design, response, unit, :)
        loading = view(fit.pars.Λ, response, :)
        info = curvature[unit]
        # Block inverse of the joint precision, using only this unit's score block.
        gradient = info.sensitivity' * loading
        gradient[1:ncoef] .+= x
        if route === :joint_load
            for axis in 1:min(rank, response)
                index = axis == response ? axis : _lower_index(p, rank, response, axis)
                gradient[ncoef + 1 + index] += info.score[axis]
            end
        end
        dot(loading, info.conditional * loading) + dot(gradient, covariance * gradient)
    end
end

"""
    fitted(object::WideGaussianFit{GllvmFit}; type = :response, re_form = :all,
           format = :native, se_fit = false)

Return the response-by-unit matrix of training means from a wide
Gaussian fit with `latent(..., unique = false)`. Use
`format = :r_matrix` to include response and unit labels. Set
`se_fit = true` to include fixed-predictor standard errors.
"""
fitted(object::WideGaussianFit{GllvmFit}; type = :response, re_form::Symbol = :all,
       format = :native, se_fit = nothing, var"se.fit" = nothing) =
    predict(object; type, re_form, format, se_fit, var"se.fit" = var"se.fit")

"""
    predict(fit::PoissonFit; y = nothing, type = :response, format = :native,
            response_names = nothing, unit_names = nothing, mask = nothing, newdata = nothing)

Read conditional training predictions. A Poisson quadrature fit can use
its saved responses and mask. The ordinary Poisson log-link Laplace route
requires the response matrix as `y`. Use `type = :link, format = :r_table`
for a labelled link-scale table, and pass labels in `response_names` and
`unit_names` when they are not positional. Supply `y` to override the mask.
Supplying any `newdata` other than `nothing` throws an `ArgumentError`.
"""
function predict(fit::PoissonFit; y::Union{Nothing,AbstractMatrix} = nothing,
                 type::Union{Symbol,AbstractString} = :response,
                 format = :native, response_names = nothing, unit_names = nothing,
                 mask = nothing, newdata = nothing)
    scale = _bridge_prediction_scale(type, newdata)
    if _is_poisson_aghq(fit)
        if y === nothing
            mask === nothing || throw(ArgumentError("Supply the response matrix as y to set the prediction mask."))
            data = fit.integration.data
            y, mask = data.responses, data.mask
        end
    else
        y === nothing && throw(UndefKeywordError(:y))
        _check_bridge_poisson_postfit(fit)
    end
    values = predict(fit, y; type = scale, mask)
    format === :native && return values
    responses = _bridge_prediction_names(response_names, size(values, 1), "trait")
    units = _bridge_prediction_names(unit_names, size(values, 2), "unit")
    return _bridge_prediction_view(values, format, responses, units)
end

"""
    fitted(fit::PoissonFit; y = nothing, type = :response, format = :native,
           response_names = nothing, unit_names = nothing, mask = nothing)

Read the fitted training means. A Poisson quadrature fit can read its saved
responses, while the ordinary Poisson log-link Laplace route requires `y`.
Use `format = :r_matrix` to include response and unit labels.
"""
function fitted(fit::PoissonFit; y::Union{Nothing,AbstractMatrix} = nothing,
                type = :response, format = :native,
                response_names = nothing, unit_names = nothing, mask = nothing)
    return predict(fit; y, type, format, response_names, unit_names, mask)
end

"""
    predict(fit::ZiFit; y, type = nothing, rule = :native, re_form = :all,
            format = :native, response_names = nothing, unit_names = nothing,
            row_order = nothing, newdata = nothing)

Read conditional or fixed-effects-only predictions on the supplied training
grid. The rule selects the prediction scale. The format selects the
representation. Use `:r_table` for `unit`, `trait`, and `est`, or `:table`
for `unit`, `response`, and `est`. By default the table varies response
fastest within each unit, as in an R wide fit. Supply `row_order` as a
permutation of column-major indices to recover the order of an original
long table. The format `:r_vector` gives just the ordered estimates.
With the R rule, the table and vector formats omit zero-trial binomial
cells, as from an R wide fit. Matrix formats retain the full grid.

For a labelled wide or long formula fit,
`predict(fit; newdata, rule = :gllvmtmb)` uses the
original unit column and a `response` (or `trait`) column. Predictions follow
the input row order. Seen units use their fitted latent modes, unseen units
use fixed effects, and unseen responses raise an error. The default result is
a keyed table with a `response` column. Use `:r_table` for `trait` or
`:r_vector` for the values. Omit `y`, labels, and `row_order` with `newdata`.
"""
function predict(fit::ZiFit; y=nothing, type=nothing, rule=:native,
                 re_form=:all, format=:native, response_names=nothing,
                 unit_names=nothing, row_order=nothing, newdata=nothing)
    if newdata !== nothing
        rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb to predict on newdata."))
        all(isnothing, (y, response_names, unit_names, row_order)) || throw(ArgumentError(
            "Supply newdata with its own unit and response columns, without y, labels, or row_order."))
        return _zi_predict_newdata(fit, newdata; type, re_form, format)
    end
    y === nothing && throw(UndefKeywordError(:y))
    y isa AbstractMatrix{<:Real} || throw(ArgumentError("y must be a real training response matrix."))
    format isa Symbol && format in (:native, :table, :r_table, :r_matrix, :r_vector) ||
        throw(ArgumentError("Use format = :native, :table, :r_table, :r_matrix, or :r_vector."))
    if row_order !== nothing
        format in (:table, :r_table, :r_vector) || throw(ArgumentError(
            "row_order applies to prediction tables or vectors."))
        row_order isa AbstractVector{<:Integer} && !(eltype(row_order) <: Bool) &&
            length(row_order) == length(y) && isperm(row_order) || throw(ArgumentError(
                "row_order must be a permutation of the training-grid indices."))
    end
    values = predict(fit, y; type, rule, re_form)
    format === :native && return values
    order = row_order === nothing ? eachindex(vec(values)) : row_order
    if rule === :gllvmtmb && fit.family === :zi_binomial && format !== :r_matrix
        order = [i for i in order if fit.trials[i] > 0]
    end
    format === :r_vector && return vec(values)[order]
    responses = _bridge_prediction_names(response_names, size(values, 1), "trait")
    units = _bridge_prediction_names(unit_names, size(values, 2), "unit")
    format === :r_matrix && return _bridge_prediction_view(values, format, responses, units)
    table = _bridge_prediction_view(values, :r_table, responses, units)
    label = format === :table ? :response : :trait
    return NamedTuple{(:unit, label, :est)}((table.unit[order], table.trait[order], table.est[order]))
end

function _zi_predict_newdata(fit::ZiFit, newdata; type, re_form, format)
    grid = fit.training
    grid === nothing && throw(ArgumentError(
        "New-data prediction needs a wide or long formula fit with fitted response and unit labels."))
    format isa Symbol && format in (:native, :table, :r_table, :r_vector) || throw(ArgumentError(
        "Use format = :table, :r_table, or :r_vector for newdata."))
    columns = Tables.columntable(newdata)
    column = grid.unit_column !== :response && hasproperty(columns, :response) ? :response : :trait
    column !== grid.unit_column && hasproperty(columns, column) &&
        hasproperty(columns, grid.unit_column) || throw(ArgumentError(
        "newdata needs response (or trait) and $(grid.unit_column) columns."))
    responses, units = getproperty(columns, column), getproperty(columns, grid.unit_column)
    length(responses) == length(units) && !any(ismissing, responses) && !any(ismissing, units) ||
        throw(ArgumentError("newdata needs a nonmissing unit and response label on every row."))
    fitted_responses = _bridge_prediction_names(grid.responses, length(grid.responses), "response")
    fitted_units = _bridge_prediction_names(grid.units, length(grid.units), "unit")
    response_index = Dict(name => i for (i, name) in enumerate(fitted_responses))
    unit_index = Dict(name => i for (i, name) in enumerate(fitted_units))
    responses = string.(collect(responses))
    units = string.(collect(units))
    rows = [get(response_index, name, 0) for name in responses]
    unseen = findfirst(iszero, rows)
    unseen === nothing || throw(ArgumentError("Unseen response level: $(repr(responses[unseen]))."))
    positions = [get(unit_index, name, 0) for name in units]
    fixed = predict(fit, grid.values; type, re_form=:zero, rule=:gllvmtmb)
    conditional = re_form === :zero ? fixed : predict(fit, grid.values; type, re_form, rule=:gllvmtmb)
    estimates = [j == 0 ? fixed[i, 1] : conditional[i, j] for (i, j) in zip(rows, positions)]
    format === :r_vector && return estimates
    return format === :r_table ? (; unit=units, trait=responses, est=estimates) :
                                 (; unit=units, response=responses, est=estimates)
end

"""
    fitted(fit::ZiFit; y, type = :response, kwargs...)

Read fitted training values. Use `rule = :gllvmtmb, format = :r_vector`
for the R fitted-value vector. Pass `row_order` to use the original
long table's order.
"""
function fitted(fit::ZiFit; type=:response, newdata=nothing, kwargs...)
    newdata === nothing || throw(ArgumentError("Use predict to obtain zero-inflated predictions on newdata."))
    return predict(fit; type, kwargs...)
end

function _bridge_prediction_scale(type, newdata)
    newdata === nothing || throw(ArgumentError(
        "The R Julia-engine training view does not support newdata."))
    scale = Symbol(type)
    scale in (:link, :response) || throw(ArgumentError("type must be :link or :response."))
    return scale
end

function _bridge_prediction_names(names, n, prefix)
    labels = names === nothing ? nothing : string.(collect(names))
    labels = _bridge_names(labels, n, prefix)
    allunique(labels) || throw(ArgumentError("Prediction labels must be unique."))
    return labels
end

function _bridge_prediction_view(values, format, response_names, unit_names)
    format === :r_matrix &&
        return _GaussianNamedMatrix(values, copy(response_names), Tuple(unit_names))
    format === :r_table || throw(ArgumentError("Use format = :native, :r_matrix, or :r_table."))
    return (; trait = repeat(response_names; outer = length(unit_names)),
              unit = repeat(unit_names; inner = length(response_names)), est = vec(values))
end

"""
    residuals(object::WideGaussianFit{GllvmFit}; type = nothing, rule = :native)

Return the response-by-unit matrix of conditional training residuals.
The native default is the standardized Gaussian residual. Use
`rule = :gllvmtmb_julia` for the R Julia-engine response residual
default or specify `type = :pearson` to standardize it. Unmeasured
cells in the explicit rule return `missing`. Use
`type = :simulation_rank` with the same rule for the R Julia-engine
rank residual table, read through `diagnostic_table`.
"""
function residuals(object::WideGaussianFit{GllvmFit};
                   type::Union{Nothing,Symbol,AbstractString} = nothing, rule = :native, kwargs...)
    if rule === :native
        kind = type === nothing ? :dunnsmyth : Symbol(type)
        kind === :randomized_quantile && return _gaussian_diagnostic_residuals(object; kwargs...)
        kind === :simulation_rank && return _ordinary_gaussian_rank(object; kwargs...)
        return residuals(object.fit, object.responses; type = kind, X = object.design, kwargs...)
    end
    if rule === :gllvmtmb_julia && type !== nothing && Symbol(type) === :simulation_rank
        return _bridge_gaussian_rank(object; kwargs...)
    end
    kind = _bridge_residual_type(rule, type)
    all(==(:mask), keys(kwargs)) || throw(ArgumentError("Only mask is supported for this residual rule."))
    mean = predict(object)
    divisor = kind === :pearson ? object.fit.pars.σ_eps : 1.0
    return _bridge_observed_residuals(object.responses, mean, divisor, get(kwargs, :mask, nothing))
end

function _bridge_residual_type(rule, type)
    rule === :gllvmtmb_julia || throw(ArgumentError("Use rule = :gllvmtmb_julia for the R residuals."))
    kind = type === nothing ? :response : Symbol(type)
    kind in (:response, :pearson) || throw(ArgumentError("type must be :response or :pearson."))
    return kind
end

function _bridge_observed_residuals(y, mean, divisor, mask)
    available = .!ismissing.(y)
    if mask !== nothing
        size(mask) == size(y) || throw(DimensionMismatch("mask must match the response matrix."))
        available .&= mask
    end
    values = (y .- mean) ./ divisor
    return all(available) ? values : ifelse.(available, values, missing)
end

"""
    simulate(object::WideGaussianFit{GllvmFit}; nsim = 1,
             condition_on_RE = nothing, format = nothing, rng = nothing,
             rule = :native, seed = nothing, newdata = nothing, mask = nothing,
             level_order = nothing, loading_signs = nothing)

Simulate the retained training units from a wide Gaussian fit with
`latent(..., unique = false)`. The native default draws new latent scores
and observation errors. With `condition_on_RE = true`, retain the fitted
latent scores and draw observation errors only.

The default native array is indexed by response, unit and draw. Use
`format = :matrix` for one column per draw, with response varying fastest
within each unit. Unmeasured training cells remain `missing` in every
draw. Pass a Julia random number generator with `rng` for repeatable draws.

Set `rule = :gllvmtmb` for a matrix in the fitted row order, including
seeded native R simulation and the fitted response policy. For marginal
replay, `level_order` and `loading_signs` align factor levels and latent axes.
Fresh long rows draw around their conditional predictions in input order.

Set `rule = :gllvmtmb_julia` for the R Julia-engine conditional
simulation and its labeled response-by-unit matrix. A supplied
`seed` uses the R Gaussian stream. This rule accepts a training
`mask` and refuses fresh units and random-effect redraws.
"""
function simulate(object::WideGaussianFit{GllvmFit}; nsim = 1,
                  condition_on_RE::Union{Nothing,Bool} = nothing,
                  format::Union{Nothing,Symbol} = nothing,
                  rng::Union{Nothing,AbstractRNG} = nothing,
                  rule = :native, seed = nothing, newdata = nothing, mask = nothing,
                  level_order=nothing, loading_signs=nothing)
    nsim isa Integer && !(nsim isa Bool) && 1 <= nsim <= typemax(Int) ||
        throw(ArgumentError("nsim must be a positive integer"))
    if rule === :gllvmtmb
        mask === nothing ||
            throw(ArgumentError("Use the fitted response mask for rule = :gllvmtmb."))
        format in (nothing, :matrix) || throw(ArgumentError("Use format = :matrix for rule = :gllvmtmb."))
        newdata === nothing || return _ordinary_gaussian_fresh_draws(object, object.fit,
                                                newdata, nsim, seed, rng, level_order, loading_signs)
        data = _ordinary_gaussian_draw_data(object)
        return _ordinary_gaussian_simulations(data, nsim, seed, rng,
            something(condition_on_RE, false), level_order, loading_signs)
    end
    level_order === nothing && loading_signs === nothing ||
        throw(ArgumentError("Level order and loading signs require rule = :gllvmtmb."))
    if rule === :gllvmtmb_julia
        return _bridge_gaussian_simulate(object; nsim = Int(nsim), seed, rng,
            condition_on_RE = something(condition_on_RE, true),
            format = something(format, :r_matrix), newdata, mask)
    end
    rule === :native || throw(ArgumentError("Use rule = :native, :gllvmtmb, or :gllvmtmb_julia."))
    all(isnothing, (seed, newdata, mask)) || throw(ArgumentError(
        "The native simulation accepts rng for repeatable draws and uses the retained training mask."))
    condition_on_RE = something(condition_on_RE, false)
    format = something(format, :array)
    rng = something(rng, default_rng())
    format in (:array, :matrix) || throw(ArgumentError("format must be :array or :matrix."))
    p, n = size(object.responses)
    T = eltype(object.responses)
    result = Array{T}(undef, p, n, Int(nsim))
    if condition_on_RE
        conditional_mean = predict(object)
        residual_sd = object.fit.pars.σ_eps
        for draw in axes(result, 3)
            result[:, :, draw] = conditional_mean .+ residual_sd .* randn(rng, p, n)
        end
    else
        for draw in axes(result, 3)
            result[:, :, draw] = simulate(object.fit, n; rng, X = object.design)
        end
    end
    if Missing <: T
        mask = ismissing.(object.responses)
        for draw in axes(result, 3)
            view(result, :, :, draw)[mask] .= missing
        end
    end
    return format === :matrix ? reshape(result, p * n, Int(nsim)) : result
end

include("r_api_wide_gaussian_simulation.jl")
include("r_api_r_poisson_rng.jl")
include("r_api_poisson_simulation.jl")
include("r_api_count_missing.jl")
include("r_api_r_binomial_rng.jl")
include("r_api_binomial_simulation.jl")
include("r_api_r_gamma_rng.jl")
include("r_api_r_beta_rng.jl")
include("r_api_grouped_simulation.jl")
include("r_api_zi_simulation.jl")
include("r_api_isdm_simulation.jl")

"""
    coef(fit::WideGaussianFit{GllvmFit}; format = :native)

Return the fixed-effect estimates in the order of the columns in
`responses(...)` for a wide Gaussian fit with `unique = false`.
Use `format = :r_list` for the Julia-engine coefficient list from R,
with named `alpha` intercepts and row-labeled, rotated `loadings`.
"""
function coef(object::WideGaussianFit{GllvmFit}; format = :native)
    format in (:native, "native") && return coef(object.fit)
    _check_bridge_coef_format(format)
    return _bridge_coef_list(object.fit, coef(object.fit), copy(object.traits))
end

"""
    coef(fit::WideGaussianFit{GaussianPerVarFit})

Return fixed intercepts in the fitted response order. Wide Gaussian
formulas use the columns in `responses(...)`. Long independent Gaussian
formulas use the sorted response labels.
"""
coef(fit::WideGaussianFit{GaussianPerVarFit}) = copy(fit.fit.β)

function coef(fit::PoissonFit; format = :native, response_names = nothing)
    format in (:native, "native") && response_names === nothing && return copy(fit.β)
    _check_bridge_coef_format(format)
    _check_bridge_poisson_postfit(fit)
    names = _bridge_names(response_names, length(fit.β), "trait")
    return _bridge_coef_list(fit, copy(fit.β), names)
end

function _check_bridge_coef_format(format)
    format in (:r_list, "r_list") || throw(ArgumentError(
        "Use format = :native or :r_list. response_names is for :r_list."))
end

function _bridge_coef_list(fit, alpha, names)
    loadings = getLoadings(fit; rotate = true)
    axes_names = Tuple("LV$j" for j in axes(loadings, 2))
    return (; alpha = _GaussianNamedVector(alpha, names),
              loadings = _GaussianNamedMatrix(loadings, copy(names), axes_names))
end

function _check_bridge_poisson_postfit(fit::PoissonFit)
    fit.optimizer_info !== nothing && fit.integration === nothing &&
        fit.link isa LogLink && fit.alpha_lv === nothing && fit.offset === nothing &&
        fit.weights === nothing || throw(ArgumentError(
        "This R Julia-engine report requires an ordinary unweighted Poisson log-link Laplace fit without offsets or latent predictors."))
end

"""
    vcov(fit::WideGaussianFit{GllvmFit}; parm = nothing, corr = false)

Estimate covariance using the retained training responses and design. The
default returns the full Julia working-scale parameter covariance. Use
`parm = :fixed` for the fixed-effect block returned by R's `vcov(fit)`.
Use `corr = true` for correlations among the selected estimates.
"""
function vcov(object::WideGaussianFit{GllvmFit}; parm = nothing, corr::Bool = false)
    selection = parm === :fixed ? ["beta[$i]" for i in eachindex(object.traits)] : parm
    covariance = vcov(object.fit, object.responses; X = object.design, parm = selection)
    return corr ? _wald_covariance_correlations(covariance) : covariance
end

function _wald_covariance_correlations(covariance)
    variances = diag(covariance)
    valid = isfinite.(variances) .& (variances .> 0)
    result = fill(NaN, size(covariance))
    result[valid, valid] = _cov2cor(covariance[valid, valid])
    for i in findall(valid)
        result[i, i] = 1.0
    end
    return result
end

"""
    vcov(fit::PoissonFit; parm = :fixed, corr = false, format = :native,
         response_names = nothing)

Read fixed-effect covariance from the saved responses and mask of an ordinary
Poisson quadrature fit. Use `parm = nothing` for the full working-scale
covariance, or use a native term selector. Set `corr = true` for correlations.
For the fixed-effect block, use `format = :matrix` for named axes and pass
`response_names` in fitted order to replace the default coefficient labels.
"""
function StatsAPI.vcov(fit::PoissonFit; parm = :fixed, corr::Bool = false,
                       format::Symbol = :native, response_names = nothing)
    _is_poisson_aghq(fit) || throw(ArgumentError(
        "Supply the original responses in vcov(fit, Y) for a Laplace Poisson fit."))
    format in (:native, :matrix) || throw(ArgumentError("Use format = :native or :matrix."))
    if format === :matrix
        parm === :fixed || throw(ArgumentError("The named covariance matrix requires parm = :fixed."))
    else
        response_names === nothing || throw(ArgumentError("response_names requires format = :matrix."))
    end
    data = fit.integration.data
    selection = parm === :fixed ? :beta : parm
    covariance = vcov(fit, data.responses; parm = selection, mask = data.mask)
    values = corr ? _wald_covariance_correlations(covariance) : covariance
    format === :native && return values
    labels = response_names === nothing ? ["beta[$i]" for i in eachindex(fit.β)] :
             _bridge_prediction_names(response_names, length(fit.β), "response")
    return _GaussianNamedMatrix(values, labels, Tuple(labels))
end

dof(object::WideGaussianFit) = dof(object.fit)
dof(object::WideGaussianFit{GaussianPerVarFit}) =
    object.common_unique ? length(object.fit.β) + 1 : dof(object.fit)
nobs(object::WideGaussianFit) = nobs(object.fit, object.responses)
aic(object::WideGaussianFit{GllvmFit}) = aic(object.fit)
bic(object::WideGaussianFit{GllvmFit}) = bic(object.fit, object.responses)
deviance(object::WideGaussianFit{GllvmFit}) = deviance(object.fit)

function loglikelihood(object::WideGaussianFit; format = :native)
    value = _loglik(object.fit)
    format in (:native, "native") && return value
    _check_bridge_loglikelihood_format(format)
    (object.fit isa Union{GllvmFit,_KnownScaleGaussianDepFit} ||
        size(_loadings(object.fit), 2) == 0) || throw(ArgumentError(
        "This report requires a Gaussian fit with unique = false, an independent unit diagonal or a known-scale dep term."))
    return (; loglikelihood = value, df = dof(object), nobs = nobs(object))
end

function loglikelihood(fit::PoissonFit; format = :native, y = nothing)
    value = _loglik(fit)
    if format in (:native, "native") && y === nothing
        _warn_ic_not_converged!(fit)
        return value
    end
    _check_bridge_loglikelihood_format(format)
    _check_bridge_poisson_postfit(fit)
    y isa AbstractMatrix && size(y, 1) == length(fit.β) || throw(ArgumentError(
        "Supply the original response matrix as y, with one row per response."))
    return (; loglikelihood = value, df = dof(fit), nobs = nobs(fit, y))
end

function _check_bridge_loglikelihood_format(format)
    format in (:report, "report") || throw(ArgumentError(
        "Use format = :native or :report. The y keyword is for :report."))
end

"""
    nobs(fit::ZiFit)

Return the number of count cells in the training grid retained by a wide or
long zero-inflated formula fit. A supplied grouped-binomial cell with zero
trials counts as a row, although it contributes no binomial information.
For a fit constructed from a matrix, use `nobs(fit, Y)`.
"""
function nobs(fit::ZiFit)
    grid = fit.training
    grid === nothing && throw(ArgumentError(
        "nobs requires a retained zero-inflated formula fit or the original response matrix. Use nobs(fit, Y) for a matrix fit."))
    return length(grid.values)
end

"""
    dof_residual(fit)
    dof_residual(fit, Y; mask = nothing)

Return the fitted observation count minus the number of freely estimated
parameters, following `df.residual()` in R's gllvmTMB. This count uses the
same parameter definition as the likelihood criteria and can be negative.
Supply the original response matrix and observation mask for fits that need
them for `nobs`. This method supports Gaussian and zero-inflated count fits,
and Poisson or binomial fits that retain a likelihood-fitting record.
Non-unit Poisson likelihood weights propagate the ordinary likelihood refusal.
"""
function dof_residual(fit::Union{GllvmFit,WideGaussianFit,GaussianSourcesFit,PoissonFit,BinomialFit,ZiFit})
    _check_residual_likelihood(fit)
    return _residual_observation_count(fit) - dof(fit)
end

# Laplace and AGHQ fitters retain diagnostics that the legacy VA constructors omit.
_has_residual_likelihood(::Union{GllvmFit,WideGaussianFit,GaussianPerVarFit,GaussianSourcesFit,ZiFit}) = true
_has_residual_likelihood(fit::PoissonFit) =
    fit.optimizer_info !== nothing || fit.integration !== nothing
_has_residual_likelihood(fit::BinomialFit) =
    fit.saturation !== nothing || fit.integration !== nothing

function _check_residual_likelihood(fit)
    _has_residual_likelihood(fit) ||
        throw(ArgumentError("dof_residual requires a retained likelihood-fitting record. Variational and older count fits can share the same fit type."))
    loglikelihood(fit)
    return nothing
end

_residual_observation_count(fit) = nobs(fit)
function _residual_observation_count(fit::GllvmFit)
    _has_gaussian_record(fit) && return count(fit.integration.data.mask)
    return nobs(fit)
end

function dof_residual(fit::Union{GllvmFit,GaussianPerVarFit,PoissonFit,BinomialFit,ZiFit},
                      Y::AbstractMatrix; mask = nothing)
    _check_residual_likelihood(fit)
    mask === nothing || size(mask) == size(Y) ||
        throw(DimensionMismatch("mask must have the same size as the response matrix."))
    return nobs(fit, Y; mask) - dof(fit)
end

"""
    modelmatrix(fit::ZiFit)

Return the count-intercept design for a wide or long zero-inflated formula
fit. The columns follow the fitted response order. The rows run through the
responses within each fitted unit and include all supplied count cells.
"""
function modelmatrix(fit::ZiFit)
    grid = _zi_report_grid(fit, :modelmatrix)
    responses, units = size(grid.values)
    return repeat(Matrix{Float64}(I, responses, responses), units, 1)
end

"""
    modelmatrix(fit::WideGaussianFit; rule=:native)
    modelmatrix(fit::GllvmFit; rule=:native)
    modelmatrix(fit::GaussianSourcesFit)

Return the retained fixed-effect design as an observation-by-coefficient
matrix, omitting unmeasured cells. Responses vary within each unit.
A wide fit follows the input order. A long formula fit follows the
sorted unit and response labels used to build the model grid. A quoted
Gaussian source fit follows the submitted row order.

On the checked bridge routes, `rule=:gllvmtmb_julia` reproduces the
training-design error from the pinned R Julia engine.
"""
function modelmatrix(object::WideGaussianFit; rule=:native)
    _check_training_design_rule(rule)
    p, n = size(object.responses)
    design = object.design === nothing ? _trait_intercept_design(p, n) : object.design
    return _measured_design_matrix(design, .!ismissing.(object.responses))
end

function modelmatrix(fit::GllvmFit; rule=:native)
    _check_training_design_rule(rule)
    haskey(fit.pars, :training_frame) && return copy(fit.pars.training_frame.design)
    _has_gaussian_record(fit) ||
        throw(ArgumentError("modelmatrix requires a Gaussian fit that retained its training design."))
    training = fit.integration.data
    return _measured_design_matrix(training.design, training.mask)
end

function modelmatrix(fit::GaussianSourcesFit)
    frame = fit.prediction_frame
    return frame === nothing ? copy(fit.mean_design) : fit.mean_design[frame.order, :]
end

_measured_design_matrix(design, mask) =
    reshape(design, length(mask), size(design, 3))[vec(mask), :]

function _retain_gaussian_frame(fit::GllvmFit, formula, cols, row_order, response_key,
                                site_data, contrasts, Y; replay = nothing, comparison = nothing)
    observed = _training_gaussian_mask(fit, Y)
    observed === nothing && (observed = .!ismissing.(Y))
    row_indices = row_order[vec(observed)]
    intercept = !StatsModels.omitsintercept(formula.rhs)
    rhs = formula.rhs isa Tuple ? formula.rhs : (formula.rhs,)
    predictors = Tuple(t for t in rhs if !(t isa ConstantTerm))
    response_term = intercept ? (Term(response_key),) : ()
    fixed_formula = FormulaTerm(formula.lhs, (ConstantTerm(0), response_term..., predictors...))
    names = (formula.lhs.sym, (intercept ? (response_key,) : ())..., keys(site_data)...)
    frame = NamedTuple{names}(map(key -> collect(getproperty(cols, key)[row_indices]), names))
    design = if _has_gaussian_record(fit)
        training = fit.integration.data
        _measured_design_matrix(training.design, training.mask)
    else
        p, n = size(Y)
        X = _pervar_formula_design(formula.rhs, site_data, p, n; contrasts)
        _measured_design_matrix(X, observed)
    end
    prediction = (; intercept, rhs = _gaussian_fresh_rhs(formula.rhs, site_data, contrasts))
    training_frame = (; frame, formula = deepcopy(fixed_formula), design, replay, comparison,
                      prediction, row_order = copy(row_order))
    return GllvmFit(fit.model, (; fit.pars..., training_frame), fit.logLik, fit.n_iter,
                    fit.converged, fit.optim_result, fit.cputime, fit.integration,
                    fit.optimizer_info, fit.convergence)
end

"""
    update(fit::GllvmFit; data, formula, evaluate = true)

Replay a long Gaussian prior-table fit made with `keep_data = true`. Omitted
inputs come from the saved fit, including the original prior table and fitting
options. Replace `data` or `formula` to refit with the same priors. The Gaussian
prior route requires an intercept-only formula with `K = 0`.

With `evaluate = false` return an executable Julia call expression.
An ordinary fit or a prior-table fit without a saved call cannot be replayed.
"""
function update(fit::GllvmFit; data = nothing, formula = nothing, evaluate::Bool = true)
    training = get(fit.pars, :training_frame, nothing)
    replay = training === nothing ? nothing : get(training, :replay, nothing)
    replay === nothing && throw(ArgumentError(
        "update requires a temporal fit or a long Gaussian prior-table fit made with keep_data = true."))
    table = data === nothing ? deepcopy(replay.data) : data
    form = deepcopy(formula === nothing ? replay.formula : formula)
    options = deepcopy(replay.options)
    evaluate && return gllvm(form, table; options...)
    keywords = Expr(:parameters, (Expr(:kw, k, QuoteNode(v)) for (k, v) in pairs(options))...)
    return Expr(:call, GlobalRef(@__MODULE__, :gllvm), keywords, QuoteNode(form), QuoteNode(table))
end

function _gaussian_training_frame(fit::GllvmFit)
    haskey(fit.pars, :training_frame) ||
        throw(ArgumentError("Fit a long Gaussian formula with keep_data = true to retain its training frame and terms."))
    return fit.pars.training_frame
end

"""
    standard_errors(fit::GllvmFit)

Return a Wald standard-error table using the fit's retained Gaussian data.
For a long formula fit, use `keep_data = true` when the fitting engine does
not already retain the response grid and design. The complete-data formula
route requires a retained fixed-effect design. Use `standard_errors(fit, Y;
X)` when the required data were not retained.

For a retained Gaussian intercept-only prior-table fit, the reported local
uncertainty uses the curvature of the fitted likelihood plus prior. Its
residual-SD estimate is on the natural scale and its standard error is on the
log scale, as for the explicit-data Wald table.

R's `standard_errors(fit)` returns a fit with the report attached. Julia
returns the table and leaves the fit available for other post-fit calls.
"""
function standard_errors(fit::GllvmFit)
    if _has_gaussian_record(fit)
        return standard_errors(fit, fit.integration.data.responses)
    end
    training = get(fit.pars, :training_frame, nothing)
    if training === nothing || size(training.design, 2) == 0
        throw(ArgumentError("standard_errors requires retained Gaussian data and design. Pass the fitted Y and any design explicitly."))
    end
    values = getproperty(training.frame, training.formula.lhs.sym)
    Y = reshape(Float64.(values), fit.model.p, :)
    if haskey(fit.pars, :prior_resolution)
        return _gaussian_prior_standard_errors(fit, Y)
    end
    X = reshape(training.design, size(Y)..., size(training.design, 2))
    return standard_errors(fit, Y; X)
end

# The ordinary report methods reuse the explicit-data inference methods. A
# retained integration record includes the original mask and offset.
_gaussian_report_data(fit::WideGaussianFit{GllvmFit}) = (; Y = fit.responses, X = fit.design)
function _gaussian_report_data(fit::GllvmFit)
    if _has_gaussian_record(fit)
        return (; Y = fit.integration.data.responses, X = fit.integration.data.design)
    end
    saved = get(fit.pars, :training_frame, nothing)
    saved === nothing && throw(ArgumentError(
        "Gaussian reporting requires retained training data. Use keep_data = true when fitting a long formula, or pass Y and X explicitly."))
    values = getproperty(saved.frame, saved.formula.lhs.sym)
    Y = reshape(Float64.(values), fit.model.p, :)
    X = size(saved.design, 2) == 0 ? nothing :
        reshape(saved.design, size(Y)..., size(saved.design, 2))
    return (; Y, X)
end

function _ordinary_gaussian_report(fit::GllvmFit)
    haskey(fit.pars, :prior_resolution) && throw(ArgumentError(
        "This report requires an unpenalized Gaussian fit. Use standard_errors(fit) for the retained prior fit."))
    return _gaussian_report_data(fit)
end

function _bridge_tidy(coef, effects, conf_int)
    conf_int && throw(ArgumentError(
        "tidy with conf_int = true is unavailable for the R Julia-engine report. Use confint(...; rule = :gllvmtmb_julia, method = :wald)."))
    effects isa AbstractString && (effects = Symbol(effects))
    effects === :cutpoint && return (; term = String[], estimate = Float64[])
    names = coef.alpha.names
    if effects === :fixed
        keep = findall(isfinite, coef.alpha)
        isempty(keep) && return (; term = String[], estimate = Float64[])
        return (; term = "trait" .* names[keep], estimate = coef.alpha.values[keep],
                 var"std.error" = fill(NaN, length(keep)),
                 inference_status = fill("point_estimate_only_julia_bridge", length(keep)))
    end
    effects === :ran_pars || throw(ArgumentError("Use effects = :fixed, :ran_pars, or :cutpoint."))
    size(coef.loadings, 2) == 0 && return (; term = String[], estimate = Float64[])
    return (; term = ["sd_global[$name]" for name in names],
             estimate = sqrt.(vec(sum(abs2, coef.loadings; dims = 2))))
end

"""
    tidy(fit::WideGaussianFit; effects = :fixed, conf_int = false, conf_level = 0.95,
         rule = :native)
    tidy(fit::GllvmFit; effects = :fixed, conf_int = false, conf_level = 0.95)

Report Gaussian fitted coefficients with the original data and design.
For a long fit without an integration record, fit with `keep_data = true`
or use the explicit-data `tidy(fit, Y; X)` method. Supply `"fixed"` or
`:fixed` to select the fixed effects. `conf_int = true` includes Wald
intervals. The result uses the existing Julia row format.

On complete wide Gaussian fits, `rule = :gllvmtmb_julia` returns the R
Julia-engine table as named columns. Use `confint` for intervals on this rule.
"""
function tidy(fit::Union{WideGaussianFit{GllvmFit},GllvmFit};
              effects = :fixed, conf_int::Bool = false, conf_level::Real = 0.95,
              rule::Symbol = :native)
    if rule === :gllvmtmb_julia
        fit isa WideGaussianFit || throw(ArgumentError(
            "The R Julia-engine tidy rule requires a complete wide Gaussian fit."))
        _require_complete_y("R Julia-engine tidy", fit.responses)
        return _bridge_tidy(coef(fit; format = :r_list), effects, conf_int)
    end
    rule === :native || throw(ArgumentError("Use rule = :native or :gllvmtmb_julia."))
    data = fit isa GllvmFit ? _ordinary_gaussian_report(fit) : _gaussian_report_data(fit)
    core = fit isa GllvmFit ? fit : fit.fit
    effects = effects isa AbstractString ? Symbol(effects) : effects
    return tidy(core, data.Y; X = data.X, effects, conf_int, conf_level)
end

"""
    tidy(fit::PoissonFit; rule = :gllvmtmb_julia, effects = :fixed, response_names = nothing,
         conf_int = false, conf_level = 0.95)

Read the R Julia-engine point-estimate table for an ordinary Poisson fit.
Supply the fitted response names in formula order. Use `effects = :ran_pars`
for latent SDs and `confint` for Wald intervals.
"""
function tidy(fit::PoissonFit; rule::Symbol, effects = :fixed, response_names = nothing,
              conf_int::Bool = false, conf_level::Real = 0.95)
    rule === :gllvmtmb_julia || throw(ArgumentError("Use rule = :gllvmtmb_julia on this fit."))
    return _bridge_tidy(coef(fit; format = :r_list, response_names), effects, conf_int)
end

struct _JuliaBridgeSummary{H,C,V,S}
    header::H
    coefficients::C
    covariance::V
    status::S
end

function _bridge_summary(family, model, coefficients, Σ, corr, comm, n_units,
                         nobs, df, ll, converged, missing_response)
    names = coefficients.alpha.names
    header = (; engine = "julia", family, families = fill(family, length(names)), model,
              d = size(coefficients.loadings, 2), n_traits = length(names), n_units,
              nobs, df, logLik = ll, AIC = 2df - 2ll, BIC = df * log(nobs) - 2ll,
              converged, message = converged ? "converged" : "not converged", missing_response)
    covariance = (; Sigma = _GaussianNamedMatrix(Matrix(Σ), copy(names), Tuple(names)),
                   correlation = _GaussianNamedMatrix(Matrix(corr), copy(names), Tuple(names)),
                   communality = _GaussianNamedVector(collect(comm), copy(names)))
    status = (; partial = true, note = "", ci_status = nothing, ci_method = nothing,
              ci_level = nothing, ci_note = nothing)
    return _JuliaBridgeSummary(header, coefficients, covariance, status)
end

function _show_bridge_summary_table(io, values, names, columns, digits)
    println(io, " ", join(columns, "  "))
    for (name, values_row) in zip(names, eachrow(values))
        text = join((@sprintf("%.*f", max(0, digits), round(x; digits)) for x in values_row), "  ")
        println(io, name, "  ", text)
    end
end

function Base.show(io::IO, report::_JuliaBridgeSummary; digits::Integer = 3)
    h = report.header
    println(io, "gllvmTMB Julia bridge summary")
    println(io, "  family: $(h.family) | model: $(h.model) | K = $(h.d) | $(h.n_traits) traits x $(h.n_units) units")
    println(io, @sprintf("  logLik = %.4f | df = %d | nobs = %d | AIC = %.2f | BIC = %.2f",
                         h.logLik, h.df, h.nobs, h.AIC, h.BIC))
    println(io, "  converged = $(uppercase(string(h.converged))) | missing response mask = $(uppercase(string(h.missing_response)))")
    coefficients = report.coefficients
    println(io, "\nTrait intercept / mean parameter:")
    _show_bridge_summary_table(io, reshape(coefficients.alpha.values, :, 1), coefficients.alpha.names,
                               ("trait  alpha",), digits)
    if h.d > 0
        println(io, "\nLoadings:")
        _show_bridge_summary_table(io, coefficients.loadings, coefficients.loadings.rownames,
                                   ("[,$i]" for i in 1:h.d), digits)
    end
    println(io, "\nTrait correlation:")
    corr = report.covariance.correlation
    _show_bridge_summary_table(io, corr, corr.rownames, corr.colnames, digits)
end

Base.show(io::IO, ::MIME"text/plain", report::_JuliaBridgeSummary) = show(io, report)

"""
    summary(fit::WideGaussianFit; rule = :native)
    summary(fit::GllvmFit; report = true)

Summarize the fitted Gaussian model, including convergence, likelihood,
fixed effects and uncertainty, using retained training data. On a long
core fit use `report = true` for the structured result. Its ordinary
concise Julia summary is still the default. Use `summary(fit, Y; X)` to
provide the fitted response and design explicitly.

On a complete wide fit, `rule = :gllvmtmb_julia` returns the R
Julia-engine header, coefficients, covariance and partial-report status.
"""
function Base.summary(fit::WideGaussianFit{GllvmFit}; rule::Symbol = :native)
    if rule === :gllvmtmb_julia
        _require_complete_y("R Julia-engine summary", fit.responses)
        return _bridge_summary("gaussian", "gaussian_rr", coef(fit; format = :r_list),
            sigma_y_site(fit.fit), correlation(fit.fit), communality(fit.fit; denominator = :site),
            size(fit.responses, 2), nobs(fit), dof(fit), loglikelihood(fit), fit.fit.converged, false)
    end
    rule === :native || throw(ArgumentError("Use rule = :native or :gllvmtmb_julia."))
    data = _gaussian_report_data(fit)
    return summary(fit.fit, data.Y; X = data.X)
end

"""
    summary(fit::PoissonFit, Y; rule = :gllvmtmb_julia, response_names = nothing, mask = nothing)

Read the R Julia-engine summary for an ordinary Poisson fit. Supply the
training response matrix, with its fitted mask where applicable, and the
response names in formula order. Likelihood criteria count measured cells.
"""
function Base.summary(fit::PoissonFit, Y::AbstractMatrix; rule::Symbol, response_names = nothing,
                      mask = nothing)
    rule === :gllvmtmb_julia || throw(ArgumentError("Use rule = :gllvmtmb_julia on this fit."))
    coefficients = coef(fit; format = :r_list, response_names)
    size(Y, 1) == length(coefficients.alpha) ||
        throw(DimensionMismatch("The response matrix must have one row per fitted response."))
    observed = _bridge_simulation_observed(Y, mask)
    Σ = sigma_y_site(fit, Y; mask = observed)
    shared = vec(sum(abs2, fit.Λ; dims = 2))
    comm = _safe_ratio.(shared, diag(Σ))
    return _bridge_summary("poisson", "poisson_rr", coefficients,
        Σ, _latent_correlation(Σ), comm, size(Y, 2), count(observed), dof(fit),
        fit.loglik, fit.converged, !all(observed))
end

function _retained_gaussian_summary(fit::GllvmFit)
    data = _ordinary_gaussian_report(fit)
    return summary(fit, data.Y; X = data.X)
end

function _gaussian_comparison_data(object::WideGaussianFit{GllvmFit})
    return _gaussian_comparison_data(object.fit, _gaussian_report_data(object),
                                     object.traits, object.units)
end
function _gaussian_comparison_data(fit::GllvmFit)
    saved = get(fit.pars, :training_frame, nothing)
    info = saved === nothing ? nothing : get(saved, :comparison, nothing)
    info === nothing && throw(ArgumentError(
        "anova requires fitted response and unit labels. Use keep_data = true on each long Gaussian fit."))
    info.ordinary || throw(ArgumentError(
        "anova requires ordinary unpenalized Gaussian fits without loading constraints."))
    return _gaussian_comparison_data(fit, _gaussian_report_data(fit), info.responses, info.units)
end

function _gaussian_comparison_data(fit, data, responses, units)
    model = fit.model
    model.K_W == 0 && model.K_phy == 0 && !model.has_diag && !model.has_phy_unique ||
        throw(ArgumentError("anova supports Gaussian fits with a single loadings-only latent tier."))
    any(something(get(fit.pars, :β_fixed, nothing), ())) &&
        throw(ArgumentError("anova does not compare fixed coefficient constraints on this route."))
    record = _has_gaussian_record(fit) ? fit.integration.data : nothing
    mask = record === nothing ? .!ismissing.(data.Y) : record.mask
    design = data.X === nothing ? zeros(size(data.Y)..., 0) : data.X
    offset = record === nothing ? zeros(size(data.Y)) : record.offset
    engine = record === nothing ? :laplace : fit.integration.actual
    return (; fit, responses, units, mask, values = data.Y[mask],
            offset = offset[mask], design = _measured_design_matrix(design, mask), engine)
end

"""
    anova(fits...; test = :chibar)

Compare ordinary Gaussian ML fits using the original response and unit
labels, measured values, offsets, and fixed-effect design. Use quoted
wide `gllvm` fits or long Gaussian fits made with `keep_data = true`.
The models are sorted by free parameter count. A single latent-rank
step with the same fixed effects uses the chi-bar-square approximation
by default. A nested fixed-effect step uses the usual chi-square test.
Use `:chisq` to request chi-square or `:none` for statistics without
p-values. The corresponding strings are also accepted. Compound model
changes and a change from no latent term to a latent term have no p-value. This returns the native `GllvmAnovaTable`.
"""
function anova(first_fit::Union{WideGaussianFit{GllvmFit},GllvmFit},
               other_fits::Union{WideGaussianFit{GllvmFit},GllvmFit}...;
               test::Union{Symbol,AbstractString} = :chibar)
    isempty(other_fits) && throw(ArgumentError("anova needs at least two fits to compare."))
    data = map(_gaussian_comparison_data, (first_fit, other_fits...))
    ref = first(data)
    for other in Base.tail(data)
        isequal(other.responses, ref.responses) && isequal(other.units, ref.units) &&
            other.mask == ref.mask && isequal(other.values, ref.values) ||
            throw(ArgumentError("anova requires the same fitted response values, units, and observation mask."))
        isequal(other.offset, ref.offset) ||
            throw(ArgumentError("anova requires the same fitted offsets."))
        other.engine === ref.engine ||
            throw(ArgumentError("anova requires the same integration engine for each fit."))
    end
    table = gllvm_anova(map(d -> d.fit, data)...; test = Symbol(test))
    ordered = sort(collect(data); by = d -> dof(d.fit))
    for i in 2:length(ordered)
        previous, current = ordered[i - 1], ordered[i]
        same_design = previous.design == current.design
        same_design || all(x -> any(y -> x == y, eachcol(current.design)), eachcol(previous.design)) ||
            throw(ArgumentError("anova requires nested fixed-effect designs on the fitted rows."))
        previous_rank, current_rank = previous.fit.model.K, current.fit.model.K
        if previous_rank != current_rank && (!same_design || previous_rank == 0)
            table.test[i] = "refused"
            table.pvalue[i] = missing
            table.note[i] = previous_rank == 0 ?
                "Adding a latent term changes the fitted model structure. The rank-step reference is not applied." :
                "Compare fixed effects and latent rank in separate steps."
        end
    end
    return table
end

function _gaussian_prior_standard_errors(fit::GllvmFit, Y)
    θ = fit.pars.θ_packed
    resolution = fit.pars.prior_resolution
    objective = θ -> _gllvm_gaussian_intercept_prior_objective(θ, Y, resolution)
    H = _fit_objective_hessian(objective, θ)
    _, se, pd_hessian = _gaussian_wald_covariance_from_hessian(H, length(θ))
    term, kinds = _confint_all_term_names(fit)
    estimate = [kind === :log_sd ? exp(x) : x for (x, kind) in zip(θ, kinds)]
    return (; term, estimate, se, pd_hessian)
end

"""
    modelframe(fit)
    modelframe(fit::Union{WideGaussianFit,GllvmFit}; rule=:native)

Return the measured training rows as a named tuple of columns. Wide Gaussian
fits return `value` and `response` in the same row order as `modelmatrix(fit)`.
For a long Gaussian fit made with `keep_data = true`, the columns use the
fitted measurement, response label, and predictor names.

Pass `rule=:gllvmtmb_julia` on a checked bridge route to request the
pinned R Julia-engine contract. Its fit object lacks the formula and
training data needed to build a frame.
"""
function modelframe(fit::WideGaussianFit; rule=:native)
    _check_training_design_rule(rule)
    observed = vec(.!ismissing.(fit.responses))
    return (; value = vec(fit.responses)[observed],
            response = repeat(fit.traits, length(fit.units))[observed])
end

function modelframe(fit::GllvmFit; rule=:native)
    _check_training_design_rule(rule)
    return map(copy, _gaussian_training_frame(fit).frame)
end

"""
    modelframe(fit::GaussianSourcesFit; format=:native)

Return the measured training outcome, response labels and fixed predictors
for a quoted Gaussian source fit, in the same order as `modelmatrix(fit)`.
Wide fits use `value` and `response`. Long fits keep their input column
names. Use `format=:r_table` for the legacy R response label `trait`
and the wide outcome name `.y_wide_`.
"""
function modelframe(fit::GaussianSourcesFit; format=:native)
    format in (:native, :r_table) || throw(ArgumentError("Use format=:native or :r_table."))
    frame, y = fit.prediction_frame, fit.observed_response
    (frame === nothing || y === nothing) &&
        throw(ArgumentError("modelframe requires a quoted Gaussian source fit with retained measurements."))
    outcome = frame.wide && format === :r_table ? Symbol(".y_wide_") : frame.outcome
    response = format === :r_table ? :trait : frame.response
    names = (outcome, response, keys(frame.predictors)...)
    allunique(names) || throw(ArgumentError("Model frame column names must be distinct; use the native format."))
    labels = [frame.responses[mod1(i, length(frame.responses))] for i in frame.order]
    return NamedTuple{names}((y[frame.order], labels, values(map(copy, frame.predictors))...))
end

"""
    terms(fit)
    terms(fit::Union{WideGaussianFit,GllvmFit}; rule=:native)

Return the fitted fixed-effect formula as a Julia `FormulaTerm`.
The formula lists the response indicator for the separate response
intercepts and the covariate terms used at fitting. Use
`keep_data = true` on a long Gaussian formula fit to preserve its terms.
With `rule=:gllvmtmb_julia`, the checked bridge routes raise the
pinned R Julia-engine training-design error.
"""
function terms(::WideGaussianFit; rule=:native)
    _check_training_design_rule(rule)
    return @formula(value ~ 0 + response)
end

function terms(fit::GllvmFit; rule=:native)
    _check_training_design_rule(rule)
    return deepcopy(_gaussian_training_frame(fit).formula)
end

function _check_training_design_rule(rule)
    rule === :native && return nothing
    rule === :gllvmtmb_julia ||
        throw(ArgumentError("Use rule = :native or :gllvmtmb_julia."))
    throw(ArgumentError("Cannot rebuild the fixed-effect model frame from this fit. " *
                        "The pinned R Julia-engine fit stores no formula or training data."))
end

const _BridgeBareTrainingFit = Union{PoissonFit,BinomialFit,NB1GroupedFit,NBGroupedFit,
                                     GammaGroupedFit,BetaGroupedFit,OrdinalPerTraitFit,MixedFamilyFit}

function _bare_training_design(accessor, fit, rule)
    _check_training_design_rule(rule)
    throw(MethodError(accessor, (fit,)))
end

modelmatrix(fit::_BridgeBareTrainingFit; rule=:native) =
    _bare_training_design(modelmatrix, fit, rule)
modelframe(fit::_BridgeBareTrainingFit; rule=:native) =
    _bare_training_design(modelframe, fit, rule)
terms(fit::_BridgeBareTrainingFit; rule=:native) =
    _bare_training_design(terms, fit, rule)

include("r_api_kernel_formula.jl")
include("r_api_extractors.jl")
include("r_api_rotated_plot.jl")
include("r_api_independent_gaussian.jl")
include("r_api_dependent_gaussian.jl")
include("r_api_gaussian_fresh.jl")
include("r_api_confirmatory_loading.jl")
include("r_api_loading_eye.jl")
include("r_api_family_descriptors.jl")
include("families/tab.jl")
include("r_api_tab.jl")
include("r_api_bootstrap_sigma.jl")
include("r_api_ridge_path.jl")
include("r_api_known_sampling.jl")
include("r_api_exact_kernel_pair.jl")
include("r_api_twolevel.jl")
include("r_api_fit_plot.jl")
include("r_api_lv_unique.jl")
include("r_api_lv_formula.jl")
include("r_api_lv_poisson.jl")
include("r_api_lv_nb2.jl")
include("r_api_re_sd.jl")
include("r_api_total_variance_profile.jl")
include("r_api_phylo_signal_wald.jl")
include("r_api_two_psi_comparisons.jl")
include("r_api_consistency.jl")
include("r_api_profile_wrapper.jl")
include("r_api_temporal_bootstrap.jl")

include("r_api_diagnostics.jl")
include("r_api_lv_diagnostics.jl")
include("r_api_screen.jl")

include("r_api_compoisson_formula.jl")
include("r_api_hurdle_formula.jl")
include("r_api_imputed.jl")
include("r_api_multinomial.jl")
