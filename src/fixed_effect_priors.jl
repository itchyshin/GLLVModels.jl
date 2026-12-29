# Experimental twin of gllvmTMB::fixed_effect_priors and the prior-carrying
# fields of gllvmTMBcontrol. Finite-SD rows become the existing prior table:
# Gaussian intercept-only fits reuse `_fit_gaussian_intercept_prior_table`,
# and Binomial fits reuse the Laplace prior route (intercepts, and shared
# covariate slopes when the formula already builds that design).

"""
    FixedEffectPriorTable

EXPERIMENTAL: table of independent coefficient priors with columns
`coefficient`, `mean`, and `sd`. Built by [`fixed_effect_priors`](@ref), or
accepted from any Tables.jl table with those columns.

`calibration` is `nothing` for a hand-built table. A table from
[`fixed_effect_priors`](@ref) records the latent-variance reference
(`link`, `residual_variance`, `additional_variance`, `intercept_scale`,
`slope_scale`, `continuous_predictor_sd = 0.5`, `predictors_rescaled = false`).
"""
struct FixedEffectPriorTable
    coefficient::Vector{String}
    mean::Vector{Float64}
    sd::Vector{Float64}
    calibration::Union{Nothing,NamedTuple}
end

Tables.istable(::Type{FixedEffectPriorTable}) = true
Tables.columnaccess(::Type{FixedEffectPriorTable}) = true
Tables.columns(table::FixedEffectPriorTable) = table
Tables.columnnames(::FixedEffectPriorTable) = (:coefficient, :mean, :sd)
function Tables.getcolumn(table::FixedEffectPriorTable, name::Symbol)
    name in (:coefficient, :mean, :sd) || throw(ArgumentError(
        "FixedEffectPriorTable has columns coefficient, mean, and sd"))
    return getfield(table, name)
end
function Tables.getcolumn(table::FixedEffectPriorTable, index::Int)
    return Tables.getcolumn(table, Tables.columnnames(table)[index])
end
Tables.schema(::FixedEffectPriorTable) = Tables.Schema(
    (:coefficient, :mean, :sd), (String, Float64, Float64))

function Base.show(io::IO, table::FixedEffectPriorTable)
    link = table.calibration === nothing ? "unspecified" : table.calibration.link
    print(io, "FixedEffectPriorTable(", length(table.coefficient),
        " coefficients, link=", link, ")")
end

"""
    GllvmTMBControl

EXPERIMENTAL: carrier for the prior fields of R's `gllvmTMBcontrol`.
Stores the two prior inputs and the rule for resolving fixed-effect targets.
"""
struct GllvmTMBControl
    fixed_effect_priors
    priors
    rule::Symbol
end

GllvmTMBControl(fixed_effect_priors, priors) =
    GllvmTMBControl(fixed_effect_priors, priors, :native)

function _coef_names(x)::Vector{String}
    items = x isa Union{AbstractString,Symbol} ? [x] : x
    items isa AbstractVector || throw(ArgumentError(
        "intercepts and slopes must contain distinct, nonempty coefficient names"))
    out = String[]
    sizehint!(out, length(items))
    for item in items
        item isa Union{AbstractString,Symbol} || throw(ArgumentError(
            "intercepts and slopes must contain distinct, nonempty coefficient names"))
        push!(out, String(item))
    end
    return out
end

struct _UnsetFixedPriorArgument end
const _UNSET_FIXED_PRIOR_ARGUMENT = _UnsetFixedPriorArgument()

function _validate_r_fixed_prior_arguments(link, fields)
    link isa AbstractString ||
        throw(ArgumentError("The R validation rule requires a text link name."))
    for names in fields[1:2]
        text = names isa AbstractString || (names isa AbstractVector &&
            (eltype(names) <: AbstractString || (!isempty(names) && all(x -> x isa AbstractString, names))))
        text || throw(ArgumentError("intercepts and slopes must contain coefficient names as text."))
    end
    for (key, value) in zip((:intercept_scale, :slope_scale, :additional_variance), fields[4:6])
        value isa Real && !(value isa Bool) ||
            throw(ArgumentError("$key must be a numeric scalar under the R validation rule."))
    end
    return nothing
end

"""
    fixed_effect_priors(link, intercepts=String[], slopes=String[],
        standardized=false, intercept_scale=1, slope_scale=1,
        additional_variance=0; rule=:native) -> FixedEffectPriorTable

EXPERIMENTAL: twin of R's `fixed_effect_priors()`. Builds independent normal
priors for coefficient names that already match the fixed-effects model
matrix. It does not fit a model, rescale predictors, or choose a posterior
interval.

`link` is `"logit"` or `"probit"`. `intercepts` and `slopes` are exact column
names (a string or a vector of strings); the two groups must be disjoint and
nonempty together. `standardized` must be `true`: continuous predictors are
already centered and scaled to SD 0.5, and binary predictors already use a
declared zero/one coding. The returned SD is

```math
\\mathrm{scale}\\,\\sqrt{v + \\texttt{additional\\_variance}}
```

with ``v = \\pi^2/3`` for logit and ``v = 1`` for probit. `intercept_scale`
and `slope_scale` are positive multipliers of that latent reference.
`additional_variance` is a nonnegative constant chosen before fitting, not an
estimate. The package default remains no prior.

Use `rule = :gllvmtmb` to validate the same input types as the pinned R
constructor. Supply text link and coefficient names and numeric rather than
Boolean scale arguments. Both rules produce the same table for those inputs.

```julia
fixed_effect_priors("logit"; intercepts="responseb", slopes="x",
    standardized=true, intercept_scale=0.65, slope_scale=0.38,
    additional_variance=0.5, rule=:gllvmtmb)
```
"""
function fixed_effect_priors(link::Union{AbstractString,Symbol}, args...;
        intercepts=_UNSET_FIXED_PRIOR_ARGUMENT, slopes=_UNSET_FIXED_PRIOR_ARGUMENT,
        standardized=_UNSET_FIXED_PRIOR_ARGUMENT, intercept_scale=_UNSET_FIXED_PRIOR_ARGUMENT,
        slope_scale=_UNSET_FIXED_PRIOR_ARGUMENT, additional_variance=_UNSET_FIXED_PRIOR_ARGUMENT,
        rule=:native)
    (rule === :native || rule === :gllvmtmb) || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    length(args) <= 6 || throw(ArgumentError(
        "fixed_effect_priors accepts link plus at most intercepts, slopes, standardized, intercept_scale, slope_scale, and additional_variance"))
    unset = _UNSET_FIXED_PRIOR_ARGUMENT
    fields = Any[unset, unset, unset, unset, unset, unset]
    labels = (:intercepts, :slopes, :standardized, :intercept_scale, :slope_scale, :additional_variance)
    supplied = (intercepts, slopes, standardized, intercept_scale, slope_scale, additional_variance)
    omitted(x) = x === unset || (rule === :native && x === nothing)
    for (i, value) in enumerate(args)
        fields[i] = value
    end
    for (i, value) in enumerate(supplied)
        omitted(value) && continue
        omitted(fields[i]) || throw(ArgumentError(
            "fixed_effect_priors argument $(labels[i]) was passed both by position and by name"))
        fields[i] = value
    end
    defaults = (String[], String[], false, 1, 1, 0)
    values = ntuple(i -> omitted(fields[i]) ? defaults[i] : fields[i], length(defaults))
    rule === :gllvmtmb && _validate_r_fixed_prior_arguments(link, values)
    table = _fixed_effect_priors(String(link), values...)
    if rule === :gllvmtmb
        all(sd -> _positive_scalar(inv(sd^2)), table.sd) || throw(ArgumentError(
            "Finite prior SDs must yield finite positive precision on this machine."))
    end
    return table
end

fixed_effect_priors(; link, kwargs...) = fixed_effect_priors(link; kwargs...)

function _fixed_effect_priors(link::AbstractString,
        intercepts,
        slopes,
        standardized,
        intercept_scale::Real,
        slope_scale::Real,
        additional_variance::Real)
    link_name = String(link)
    link_name in ("logit", "probit") || throw(ArgumentError(
        "link must be \"logit\" or \"probit\""))
    standardized === true || throw(ArgumentError(
        "Confirm already standardized predictors with standardized = true; no data rescaling is performed."))
    intercept_names = _coef_names(intercepts)
    slope_names = _coef_names(slopes)
    coefficients = vcat(intercept_names, slope_names)
    (isempty(coefficients) || any(isempty, coefficients) ||
        length(unique(coefficients)) != length(coefficients)) && throw(ArgumentError(
        "intercepts and slopes must contain distinct, nonempty coefficient names"))
    _positive_scalar(intercept_scale) && _positive_scalar(slope_scale) || throw(ArgumentError(
        "Intercept and slope scales must be finite positive scalars."))
    (additional_variance isa Real && isfinite(additional_variance) &&
        additional_variance >= 0) || throw(ArgumentError(
        "Additional variance must be a finite nonnegative scalar."))
    residual = link_name == "logit" ? π^2 / 3 : 1.0
    multiplier = vcat(fill(Float64(intercept_scale), length(intercept_names)),
        fill(Float64(slope_scale), length(slope_names)))
    sd = multiplier .* sqrt(residual + Float64(additional_variance))
    all(isfinite, sd) || throw(ArgumentError(
        "The chosen scales overflow the generated SD; use smaller finite scales."))
    calibration = (;
        convention="latent_variance_reference_normal",
        link=link_name,
        residual_variance=residual,
        additional_variance=Float64(additional_variance),
        intercept_scale=Float64(intercept_scale),
        slope_scale=Float64(slope_scale),
        continuous_predictor_sd=0.5,
        predictors_rescaled=false)
    return FixedEffectPriorTable(coefficients, zeros(length(coefficients)), sd, calibration)
end

_positive_scalar(x) = x isa Real && isfinite(Float64(x)) && Float64(x) > 0

"""
    gllvmTMBcontrol(; fixed_effect_priors=nothing, priors=nothing, rule=:native) -> GllvmTMBControl

EXPERIMENTAL: twin of the prior fields on R's `gllvmTMBcontrol()`.

`fixed_effect_priors` is a [`fixed_effect_priors`](@ref) table, or any
Tables.jl table with `coefficient`, `mean`, and `sd` columns. Optional
`distribution` and `df` columns follow the R generalised table (`normal`,
`student_t`, `ridge`). `Inf` in `sd` drops that row. Pass the control to [`fit_gllvm`](@ref) as
`control=`, or pass the same keyword to [`gllvm`](@ref). A fit is either the
Gaussian intercept-only model (`family=Normal()`, `K=0`) or a Binomial Laplace
model. A response name and `name::(Intercept)` both select that response's
intercept. Any other coefficient name is left for the Binomial design to
resolve, including a shared formula slope such as `x` on
`gllvm(@formula(y ~ 1 + x))`. The penalty is the normal or Student-t density
already used by `fit_gllvm(priors=)`. The native rule refuses `ridge` rows. `loglik`
stays the unpenalised likelihood at the penalised point. `confint` on a
penalised Binomial fit stays refused: inverse penalised curvature is not a
calibrated sampling interval.

Use `rule = :gllvmtmb` with `fixed_effect_priors` in an ordinary Binomial
or intercept-only Gaussian formula fit to accept a zero-centered coefficient
ridge and to validate even the targets of infinite-SD rows. The ridge
adds only the quadratic penalty. In Binomial fits, the rule also accepts
R's coefficient labels for treatment-coded factors and their interactions.
Exact native labels take precedence. A target must identify a single
fitted column, and two labels cannot place priors on the same coefficient.

`priors` is the existing `fit_gllvm` prior table and is forwarded unchanged.
The two arguments cannot both be set. Other `gllvmTMBcontrol` fields
(`loading_ridge`, `se`, `integration`, `REML`, …) are not accepted here.
"""
function gllvmTMBcontrol(; fixed_effect_priors=nothing, priors=nothing, rule=:native, kwargs...)
    isempty(kwargs) || throw(ArgumentError(
        "gllvmTMBcontrol accepts fixed_effect_priors, priors, and rule; got $(join(string.(keys(kwargs)), ", "))"))
    fixed_effect_priors !== nothing && priors !== nothing && throw(ArgumentError(
        "prior table and fixed_effect_priors cannot both be set"))
    (rule === :native || rule === :gllvmtmb) || throw(ArgumentError(
        "Use rule = :native or :gllvmtmb."))
    rule === :gllvmtmb && fixed_effect_priors === nothing && throw(ArgumentError(
        "rule = :gllvmtmb requires fixed_effect_priors."))
    return GllvmTMBControl(fixed_effect_priors, priors, rule)
end

function _apply_gllvm_tmb_control(priors, response_names, kwargs; p::Integer, family,
                                 prior_formula=nothing)
    nt = kwargs isa NamedTuple ? kwargs : NamedTuple(kwargs)
    haskey(nt, :control) || haskey(nt, :fixed_effect_priors) ||
        return priors, response_names, kwargs
    fixed = get(nt, :fixed_effect_priors, nothing)
    rule = :native
    if haskey(nt, :control)
        control = nt.control
        control isa GllvmTMBControl || throw(ArgumentError(
            "fit_gllvm control must be the object returned by gllvmTMBcontrol"))
        rule = control.rule
        if control.priors !== nothing
            priors !== nothing && throw(ArgumentError(
                "pass priors either as fit_gllvm(priors=) or as gllvmTMBcontrol(priors=), not both"))
            priors = control.priors
        end
        if control.fixed_effect_priors !== nothing
            fixed !== nothing && throw(ArgumentError(
                "pass fixed_effect_priors either as a fit_gllvm keyword or inside gllvmTMBcontrol, not both"))
            fixed = control.fixed_effect_priors
        end
    end
    if fixed !== nothing
        priors !== nothing && throw(ArgumentError(
            "prior table and fixed_effect_priors cannot both supply fixed-effect targets"))
        family isa Union{Normal, Binomial} || throw(ArgumentError(
            "fixed_effect_priors fits currently support the Gaussian intercept-only route (family = Normal(), K = 0) and Binomial Laplace fits"))
        priors = if rule === :gllvmtmb
            prior_formula !== nothing || throw(ArgumentError(
                "The R fixed-effect prior rule requires an ordinary Binomial or intercept-only Gaussian formula fit."))
            if family isa Normal
                isempty(prior_formula.coefficient_names) && !StatsModels.omitsintercept(prior_formula.rhs) ||
                    throw(ArgumentError("The R fixed-effect prior rule requires an intercept-only Gaussian formula."))
            end
            aliases = _r_fixed_prior_aliases(prior_formula)
            _fixed_effect_priors_as_gaussian_table(fixed, response_names, p;
                aliases, coefficient_names=prior_formula.coefficient_names)
        else
            _fixed_effect_priors_as_gaussian_table(fixed, response_names, p)
        end
    end
    inactive_r_table = rule === :gllvmtmb && priors === nothing
    inactive_r_table && (response_names = nothing)
    keep = Tuple(key for key in keys(nt) if key !== :control && key !== :fixed_effect_priors &&
                 !(inactive_r_table && key === :response_names))
    return priors, response_names, NamedTuple{keep}(nt)
end

function _fixed_prior_column_set(names)
    base = (:coefficient, :mean, :sd)
    full = (:coefficient, :mean, :sd, :distribution, :df)
    got = Tuple(sort(collect(names)))
    got == Tuple(sort(collect(base))) && return :base
    got == Tuple(sort(collect(full))) && return :full
    throw(ArgumentError(
        "fixed_effect_priors must be a table with coefficient, mean, and sd columns, optionally plus distribution and df"))
end

_fixed_prior_missing(value) = value === nothing || value === missing ||
    (value isa AbstractFloat && isnan(value))

function _fixed_prior_float(value, label)
    value isa Real || throw(ArgumentError("Prior $label values must be finite numbers."))
    number = Float64(value)
    isfinite(number) || throw(ArgumentError("Prior $label values must be finite numbers."))
    return number
end

function _fixed_effect_prior_records(spec::FixedEffectPriorTable; strict::Bool=false)
    if strict
        return _fixed_effect_prior_records((; spec.coefficient, spec.mean, spec.sd); strict)
    end
    return [(coefficient=spec.coefficient[i], mean=spec.mean[i], sd=spec.sd[i],
        distribution="normal", df=NaN) for i in eachindex(spec.coefficient)]
end

function _fixed_effect_prior_records(spec; strict::Bool=false)
    Tables.istable(spec) || throw(ArgumentError(
        "fixed_effect_priors must be a table with coefficient, mean, and sd columns"))
    columns = Tables.columns(spec)
    names = collect(Tables.columnnames(columns))
    length(unique(names)) == length(names) || throw(ArgumentError(
        "fixed_effect_priors column names must be unique"))
    kind = _fixed_prior_column_set(names)
    records = NamedTuple[]
    for (i, row) in enumerate(Tables.rows(spec))
        coefficient = Tables.getcolumn(row, :coefficient)
        (coefficient isa AbstractString || (!strict && coefficient isa Symbol)) || throw(ArgumentError(
            "Each prior coefficient must name one distinct fixed-effect column."))
        coefficient = String(coefficient)
        isempty(coefficient) && throw(ArgumentError(
            "Each prior coefficient must name one distinct fixed-effect column."))
        mean_raw = Tables.getcolumn(row, :mean)
        strict && mean_raw isa Bool && throw(ArgumentError("Prior mean values must be numeric, not Boolean."))
        mean = _fixed_prior_float(mean_raw, "mean")
        sd_raw = Tables.getcolumn(row, :sd)
        (sd_raw isa Real && !(strict && sd_raw isa Bool)) || throw(ArgumentError(
            "Prior sd values must be positive numbers; Inf disables a prior."))
        sd = Float64(sd_raw)
        (isnan(sd) || sd <= 0) && throw(ArgumentError(
            "Prior sd values must be positive numbers; Inf disables a prior."))
        if isfinite(sd)
            precision = inv(sd^2)
            (isfinite(precision) && precision > 0) || throw(ArgumentError(
                "Finite prior SDs must yield finite positive precision on this machine."))
        end
        distribution = "normal"
        df = NaN
        if kind === :full
            distribution = Tables.getcolumn(row, :distribution)
            (distribution isa AbstractString || (!strict && distribution isa Symbol)) || throw(ArgumentError(
                "Coefficient prior distribution must be normal, student_t, or ridge."))
            distribution = strict ? String(distribution) : lowercase(String(distribution))
            distribution in ("normal", "student_t", "ridge") || throw(ArgumentError(
                "Coefficient prior distribution must be normal, student_t, or ridge."))
            df_raw = Tables.getcolumn(row, :df)
            df_missing = strict ? ismissing(df_raw) || (df_raw isa AbstractFloat && isnan(df_raw)) :
                                  _fixed_prior_missing(df_raw)
            if distribution == "student_t"
                strict && df_raw isa Bool && throw(ArgumentError("Student-t df must be numeric, not Boolean."))
                df = _fixed_prior_float(df_raw, "df")
                df > 0 || throw(ArgumentError(
                    "Student-t rows require positive finite df; other coefficient priors require missing df."))
            else
                df_missing || throw(ArgumentError(
                    "Student-t rows require positive finite df; other coefficient priors require missing df."))
            end
            if distribution == "ridge" && mean != 0
                throw(ArgumentError(
                    "Coefficient ridge rows are zero-centered penalties."))
            end
        end
        push!(records, (coefficient=coefficient, mean=mean, sd=sd,
            distribution=distribution, df=df))
    end
    coefficients = [row.coefficient for row in records]
    length(unique(coefficients)) == length(coefficients) || throw(ArgumentError(
        "Each prior coefficient must name one distinct fixed-effect column."))
    return records
end

function _fixed_effect_prior_coef(coefficient::AbstractString, names::AbstractVector{<:AbstractString},
                                  aliases, coefficient_names)
    for name in names
        if coefficient == name || coefficient == string(name, "::(Intercept)")
            aliases !== nothing && coefficient in coefficient_names && throw(ArgumentError(
                "Fixed-effect prior target `$coefficient` names both a response intercept and a covariate."))
            return string(name, "::(Intercept)")
        end
    end
    aliases === nothing && return String(coefficient)
    exact = count(==(coefficient), coefficient_names)
    exact > 1 && throw(ArgumentError(
        "Fixed-effect prior target `$coefficient` is duplicated in the fitted Julia design. Rename one of the predictors."))
    exact == 1 && return String(coefficient)
    targets = get(aliases, coefficient, nothing)
    targets === nothing && throw(ArgumentError(
        "R fixed-effect prior target `$coefficient` is absent from the fitted design."))
    length(targets) == 1 || throw(ArgumentError(
        "R fixed-effect prior target `$coefficient` names more than one fitted column. Use an exact Julia coefficient name."))
    return only(targets)
end

function _fixed_effect_priors_as_gaussian_table(spec, response_names, p::Integer;
                                                 aliases=nothing, coefficient_names=())
    names = response_names === nothing ? ["trait_$i" for i in 1:p] : String.(response_names)
    length(names) == p || throw(ArgumentError(
        "response_names must contain one name for each response row"))
    strict = aliases !== nothing
    if strict
        allunique(names) && all(name -> !isempty(strip(name)), names) || throw(ArgumentError(
            "response_names must be distinct and nonempty under the R fixed-effect prior rule."))
    end
    records = _fixed_effect_prior_records(spec; strict)
    used = Set{String}()
    prior = String[]
    class = String[]
    coef = String[]
    for row in records
        !strict && !isfinite(row.sd) && continue
        target = _fixed_effect_prior_coef(row.coefficient, names, aliases, coefficient_names)
        if strict
            target in used && throw(ArgumentError(
                "Prior table contains duplicate or overlapping target `$target`."))
            push!(used, target)
        end
        isfinite(row.sd) || continue
        expression = if row.distribution == "normal"
            "normal($(row.mean), $(row.sd))"
        elseif row.distribution == "ridge"
            strict || throw(ArgumentError(
                "fixed_effect_priors ridge rows are not fitted on this route; use normal or student_t"))
            "ridge($(inv(row.sd^2)))"
        else
            "student_t($(row.mean), $(row.sd), $(row.df))"
        end
        push!(prior, expression)
        push!(class, "fixef")
        push!(coef, target)
    end
    n = length(prior)
    table = (; prior, class, coef, dpar=fill("mu", n), scale=fill("link", n))
    return strict ? (isempty(prior) ? nothing : _RFixedPriorTable(table)) : table
end
