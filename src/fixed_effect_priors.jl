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
This slice stores `fixed_effect_priors` and `priors` only.
"""
struct GllvmTMBControl
    fixed_effect_priors
    priors
end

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

"""
    fixed_effect_priors(link, intercepts=String[], slopes=String[],
        standardized=false, intercept_scale=1, slope_scale=1,
        additional_variance=0) -> FixedEffectPriorTable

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

```julia
fixed_effect_priors("logit", ["traita", "traitb"], ["traita:x", "traitb:x"];
    standardized=true, intercept_scale=2, slope_scale=1)
```
"""
function fixed_effect_priors(link::Union{AbstractString,Symbol}, args...;
        intercepts=nothing, slopes=nothing, standardized=nothing,
        intercept_scale=nothing, slope_scale=nothing, additional_variance=nothing)
    length(args) <= 6 || throw(ArgumentError(
        "fixed_effect_priors accepts link plus at most intercepts, slopes, standardized, intercept_scale, slope_scale, and additional_variance"))
    fields = Any[nothing, nothing, nothing, nothing, nothing, nothing]
    labels = (:intercepts, :slopes, :standardized, :intercept_scale,
        :slope_scale, :additional_variance)
    supplied = (intercepts, slopes, standardized, intercept_scale, slope_scale, additional_variance)
    for (i, value) in enumerate(args)
        fields[i] = value
    end
    for (i, value) in enumerate(supplied)
        value === nothing && continue
        fields[i] === nothing || throw(ArgumentError(
            "fixed_effect_priors argument $(labels[i]) was passed both by position and by name"))
        fields[i] = value
    end
    return _fixed_effect_priors(String(link),
        fields[1] === nothing ? String[] : fields[1],
        fields[2] === nothing ? String[] : fields[2],
        fields[3] === nothing ? false : fields[3],
        fields[4] === nothing ? 1 : fields[4],
        fields[5] === nothing ? 1 : fields[5],
        fields[6] === nothing ? 0 : fields[6])
end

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
    gllvmTMBcontrol(; fixed_effect_priors=nothing, priors=nothing) -> GllvmTMBControl

EXPERIMENTAL: twin of the prior fields on R's `gllvmTMBcontrol()`.

`fixed_effect_priors` is a [`fixed_effect_priors`](@ref) table, or any
Tables.jl table with `coefficient`, `mean`, and `sd` columns. Optional
`distribution` and `df` columns follow the R generalised table (`normal`,
`student_t`, `ridge`). `Inf` in `sd` drops that row. Pass the control to [`fit_gllvm`](@ref) as
`control=`, or pass the same keyword to [`gllvm`](@ref). A fit is the
Gaussian intercept-only model (`family=Normal()`, `K=0`), a Binomial Laplace
model, or (experimental) an eligible loadings-only Binomial AGHQ model. On that AGHQ fit the
penalty is added outside the quadrature and `loglik` is the unpenalised AGHQ
marginal, compared only at the same node count. A response name and `name::(Intercept)` both select that response's
intercept. Any other coefficient name is left for the Binomial design to
resolve, including a shared formula slope such as `x` on
`gllvm(@formula(y ~ 1 + x))`. The penalty is the normal or Student-t density
already used by `fit_gllvm(priors=)`. `ridge` rows are rejected. `loglik`
stays the unpenalised likelihood at the penalised point. `confint` on a
penalised Binomial fit stays refused: inverse penalised curvature is not a
calibrated sampling interval.

`priors` is the existing `fit_gllvm` prior table and is forwarded unchanged.
The two arguments cannot both be set. Other `gllvmTMBcontrol` fields
(`loading_ridge`, `se`, `integration`, `REML`, …) are not accepted here.
"""
function gllvmTMBcontrol(; fixed_effect_priors=nothing, priors=nothing, kwargs...)
    isempty(kwargs) || throw(ArgumentError(
        "gllvmTMBcontrol in this slice accepts only fixed_effect_priors and priors; got $(join(string.(keys(kwargs)), ", "))"))
    fixed_effect_priors !== nothing && priors !== nothing && throw(ArgumentError(
        "prior table and fixed_effect_priors cannot both be set"))
    return GllvmTMBControl(fixed_effect_priors, priors)
end

function _apply_gllvm_tmb_control(priors, response_names, kwargs; p::Integer, family)
    nt = kwargs isa NamedTuple ? kwargs : NamedTuple(kwargs)
    haskey(nt, :control) || haskey(nt, :fixed_effect_priors) ||
        return priors, response_names, kwargs
    fixed = get(nt, :fixed_effect_priors, nothing)
    if haskey(nt, :control)
        control = nt.control
        control isa GllvmTMBControl || throw(ArgumentError(
            "fit_gllvm control must be the object returned by gllvmTMBcontrol"))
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
            "fixed_effect_priors fits currently support the Gaussian intercept-only route (family = Normal(), K = 0) and Binomial Laplace or eligible Binomial AGHQ fits"))
        priors = _fixed_effect_priors_as_gaussian_table(fixed, response_names, p)
    end
    keep = Tuple(key for key in keys(nt) if key !== :control && key !== :fixed_effect_priors)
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

function _fixed_effect_prior_records(spec::FixedEffectPriorTable)
    return [(coefficient=spec.coefficient[i], mean=spec.mean[i], sd=spec.sd[i],
        distribution="normal", df=NaN) for i in eachindex(spec.coefficient)]
end

function _fixed_effect_prior_records(spec)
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
        coefficient isa Union{AbstractString,Symbol} || throw(ArgumentError(
            "Each prior coefficient must name one distinct fixed-effect column."))
        coefficient = String(coefficient)
        isempty(coefficient) && throw(ArgumentError(
            "Each prior coefficient must name one distinct fixed-effect column."))
        mean = _fixed_prior_float(Tables.getcolumn(row, :mean), "mean")
        sd_raw = Tables.getcolumn(row, :sd)
        sd_raw isa Real || throw(ArgumentError(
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
            distribution isa Union{AbstractString,Symbol} || throw(ArgumentError(
                "Coefficient prior distribution must be normal, student_t, or ridge."))
            distribution = lowercase(String(distribution))
            distribution in ("normal", "student_t", "ridge") || throw(ArgumentError(
                "Coefficient prior distribution must be normal, student_t, or ridge."))
            df_raw = Tables.getcolumn(row, :df)
            if distribution == "student_t"
                df = _fixed_prior_float(df_raw, "df")
                df > 0 || throw(ArgumentError(
                    "Student-t rows require positive finite df; other coefficient priors require missing df."))
            else
                _fixed_prior_missing(df_raw) || throw(ArgumentError(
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

function _fixed_effect_prior_coef(coefficient::AbstractString, names::AbstractVector{<:AbstractString})
    for name in names
        if coefficient == name || coefficient == string(name, "::(Intercept)")
            return string(name, "::(Intercept)")
        end
    end
    # Shared Binomial slopes keep the model-matrix name. The intercept-only
    # resolvers reject a name that is not one of their columns.
    return String(coefficient)
end

function _fixed_effect_priors_as_gaussian_table(spec, response_names, p::Integer)
    names = response_names === nothing ? ["trait_$i" for i in 1:p] : String.(response_names)
    length(names) == p || throw(ArgumentError(
        "response_names must contain one name for each response row"))
    records = _fixed_effect_prior_records(spec)
    prior = String[]
    class = String[]
    coef = String[]
    for row in records
        isfinite(row.sd) || continue
        if row.distribution == "ridge"
            throw(ArgumentError(
                "fixed_effect_priors ridge rows are not fitted on this route; use normal or student_t"))
        end
        target = _fixed_effect_prior_coef(row.coefficient, names)
        expression = if row.distribution == "normal"
            "normal($(row.mean), $(row.sd))"
        else
            "student_t($(row.mean), $(row.sd), $(row.df))"
        end
        push!(prior, expression)
        push!(class, "fixef")
        push!(coef, target)
    end
    n = length(prior)
    return (; prior, class, coef, dpar=fill("mu", n), scale=fill("link", n))
end
