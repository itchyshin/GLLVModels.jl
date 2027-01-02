# Front end for a modelled missing predictor, matching gllvmTMB's
# miss_control() / impute_model() (R/gllvmTMB.R, R/missing-predictor.R).
#
# miss_control() is the missing-data policy. impute_model() is the covariate
# model for one predictor declared missing. This slice wires the Gaussian
# fixed-effect covariate model through the existing fit_gaussian_mi_fiml
# fitter. Grouped, phylogenetic, and discrete predictor models stay on the
# named fitters (or are not implemented) and are refused here rather than
# silently treated as Gaussian.

import StatsModels

"""
    MissControl

EXPERIMENTAL: missing-data policy, the Julia twin of the list returned by gllvmTMB's
`miss_control()`. Fields are `response` (`"drop"` or `"include"`), `predictor`
(`"fail"` or `"model"`), and `engine` (`"laplace"`). Construct one with
[`miss_control`](@ref).
"""
struct MissControl
    response::String
    predictor::String
    engine::String
end

"""
    miss_control(; response="drop", predictor="fail", engine="laplace") -> MissControl

EXPERIMENTAL: missing-data policy for a modelled predictor, matching gllvmTMB's
`miss_control()`.

  * `response`: `"drop"` (default) or `"include"`. In
    [`fit_gaussian_mi_fiml`](@ref) an unobserved response cell contributes nothing
    under both. `"drop"` also removes a site with no observed response, together
    with its observed `x`, as gllvmTMB does; `"include"` keeps that site's
    covariate density.
  * `predictor`: `"fail"` (default) refuses a missing covariate. `"model"`
    integrates one missing continuous predictor out of the likelihood.
  * `engine`: `"laplace"` is the only supported value. `"em"` and `"profile"`
    are reserved names and raise `ArgumentError`.

`estimator` is not an argument. Passing it raises `ArgumentError` (use a REML
fitter for the Gaussian REML pilot). Use full names as strings or
symbols, for example `miss_control(predictor = :model)`. Fields store strings.

The Gaussian fixed-effect path is

```julia
fit_gaussian_mi_fiml(Y, x; K = 1, Z = z,
    missing = miss_control(predictor = "model"),
    impute = impute_model(@formula(x ~ z)))
```

which calls the existing closed-form FIML fitter. An intercept-only covariate
model is `impute_model(@formula(x ~ 1))` with `Z` omitted.

# Examples

```julia
miss_control()
miss_control(response = "include", predictor = "model")
```
"""
function miss_control(; response::Union{AbstractString, Symbol} = "drop",
                      predictor::Union{AbstractString, Symbol} = "fail",
                      engine::Union{AbstractString, Symbol} = "laplace",
                      estimator = nothing)
    estimator === nothing || throw(ArgumentError(
        "estimator is not a miss_control argument. Use a REML fitter for the " *
        "Gaussian REML pilot, and remove estimator from the miss_control call."))
    response, predictor, engine = String(response), String(predictor), String(engine)
    response in ("drop", "include") || throw(ArgumentError(
        "response must be \"drop\" or \"include\"; got \"$response\"."))
    predictor in ("fail", "model") || throw(ArgumentError(
        "predictor must be \"fail\" or \"model\"; got \"$predictor\"."))
    if engine != "laplace"
        if engine in ("em", "profile")
            throw(ArgumentError(
                "engine = \"$engine\" is a reserved name, not yet supported. " *
                "Omit engine or pass engine = \"laplace\"."))
        end
        throw(ArgumentError(
            "Unknown engine: \"$engine\". Omit engine or pass engine = \"laplace\" " *
            "(em and profile are reserved names)."))
    end
    return MissControl(response, predictor, engine)
end

"""
    ImputeModel

EXPERIMENTAL: covariate model for one missing predictor, the Julia twin of gllvmTMB's
`gllvmTMB_impute_model`. `lhs` is the missing variable, `rhs` the covariate
names in order (no intercept column), `intercept` is whether the model includes
`μ_x`, and `family` is `:gaussian` in this slice. Construct one with
[`impute_model`](@ref).
"""
struct ImputeModel
    lhs::Symbol
    rhs::Vector{Symbol}
    intercept::Bool
    family::Symbol
end

function _impute_family(family)
    if family isa Normal || family === Normal || family === :gaussian ||
       (family isa AbstractString && family == "gaussian")
        return :gaussian
    end
    label = family isa Union{Symbol, AbstractString, Type} ? repr(family) : string(typeof(family))
    throw(ArgumentError(
        "Unsupported missing-predictor family $label. Use Normal(), Normal, :gaussian, " *
        "or \"gaussian\". Binary, ordered, and unordered predictor models are unsupported."))
end

# Walk a StatsModels RHS. `+` is stored as a tuple. Implicit intercept matches
# StatsModels and R: present unless a ConstantTerm(0) turns it off.
function _impute_rhs!(rhs, terms::Vector{Symbol}, intercept::Bool)
    if rhs isa Tuple
        for term in rhs
            intercept = _impute_rhs!(term, terms, intercept)
        end
        return intercept
    elseif rhs isa StatsModels.Term
        push!(terms, rhs.sym)
        return intercept
    elseif rhs isa StatsModels.ConstantTerm
        n = rhs.n
        n == 0 && return false
        n == 1 && return true
        throw(ArgumentError(
            "impute formula intercept must be 0 or 1; got ConstantTerm($n)."))
    else
        throw(ArgumentError(
            "impute formula supports an intercept and bare covariates only " *
            "(for example @formula(x ~ z)). Interactions, transformations, " *
            "and grouped or phylogenetic terms are not in this slice. Got $(typeof(rhs))."))
    end
end

"""
    impute_model(formula; family=Normal()) -> ImputeModel

EXPERIMENTAL: covariate model for one missing predictor, matching gllvmTMB's `impute_model()`.

`formula` is a two-sided StatsModels formula. The left-hand side names the
missing predictor (`@formula(x ~ z)`, `@formula(x ~ 1)`). A bare `+` of terms
is accepted. Use distinct covariates and omit the missing predictor from the
right-hand side. StatsModels can collapse repeated terms before this check.
Use `~ 1` for an intercept alone. A right-hand side of `~ 0` is empty and invalid.

The Gaussian family accepts `Normal()` (the default), `Normal`, `:gaussian`,
or `"gaussian"`. Other families raise `ArgumentError`.

The intercept is included unless the formula says `~ 0 + ...`.
[`fit_gaussian_mi_fiml`](@ref) accepts the intercept form and reads `Z` columns
in `rhs` order, without an intercept column (`μ_x` is the intercept).

# Examples

```julia
impute_model(@formula(x ~ z))
impute_model(@formula(x ~ 1))
```
"""
function impute_model(formula::StatsModels.FormulaTerm; family = Normal())
    lhs = formula.lhs
    lhs isa StatsModels.Term || throw(ArgumentError(
        "formula must be two-sided with one variable on the left, such as @formula(x ~ z)."))
    terms = Symbol[]
    intercept = _impute_rhs!(formula.rhs, terms, true)
    lhs.sym in terms && throw(ArgumentError(
        "Cannot impute $(lhs.sym) using itself. Remove $(lhs.sym) from the right-hand side."))
    allunique(terms) || throw(ArgumentError(
        "Duplicate covariates in impute formula. Include each covariate only once."))
    intercept || !isempty(terms) || throw(ArgumentError(
        "Impute formula needs an intercept or a covariate. Use ~ 1 for an intercept alone."))
    return ImputeModel(lhs.sym, terms, intercept, _impute_family(family))
end

# _standardize_impute(impute) -> Union{Nothing,ImputeModel}
#
# gllvmTMB's bare-formula sugar: a formula becomes a Gaussian impute_model.
function _standardize_impute(impute)
    impute === nothing && return nothing
    impute isa ImputeModel && return impute
    impute isa StatsModels.FormulaTerm && return impute_model(impute)
    throw(ArgumentError(
        "impute must be an impute_model() value or a formula such as @formula(x ~ z)."))
end

# Value checks on a predictor `x` for the missing-predictor fitters. `label(s)` names entry s in a
# message. A predictor with a single observed value has no spread to start σ_x from (the start was
# the std of one number, NaN; three fitters returned logLik = -Inf with no message and
# fit_gaussian_mi_phylo raised a PosDefException), and an Inf entry is neither observed nor missing
# (missing and NaN mark a missing value).
function _check_mi_x_values(caller::AbstractString, x, label::Function)
    isobs = [!(ismissing(xi) || (xi isa Real && isnan(xi))) for xi in x]
    for s in findall(isobs)
        isfinite(x[s]) || throw(ArgumentError(
            "$caller: $(label(s)) = $(x[s]) is not finite; mark a missing predictor value as " *
            "`missing` or NaN."))
    end
    count(isobs) == 1 && throw(ArgumentError(
        "$caller: the predictor has a single observed value ($(label(findfirst(isobs)))); " *
        "at least two are needed to start its standard deviation."))
    return nothing
end

# _check_mi_front_end(ctrl, imp, x, Z)
#
# Apply a miss_control / impute_model pair before fit_gaussian_mi_fiml. Both
# nothing leaves the historical fitter unchanged. A formula-only impute must
# already have been standardized.
function _check_mi_front_end(ctrl, imp, x, Z)
    ctrl === nothing && imp === nothing && return nothing
    if imp !== nothing && ctrl === nothing
        throw(ArgumentError(
            "impute is used only with missing = miss_control(predictor = \"model\")."))
    end
    ctrl isa MissControl || throw(ArgumentError(
        "missing must be a miss_control() value."))
    if ctrl.predictor != "model"
        throw(ArgumentError(
            "miss_control(predictor = \"$(ctrl.predictor)\") does not model a missing predictor. " *
            "Pass predictor = \"model\" so fit_gaussian_mi_fiml can integrate the missing entries of x."))
    end
    ctrl.engine == "laplace" || throw(ArgumentError(
        "engine = \"$(ctrl.engine)\" is not supported."))
    ctrl.response in ("drop", "include") || throw(ArgumentError(
        "response must be \"drop\" or \"include\"."))
    n_miss = count(xi -> ismissing(xi) || (xi isa Real && isnan(xi)), x)
    n_miss > 0 || throw(ArgumentError(
        "miss_control(predictor = \"model\") requires at least one missing predictor value."))
    if imp !== nothing
        imp isa ImputeModel || throw(ArgumentError(
            "impute must be an impute_model() value or a formula such as @formula(x ~ z)."))
        imp.family == :gaussian || throw(ArgumentError(
            "fit_gaussian_mi_fiml fits a Gaussian predictor model; got family :$(imp.family)."))
        imp.intercept || throw(ArgumentError(
            "This Gaussian impute slice includes an intercept (μ_x). " *
            "A no-intercept formula (~ 0 + ...) is not supported."))
        q = length(imp.rhs)
        if q == 0
            Z === nothing || throw(ArgumentError(
                "impute formula $(imp.lhs) ~ 1 is intercept-only; pass Z = nothing."))
        else
            Z === nothing && throw(ArgumentError(
                "impute formula has covariate(s) $(join(string.(imp.rhs), ", ")); " *
                "pass Z with $q column(s), in that order, and no intercept column."))
            ncols = size(Z, 2)
            ncols == q || throw(ArgumentError(
                "Z has $ncols columns; impute formula expects $q " *
                "($(join(string.(imp.rhs), ", ")))."))
        end
    end
    return nothing
end
