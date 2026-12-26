"""
    GLLVModels.R

Qualified entry points that follow gllvmTMB's calling conventions.
"""
module R

import ..GLLVModels
using Printf: @sprintf
using Statistics: std
using Tables: columntable

struct NamedMatrix{N} <: AbstractMatrix{Float64}
    values::Matrix{Float64}
    rownames::Vector{String}
    colnames::NTuple{N,String}
end

Base.size(result::NamedMatrix) = size(result.values)
Base.getindex(result::NamedMatrix, i::Int, j::Int) = result.values[i, j]

function _name_index(names, label::AbstractString)
    index = findfirst(==(label), names)
    index === nothing && throw(KeyError(label))
    return index
end

Base.getindex(result::NamedMatrix, i, j::AbstractString) =
    result.values[i, _name_index(result.colnames, j)]
Base.getindex(result::NamedMatrix, i::AbstractString, j) =
    result.values[_name_index(result.rownames, i), j]
Base.getindex(result::NamedMatrix, i::AbstractString, j::AbstractString) =
    result.values[_name_index(result.rownames, i), _name_index(result.colnames, j)]

struct GaussianFit{F}
    fit::F
    responses::Matrix{Float64}
    design::Union{Nothing,Array{Float64,3}}
    traits::Vector{String}
end

"""
    GLLVModels.R.gaussian()

Gaussian response family with the identity link.
"""
gaussian() = GLLVModels.Distributions.Normal()

function _wide_gaussian_terms(formula::Expr)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        throw(ArgumentError("R.gllvm expects a quoted formula, for example :(traits(a, b, c) ~ 1 + latent(1 | id))."))
    _, lhs, rhs = formula.args
    Meta.isexpr(lhs, :call) && first(lhs.args) === :traits ||
        throw(ArgumentError("R.gllvm requires traits(...) on the left-hand side for wide data."))
    traits = lhs.args[2:end]
    length(traits) >= 2 && all(t -> t isa Symbol, traits) && allunique(traits) ||
        throw(ArgumentError("traits(...) requires at least two distinct column names."))
    Meta.isexpr(rhs, :call, 3) && rhs.args[1:2] == [:+, 1] ||
        throw(ArgumentError("Use an intercept and one unit-level term: 1 + latent(1 | id)."))
    term = rhs.args[3]
    Meta.isexpr(term, :call) && length(term.args) >= 2 && first(term.args) === :latent ||
        throw(ArgumentError("The wide Gaussian formula requires a single latent(...) term."))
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
    options = Dict{Symbol,Any}()
    for option in Iterators.flatten((keywords, arguments[2:end]))
        Meta.isexpr(option, :kw, 2) && option.args[1] in (:d, :unique) ||
            throw(ArgumentError("latent(...) supports the d and unique arguments on this route."))
        key, value = option.args
        haskey(options, key) && throw(ArgumentError("latent(...) repeats the $key argument."))
        options[key] = value
    end
    rank = get(options, :d, 1)
    rank isa Real && !(rank isa Bool) && isinteger(rank) && 1 <= rank <= length(traits) ||
        throw(ArgumentError("latent(...) needs a positive integer d no greater than the number of traits."))
    with_unique = get(options, :unique, true)
    with_unique isa Bool || throw(ArgumentError("latent(..., unique=...) must be true or false."))
    if !haskey(options, :unique)
        @warn "latent() includes a trait-specific diagonal variance by default. Use unique = false for a loadings-only term." maxlog = 1
    end
    return Symbol[traits...], grouping.args[3], Int(rank), with_unique
end

"""
    GLLVModels.R.gllvm(formula, data; unit = nothing, family = gaussian())

Fit a wide Gaussian model with one row per unit, trait intercepts and a
single latent term. Supply the formula as a Julia quoted expression and
the data as a table. Supply `unit` to name the grouping column. Omission
uses a literal `site` column when present. For example:

```julia
fit = GLLVModels.R.gllvm(:(traits(a, b, c) ~ 1 + latent(1 | id, d = 1)), data;
                          unit = "id")
```

`latent(..., unique = true)` uses trait-specific diagonal variance and
sets the Gaussian residual SD to one thousandth of the sample SD of all
responses, floored at `1e-6`, as in gllvmTMB's one-row-per-unit model.
Use `unique = false` to fit a shared residual SD. The result retains the
native fit, trait labels and the training data for post-fit calls.
"""
function gllvm(formula::Expr, data; unit = nothing, family = gaussian())
    family isa GLLVModels.Distributions.Normal ||
        throw(ArgumentError("This R.gllvm route supports gaussian() responses."))
    trait_names, group, rank, with_unique = _wide_gaussian_terms(formula)
    columns = columntable(data)
    if unit === nothing
        hasproperty(columns, :site) ||
            throw(ArgumentError("Supply unit with the name of the grouping column."))
        unit = :site
        @warn "Using the site column as unit. Set unit explicitly to select the grouping column." maxlog = 1
    end
    (unit === group || (unit isa AbstractString && unit == String(group))) ||
        throw(ArgumentError("unit must name the grouping column in latent(...)."))
    all(t -> hasproperty(columns, t), [group; trait_names]) ||
        throw(ArgumentError("data is missing a column named in the formula."))
    units = getproperty(columns, group)
    !any(ismissing, units) && allunique(units) ||
        throw(ArgumentError("This R.gllvm route requires one row per nonmissing unit."))
    responses = getproperty.(Ref(columns), trait_names)
    all(col -> all(value -> value isa Real && isfinite(value), col), responses) ||
        throw(ArgumentError("This Gaussian route requires finite, measured responses."))
    Y = stack((Float64.(col) for col in responses); dims = 1)
    if with_unique
        residual_sd = max(1e-3 * std(vec(Y)), 1e-6)
        @info "Fixing the observation residual SD because the unit-level diagonal absorbs the remaining variance." residual_sd maxlog = 1
        fit = GLLVModels.fit_gaussian_pervar_gllvm(Y; K = rank, fixed_residual_sd = residual_sd)
        return GaussianFit(fit, Y, nothing, string.(trait_names))
    end
    p, n = size(Y)
    X = zeros(p, n, p)
    for j in 1:p
        X[j, :, j] .= 1
    end
    fit = GLLVModels.fit_gaussian_gllvm(Y; K = rank, X)
    return GaussianFit(fit, Y, X, string.(trait_names))
end

"""
    GLLVModels.R.VP(fit)

Return variance shares for a Gaussian fit from `GLLVModels.R.gllvm`,
with trait names in `rownames` and R's component names in `colnames`.
The columns are `rr_B`, `diag_B` and `residual` when `unique = true`,
or `rr_B` and `residual` when `unique = false`. Select a named column
with, for example, `VP(fit)[:, "residual"]`.
"""
function VP(object::GaussianFit{GLLVModels.GaussianPerVarFit})
    fit = object.fit
    shares = GLLVModels._variance_share_matrix(length(object.traits), [
        "rr_B" => vec(sum(abs2, fit.Λ; dims = 2)),
        "diag_B" => fit.ψ²,
        "residual" => fill(abs2(fit.fixed_residual_sd), length(object.traits)),
    ])
    return NamedMatrix(shares, copy(object.traits), ("rr_B", "diag_B", "residual"))
end

function VP(object::GaussianFit{GLLVModels.GllvmFit})
    return NamedMatrix(GLLVModels.VP(object.fit), copy(object.traits), ("rr_B", "residual"))
end

function _fixed_effect_index(label::AbstractString)
    selector = match(r"^b_fix\[([1-9][0-9]*)\]$", label)
    index = selector === nothing ? nothing : tryparse(Int, only(selector.captures))
    index === nothing && throw(ArgumentError(
        "GLLVModels.R.confint expects a fixed-effect label such as \"b_fix[1]\"; got $(repr(label))"))
    return index
end

function _confidence_matrix(intervals, rownames, level)
    if hasproperty(intervals, :pd_hessian) && !intervals.pd_hessian
        @warn "The fitted Hessian is not positive definite. Interpret the interval bounds with care."
    end
    unavailable = .!isfinite.(intervals.lower) .| .!isfinite.(intervals.upper)
    if hasproperty(intervals, :status)
        unavailable .|= in.(intervals.status, Ref((:failed, :partial)))
    end
    if any(unavailable)
        @warn "Some confidence intervals have incomplete bounds." parm = rownames[unavailable]
    end
    colnames = (@sprintf("%.1f %%", 50 * (1 - level)), @sprintf("%.1f %%", 50 * (1 + level)))
    return NamedMatrix(hcat(intervals.lower, intervals.upper), rownames, colnames)
end

"""
    GLLVModels.R.confint(object, parm; level = 0.95, method = "profile", kwargs...)
    GLLVModels.R.confint(object; parm, level = 0.95, method = "profile", kwargs...)

Confidence intervals for explicit fixed-effect labels such as `"b_fix[1]"`
on a Gaussian `GllvmFit` or a fit from `GLLVModels.R.gllvm` with
`latent(..., unique = false)`. A vector of labels selects rows in coefficient order.
Use `method = "wald"` for Wald intervals. Return a two-column matrix with
`rownames` and `colnames` properties.

For a native fit without a stored data record, pass its original response
matrix as `y` and its fixed-effect design as `X`. The native
`GLLVModels.confint` entry point provides Julia's other interval routes.
"""
function confint(object::GLLVModels.GllvmFit, parm;
                 level::Real = 0.95, method = "profile", kwargs...)
    haskey(kwargs, :parm) && throw(ArgumentError("Supply parm either positionally or as a keyword."))
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    method isa AbstractString && method in ("profile", "wald") || throw(ArgumentError(
        "GLLVModels.R.confint supports method = \"profile\" or \"wald\" for Gaussian fixed effects"))
    labels = parm isa AbstractString ? [parm] : parm
    labels isa AbstractVector{<:AbstractString} && !isempty(labels) ||
        throw(ArgumentError("parm must be a fixed-effect label or a nonempty vector of labels"))
    indices = sort!(unique(_fixed_effect_index.(labels)))
    native_terms = ["beta[$i]" for i in indices]
    intervals = GLLVModels.confint(object; parm = native_terms, level, method = Symbol(method), kwargs...)
    intervals.term == native_terms ||
        throw(ArgumentError("The fitted model did not return all requested fixed-effect intervals."))
    return _confidence_matrix(intervals, ["b_fix[$i]" for i in indices], level)
end

function confint(object::GaussianFit{GLLVModels.GllvmFit}, parm; kwargs...)
    (haskey(kwargs, :y) || haskey(kwargs, :X)) && throw(ArgumentError(
        "This R.gllvm fit retained its training data. Omit y and X."))
    return confint(object.fit, parm; y = object.responses, X = object.design, kwargs...)
end

function confint(::GaussianFit{GLLVModels.GaussianPerVarFit}, parm; kwargs...)
    throw(ArgumentError("Qualified fixed-effect intervals currently require latent(..., unique = false)."))
end

function confint(object::Union{GLLVModels.GllvmFit,GaussianFit}; parm, kwargs...)
    return confint(object, parm; kwargs...)
end

include("r_api_extractors.jl")

end # module R
