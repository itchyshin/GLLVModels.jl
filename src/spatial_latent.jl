# `spatial_latent`: the R formula term `spatial_latent(0 + trait | coords, d = K)`
# (gllvmTMB R/brms-sugar.R), mapped onto the existing SPDE latent fitter.
#
# R's `spatial_latent` is an inert formula marker. The engine twin already in
# this package is `fit_spde_latent_gllvm`. This file is the public name and
# the quoted-term parser for the low-rank path only (`unique = false`,
# `rho = 1`, LHS `0 + trait`). The other three scorecard names live in
# `spatial_modes.jl`: `spatial_dep` is this fitter at full rank, and
# `spatial_indep` / `spatial_scalar` sum the Gaussian SPDE marginal.
#
# API status: EXPERIMENTAL. The repo has no API_STABLE / API_EXPERIMENTAL list.

"""
    spatial_latent(Y, nodes, tris, locs; d=1, unique=false, rho=1, kwargs...) -> SPDELatentFit
    spatial_latent(term::Expr, Y, nodes, tris, locs; kwargs...) -> SPDELatentFit

!!! warning "Experimental"
    This export is experimental.

Reduced-rank spatial latent factors, the Julia name of gllvmTMB's
`spatial_latent(0 + trait | coords, d = K)`.

The fit is [`fit_spde_latent_gllvm`](@ref) with `K = d`: `K` shared
Matérn SPDE fields on the mesh `(nodes, tris)`, observed at `locs` (`M × 2`),
drive the `p` rows of `Y` (`p × M`) through a loading matrix. `kwargs` are
forwarded (`family`, `link`, `α`, `g_tol`, `iterations`, and the rest of
that fitter's keywords). Do not pass `K`; the rank argument is `d`, as in R.

`term` is a quoted call, because StatsModels' `@formula` does not parse the
bar:

```julia
spatial_latent(:(spatial_latent(0 + trait | coords, d = 1)),
               Y, nodes, tris, locs; family = Normal())
```

The bar LHS must be `0 + trait`. The name after `|` is the coordinate
placeholder (R's `coords`); the locations used are `locs`, and the mesh is
`nodes` and `tris` rather than an `fmesher` object. `d`, `unique`, and `rho`
may be written in the term. A keyword passed as well must agree with the term.
Omitted flags take R's defaults: `d = 1`, `unique = false`, `rho = 1`.

This slice refuses what it does not fit, rather than ignoring it:

* `unique = true` (per-trait spatial diagonal on top of the loadings)
* `rho != 1`
* an augmented LHS (`1 + x | coords`) or the pre-0.1.4 orientation `coords | trait`
* `d` larger than the number of rows of `Y`

R fixes the shared field precision at 1 and puts that scale in `Λ`.
[`fit_spde_latent_gllvm`](@ref) still estimates `τ`, so only `Λ / τ` is
identified. This wrapper does not change that estimator.

The underlying fitter's default `family` is `Poisson()`. Pass
`family = Normal()` for the Gaussian model R fits with `family = gaussian()`.
With it, `reml = true` maximises the restricted likelihood and returns a
[`GaussianREMLTermsFit`](@ref), as [`fit_spde_latent_gllvm`](@ref) does.
"""
function spatial_latent end

function spatial_latent(Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix;
        d::Integer = 1, unique::Bool = false, rho::Real = 1, kwargs...)
    _spatial_latent_check_scope(d, unique, rho, size(Y, 1))
    haskey(kwargs, :K) && throw(ArgumentError(
        "spatial_latent uses d= for the latent rank (R's spatial_latent(d = K)); " *
        "do not pass K= (that name belongs to fit_spde_latent_gllvm)"))
    return fit_spde_latent_gllvm(Y, nodes, tris, locs; K = Int(d), kwargs...)
end

function spatial_latent(term::Expr, Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix; kwargs...)
    spec = _parse_spatial_latent_term(term)
    kw = Dict{Symbol,Any}(kwargs)
    d = _spatial_latent_agree(kw, :d, spec.d, "d")
    unique = _spatial_latent_agree(kw, :unique, spec.unique, "unique")
    rho = _spatial_latent_agree(kw, :rho, spec.rho, "rho")
    delete!(kw, :d)
    delete!(kw, :unique)
    delete!(kw, :rho)
    return spatial_latent(Y, nodes, tris, locs; d = d, unique = unique, rho = rho, kw...)
end

function _spatial_latent_agree(kw::Dict{Symbol,Any}, key::Symbol, from_term, name::AbstractString)
    haskey(kw, key) || return from_term
    given = kw[key]
    given == from_term && return from_term
    throw(ArgumentError(
        "spatial_latent $(name) = $(given) disagrees with the formula term $(name) = $(from_term)"))
end

function _spatial_latent_check_scope(d::Integer, unique::Bool, rho::Real, p::Integer)
    d >= 1 || throw(ArgumentError("spatial_latent d must be a positive integer; got $d"))
    unique && throw(ArgumentError(
        "spatial_latent(..., unique = true) is not implemented in this slice " *
        "(per-trait spatial diagonal on top of the loadings). Pass unique = false."))
    rho == 1 || throw(ArgumentError(
        "spatial_latent rho = $(rho) is outside this slice; only rho = 1 is accepted."))
    d > p && throw(ArgumentError(
        "spatial_latent(d = $(d)) exceeds the number of traits ($(p)); the latent rank must satisfy d <= p."))
    return nothing
end

# _parse_spatial_latent_term(expr) -> NamedTuple
# Read one quoted `spatial_latent(0 + trait | coords, d = K)` call.
# Internal. Returns `(d, unique, rho)`.
# Comment only; a docstring would trip missing_docs.
function _parse_spatial_latent_term(expr::Expr)
    (expr.head === :call && !isempty(expr.args) && expr.args[1] === :spatial_latent) ||
        throw(ArgumentError("not a spatial_latent(...) term: `$expr`"))
    rest = expr.args[2:end]
    isempty(rest) && throw(ArgumentError(
        "spatial_latent(...) requires a `0 + trait | coords` bar expression"))
    bar = rest[1]
    (bar isa Expr && bar.head === :call && length(bar.args) == 3 && bar.args[1] === :|) ||
        throw(ArgumentError(
            "spatial_latent(...) requires a `0 + trait | coords` bar expression as its first argument; got `$bar`"))
    lhs, group_expr = bar.args[2], bar.args[3]
    if group_expr === :trait && lhs isa Symbol
        throw(ArgumentError(
            "spatial_latent($(lhs) | trait) is the pre-0.1.4 orientation and is not accepted in this slice. " *
            "Use spatial_latent(0 + trait | coords, d = K)."))
    end
    _spatial_latent_assert_lhs(lhs)
    group_expr isa Symbol || throw(ArgumentError(
        "spatial_latent(...) group must be a bare column symbol; got `$group_expr`"))
    kwargs = _spatial_latent_kwargs(rest[2:end])
    allowed = (:d, :unique, :coords, :mesh, :rho)
    extra = setdiff(keys(kwargs), allowed)
    isempty(extra) || throw(ArgumentError(
        "spatial_latent(...) does not accept keyword(s) " *
        join(sort(String.(collect(extra))), ", ")))
    d = haskey(kwargs, :d) ? _spatial_latent_positive_int(kwargs[:d], :d) : 1
    unique = haskey(kwargs, :unique) ? _spatial_latent_literal_bool(kwargs[:unique], :unique) : false
    rho = haskey(kwargs, :rho) ? _spatial_latent_literal_rho(kwargs[:rho]) : 1
    if haskey(kwargs, :coords)
        _spatial_latent_coords_token(kwargs[:coords])
    end
    if haskey(kwargs, :mesh)
        m = kwargs[:mesh]
        (m isa Symbol || (m isa QuoteNode && m.value isa Symbol)) || throw(ArgumentError(
            "spatial_latent mesh= must be a bare name in the quoted term; pass the mesh as nodes and tris. Got `$m`"))
    end
    return (d = d, unique = unique, rho = rho)
end

function _spatial_latent_assert_lhs(lhs)
    if lhs isa Expr && lhs.head === :call && length(lhs.args) == 3 &&
            lhs.args[1] === :+ && lhs.args[2] == 0 && lhs.args[3] === :trait
        return nothing
    end
    throw(ArgumentError(
        "spatial_latent(...) in this slice accepts only the LHS `0 + trait`; got `$lhs`. " *
        "Augmented terms (`1 + x | coords`) and `1 | g` are not implemented."))
end

function _spatial_latent_kwargs(args)
    kwargs = Dict{Symbol,Any}()
    for a in args
        (a isa Expr && a.head === :kw && length(a.args) == 2 && a.args[1] isa Symbol) ||
            throw(ArgumentError(
                "spatial_latent arguments after the bar formula must be named (key = value); got `$a`"))
        key = a.args[1]::Symbol
        haskey(kwargs, key) && throw(ArgumentError("duplicate keyword `$key`"))
        kwargs[key] = a.args[2]
    end
    return kwargs
end

function _spatial_latent_positive_int(expr, key::Symbol)
    expr isa Integer && !(expr isa Bool) && expr > 0 && return Int(expr)
    throw(ArgumentError("`$key` must be a positive integer literal; got `$expr`"))
end

function _spatial_latent_literal_bool(expr, key::Symbol)
    expr isa Bool || throw(ArgumentError("`$key` must be a literal `true` or `false`; got `$expr`"))
    return expr
end

function _spatial_latent_literal_rho(expr)
    (expr isa Real && !(expr isa Bool)) || throw(ArgumentError(
        "`rho` must be a numeric literal; got `$expr`"))
    return expr
end

function _spatial_latent_coords_token(expr)
    expr isa Symbol && return nothing
    expr isa QuoteNode && expr.value isa Symbol && return nothing
    expr isa String && return nothing
    if expr isa Expr && expr.head === :vect && all(a -> a isa Symbol || a isa String, expr.args)
        return nothing
    end
    throw(ArgumentError(
        "spatial_latent coords= must be a placeholder name or a vector of names; got `$expr`"))
end
