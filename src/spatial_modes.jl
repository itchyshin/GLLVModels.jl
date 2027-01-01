# `spatial_indep`, `spatial_scalar`, and `spatial_dep`: the other three names in
# scorecard row `miss_spatial`, on machinery that is already in this package.
#
# gllvmTMB rewrites (R/brms-sugar.R):
#   spatial_indep  -> spde(form, .spatial_indep = TRUE)
#                     per-trait Matérn fields, shared κ, separate log_tau_spde
#   spatial_scalar -> spde(form, .spatial_scalar = TRUE)
#                     the same engine with log_tau_spde tied (one τ)
#   spatial_dep    -> spde(form, .spatial_latent = TRUE, d = n_traits)
#                     the full-rank spatial_latent engine
#
# `spatial_dep` calls `fit_spde_latent_gllvm` with `K = p`. It does not change
# `fit_spatial_dep_gllvm`, which stays the Arc 0 fail-loud stub.
#
# `spatial_indep` / `spatial_scalar` are Gaussian only. The trait fields are
# independent, so the joint marginal is the sum of `spde_gaussian_marginal_loglik`
# (one block per trait, shared κ and σ², τ tied or not). There is no Poisson
# Laplace for that block-diagonal model in this package.
#
# API status: EXPERIMENTAL. The repo has no API_STABLE / API_EXPERIMENTAL list.

"""
    SPDEIndepFit

!!! warning "Experimental"
    This export is experimental.

Result of [`spatial_indep`](@ref) and [`spatial_scalar`](@ref).

`β` is the length-`p` intercept. `τ` is the per-trait Matérn precision scale
(length `p`); when `common` is true every entry is the single tied scale.
`κ` is the shared inverse range, `σ2` the shared Gaussian nugget, `loglik`
the joint marginal log-likelihood, and `nodes` / `tris` the mesh.

`converged` is `false` when the optimiser reported success but every `τ` and `κ`
stayed at its start and the fitted field did not change the log-likelihood.
Rescale `Y` to a standard deviation near 1 and refit before reading `κ` or `τ`.
"""
struct SPDEIndepFit
    β::Vector{Float64}
    τ::Vector{Float64}
    κ::Float64
    σ2::Float64
    common::Bool
    loglik::Float64
    converged::Bool
    iterations::Int
    nodes::Any
    tris::Any
    α::Int
end

function Base.show(io::IO, f::SPDEIndepFit)
    print(io, "SPDEIndepFit(p=", length(f.β),
          f.common ? ", common" : ", per-trait τ",
          ", κ=", round(f.κ; sigdigits = 4),
          ", σ²=", round(f.σ2; sigdigits = 4),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    spatial_indep(Y, nodes, tris, locs; common=false, rho=1, family=Normal(),
                  α=2, κ_init=nothing, τ_init=nothing, g_tol=1e-5, iterations=500,
                  reml=false, algorithm=nothing, mask=nothing) -> SPDEIndepFit
    spatial_indep(term::Expr, Y, nodes, tris, locs; kwargs...) -> SPDEIndepFit

!!! warning "Experimental"
    This export is experimental.

Per-trait independent Matérn fields, the Julia name of gllvmTMB's
`spatial_indep(0 + trait | coords)`.

Each row of `Y` (`p × M`) is a trait observed at the `M` rows of `locs`.
The fields are independent, share the inverse range `κ`, and carry either a
separate precision scale `τ` (`common = false`, the default, matching R) or
one tied scale (`common = true`, the same model as [`spatial_scalar`](@ref)).
The observation nugget `σ²` is shared. The marginal for each trait is
[`spde_gaussian_marginal_loglik`](@ref); the joint log-likelihood is the sum.

`family` must be `Normal()`. The residual variance is estimated; it is not
read off `Normal(μ, σ)`. Poisson and the other response families are refused:
this package has no Laplace for independent per-trait SPDE fields.

`term` is a quoted call, because StatsModels' `@formula` does not parse the bar:

```julia
spatial_indep(:(spatial_indep(0 + trait | coords)),
              Y, nodes, tris, locs)
```

The bar LHS must be `0 + trait`. `common` and `rho` may be written in the
term. A keyword passed as well must agree with the term. `rho` other than 1,
an augmented LHS, and the pre-0.1.4 orientation `coords | trait` are refused.
`d` is not an argument of this term.

When not given, `κ` starts at `1 / extent` and `τ` at `extent^(α - 1)`, where `extent`
is the largest side of the box around the mesh nodes and `locs`, so the fit does not
depend on the unit of the coordinates.

Check `fit.converged` before reading `κ` or `τ`. It is `false` when both stayed at
their start and the fitted field did not change the log-likelihood. Rescale `Y` to a
standard deviation near 1 and refit. If the rescaled fit still reports no field, the
data may contain no detectable spatial field.

`reml = true` maximises the restricted likelihood instead and returns a
[`GaussianREMLTermsFit`](@ref) (`model = :spatial`): `extract_Sigma(fit; level = :spatial)` is the
diagonal field covariance for `τ = 1`, and `relation` holds `κ` and `τ = 1 ./ sqrt.(diag(Σ))`.
`Y` may then have `missing` cells, or a Boolean `mask`. `algorithm` is `:ai_reml` (the default) or
`:lbfgs`; `κ_init`, `τ_init` and `g_tol` are not used and must be left out.
"""
function spatial_indep end

function spatial_indep(Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix;
        common::Bool = false, rho::Real = 1, family = Normal(),
        α::Integer = 2, κ_init::Union{Nothing,Real} = nothing,
        τ_init::Union{Nothing,Real} = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500, reml = false, algorithm = nothing,
        mask = nothing, kwargs...)
    _spatial_mode_reject_unknown(:spatial_indep, kwargs)
    rho == 1 || throw(ArgumentError(
        "spatial_indep rho = $(rho) is outside this slice; only rho = 1 is accepted."))
    family isa Normal || reml !== true || throw(ArgumentError(
        "spatial_indep: reml = true needs family = Normal(); got $(nameof(typeof(family)))."))
    family isa Normal || throw(ArgumentError(
        "spatial_indep is the Gaussian SPDE marginal (sum of spde_gaussian_marginal_loglik). " *
        "Got family $(nameof(typeof(family))). Poisson and other families are not implemented " *
        "for independent per-trait fields."))
    search = _reml_controls("spatial_indep", reml, algorithm,
        (; κ_init = (κ_init, nothing), τ_init = (τ_init, nothing), g_tol = (g_tol, 1e-5)))
    reml && return _fit_spatial_reml("spatial_indep", Y, nodes, tris, locs; mask, α,
        diag = common ? :common : :diag, algorithm = search, iterations)
    _refuse_mask_route("spatial_indep", mask)
    return _fit_spatial_indep_gaussian(Y, nodes, tris, locs;
        common = common, α = α, κ_init = κ_init, τ_init = τ_init,
        g_tol = g_tol, iterations = iterations)
end

function spatial_indep(term::Expr, Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix; kwargs...)
    spec = _parse_spatial_mode_term(term, :spatial_indep)
    kw = Dict{Symbol,Any}(kwargs)
    common = _spatial_mode_agree(kw, :common, spec.common, :spatial_indep, "common")
    rho = _spatial_mode_agree(kw, :rho, spec.rho, :spatial_indep, "rho")
    delete!(kw, :common)
    delete!(kw, :rho)
    return spatial_indep(Y, nodes, tris, locs; common = common, rho = rho, kw...)
end

"""
    spatial_scalar(Y, nodes, tris, locs; kwargs...) -> SPDEIndepFit
    spatial_scalar(term::Expr, Y, nodes, tris, locs; kwargs...) -> SPDEIndepFit

!!! warning "Experimental"
    This export is experimental.

One shared spatial-field variance, the Julia name of gllvmTMB's
`spatial_scalar(0 + trait | coords)`.

This is [`spatial_indep`](@ref) with `common = true`: each trait has its own
independent Matérn field, and every field has the same precision scale `τ`
and the same inverse range `κ`. R documents `spatial_scalar` as the
soft-deprecated spelling of `spatial_indep(..., common = TRUE)`. The two Julia
calls fit that same model.

`common` is not an argument here. `family` must be `Normal()`, as for
`spatial_indep`. `rho` other than 1 is refused.

`reml = true` (experimental) maximises the restricted likelihood instead and returns a
[`GaussianREMLTermsFit`](@ref), as for [`spatial_indep`](@ref); the next paragraph is then about
maximum likelihood fits only.

Check `fit.converged` before reading `κ` or `τ`. It is `false` when both stayed at
their start and the fitted field did not change the log-likelihood. Rescale `Y` to a
standard deviation near 1 and refit. If the rescaled fit still reports no field, the
data may contain no detectable spatial field.
"""
function spatial_scalar end

function spatial_scalar(Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix; kwargs...)
    kw = Dict{Symbol,Any}(kwargs)
    haskey(kw, :common) && throw(ArgumentError(
        "spatial_scalar is the tied-tau model and does not take common=. " *
        "It is spatial_indep(..., common = true)."))
    return spatial_indep(Y, nodes, tris, locs; common = true, kw...)
end

function spatial_scalar(term::Expr, Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix; kwargs...)
    _parse_spatial_mode_term(term, :spatial_scalar)
    kw = Dict{Symbol,Any}(kwargs)
    haskey(kw, :common) && throw(ArgumentError(
        "spatial_scalar is the tied-tau model and does not take common=."))
    return spatial_scalar(Y, nodes, tris, locs; kw...)
end

"""
    spatial_dep(Y, nodes, tris, locs; rho=1, kwargs...) -> SPDELatentFit
    spatial_dep(term::Expr, Y, nodes, tris, locs; kwargs...) -> SPDELatentFit

!!! warning "Experimental"
    This export is experimental.

Full unstructured spatial trait covariance, the Julia name of gllvmTMB's
`spatial_dep(0 + trait | coords)`.

R rewrites this term to `spatial_latent` at rank `d = n_traits`. This wrapper
calls [`fit_spde_latent_gllvm`](@ref) with `K` equal to the number of rows of
`Y`. `kwargs` are forwarded (`family`, `link`, `α`, `g_tol`, `iterations`,
and the rest of that fitter's keywords). Do not pass `K` or `d`; the rank is
the trait count.

The underlying fitter's default `family` is `Poisson()`. Pass
`family = Normal()` for the Gaussian model R fits with `family = gaussian()`.

R fixes the shared field scale at 1 and stores it in `Λ`. This fitter still
estimates one `τ` for all factors, so the identified loadings
are `Λ / τ`, up to a sign on each column.

`reml = true` needs `family = Normal()` and returns a [`GaussianREMLTermsFit`](@ref), as
[`fit_spde_latent_gllvm`](@ref) does.

`rho` other than 1, `unique`, and an augmented LHS are refused. This wrapper
does not call [`fit_spatial_dep_gllvm`](@ref); that function remains the
unimplemented Arc 0 entry point.
"""
function spatial_dep end

function spatial_dep(Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix;
        rho::Real = 1, kwargs...)
    rho == 1 || throw(ArgumentError(
        "spatial_dep rho = $(rho) is outside this slice; only rho = 1 is accepted."))
    for key in (:K, :d, :unique)
        haskey(kwargs, key) && throw(ArgumentError(
            "spatial_dep does not take $(key)=. The rank is the number of traits " *
            "(R's spatial_dep has no d); the fit is fit_spde_latent_gllvm with K = p."))
    end
    p = size(Y, 1)
    p >= 1 || throw(ArgumentError("spatial_dep needs at least one trait; got p = $p"))
    return fit_spde_latent_gllvm(Y, nodes, tris, locs; K = p, kwargs...)
end

function spatial_dep(term::Expr, Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix; kwargs...)
    spec = _parse_spatial_mode_term(term, :spatial_dep)
    kw = Dict{Symbol,Any}(kwargs)
    rho = _spatial_mode_agree(kw, :rho, spec.rho, :spatial_dep, "rho")
    delete!(kw, :rho)
    return spatial_dep(Y, nodes, tris, locs; rho = rho, kw...)
end

# ---------------------------------------------------------------------------
# Gaussian indep / scalar fit. Joint loglik = sum of univariate SPDE marginals.
# ---------------------------------------------------------------------------

function _fit_spatial_indep_gaussian(Y::AbstractMatrix, nodes::AbstractMatrix,
        tris::AbstractMatrix{<:Integer}, locs::AbstractMatrix;
        common::Bool, α::Integer, κ_init::Union{Nothing,Real},
        τ_init::Union{Nothing,Real},
        g_tol::Real, iterations::Integer)
    p, M = size(Y)
    p >= 1 || throw(ArgumentError("spatial_indep needs at least one trait; got p = $p"))
    size(locs, 1) == M || throw(ArgumentError(
        "spatial_indep: locs must have one row per site (M = $M); got $(size(locs, 1))"))
    κ_init === nothing || κ_init > 0 || throw(ArgumentError(
        "spatial_indep κ_init must be positive; got $κ_init"))
    τ_init === nothing || τ_init > 0 || throw(ArgumentError(
        "spatial_indep τ_init must be positive; got $τ_init"))
    _spde_check_start_scale("spatial_indep", "κ_init", κ_init)      # Inf passes `> 0`
    if τ_init !== nothing
        τ_init > 0 || throw(ArgumentError("spatial_indep τ_init must be positive; got $τ_init"))
        _spde_check_start_scale("spatial_indep", "τ_init", τ_init)
    end
    Yv = Matrix{Float64}(Y)
    if !all(isfinite, Yv)
        throw(ArgumentError(
            "spatial_indep: Y contains non-finite values at indices " *
            "$(findall(!isfinite, Yv)); this fitter takes complete finite responses"))
    end

    Cdiag, G = spde_fem(nodes, tris)
    A = spde_projector(nodes, tris, locs)
    _spde_warn_absolute_kappa_tau(nodes, locs, κ_init, τ_init, "spatial_indep")
    κ0 = _spde_default_start(nodes, locs, α, κ_init, τ_init)[1]

    nτ = common ? 1 : p
    β0 = vec(mean(Yv; dims = 2))
    σ20 = mean([var(@view Yv[t, :]) for t in 1:p])
    σ20 = σ20 > 0 ? float(σ20) : 1.0
    τ0 = [_spde_tau_start(τ_init, κ0, common ? σ20 : var(@view Yv[t, :])) for t in 1:nτ]
    θ0 = vcat(β0, log.(τ0), log(κ0), log(σ20))

    function negll(θ)
        β = @view θ[1:p]
        logτ = @view θ[(p + 1):(p + nτ)]
        κ = exp(θ[p + nτ + 1])
        σ2 = exp(θ[p + nτ + 2])
        (isfinite(κ) && κ > 0 && isfinite(σ2) && σ2 > 0 && all(isfinite, logτ)) || return Inf
        ll = 0.0
        for t in 1:p
            τt = exp(common ? logτ[1] : logτ[t])
            τt > 0 || return Inf
            v = try
                Q = spde_precision(Cdiag, G, κ, τt; α = Int(α))
                spde_gaussian_marginal_loglik(@view(Yv[t, :]), A, Q, σ2; μ = β[t])
            catch err
                _spde_infeasible(err) || rethrow()
                return Inf
            end
            isfinite(v) || return Inf
            ll += v
        end
        return -ll
    end

    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls,
                         Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    β̂ = Vector{Float64}(θ̂[1:p])
    logτ̂ = θ̂[(p + 1):(p + nτ)]
    τ̂ = common ? fill(exp(logτ̂[1]), p) : exp.(logτ̂)
    κ̂ = exp(θ̂[p + nτ + 1])
    σ2̂ = exp(θ̂[p + nτ + 2])
    ll, conv, it = _spde_kappa_ridge_verdict(res, θ0, κ̂, nodes, tris, "spatial_indep / spatial_scalar")
    if conv && _spde_no_field_at_start(θ̂, θ0, (p + 1):(p + nτ + 1), ll,
                                       _spde_iid_loglik(Yv .- β̂, σ2̂))
        conv = false                       # no τ and no κ left the no-field plateau
    end
    return SPDEIndepFit(β̂, τ̂, κ̂, σ2̂, common, ll, conv, it, nodes, tris, Int(α))
end

function _spatial_mode_reject_unknown(fn::Symbol, kwargs)
    isempty(kwargs) && return nothing
    extra = join(sort(String.(collect(keys(kwargs)))), ", ")
    throw(ArgumentError("$fn does not accept keyword(s) $extra"))
end

function _spatial_mode_agree(kw::Dict{Symbol,Any}, key::Symbol, from_term, fn::Symbol, name::AbstractString)
    haskey(kw, key) || return from_term
    given = kw[key]
    given == from_term && return from_term
    throw(ArgumentError(
        "$fn $(name) = $(given) disagrees with the formula term $(name) = $(from_term)"))
end

const _SPATIAL_MODE_ALLOWED = Dict{Symbol,NTuple{N,Symbol} where N}(
    :spatial_indep => (:common, :coords, :mesh, :rho),
    :spatial_scalar => (:coords, :mesh),
    :spatial_dep => (:coords, :mesh, :rho),
)

# _parse_spatial_mode_term(expr, fn) -> NamedTuple
# Read one quoted `spatial_indep` / `spatial_scalar` / `spatial_dep` call.
# Internal. Returns `(common, rho)`. `spatial_scalar` is always `common = true`.
# Comment only; a docstring would trip missing_docs.
function _parse_spatial_mode_term(expr::Expr, fn::Symbol)
    (expr.head === :call && !isempty(expr.args) && expr.args[1] === fn) ||
        throw(ArgumentError("not a $(fn)(...) term: `$expr`"))
    rest = expr.args[2:end]
    isempty(rest) && throw(ArgumentError(
        "$fn(...) requires a `0 + trait | coords` bar expression"))
    bar = rest[1]
    (bar isa Expr && bar.head === :call && length(bar.args) == 3 && bar.args[1] === :|) ||
        throw(ArgumentError(
            "$fn(...) requires a `0 + trait | coords` bar expression as its first argument; got `$bar`"))
    lhs, group_expr = bar.args[2], bar.args[3]
    if group_expr === :trait && lhs isa Symbol
        throw(ArgumentError(
            "$fn($(lhs) | trait) is the pre-0.1.4 orientation and is not accepted. " *
            "Use $(fn)(0 + trait | coords)."))
    end
    _spatial_mode_assert_lhs(fn, lhs)
    group_expr isa Symbol || throw(ArgumentError(
        "$fn(...) group must be a bare column symbol; got `$group_expr`"))
    kwargs = _spatial_mode_kwargs(fn, rest[2:end])
    extra = setdiff(keys(kwargs), _SPATIAL_MODE_ALLOWED[fn])
    isempty(extra) || throw(ArgumentError(
        "$fn(...) does not accept keyword(s) " * join(sort(String.(collect(extra))), ", ")))
    common = false
    if fn === :spatial_indep && haskey(kwargs, :common)
        common = _spatial_mode_literal_bool(kwargs[:common], :common)
    elseif fn === :spatial_scalar
        common = true
    end
    rho = 1
    if haskey(kwargs, :rho)
        rho = _spatial_mode_literal_rho(kwargs[:rho])
    end
    if haskey(kwargs, :coords)
        _spatial_latent_coords_token(kwargs[:coords])
    end
    if haskey(kwargs, :mesh)
        m = kwargs[:mesh]
        (m isa Symbol || (m isa QuoteNode && m.value isa Symbol)) || throw(ArgumentError(
            "$fn mesh= must be a bare name in the quoted term; pass the mesh as nodes and tris. Got `$m`"))
    end
    return (common = common, rho = rho)
end

function _spatial_mode_assert_lhs(fn::Symbol, lhs)
    if lhs isa Expr && lhs.head === :call && length(lhs.args) == 3 &&
            lhs.args[1] === :+ && lhs.args[2] == 0 && lhs.args[3] === :trait
        return nothing
    end
    throw(ArgumentError(
        "$fn(...) accepts only the LHS `0 + trait`; got `$lhs`. " *
        "Augmented terms (`1 + x | coords`) and `1 | g` are not implemented."))
end

function _spatial_mode_kwargs(fn::Symbol, args)
    kwargs = Dict{Symbol,Any}()
    for a in args
        (a isa Expr && a.head === :kw && length(a.args) == 2 && a.args[1] isa Symbol) ||
            throw(ArgumentError(
                "$fn arguments after the bar formula must be named (key = value); got `$a`"))
        key = a.args[1]::Symbol
        haskey(kwargs, key) && throw(ArgumentError("duplicate keyword `$key`"))
        kwargs[key] = a.args[2]
    end
    return kwargs
end

function _spatial_mode_literal_bool(expr, key::Symbol)
    expr isa Bool || throw(ArgumentError("`$key` must be a literal `true` or `false`; got `$expr`"))
    return expr
end

function _spatial_mode_literal_rho(expr)
    (expr isa Real && !(expr isa Bool)) || throw(ArgumentError(
        "`rho` must be a numeric literal; got `$expr`"))
    return expr
end
