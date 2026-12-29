# Response-column coefficients — Gaussian IID slice of gllvmTMB's
# column_coef / phylo_coef / animal_coef / kernel_coef / spatial_coef.
#
# R's helpers are formula markers. They place a coefficient matrix on the
# response columns: each column has a coefficient vector with covariance Σ
# across the basis (`|` full, `||` diagonal), and the columns are tied by a
# source covariance (identity for column_coef). This file parses the same
# bar formulas and, for the IID Gaussian source only, maximises the marginal
# likelihood. The other four sources are parsed and refused at fit time:
# none of the existing phylo / animal / kernel / spatial fitters is that
# Kronecker coefficient model.

"""
    ColumnCoefTerm

EXPERIMENTAL: parsed response-column coefficient term. `helper` is `:column_coef`,
`:phylo_coef`, `:animal_coef`, `:kernel_coef`, or `:spatial_coef`. `source`
is `:iid`, `:phylo`, `:animal`, `:kernel`, or `:spatial`. `correlated` is
`true` for `|` and `false` for `||`. `basis` is the ordered coefficient
basis, `"(Intercept)"` first when the bar includes an intercept. `rho_mode`
is `:none` (IID), `:fixed`, or `:estimated`. `rho` is the fixed source
strength, or `nothing` when it is not fixed. `payload` holds the source
object (`tree`, `vcv`, `pedigree`, `A`, `Ainv`, `K`, `name`, or `mesh`).
"""
struct ColumnCoefTerm
    helper::Symbol
    source::Symbol
    correlated::Bool
    intercept::Bool
    predictors::Vector{String}
    basis::Vector{String}
    group::String
    rho_mode::Symbol
    rho::Union{Nothing,Float64}
    payload::NamedTuple
end

"""
    ColumnCoefTable

EXPERIMENTAL: fixed-effect coefficient table for a Gaussian response-column coefficient
fit, with the columns gllvmTMB's `summary` prints: `term`, `Estimate`,
`Std.Err`, and `status`. `Std.Err` is the observed-information standard
error of the marginal likelihood. A non-positive-definite Hessian leaves
that standard error as `NaN` and `status` as `"unavailable"`.
"""
struct ColumnCoefTable
    term::Vector{String}
    Estimate::Vector{Float64}
    StdErr::Vector{Float64}
    status::Vector{String}
end

"""
    GaussianColumnCoefFit

EXPERIMENTAL: Gaussian IID response-column coefficient fit from
[`fit_gaussian_column_coef`](@ref). `beta` holds the shared fixed effects,
`Sigma` the coefficient-basis covariance (rows and columns in `basis`
order), and `sigma_eps` the residual standard deviation. `loglik` is the
marginal Gaussian log-likelihood.
"""
struct GaussianColumnCoefFit
    beta::Vector{Float64}
    fixed_names::Vector{String}
    sigma_eps::Float64
    Sigma::Matrix{Float64}
    basis::Vector{String}
    column_labels::Vector{String}
    n::Int
    group::String
    correlated::Bool
    loglik::Float64
    converged::Bool
    iterations::Int
    gradient_norm::Float64
    table::ColumnCoefTable
end

function Base.show(io::IO, fit::GaussianColumnCoefFit)
    print(io, "GaussianColumnCoefFit(p=", length(fit.column_labels),
          ", basis=", length(fit.basis),
          ", σ_eps=", round(fit.sigma_eps; sigdigits=4),
          ", loglik=", round(fit.loglik; sigdigits=7),
          fit.converged ? "" : ", NOT CONVERGED", ")")
end

function Base.show(io::IO, ::MIME"text/plain", ct::ColumnCoefTable)
    println(io, "ColumnCoefTable (", length(ct.term), " terms)")
    println(io, "term  Estimate  Std.Err  status")
    for i in eachindex(ct.term)
        se = isfinite(ct.StdErr[i]) ? string(round(ct.StdErr[i]; sigdigits=6)) : "NaN"
        println(io, ct.term[i], "  ", round(ct.Estimate[i]; sigdigits=6), "  ", se,
                "  ", ct.status[i])
    end
end

# ---------------------------------------------------------------------------
# Formula markers. Julia quotes the bar; R captures it by non-standard
# evaluation. `:(0 + x | trait)` and `:(1 + x || trait)` are the two forms.
# ---------------------------------------------------------------------------

function _column_coef_split_bar(formula::Expr, helper::Symbol)
    correlated, lhs, group = if formula.head === :call && length(formula.args) == 3 &&
                                (formula.args[1] === :| || formula.args[1] === :||)
        formula.args[1] === :|, formula.args[2], formula.args[3]
    elseif formula.head === :|| && length(formula.args) == 2
        false, formula.args[1], formula.args[2]
    else
        throw(ArgumentError(
            "The first argument to $helper must have the form `1 + x | trait` or `1 + x || trait`."))
    end
    group isa Symbol || throw(ArgumentError(
        "$helper group must be a bare response-column symbol; got `$group`."))
    return correlated, lhs, String(group)
end

_flatten_plus(x) = Any[x]
function _flatten_plus(expr::Expr)
    if expr.head === :call && !isempty(expr.args) && expr.args[1] === :+
        out = Any[]
        for a in expr.args[2:end]
            append!(out, _flatten_plus(a))
        end
        return out
    end
    return Any[expr]
end

function _column_coef_parse_basis(lhs, helper::Symbol)
    parts = _flatten_plus(lhs)
    controls = Int[]
    predictors = String[]
    for part in parts
        if part isa Integer && !(part isa Bool) && (part == 0 || part == 1)
            push!(controls, Int(part))
        elseif part isa Symbol
            name = String(part)
            name == "(Intercept)" && throw(ArgumentError(
                "(Intercept) is reserved for the response-column coefficient intercept. Use an explicit `1`."))
            push!(predictors, name)
        else
            throw(ArgumentError(
                "Coefficient predictors must be bare column names; transformations and interactions are not admitted (got `$part`)."))
        end
    end
    isempty(controls) && throw(ArgumentError(
        "A response-column coefficient basis must state its intercept explicitly. Use `1 + x` or `0 + x`; a bare `x` is ambiguous."))
    length(controls) == 1 || throw(ArgumentError(
        "The coefficient basis contains repeated or conflicting intercept controls."))
    intercept = controls[1] == 1
    !intercept && isempty(predictors) && throw(ArgumentError(
        "`0` selects no response-column coefficients."))
    length(unique(predictors)) == length(predictors) || throw(ArgumentError(
        "Coefficient predictors must be distinct."))
    basis = intercept ? vcat("(Intercept)", predictors) : copy(predictors)
    return intercept, predictors, basis
end

function _column_coef_check_rho(rho, ::Symbol)
    rho === nothing && return (:estimated, nothing)
    if !(rho isa Real) || rho isa Bool || !isfinite(Float64(rho)) || rho < 0 || rho > 1
        throw(ArgumentError("rho must be nothing or one numeric value in [0, 1]."))
    end
    return (:fixed, Float64(rho))
end

function _column_coef_term(helper::Symbol, source::Symbol, formula::Expr;
        rho=nothing, rho_mode::Symbol=:estimated, payload::NamedTuple=(;))
    correlated, lhs, group = _column_coef_split_bar(formula, helper)
    intercept, predictors, basis = _column_coef_parse_basis(lhs, helper)
    return ColumnCoefTerm(helper, source, correlated, intercept, predictors, basis,
                          group, rho_mode, rho, payload)
end

"""
    column_coef(formula::Expr) -> ColumnCoefTerm
    column_coef(fit::GaussianColumnCoefFit) -> ColumnCoefTable

EXPERIMENTAL: IID response-column coefficients. `formula` is a quoted bar,
`:(0 + x | trait)` or `:(1 + x || trait)`. `|` fits a full covariance across
the coefficient basis and `||` a diagonal one. The response columns are
independent (source covariance `I`).

Called on a [`GaussianColumnCoefFit`](@ref), `column_coef` returns the
fixed-effect table (`term`, `Estimate`, `Std.Err`, `status`).

This slice fits the marker with [`fit_gaussian_column_coef`](@ref). It does
not take `rho`.

```julia
term = column_coef(:(0 + x | trait))
fit = fit_gaussian_column_coef(Y, x, term)
column_coef(fit)
```
"""
function column_coef(formula::Expr; kwargs...)
    isempty(kwargs) || throw(ArgumentError(
        "column_coef is IID and has no rho argument; got $(join(keys(kwargs), ", "))."))
    return _column_coef_term(:column_coef, :iid, formula; rho=nothing, rho_mode=:none)
end

column_coef(fit::GaussianColumnCoefFit) = fit.table

"""
    phylo_coef(formula::Expr; tree=nothing, vcv=nothing, rho=nothing) -> ColumnCoefTerm

EXPERIMENTAL: phylogenetic response-column coefficients. Supply exactly one of `tree` or
`vcv`. `rho = nothing` (the default) asks to estimate the source mixture
`rho * K + (1 - rho) * diag(diag(K))`; a number in `[0, 1]` fixes it.

Use `phylo_coef(1 + x | response, vcv = K)` in a quoted [`gllvm`](@ref)
Gaussian formula with `kernel_env = (; K)` and matrix order in
`kernel_labels`. A dense `vcv` is a covariance. A sparse `vcv`
is a precision matrix. For `tree = tree`, supply a Newick string or
an augmented phylogeny in `kernel_env`; its tip labels identify responses.
[`fit_gaussian_column_coef`](@ref) fits IID coefficients.
"""
function phylo_coef(formula::Expr; tree=nothing, vcv=nothing, rho=nothing)
    nsrc = (tree !== nothing) + (vcv !== nothing)
    nsrc == 1 || throw(ArgumentError(
        "phylo_coef accepts one response-column source, not both tree and vcv. Supply exactly one."))
    mode, rho_v = _column_coef_check_rho(rho, :phylo_coef)
    return _column_coef_term(:phylo_coef, :phylo, formula; rho=rho_v, rho_mode=mode,
                             payload=(; tree, vcv))
end

"""
    animal_coef(formula::Expr; pedigree=nothing, A=nothing, Ainv=nothing, rho=1) -> ColumnCoefTerm

EXPERIMENTAL: animal response-column coefficients. Supply exactly one of `pedigree`, `A`,
or `Ainv`. `rho` is one number in `[0, 1]` (default `1`). Estimated `rho`
is not available.

Use `animal_coef(1 + x | response, A = A)` in a quoted [`gllvm`](@ref)
Gaussian formula with `kernel_env = (; A)` and matrix order in
`kernel_labels`. Use `Ainv` for a dense or sparse precision matrix,
or `pedigree` for a table with ID and parent columns. The pedigree IDs
supply the response labels. [`fit_gaussian_column_coef`](@ref) fits
IID coefficients.
"""
function animal_coef(formula::Expr; pedigree=nothing, A=nothing, Ainv=nothing, rho::Union{Real,Nothing}=1)
    rho === nothing && throw(ArgumentError(
        "Estimated rho = nothing is not yet available for animal_coef. Use one fixed numeric value in [0, 1]; the default is rho = 1."))
    nsrc = (pedigree !== nothing) + (A !== nothing) + (Ainv !== nothing)
    nsrc == 1 || throw(ArgumentError(
        "animal_coef requires exactly one non-NULL animal source. Supply one of pedigree, A, or Ainv."))
    mode, rho_v = _column_coef_check_rho(rho, :animal_coef)
    return _column_coef_term(:animal_coef, :animal, formula; rho=rho_v, rho_mode=mode,
                             payload=(; pedigree, A, Ainv))
end

"""
    kernel_coef(formula::Expr, K::AbstractMatrix; name="kernel", rho=nothing) -> ColumnCoefTerm

EXPERIMENTAL: dense-kernel response-column coefficients. `K` is the labelled kernel
(stored, not copied into a covariance factor here). `name` is one non-empty
string. `rho = nothing` estimates the source strength; a number in `[0, 1]`
fixes it.

Parsing only. [`fit_gaussian_column_coef`](@ref) does not fit this source.
"""
function kernel_coef(formula::Expr, K::AbstractMatrix; name::AbstractString="kernel", rho=nothing)
    size(K, 1) == size(K, 2) || throw(ArgumentError(
        "kernel_coef K must be square; got $(size(K))."))
    isempty(strip(String(name))) && throw(ArgumentError(
        "name in kernel_coef must be one non-empty string."))
    mode, rho_v = _column_coef_check_rho(rho, :kernel_coef)
    return _column_coef_term(:kernel_coef, :kernel, formula; rho=rho_v, rho_mode=mode,
                             payload=(; K=Matrix{Float64}(K), name=String(name)))
end

"""
    spatial_coef(formula::Expr, mesh; rho=1) -> ColumnCoefTerm

EXPERIMENTAL: spatial response-column coefficients on a labelled mesh. This slice accepts
only `rho = 1`.

Use `spatial_coef(1 + x | response, mesh = column_mesh)` in a quoted
Gaussian [`gllvm`](@ref) formula. Pass the mesh in `kernel_env` and
build it with [`make_mesh`](@ref), with `id_col` naming the response
label column. The fit estimates the spatial range, and
[`extract_Sigma`](@ref) reports the range and projected correlation.
[`fit_gaussian_column_coef`](@ref) fits IID coefficients.
"""
function spatial_coef(formula::Expr, mesh; rho::Union{Real,Nothing}=1)
    mesh === nothing && throw(ArgumentError(
        "spatial_coef requires one non-NULL labelled mesh."))
    rho === nothing && throw(ArgumentError(
        "Estimated rho = nothing is not yet available for spatial_coef. The first public spatial route accepts only rho = 1."))
    mode, rho_v = _column_coef_check_rho(rho, :spatial_coef)
    rho_v == 1 || throw(ArgumentError(
        "spatial_coef currently accepts only rho = 1."))
    return _column_coef_term(:spatial_coef, :spatial, formula; rho=rho_v, rho_mode=mode,
                             payload=(; mesh))
end

const _RESPONSE_COLUMN_SLOPES = (:slope, :phylo_slope, :animal_slope, :kernel_slope, :spatial_slope)

function _column_slope_formula(formula::Expr, helper::Symbol)
    correlated, lhs, group = _column_coef_split_bar(formula, helper)
    predictors = _flatten_plus(lhs)
    all(t -> t isa Symbol, predictors) ||
        throw(ArgumentError("$helper accepts bare numeric predictors without an intercept"))
    Symbol(group) in predictors &&
        throw(ArgumentError("the response column cannot be a slope predictor"))
    zero_intercept = Expr(:call, :+, 0, predictors...)
    return correlated ? Expr(:call, :|, zero_intercept, Symbol(group)) :
           Expr(:||, zero_intercept, Symbol(group))
end

function _column_slope_marker(helper, term::ColumnCoefTerm)
    return ColumnCoefTerm(helper, term.source, term.correlated, term.intercept,
                          term.predictors, term.basis, term.group, term.rho_mode,
                          term.rho, term.payload)
end

"""
    slope(formula::Expr) -> ColumnCoefTerm

Independent response-column slopes for long Gaussian data. Use
`slope(x + z | response)` inside a quoted [`gllvm`](@ref) formula.
The predictors have a full covariance with `|` or a diagonal
covariance with `||`. Put intercepts in the fixed part of the formula.
"""
function slope(formula::Expr)
    return _column_slope_marker(:slope, column_coef(_column_slope_formula(formula, :slope)))
end

"""
    phylo_slope(formula::Expr; tree=nothing, vcv=nothing, A=nothing, Ainv=nothing) -> ColumnCoefTerm

Related response-column slopes for long Gaussian data. Use
`phylo_slope(x | response, vcv = K)` inside a quoted [`gllvm`](@ref)
formula, with the source in `kernel_env`. Supply one tree,
phylogenetic covariance or sparse precision, animal covariance `A`,
or animal precision `Ainv`. Use `kernel_labels` for matrix order.
"""
function phylo_slope(formula::Expr; tree = nothing, vcv = nothing, A = nothing, Ainv = nothing)
    count(x -> x !== nothing, (tree, vcv, A, Ainv)) == 1 ||
        throw(ArgumentError("phylo_slope requires exactly one of tree, vcv, A or Ainv"))
    basis = _column_slope_formula(formula, :phylo_slope)
    term = A === nothing && Ainv === nothing ? phylo_coef(basis; tree, vcv, rho = 1) :
           animal_coef(basis; A, Ainv)
    return _column_slope_marker(:phylo_slope, term)
end

"""
    animal_slope(formula::Expr; pedigree=nothing, A=nothing, Ainv=nothing) -> ColumnCoefTerm

Animal response-column slopes for long Gaussian data. A quoted
[`gllvm`](@ref) formula accepts one pedigree, dense covariance
`A` or precision `Ainv` supplied through `kernel_env`. Use
`kernel_labels` for matrix order. The pedigree provides its own labels.
"""
function animal_slope(formula::Expr; pedigree = nothing, A = nothing, Ainv = nothing)
    basis = _column_slope_formula(formula, :animal_slope)
    return _column_slope_marker(:animal_slope, animal_coef(basis; pedigree, A, Ainv))
end

"""
    spatial_slope(formula::Expr; mesh) -> ColumnCoefTerm

Spatial response-column slopes for long Gaussian data. Use
`spatial_slope(x | response, mesh = column_mesh)` inside a quoted
[`gllvm`](@ref) formula. The mesh from [`make_mesh`](@ref) must
label its rows by response. The fit estimates the spatial range.
"""
function spatial_slope(formula::Expr; mesh)
    basis = _column_slope_formula(formula, :spatial_slope)
    return _column_slope_marker(:spatial_slope, spatial_coef(basis, mesh))
end

# ---------------------------------------------------------------------------
# Gaussian IID marginal likelihood.
# y_t = X β + Z b_t + ε_t,  b_t ~ N(0, Σ) iid across response columns,
# ε_t ~ N(0, σ² I). Σ = L L'.
# logdet(σ² I + Z Σ Z') = (n - q) log σ² + logdet(σ² I_q + L' Z' Z L)
# after the substitution W = Z L, which stays finite as L → 0.
# ---------------------------------------------------------------------------

function _column_coef_marginal_loglik(Y::AbstractMatrix, Xf::AbstractMatrix, Z::AbstractMatrix,
                                      β::AbstractVector, L::AbstractMatrix, σ2::Real)
    p, n = size(Y)
    q = size(Z, 2)
    T = promote_type(eltype(Y), eltype(Xf), eltype(Z), eltype(β), eltype(L), typeof(σ2))
    σ2t = convert(T, σ2)
    μ = Xf * β
    W = Z * L
    M = W' * W
    @inbounds for j in 1:q
        M[j, j] += σ2t
    end
    cM = cholesky(Symmetric(M); check=false)
    issuccess(cM) || return convert(T, -Inf)
    logdetV = (n - q) * log(σ2t) + logdet(cM)
    twopi = convert(T, 2π)
    ll = -convert(T, 0.5) * p * (n * log(twopi) + logdetV)
    invσ2 = inv(σ2t)
    for t in 1:p
        r = Y[t, :] .- μ
        Wr = W' * r
        alpha = cM \ Wr
        quad = dot(r, r) * invσ2 - dot(Wr, alpha) * invσ2
        ll -= convert(T, 0.5) * quad
    end
    return ll
end

function _column_coef_factor(theta_chol::AbstractVector, q::Integer, correlated::Bool)
    if correlated
        _, L = _unpack_chol_cov(theta_chol, q)
        return L
    end
    T = eltype(theta_chol)
    L = zeros(T, q, q)
    @inbounds for j in 1:q
        L[j, j] = exp(theta_chol[j])
    end
    return L
end

function _column_coef_fixed_overlap(Xf::AbstractMatrix, Z::AbstractMatrix, p::Integer, basis::Vector{String})
    n = size(Xf, 1)
    Xlong = repeat(Xf, p, 1)
    rX = rank(Xlong; rtol=1e-8)
    for j in 1:size(Z, 2)
        B = zeros(eltype(Z), p * n, p)
        z = Z[:, j]
        for t in 1:p
            rows = ((t - 1) * n + 1):(t * n)
            B[rows, t] = z
        end
        if rank([Xlong B]; rtol=1e-8) == rX
            throw(ArgumentError(
                "Fixed effects already span the response-column coefficient space " *
                "(basis column `$(basis[j])`). Keep a coarser fixed mean, or remove the duplicate random coefficient."))
        end
    end
    return nothing
end

function _column_coef_table(names::Vector{String}, beta::Vector{Float64}, se::Vector{Float64})
    status = map(se) do s
        isfinite(s) ? "estimated" : "unavailable"
    end
    return ColumnCoefTable(names, beta, se, status)
end

"""
    fit_gaussian_column_coef(Y, predictors, term::ColumnCoefTerm;
        predictor_names=nothing, column_labels=nothing,
        fixed=nothing, fixed_names=nothing, family=Normal(),
        g_tol=1e-8, iterations=400) -> GaussianColumnCoefFit

EXPERIMENTAL: fit a Gaussian model with IID response-column coefficients.

`Y` is traits × sites. `predictors` is a length-`n` vector or an `n × r`
matrix of the row predictors named in `term` (`:(0 + x | trait)` needs the
column `x`). A random intercept in the basis does not need a predictor
column. `fixed` is the shared fixed-effect design (`n × k`); the default is
a column of ones named `"(Intercept)"`.

The marginal model is `y_t = X β + Z b_t + ε`, with `b_t ~ N(0, Σ)`
independent across traits and `Σ` full (`|`) or diagonal (`||`). `Σ` is the
matrix [`extract_Sigma`](@ref) returns at `level = :column_coef`.

`term` must be an IID [`column_coef`](@ref) marker. `phylo_coef`,
`animal_coef`, `kernel_coef`, and `spatial_coef` parse, then this fitter
refuses them: those sources are not the estimand of `fit_phylo_dep_gllvm`,
`fit_animal_dep_gllvm`, `fit_kernel_dep_gllvm`, `fit_spatial_dep_gllvm`, or
`fit_phylo_latent_gllvm`.

```julia
term = column_coef(:(0 + x | trait))
fit = fit_gaussian_column_coef(Y, x, term; column_labels=["sp1", "sp2"])
column_coef(fit)
extract_Sigma(fit; level=:column_coef)
```
"""
function fit_gaussian_column_coef(Y::AbstractMatrix, predictors::AbstractVecOrMat,
                                  term::ColumnCoefTerm;
                                  predictor_names::Union{Nothing,AbstractVector}=nothing,
                                  column_labels::Union{Nothing,AbstractVector}=nothing,
                                  fixed::Union{Nothing,AbstractMatrix}=nothing,
                                  fixed_names::Union{Nothing,AbstractVector}=nothing,
                                  family=Normal(),
                                  g_tol::Real=1e-8,
                                  iterations::Integer=400)
    family isa Normal || throw(ArgumentError(
        "Response-column coefficients are currently available for Gaussian responses only; got $(nameof(typeof(family)))."))
    if term.helper !== :column_coef || term.source !== :iid
        throw(ArgumentError(
            "$(term.helper) is parsed but fit_gaussian_column_coef fits only IID column_coef. " *
            "phylo_coef, animal_coef, kernel_coef, and spatial_coef do not share an estimand with " *
            "fit_phylo_dep_gllvm, fit_animal_dep_gllvm, fit_kernel_dep_gllvm, fit_spatial_dep_gllvm, " *
            "or fit_phylo_latent_gllvm, so this slice does not route them there."))
    end
    _refuse_na_response("fit_gaussian_column_coef", Y; nan=true)
    Yf = Matrix{Float64}(Y)
    p, n = size(Yf)
    all(isfinite, Yf) || throw(ArgumentError("fit_gaussian_column_coef does not accept non-finite entries in Y."))
    P = predictors isa AbstractVector ? reshape(collect(Float64, predictors), :, 1) :
        Matrix{Float64}(predictors)
    size(P, 1) == n || throw(DimensionMismatch(
        "predictors must have n = $n rows; got $(size(P, 1))."))
    all(isfinite, P) || throw(ArgumentError("fit_gaussian_column_coef does not accept non-finite predictors."))
    names_p = if predictor_names === nothing
        size(P, 2) == length(term.predictors) ? copy(term.predictors) :
            throw(ArgumentError("Pass predictor_names for the columns of predictors."))
    else
        String[string(s) for s in predictor_names]
    end
    length(names_p) == size(P, 2) || throw(DimensionMismatch(
        "predictor_names has length $(length(names_p)); predictors has $(size(P, 2)) columns."))
    length(unique(names_p)) == length(names_p) || throw(ArgumentError(
        "predictor_names must be unique."))
    Xf = if fixed === nothing
        ones(n, 1)
    else
        Matrix{Float64}(fixed)
    end
    size(Xf, 1) == n || throw(DimensionMismatch(
        "fixed must have n = $n rows; got $(size(Xf, 1))."))
    all(isfinite, Xf) || throw(ArgumentError("fit_gaussian_column_coef does not accept non-finite fixed effects."))
    fnames = if fixed_names === nothing
        size(Xf, 2) == 1 && fixed === nothing ? ["(Intercept)"] :
            ["fixed$j" for j in 1:size(Xf, 2)]
    else
        String[string(s) for s in fixed_names]
    end
    length(fnames) == size(Xf, 2) || throw(DimensionMismatch(
        "fixed_names has length $(length(fnames)); fixed has $(size(Xf, 2)) columns."))
    labels = column_labels === nothing ? ["sp$t" for t in 1:p] : String[string(s) for s in column_labels]
    length(labels) == p || throw(DimensionMismatch(
        "column_labels has length $(length(labels)); Y has p = $p traits."))
    length(unique(labels)) == p || throw(ArgumentError("column_labels must be unique."))

    q = length(term.basis)
    Z = Matrix{Float64}(undef, n, q)
    name_to_col = Dict(names_p[j] => j for j in eachindex(names_p))
    for (j, bname) in enumerate(term.basis)
        if bname == "(Intercept)"
            Z[:, j] .= 1
        else
            haskey(name_to_col, bname) || throw(ArgumentError(
                "Coefficient predictor `$bname` is not a column of predictors."))
            Z[:, j] = P[:, name_to_col[bname]]
        end
    end
    _column_coef_fixed_overlap(Xf, Z, p, term.basis)

    k = size(Xf, 2)
    qchol = term.correlated ? _chol_cov_npar(q) : q
    ybar = vec(mean(Yf; dims=1))
    β0 = k == 0 ? Float64[] : (rank(Xf; rtol=1e-10) == k ? Xf \ ybar :
        throw(ArgumentError("fixed design is rank deficient ($(rank(Xf)) < $k).")))
    resid = k == 0 ? Yf : Yf .- reshape(Xf * β0, 1, n)
    σ0 = max(std(resid), 1e-2)

    function nll(θ)
        β = θ[1:k]
        σ2 = exp(2 * θ[k + 1])
        L = _column_coef_factor(θ[(k + 2):(k + 1 + qchol)], q, term.correlated)
        return -_column_coef_marginal_loglik(Yf, Xf, Z, β, L, σ2)
    end

    best_θ = nothing
    best_val = Inf
    best_iter = 0
    best_conv = false
    for sd0 in (0.25 * σ0, 0.5 * σ0, σ0)
        θ0 = Vector{Float64}(undef, k + 1 + qchol)
        θ0[1:k] = β0
        θ0[k + 1] = log(σ0)
        chol = θ0[(k + 2):end]
        fill!(chol, 0)
        if term.correlated
            idx = 1
            for j in 1:q
                chol[idx] = log(sd0)
                idx += 1 + (q - j)
            end
        else
            chol .= log(sd0)
        end
        res = optimize(nll, θ0, LBFGS(),
                       Optim.Options(; g_tol=Float64(g_tol), iterations=Int(iterations));
                       autodiff=:forward)
        val = Optim.minimum(res)
        if isfinite(val) && val < best_val
            best_val = val
            best_θ = Optim.minimizer(res)
            best_iter = Optim.iterations(res)
            best_conv = Optim.converged(res)
        end
    end
    best_θ === nothing && throw(ArgumentError(
        "fit_gaussian_column_coef did not find a finite optimum."))
    grad = ForwardDiff.gradient(nll, best_θ)
    gnorm = maximum(abs, grad)
    converged = best_conv && isfinite(gnorm) && gnorm <= g_tol

    βhat = collect(Float64, best_θ[1:k])
    σhat = exp(best_θ[k + 1])
    Lhat = _column_coef_factor(best_θ[(k + 2):end], q, term.correlated)
    Σ = Matrix{Float64}(Lhat * Lhat')
    ll = -nll(best_θ)

    se = fill(NaN, k)
    if k > 0
        H = ForwardDiff.hessian(nll, best_θ)
        F = cholesky(Symmetric(H); check=false)
        if issuccess(F)
            covβ = (F \ I(length(best_θ)))[1:k, 1:k]
            for j in 1:k
                se[j] = covβ[j, j] > 0 ? sqrt(covβ[j, j]) : NaN
            end
        end
    end
    table = _column_coef_table(fnames, βhat, se)
    return GaussianColumnCoefFit(βhat, fnames, σhat, Σ, copy(term.basis), labels, n,
                                 term.group, term.correlated, ll, converged, best_iter,
                                 gnorm, table)
end

function fit_gaussian_column_coef(Y::AbstractMatrix, term::ColumnCoefTerm; kwargs...)
    n = size(Y, 2)
    return fit_gaussian_column_coef(Y, zeros(n, 0), term; predictor_names=String[], kwargs...)
end

"""
    extract_Sigma(fit::GaussianColumnCoefFit; level=:column_coef) -> NamedTuple

Coefficient-basis covariance of an IID [`column_coef`](@ref) fit. `level`
must be `:column_coef`. Returns `Sigma`, `R`, `level`, `part` (`:dep` for
`|`, `:indep` for `||`), `basis`, `source` (`type = "iid"`), `rho = nothing`,
`rho_status = "not_applicable"`, and `K_rho = nothing`.
"""
function extract_Sigma(fit::GaussianColumnCoefFit; level::Symbol=:column_coef, part::Symbol=:total)
    level === :column_coef || throw(ArgumentError(
        "GaussianColumnCoefFit has no `$level` tier. Use level = :column_coef."))
    part === :total || part === (fit.correlated ? :dep : :indep) || throw(ArgumentError(
        "part must be :total or the fitted bar ($(fit.correlated ? ":dep" : ":indep"))."))
    Σ = copy(fit.Sigma)
    return (
        Sigma = Σ,
        R = _cov2cor(Σ),
        level = :column_coef,
        part = fit.correlated ? :dep : :indep,
        basis = copy(fit.basis),
        source = (type = "iid", grouping = fit.group, labels = copy(fit.column_labels)),
        rho = nothing,
        rho_status = "not_applicable",
        K_rho = nothing,
        note = "Response-column coefficient covariance; the IID source supplies the other Kronecker factor.",
    )
end

StatsAPI.coef(fit::GaussianColumnCoefFit) = copy(fit.beta)
StatsAPI.loglikelihood(fit::GaussianColumnCoefFit) = fit.loglik
StatsAPI.nobs(fit::GaussianColumnCoefFit) = fit.n * length(fit.column_labels)
function StatsAPI.dof(fit::GaussianColumnCoefFit)
    q = size(fit.Sigma, 1)
    nchol = fit.correlated ? q * (q + 1) ÷ 2 : q
    return length(fit.beta) + 1 + nchol
end
