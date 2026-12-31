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

Parsing only. [`fit_gaussian_column_coef`](@ref) does not fit this source:
the existing phylogenetic fitters are a different estimand.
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

Parsing only. [`fit_gaussian_column_coef`](@ref) does not fit this source.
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

Parsing only. [`fit_gaussian_column_coef`](@ref) does not fit this source,
and [`fit_spatial_dep_gllvm`](@ref) is not the coefficient model.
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

# L-BFGS from one start. The default HagerZhang search can try a NaN step near the optimum, and then
# stops with an assertion. Repeat that start with BackTracking. The fit uses this only when the
# default search gave a result from no start, and only if it ends at a stationary point.
function _column_coef_optimize(nll, θ0, opts)
    try
        return optimize(nll, θ0, LBFGS(), opts; autodiff=:forward)
    catch err
        err isa AssertionError || rethrow()
        return optimize(nll, θ0, LBFGS(linesearch=Optim.LineSearches.BackTracking(order=3)), opts;
                        autodiff=:forward)
    end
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
    # Fit on basis columns of unit root mean square. The covariance starts below
    # (0.25, 0.5 and 1 times the residual SD) are coefficient SDs, so their size
    # relative to the data depends on the units of each predictor: with x in units
    # of 1e-6 (or 1e5) every start sat on a flat part of the likelihood and the fit
    # came back `converged` with Σ ≈ 0, 42.6 log-likelihood units short on the test
    # design. Z b = (Z D⁻¹)(D b), so the model is unchanged and Σ is mapped back
    # after the fit. An intercept column has scale exactly 1.
    zscale = ones(Float64, q)
    for j in 1:q
        rms = sqrt(sum(abs2, view(Z, :, j)) / n)
        (isfinite(rms) && rms > 0) && (zscale[j] = rms)
    end
    Z = Z ./ reshape(zscale, 1, q)
    _column_coef_fixed_overlap(Xf, Z, p, term.basis)
    # With an intercept in the basis and a full Σ, centring a predictor only moves the origin:
    # b₀ + b₁ x = (b₀ + m b₁) + b₁ (x - m). Uncentred, a predictor with a mean far from zero
    # makes b₀ and b₁ almost perfectly correlated, and the search stopped up to 84
    # log-likelihood units short with `converged = true`. A diagonal Σ, or a basis without an
    # intercept, does depend on the origin, so those columns are left alone. `back` maps the
    # coefficients of the columns fitted here to those of the predictors as given.
    back = Matrix(Diagonal(1 ./ zscale))
    one_col = findfirst(==("(Intercept)"), term.basis)
    if term.correlated && one_col !== nothing
        for j in 1:q
            j == one_col && continue
            m = mean(view(Z, :, j))
            centred = Z[:, j] .- m
            r = sqrt(mean(abs2, centred))
            r > 1e-8 || continue                            # a constant predictor
            Z[:, j] = centred ./ r
            back[j, j] /= r
            back[one_col, j] = -m / r
        end
    end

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
    opts = Optim.Options(; g_tol=Float64(g_tol), iterations=Int(iterations))
    dropped = Vector{Float64}[]
    for sd0 in (0.25 * σ0, 0.5 * σ0, σ0)
        θ0 = Vector{Float64}(undef, k + 1 + qchol)
        θ0[1:k] = β0
        θ0[k + 1] = log(σ0)
        chol = @view θ0[(k + 2):end]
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
        res = try
            optimize(nll, θ0, LBFGS(), opts; autodiff=:forward)
        catch err
            # With almost no residual variation the likelihood is not finite at some trial
            # points, and the line search asserts there. Drop this start and keep the others.
            # It is not repeated here: on such tables BackTracking could end at a rounding
            # artefact with a higher reported likelihood and replace a correct fit.
            err isa AssertionError || rethrow()
            push!(dropped, θ0)
            continue
        end
        val = Optim.minimum(res)
        if isfinite(val) && val < best_val
            best_val = val
            best_θ = Optim.minimizer(res)
            best_iter = Optim.iterations(res)
            best_conv = Optim.converged(res)
        end
    end
    # No start gave a result: repeat the dropped starts with BackTracking. There is no fit for
    # these to replace. A repeat is used only if it ends at a stationary point: on tables with
    # almost no residual variation it can stop far from one, at a rounding artefact.
    if best_θ === nothing
        for θ0 in dropped
            res = _column_coef_optimize(nll, θ0, opts)
            val = Optim.minimum(res)
            if isfinite(val) && val < best_val && Optim.converged(res) &&
               maximum(abs, ForwardDiff.gradient(nll, Optim.minimizer(res))) <= g_tol
                best_val = val
                best_θ = Optim.minimizer(res)
                best_iter = Optim.iterations(res)
                best_conv = true
            end
        end
    end
    best_θ === nothing && throw(ArgumentError(
        "fit_gaussian_column_coef did not find a finite optimum: the search failed from every " *
        "starting value. Check for traits with almost no variation left around their " *
        "regression on the predictors, and for a response or predictor on an extreme scale."))
    grad = ForwardDiff.gradient(nll, best_θ)
    gnorm = maximum(abs, grad)
    converged = best_conv && isfinite(gnorm) && gnorm <= g_tol

    βhat = collect(Float64, best_θ[1:k])
    σhat = exp(best_θ[k + 1])
    Lhat = _column_coef_factor(best_θ[(k + 2):end], q, term.correlated)
    factor = back * Lhat                                    # back to the predictors as given
    Σ = Matrix{Float64}(factor * factor')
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
