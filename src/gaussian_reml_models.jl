# REML for the Gaussian fitters with several variance components (issue #2172): one builder per
# model, one fit, one result type. The search is `_reml_ai` (gaussian_reml_engine.jl).
#
# Rows of the engine are the observed cells of Y (trait t, column i); a missing cell is left
# out. In the engine's terms:
#
#   model           between / site-level term(s)     within term     residual
#   :shared         Λ by site                                        one σ
#   :pervar         Λ by site                                        one σ per trait
#   :latent_unique  Λ_B and diag(ψ²_B) by unit                       one σ
#   :dep            unstructured Σ_B by unit                         one σ
#   :indep          diag(ψ²_B) by unit                               one σ
#   :twolevel       Λ_B and diag(ψ²_B) by unit       Λ_W by column   one σ per trait

# REML results that hold means, variances and a status; the readers below serve them all.
abstract type _GaussianREMLVarianceFit end

"""
    GaussianREMLModelFit

EXPERIMENTAL. REML fit of a Gaussian model with several variance components, from
`reml = true` in [`fit_gaussian_pervar_gllvm`](@ref), [`fit_latent_unique_unit_gaussian`](@ref),
[`fit_dep_gllvm`](@ref)`(Y, unit)`, [`fit_indep_gllvm`](@ref)`(Y, unit)` or
[`fit_twolevel_gaussian`](@ref). `model` is `:pervar`, `:latent_unique`, `:dep`, `:indep` or
`:twolevel`.

It is a type of its own, so that functions which recompute the maximum likelihood (profile and
bootstrap intervals, likelihood-ratio tests) stop with an error and do not mix the two.

Covariances, all `p × p`:

- `Σ_B = Λ_B Λ_Bᵀ + diag(ψ²_B)`: between units, or between sites for `:pervar`, where `ψ²_B`
  is the total diagonal variance (a `fixed_residual_sd` included). `Λ_B` has no columns for
  `:dep` and `:indep`; `ψ²_B` is empty for `:dep`.
- `Σ_W = Λ_W Λ_Wᵀ + diag(ψ²_W)`: between observations of a unit; zero for `:pervar`. For the
  models with one residual SD, `ψ²_W` holds its square for every trait.
- `se_Σ_B` and `se_Σ_W`: standard errors of their entries, from the observed information of the
  restricted likelihood. `NaN` where an entry is zero.

Means: `β`, `coefnames` and `vcov_β` (generalised least squares at the estimated variances; it
does not allow for their uncertainty). [`coef`](@ref), [`vcov`](@ref), [`stderror`](@ref) and
[`confint`](@ref) read these.

`reml_loglik` is the maximised restricted log-likelihood, constants included. It can be compared
only between fits with the same mean model and the same observed cells, and so can
[`aic`](@ref) and [`bic`](@ref), which warn.

`status` is `:interior`, `:boundary` (a maximum with the variances named in `boundary` at zero),
`:no_maximum` or `:failed`. `converged` is `true` only for `:interior`, as in the maximum
likelihood fitters. At a `:boundary` the estimates are usable, and the standard errors hold the
named variances at zero.

The likelihood can have several maxima. The models with loadings and a variance per trait
(`:pervar`, `:latent_unique`, `:twolevel`) are fitted from six starts, some only for a few steps, and
the best answer is kept. In 720 small simulated data sets about 1 in 100 fits still ended at a
poorer maximum.

`algorithm` is the search that gave the result (`:ai_reml` or `:lbfgs`), and `fallback_used` says
that L-BFGS had to finish an AI-REML search. `iterations` counts the steps
from every start. The argument `iterations` of the fitters limits each start, and an AI-REML
start stops after 100 steps at most.
"""
struct GaussianREMLModelFit <: _GaussianREMLVarianceFit
    model::Symbol
    β::Vector{Float64}
    coefnames::Vector{String}
    vcov_β::Matrix{Float64}
    Λ_B::Matrix{Float64}
    ψ²_B::Vector{Float64}
    Σ_B::Matrix{Float64}
    se_Σ_B::Matrix{Float64}
    Λ_W::Matrix{Float64}
    ψ²_W::Vector{Float64}
    Σ_W::Matrix{Float64}
    se_Σ_W::Matrix{Float64}
    reml_loglik::Float64
    status::Symbol
    converged::Bool
    boundary::Vector{String}
    algorithm::Symbol
    fallback_used::Bool
    iterations::Int
    npar::Int
    nobs::Int
    n_units::Int
end

# ---------------------------------------------------------------------------
# Checks shared by the fitters
# ---------------------------------------------------------------------------

# With `reml = false`, `algorithm` has no meaning; with `reml = true`, the controls of the
# maximum likelihood search have none. `ml` holds `name = (given, default)`.
function _reml_controls(caller::AbstractString, reml, algorithm, ml::NamedTuple = (;))
    reml isa Bool || throw(ArgumentError("$caller: reml must be true or false; got $(repr(reml))."))
    if !reml
        algorithm === nothing || throw(ArgumentError(
            "$caller: algorithm chooses the REML search; it needs reml = true."))
        return :none
    end
    for (name, (given, default)) in pairs(ml)
        isequal(given, default) || throw(ArgumentError(
            "$caller: $name is not used with reml = true; leave it out."))
    end
    algorithm === nothing && return :ai_reml
    algorithm in (:ai_reml, :lbfgs) || throw(ArgumentError(
        "$caller: algorithm must be :ai_reml or :lbfgs; got $(repr(algorithm))"))
    return algorithm
end

# For functions that pass their keywords on to a Gaussian fitter but then need its maximum
# likelihood fit. `shared_effect` marks relatedness between the rows of Y with one effect per row
# shared by all sites; it says which mean the fit has: `:none`, `:per_row` or `:common` (`:no`
# when the effect is not of that kind).
function _refuse_reml_route(caller::AbstractString, kwargs; shared_effect::Symbol = :no,
        family = Normal())
    get(kwargs, :reml, false) === false && return nothing
    # `fit_gllvm` and `gllvm` with Σ_phy give that effect one intercept for all cells.
    shared_effect === :no && caller in ("fit_gllvm", "gllvm") && family isa Normal &&
        get(kwargs, :Σ_phy, nothing) !== nothing && (shared_effect = :common)
    shared_effect === :no && throw(ArgumentError(
        "$caller: reml = true is not available here. Call a Gaussian fitter that has it, for " *
        "example fit_gaussian_gllvm(Y; K, X, reml = true)."))
    # REML removes what the means can explain. With an intercept per row that is the whole effect.
    why = shared_effect === :per_row ?
        "This fit has an intercept per row, which explains that effect completely and leaves " *
        "nothing to estimate its variance from." :
        shared_effect === :none ?
        "This fit has no mean by default, and then REML is maximum likelihood. With an " *
        "intercept per row in X, nothing is left to estimate the variance of that effect from; " *
        "for other X, REML is not offered." :
        "By default this fit has one intercept for all cells, where REML is possible but is not " *
        "offered; with an intercept per row, nothing is left to estimate the variance of that " *
        "effect from."
    throw(ArgumentError(
        "$caller: reml = true is not available here. The relatedness is between the rows of Y, " *
        "with one effect per row shared by all sites. $why For relatedness between the columns " *
        "of Y use fit_kernel_latent_gllvm, fit_kernel_dep_gllvm or fit_kernel_indep_gllvm."))
end

# (Y as Float64 with zeros in unobserved cells, observed cells as a Bool matrix).
function _reml_response(caller::AbstractString, Y::AbstractMatrix, mask = nothing;
        every_trait::Bool = true)
    msk = every_trait ? _derive_obs_mask(mask, Y; caller = caller) : observed_mask(Y)
    _check_response_support(:finite, Y, msk; caller = caller)
    seen = msk === nothing ? trues(size(Y)) : BitMatrix(msk)
    every_trait && _check_every_trait_observed(seen, Y)
    Yf = zeros(size(Y))
    for c in eachindex(IndexCartesian(), Y)
        seen[c] && (Yf[c] = Float64(Y[c]))
    end
    return Yf, seen
end

function _reml_units(caller::AbstractString, unit::AbstractVector, n::Integer, seen)
    length(unit) == n || throw(ArgumentError(
        "$caller: the grouping has $(length(unit)) labels but Y has $n columns."))
    codes, levels = _code_grouping(unit)
    counts = zeros(Int, length(levels))
    for i in 1:n
        any(view(seen, :, i)) && (counts[codes[i]] += 1)
    end
    n_units = count(>(0), counts)                           # units with any observed cell
    n_units >= 2 || throw(ArgumentError("$caller: need at least 2 units."))
    maximum(counts) >= 2 || throw(ArgumentError(
        "$caller: every unit is observed once, so the covariance between units and the " *
        "covariance within units cannot be separated."))
    return codes, n_units
end

# ---------------------------------------------------------------------------
# From a model to the engine
# ---------------------------------------------------------------------------

# Mean design with one row per cell of Y in column order: an intercept per trait, then for each
# covariate a slope per trait. Covariates are centred; `A` maps the coefficients back.
function _reml_trait_design(p::Int, n::Int, X::Union{Nothing, Matrix{Float64}})
    q = X === nothing ? 0 : size(X, 2)
    D = zeros(p * n, p * (1 + q))
    A = Matrix(1.0I, p * (1 + q), p * (1 + q))
    names = ["intercept[$t]" for t in 1:p]
    for t in 1:p
        D[t:p:end, t] .= 1
    end
    for k in 1:q
        centre = sum(view(X, :, k)) / n
        for t in 1:p
            D[t:p:end, p * k + t] .= view(X, :, k) .- centre
            A[t, p * k + t] = -centre
            push!(names, "beta[$t,$k]")
        end
    end
    return D, A, names
end

# Models that split a covariance into loadings and a variance per trait can have more than one
# maximum, so they get this many more starts. On 720 small simulated data sets, one start missed
# the best known maximum 28 times, 5 more starts 8 times and 10 more starts 7 times.
const _REML_MODEL_SPREAD = 5

# One engine fit. `design` is (D, A, names) as above; `K_B = 0` leaves out Λ_B, `diag_B` adds
# diag(ψ²_B), `K_W = 0` leaves out Λ_W, `per_trait` gives each trait its own residual SD.
function _reml_components(caller::AbstractString, Y::Matrix{Float64}, seen::BitMatrix, design;
        level::Vector{Int}, K_B::Int, diag_B::Bool, K_W::Int = 0, per_trait::Bool,
        known::Float64 = 0.0, algorithm::Symbol, iterations::Integer)
    p, n = size(Y)
    iterations >= 1 || throw(ArgumentError("$caller: iterations must be at least 1."))
    cells = findall(vec(seen))
    trait = [(c - 1) % p + 1 for c in cells]
    column = [(c - 1) ÷ p + 1 for c in cells]
    D, A, names = design
    W = zeros(p, length(cells))
    for (j, t) in enumerate(trait)
        W[t, j] = 1
    end
    terms = _REMLTerm[]
    K_B > 0 && push!(terms, _REMLTerm("between units: loadings", level[column], W; K = K_B))
    diag_B && push!(terms, _REMLTerm("between units: per trait", level[column], W; shape = :diag))
    K_W > 0 && push!(terms, _REMLTerm("within units: loadings", column, W; K = K_W))
    M = _REMLModel(vec(Y)[cells], D[cells, :], terms;
        resid = per_trait ? trait : ones(Int, length(cells)), known = fill(known, length(cells)))
    _reml_check(M)
    several = K_B > 0 && (diag_B || per_trait)
    a = _reml_ai(M; algorithm, iterations, max_steps = min(iterations, 100),
        spread = several ? _REML_MODEL_SPREAD : 0)
    st = _reml_state(a.theta, M)
    β = st === nothing ? fill(NaN, size(D, 2)) : A * st.β
    r = _reml_ranges(terms)
    parts = map(enumerate(terms)) do (k, t)
        t.shape === :diag && return a.theta[r[k]] .^ 2
        L = unpack_lambda(a.theta[r[k]], p, t.K)
        return L .* [L[c, c] < 0 ? -1.0 : 1.0 for c in 1:t.K]'       # a positive diagonal
    end
    next = Iterators.Stateful(parts)
    Λ_B = K_B > 0 ? popfirst!(next) : zeros(p, 0)
    ψ²_B = diag_B ? popfirst!(next) : Float64[]
    Λ_W = K_W > 0 ? popfirst!(next) : zeros(p, 0)
    σ² = exp.(2 .* a.theta[(end - M.nresid + 1):end])
    return (; M, a, β, names, A, Λ_B, ψ²_B, Λ_W,
        φ² = (per_trait ? σ² : fill(σ²[1], p)) .+ known)
end

# How many columns of the loadings L are linearly dependent on the others.
function _reml_rank_lost(L::Matrix{Float64})
    S = svdvals(L)
    return count(<=(1e-9 * max(maximum(S), floatmin())), S)
end

# The warning for a fit that is not an interior maximum.
function _reml_report(caller::AbstractString, status::Symbol, boundary::Vector{String})
    if status === :boundary
        @warn "$caller: the REML estimate has a variance at zero: $(join(boundary, ", ")). The " *
            "fit is reported with status = :boundary and converged = false. Its estimates are " *
            "usable; the standard errors hold these variances at zero."
    elseif status !== :interior
        @warn "$caller: " * (status === :no_maximum ?
            "the restricted likelihood rises without limit, or up to a residual variance too " *
            "small to compute." : "the REML search did not find a maximum.") *
            " Do not use the estimates."
    end
    return nothing
end

# The variances at zero, by name.
function _reml_boundary(c, model::Symbol)
    c.a.status === :edge || return String[]
    v = c.a.inner.v
    out = String[]
    for (L, name) in ((c.Λ_B, model === :dep ? "Σ_B" : "Λ_B"), (c.Λ_W, "Λ_W"))
        size(L, 2) > 0 || continue
        lost = _reml_rank_lost(L)
        lost > 0 && push!(out, "$name (rank $(size(L, 2) - lost) of $(size(L, 2)))")
        (lost == 0 || model === :dep) && for t in findall(iszero, eachrow(L))
            push!(out, "$name[$t,$(model === :dep ? t : ":")]")
        end
    end
    append!(out, "ψ²_B[$t]" for t in findall(==(0), c.ψ²_B))
    o = length(v.pt.θ) - c.M.nresid
    for g in 1:c.M.nresid
        o + g in v.free && continue
        fixed = any(>(0), c.M.known) ? " (beyond fixed_residual_sd²)" : ""
        push!(out, c.M.nresid == 1 ? "σ_eps" : model === :pervar ? "ψ²_B[$g]$fixed" : "ψ²_W[$g]")
    end
    return out
end

function _reml_model_fit(caller::AbstractString, model::Symbol, c, n_units::Int)
    a, M = c.a, c.M
    p = length(c.φ²)
    pervar = model === :pervar
    D_B = isempty(c.ψ²_B) ? zeros(p) : c.ψ²_B
    Σ_B = c.Λ_B * c.Λ_B' + Diagonal(pervar ? c.φ² : D_B)
    Σ_W = pervar ? zeros(p, p) : c.Λ_W * c.Λ_W' + Diagonal(c.φ²)
    se_B, se_W, V = fill(NaN, p, p), fill(NaN, p, p), fill(NaN, length(c.β), length(c.β))
    status = a.status === :edge ? :boundary : a.status
    if a.converged
        groups = M.nresid == 1 ? ones(Int, p) : collect(1:p)
        within = [k for (k, t) in enumerate(M.terms) if startswith(t.name, "within")]
        between = setdiff(eachindex(M.terms), within)
        se_B = _reml_total_se(a, M, between, pervar ? groups : zeros(Int, p))
        pervar || (se_W = _reml_total_se(a, M, within, groups))
        V = c.A * _reml_se(a, M).cov_β * c.A'
    end
    boundary = _reml_boundary(c, model)
    _reml_report(caller, status, boundary)
    return GaussianREMLModelFit(model, c.β, c.names, Matrix(Symmetric((V .+ V') ./ 2)),
        c.Λ_B, pervar ? c.φ² : c.ψ²_B, Matrix(Symmetric(Σ_B)), se_B,
        c.Λ_W, pervar ? zeros(p) : c.φ², Matrix(Symmetric(Σ_W)), se_W,
        -a.value, status, status === :interior, boundary, a.algorithm, a.fallback_used,
        a.iterations, length(c.β) + _reml_npar(M), length(M.y), n_units)
end

# ---------------------------------------------------------------------------
# The fitters' `reml = true` branches
# ---------------------------------------------------------------------------

# A p×n×q design as one row per cell, checked.
function _reml_full_design(caller::AbstractString, X::AbstractArray{<:Real, 3}, p::Int, n::Int)
    size(X, 1) == p && size(X, 2) == n || throw(DimensionMismatch(
        "$caller: X must have shape (p = $p, n = $n, q)"))
    q = size(X, 3)
    q > 0 || throw(ArgumentError(
        "$caller: with no mean coefficients REML is the same as maximum likelihood; use reml = false."))
    return reshape(Array{Float64, 3}(X), p * n, q), Matrix(1.0I, q, q), ["beta[$k]" for k in 1:q]
end

_reml_full_design(caller::AbstractString, X, p::Int, n::Int) = throw(ArgumentError(
    "$caller: X must be a p × n × q array of numbers (here p = $p, n = $n); got $(summary(X))."))

# `fit_gaussian_gllvm(Y; K, X, reml = true)`: the model of `fit_gaussian_reml`, which fits it
# when every cell is observed.
function _fit_gaussian_gllvm_reml(Y::AbstractMatrix; K::Integer, X = nothing, mask = nothing,
        algorithm::Symbol, iterations::Integer = 500, g_tol::Real = 1e-6)
    caller = "fit_gaussian_gllvm"
    X === nothing && throw(ArgumentError(
        "$caller: reml = true needs a mean design X (p × n × q). Without one the mean is zero, " *
        "and REML is the same as maximum likelihood."))
    p, n = size(Y)
    1 <= K < p || throw(ArgumentError("$caller: reml = true needs 1 ≤ K < p; got K = $K, p = $p."))
    design = _reml_full_design(caller, X, p, n)
    Yf, seen = _reml_response(caller, Y, mask)
    all(seen) && return fit_gaussian_reml(Yf, X; K, algorithm, iterations, g_tol)
    g_tol == 1e-6 || throw(ArgumentError(
        "$caller: with missing cells, g_tol is not used with reml = true; leave it out."))
    c = _reml_components(caller, Yf, seen, design; level = collect(1:n), K_B = Int(K),
        diag_B = false, per_trait = false, algorithm, iterations)
    return GaussianREMLFit(c.β, c.Λ_B, sqrt(c.φ²[1]), -c.a.value, c.a.converged,
        c.a.iterations, c.a.algorithm, c.a.fallback_used)
end

function _fit_pervar_reml(Y::AbstractMatrix; K::Integer, X, mask, c::Float64,
        algorithm::Symbol, iterations::Integer)
    caller = "fit_gaussian_pervar_gllvm"
    p, n = size(Y)
    Yf, seen = _reml_response(caller, Y, mask)
    design = X === nothing ? _reml_trait_design(p, n, nothing) : _reml_full_design(caller, X, p, n)
    fit = _reml_components(caller, Yf, seen, design; level = collect(1:n), K_B = Int(K),
        diag_B = false, per_trait = true, known = c^2, algorithm, iterations)
    return _reml_model_fit(caller, :pervar, fit, count(any, eachcol(seen)))
end

# `kind` is :latent_unique, :dep or :indep; X is n_obs × q.
function _fit_unit_reml(caller::AbstractString, kind::Symbol, Y::AbstractMatrix,
        unit::AbstractVector; K::Integer = 0, X, algorithm::Symbol, iterations::Integer)
    p, n = size(Y)
    Yf, seen = _reml_response(caller, Y)
    level, n_units = _reml_units(caller, unit, n, seen)
    Xf = X === nothing ? nothing : _reml_covariates(caller, X, n)
    fit = _reml_components(caller, Yf, seen, _reml_trait_design(p, n, Xf); level,
        K_B = kind === :dep ? p : Int(K), diag_B = kind !== :dep, per_trait = false,
        algorithm, iterations)
    if kind === :dep                                        # Λ_B is only a factor of Σ_B here
        out = _reml_model_fit(caller, kind, fit, n_units)
        return _reml_without_loadings(out)
    end
    return _reml_model_fit(caller, kind, fit, n_units)
end

_reml_without_loadings(f::GaussianREMLModelFit) = GaussianREMLModelFit(
    (name === :Λ_B ? zeros(size(f.Λ_B, 1), 0) : getfield(f, name)
     for name in fieldnames(GaussianREMLModelFit))...)

function _reml_covariates(caller::AbstractString, X, n::Integer)
    X isa AbstractVecOrMat || throw(ArgumentError("$caller: X must be an n_obs × q matrix."))
    size(X, 1) == n || throw(ArgumentError("$caller: X has $(size(X, 1)) rows; Y has $n columns."))
    any(ismissing, X) && throw(ArgumentError("$caller: X must not contain missing values."))
    all(isfinite, X) || throw(ArgumentError("$caller: X must be finite."))
    Xf = reshape(Vector{Float64}(vec(X)), n, :)
    return size(Xf, 2) == 0 ? nothing : Xf
end

function _fit_twolevel_reml(Y::AbstractMatrix, individual::AbstractVector; K_B::Integer,
        K_W::Integer, algorithm::Symbol, iterations::Integer)
    caller = "fit_twolevel_gaussian"
    p, n = size(Y)
    1 <= K_B <= p && 1 <= K_W <= p || throw(ArgumentError(
        "$caller: K_B and K_W must lie in 1:$p; got $K_B and $K_W."))
    Yf, seen = _reml_response(caller, Y)
    level, n_units = _reml_units(caller, individual, n, seen)
    fit = _reml_components(caller, Yf, seen, _reml_trait_design(p, n, nothing); level,
        K_B = Int(K_B), diag_B = true, K_W = Int(K_W), per_trait = true, algorithm, iterations)
    return _reml_model_fit(caller, :twolevel, fit, n_units)
end

# ---------------------------------------------------------------------------
# Reading a fit
# ---------------------------------------------------------------------------

function Base.show(io::IO, f::GaussianREMLModelFit)
    print(io, "GaussianREMLModelFit(:", f.model, ", p=", size(f.Σ_B, 1))
    size(f.Λ_B, 2) > 0 && print(io, ", K_B=", size(f.Λ_B, 2))
    size(f.Λ_W, 2) > 0 && print(io, ", K_W=", size(f.Λ_W, 2))
    print(io, ", n_units=", f.n_units, ", reml_loglik=", round(f.reml_loglik; sigdigits = 7),
        _reml_show_status(f), ")")
end

_reml_show_status(f::_GaussianREMLVarianceFit) = f.status === :interior ? "" :
    f.status === :boundary ? ", BOUNDARY: $(join(f.boundary, ", "))" : ", NOT CONVERGED"

Base.summary(f::GaussianREMLModelFit) = sprint(show, f)

StatsAPI.coef(f::_GaussianREMLVarianceFit) = copy(f.β)
StatsAPI.vcov(f::_GaussianREMLVarianceFit) = copy(f.vcov_β)
StatsAPI.stderror(f::_GaussianREMLVarianceFit) = sqrt.(diag(f.vcov_β))
StatsAPI.coefnames(f::_GaussianREMLVarianceFit) = copy(f.coefnames)
StatsAPI.loglikelihood(f::_GaussianREMLVarianceFit) = f.reml_loglik
StatsAPI.dof(f::_GaussianREMLVarianceFit) = f.npar
StatsAPI.nobs(f::_GaussianREMLVarianceFit) = f.nobs

function StatsAPI.confint(f::_GaussianREMLVarianceFit; level::Real = 0.95, kwargs...)
    isempty(kwargs) || throw(ArgumentError("confint of a REML fit gives Wald intervals for the " *
        "means and takes only level, not $(join(keys(kwargs), ", "))."))
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    z = quantile(Normal(), 0.5 + level / 2)
    se = StatsAPI.stderror(f)
    return [f.β .- z .* se f.β .+ z .* se]
end

_reml_warn_ic() = @warn "aic and bic of a REML fit use the restricted likelihood. Compare them " *
    "only between REML fits with the same mean model and the same observed cells." maxlog = 1

function StatsAPI.aic(f::_GaussianREMLVarianceFit)
    _reml_warn_ic()
    return 2 * f.npar - 2 * f.reml_loglik
end

function StatsAPI.bic(f::_GaussianREMLVarianceFit)
    _reml_warn_ic()
    return f.npar * log(f.nobs) - 2 * f.reml_loglik
end

"""
    extract_Sigma(fit::GaussianREMLModelFit; level = :unit, part = :total) -> NamedTuple

Covariances of a REML fit: `level = :unit` reads `Σ_B`, and `:unit_obs` reads `Σ_W`. `part` is
`:total`, `:shared` (`Λ Λᵀ`) or `:unique`, as for [`TwoLevelFit`](@ref). The last two are not
defined for `:dep` at the unit level, and `:pervar` has no `:unit_obs` level.
"""
function extract_Sigma(f::GaussianREMLModelFit; level::Symbol = :unit, part::Symbol = :total)
    lvl = _canonical_level(level)
    lvl in (:unit, :unit_obs) && !(lvl === :unit_obs && f.model === :pervar) ||
        throw(ArgumentError("a :$(f.model) REML fit has no :$lvl level"))
    Λ, ψ², Σ = lvl === :unit ? (f.Λ_B, f.ψ²_B, f.Σ_B) : (f.Λ_W, f.ψ²_W, f.Σ_W)
    part === :total && return (Sigma = copy(Σ), R = _to_correlation(Σ), level = lvl, part = part)
    part in (:shared, :unique) || throw(ArgumentError(
        "part must be one of :total, :shared, :unique; got $(part)"))
    f.model === :dep && lvl === :unit && throw(ArgumentError(
        "Σ_B of a :dep fit is unstructured, so it has no shared and unique parts"))
    return part === :shared ? (Sigma = Λ * Λ', level = lvl, part = part) :
           (s = copy(ψ²), level = lvl, part = part)
end

function _reml_two_levels(f::GaussianREMLModelFit, what::AbstractString)
    f.model === :pervar && throw(ArgumentError("$what needs a fit with repeated units"))
    return f
end

function repeatability(f::GaussianREMLModelFit)
    _reml_two_levels(f, "repeatability")
    return diag(f.Σ_B) ./ (diag(f.Σ_B) .+ diag(f.Σ_W))
end
correlation_B(f::GaussianREMLModelFit) = _to_correlation(f.Σ_B)
correlation_W(f::GaussianREMLModelFit) =
    _to_correlation(_reml_two_levels(f, "correlation_W").Σ_W)

gllvm_anova(::_GaussianREMLVarianceFit, rest...; kwargs...) = throw(ArgumentError(
    "gllvm_anova (likelihood-ratio comparison) is not defined for REML fits; refit with " *
    "reml = false before comparing"))
