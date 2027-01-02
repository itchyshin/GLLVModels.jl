# Post-fit extractor family mirroring R gllvmTMB's extract_*() / get*()
# surface (core070 missing-surface work order, Cluster 1).
#
# These are almost all THIN wrappers: the underlying quantities are already
# computed elsewhere in the engine —
#   * src/postfit.jl        — getLoadings, getLV, rotation, _loadings
#   * src/ordination.jl     — ordination (sites, species, rotation)
#   * src/confint_derived.jl — sigma_y_site, communality, correlation,
#                              proportions, phylo_signal (GllvmFit)
#   * src/link_residual.jl  — sigma_y_site, communality, correlation
#                              (non-Gaussian families, latent-scale)
#   * src/twolevel.jl       — repeatability, communality_B/W,
#                              correlation_B/W (TwoLevelFit)
#   * src/extract_gamma.jl  — extract_Gamma (cross-lineage coevolution)
#
# This file supplies the R-name-mirroring public surface (`extract_*`,
# `get*`) that dispatches onto that existing machinery, plus a handful of
# genuinely new thin readouts (extract_Sigma, extract_Sigma_table,
# extract_cutpoints, extract_ICC_site, extract_Omega, extract_rotated_loadings,
# extract_cross_correlations, extract_residual_cov/cor + get* aliases).
#
# R oracle source (frozen 0.7.0 readback):
#   .unlazy/core070-aghq/oracle-source/readback/R/extract-sigma.R
#   .unlazy/core070-aghq/oracle-source/readback/R/extract-sigma-table.R
#   .unlazy/core070-aghq/oracle-source/readback/R/extract-correlations.R
#   .unlazy/core070-aghq/oracle-source/readback/R/extract-cutpoints.R
#   .unlazy/core070-aghq/oracle-source/readback/R/extract-omega.R
#   .unlazy/core070-aghq/oracle-source/readback/R/rotate-loadings.R
#   .unlazy/core070-aghq/oracle-source/readback/R/output-methods.R
#   .unlazy/core070-aghq/oracle-source/readback/R/extractors.R
#
# Loading-sign convention: GLLVModels.jl's `getLoadings(fit; rotate=true)` fixes
# signs via the largest-magnitude-entry convention (src/postfit.jl); rotated
# loadings are never compared or canonicalised against R's own sign choice.
# Quantities compared against a Gaussian closed form here are all
# rotation/sign-INVARIANT (Σ, communality, correlation, Ω, ICC).

using LinearAlgebra: diagm

const _GllvmOrTwoLevel = Union{GllvmFit, TwoLevelFit}

# ---------------------------------------------------------------------------
# Level normalisation. GLLVModels.jl uses :unit / :unit_obs for the two ordinary
# tiers (mirrors R's canonical spelling); the legacy :B / :W aliases are
# accepted for gllvm-familiarity, matching R's `.normalise_level()`.
# ---------------------------------------------------------------------------
function _canonical_level(level::Symbol)
    level === :unit || level === :B      ? :unit :
    level === :unit_obs || level === :W  ? :unit_obs :
    level === :site                      ? :site :
    throw(ArgumentError("level must be one of :unit, :unit_obs, :site " *
                         "(or legacy :B, :W); got $(level)"))
end

# ---------------------------------------------------------------------------
# extract_Sigma / extract_Sigma_table — unified covariance API.
# ---------------------------------------------------------------------------

# Between-unit (species/site "B") and within-unit ("W") covariance pieces
# for a Gaussian GllvmFit, mirroring the v_B,t / v_W,t split documented in
# extract-repeatability.R: v_B,t = (Λ_B Λ_B')_tt + σ²_B,t;
# v_W,t = (Λ_W Λ_W')_tt + σ²_W,t + σ²_eps. These two always sum to
# `sigma_y_site(fit)`. On a has_diag fit with K_W == 0 the public
# `extract_Sigma(level = :unit)` is that whole sum, so callers that ADD or
# compare the two tiers (ICC, Omega at :total, `summary`) must use these
# helpers, or `σ²_W + σ²_eps` is counted twice.
function _sigma_unit(fit::GllvmFit)
    Λ = fit.pars.Λ
    Σ = Λ * Λ'
    if fit.model.has_diag && fit.pars.σ²_B !== nothing
        Σ = Σ + diagm(collect(Float64, fit.pars.σ²_B))
    end
    return Matrix(Σ)
end

function _sigma_unit_obs(fit::GllvmFit)
    p = fit.model.p
    Σ = zeros(Float64, p, p)
    if fit.model.K_W > 0 && fit.pars.Λ_W !== nothing
        Λ_W = fit.pars.Λ_W
        Σ = Σ + Λ_W * Λ_W'
    end
    if fit.model.has_diag && fit.pars.σ²_W !== nothing
        Σ = Σ + diagm(collect(Float64, fit.pars.σ²_W))
    end
    Σ = Σ + (fit.pars.σ_eps^2) * I
    return Matrix(Σ)
end

# cov2cor: standardise a covariance to a correlation (diagonal exactly 1;
# NaN on a non-positive diagonal entry rather than a divide-by-zero Inf).
function _cov2cor(Σ::AbstractMatrix)
    p = size(Σ, 1)
    R = Matrix{Float64}(undef, p, p)
    @inbounds for j in 1:p, i in 1:p
        d = Σ[i, i] * Σ[j, j]
        R[i, j] = (Σ[i, i] > 0 && Σ[j, j] > 0) ? Σ[i, j] / sqrt(d) : NaN
    end
    return R
end

"""
    extract_Sigma(fit::GllvmFit; level::Symbol = :unit, part::Symbol = :total)
        -> NamedTuple

Implied trait covariance at one tier of a fitted Gaussian GLLVM, mirroring
`gllvmTMB::extract_Sigma()`. `level`:

  - `:unit`     — between-unit (species/site, "B") tier,
                  `Σ_B = Λ_B Λ_Bᵀ + diag(σ²_B)`. With `has_diag = true` and
                  `K_W == 0` it is instead the identified total
                  `sigma_y_site(fit)`, as in R, and the `:unique` part is
                  `σ²_B + σ²_W + σ²_eps`.
  - `:unit_obs` — within-unit (observation, "W") tier,
                  `Σ_W = Λ_W Λ_Wᵀ + diag(σ²_W) + σ²_eps·I`.
  - `:site`     — the full per-site covariance `sigma_y_site(fit)` (a GLLVModels.jl
                  extension not present in the R tier vocabulary; combines
                  both tiers, including the full `Λ_W Λ_Wᵀ` block, with the
                  Gaussian residual, excluding the phylogenetic block).

Legacy aliases `:B`/`:W` are accepted for `:unit`/`:unit_obs`.

`part`:
  - `:total`  (default) — the full `Σ = Λ Λᵀ + Ψ` sum. Returns `(Sigma, R,
              level, part)` where `R` is the corresponding correlation matrix.
  - `:shared` — the `Λ Λᵀ` term alone (no diagonal). Returns `(Sigma, level,
              part)` (no `R`, matching R's `part = "shared"` return, which
              omits the correlation entry).
  - `:unique` — the diagonal `Ψ` term alone, as a length-`p` vector `s`.
              Returns `(s, level, part)`.

Deviation from R: GLLVModels.jl has no `phy`/`spatial`/`*_slope` tiers yet (those
augmented-block tiers belong to structured-term recognizers, Cluster 3 of
the missing-surface work order); requesting them throws `ArgumentError`.

With `has_diag = true` and `K_W == 0`, do not add the `:unit` and `:unit_obs`
results: `:unit` already contains all of `:unit_obs`. Use `level = :site` for
the total.

Identification: each column of `y` is one unit observed once, so the data
identify only the sum of the two tiers, `Λ_B Λ_Bᵀ + Λ_W Λ_Wᵀ` and
`σ²_B + σ²_W + σ²_eps`, not the split (#135). With `K_W > 0` (for the
loadings) or `has_diag = true` (for the diagonal), the `:unit` and
`:unit_obs` results depend on the starting values and should not be
interpreted, except `:unit` with `has_diag = true` and `K_W == 0`, which is
the identified total; `:site` uses only the identified total. A `GllvmFit` with
`K_W > 0` matches a single-tier fit with `K + K_W` axes. To separate the
tiers, fit repeated observations per unit with
[`fit_twolevel_gaussian`](@ref) and use the [`TwoLevelFit`](@ref) method.
"""
function extract_Sigma(fit::GllvmFit; level::Symbol = :unit, part::Symbol = :total)
    out = _extract_sigma_split(fit; level = level, part = part)
    (out.level === :unit && part !== :shared && _r_unit_folds_diag(fit)) || return out
    Σ = Matrix(sigma_y_site(fit))  # identified total, as R (#701)
    part === :total && return (Sigma = Σ, R = _cov2cor(Σ), level = out.level, part = part)
    # Identified unit-tier unique part: diag(Σ_y) - diag(ΛΛ').
    return (s = diag(Σ) .- diag(fit.pars.Λ * fit.pars.Λ'), level = out.level, part = part)
end

# `extract_Sigma` with the fitted tier split at every level: on a has_diag fit with
# K_W == 0 the `:unit` tier is `_sigma_unit(fit)`, not the identified total. The other
# readouts of a tier covariance (`extract_Sigma_table`, `extract_residual_cov`/`_cor`,
# `getResidualCov`/`Cor`, `plot_Sigma_table`/`_heatmap`, the standardized rotated
# loadings) report this; #1307 changes `extract_Sigma` only. Other fit types have no
# such difference.
_extract_sigma_split(fit; kwargs...) = extract_Sigma(fit; kwargs...)
function _extract_sigma_split(fit::GllvmFit; level::Symbol = :unit, part::Symbol = :total)
    lvl = _canonical_level(level)
    if lvl === :site
        part === :total || throw(ArgumentError(
            "level = :site only supports part = :total"))
        Σ = sigma_y_site(fit)
        return (Sigma = Σ, R = _cov2cor(Σ), level = lvl, part = part)
    end
    Σ_shared = lvl === :unit ? fit.pars.Λ * fit.pars.Λ' :
               (fit.model.K_W > 0 && fit.pars.Λ_W !== nothing ?
                    fit.pars.Λ_W * fit.pars.Λ_W' : zeros(Float64, fit.model.p, fit.model.p))
    if part === :shared
        return (Sigma = Matrix(Σ_shared), level = lvl, part = part)
    elseif part === :unique
        p = fit.model.p
        s = if lvl === :unit
            fit.model.has_diag && fit.pars.σ²_B !== nothing ?
                collect(Float64, fit.pars.σ²_B) : zeros(Float64, p)
        else
            s_W = fit.model.has_diag && fit.pars.σ²_W !== nothing ?
                collect(Float64, fit.pars.σ²_W) : zeros(Float64, p)
            s_W .+ fit.pars.σ_eps^2
        end
        return (s = s, level = lvl, part = part)
    elseif part === :total
        Σ = lvl === :unit ? _sigma_unit(fit) : _sigma_unit_obs(fit)
        return (Sigma = Σ, R = _cov2cor(Σ), level = lvl, part = part)
    else
        throw(ArgumentError("part must be one of :total, :shared, :unique; got $(part)"))
    end
end

"""
    extract_Sigma(fit::TwoLevelFit; level::Symbol = :unit, part::Symbol = :total)
        -> NamedTuple

`TwoLevelFit` twin of [`extract_Sigma(::GllvmFit)`](@ref): `:unit` reads
`fit.Σ_B`/`fit.Λ_B`/`fit.σ²_B`, `:unit_obs` reads `fit.Σ_W`/`fit.Λ_W`/`fit.σ²_W`.
"""
function extract_Sigma(fit::TwoLevelFit; level::Symbol = :unit, part::Symbol = :total)
    lvl = _canonical_level(level)
    lvl === :site && throw(ArgumentError("TwoLevelFit has no :site tier"))
    Λ, σ², Σ = lvl === :unit ? (fit.Λ_B, fit.σ²_B, fit.Σ_B) : (fit.Λ_W, fit.σ²_W, fit.Σ_W)
    if part === :shared
        return (Sigma = Matrix(Λ * Λ'), level = lvl, part = part)
    elseif part === :unique
        return (s = collect(Float64, σ²), level = lvl, part = part)
    elseif part === :total
        return (Sigma = Matrix(Σ), R = _cov2cor(Σ), level = lvl, part = part)
    else
        throw(ArgumentError("part must be one of :total, :shared, :unique; got $(part)"))
    end
end

# `residual()` returns the link residual variances; `part = :shared` does not need them.
function _nongaussian_latent_sigma_parts(residual, Λ::AbstractMatrix, level::Symbol, part::Symbol)
    lvl = _canonical_level(level)
    lvl === :unit || throw(ArgumentError(
        "single-tier non-Gaussian fits only support level = :unit (got :$lvl)"))
    if part === :shared
        return (Sigma = Matrix(Λ * Λ'), level = lvl, part = part)
    elseif part === :unique
        return (s = collect(Float64, residual()), level = lvl, part = part)
    elseif part === :total
        Σ = _latent_sigma(Λ, residual())
        return (Sigma = Σ, R = _latent_correlation(Σ), level = lvl, part = part)
    else
        throw(ArgumentError("part must be one of :total, :shared, :unique; got $(part)"))
    end
end

"""
    extract_Sigma(fit::Union{NBFit,BetaFit,GammaFit}, Y; level=:unit, part=:total, mask=nothing) -> NamedTuple

Latent-scale trait covariance of a one-part non-Gaussian fit, as gllvmTMB's
`extract_Sigma(..., link_residual = "auto")`: `ΛΛᵀ` plus the link residual variances on the
diagonal. `Y` must be the matrix the fit was made on, because these fits do not keep it.
`part` is `:total` (returns `Sigma` and `R`), `:shared` (`ΛΛᵀ`) or `:unique` (the residual
variances `s`). See [`sigma_y_site`](@ref) and [`link_residual`](@ref).
"""
function extract_Sigma(fit::_NonGaussianLatentFit, Y::AbstractMatrix;
        level::Symbol = :unit, part::Symbol = :total, mask = nothing)
    return _nongaussian_latent_sigma_parts(fit.Λ, level, part) do
        link_residual(fit, Y; mask = mask)
    end
end

"""
    extract_Sigma(fit::GammaGroupedFit, Y; level=:unit, part=:total, mask=nothing) -> NamedTuple

The same for a grouped-shape Gamma fit: trait `t` takes the link residual of its own shape
`α[group[t]]` (see [`link_residual`](@ref)).
"""
function extract_Sigma(fit::GammaGroupedFit, Y::AbstractMatrix;
        level::Symbol = :unit, part::Symbol = :total, mask = nothing)
    return _nongaussian_latent_sigma_parts(fit.Λ, level, part) do
        link_residual(fit, Y; mask = mask)
    end
end

"""
    extract_Sigma(fit::PoissonFit, [Y]; level=:unit, part=:total, mask=nothing) -> NamedTuple

The Poisson form of the method above. `Y` may be left out: the fit then uses the mean fitted
count of each trait that was stored when it was made (`fit.trait_mean_response`). AGHQ,
variational and hand-built fits do not store it and need `Y`.
"""
function extract_Sigma(fit::PoissonFit; level::Symbol = :unit, part::Symbol = :total,
        Y::Union{Nothing, AbstractMatrix} = nothing, mask = nothing)
    return _nongaussian_latent_sigma_parts(fit.Λ, level, part) do
        Y === nothing || return link_residual(fit, Y; mask = mask)
        mask === nothing || throw(ArgumentError(
            "extract_Sigma: mask is used only together with Y"))
        fit.trait_mean_response === nothing && throw(ArgumentError(
            "extract_Sigma: this Poisson fit does not store its mean fitted counts; " *
            "pass the response matrix: extract_Sigma(fit, Y)"))
        return [Float64(_link_residual_one(Poisson(), fit.link, m, nothing))
                for m in fit.trait_mean_response]
    end
end

extract_Sigma(fit::PoissonFit, Y::AbstractMatrix; kwargs...) = extract_Sigma(fit; Y = Y, kwargs...)

"""
    extract_Sigma(fit::BinomialFit, Y; N=nothing, level=:unit, part=:total, mask=nothing) -> NamedTuple

The Binomial form of the method above. The link residual variance depends on the link only.
"""
function extract_Sigma(fit::BinomialFit, Y::AbstractMatrix;
        N::Union{Nothing, AbstractMatrix} = nothing,
        level::Symbol = :unit, part::Symbol = :total, mask = nothing)
    return _nongaussian_latent_sigma_parts(fit.Λ, level, part) do
        link_residual(fit, Y; N = N, mask = mask)
    end
end

"""
    extract_Sigma_B(fit) -> Union{Nothing, NamedTuple}

Between-unit (`:unit`) covariance matrix and correlation matrix, mirroring
`gllvmTMB::extract_Sigma_B()`. Calls `extract_Sigma(fit; level = :unit,
part = :total)` and returns `(Sigma_B = out.Sigma, R_B = out.R)`, or `nothing`
if `extract_Sigma` returns `nothing`.

On a [`GllvmFit`](@ref) with `has_diag = true` and `K_W == 0`, `Sigma_B` is the
whole identified total, `sigma_y_site(fit)`, and already contains all of
`Sigma_W` from [`extract_Sigma_W`](@ref). Do not add the two on such a fit; that
counts the within-unit and residual variance twice.

For new code, prefer the canonical unified API [`extract_Sigma`](@ref) with
`level = :unit`, which also supports `part = :shared` and `part = :unique` as
well as additional tiers. This wrapper emits no deprecation warning in Julia
and mirrors R's soft-deprecated compatibility wrapper.
"""
function extract_Sigma_B(fit)
    out = extract_Sigma(fit; level = :unit, part = :total)
    out === nothing && return nothing
    return (Sigma_B = out.Sigma, R_B = out.R)
end

"""
    extract_Sigma_W(fit) -> Union{Nothing, NamedTuple}

Within-unit (`:unit_obs`) covariance matrix and correlation matrix, mirroring
`gllvmTMB::extract_Sigma_W()`. Calls `extract_Sigma(fit; level = :unit_obs,
part = :total)` and returns `(Sigma_W = out.Sigma, R_W = out.R)`, or `nothing`
if `extract_Sigma` returns `nothing`.

On a [`TwoLevelFit`](@ref), `Sigma_W` is the fitted within-individual
covariance `fit.Σ_W`. On a [`GllvmFit`](@ref), `extract_Sigma` at
`level = :unit_obs` always includes `σ_eps^2 * I` (collapsing to `σ_eps^2 * I`
when no within-unit loading or diagonal block is present) and therefore
returns a matrix rather than `nothing`. With `has_diag = true` and `K_W == 0`
that variance is also inside `Sigma_B` from [`extract_Sigma_B`](@ref), so do not
add the two.

For new code, prefer the canonical unified API [`extract_Sigma`](@ref) with
`level = :unit_obs`, which also supports `part = :shared` and `part = :unique`
as well as additional tiers. This wrapper emits no deprecation warning in Julia
and mirrors R's soft-deprecated compatibility wrapper.
"""
function extract_Sigma_W(fit)
    out = extract_Sigma(fit; level = :unit_obs, part = :total)
    out === nothing && return nothing
    return (Sigma_W = out.Sigma, R_W = out.R)
end

const _SIGMA_TABLE_MEASURES = (:covariance, :correlation)
const _SIGMA_TABLE_ENTRIES  = (:unique, :all, :upper, :lower, :offdiag, :diag)
const _SIGMA_TABLE_ROW      = NamedTuple{(:trait_i, :trait_j, :value), Tuple{Int, Int, Float64}}

function _sigma_table_sym(arg::Symbol, value)
    value isa Symbol && return value
    value isa AbstractString && return Symbol(value)
    throw(ArgumentError("extract_Sigma_table: `$arg` must be a Symbol or String; got $(repr(value))"))
end

function _sigma_table_choice(arg::Symbol, value, choices::Tuple{Vararg{Symbol}})
    v = _sigma_table_sym(arg, value)
    v in choices && return v
    throw(ArgumentError(
        "extract_Sigma_table: `$arg` must be one of " *
        join((":" * String(c) for c in choices), ", ") * "; got $(repr(value))"))
end

function _sigma_table_keep(entries::Symbol, i::Int, j::Int)
    entries === :unique  && return i <= j
    entries === :all     && return true
    entries === :upper   && return i < j
    entries === :lower   && return i > j
    entries === :offdiag && return i != j
    return i == j
end

"""
    extract_Sigma_table(fit; level = :unit, part = :total,
                        measure = nothing, entries = nothing)
        -> Vector{NamedTuple{(:trait_i, :trait_j, :value), Tuple{Int, Int, Float64}}}

Tidy long-format companion to [`extract_Sigma`](@ref): one row per selected
`(i, j)` pair with fields `(trait_i, trait_j, value)`, mirroring
`gllvmTMB::extract_Sigma_table()`'s point-estimate table as a
`Vector{NamedTuple}` rather than an R `data.frame`.

`level`, `part`, `measure`, and `entries` accept either `Symbol` or
`AbstractString` values (e.g. `:unit` / `"unit"`).

When both `measure` and `entries` are `nothing` (the default), the call returns
the upper triangle including the diagonal (`i <= j`) of `Sigma` for
`part = :total` or `part = :shared`, and throws `ArgumentError` for
`part = :unique` (call [`extract_Sigma`](@ref) directly, or supply `measure` /
`entries`).

Supplying `measure` or `entries` enables the `gllvmTMB` table options:

  - `measure` (`:covariance` default when omitted, or `:correlation`):
    `:correlation` standardises that covariance and is allowed only with
    `part = :total` (other parts throw `ArgumentError`).
  - `entries` (`:unique` default when omitted):
    `:unique` (`i <= j`), `:all` (every `(i, j)`), `:upper` (`i < j`),
    `:lower` (`i > j`), `:offdiag` (`i != j`), or `:diag` (`i == j`).
  - `part = :unique` (with `measure` or `entries` supplied, and
    `measure != :correlation`) returns the `p` diagonal rows, one unique
    variance per trait, whatever `entries` is, as `gllvmTMB` does for
    `part = "unique"`.

Rows run along each row of the matrix (`trait_i` first, then `trait_j`).
`gllvmTMB` lists the same entries column by column.

On a Gaussian fit with `has_diag = true` and `K_W == 0`, `level = :unit` gives the
fitted split `Λ_B Λ_Bᵀ + diag(σ²_B)`, not the identified total that `extract_Sigma`
returns there. That holds for `measure = :correlation` and `part = :unique` too;
`level = :site` gives the identified total and its correlations.
"""
function extract_Sigma_table(fit::_GllvmOrTwoLevel;
                             level = :unit,
                             part = :total,
                             measure = nothing,
                             entries = nothing)
    lvl_sym = _sigma_table_sym(:level, level)
    part_sym = _sigma_table_sym(:part, part)
    if measure === nothing && entries === nothing
        part_sym === :unique && throw(ArgumentError(
            "extract_Sigma_table is for matrix-valued parts (:total, :shared); " *
            "for :unique call extract_Sigma(fit; level=level, part=:unique) directly"))
        out = _extract_sigma_split(fit; level = lvl_sym, part = part_sym)
        Σ = out.Sigma
        p = size(Σ, 1)
        rows = _SIGMA_TABLE_ROW[]
        for i in 1:p, j in i:p
            push!(rows, (trait_i = i, trait_j = j, value = Float64(Σ[i, j])))
        end
        return rows
    end

    part_sym in (:total, :shared, :unique) || throw(ArgumentError(
        "part must be one of :total, :shared, :unique; got $(part_sym)"))
    meas_sym = measure === nothing ? :covariance :
        _sigma_table_choice(:measure, measure, _SIGMA_TABLE_MEASURES)
    ent_sym = entries === nothing ? :unique :
        _sigma_table_choice(:entries, entries, _SIGMA_TABLE_ENTRIES)
    if meas_sym === :correlation && part_sym !== :total
        throw(ArgumentError(
            "extract_Sigma_table: `measure = :correlation` is only available with " *
            "`part = :total`; got `part = :$(part_sym)`"))
    end

    out = _extract_sigma_split(fit; level = lvl_sym, part = part_sym)
    rows = _SIGMA_TABLE_ROW[]
    if part_sym === :unique
        psi = out.s
        for i in 1:length(psi)
            push!(rows, (trait_i = i, trait_j = i, value = Float64(psi[i])))
        end
        return rows
    end

    mat = meas_sym === :correlation ? out.R : out.Sigma
    p = size(mat, 1)
    for i in 1:p, j in 1:p
        _sigma_table_keep(ent_sym, i, j) || continue
        push!(rows, (trait_i = i, trait_j = j, value = Float64(mat[i, j])))
    end
    return rows
end

# ---------------------------------------------------------------------------
# Loadings.
# ---------------------------------------------------------------------------

"""
    extract_loadings(fit; rotate = true, level = :unit) -> p×K matrix

Canonical `snake_case` accessor for the fitted species/trait loadings.
Forwards to [`getLoadings`](@ref) (`gllvm`-style spelling), mirroring
`gllvmTMB::extract_loadings()`'s forwarding to `getLoadings()`.

`rotate` and `level` are those of [`getLoadings`](@ref).

Differs from gllvmTMB: the default is `rotate = true` (loading SVD, via
[`getLoadings`](@ref)); gllvmTMB's `extract_loadings` defaults to
`rotate = "none"`. Pass `rotate = false` for the unrotated R default.
"""
extract_loadings(fit; rotate::Union{Bool, Symbol, AbstractString} = true,
                 level::Union{Symbol, AbstractString} = :unit) =
    getLoadings(fit; rotate = rotate, level = level)

"""
    extract_rotated_loadings(fit) -> (Λ = p×K matrix, R = K×K matrix)

Report-ready companion to [`extract_loadings`](@ref): the canonically
rotated loadings `Λ` together with the `K×K` orthogonal rotation `R` that
produced them (`Λ = Λ_raw · R`), mirroring
`gllvmTMB::extract_rotated_loadings_table()`. `R'R == I`.
"""
extract_rotated_loadings(fit) = (Λ = getLoadings(fit; rotate = true), R = rotation(fit))

# ---------------------------------------------------------------------------
# Communality / correlation — forward to the existing per-family generics.
# ---------------------------------------------------------------------------

## ---------------------------------------------------------------------------
## R-tier-scoped composition helpers (maintainer decision, round 1, item 3:
## docs/dev-log/decisions/2026-09-01-maintainer-decisions-round1.md —
## "align to R's tier-scoped decomposition as the DEFAULT, mirroring R's
## level= arguments; keep the total-variance variant behind an explicit
## option"). Traced against R source
## (.unlazy/core070-aghq/oracle-source/readback/R/{extract-sigma,extract-
## omega}.R) and the wave5 R-oracle repair notes
## (docs/dev-log/core070/surface-conversion-notes.md, Repairs 3-5):
## gllvmTMB's B/W/phy tier system NEVER folds `sigma_eps²` (the Gaussian
## observation residual) into any tier total — `link_residual_per_trait()`
## returns exactly 0 for the gaussian family (fid 0), and σ_eps is not one
## of the B/W/phy component tiers R's `extract_Sigma()`/`extract_Omega()`
## track at all. These helpers reproduce that convention exactly. They are
## intentionally distinct from `_sigma_unit_obs` above (`extract_Sigma`'s own
## `:unit_obs` total, which folds `σ_eps²` in unconditionally as GLLVModels.jl's
## own useful extension per its docstring, and is unchanged by this decision
## — `extract_Sigma`'s public contract was never part of the estimand-
## alignment ledger row).
## ---------------------------------------------------------------------------

# A Gaussian fit with `has_diag = true` and no W-tier loadings (`K_W == 0`)
# has one unit per column of `y`, so the data identify only the SUM
# `σ²_B + σ²_W + σ_eps²` of its diagonal terms, never the split. R fits that
# whole sum as the single unit-tier unique part, so the matching unit-tier
# total is `sigma_y_site(fit)` (the same denominator `communality(fit; denominator = :site)` uses),
# and the diagonal W tier is already folded into it (#701).
_r_unit_folds_diag(fit::GllvmFit) = fit.model.has_diag && fit.model.K_W == 0

# Tier total with NO σ_eps² folded in, mirroring R's B/W tier Sigma, except
# the `:unit` tier of a has_diag fit with K_W == 0, which is the identified
# total `sigma_y_site(fit)` and so includes σ²_W and σ_eps² (#701).
# (`extract_Sigma(fit, level, part="total", link_residual="none")` on a
# Gaussian fit — Gaussian's link_residual contributes 0 regardless).
function _r_tier_total(fit::GllvmFit, lvl::Symbol)
    p = fit.model.p
    if lvl === :unit && _r_unit_folds_diag(fit)
        # Identified total (#701): see `_r_unit_folds_diag`.
        return Matrix(sigma_y_site(fit))
    elseif lvl === :unit
        Σ = fit.pars.Λ * fit.pars.Λ'
        if fit.model.has_diag && fit.pars.σ²_B !== nothing
            Σ = Σ + diagm(collect(Float64, fit.pars.σ²_B))
        end
        return Matrix(Σ)
    else # :unit_obs
        Σ = zeros(Float64, p, p)
        if fit.model.K_W > 0 && fit.pars.Λ_W !== nothing
            Σ = Σ + fit.pars.Λ_W * fit.pars.Λ_W'
        end
        if fit.model.has_diag && fit.pars.σ²_W !== nothing
            Σ = Σ + diagm(collect(Float64, fit.pars.σ²_W))
        end
        return Matrix(Σ)
    end
end

# Tier shared (ΛΛᵀ) block alone — no diagonal, no σ_eps².
function _r_tier_shared(fit::GllvmFit, lvl::Symbol)
    p = fit.model.p
    lvl === :unit && return Matrix(fit.pars.Λ * fit.pars.Λ')
    (fit.model.K_W > 0 && fit.pars.Λ_W !== nothing) ?
        Matrix(fit.pars.Λ_W * fit.pars.Λ_W') : zeros(Float64, p, p)
end

# Whether the fit genuinely carries a given tier at all (mirrors R's
# `fit$use$rr_B || fit$use$diag_B` / `rr_W || diag_W` tier-presence gate).
function _r_tier_present(fit::GllvmFit, lvl::Symbol)
    lvl === :unit_obs && _r_unit_folds_diag(fit) && return false
    lvl === :unit && return fit.model.K > 0 ||
        (fit.model.has_diag && fit.pars.σ²_B !== nothing)
    fit.model.K_W > 0 || (fit.model.has_diag && fit.pars.σ²_W !== nothing)
end

# A TwoLevelFit has the two tiers :unit and :unit_obs only. `:site` is a valid level name
# (the GllvmFit extension), so `_canonical_level` passes it; without this check it fell
# through to the :unit_obs branch of the two-level methods below.
function _twolevel_level(level::Symbol)
    lvl = _canonical_level(level)
    lvl === :site && throw(ArgumentError(
        "TwoLevelFit has no :site tier; use level = :unit or :unit_obs"))
    return lvl
end

function _validate_communality_level(level::Symbol)
    level === :total && return :total
    lvl = _canonical_level(level)
    lvl === :site && throw(ArgumentError(
        "level = :site has no R tier-scoped analogue; use :unit, :unit_obs, or :total"))
    return lvl
end

"""
    extract_communality(fit::GllvmFit; level::Symbol = :unit) -> Vector

Per-trait communality at ONE tier, `c²_t = (Λ_tier Λ_tierᵀ)_tt /
Σ_tier,total_tt`, mirroring `gllvmTMB::extract_communality(level = ...)`.
The default `level = :unit` matches R's tier-scoped
denominator on fits without a diagonal term: `σ_eps²` (the Gaussian
observation residual) never enters there, because it is not one of R's
`B`/`W`/`phy` tier components. `level = :unit_obs` is the within-unit (W) twin.

On a fit with no diagonal `Ψ_tier` component (e.g. `has_diag = false`), the
shared and total tiers coincide exactly and `c²_t` degenerates to `1.0` for
every trait, matching `gllvmTMB` for the same model structure.

`level = :total` returns the total-variance estimand
(forwards to `communality(fit; denominator = :site)`): shared / `sigma_y_site(fit)`, i.e.
every non-phylo tier the fit carries plus `σ_eps²`. The two estimands agree
only when `σ_eps == 0` and there is no W-tier.

With `has_diag = true` and `K_W == 0`, the data identify only the sum
`σ²_B + σ²_W + σ_eps²` of the diagonal terms (one unit per column of `y`),
and R fits that whole sum as the unit-tier unique part. The `:unit` value
therefore uses the identified denominator `sigma_y_site(fit)` and equals
`communality(fit)` (#701); `level = :unit_obs` carries no separate tier in
that case.

`level = :unit_obs` needs a within-unit loading block (`K_W > 0`). Without
one there is no reduced-rank term at that tier and no communality to report:
the result is `NaN` for every trait, whether or not the fit stores a diagonal
`σ²_W` (`gllvmTMB` returns `NULL` for a tier without a reduced-rank term). With `K_W > 0`, a `GllvmFit` does not identify the split between
the `:unit` and `:unit_obs` tiers, so the tier-scoped value depends on the
starting values; see [`extract_Sigma(::GllvmFit)`](@ref). With `K_W > 0` this
holds for `level = :total` too, because its numerator is `Λ_B Λ_Bᵀ` alone.
"""
function extract_communality(fit::GllvmFit; level::Symbol = :unit)
    lvl = _validate_communality_level(level)
    lvl === :total && return communality(fit; denominator = :site)
    # No W-tier loading block: no reduced-rank term at `:unit_obs`, so there is
    # no tier-scoped communality (R returns NULL). Without this guard a stored
    # diagonal `σ²_W > 0` gave 0 / σ²_W = 0, a zero communality for a tier that
    # `_r_tier_present` treats as folded into the unit tier.
    if lvl === :unit_obs && !(fit.model.K_W > 0 && fit.pars.Λ_W !== nothing)
        return fill(NaN, fit.model.p)
    end
    shared = diag(_r_tier_shared(fit, lvl))
    total = diag(_r_tier_total(fit, lvl))
    return [(isfinite(t) && t > 0) ? s / t : NaN for (s, t) in zip(shared, total)]
end

"""
    extract_communality(fit::TwoLevelFit; level::Symbol = :unit) -> Vector

`level = :unit` returns [`communality_B`](@ref); `level = :unit_obs` returns
[`communality_W`](@ref). `level = :site` throws an `ArgumentError`: a two-level fit
has no `:site` tier.
"""
function extract_communality(fit::TwoLevelFit; level::Symbol = :unit)
    lvl = _twolevel_level(level)
    return lvl === :unit ? communality_B(fit) : communality_W(fit)
end

"""
    extract_communality(fit, Y::AbstractMatrix; kwargs...) -> Vector

Non-Gaussian twin: forwards to `communality(fit, Y; kwargs...)`
(src/link_residual.jl) for `PoissonFit`, `NBFit`, `NBGroupedFit`, `BetaFit`, `GammaFit`,
`BinomialFit`, `OrdinalFit`, `OrdinalPerTraitFit`, `StudentTFit` and the other
grouped-dispersion fits `GammaGroupedFit`, `BetaGroupedFit` and `NBGroupedCovFit`
(the last also takes its design, `extract_communality(fit, Y, X)`).
"""
extract_communality(fit::Union{_NonGaussianLatentFit, BinomialFit, OrdinalFit,
                                OrdinalPerTraitFit, _GroupedLatentFit,
                              NBGroupedCovFit},
                    Y::AbstractMatrix; kwargs...) = communality(fit, Y; kwargs...)
extract_communality(fit::NBGroupedCovFit, Y::AbstractMatrix, X::AbstractArray{<:Real, 3};
                    kwargs...) = communality(fit, Y, X; kwargs...)

function _resolve_corr_tier(level, tier)
    if level isa Real
        throw(ArgumentError(
            "extract_correlations: in GLLVModels.jl `level` selects the covariance tier " *
            "(default :unit), not a confidence level; correlation confidence intervals are not yet implemented in extract_correlations (use bootstrap_ci_derived for per-entry CIs, and `tier` for R-style tier selection)"))
    end
    level !== nothing && tier !== nothing && throw(ArgumentError(
        "extract_correlations: pass either level or tier, not both."))
    raw = tier !== nothing ? tier : (level !== nothing ? level : :unit)
    raw isa Symbol && return raw
    raw isa AbstractString && return Symbol(raw)
    throw(ArgumentError("extract_correlations: tier/level must be a Symbol or String; got $(repr(raw))"))
end

"""
    extract_correlations(fit::GllvmFit; level = :unit, tier = nothing) -> Matrix or NamedTuple

Cross-trait correlation at ONE tier, `cov2cor(Σ_tier,total)`, mirroring
`gllvmTMB::extract_correlations(tier = ...)`'s point-only route
(`extract_Sigma(fit, level = tier, part = "total")\$R`). This is now the
DEFAULT (`level = :unit`): `σ_eps²` never enters the
tier total on fits without a diagonal term, matching R (same tier-scoping as
[`extract_communality`](@ref)). `level = :unit_obs` is the within-unit (W)
twin.

`level = :total` recovers GLLVModels.jl's original TOTAL-variance estimand
(forwards to [`correlation`](@ref)): `ρ_ij = Σ_y_site,ij / √(Σ_y_site,ii ·
Σ_y_site,jj)`, standardising by every non-phylo tier plus `σ_eps²`. The two
estimands agree only when `σ_eps == 0` and there is no W-tier. `level = :total`
uses only the identified total, so it is the safe choice for a `K_W > 0` fit.

With `has_diag = true` and `K_W == 0`, the `:unit` correlation standardises
by the identified total `sigma_y_site(fit)` (the sum `σ²_B + σ²_W + σ_eps²`
is identified, its split is not), so it equals [`correlation`](@ref) (#701).
With `K_W > 0`, a `GllvmFit` does not identify the split between the `:unit`
and `:unit_obs` tiers (one unit per column of `y`), so the tier-scoped value
depends on the starting values; see [`extract_Sigma(::GllvmFit)`](@ref).

`tier` is R's name for `level`; give one of the two. `tier = :all` returns a `NamedTuple` with
one matrix per tier the fit has. In R, `level` is a confidence level: a number is refused here,
because this function returns no intervals (see [`bootstrap_ci_derived`](@ref)).

Differs from gllvmTMB: the default is `level = :unit` and returns one `p×p`
matrix for that tier. gllvmTMB defaults to `tier = "all"` and returns a table
of every tier present. In R, `level` names the confidence level for intervals,
not the tier scope; use `level = :unit` or `:unit_obs` here to pick a tier.
"""
function extract_correlations(fit::GllvmFit; level = nothing, tier = nothing)
    sym = _resolve_corr_tier(level, tier)
    if sym === :all
        pairs = Pair{Symbol, Matrix{Float64}}[]
        _r_tier_present(fit, :unit) && push!(pairs, :unit => _cov2cor(_r_tier_total(fit, :unit)))
        _r_tier_present(fit, :unit_obs) && push!(pairs, :unit_obs => _cov2cor(_r_tier_total(fit, :unit_obs)))
        return NamedTuple(pairs)
    end
    lvl = _validate_communality_level(sym)
    lvl === :total && return correlation(fit)
    return _cov2cor(_r_tier_total(fit, lvl))
end

"""
    extract_correlations(fit::TwoLevelFit; level = :unit, tier = nothing) -> Matrix or NamedTuple

`level = :unit` returns [`correlation_B`](@ref); `level = :unit_obs` returns
[`correlation_W`](@ref). `tier = :all` (as in R) returns both as
`(unit = ..., unit_obs = ...)`. `level = :site` throws an `ArgumentError`: a two-level fit
has no `:site` tier.
"""
function extract_correlations(fit::TwoLevelFit; level = nothing, tier = nothing)
    sym = _resolve_corr_tier(level, tier)
    if sym === :all
        return (unit = correlation_B(fit), unit_obs = correlation_W(fit))
    end
    lvl = _twolevel_level(sym)
    return lvl === :unit ? correlation_B(fit) : correlation_W(fit)
end

"""
    extract_correlations(fit, Y::AbstractMatrix; kwargs...) -> Matrix

Non-Gaussian twin, forwards to `correlation(fit, Y; kwargs...)`.
"""
extract_correlations(fit::Union{_NonGaussianLatentFit, BinomialFit, OrdinalFit,
                                 OrdinalPerTraitFit, _GroupedLatentFit,
                               NBGroupedCovFit},
                     Y::AbstractMatrix; kwargs...) = correlation(fit, Y; kwargs...)
extract_correlations(fit::NBGroupedCovFit, Y::AbstractMatrix, X::AbstractArray{<:Real, 3};
                     kwargs...) = correlation(fit, Y, X; kwargs...)

"""
    extract_cross_correlations(fit; level::Symbol = :unit,
                                traits_i, traits_j) -> Matrix
    extract_cross_correlations(fit; level::Symbol = :unit,
                                block_indices, partner_indices=nothing)

Two readings of the same name.

With `traits_i` and `traits_j`, return the cross-trait correlation submatrix
`R[traits_i, traits_j]` (positional integer indices). That submatrix is the
historical GLLVModels.jl method. It reads [`extract_correlations`](@ref), has
no Fisher-z band, and does not subset by trait name (see [`extract_Gamma`](@ref)).
For `fit::GllvmFit`, `level = :unit` is the only accepted value; any other
level is validated and thrown, matching [`bootstrap_Sigma`](@ref).

With `block_indices`, return the nominal-block multiple correlation of
`gllvmTMB::extract_cross_correlations()`: each partner column against the
linear span of the block. The block is the caller's contrast columns (this
package does not infer a multinomial trait). The correlation is the one
[`extract_correlations`](@ref) returns at the same `level`, so a one-column
block gives the absolute value of the `traits_i` and `traits_j` result.
`partner_indices` defaults to every column outside the block. `GllvmFit`
again accepts only `level = :unit`; `TwoLevelFit` accepts `:unit` and
`:unit_obs`. Point estimates only: no interval columns. See the matrix
method for the quadratic form, the returned fields, and the input checks.

The block route applies the formula to a Gaussian fit's own columns. It does not
give the nominal-trait result of gllvmTMB, because GLLVModels.jl cannot fit a
multinomial trait with latent variables. On a fit with no diagonal term
(`has_diag = false`, the default), a block whose loadings span all `K` latent
axes explains every partner exactly, so `multiple_r` is 1 whatever the data.
With `K_W > 0`, the `:unit` tier of a `GllvmFit` is not identified, and neither
is this result.
"""
function extract_cross_correlations(fit::GllvmFit; level::Symbol = :unit,
                                    traits_i::Union{Nothing,AbstractVector{<:Integer}} = nothing,
                                    traits_j::Union{Nothing,AbstractVector{<:Integer}} = nothing,
                                    block_indices::Union{Nothing,AbstractVector{<:Integer}} = nothing,
                                    partner_indices::Union{Nothing,AbstractVector{<:Integer}} = nothing)
    block_mode = block_indices !== nothing
    slice_mode = traits_i !== nothing || traits_j !== nothing
    if block_mode && slice_mode
        throw(ArgumentError(
            "extract_cross_correlations(::GllvmFit) accepts either traits_i and traits_j " *
            "(positional correlation submatrix) or block_indices (nominal-block multiple-R), not both"))
    elseif block_mode
        lvl = _canonical_level(level)
        lvl === :unit || throw(ArgumentError(
            "extract_cross_correlations(::GllvmFit) currently supports level = :unit only " *
            "(GLLVModels.jl computes one site-level correlation tier for GllvmFit); got :$level"))
        Σ = _r_tier_total(fit, lvl)
        return extract_cross_correlations(Σ, block_indices;
                                           partner_idx = partner_indices, is_covariance = true)
    elseif slice_mode
        (traits_i === nothing || traits_j === nothing) && throw(ArgumentError(
            "extract_cross_correlations(::GllvmFit) requires both traits_i and traits_j " *
            "for a positional correlation submatrix"))
        lvl = _canonical_level(level)
        lvl === :unit || throw(ArgumentError(
            "extract_cross_correlations(::GllvmFit) currently supports level = :unit only " *
            "(GLLVModels.jl computes one site-level correlation tier for GllvmFit); got :$level"))
        R = extract_correlations(fit)
        return Matrix(R[traits_i, traits_j])
    else
        throw(ArgumentError(
            "extract_cross_correlations(::GllvmFit) requires traits_i and traits_j, " *
            "or block_indices for the nominal-block multiple correlation"))
    end
end
function extract_cross_correlations(fit::TwoLevelFit; level::Symbol = :unit,
                                    traits_i::Union{Nothing,AbstractVector{<:Integer}} = nothing,
                                    traits_j::Union{Nothing,AbstractVector{<:Integer}} = nothing,
                                    block_indices::Union{Nothing,AbstractVector{<:Integer}} = nothing,
                                    partner_indices::Union{Nothing,AbstractVector{<:Integer}} = nothing)
    block_mode = block_indices !== nothing
    slice_mode = traits_i !== nothing || traits_j !== nothing
    if block_mode && slice_mode
        throw(ArgumentError(
            "extract_cross_correlations(::TwoLevelFit) accepts either traits_i and traits_j " *
            "(positional correlation submatrix) or block_indices (nominal-block multiple-R), not both"))
    elseif block_mode
        lvl = _canonical_level(level)
        (lvl === :unit || lvl === :unit_obs) || throw(ArgumentError(
            "extract_cross_correlations(::TwoLevelFit) block multiple-R supports " *
            "level = :unit or :unit_obs; got :$level"))
        Σ = extract_Sigma(fit; level = lvl, part = :total).Sigma
        return extract_cross_correlations(Σ, block_indices;
                                           partner_idx = partner_indices, is_covariance = true)
    elseif slice_mode
        (traits_i === nothing || traits_j === nothing) && throw(ArgumentError(
            "extract_cross_correlations(::TwoLevelFit) requires both traits_i and traits_j " *
            "for a positional correlation submatrix"))
        R = extract_correlations(fit; level = level)
        return Matrix(R[traits_i, traits_j])
    else
        throw(ArgumentError(
            "extract_cross_correlations(::TwoLevelFit) requires traits_i and traits_j, " *
            "or block_indices for the nominal-block multiple correlation"))
    end
end

include("extract_cross_correlations_block.jl")

# ---------------------------------------------------------------------------
# Residual covariance / correlation — thin re-slice of extract_Sigma, plus
# the gllvm-style get* aliases.
# ---------------------------------------------------------------------------

"""
    extract_residual_cov(fit; level::Symbol = :unit) -> Matrix

Implied trait covariance at the given tier — the `Sigma` component of
[`extract_Sigma`](@ref) (`part = :total`). Mirrors
`gllvmTMB::extract_residual_cov()`.

On a Gaussian fit with `has_diag = true` and `K_W == 0`, `level = :unit` gives the
fitted split `Λ_B Λ_Bᵀ + diag(σ²_B)`, not the identified total that `extract_Sigma`
returns there.
"""
extract_residual_cov(fit::_GllvmOrTwoLevel; level::Symbol = :unit) =
    _extract_sigma_split(fit; level = level, part = :total).Sigma

"""
    extract_residual_cor(fit; level::Symbol = :unit) -> Matrix

Implied trait correlation at the given tier — the `R` component of
[`extract_Sigma`](@ref) (`part = :total`). Mirrors
`gllvmTMB::extract_residual_cor()`. It is the correlation of
[`extract_residual_cov`](@ref), whose note on `has_diag = true` fits applies.
"""
extract_residual_cor(fit::_GllvmOrTwoLevel; level::Symbol = :unit) =
    _extract_sigma_split(fit; level = level, part = :total).R

"""
    getResidualCov(fit; level::Symbol = :unit) -> Matrix

`gllvm`-style compatibility spelling of [`extract_residual_cov`](@ref).
"""
getResidualCov(fit::_GllvmOrTwoLevel; level::Symbol = :unit) = extract_residual_cov(fit; level = level)

"""
    getResidualCor(fit; level::Symbol = :unit) -> Matrix

`gllvm`-style compatibility spelling of [`extract_residual_cor`](@ref).
"""
getResidualCor(fit::_GllvmOrTwoLevel; level::Symbol = :unit) = extract_residual_cor(fit; level = level)

# ---------------------------------------------------------------------------
# Ordination.
# ---------------------------------------------------------------------------

"""
    extract_ordination(fit, Y; rotate::Bool = true, kwargs...) -> (sites, species, rotation)

Canonical `snake_case` accessor forwarding to [`ordination`](@ref), mirroring
`gllvmTMB::extract_ordination()`. The `rotate` keyword and any other keywords
(`X`, `N`, ...) are forwarded to [`ordination`](@ref); the default
`rotate = true` applies principal rotation of site scores and loadings (see
[`ordination`](@ref)). gllvmTMB's `extract_ordination()` has no `rotate`
argument; pass `rotate = false` here for coordinates in the unrotated
orientation that R's `ordiplot()` / `getLV()` return by default.
"""
extract_ordination(fit, Y::AbstractMatrix; rotate::Bool = true, kwargs...) =
    ordination(fit, Y; rotate = rotate, kwargs...)

# ---------------------------------------------------------------------------
# Ordinal cutpoints.
# ---------------------------------------------------------------------------

"""
    extract_cutpoints(fit::OrdinalFit) -> (τ = Vector, C = Int)

Shared ordered cutpoints `τ₁ < … < τ_{C-1}` (common across species) from a
fitted ordinal GLLVM. Mirrors `gllvmTMB::extract_cutpoints()`.
"""
extract_cutpoints(fit::OrdinalFit) = (τ = copy(fit.τ), C = fit.C)

"""
    extract_cutpoints(fit::OrdinalPerTraitFit) -> (τ = Matrix, C = Vector{Int})

Per-trait ordered cutpoints (native `gllvmTMB` parity shape): `τ` is
`p × max(C_t - 1)`, padded with `NaN` past each trait's own cutpoint count;
`C` is the per-trait category count.
"""
extract_cutpoints(fit::OrdinalPerTraitFit) = (τ = copy(fit.τ), C = copy(fit.C))

# ---------------------------------------------------------------------------
# Variance-proportion decomposition and phylogenetic signal — forward to the
# existing GllvmFit generics in src/confint_derived.jl.
# ---------------------------------------------------------------------------

function _check_gaussian_link_residual(link_residual)
    link_residual === nothing && return :none
    sym = link_residual isa AbstractString ? Symbol(link_residual) :
          link_residual isa Symbol ? link_residual :
          throw(ArgumentError("link_residual must be :none or nothing for Gaussian fits; got $(repr(link_residual))"))
    sym === :none || throw(ArgumentError(
        "extract_proportions: Gaussian fits have no link residual; pass link_residual = :none or nothing (got :$sym)"))
    return :none
end

function _format_proportions_table(comps::Vector{Pair{Symbol, Vector{Float64}}}, p::Int, fmt::Symbol)
    fmt in (:long, :wide) || throw(ArgumentError("format must be :long or :wide; got :$fmt"))
    isempty(comps) && throw(ArgumentError("No identifiable variance components in this fit."))
    total = zeros(Float64, p)
    for (_, v) in comps
        total .+= v
    end
    ok = [isfinite(t) && t > 0 for t in total]
    prop(v) = [ok[t] ? v[t] / total[t] : NaN for t in 1:p]
    if fmt === :long
        return (trait = repeat(collect(1:p), length(comps)),
                component = reduce(vcat, [fill(c, p) for (c, _) in comps]),
                variance = reduce(vcat, [v for (_, v) in comps]),
                proportion = reduce(vcat, [prop(v) for (_, v) in comps]))
    end
    cnames = Tuple(c for (c, _) in comps)
    cols = Tuple(prop(v) for (_, v) in comps)
    return merge((trait = collect(1:p),), NamedTuple{cnames}(cols), (total_variance = total,))
end

function _gllvmfit_components(fit::GllvmFit)
    comps = Pair{Symbol, Vector{Float64}}[]
    add!(name, v) = any(>(0), v) && push!(comps, name => Vector{Float64}(v))
    if _r_tier_present(fit, :unit)
        su = diag(_r_tier_shared(fit, :unit))
        tu = diag(_r_tier_total(fit, :unit))
        add!(:shared_unit, su)
        add!(:unique_unit, max.(tu .- su, 0.0))
    end
    if _r_tier_present(fit, :unit_obs)
        sw = diag(_r_tier_shared(fit, :unit_obs))
        tw = diag(_r_tier_total(fit, :unit_obs))
        add!(:shared_unit_obs, sw)
        add!(:unique_unit_obs, max.(tw .- sw, 0.0))
    end
    # When the :unit total already holds σ_eps² (`_r_unit_folds_diag`), it is not added again.
    if !_r_unit_folds_diag(fit)
        add!(:residual, fill(Float64(fit.pars.σ_eps)^2, fit.model.p))
    end
    return comps
end

"""
    extract_proportions(fit::GllvmFit; component::Symbol = :shared,
                        level::Symbol = :unit, format = nothing,
                        link_residual = nothing) -> Vector or NamedTuple

Per-trait variance-share decomposition. For `component = :shared` (the
default), mirrors `gllvmTMB::extract_proportions()`'s `shared_unit` row:
numerator `(Λ_B Λ_Bᵀ)_tt`, denominator the sum of every R tier component the
fit genuinely carries (`shared_unit` + `unique_unit` + `shared_unit_obs` +
`unique_unit_obs`, whichever are present) PLUS the Gaussian observation
variance `σ_eps²`, which gllvmTMB 0.9.0 reports as its `residual` component
and counts in the denominator for Gaussian traits. This is the DEFAULT, and it
equals `extract_proportions(fit; level = :total)` for a fit without a W tier
or diagonal. (Before 15 Dec 2026 the default left `σ_eps²` out and returned
`1.0` for every trait on such a fit; [`extract_communality`](@ref) and
[`extract_correlations`](@ref) still describe the selected source alone and
exclude `σ_eps²`.) Exception: with `has_diag = true` and `K_W == 0` the
identified unit denominator `sigma_y_site(fit)` already contains `σ_eps²`, so it
is not added a second time.

Any other `component` (`:unique_W`, `:unique_B`, `:unique_Wd`, `:residual`),
or `level = :total`, forwards unchanged to the existing [`proportions`](@ref)
generic (GLLVModels.jl's original TOTAL-variance composition, `sigma_y_site(fit)`
denominator) — those components/level are not part of this alignment slice.

With `has_diag = true` and `K_W == 0`, the denominator is the identified
`sigma_y_site(fit)` diagonal and the `:shared` value equals
`communality(fit)` (#701); the diagonal W tier is already inside it. With
`K_W > 0`, a `GllvmFit` does not identify the split between the `:unit` and
`:unit_obs` tiers (one unit per column of `y`), so the tier-scoped value
depends on the starting values; see [`extract_Sigma(::GllvmFit)`](@ref).

`format = :long` or `:wide` returns every component instead, as gllvmTMB does, with the
columns of the [`TwoLevelFit`](@ref) method plus `:residual` (`σ_eps²`). With
`has_diag = true` and `K_W == 0` there is no `:residual` row: `:unique_unit` is then the whole
identified diagonal, `σ_eps²` included. `link_residual` may only be `:none`: a Gaussian fit
has no link residual.
"""
function extract_proportions(fit::GllvmFit; component::Symbol = :shared, level::Symbol = :unit,
                             format::Union{Nothing, Symbol, AbstractString} = nothing,
                             link_residual::Union{Nothing, Symbol, AbstractString} = nothing)
    _check_gaussian_link_residual(link_residual)
    if format !== nothing
        component === :shared && level === :unit || throw(ArgumentError(
            "extract_proportions: format returns every component; leave out component and level"))
        fmt = format isa AbstractString ? Symbol(format) : format
        return _format_proportions_table(_gllvmfit_components(fit), fit.model.p, fmt)
    end
    (component !== :shared || level === :total) && return proportions(fit; component = component)
    # Only the :unit tier-scoped row and the :total composition exist for :shared. Any
    # other level used to be read as :unit without a word.
    level in (:unit, :B) || throw(ArgumentError(
        "extract_proportions(::GllvmFit) with component = :shared supports level = :unit " *
        "(or legacy :B) and level = :total; got :$level"))
    total = zeros(Float64, fit.model.p)
    _r_tier_present(fit, :unit) && (total .+= diag(_r_tier_total(fit, :unit)))
    _r_tier_present(fit, :unit_obs) && (total .+= diag(_r_tier_total(fit, :unit_obs)))
    _r_unit_folds_diag(fit) || (total .+= fit.pars.σ_eps^2)   # R's `residual` component
    shared_unit = diag(_r_tier_shared(fit, :unit))
    return [(isfinite(t) && t > 0) ? s / t : NaN for (s, t) in zip(shared_unit, total)]
end

# Variance components of a two-level Gaussian fit, in gllvmTMB's order and names
# (`shared_unit`, `unique_unit`, `shared_unit_obs`, `unique_unit_obs`), each kept only if
# some trait has a positive value, as R's `add_comp()` does.
function _twolevel_components(fit::TwoLevelFit)
    comps = Pair{Symbol, Vector{Float64}}[]
    add!(name, v) = any(>(0), v) && push!(comps, name => Vector{Float64}(v))
    add!(:shared_unit, vec(sum(abs2, fit.Λ_B; dims = 2)))
    add!(:unique_unit, fit.σ²_B)
    add!(:shared_unit_obs, vec(sum(abs2, fit.Λ_W; dims = 2)))
    add!(:unique_unit_obs, fit.σ²_W)
    return comps
end

"""
    extract_proportions(fit::TwoLevelFit; format = :long, link_residual = nothing) -> NamedTuple

Per-trait variance-share decomposition of a two-level Gaussian fit
([`fit_twolevel_gaussian`](@ref)), mirroring `gllvmTMB::extract_proportions()`
with `link_residual = "none"` (a Gaussian fit has no link residual to add). The
components, in R's order and names, are `:shared_unit` (`diag(Λ_B Λ_Bᵀ)`),
`:unique_unit` (`σ²_B`), `:shared_unit_obs` (`diag(Λ_W Λ_Wᵀ)`) and
`:unique_unit_obs` (`σ²_W`); a component enters only if some trait has a
positive value. Each trait's proportion is its component variance over the row
sum of all entering components; a trait whose total is not finite and positive
gets `NaN`.

`format = :long` (default) returns the columns `(trait, component, variance,
proportion)` with one row per (component, trait), component-major as in R, where
`trait` is the integer trait index and `component` a `Symbol`. `format = :wide`
returns `(trait, <one column per component proportion>, total_variance)`. Unlike
the [`GllvmFit`](@ref) method, which by default returns only the `:shared` proportion vector,
this method returns every component. `link_residual` may only be `:none`.
"""
function extract_proportions(fit::TwoLevelFit;
                             format::Union{Symbol, AbstractString} = :long,
                             link_residual::Union{Nothing, Symbol, AbstractString} = nothing)
    _check_gaussian_link_residual(link_residual)
    format = format isa AbstractString ? Symbol(format) : format
    format in (:long, :wide) || throw(ArgumentError("format must be :long or :wide; got $(format)"))
    comps = _twolevel_components(fit)
    isempty(comps) && throw(ArgumentError("No identifiable variance components in this fit."))
    p = size(fit.Λ_B, 1)
    total = zeros(Float64, p)
    for (_, v) in comps
        total .+= v
    end
    ok = [isfinite(t) && t > 0 for t in total]
    prop(v) = [ok[t] ? v[t] / total[t] : NaN for t in 1:p]
    if format === :long
        return (trait = repeat(collect(1:p), length(comps)),
                component = reduce(vcat, [fill(c, p) for (c, _) in comps]),
                variance = reduce(vcat, [v for (_, v) in comps]),
                proportion = reduce(vcat, [prop(v) for (_, v) in comps]))
    end
    cnames = Tuple(c for (c, _) in comps)
    cols = Tuple(prop(v) for (_, v) in comps)
    return merge((trait = collect(1:p),), NamedTuple{cnames}(cols), (total_variance = total,))
end

"""
    extract_residual_split(fit::TwoLevelFit) -> NamedTuple

Per-trait split of the observation-level variance of a two-level Gaussian fit,
mirroring `gllvmTMB::extract_residual_split()`. Returns the columns
`(trait, sigma2_d, sigma2_e, sigma2_total)`: `sigma2_d` is the distribution-specific
residual, `0` for a Gaussian fit (identity link, as in R); `sigma2_e` is the
estimated observation-level diagonal variance `σ²_W`; `sigma2_total = sigma2_d +
sigma2_e`. In a [`TwoLevelFit`](@ref) every observation carries its own per-trait
diagonal term, which is the "genuine observation-level diagonal" case in which
R reports `σ²_W` (and not `0`) as `sigma2_e`. Only the Gaussian two-level fit
exists in this package, so the non-Gaussian `sigma2_d` values R reports for
binomial, Poisson and the other families are not reachable here.
"""
function extract_residual_split(fit::TwoLevelFit)
    p = length(fit.σ²_W)
    sigma2_d = zeros(Float64, p)
    sigma2_e = Vector{Float64}(fit.σ²_W)
    return (trait = collect(1:p), sigma2_d = sigma2_d, sigma2_e = sigma2_e,
            sigma2_total = sigma2_d .+ sigma2_e)
end

"""
    extract_phylo_signal(fit::GllvmFit; Σ_phy = nothing) -> Vector

Per-trait phylogenetic signal `H²`; forwards to the existing
[`phylo_signal`](@ref) generic. Mirrors `gllvmTMB::extract_phylo_signal()`
(point estimate only — the CI band is Cluster 2 / `confint_derived*.jl`).
"""
extract_phylo_signal(fit::GllvmFit; Σ_phy::Union{Nothing, AbstractMatrix} = nothing) =
    phylo_signal(fit; Σ_phy = Σ_phy)

# ---------------------------------------------------------------------------
# Repeatability / ICC.
# ---------------------------------------------------------------------------

"""
    extract_repeatability(fit::TwoLevelFit) -> Vector

Per-trait repeatability (ICC) `R_t = Σ_B[t,t] / (Σ_B[t,t] + Σ_W[t,t])`;
forwards to the existing [`repeatability`](@ref) generic. Mirrors
`gllvmTMB::extract_repeatability()` (point estimate only — Wald/bootstrap CI
columns are Cluster 2).
"""
extract_repeatability(fit::TwoLevelFit) = repeatability(fit)

"""
    extract_ICC_site(fit::GllvmFit) -> Vector

Per-trait unit-level intraclass correlation `ICC_t = v_B,t / (v_B,t + v_W,t)`,
`v_B,t = (Λ_B Λ_Bᵀ)_tt + σ²_B,t`,
`v_W,t = (Λ_W Λ_Wᵀ)_tt + σ²_W,t + σ²_eps`. This is the fitted split of
`diag(sigma_y_site(fit))`, also on a `has_diag = true`, `K_W == 0` fit, where
`extract_Sigma(fit; level = :unit)` reports the identified total instead. Mirrors
`gllvmTMB::extract_ICC_site()` (`link_residual = "none"`; GLLVModels.jl's
`GllvmFit` is Gaussian-only so there is no implicit link residual to add).
NaN where `v_B,t + v_W,t` is not finite-positive, matching R's
`.safe_icc_ratio()`.

With `K_W > 0` or `has_diag = true`, a `GllvmFit` does not identify the split
between the `:unit` and `:unit_obs` tiers (one unit per column of `y`), so
the tier-scoped value depends on the starting values; see
[`extract_Sigma(::GllvmFit)`](@ref).
"""
function extract_ICC_site(fit::GllvmFit)
    vB = diag(_sigma_unit(fit))
    vW = diag(_sigma_unit_obs(fit))
    denom = vB .+ vW
    return [((isfinite(denom[t]) && denom[t] > 0) ? vB[t] / denom[t] : NaN) for t in eachindex(denom)]
end

"""
    extract_ICC_site(fit::TwoLevelFit) -> Vector

`TwoLevelFit` twin of [`extract_ICC_site(::GllvmFit)`](@ref); identical to
[`extract_repeatability(::TwoLevelFit)`](@ref) — the unit-level ICC and the
repeatability coincide for a two-level fit.
"""
extract_ICC_site(fit::TwoLevelFit) = extract_repeatability(fit)

# ---------------------------------------------------------------------------
# Omega — sum of the fitted covariance tiers.
# ---------------------------------------------------------------------------

# Phylogenetic trait block of the Gaussian marginal:
# `B = (Λ_phy_aug Λ_phy_aug') .* Σ_phy` (`src/likelihood.jl`). `Σ_phy` is not
# stored on the profiled Gaussian fit, so it is a keyword (or `fit.pars.Σ_phy`
# when a route retained it). Omitting it keeps the historical loading Gram,
# which equals `B` only when `Σ_phy` is a matrix of ones.
function _omega_phy_block(fit::GllvmFit, Σ_phy::Union{Nothing, AbstractMatrix})
    p = fit.model.p
    Λ_phy_aug = if fit.pars.Λ_phy !== nothing && fit.pars.σ_phy !== nothing
        hcat(fit.pars.Λ_phy, reshape(collect(Float64, fit.pars.σ_phy), p, 1))
    elseif fit.pars.Λ_phy !== nothing
        fit.pars.Λ_phy
    else
        reshape(collect(Float64, fit.pars.σ_phy), p, 1)
    end
    gram = Λ_phy_aug * Λ_phy_aug'
    Σuse = Σ_phy
    if Σuse === nothing && hasproperty(fit.pars, :Σ_phy)
        Σuse = fit.pars.Σ_phy
    end
    if Σuse !== nothing
        size(Σuse, 1) == p && size(Σuse, 2) == p || throw(DimensionMismatch(
            "Σ_phy must be $(p)×$(p); got $(size(Σuse))"))
        gram = gram .* Σuse
    end
    return gram
end

"""
    extract_Omega(fit::GllvmFit; level::Symbol = :auto, Σ_phy=nothing) -> Matrix

Total implied trait covariance, summing only the covariance TIERS the fit
genuinely carries — the phylogenetic block (when `K_phy > 0 || has_phy_unique`),
the `:unit` tier (when `K > 0` or a diagonal `σ²_B` is present), and the
`:unit_obs` tier (when `K_W > 0` or a diagonal `σ²_W` is present) — using each
present tier's R-tier-scoped total (no `σ_eps²`, see
[`extract_communality`](@ref)). On a Gaussian fit with `has_diag = true` and
`K_W == 0` the data identify only the sum `σ²_B + σ²_W + σ_eps²`, so the
`:unit` tier is the identified total `sigma_y_site(fit)` (which includes
`σ_eps²`) and the diagonal `:unit_obs` tier is folded into it rather than
added again (#701). Mirrors `gllvmTMB::extract_Omega()` with `tiers = NULL`
(auto-detected) and `link_residual = "none"` (Gaussian `GllvmFit` has no
implicit link residual to add). The default `level = :auto` includes only
tiers present in the fit and excludes the Gaussian observation residual
`σ_eps²`.

The phylogenetic block is the marginal species covariance
`B = (Λ_phy_aug Λ_phy_augᵀ) .* Σ_phy` from the Gaussian likelihood, with
`Λ_phy_aug = hcat(Λ_phy, σ_phy)` (each piece only when its flag is on). Pass
the same `Σ_phy` used to fit. A fit that retained `pars.Σ_phy` uses that
matrix when the keyword is omitted. With neither, the block is the loading
Gram `Λ_phy_aug Λ_phy_augᵀ` (the historical value; it matches `B` on the
diagonal when `diag(Σ_phy) == 1`, and everywhere only when `Σ_phy` is all ones).

`level = :total` returns the unconditional-sum estimand
(`Σ_unit + Σ_unit_obs` from the fitted split, `Σ_unit_obs` always including
`σ_eps²·I` regardless of W-tier presence; the sum is `sigma_y_site(fit)`) plus
the same phylogenetic block.
"""
function extract_Omega(fit::GllvmFit; level::Symbol = :auto,
                       Σ_phy::Union{Nothing, AbstractMatrix} = nothing)
    p = fit.model.p
    Ω = if level === :total
        Matrix(_sigma_unit(fit) .+ _sigma_unit_obs(fit))
    else
        level === :auto || throw(ArgumentError("level must be :auto or :total; got $(level)"))
        acc = zeros(Float64, p, p)
        _r_tier_present(fit, :unit) && (acc .+= _r_tier_total(fit, :unit))
        _r_tier_present(fit, :unit_obs) && (acc .+= _r_tier_total(fit, :unit_obs))
        acc
    end
    has_phy = (fit.model.K_phy > 0) || fit.model.has_phy_unique
    if has_phy
        Ω = Ω .+ _omega_phy_block(fit, Σ_phy)
    end
    return Matrix(Ω)
end

# ---------------------------------------------------------------------------
# Still blocked (no stub — see docs/dev-log/core070/extractors-slice-notes.md
# for the full accounting):
#   * extract_residual_split for a GllvmFit and for the non-Gaussian families:
#     needs the per-family link-residual bank wired to an explicit OLRE fit tag;
#     only the Gaussian TwoLevelFit method exists (see its docstring).
#   * extract_coevolution_modules — needs a module/eigen-decomposition of Γ
#     that no coevolution fit type currently computes.
#   * getREsd — needs TMB-sdreport-style marginal SDs of the random effects
#     from the joint precision; no such accessor exists in GLLVModels.jl yet (it
#     is Hessian/SE machinery, i.e. Cluster 2 territory, not a point readout).
# ---------------------------------------------------------------------------
