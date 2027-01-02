# Deprecated gllvmTMB formula keywords and legacy extractors (parity lane miss_VP_gr).
#
# Mirrors gllvmTMB's scan_for_deprecated / deprecated_map (R/brms-sugar.R).
# `gr` and `spde` stay unexported (bare generic names); `VP` is exported. `spatial_indep`
# is not defined here; #1674 owns that fitter. Markers warn once per session;
# fit wrappers call the canonical fitters.

const _DEPRECATION_WARNED = Dict{Symbol, Bool}()

function _warn_deprecated_keyword(old::Symbol, new_name::Symbol, new_call::String; see::Union{Nothing, Symbol} = nothing)
    if !get(_DEPRECATION_WARNED, old, false)
        _DEPRECATION_WARNED[old] = true
        see_msg = see === nothing ? "" : " See ?$(see)."
        @warn "Formula keyword $old is a deprecated alias; use $new_name for new code. " *
              "Equivalent: $new_call.$see_msg" maxlog = 1
    end
    return nothing
end

"""
    PhyloLatentKeyword

EXPERIMENTAL: internal marker for a [`phylo_latent`](@ref) formula term. Returned by
[`phylo_latent`](@ref) and by the deprecated alias [`phylo_rr`](@ref).
"""
struct PhyloLatentKeyword
    species::Symbol
    d::Int
end

"""
    phylo_latent(species::Symbol; d::Integer = 1) -> PhyloLatentKeyword

EXPERIMENTAL: formula marker for gllvmTMB's `phylo_latent(species, d = K)`. The actual fit
uses [`fit_phylo_latent_gllvm`](@ref) with `tree` / `vcv` supplied separately,
matching the R convention.
"""
phylo_latent(species::Symbol; d::Integer = 1) = PhyloLatentKeyword(species, Int(d))

"""
    phylo_rr(species::Symbol; d::Integer = 1) -> PhyloLatentKeyword

EXPERIMENTAL: deprecated alias of [`phylo_latent`](@ref), mirroring gllvmTMB's `phylo_rr()`.
Emits a one-shot deprecation warning and returns the same marker as
`phylo_latent(species; d = d)`.
"""
function phylo_rr(species::Symbol; d::Integer = 1)
    d_int = Int(d)
    _warn_deprecated_keyword(
        :phylo_rr, :phylo_latent,
        "phylo_latent($species, d = $d_int)",
        see = :phylo_latent)
    return phylo_latent(species; d = d_int)
end

"""
    fit_phylo_latent_keyword(Y, species, kw::PhyloLatentKeyword; kwargs...) -> PrecisionMultivariateFit

EXPERIMENTAL: fit using a [`PhyloLatentKeyword`](@ref) marker (from [`phylo_latent`](@ref) or
[`phylo_rr`](@ref)).
"""
function fit_phylo_latent_keyword(Y, species, kw::PhyloLatentKeyword; kwargs...)
    return fit_phylo_latent_gllvm(Y, species; d = kw.d, kwargs...)
end

"""
    GrKeyword

EXPERIMENTAL: marker for a proportional phylogenetic / known-covariance term (`propto` engine
in R). Returned by the deprecated `gr`.
"""
struct GrKeyword
    group::Symbol
    common::Bool
end

"""
    gr(group::Symbol; cov = nothing) -> GrKeyword

Deprecated formula marker mirroring gllvmTMB's `gr(group, cov = NULL)`, which
desugars to `propto` / [`phylo_indep`](@ref) with `common = true`. The matrix
enters via the `K` argument to [`fit_kernel_indep_gllvm`](@ref) or the
top-level phylo covariance, as in R's `phylo_vcv` convention.

**Experimental.**
"""
function gr(group::Symbol; cov = nothing)
    _warn_deprecated_keyword(
        :gr, :phylo_indep,
        "phylo_indep(0 + trait | $group, common = true)",
        see = :phylo_indep)
    return GrKeyword(group, true)
end

"""
    phylo_indep(group::Symbol; common::Bool = false) -> GrKeyword

EXPERIMENTAL: documentary formula marker for gllvmTMB's `phylo_indep(0 + trait | species,
common = TRUE)` on the dense supplied-kernel route. `common = true` matches
the unexported `gr`.
"""
phylo_indep(group::Symbol; common::Bool = false) = GrKeyword(group, common)

"""
    fit_gr_keyword(Y, K, groups, kw::GrKeyword; kwargs...) -> GaussianSourcesFit

EXPERIMENTAL: fit the estimand behind `gr` / [`phylo_indep`](@ref) on fixed matrix `K`
with the marker's `common` flag.
"""
function fit_gr_keyword(Y, K, groups, kw::GrKeyword; kwargs...)
    return fit_kernel_indep_gllvm(Y, K, groups; common = kw.common, kwargs...)
end

"""
    SpatialIndepKeyword

Unexported marker returned by the deprecated `spde` alias. The fitting function
`spatial_indep` is not defined in this slice.
"""
struct SpatialIndepKeyword
    legacy_spde::Bool
end

"""
    spde(coords, trait) -> SpatialIndepKeyword

Deprecated alias mirroring gllvmTMB's documentation stub `spde(coords, trait)`.
Emits a one-shot warning and returns [`SpatialIndepKeyword`](@ref). The fitting
function `spatial_indep` is not defined here.

**Experimental.**
"""
function spde(coords, trait)
    _warn_deprecated_keyword(
        :spde, :spatial_indep,
        "spatial_indep(0 + trait | coords)",
        see = :spatial_indep)
    return SpatialIndepKeyword(true)
end

function _variance_share_matrix(p::Int, components::Vector{Pair{String, Vector{Float64}}})
    isempty(components) && return Matrix{Float64}(undef, p, 0)
    M = hcat((c.second for c in components)...)
    rowtot = vec(sum(M; dims = 2))
    shares = similar(M)
    @inbounds for i in 1:p
        t = rowtot[i]
        if isfinite(t) && t > 0
            shares[i, :] .= M[i, :] ./ t
        else
            shares[i, :] .= NaN
        end
    end
    return shares
end

"""
    VP(fit::GllvmFit) -> Matrix{Float64}

Variance-partition matrix for a fitted Gaussian GLLVM ([`GllvmFit`](@ref)),
mirroring `gllvmTMB::VP()`. Returns a `p × n_components` matrix of per-trait
variance shares in R `gllvmTMB::VP()`'s component order over whichever
components are active in the fit:

  1. `rr_B` — unit-tier reduced-rank variance `diag(Λ Λᵀ)` when `fit.model.K > 0`.
  2. `diag_B` — unit-tier diagonal variance `σ²_B` when `fit.model.has_diag`.
  3. `rr_W` — within-unit reduced-rank variance `diag(Λ_W Λ_Wᵀ)` when `fit.model.K_W > 0`.
  4. `diag_W` — within-unit diagonal variance `σ²_W` when `fit.model.has_diag` and `σ²_W` is stored.
  5. `phylo_rr` — phylogenetic reduced-rank variance `diag(Λ_phy Λ_phyᵀ)` when `fit.model.K_phy > 0`.
  6. `phylo_diag` — phylogenetic unique variance `σ_phy .^ 2` when `fit.model.has_phy_unique`.
  7. `residual` — shared Gaussian observation variance `σ_eps^2` when `σ_eps^2 > 0`.

Each row sums to `1` over the active components; any trait row whose total
variance is non-positive or non-finite is filled with `NaN`. Throws an
`ArgumentError` if no variance components are active.

With `has_diag = true`, [`fit_gaussian_gllvm`](@ref) fits both `σ²_B` and `σ²_W`;
including both `diag_B` and `diag_W` keeps the total denominator equal to
`diag(sigma_y_site(fit))` on non-phylogenetic fits so that the `rr_B` column
matches [`extract_proportions`](@ref). See also [`extract_proportions`](@ref)
and [`VP(::TwoLevelFit)`](@ref).
"""
function VP(fit::GllvmFit)
    m = fit.model
    p = m.p
    pars = fit.pars
    components = Pair{String, Vector{Float64}}[]
    if m.K > 0 && pars.Λ !== nothing && size(pars.Λ, 2) > 0
        push!(components, "rr_B" => Float64.(vec(sum(abs2, pars.Λ; dims = 2))))
    end
    if m.has_diag && pars.σ²_B !== nothing
        push!(components, "diag_B" => Vector{Float64}(pars.σ²_B))
    end
    if m.K_W > 0 && pars.Λ_W !== nothing && size(pars.Λ_W, 2) > 0
        push!(components, "rr_W" => Float64.(vec(sum(abs2, pars.Λ_W; dims = 2))))
    end
    if m.has_diag && pars.σ²_W !== nothing
        push!(components, "diag_W" => Vector{Float64}(pars.σ²_W))
    end
    if m.K_phy > 0 && pars.Λ_phy !== nothing && size(pars.Λ_phy, 2) > 0
        push!(components, "phylo_rr" => Float64.(vec(sum(abs2, pars.Λ_phy; dims = 2))))
    end
    if m.has_phy_unique && pars.σ_phy !== nothing
        push!(components, "phylo_diag" => abs2.(Vector{Float64}(pars.σ_phy)))
    end
    σ²_eps = Float64(pars.σ_eps)^2
    if σ²_eps > 0
        push!(components, "residual" => fill(σ²_eps, p))
    end
    isempty(components) && throw(ArgumentError("VP(): no identifiable variance components in this fit."))
    return _variance_share_matrix(p, components)
end

"""
    VP(fit::TwoLevelFit) -> Matrix{Float64}

Legacy variance-partition matrix for a two-level Gaussian fit, mirroring
gllvmTMB's `VP()` column naming (`rr_B`, `diag_B`, `rr_W`, `diag_W`) on the
loadings and diagonal tiers. Each row sums to one over active components.

For the full component vocabulary on multivariate `gllvmTMB` fits, R's
`VP()` remains the reference; use [`extract_proportions`](@ref) for the
canonical proportion table on [`GllvmFit`](@ref) / [`TwoLevelFit`](@ref).

**Experimental.**
"""
function VP(fit::TwoLevelFit)
    p = size(fit.Λ_B, 1)
    components = Pair{String, Vector{Float64}}[]
    rr_B = vec(sum(abs2, fit.Λ_B; dims = 2))
    any(>(0), rr_B) && push!(components, "rr_B" => rr_B)
    any(>(0), fit.σ²_B) && push!(components, "diag_B" => Vector{Float64}(fit.σ²_B))
    rr_W = vec(sum(abs2, fit.Λ_W; dims = 2))
    any(>(0), rr_W) && push!(components, "rr_W" => rr_W)
    any(>(0), fit.σ²_W) && push!(components, "diag_W" => Vector{Float64}(fit.σ²_W))
    isempty(components) && throw(ArgumentError("VP(): no identifiable variance components in this fit."))
    return _variance_share_matrix(p, components)
end

function VP(fit)
    throw(ArgumentError(
        "VP() is implemented for GllvmFit and TwoLevelFit; got $(typeof(fit)). " *
        "Use extract_proportions(fit) for proportion tables on other fit types."))
end