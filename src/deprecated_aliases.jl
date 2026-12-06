# Deprecated gllvmTMB formula keywords and legacy extractors (parity lane miss_VP_gr).
#
# Mirrors gllvmTMB's scan_for_deprecated / deprecated_map (R/brms-sugar.R) and
# exported marker stubs (phylo_rr, gr, spde) plus VP() for two-level Gaussian
# fits. Markers warn once per session; fit wrappers call the canonical fitters.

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

Internal marker for a [`phylo_latent`](@ref) formula term. Returned by
[`phylo_latent`](@ref) and by the deprecated alias [`phylo_rr`](@ref).

**Experimental.**
"""
struct PhyloLatentKeyword
    species::Symbol
    d::Int
end

"""
    phylo_latent(species::Symbol; d::Integer = 1) -> PhyloLatentKeyword

Formula marker for gllvmTMB's `phylo_latent(species, d = K)`. The actual fit
uses [`fit_phylo_latent_gllvm`](@ref) with `tree` / `vcv` supplied separately,
matching the R convention.

**Experimental.**
"""
phylo_latent(species::Symbol; d::Integer = 1) = PhyloLatentKeyword(species, Int(d))

"""
    phylo_rr(species::Symbol; d::Integer = 1) -> PhyloLatentKeyword

Deprecated alias of [`phylo_latent`](@ref), mirroring gllvmTMB's `phylo_rr()`.
Emits a one-shot deprecation warning and returns the same marker as
`phylo_latent(species; d = d)`.

**Experimental.**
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

Fit using a [`PhyloLatentKeyword`](@ref) marker (from [`phylo_latent`](@ref) or
[`phylo_rr`](@ref)).

**Experimental.**
"""
function fit_phylo_latent_keyword(Y, species, kw::PhyloLatentKeyword; kwargs...)
    return fit_phylo_latent_gllvm(Y, species; d = kw.d, kwargs...)
end

"""
    GrKeyword

Marker for a proportional phylogenetic / known-covariance term (`propto` engine
in R). Returned by the deprecated [`gr`](@ref).

**Experimental.**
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

Documentary formula marker for gllvmTMB's `phylo_indep(0 + trait | species,
common = TRUE)` on the dense supplied-kernel route. `common = true` matches
[`gr`](@ref).

**Experimental.**
"""
phylo_indep(group::Symbol; common::Bool = false) = GrKeyword(group, common)

"""
    fit_gr_keyword(Y, K, groups, kw::GrKeyword; kwargs...) -> GaussianSourcesFit

Fit the estimand behind [`gr`](@ref) / [`phylo_indep`](@ref) on fixed matrix `K`
with the marker's `common` flag.

**Experimental.**
"""
function fit_gr_keyword(Y, K, groups, kw::GrKeyword; kwargs...)
    return fit_kernel_indep_gllvm(Y, K, groups; common = kw.common, kwargs...)
end

"""
    SpatialIndepKeyword

Marker for gllvmTMB's `spatial_indep(0 + trait | coords)` and the deprecated
[`spde`](@ref) alias.

**Experimental.**
"""
struct SpatialIndepKeyword
    legacy_spde::Bool
end

"""
    spatial_indep(;) -> SpatialIndepKeyword

Documentary marker for `spatial_indep(0 + trait | coords)` (formula token only).

**Experimental.**
"""
spatial_indep(;) = SpatialIndepKeyword(false)

"""
    spde(coords, trait) -> SpatialIndepKeyword

Deprecated alias of [`spatial_indep`](@ref), mirroring gllvmTMB's documentation
stub `spde(coords, trait)`. Emits a one-shot warning; returns the same marker
kind as [`spatial_indep`](@ref).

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
        "VP() is implemented for TwoLevelFit in this slice; got $(typeof(fit)). " *
        "Use extract_proportions(fit) for proportion tables on other fit types."))
end