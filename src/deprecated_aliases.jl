# Deprecated gllvmTMB formula keywords and legacy extractors (parity lane miss_VP_gr).
#
# Mirrors gllvmTMB's scan_for_deprecated / deprecated_map (R/brms-sugar.R).
# `gr`, `spde`, and `VP` stay unexported (bare generic names). `spatial_indep`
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

EXPERIMENTAL: marker for the matrix-first `fit_gr_keyword` workflow.
For a formula fit, write `phylo_indep(0 + response | cluster, vcv = V)`
in a quoted [`gllvm`](@ref) formula, or `phylo_indep(1 | cluster, vcv = V)`
with wide data. Supply the named provider through `kernel_env`, with
`kernel_labels` in matrix order. `A` is another covariance spelling and
`Ainv` supplies a precision. Use `common = true` for one shared variance
and a fixed `rho` in `[0, 1]` for off-diagonal attenuation.
For `tree = tree`, bind an ultrametric Newick string in `kernel_env`.
See the [paired tree example](@ref phylo-intercept-tree).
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
    VP(fit::TwoLevelFit) -> Matrix{Float64}

Legacy variance-partition matrix for a two-level Gaussian fit, mirroring
gllvmTMB's `VP()` column naming (`rr_B`, `diag_B`, `rr_W`, `diag_W`) on the
loadings and diagonal tiers. Each row sums to one over active components.

For the full component vocabulary on multivariate `gllvmTMB` fits, R's
`VP()` remains the reference; use [`extract_proportions`](@ref) for the
canonical proportion table on Gaussian fits.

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

"""
    VP(fit::GllvmFit) -> Matrix{Float64}

Per-trait variance shares for a single unit-level Gaussian fit. Columns are
`rr_B` and `residual` when the fit uses a shared residual SD. When
`has_diag = true`, columns are `rr_B` and `diag_B`, with `diag_B` including
all diagonal terms. These terms are identified jointly because each column of
the response represents a single observation of one unit. The latent rank
must permit the shared and diagonal components to be identified.

Use replicated observations and `VP(::TwoLevelFit)` to estimate separate unit
and observation tiers. A `GllvmFit` with within-unit axes cannot identify that
split. Phylogenetic axes and phylogenetic unique terms require their own VP
method.

**Experimental.**
"""
function VP(fit::GllvmFit)
    m = fit.model
    m.K_W == 0 || throw(ArgumentError(
        "VP: unit and within-unit variance shares require replicated observations. Use fit_twolevel_gaussian."))
    m.K_phy == 0 && !m.has_phy_unique || throw(ArgumentError(
        "VP: this GllvmFit method requires a single unit tier without phylogenetic terms."))
    m.K < m.p || throw(ArgumentError(
        "VP: a full-rank latent block and the residual variance are not separately identified."))
    (!m.has_diag || _ledermann_pervar_k_admissible(m.p, m.K)) || throw(ArgumentError(
        "VP: the latent rank is too large to identify the shared and diagonal variance shares."))
    shared = vec(sum(abs2, fit.pars.Λ; dims = 2))
    diagonal = fill(abs2(fit.pars.σ_eps), m.p)
    components = ["rr_B" => shared]
    if m.has_diag
        for variances in (fit.pars.σ²_B, fit.pars.σ²_W)
            isnothing(variances) || (diagonal .+= variances)
        end
        push!(components, "diag_B" => diagonal)
    else
        push!(components, "residual" => diagonal)
    end
    return _variance_share_matrix(m.p, components)
end

function VP(fit)
    throw(ArgumentError(
        "VP() supports GllvmFit and TwoLevelFit; got $(typeof(fit)). " *
        "Use extract_proportions(fit) for proportion tables on other fit types."))
end