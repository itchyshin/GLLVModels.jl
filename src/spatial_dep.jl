# spatial × dep — deprecated Arc 0 fail-loud stub.
#
# Twin estimand (Identity 2026-09-14; pin gllvmTMB spatial_dep roxygen b4d5fee6):
# full unstructured cross-trait covariance on the SPDE field (mesh required).
# The working name is `spatial_dep` in spatial_modes.jl, which calls
# `fit_spde_latent_gllvm` at K = p. This file keeps the old arities and still
# throws; it only adds a Base.depwarn pointing at spatial_dep.

const _FIT_SPATIAL_DEP_GLLVM_DEPRECATION =
    "fit_spatial_dep_gllvm is deprecated: use spatial_dep(Y, nodes, tris, locs) " *
    "or a quoted spatial_dep(0 + trait | coords) term. This stub still throws ArgumentError."

function _depwarn_fit_spatial_dep_gllvm()
    Base.depwarn(_FIT_SPATIAL_DEP_GLLVM_DEPRECATION, :fit_spatial_dep_gllvm)
end

"""
    fit_spatial_dep_gllvm(Y; kwargs...)
    fit_spatial_dep_gllvm(Y, coords; kwargs...)

Deprecated: use [`spatial_dep`](@ref)`(Y, nodes, tris, locs)`. This stub still
throws `ArgumentError` on `(Y)` and `(Y, coords)`. It does not take a mesh.

Do not use dense [`spatial_cov`](@ref) on trait coordinates as a stand-in for
[`spatial_dep`](@ref). The working full-rank fit is [`spatial_dep`](@ref), which
calls [`fit_spde_latent_gllvm`](@ref) with `K` equal to the number of traits.
For a single Gaussian SPDE field, see [`fit_spde_gaussian`](@ref).

No `@formula` `spatial_dep()` syntax is available yet. Pass a quoted term to
[`spatial_dep`](@ref).
"""
function fit_spatial_dep_gllvm(Y::AbstractMatrix; kwargs...)
    _depwarn_fit_spatial_dep_gllvm()
    p, n = size(Y)
    _spatial_dep_arc0_not_implemented(p, n, :matrix)
end

function fit_spatial_dep_gllvm(Y::AbstractMatrix, coords::AbstractMatrix; kwargs...)
    _depwarn_fit_spatial_dep_gllvm()
    p, n = size(Y)
    size(coords, 1) == p ||
        throw(ArgumentError(
            "fit_spatial_dep_gllvm: coords must have one row per trait (p = $p); " *
            "got $(size(coords))"))
    _spatial_dep_arc0_not_implemented(p, n, :coords)
end

function _spatial_dep_arc0_not_implemented(p::Int, n::Int, _variant::Symbol)
    throw(ArgumentError(
        "fit_spatial_dep_gllvm: spatial × dep is not implemented yet " *
        "(p = $p traits, n = $n sites). The twin route needs " *
        "spatial_dep(0 + trait | coords, mesh = mesh) with an SPDE mesh and " *
        "projected site-level precision — not a dense trait-kernel Σ_phy shortcut."))
end
