# plot_data_anisotropy.jl -- data twins of gllvmTMB's `plot_anisotropy()` and
# `plot_anisotropy2()` (R/plot.R).
#
# gllvmTMB fits isotropic SPDE fields, so both R helpers draw a circle whose
# radius is the practical range sqrt(8) / kappa (H = I). `plot_anisotropy(fit,
# return_data = TRUE)` returns that geometry as a data frame; `plot_anisotropy2()`
# draws it with base graphics and invisibly returns a list. GLLVModels.jl has no
# plotting dependency (see `ordiplot`), so the twins return the data only.
#
# sqrt(8) / kappa is the practical range for smoothness nu = alpha - d/2 = 1, so
# only alpha = 2 fits on a 2-D mesh are accepted.

const _ANISO_FITS = Union{SPDELatentFit, SPDEIndepFit}

function _aniso_geometry(fit, fname::AbstractString, axes)
    fit isa _ANISO_FITS || throw(ArgumentError(
        "$fname: `fit` must be an `SPDELatentFit` or `SPDEIndepFit` (a fitted spatial field); " *
        "got $(typeof(fit))"))
    fit.α == 2 || throw(ArgumentError(
        "$fname: the practical range sqrt(8) / κ needs an α = 2 SPDE field; this fit has α = $(fit.α)"))
    κ = fit.κ
    (isfinite(κ) && κ > 0) || throw(ArgumentError(
        "$fname: the fit does not hold one finite positive κ (got $κ); check that it converged"))
    (length(axes) == 2) || throw(ArgumentError(
        "$fname: `axes` must name the two coordinate columns; got $(repr(axes))"))
    ax, ay = String(axes[1]), String(axes[2])
    range = sqrt(8) / κ
    by = 2π / 360
    return [(x = range * cos(t), y = range * sin(t), theta = t, range = range, kappa = κ,
             axis_x = ax, axis_y = ay, anisotropy_estimated = false,
             model_assumption = "isotropic (H = I)")
            for t in ((0:360) .* by)]
end

"""
    plot_anisotropy(fit; return_data = true, axes = ("x", "y")) -> Vector{NamedTuple}

!!! warning "Experimental"
    This export is experimental.

The isotropic-range geometry behind gllvmTMB's `plot_anisotropy()`, returned as
data (R's `return_data = TRUE`); no figure is drawn. The fitted SPDE fields are
isotropic (`H = I`), so the geometry is a circle of radius equal to the practical
range `sqrt(8) / κ`. It does not estimate or diagnose directional anisotropy.

`fit` is an [`SPDELatentFit`](@ref) (from [`fit_spde_latent_gllvm`](@ref),
[`spatial_latent`](@ref) or [`spatial_dep`](@ref)) or an [`SPDEIndepFit`](@ref)
(from [`spatial_indep`](@ref) or [`spatial_scalar`](@ref)) fitted with `α = 2`.
`axes` gives the coordinate column names reported in `axis_x` / `axis_y` (R
reads them from the mesh, defaulting to `"x"`, `"y"`).

Returns 361 rows, one per angle `theta` from `0` to `2π`, with the columns
`x, y, theta, range, kappa, axis_x, axis_y, anisotropy_estimated` (always
`false`) and `model_assumption` (`"isotropic (H = I)"`).

`return_data = false` throws an `ArgumentError`: drawing is left to the caller.
`SPDEGaussianFit` is not accepted because it does not record `α`.
"""
function plot_anisotropy(fit; return_data::Bool = true, axes = ("x", "y"))
    return_data || throw(ArgumentError(
        "plot_anisotropy: GLLVModels.jl draws no figures; use `return_data = true` and plot " *
        "the returned x and y columns with any backend"))
    return _aniso_geometry(fit, "plot_anisotropy", axes)
end

"""
    plot_anisotropy2(fit; model = 1, axes = ("x", "y"))
        -> (data, range, kappa, H, anisotropy_estimated)

!!! warning "Experimental"
    This export is experimental.

The list gllvmTMB's `plot_anisotropy2()` returns invisibly after drawing: the
[`plot_anisotropy`](@ref) geometry as `data`, the practical `range = sqrt(8) / κ`,
`kappa`, `H` (the 2 x 2 identity) and `anisotropy_estimated = false`. No figure
is drawn. `model` must be `1`: the fit has one shared spatial range.
"""
function plot_anisotropy2(fit; model = 1, axes = ("x", "y"))
    (model isa Real && isfinite(model) && model == 1) || throw(ArgumentError(
        "plot_anisotropy2: `model` must be 1; the fit has one shared spatial range parameter"))
    data = _aniso_geometry(fit, "plot_anisotropy2", axes)
    return (data = data, range = data[1].range, kappa = data[1].kappa,
            H = Matrix{Float64}(I, 2, 2), anisotropy_estimated = false)
end
