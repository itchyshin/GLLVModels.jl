# Geometry from #2110 at cf3052690 and gllvmTMB R/plot.R at 217a2e6b.
# The order-two Matérn practical range in two dimensions is sqrt(8)/κ.

const _ANISO_FITS = Union{SPDELatentFit, SPDEIndepFit}

function _aniso_geometry(fit, fname::AbstractString, axes)
    if fit isa _SpatialGaussianFormulaFit
        axes = something(axes, fit.xy_cols)
        fit = fit.fit
    end
    fit isa _ANISO_FITS || throw(ArgumentError(
        "$fname: `fit` must be an `SPDELatentFit` or `SPDEIndepFit` (a fitted spatial field); " *
        "got $(typeof(fit))"))
    fit.α == 2 || throw(ArgumentError(
        "$fname: the practical range sqrt(8) / κ needs an α = 2 SPDE field; this fit has α = $(fit.α)"))
    κ = fit.κ
    (isfinite(κ) && κ > 0) || throw(ArgumentError(
        "$fname: the fit does not hold one finite positive κ (got $κ); check that it converged"))
    axes = something(axes, ("x", "y"))
    axes isa Union{AbstractVector,Tuple} && length(axes) == 2 &&
        all(axis -> axis isa Union{AbstractString,Symbol}, axes) || throw(ArgumentError(
        "$fname: `axes` must name the two coordinate columns; got $(repr(axes))"))
    ax, ay = String(axes[1]), String(axes[2])
    range = sqrt(8) / κ
    isfinite(range) || throw(ArgumentError("$fname: the fitted practical range must be finite."))
    by = 2π / 360
    return [(x = range * cos(t), y = range * sin(t), theta = t, range = range, kappa = κ,
             axis_x = ax, axis_y = ay, anisotropy_estimated = false,
             model_assumption = "isotropic (H = I)")
            for t in ((0:360) .* by)]
end

struct _IsotropicRangeFigure{D}
    data::D
    range::Float64
    kappa::Float64
    H::Matrix{Float64}
    anisotropy_estimated::Bool
    base_style::Bool
end

function _isotropic_range_figure(data, base_style)
    return _IsotropicRangeFigure(data, first(data).range, first(data).kappa,
                                 Matrix{Float64}(I, 2, 2), false, base_style)
end

"""
    plot_anisotropy(fit; return_data = false, axes = nothing)

Draw the fitted practical range `sqrt(8) / κ` of an order-two spatial field.
Both axes have equal scale, reflecting the fitted isotropic `H = I` assumption.

For an ordinary spatial formula fit the axis names come from the fitted
mesh. Matrix fits use `x` and `y`; use `axes = (:lon, :lat)` to supply names.
Use `return_data = true` to return the 361 vertices and fitted range as rows.
"""
function plot_anisotropy(fit; return_data=false, axes=nothing)
    return_data isa Bool ||
        throw(ArgumentError("plot_anisotropy: return_data must be one logical value."))
    data = _aniso_geometry(fit, "plot_anisotropy", axes)
    return return_data ? data : _isotropic_range_figure(data, false)
end

"""
    plot_anisotropy2(fit; model = 1, axes = nothing)

Draw the fitted isotropic practical range with dashed zero guides.
The SVG figure exposes the geometry as `data`, the fitted `range` and
`kappa`, the identity matrix `H`, and `anisotropy_estimated = false`.
The fit has one shared spatial range, so `model` must be numeric and equal to one.
"""
function plot_anisotropy2(fit; model=1, axes=nothing)
    model isa Real && !(model isa Bool) && isfinite(model) && model == 1 ||
        throw(ArgumentError("plot_anisotropy2: model must be 1."))
    return _isotropic_range_figure(_aniso_geometry(fit, "plot_anisotropy2", axes), true)
end

function Base.show(io::IO, ::MIME"text/plain", figure::_IsotropicRangeFigure)
    print(io, "Isotropic spatial range ", Printf.@sprintf("%.4g", figure.range))
end

function Base.show(io::IO, ::MIME"image/svg+xml", figure::_IsotropicRangeFigure)
    width, height = 692, 454
    cx, cy, radius = 266, 247, 132
    dx(x) = cx + radius * (x / figure.range)
    dy(y) = cy - radius * (y / figure.range)
    row = first(figure.data)
    points = join(("$(dx(r.x)),$(dy(r.y))" for r in figure.data), " ")
    stroke = figure.base_style ? "#334155" : "#0072B2"
    dash = figure.base_style ? "3 4" : "none"
    range_label = Printf.@sprintf("%.4g", figure.range)
    kappa_label = Printf.@sprintf("%.4g", figure.kappa)
    println(io, """
    <svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height"
      viewBox="0 0 $width $height" role="img" aria-label="Isotropic spatial range">
      <title>Isotropic spatial range</title>
      <rect width="$width" height="$height" fill="white"/>
      <g fill="#162437" font-family="system-ui, sans-serif" font-size="13">
      <text x="32" y="36" font-size="23" font-weight="650">Isotropic spatial range</text>
      <text x="33" y="60" fill="#475569">Equal coordinate scales · one fitted range in every direction</text>
      <g class="anisotropy-panel" data-origin-x="$cx" data-origin-y="$cy" data-radius="$radius">
        <rect x="112" y="93" width="308" height="308" rx="5" fill="#F8FAFC" stroke="#DCE5EE"/>""")
    for i in (-1, -0.5, 0.5, 1)
        x, y = cx + radius * i, cy - radius * i
        println(io, """<path d="M$x 93 V401 M112 $y H420" fill="none" stroke="#DCE5EE"/>""")
    end
    println(io, """
        <line class="anisotropy-zero-x" x1="$cx" x2="$cx" y1="93" y2="401" stroke="#8DA2B6" stroke-dasharray="$dash"/>
        <line class="anisotropy-zero-y" x1="112" x2="420" y1="$cy" y2="$cy" stroke="#8DA2B6" stroke-dasharray="$dash"/>
        <polyline class="anisotropy-range" points="$points" fill="#0072B2" fill-opacity="0.04" stroke="$stroke" stroke-width="2.3"/>
      </g>""")
    for value in (-figure.range, 0.0, figure.range)
        text = Printf.@sprintf("%.3g", value)
        println(io, """<text x="$(dx(value))" y="419" text-anchor="middle" fill="#475569">$text</text>
          <text x="101" y="$(dy(value))" text-anchor="end" dominant-baseline="middle" fill="#475569">$text</text>""")
    end
    println(io, """
      <text class="anisotropy-x-label" x="$cx" y="442" text-anchor="middle">$(_xml_label(row.axis_x))</text>
      <text class="anisotropy-y-label" x="51" y="$cy" text-anchor="middle" transform="rotate(-90 51 $cy)">$(_xml_label(row.axis_y))</text>
      <line x1="462" x2="462" y1="109" y2="356" stroke="#DCE5EE"/>
      <text x="483" y="124" fill="#475569">Practical range</text>
      <text x="482" y="159" font-size="29" font-weight="650">$range_label</text>
      <text x="483" y="188" fill="#475569">κ = $kappa_label</text>
      <line x1="483" x2="507" y1="231" y2="231" stroke="$stroke" stroke-width="2.3"/>
      <text x="518" y="235">Fitted range</text>
      <text x="483" y="294" fill="#475569">Model assumption: H = I</text>
      <text x="483" y="317" fill="#475569">Anisotropy is not estimated.</text>
      </g>
    </svg>""")
end
