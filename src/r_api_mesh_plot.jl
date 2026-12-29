struct _MeshFigure
    mesh::GllvmTMBMesh
    limits::NTuple{2,Tuple{Float64,Float64}}
    labels::NTuple{2,String}
    axes::Bool
    lwd::Float64
end

function _mesh_plot_limits(limits, nodes, axis)
    limits === nothing && return extrema(@view nodes[:, axis])
    limits isa Union{Tuple,AbstractVector} && length(limits) == 2 &&
        all(x -> x isa Real && isfinite(x), limits) && first(limits) < last(limits) ||
        throw(ArgumentError("Mesh plot limits must be two finite coordinates in increasing order."))
    return (Float64(first(limits)), Float64(last(limits)))
end

"""
    plot(mesh::GllvmTMBMesh; xlim=nothing, ylim=nothing, axes=false,
         xlab="", ylab="", lwd=1)

Draw a mesh produced by [`make_mesh`](@ref) as an SVG figure. The plot
uses equal scales for the two coordinates, shows each mesh edge and
overlays the measured locations. K-means centres are drawn when the mesh
stores them. Use `axes=true` to label the coordinate scales, and pass
`xlim` or `ylim` to select a view of the mesh.
"""
function plot(mesh::GllvmTMBMesh; xlim=nothing, ylim=nothing, axes=false,
              xlab="", ylab="", lwd=1)
    _plot_flag("plot", :axes, axes)
    xlab isa AbstractString && ylab isa AbstractString ||
        throw(ArgumentError("Mesh plot axis labels must be strings."))
    lwd isa Real && !(lwd isa Bool) && isfinite(lwd) && lwd > 0 ||
        throw(ArgumentError("Mesh plot lwd must be a positive finite number."))
    isempty(mesh.tris) && throw(ArgumentError("The mesh has no triangles to draw."))
    limits = (_mesh_plot_limits(xlim, mesh.nodes, 1), _mesh_plot_limits(ylim, mesh.nodes, 2))
    return _MeshFigure(mesh, limits, (String(xlab), String(ylab)), axes, Float64(lwd))
end

Base.show(io::IO, figure::_MeshFigure) =
    print(io, "Spatial mesh with ", size(figure.mesh.tris, 1), " triangles (SVG)")

function Base.show(io::IO, ::MIME"image/svg+xml", figure::_MeshFigure)
    mesh = figure.mesh
    width, height = 500, 400
    (xmin, xmax), (ymin, ymax) = figure.limits
    dx, dy = xmax - xmin, ymax - ymin
    scale = 0.94 * min(width / dx, height / dy)
    sx(x) = width / 2 + (x - (xmin + dx / 2)) * scale
    sy(y) = height / 2 - (y - (ymin + dy / 2)) * scale
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 620 515" role="img" aria-label="Spatial mesh">
      <rect width="620" height="515" fill="white"/>
      <g font-family="sans-serif" fill="#172632">
      <text x="70" y="33" font-size="20">Spatial mesh</text>
      <text x="70" y="53" font-size="12">Hollow points: observations$(mesh.loc_centers === nothing ? "" : " · Red points: centres")</text>
      </g>
      <svg x="70" y="65" width="$width" height="$height" viewBox="0 0 $width $height" overflow="hidden">""")
    incidence = Dict{Tuple{Int,Int},Int}()
    for (a, b, c) in eachrow(mesh.tris), edge in ((a, b), (b, c), (c, a))
        key = minmax(edge...)
        incidence[key] = get(incidence, key, 0) + 1
    end
    for ((i, j), count) in sort!(collect(incidence); by=first)
        x1, y1 = sx(mesh.nodes[i, 1]), sy(mesh.nodes[i, 2])
        x2, y2 = sx(mesh.nodes[j, 1]), sy(mesh.nodes[j, 2])
        boundary = count == 1
        colour = boundary ? "#29323A" : "#777F86"
        thickness = boundary ? 1.5 * figure.lwd : figure.lwd
        println(io, """<line class="mesh-edge" data-i="$i" data-j="$j" x1="$x1" y1="$y1" x2="$x2" y2="$y2" data-boundary="$boundary" stroke="$colour" stroke-width="$thickness"/>""")
    end
    point_sets = mesh.loc_centers === nothing ? ((mesh.loc_xy, "observation", "white"),) :
        ((mesh.loc_xy, "observation", "white"), (mesh.loc_centers, "centre", "#A52930"))
    for (locations, kind, fill) in point_sets
        for (i, (x, y)) in enumerate(eachrow(locations))
            println(io, """<circle class="mesh-$kind" data-row="$i" data-x="$x" data-y="$y" cx="$(sx(x))" cy="$(sy(y))" r="2.7" fill="$fill" stroke="#202831"/>""")
        end
    end
    println(io, "</svg>")
    if figure.axes
        for x in range(xmin, xmax; length=5)
            println(io, """<text x="$(70+sx(x))" y="480" font-size="11" text-anchor="middle">$(@sprintf("%.4g", x))</text>""")
        end
        for y in range(ymin, ymax; length=5)
            println(io, """<text x="63" y="$(65+sy(y))" font-size="11" text-anchor="end" dominant-baseline="middle">$(@sprintf("%.4g", y))</text>""")
        end
    end
    xlab, ylab = _xml_label.(figure.labels)
    println(io, """<text x="320" y="501" font-size="12" text-anchor="middle">$xlab</text>
      <text transform="translate(19 265) rotate(-90)" font-size="12" text-anchor="middle">$ylab</text>
      </svg>""")
end
