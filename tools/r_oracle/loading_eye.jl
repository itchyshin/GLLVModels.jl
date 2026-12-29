using DelimitedFiles, GLLVModels, Statistics, StatsModels, Test
out, input, oracle = ARGS
@assert Sys.which("R") === nothing && Sys.which("Rscript") === nothing

struct EyeLevels <: AbstractVector{String}
    values::Vector{String}
    pool::Vector{String}
end
Base.size(x::EyeLevels) = size(x.values)
Base.getindex(x::EyeLevels, i::Int) = x.values[i]
StatsModels.levels(x::EyeLevels) = x.pool

read_tsv(file) = first(readdlm(joinpath(oracle,file), '\t', Any; header=true))
normal_colour(colour) = colour == "grey50" ? "#808080" : colour
function check_eye(figure, name; tol=1e-13)
    points = read_tsv("$name-GeomPoint.tsv")
    panels = read_tsv("$name-panels.tsv")
    # The R panel order is supplied by the declared levels, not input ordering.
    @test figure.meta.axes == panels[:,4]
    @test length(figure.data) == size(points,1)
    for (row, ref) in zip(figure.data,eachrow(points))
        @test (row.colour,row.x,row.panel) == (normal_colour(ref[1]),ref[2],ref[4])
        @test row.estimate ≈ ref[3] atol=tol rtol=0
    end
    polygon_path = joinpath(oracle,"$name-GeomPolygon.tsv")
    if isfile(polygon_path)
        polygon = read_tsv(basename(polygon_path))
        rendered = [(r.panel, r.colour, r.lens.x, r.lens.y) for r in figure.data if !isempty(r.lens.x)]
        expected = [polygon[(polygon[:,5].==p) .& (polygon[:,3].==group),:]
                    for (p,group) in unique(zip(polygon[:,5], polygon[:,3]))]
        @test length(rendered) == length(expected)
        for (panel, colour, xs, ys) in rendered
            match = findfirst(expected) do e
                panel == e[1,5] && colour == e[1,4] && maximum(abs, xs - Float64.(e[:,1])) <= tol &&
                    maximum(abs, ys - Float64.(e[:,2])) <= tol
            end
            @test match !== nothing
            match === nothing || deleteat!(expected, match)
        end
        @test isempty(expected)
    else
        @test !figure.meta.show_eyes
    end
    bands_path = joinpath(oracle,"$name-GeomRect.tsv")
    if isfile(bands_path)
        bands = read_tsv(basename(bands_path))
        @test Tuple(bands[1,5:6]) == figure.meta.null_region
        @test size(bands,1) == length(figure.meta.axes)
    else
        @test figure.meta.null_region === nothing
    end
    open(io -> show(io, MIME"image/svg+xml"(), figure), joinpath(out,"$name.svg"),"w")
    writedlm(joinpath(out,"$name-limits.tsv"), [figure.meta.limits..., length(figure.meta.responses)], '\t')

end

@testset "Pinned loading confidence-eye figures" begin
    rows = (; trait=EyeLevels(["d","b","a","d","b","a"],["d","b","a"]),
            axis=EyeLevels(repeat(["LV2","LV1"]; inner=3),["LV2","LV1"]),
            estimate=[0.65,0.1,0,0.5,-0.3,0.05], se=[0.1,0.15,missing,0.1,missing,missing],
            lower=[0.43,-0.15,missing,0.1,-0.52,missing], upper=[0.91,0.32,missing,0.65,-0.08,missing],
            pinned=[false,false,true,false,false,false], pd_hessian=fill(false,6),
            loading_scale=fill("standardized",6))
    mixed = plot_loadings_confidence_eye(rows; null_region=(-0.1,0.1))
    @test count(row -> !isempty(row.lens.x), mixed.data) == 4
    check_eye(mixed,"mixed")
    @test isequal(mixed.data, plot_loadings_confidence_eye(rows; sort_by="trait_order", null_region=(-0.1,0.1)).data)
    sorted = plot_loadings_confidence_eye(rows; sort_by=:magnitude, ylim=(-0.2,0.7))
    @test sorted.meta.limits == (-0.2,0.7)
    check_eye(sorted,"magnitude")
    check_eye(plot_loadings_confidence_eye(merge(rows,(; lower=fill(missing,6), upper=fill(missing,6)))),"hollow")
    @test_throws ArgumentError plot_loadings_confidence_eye(rows; loading_scale=:raw)
    @test_throws ArgumentError plot_loadings_confidence_eye(rows; ylim=(1.0,0.0))
    missing_center = plot_loadings_confidence_eye(merge(rows,(; estimate=[missing,rows.estimate[2:end]...])))
    @test isempty(first(missing_center.data).lens.x)

    raw, header = readdlm(input, ',', Any; header=true)
    wide = NamedTuple{Tuple(Symbol.(vec(header)))}((Int.(raw[:,1]), String.(raw[:,2]),
        (Float64.(raw[:,i]) for i in 3:size(raw,2))...))
    pins = fill(NaN, 4, 2)
    pins[1,2] = 0
    fit = gllvm(:(responses(d,b,a,c) ~ 0 + latent(1 | unit, d=2, unique=false)),
                wide; unit=:unit, lambda_constraint=(unit=pins,), g_tol=1e-8)
    @test fit.fit.converged
    options = (; conf_level=0.9, loading_scale=:standardized, null_region=(-0.2,0.2))
    figure = plot_loadings_confidence_eye(fit; options...)
    @test count(row -> !isempty(row.lens.x), figure.data) == 6
    check_eye(figure,"fitted"; tol=3e-5)

    original, _ = readdlm(joinpath(@__DIR__, "../../docs/src/assets/gaussian-unit-effect-sd.csv"),
                          ',', Float64; header=true)
    y = original[:,2:4] .- mean(original[:,2:4]; dims=1)
    long = (; unit=repeat(Int.(original[:,1]),3),
              response=repeat(["a","b","c"]; inner=size(y,1)), value=vec(y))
    pin = reshape([0.65,NaN,NaN],3,1)
    long_fit = gllvm(:(value ~ 0 + latent(0 + response | unit, d=1, unique=false)),
                     long; response=:response, unit=:unit, lambda_constraint=(unit=pin,), g_tol=1e-8)
    @test long_fit.fit.converged
    for scale in (:raw, :standardized)
        chart = plot_loadings_confidence_eye(long_fit; loading_scale=scale, conf_level=0.9,
                                             null_region=(-0.2,0.2))
        @test chart.data[1].pinned
        @test isempty(chart.data[1].lens.x)
        scale === :standardized && @test !chart.meta.show_eyes
        check_eye(chart,"long-$scale"; tol=3e-5)
    end
end
