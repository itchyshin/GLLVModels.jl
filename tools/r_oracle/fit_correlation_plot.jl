using GLLVModels, DelimitedFiles, Statistics, Test

oracle, csv = ARGS
function table(file, separator='\t')
    data, names = readdlm(file,separator,Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(collect.(eachcol(data))))
end

function hex_channels(s)
    return [parse(Int, s[i:i+1]; base=16) for i in (2,4,6)]
end

function check_plot(fit, tag, type)
    figure = GLLVModels.plot(fit; type)
    observed = figure.data
    path = joinpath(oracle,"$tag-$type")
    ref = table(path * ".tsv")
    layer = table(path * "-points.tsv")
    p = length(figure.response_names)
    coords = GLLVModels.Tables.columntable(observed)
    @test coords.trait_i == ref.trait_i && coords.trait_j == ref.trait_j
    @test coords.level == ref.level && coords.triangle == ref.triangle
    @test maximum(abs, coords.estimate - Float64.(ref.estimate)) < 2e-6
    @test coords.interval_method == ref.interval_method
    @test coords.interval_status == ref.interval_status
    @test figure.meta.type == type && figure.meta.source == "extract_Sigma_table"
    @test figure.meta.interval_status == "none" && figure.meta.rotation_status == "rotation_invariant"
    svg = repr(MIME"image/svg+xml"(),figure)
    @test count("class=\"response-label-x\"",svg) == count("class=\"response-label-y\"",svg) == p
    @test count("class=\"plot-caption\"",svg) == 2
    if type == "correlation"
        @test isequal(GLLVModels.plot(fit).data, figure.data)
        @test isequal(GLLVModels.plot(fit;level=:unit_obs).data, figure.data)
        @test length(observed) == p^2 && count(ismissing,coords.display_value) == p
        @test coords.i == ref.i && coords.j == ref.j
        @test coords.row == ref.row && coords.col == ref.col
        strings, headings = readdlm(path * ".tsv", '\t', String; header=true)
        @test coords.label == strings[:,only(findall(==("label"),vec(headings)))]
        @test coords.label_colour == ref.label_colour
        @test coords.j == layer.x && p .+ 1 .- coords.i == layer.y
        marks = collect(eachmatch(r"class=\"correlation-tile\" data-row=\"(\d+)\" data-col=\"(\d+)\" x=\"(\d+)\" y=\"(\d+)\" width=\"(\d+)\" height=\"(\d+)\" fill=\"([^\"]+)\" stroke=\"([^\"]+)\"",svg))
        @test length(marks) == p^2
        @test count("class=\"correlation-value\"",svg) == p^2-p
        left = minimum(parse(Int,m[3]) for m in marks)
        top = minimum(parse(Int,m[4]) for m in marks)
        for (i, (row, mark)) in enumerate(zip(observed, marks))
            h,w = parse.(Int, mark.captures[5:6])
            @test (parse(Int,mark[3]),parse(Int,mark[4])) == (left+w*(row.j-1),top+h*(row.i-1))
            @test (parse(Int,mark[1]),parse(Int,mark[2])) == (row.i,row.j)
            @test mark[8] == layer.colour[i]
            @test maximum(abs, hex_channels(mark[7])-hex_channels(layer.fill[i])) <= 2
        end
    else
        @test coords.group == ref.group && length(coords.group) == 80p*(p-1)
        @test coords.cell_x == ref.cell_x && coords.cell_y == ref.cell_y
        @test maximum(abs, coords.x - Float64.(ref.x)) < 1e-6
        @test maximum(abs, coords.y - Float64.(ref.y)) < 1e-6
        @test maximum(abs, coords.x - Float64.(layer.x)) < 1e-6
        @test maximum(abs, coords.y - Float64.(layer.y)) < 1e-6
        @test !any(coords.significant) && all(==("#BDBDBD"),coords.border_colour)
        marks = collect(eachmatch(r"class=\"correlation-ellipse\" data-group=\"(\d+)\" points=\"([^\"]+)\"",svg))
        @test [parse(Int,m[1]) for m in marks] == unique(ref.group)
        xaxis = [parse(Float64,m[1]) for m in eachmatch(
            r"class=\"response-label-x\" transform=\"translate\(([^ ]+) ",svg)]
        yaxis = reverse([parse(Float64,m[1]) for m in eachmatch(
            r"class=\"response-label-y\" x=\"[^\"]+\" y=\"([^\"]+)\"",svg)])
        xscale = xaxis[2] - xaxis[1]
        yscale = yaxis[2] - yaxis[1]
        for (group, mark) in enumerate(marks)
            pairs = [parse.(Float64,split(s,',')) for s in split(mark[2])]
            @test length(pairs) == 80 && first(pairs) ≈ last(pairs)
            rows = findall(==(group),ref.group)
            expected_x = xaxis[1] .+ xscale .* (Float64.(layer.x[rows]) .- 1)
            expected_y = yaxis[1] .+ yscale .* (Float64.(layer.y[rows]) .- 1)
            @test maximum(abs, first.(pairs) - expected_x) < abs(xscale) * 1e-6 + 5.1e-6
            @test maximum(abs, last.(pairs) - expected_y) < abs(yscale) * 1e-6 + 5.1e-6
        end
    end
    open(joinpath(oracle,"$tag-$type-julia.svg"),"w") do io
        show(io,MIME"image/svg+xml"(),figure)
    end
end

@testset "Ordinary fitted correlation plots against pinned R" begin
    single = table(joinpath(oracle,"single-data.tsv"))
    for rank in 1:2
        fit = gllvm(:(responses(c,a,d,b) ~ 1 + latent(1 | unit,d=$rank,unique=false)),
                    single; unit=:unit)
        @test GLLVModels.plot(fit).response_names == ["c","a","d","b"]
        for type in ("correlation","correlation_ellipse")
            check_plot(fit,"rank-$rank",type)
        end
    end
    wide = table(csv,',')
    residual = max(1e-3 * std(vec(Float64.(hcat(wide.a,wide.b,wide.c)))),1e-6)
    fit = gllvm(:(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=true) +
                  latent(1 | unit_obs,d=1,unique=true)),
                wide; unit=:unit,unit_obs=:unit_obs,known_sigma_eps=residual)
    for type in ("correlation","correlation_ellipse")
        check_plot(fit,"replicated",type)
    end
    @test GLLVModels.plot(fit).meta.level == ["unit","unit_obs"]
    @test_throws ArgumentError GLLVModels.plot(fit;boot=:unavailable)
end
