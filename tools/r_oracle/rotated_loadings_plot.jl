using GLLVModels, DelimitedFiles, Test
@assert Sys.which("R") === nothing && Sys.which("Rscript") === nothing

out, table_path, wide_path, oracle = ARGS
read_tsv(path) = readdlm(path, '\t', Any; header=true)
raw, header = read_tsv(table_path)
table = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(raw)))
mixed = NamedTuple{keys(table)}(map(v -> vcat(v,v), values(table)))
mixed = merge(mixed, (; level=vcat(fill("unit_obs", length(table.trait)), table.level),
                       loading=vcat(-table.loading, table.loading)))
big = map(v -> repeat(v, 11), table)
rgb(x) = [parse(Int,x[i:i+1]; base=16) for i in (2,4,6)]

function compare(plot, name; check_values=true)
    tiles, _ = read_tsv(joinpath(oracle,"$name-tiles.tsv"))
    axis, _ = read_tsv(joinpath(oracle,"$name-axes.tsv"))
    @test plot.meta.xlabels == axis[axis[:,1].=="x",2]
    @test plot.meta.ylabels == axis[axis[:,1].=="y",2]
    @test length(plot.data) == size(tiles,1)
    for (row, reference) in zip(plot.data, eachrow(tiles))
        @test (row.x,row.y,row.x-0.5,row.x+0.5,row.y-0.5,row.y+0.5,row.panel) ==
              Tuple(reference[[1,2,3,4,5,6,8]])
        @test maximum(abs.(rgb(row.fill) - rgb(reference[7]))) <= 1
    end
    expected_labels = joinpath(oracle,"$name-labels.tsv")
    @test plot.meta.show_values == isfile(expected_labels)
    if plot.meta.show_values && check_values
        labels = readlines(expected_labels)[2:end]
        @test length(labels) == length(plot.data)
        for (row, line) in zip(plot.data, labels)
            x,y,value,colour,panel = strip.(split(line,'\t'), '"')
            @test (row.x, row.y, row.panel) == Tuple(parse.(Int,[x,y,panel]))
            @test (row.label, row.text_colour) == (value,colour)
        end
    end
    open(io -> show(io, MIME"image/svg+xml"(), plot), joinpath(out,"$name-julia.svg"), "w")
    writedlm(joinpath(out,"$name-julia.tsv"), [(row.x,row.y,row.panel,row.fill,row.label,row.text_colour)
                                              for row in plot.data], '\t')
end

@testset "Pinned rotated loading heatmap" begin
    for order in (:dominant, :abs_loading, :trait)
        compare(plot_rotated_loadings(table; sort=order, show_values=true, digits=3), string(order))
    end
    preferred = plot_rotated_loadings(table; sort=:response, digits=3)
    legacy = plot_rotated_loadings(table; sort="trait", digits=3)
    @test isequal(preferred.data, legacy.data)
    @test preferred.meta == legacy.meta
    compare(plot_rotated_loadings(mixed; limits=(-0.4,0.8), digits=1),"facets")
    compare(plot_rotated_loadings(mixed; facet=:none, show_values=false),"combined")
    compare(plot_rotated_loadings(big),"hidden")
    @test_throws ArgumentError plot_rotated_loadings(table; digits=-1)
    @test_throws ArgumentError plot_rotated_loadings(table; limits=(1,0))
    @test_throws ArgumentError plot_rotated_loadings(table; show_values=missing)
    @test_throws ArgumentError plot_rotated_loadings(table; sort=:invalid)
    @test_throws ArgumentError plot_rotated_loadings(map(empty, table))
    @test_throws ArgumentError plot_rotated_loadings((; loading=[1.0]))

    parsed, cols = readdlm(wide_path, ',', Any; header=true)
    data = NamedTuple{Tuple(Symbol.(vec(cols)))}((
        Int.(parsed[:,1]), String.(parsed[:,2]), (Float64.(parsed[:,j]) for j in 3:size(parsed,2))...,
    ))
    fit = gllvm(:(responses(d, b, a, c) ~ 1 + latent(1 | unit, d=2, unique=false)), data; unit=:unit)
    @test fit.fit.converged
    figure = plot_rotated_loadings(fit; digits=3)
    expected, _ = read_tsv(joinpath(oracle,"fit-values.tsv"))
    @test [(row.trait,row.axis,row.loading_scale) for row in figure.data] ==
          [(a,b,c) for (a,b,c) in zip(expected[:,1],expected[:,2],expected[:,4])]
    @test [r.loading for r in figure.data] ≈ Float64.(expected[:,3]) atol=3e-5 rtol=0
    @test all(r.loading_scale == "standardized" for r in figure.data)
    @test all(r.loading_scale == "raw" for r in plot_rotated_loadings(fit;loading_scale=:raw).data)
    compare(figure,"fit"; check_values=false)
end
