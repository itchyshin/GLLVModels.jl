using DelimitedFiles, GLLVModels, Test

r_dir, input_path, out = ARGS
function fixture(key)
    first(readdlm(joinpath(r_dir, key * ".tsv"), '\t', Any; header=true))
end

function check_plot(figure, key; atol=1e-12)
    rows = figure.data
    expected = fixture(key * "-rows")
    @test length(rows) == size(expected, 1)
    for (column, name) in enumerate((:trait_i, :trait_j, :estimate, :truth, :error,
                                     :abs_error, :facet, :pair_label, :error_sign, :can_compare, :y))
        actual = getproperty.(rows, name)
        reference = expected[:, column]
        if name in (:estimate, :truth, :error, :abs_error)
            @test isnan.(actual) == (reference .== "NA")
            keep = reference .!= "NA"
            @test all(isapprox.(actual[keep], Float64.(reference[keep]); atol, rtol=0))
        elseif name === :can_compare
            @test actual == (reference .== "TRUE")
        else
            @test actual == reference
        end
    end
    valid = filter(row -> row.can_compare, rows)
    scatter = figure.meta.type == "sigma_comparison_scatter"
    segments = [scatter ? (r.truth,r.truth,r.truth,r.estimate) : (0,r.y,r.error,r.y) for r in valid]
    points = [scatter ? (r.truth,r.estimate) : (r.error,r.y) for r in valid]
    @test reduce(vcat, permutedims(collect(r)) for r in segments) ≈ Float64.(fixture(key * "-segments")) atol=atol rtol=0
    @test reduce(vcat, permutedims(collect(r)) for r in points) ≈ Float64.(fixture(key * "-points")) atol=atol rtol=0
    svg = repr(MIME"image/svg+xml"(), figure)
    @test count("class=\"comparison\"", svg) == length(valid)
    @test !occursin("NaN", svg)
    marks = Dict(parse(Int, match[1]) => parse.(Float64, match.captures[2:end])
        for match in eachmatch(r"""data-row="(\d+)">\s*<line x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)"[^>]+>\s*<circle cx="([^"]+)" cy="([^"]+)""", svg))
    @test length(marks) == length(valid)
    for row in valid
        x1, y1, x2, y2, cx, cy = marks[row.y]
        @test (cx, cy) == (x2, y2)
        if scatter
            @test x1 == x2
            @test sign(y1 - y2) == sign(row.error)
        else
            @test y1 == y2
            @test sign(x2 - x1) == sign(row.error)
        end
    end
    write(joinpath(out, key * ".svg"), svg)
end

@testset "Ordinary Sigma comparison figures" begin
    raw = readdlm(input_path, ',', Any; header=true)[1]
    data = (; id=raw[:,1], a=Float64.(raw[:,2]), b=Float64.(raw[:,3]), c=Float64.(raw[:,4]))
    formula = :(responses(a,b,c) ~ 1 + latent(1 | id, d=1, unique=false))
    fit = gllvm(formula,data; unit=:id)
    truth = [2 .23 -.34; .23 1 .41; -.34 .41 3]
    truth_names = ("c","b","a")
    check_plot(plot_Sigma_comparison(fit,truth; truth_names), "fit-difference"; atol=1e-5)
    check_plot(plot_Sigma_comparison(fit,truth; truth_names,measure=:correlation,style=:scatter),
               "fit-scatter"; atol=1e-5)
    input = [merge(row,(error=row.estimate-row.truth, abs_error=abs(row.estimate-row.truth),
                       comparison_status=isfinite(row.estimate) ? "compared" : "missing")) for row in
        [(trait_i=i,trait_j=j,estimate=e,truth=t,level=l,comparison=c)
         for (i,j,e,t,l,c) in zip(["a","b","a","c","b"],["b","c","c","c","a"],
                                [.2,-.5,NaN,1,.3],[.1,-.2,.2,1,.2],
                                ["unit","phy","unit","phy","phy"],["A","B","A","B","B"])]]
    for panel in (:level,:comparison,:none)
        check_plot(plot_Sigma_comparison(input; facet=panel,sort=:truth,include_diagonal=true),
                   "table-$panel")
    end
    @test_throws ArgumentError plot_Sigma_comparison(input[3:3])
    @test_throws ArgumentError plot_Sigma_comparison(input[4:4])
    @test_throws ArgumentError plot_Sigma_comparison(input; style=:unrecognized)
    @test plot_Sigma_comparison(input; include_diagonal=true).meta.comparison_status == "partial"
end
