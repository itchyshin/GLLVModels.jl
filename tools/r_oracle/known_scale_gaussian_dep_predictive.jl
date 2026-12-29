using DelimitedFiles, GLLVModels, Statistics, Test

length(ARGS) == 3 || error("Usage: known_scale_gaussian_dep_predictive.jl INPUT ORACLE_DIR SVG_DIR")
input, oracle, output = ARGS
mkpath(output)
raw, _ = readdlm(input, ',', Float64; header=true)
wide = (unit=Int.(raw[:,1]), a=raw[:,2], b=raw[:,3], c=raw[:,4], d=raw[:,5])
n = length(wide.unit)
long = map(reverse, (unit=repeat(wide.unit,4), response=repeat(["a","b","c","d"]; inner=n),
                     value=vcat(wide.a,wide.b,wide.c,wide.d)))

function read_tsv(key)
    data, header = readdlm(joinpath(oracle,"$key.tsv"), '\t', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(data)))
end

function check_table(actual, expected; tolerance=2e-6)
    @test propertynames(actual) == propertynames(expected)
    for col in keys(actual)
        @test length(actual[col]) == length(expected[col])
        if eltype(actual[col]) <: Real
            @test actual[col] ≈ Float64.(expected[col]) atol=tolerance rtol=0
        else
            @test actual[col] == expected[col]
        end
    end
end

function render(figure, key)
    svg = sprint(show, MIME"image/svg+xml"(), figure)
    write(joinpath(output,"$key.svg"), svg)
    return svg
end

@testset "Rendered known-SD Gaussian predictive checks" begin
    fits = (("wide",gllvm(:(responses(a,b,c,d) ~ 1 + dep(1 | unit)),wide; known_sigma_eps=.3)),
            ("long",gllvm(:(value ~ 0 + response + dep(0 + response | unit)),long; known_sigma_eps=.3)))
    for (layout,fit) in fits
        for (suffix,kind) in (("rq_qq",:simulation_rank),("rq_qq_exact",:randomized_quantile))
            key = "$layout-$suffix"
            plot = predictive_check(fit; response="b", seed=31, ndraws=7.0, residual_type=kind)
            rows = diagnostic_table(plot)
            expected = read_tsv(key)
            @test rows.var".row" == expected.var".row"
            @test rows.trait == expected.trait
            @test rows.trait_id == expected.trait_id
            svg = render(plot,key)
            @test length(collect(eachmatch(r"<circle ",svg))) == n
            @test occursin("b · gaussian",svg)
            @test occursin("stroke=\"#8b5362\"",svg)
            points = read_tsv("$key-layer-1")
            line = read_tsv("$key-layer-2")
            panel = only(plot.panels)
            @test panel.sample ≈ Float64.(points.sample) atol=3e-6 rtol=0
            @test panel.theoretical ≈ Float64.(points.theoretical) atol=2e-13 rtol=0
            xlo, xhi = (-0.6744897501960817, 0.6744897501960817)
            ylo, yhi = quantile(panel.sample, [0.25,0.75])
            slope = (yhi-ylo)/(xhi-xlo)
            @test ylo .+ (Float64.(line.x) .- xlo) .* slope ≈ Float64.(line.y) atol=3e-6 rtol=0
        end
        for (suffix,stat) in (("stat_grouped",:mean),("stat_grouped_median",:median),
                              ("stat_grouped_zero",:zero_fraction), ("stat_grouped_marginal",:mean))
            key = "$layout-$suffix"
            conditional = suffix != "stat_grouped_marginal"
            signs = conditional ? nothing : vec(readdlm(joinpath(oracle,"$layout-signs.tsv"), Int))
            plot = predictive_check(fit; type=:stat_grouped, group=:response, seed=31, nsim=7,
                                    stat, condition_on_RE=conditional, loading_signs=signs)
            table = diagnostic_table(plot)
            check_table(table,read_tsv(key))
            band = read_tsv("$key-layer-1")
            @test table.sim_low ≈ Float64.(band.ymin) atol=2e-6 rtol=0
            @test table.sim_high ≈ Float64.(band.ymax) atol=2e-6 rtol=0
            @test table.sim_median ≈ Float64.(read_tsv("$key-layer-2").y) atol=2e-6 rtol=0
            @test table.observed ≈ Float64.(read_tsv("$key-layer-3").y) atol=2e-6 rtol=0
            svg = render(plot,key)
            @test count("class=\"simulation-interval\"",svg) == 4
            @test count(r"class=\"observed-statistic\"[^>]*fill=\"none\"",svg) == 4
        end
        key = "$layout-dens_overlay"
        plot = predictive_check(fit; type="dens", trait="b", seed=31, nsim=7, ndraws=7)
        check_table(diagnostic_table(plot), read_tsv(key))
        curves = only(plot.curves)
        @test curves.label == "b"
        for (i,curve) in enumerate((curves.simulated,curves.observed))
            expected = read_tsv("$key-layer-$i")
            @test length(curve.x) == 512
            @test curve.x ≈ Float64.(expected.x) atol=2e-6 rtol=0
            @test curve.y ≈ Float64.(expected.y) atol=6e-6 rtol=0
        end
        @test count("<polyline",render(plot,key)) == 2
        default_plot = predictive_check(fit; type=:dens_overlay, response="b", seed=31)
        @test maximum(diagnostic_table(default_plot).draw) == 50
        check_table(diagnostic_table(default_plot), read_tsv("$layout-dens_overlay_default"))
        @test_throws ArgumentError predictive_check(fit; type=:rootogram)
        @test_throws ArgumentError predictive_check(fit; group=:unit, type=:stat_grouped)
        @test_throws ArgumentError predictive_check(fit; stat=:variance)
        @test_throws ArgumentError predictive_check(fit; response="unknown")
        @test_throws ArgumentError predictive_check(fit; nsim=1)
        @test_throws ArgumentError predictive_check(fit; nsim=3, ndraws=4)
    end
end

@testset "Density binning with a large response offset" begin
    lo = 1e16
    hi = nextfloat(lo)
    y = [fill(lo,63); hi]
    curve = GLLVModels._isdm_density_curve(y,lo,hi)
    centered = GLLVModels._isdm_density_curve(y .- lo,0.0,hi-lo)
    @test all(isfinite,curve.y)
    @test first(curve.y) ≈ first(centered.y)
    @test last(curve.y) ≈ last(centered.y)
end
