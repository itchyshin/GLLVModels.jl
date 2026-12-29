using CategoricalArrays, DelimitedFiles, GLLVModels, Statistics, StatsModels, Test

function reference_table(dir, label)
    raw, columns = readdlm(joinpath(dir, label * ".tsv"), '\t'; header = true)
    names = Tuple(Symbol.(vec(columns)))
    return NamedTuple{names}(Tuple(raw[:, j] for j in axes(raw, 2)))
end

function checked_table(table, reference)
    @test propertynames(table) == propertynames(reference)
    for name in propertynames(table)
        actual, expected = getproperty(table, name), getproperty(reference, name)
        keep = expected .!= "NA"
        @test ismissing.(actual) == .!keep
        if eltype(actual) <: Union{Missing,Bool}
            @test actual[keep] == (expected[keep] .== "TRUE")
        elseif eltype(actual) <: Union{Missing,Real}
            @test maximum(abs, Float64.(actual[keep]) - Float64.(expected[keep]); init = 0.0) < 2e-14
        else
            @test actual[keep] == expected[keep]
        end
    end
end

function svg_render(figure, out, label)
    svg = sprint(show, MIME"image/svg+xml"(), figure)
    write(joinpath(out, label * ".svg"), svg)
    return svg
end

@testset "Rendered multinomial predictive checks" begin
    raw = readdlm(ARGS[1], '\t'; skipstart = 1)
    out = ARGS[2]
    mkpath(out)
    order = [5:120; 1:4]
    unit = Int.(raw[order, 1])
    value = CategoricalArrays.categorical(Union{Missing,String}[u == 29 ? missing : String(v)
                                               for (u, v) in zip(unit, raw[order, 3])];
                        levels = ["insectivore", "frugivore", "granivore", "unused"])
    data = (; unit, response = String.(raw[order, 2]), value, bill = Float64.(raw[order, 4]))
    importance = repeat([1., 0.5, 0.], 40)
    for policy in ("drop", "include")
        fit = gllvm(@formula(value ~ 1 + bill), data; unit = :unit, response = :response,
                    family = multinomial(baseline = "granivore"), missing = miss_control(response = policy),
                    weights = policy == "include" ? repeat(importance; inner = 2) : nothing)
        @test_throws ArgumentError predictive_check(fit)
        @test_throws ArgumentError predictive_check(fit; type = :rootogram)
        @test_throws ArgumentError predictive_check(fit; type = :bad)
        @test_throws ArgumentError predictive_check(fit; type = :stat_grouped, group = :unit)
        @test_throws ArgumentError predictive_check(fit; type = :stat_grouped, stat = :variance)
        @test_throws ArgumentError predictive_check(fit; type = :dens_overlay, nsim = 1)

        for selection in (nothing, "diet:frugivore")
            label = selection === nothing ? "rank" : "selected"
            figure = predictive_check(fit; residual_type = :simulation_rank, response = selection,
                                      nsim = 9, seed = 81)
            svg = svg_render(figure, out, "$policy-$label")
            @test occursin("Multinomial contrast", svg)
            masked = policy == "include" ? (selection === nothing ? 2 : 1) : 0
            @test occursin("Missing contrast rows omitted: $masked", svg)
            @test length(collect(eachmatch(r"<circle ", svg))) == (selection === nothing ? 238 : 119)
            @test length(collect(eachmatch(r"stroke=\"#8b5362\"", svg))) == length(figure.panels)
            @test first(figure.panels).label == "diet:frugivore · family_id_16"
            for dir in ARGS[3:end]
                oracle = joinpath(dir, policy)
                checked_table(diagnostic_table(figure), reference_table(oracle, "$label-metadata"))
                points = reference_table(oracle, "$label-layer-1")
                lines = reference_table(oracle, "$label-layer-2")
                for (i, panel) in enumerate(figure.panels)
                    selected = points.PANEL .== i
                    @test panel.sample ≈ Float64.(points.sample[selected]) atol=2e-13 rtol=0
                    @test panel.theoretical ≈ Float64.(points.theoretical[selected]) atol=2e-13 rtol=0
                    ylo, yhi = quantile(panel.sample, [0.25, 0.75])
                    xlo, xhi = -0.6744897501960817, 0.6744897501960817
                    slope = (yhi - ylo) / (xhi - xlo)
                    intercept = ylo - slope * xlo
                    @test all(isapprox.(Float64.(lines.slope[lines.PANEL .== i]), slope; atol=2e-14, rtol=0))
                    @test all(isapprox.(Float64.(lines.intercept[lines.PANEL .== i]), intercept; atol=2e-14, rtol=0))
                end
            end
        end

        for (stat, group) in ((:mean, nothing), (:median, :trait_id), (:zero_fraction, :response))
            label = replace(string(stat), '_' => '-')
            figure = predictive_check(fit; type = :stat_grouped, group, stat, ndraws = 9, seed = 81)
            svg = svg_render(figure, out, "$policy-$label")
            @test length(collect(eachmatch(r"class=\"simulation-interval\"", svg))) == 2
            @test length(collect(eachmatch(r"class=\"observed-statistic\"", svg))) == 2
            for dir in ARGS[3:end]
                expected = reference_table(joinpath(dir, policy), "$label-metadata")
                if group === :trait_id
                    expected = merge(expected, (; group = string.(expected.group)))
                end
                checked_table(diagnostic_table(figure), expected)
            end
        end

        density = predictive_check(fit; type = :dens_overlay, nsim = 9, seed = 81)
        svg = svg_render(density, out, "$policy-density")
        @test length(collect(eachmatch(r"<polyline", svg))) == 4
        @test count(ismissing, diagnostic_table(density).value) == (policy == "include" ? 20 : 0)
        for dir in ARGS[3:end]
            oracle = joinpath(dir, policy)
            checked_table(diagnostic_table(density), reference_table(oracle, "density-metadata"))
            for (i, panel) in enumerate(density.curves)
                for (layer, curve) in enumerate((panel.simulated, panel.observed))
                    expected = reference_table(oracle, "density-layer-$layer")
                    selected = expected.PANEL .== i
                    @test maximum(abs, curve.x - Float64.(expected.x[selected])) < 5e-14
                    @test maximum(abs, curve.y - Float64.(expected.density[selected])) < 1e-11
                end
            end
        end
    end
end
