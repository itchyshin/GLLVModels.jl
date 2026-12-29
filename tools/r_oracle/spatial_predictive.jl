# Included by spatial_simulation.jl when PLOT_DIR is supplied.
function check_spatial_predictive(fit, plot_dir, seed)
    function read_plot(name)
        data, headers = readdlm(joinpath(plot_dir, "$name.tsv"), '\t', Any; header=true)
        return NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(data))))
    end
    function compare_rows(actual, reference; atol=3e-10)
        @test keys(actual) == keys(reference)
        @test all(keys(actual)) do name
            a, b = getproperty(actual, name), getproperty(reference, name)
            length(a) == length(b) && all(zip(a, b)) do (x, y)
                ismissing(x) ? y == "NA" :
                x isa Bool ? uppercase(string(x)) == string(y) :
                x isa Real ? y isa Real && isapprox(x, y; atol, rtol=0) : x == y
            end
        end
    end
    function draw(plot, name)
        svg = repr(MIME"image/svg+xml"(), plot)
        write(joinpath(plot_dir, "$name-julia.svg"), svg)
        return svg
    end

    @testset "Gaussian spatial predictive layers" begin
        for (name, options) in (
            ("exact", (;)),
            ("rank", (; residual_type=:simulation_rank, response="t3", condition_on_RE=false)),
        )
            figure = predictive_check(fit; nsim=9, seed, options...)
            compare_rows(diagnostic_table(figure), read_plot("$name-data"))
            points = read_plot("$name-layer-1")
            lines = read_plot("$name-layer-2")
            svg = draw(figure, name)
            dots = collect(eachmatch(r"""<circle cx="([^"]+)" cy="([^"]+)" """, svg))
            segments = collect(eachmatch(r"""<line x1="([^"]+)" y1="([^"]+)"\s+x2="([^"]+)" y2="([^"]+)" """, svg))
            @test length(dots) == length(points.x)
            @test length(segments) == length(figure.panels)
            @test diagnostic_table(figure; table=:fit_health_status).n == [1]
            for (i, panel) in pairs(figure.panels)
                rows = findall(==(i), points.PANEL)
                line = findfirst(==(i), lines.PANEL)
                @test panel.sample ≈ Float64.(points.y[rows]) atol=3e-10 rtol=0
                @test panel.theoretical ≈ Float64.(points.x[rows]) atol=3e-10 rtol=0
                @test occursin(panel.label, svg)
                xlim = max(1.0, maximum(abs, points.x[rows]))
                ylim = max(1.0, maximum(abs, points.y[rows]))
                left = 65 + 260 * mod(i - 1, min(2, length(figure.panels)))
                bottom = 245 + 225 * div(i - 1, min(2, length(figure.panels)))
                x_pixel(x) = left + 172 * (x + xlim) / (2xlim)
                y_pixel(y) = bottom - 169 * (y + ylim) / (2ylim)
                pixel_x = [parse(Float64, dots[row][1]) for row in rows]
                pixel_y = [parse(Float64, dots[row][2]) for row in rows]
                @test maximum(abs, pixel_x .- x_pixel.(points.x[rows])) < .00501
                @test maximum(abs, pixel_y .- y_pixel.(points.y[rows])) < .00501

                x1, y1, x2, y2 = parse.(Float64, [segments[i][j] for j in 1:4])
                line_x(pixel) = 2xlim * (pixel - left) / 172 - xlim
                line_y(x) = lines.intercept[line] + lines.slope[line] * x
                @test [y1, y2] ≈ y_pixel.(line_y.(line_x.([x1, x2]))) atol=.02 rtol=0
            end
        end

        grouped = predictive_check(fit; type=:stat_grouped, stat=:median, nsim=9, seed)
        table = diagnostic_table(grouped)
        compare_rows(table, read_plot("grouped-data"))
        ribbon, medians, observed = [read_plot("grouped-layer-$j") for j in 1:3]
        @test convert(Vector{Float64}, ribbon.ymin) ≈ table.sim_low atol=3e-10 rtol=0
        @test convert(Vector{Float64}, ribbon.ymax) ≈ table.sim_high atol=3e-10 rtol=0
        @test convert(Vector{Float64}, medians.y) ≈ table.sim_median atol=3e-10 rtol=0
        @test convert(Vector{Float64}, observed.y) ≈ table.observed atol=3e-10 rtol=0
        lo, hi = extrema([table.observed; table.sim_low; table.sim_high])
        y_coord(y) = 228 - 166 * (y - lo) / (hi - lo)
        svg = draw(grouped, "grouped")
        bands = collect(eachmatch(r"""class="simulation-interval" x1="[^"]+" x2="[^"]+" y1="([^"]+)"\s+y2="([^"]+)" """, svg))
        points = collect(eachmatch(r"""class="observed-statistic" cx="[^"]+" cy="([^"]+)"\s+""", svg))
        @test length(bands) == length(points) == length(table.group)
        @test [parse(Float64, m[1]) for m in bands] ≈ y_coord.(ribbon.ymin) atol=3e-8 rtol=0
        @test [parse(Float64, m[2]) for m in bands] ≈ y_coord.(ribbon.ymax) atol=3e-8 rtol=0
        @test [parse(Float64, m[1]) for m in points] ≈ y_coord.(observed.y) atol=3e-8 rtol=0
        for stat in (:mean, :zero_fraction)
            samples = predictive_check(fit; type=:stat_grouped, group=:family,
                                       stat, response=["t1", "t3"], nsim=9, seed)
            compare_rows(diagnostic_table(samples), read_plot("family-$stat"))
        end

        density = predictive_check(fit; type=:dens_overlay, response="t3", ndraws=9, seed)
        compare_rows(diagnostic_table(density), read_plot("density-data"))
        panel = only(density.curves)
        @test panel.label == "t3"
        svg = draw(density, "density")
        polylines = collect(eachmatch(r"""<polyline class="([^"]+)-density" points="([^"]+)" """, svg))
        @test [m[1] for m in polylines] == ["simulated", "observed"]
        lo, hi = extrema([panel.observed.x; panel.simulated.x])
        ymax = maximum([panel.observed.y; panel.simulated.y])
        for (i, curve) in enumerate((panel.simulated, panel.observed))
            reference = read_plot("density-layer-$i")
            @test curve.x ≈ Float64.(reference.x) atol=3e-10 rtol=0
            @test curve.y ≈ Float64.(reference.density) atol=3e-9 rtol=0
            coords = [parse.(Float64, split(pair, ',')) for pair in split(polylines[i][2])]
            expected_x = 45 .+ 210 .* (reference.x .- lo) ./ (hi - lo)
            expected_y = 210 .- 135 .* reference.density ./ ymax
            @test maximum(abs, first.(coords) .- expected_x) < .000501
            @test maximum(abs, last.(coords) .- expected_y) < .000501
        end

        @test_throws ArgumentError predictive_check(fit; type=:rootogram)
        @test_throws ArgumentError predictive_check(fit; type=:stat_grouped, group=:unit)
        @test_throws ArgumentError predictive_check(fit; response="absent")
        @test_throws ArgumentError predictive_check(fit; response=String[])
        @test_throws ArgumentError predictive_check(fit; nsim=9, ndraws=8)
        @test_throws ArgumentError predictive_check(fit; residual_type=:invalid)
        @test_throws ArgumentError predictive_check(fit; stat=:variance)
        @test diagnostic_table(predictive_check(fit; type=:stat_grouped, nsim=9, seed,
            group=:response)) == diagnostic_table(predictive_check(fit; type=:stat_grouped, nsim=9, seed))
        @test isequal(diagnostic_table(predictive_check(fit; trait="t3")),
                      diagnostic_table(predictive_check(fit; response="t3")))
    end
end
