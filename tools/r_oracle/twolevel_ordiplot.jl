# julia --project tools/r_oracle/twolevel_ordiplot.jl reports-oracle-dir plot-oracle-dir render-dir
include(joinpath(@__DIR__, "twolevel_ordination.jl"))
using Distributions: Chisq, quantile

reports, reference, rendered = ARGS
mkpath(rendered)
fixture(dir, name) = read_table(joinpath(dir, name * ".tsv"))

@testset "Replicated ordiplot geometry captured from R graphics" begin
    for (scenario, rank, sd) in (("interior", 1, .06), ("rank2", 2, .35))
        raw = fixture(reports, "$scenario-data")
        labels = collect(filter(k -> !(k in (:unit, :unit_obs)), keys(raw)))
        for (layout, fit) in pairs(formula_fits(raw, labels, rank, sd))
            tag = "$scenario-$layout"
            tbl(name) = fixture(reference, "$tag-$name")
            B = read_scores(tbl("unit-loadings"), rank)
            W = read_scores(tbl("unit_obs-loadings"), rank)
            parameters = tbl("parameters")
            rf = reference_point(fit, B, W, Float64.(parameters.Bsd).^2,
                                 Float64.(parameters.Wsd).^2, sd, parameters)
            cases = rank == 1 ? ("default",) : ("default", "reversed", "rotated")
            for case in cases
                @testset "$tag $case" begin
                    name = "$tag-$case"
                    p = fixture(reference, "$name-points")
                    point_data = hcat(Float64.(p.x), Float64.(p.y))
                    # Base R varimax can choose a different sign after rotation.
                    # The paired ordination test covers the rotation itself.
                    opts = case == "reversed" ?
                        (; level=:unit_obs, axes=(2, 1), ellipse=true, ellipse_level=.8,
                           loading_signs=sign.(diag(W)), xlab="Axis two", ylab="Axis one") :
                        (; loading_signs=sign.(diag(B)))
                    plot = if case == "rotated"
                        ordiplot(rf; level=:B, biplot=false, rotate=:varimax, level_order=p.key, opts...)
                    else
                        ordiplot(rf; level_order=p.key, opts...)
                    end
                    @test size(plot.points) == size(point_data)
                    if case == "rotated"
                        @test abs.(plot.points) ≈ abs.(point_data) atol=2e-8 rtol=0
                        @test isempty(plot.arrows)
                        @test isempty(plot.labels)
                    else
                        a = fixture(reference, "$name-arrows")
                        @test plot.points ≈ point_data atol=2e-9 rtol=0
                        @test plot.arrows ≈ hcat(Float64.(a.x1), Float64.(a.y1)) atol=2e-9 rtol=0
                        @test plot.labels == string.(a.response)
                    end
                    if case == "reversed"
                        r = fixture(reference, "$name-ellipses")
                        @test length(plot.ellipses) == size(point_data, 1)
                        @test r.key == repeat(p.key; inner=72)
                        cov = ordination_uncertainty(rf; level=:unit_obs, level_order=p.key,
                                                    loading_signs=opts.loading_signs).cov
                        c = tbl("record-covariance")
                        @test c.key == p.key
                        reference_cov = reshape(permutedims(hcat(c.X1, c.X2, c.X3, c.X4)),
                                                2, 2, length(c.key))
                        @test maximum(abs, cov - reference_cov) < 8e-6
                        for (i, vertices) in enumerate(plot.ellipses)
                            @test size(vertices) == (72, 2)
                            span = (72(i-1)+1):(72i)
                            expected = hcat(Float64.(r.x[span]), Float64.(r.y[span]))
                            for (coords, center, sigma) in
                                ((vertices, plot.points[i, :], cov), (expected, point_data[i, :], reference_cov))
                                d = permutedims(coords) .- center
                                squared_radius = vec(sum(d .* (sigma[[2,1], [2,1], i] \ d); dims=1))
                                @test squared_radius ≈ fill(quantile(Chisq(2), .8), 72) atol=2e-8 rtol=0
                            end
                        end
                    else
                        @test isempty(plot.ellipses)
                    end
                    svg = repr(MIME"image/svg+xml"(), plot)
                    @test length(collect(eachmatch(r"""class="score-point" """, svg))) == size(plot.points, 1)
                    @test length(collect(eachmatch(r"""class="loading-arrow" """, svg))) == size(plot.arrows, 1)
                    @test length(collect(eachmatch(r"""class="score-ellipse" """, svg))) == length(plot.ellipses)
                    @test occursin("class=\"x-tick\"", svg)
                    @test occursin("class=\"y-tick\"", svg) == (rank == 2)
                    @test !occursin(r"NaN|Inf", svg)
                    write(joinpath(rendered, name * ".svg"), svg)
                end
            end
        end
    end
end
