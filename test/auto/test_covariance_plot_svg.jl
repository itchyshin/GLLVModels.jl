using GLLVModels, Test

function covariance_plot_svg_fixture()
    info = (
        (:B, :b, 0.60, 0.20, 0.80),
        (:B, :c, -0.20, NaN, NaN),
        (:W, :b, -0.45, -0.65, -0.15),
        (:W, :c, 0.10, NaN, NaN),
        (:B, :a, 1.0, NaN, NaN),
        (:W, :a, 1.0, NaN, NaN),
    )
    sigma = [(; level, trait_i=:a, trait_j, estimate, lower, upper,
              matrix=:R, component=:total, diagonal=trait_j == :a,
              triangle=trait_j == :a ? :diag : :upper)
             for (level, trait_j, estimate, lower, upper) in info]
    corr = [(; tier=level, trait_i=:a, trait_j, correlation, lower, upper,
             method=isfinite(lower) ? "wald" : "none")
            for (level, trait_j, correlation, lower, upper) in info if trait_j != :a]
    results = (forest=plot_Sigma_table(sigma), eyes=plot_Sigma_table(sigma; style=:eye),
               matrix=plot_Sigma_heatmap(sigma; label_digits=3),
               correlation=plot_correlations(corr),
               ellipse=plot_correlations(corr; style=:ellipse, include_diagonal=false))
    return (; sigma, corr, results)
end

@testset "Covariance plot SVG" begin
    (; sigma, corr, results) = covariance_plot_svg_fixture()
    svg(figure) = sprint(show, MIME"image/svg+xml"(), figure)
    for (name, result) in pairs(results)
        @test showable(MIME"image/svg+xml"(), result)
        @test count("class=\"covariance-panel\"", svg(result)) == 2
        @test length(result) == 2
        data, meta = result
        @test data === result[:data] && meta === result[2]
        if haskey(ENV, "GLLVM_COVARIANCE_PLOT_SVG_DIR")
            write(joinpath(ENV["GLLVM_COVARIANCE_PLOT_SVG_DIR"], "$name.svg"), svg(result))
        end
    end
    @test isequal(plot_Sigma_table(sigma; format=:data), (; results.forest.data, results.forest.meta))
    @test plot_Sigma_heatmap(sigma; format=:data) isa NamedTuple
    @test plot_correlations(corr; format=:data) isa NamedTuple
    @test_throws ArgumentError plot_Sigma_heatmap(sigma; format=:unknown)
    for (name, class, n) in ((:forest, "interval", 2), (:forest, "point", 4),
            (:eyes, "eye", 2), (:matrix, "tile", 6), (:correlation, "interval", 2),
            (:ellipse, "ellipse", 8), (:ellipse, "star", 4))
        @test count("class=\"covariance-$class\"", svg(results[name])) == n
    end
    @test !occursin("covariance-interval", svg(plot_Sigma_table(sigma; show_intervals=false)))
    @test !occursin("covariance-cell-label", svg(plot_Sigma_heatmap(sigma; label=false)))
    @test occursin("A &amp; B", svg(plot_correlations(corr; title="A & B")))
    @test occursin("covariance-eye", svg(plot_correlations(corr; style=:raindrop)))
    @test count("covariance-ellipse", svg(plot_correlations(corr; style=:oval, triangle=:upper))) == 4
end

@testset "Covariance plots from ordinary wide and long Gaussian fits" begin
    wide = (; unit=1:36, red=[sin(i) + cos(i/2) for i in 1:36],
            green=[sin(i) - 0.5cos(i/3) for i in 1:36],
            blue=[-sin(i) + cos(i/4) for i in 1:36])
    fit = gllvm(:(responses(red, green, blue) ~ 1 + latent(1 | unit, d=1, unique=false)),
                wide; unit=:unit, family=GLLVModels.Normal())
    long = (; unit=repeat(wide.unit; inner=3),
            response=repeat(["red", "green", "blue"]; outer=length(wide.unit)),
            value=vec(permutedims(hcat(wide.red, wide.green, wide.blue))))
    long_fit = gllvm(@formula(value ~ 1), long; unit=:unit, response=:response,
                     family=GLLVModels.Normal(), K=1, keep_data=true)
    for model in (fit, long_fit), plotter in (plot_Sigma_table, plot_Sigma_heatmap, plot_correlations)
        figure = plotter(model)
        xml = sprint(show, MIME"image/svg+xml"(), figure)
        @test occursin("<svg", xml)
        @test Set(r.trait_i for r in figure.data) ⊆ Set(["red", "green", "blue"])
        @test all(r -> (hasproperty(r, :has_interval) ? !r.has_interval : true), figure.data)
    end
end
