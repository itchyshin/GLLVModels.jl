module TestW22aPlotDataApiParity
using Test, Random, GLLVModels

@testset "Covariance plot data API" begin
    s = [(level=:B_slope, trait_i=:a, trait_j=:b, estimate=0.6, lower=0.2, upper=0.8,
          matrix=:R, component=:total, diagonal=false, triangle=:upper)]
    c = [(tier=:B, trait_i="a", trait_j="b", correlation=0.6, lower=0.2, upper=0.8, method="wald")]
    for (f, rows) in ((plot_Sigma_table, s), (plot_Sigma_heatmap, s), (plot_correlations, c))
        @test isequal(f(rows; link_residual="none").data, f(rows; link_residual=:auto).data)
        @test_throws ArgumentError f(rows; link_residual=:always)
        @test_throws ArgumentError f(rows; include_diagonal=1)
    end
    for (f, rows) in ((plot_Sigma_table, s), (plot_correlations, c))
        eye = f(rows; style="raindrop", raindrop_level=0.9)
        @test eye.data[1].has_confidence_eye && !eye.data[1].draw_interval
        @test eye.meta.interval_status == "provided"
        @test_throws ArgumentError f(rows; style=:eye, eye_level=1)
    end
    h = plot_Sigma_heatmap(s; label=false, label_digits=3.0, title="Test")
    @test h.meta.level == ["unit_slope"] && h.meta.is_correlation
    @test h.meta.rotation_status == "rotation_invariant"
    @test !h.meta.label && h.data[1].label == "0.600" && h.meta.title == "Test"
    for (f, rows) in ((plot_Sigma_heatmap, s), (plot_correlations, c))
        for digits in (true, -1, 1.1, Inf, NaN, missing, "2")
            @test_throws ArgumentError f(rows; label_digits=digits)
        end
        @test_throws ArgumentError f(rows; label=1)
        @test_throws ArgumentError f(rows; subtitle=[:bad])
    end
    m = plot_correlations(c; style="oval", matrix_layout=:estimate_ci)
    @test m.meta.type == "correlations_ellipse"
    @test getproperty.(m.data, :label) == ["0.60", "[0.20, 0.80]", "1", "1"]
    @test m.meta.interval_status == "partial"
    @test only(plot_correlations(c; style=:heatmap, triangle="lower", include_diagonal=false).data).row_trait == "b"
    both = [c[1], merge(c[1], (tier=:W,))]
    @test plot_correlations(both; style=:heatmap, matrix_layout="levels").meta.layout_levels == ["unit", "unit_obs"]
    @test_throws ArgumentError plot_correlations(both; style=:heatmap, facet=:none)
    @test_throws ArgumentError plot_correlations(c; style=:ellipse, matrix_layout=:levels)
    @test_throws ArgumentError plot_correlations([c[1], merge(c[1], (correlation=0.3,))]; style=:heatmap)
    @test_throws ArgumentError plot_correlations(c; method=:bad)

    rng = Random.Xoshiro(22)
    Y = randn(rng, 4, 60) .+ [1.0, 0.8, -0.6, 0.3] .* randn(rng, 1, 60)
    fit = fit_gaussian_gllvm(Y; K=2)
    boundary = fit_gaussian_gllvm(Y; K=1)
    edges = plot_correlations(boundary; method=:wald, n_eff=60).data
    @test all(r -> abs(r.correlation) < 1 || (isnan(r.lower) && isnan(r.upper)), edges)
    @test all(r -> r.method == "(unavailable)" && !r.has_interval,
              plot_correlations(fit; method=:wald).data)
    for (entries, n) in zip((:upper, :unique, :all, :offdiag, :lower, :diag), (6, 10, 16, 12, 6, 4))
        a = plot_Sigma_table(fit; entries, include_diagonal=true, level=[:B, "unit"])
        b = plot_Sigma_heatmap(fit; entries=SubString(String(entries)), level="all")
        @test length(a.data) == length(b.data) == n
    end
    @test length(plot_correlations(fit; tier="all").data) == 6
    diag_fit = fit_gaussian_gllvm(Y; K=1, has_diag=true)
    @test unique(getproperty.(plot_correlations(diag_fit).data, :tier)) == ["unit"]
    @test plot_Sigma_table(fit; trait_names=("t$i" for i in 1:4)).data[1].trait_i isa String
    @test length(plot_correlations(fit; tier=[:B, "unit"], pair=(:trait_1, :trait_2)).data) == 1
    @test isequal(plot_correlations(fit; pair=[2.0, 1.0]).data,
                  plot_correlations(fit; pair=("trait_1", "trait_2")).data)
    for pair in ((0, 2), (1, 5), (1, 1), (1, 2.5), (:a, 1), (1, Inf), (true, 2))
        @test_throws ArgumentError plot_correlations(fit; pair)
    end
    @test_throws ArgumentError plot_correlations(fit; n_eff=3)
    @test_throws ArgumentError plot_correlations(fit; method=:profile)
    z = plot_correlations(fit; method="fisher-z", n_eff=60)
    @test z.meta.interval_status == "provided"
    @test all(r -> r.lower < r.correlation < r.upper && r.interval_status == "heuristic_unvalidated", z.data)
    @test first(z.data).lower ≈ tanh(atanh(first(z.data).correlation) - 1.959963984540054 / sqrt(57))
    @test getproperty.(plot_correlations(fit; method=:wald, n_eff=60).data, :upper) == getproperty.(z.data, :upper)
end

# A categorical column or vector is not an AbstractString but converts to String.
struct _W22aCategory
    name::String
end
Base.convert(::Type{String}, x::_W22aCategory) = x.name

@testset "plot data: names that convert to String (2190)" begin
    y = reshape([1.0, 0.8, -0.6, 0.4], 4, 1) * randn(MersenneTwister(2190), 1, 60) .+
        0.5 .* randn(MersenneTwister(2191), 4, 60)
    fit = fit_gaussian_gllvm(y; K = 1)
    plain = ["a", "b", "c", "d"]
    wrapped = _W22aCategory.(plain)
    ref = plot_Sigma_table(fit; trait_names = plain)
    got = plot_Sigma_table(fit; trait_names = wrapped)
    @test [r.pair_label for r in got.data] == [r.pair_label for r in ref.data]
    pair = (_W22aCategory("a"), _W22aCategory("b"))
    @test only(plot_correlations(fit; trait_names = wrapped, pair).data).pair_label ==
          only(plot_correlations(fit; trait_names = plain, pair = ("a", "b")).data).pair_label

    row_matrix = permutedims(plain)
    @test only(plot_correlations(fit; trait_names = row_matrix, pair = ("a", "c")).data).pair_label ==
          only(plot_correlations(fit; trait_names = plain, pair = ("a", "c")).data).pair_label

    rows = [(tier = "unit", trait_i = "a", trait_j = "b", correlation = 0.4, lower = 0.1,
             upper = 0.6, method = "given")]
    cat = [merge(rows[1], (tier = _W22aCategory("unit"),))]
    @test plot_correlations(cat).meta.level == plot_correlations(rows).meta.level

    sigma = [(level = "unit", trait_i = "a", trait_j = "b", estimate = 0.4, matrix = "R",
              component = "total", diagonal = false, triangle = "upper")]
    catsigma = [merge(sigma[1], (level = _W22aCategory("unit"), matrix = _W22aCategory("R")))]
    @test plot_Sigma_heatmap(catsigma).meta.is_correlation
    @test plot_Sigma_heatmap(catsigma).meta.level == plot_Sigma_heatmap(sigma).meta.level

    @test_throws ArgumentError plot_Sigma_table(fit; trait_names = [1, 2, 3, 4])
    @test_throws ArgumentError plot_Sigma_table(fit; trait_names = "abcd")
end
end # module
