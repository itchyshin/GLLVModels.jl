# Plot-data preparers for the ordination figures (#168). Makie is not loaded here:
# the figure functions are only checked as empty stubs.
using GLLVModels, Test, Random

@testset "ordination plot data (#168)" begin
    Random.seed!(168)
    p, K, n = 6, 3, 60
    Y = 0.6 .* randn(p, K) * randn(K, n) .+ 0.5 .* randn(p, n)
    fit = fit_gaussian_gllvm(Y; K = K)
    o = ordiplot(fit, Y)

    @testset "latent scores" begin
        d = latent_scores_plot_data(fit, Y)
        @test length(d.data) == n * K
        @test d.meta.n_sites == n && d.meta.n_axes == K
        @test d.meta.axis_prop ≈ o.axis_prop
        for r in d.data
            i = findfirst(==(r.site), o.site_labels)
            @test r.score ≈ o.sites[i, r.axis]
            @test r.axis_label == "LV$(r.axis)"
        end
    end

    @testset "loadings" begin
        traits = ["t$t" for t in 1:p]
        d = loadings_plot_data(fit, Y; trait_names = traits)
        @test length(d.data) == p * K
        @test d.meta.n_traits == p && d.meta.n_axes == K
        for r in d.data
            t = findfirst(==(r.trait), traits)
            @test r.loading ≈ o.species[t, r.axis]
        end
        raw = loadings_plot_data(fit, Y; rotate = false)
        @test [r.loading for r in raw.data if r.axis == 1] ≈ getLoadings(fit; rotate = false)[:, 1]
    end

    @testset "biplot" begin
        d = biplot_plot_data(fit, Y; axes = (1, 3))
        @test [r.x for r in d.data.sites] ≈ o.sites[:, 1]
        @test [r.y for r in d.data.sites] ≈ o.sites[:, 3]
        @test [r.x for r in d.data.species] ≈ o.species[:, 1]
        @test [r.y for r in d.data.species] ≈ o.species[:, 3]
        @test d.data.species[2].label == "sp 2"
        @test d.meta.axes == (1, 3)
        @test d.meta.axis_labels == ("LV1", "LV3")
        @test collect(d.meta.axis_prop) ≈ o.axis_prop[[1, 3]]
        @test d.meta.arrow_scale ≈
              0.9 * maximum(abs, o.sites[:, [1, 3]]) / maximum(abs, o.species[:, [1, 3]])
    end

    @testset "bad input" begin
        @test_throws ArgumentError biplot_plot_data(fit, Y; axes = (1, 4))
        @test_throws ArgumentError biplot_plot_data(fit, Y; axes = (2, 2))
        @test_throws ArgumentError biplot_plot_data(fit, Y; species_labels = ["a"])
        @test_throws ArgumentError latent_scores_plot_data(fit, Y; site_labels = ["a"])
        @test_throws ArgumentError loadings_plot_data(fit, Y; trait_names = ["a"])
        one_axis = fit_gaussian_gllvm(Y; K = 1)
        @test_throws ArgumentError biplot_plot_data(one_axis, Y)
        @test length(loadings_plot_data(one_axis, Y).data) == p
    end

    @testset "figure stubs" begin
        for f in (biplot_figure, latent_scores_figure, loadings_figure)
            @test f isa Function
            # No method until Makie is loaded (the extension adds them).
            Base.get_extension(GLLVModels, :GLLVMMakieExt) === nothing &&
                @test isempty(methods(f))
        end
    end
end
