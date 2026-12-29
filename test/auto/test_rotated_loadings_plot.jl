using GLLVModels, Test

@testset "Rotated loading SVG" begin
    table = (; level=["unit", "unit"], trait=["b", "a"], axis=["LV1", "LV1"],
             loading=[0.3, -0.8], abs_loading=[0.3, 0.8], axis_share=[1.0, 1.0],
             rotation=["none", "none"], order_axes=[false, false],
             sign_anchor=["none", "none"], anchor_trait=[missing, missing],
             loading_scale=["raw", "raw"])

    figure = plot_rotated_loadings(table; sort=:response, show_values=false)
    @test figure.meta.xlabels == ["LV1 (100%)"]
    @test figure.meta.ylabels == ["a", "b"]
    @test figure.meta.rotation_status == "rotation_ambiguous_loadings"
    @test all(row.loading_scale == "raw" for row in figure.data)
    svg = repr(MIME"image/svg+xml"(), figure)
    @test length(findall("class=\"loading-tile\"", svg)) == 2
    @test !occursin("class=\"loading-value\"", svg)
end
