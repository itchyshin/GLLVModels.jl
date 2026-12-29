using GLLVModels, Test

@testset "Loading confidence-eye SVG" begin
    table = (; trait=["a","b"], axis=["LV1","LV1"], estimate=[0.5,-0.1], se=[missing,0.2],
             lower=[0.2,-0.4], upper=[0.8,0.2], pinned=[true,false], pd_hessian=[false,false],
             loading_scale=["standardized","standardized"])
    figure = plot_loadings_confidence_eye(table; null_region=(-0.15,0.15))
    @test figure.meta.show_eyes
    @test length(figure.data[1].lens.y) == 120
    @test figure.data[1].label == "Pinned"
    @test figure.data[2].label == "CI overlaps null"
    svg = repr(MIME"image/svg+xml"(),figure)
    @test length(findall("class=\"confidence-lens\"", svg)) == 2
    @test length(findall("class=\"null-band\"", svg)) == 1
    hollow = plot_loadings_confidence_eye(merge(table,(; lower=[0.2,missing], upper=[0.8,missing])))
    @test !hollow.meta.show_eyes
    @test length(findall("class=\"loading-estimate\"", repr(MIME"image/svg+xml"(),hollow))) == 2
end
