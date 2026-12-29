using DelimitedFiles, GLLVModels, Test

@testset "Retained cross-covariance table" begin
    fixtures = joinpath(@__DIR__, "..", "fixtures")
    raw = readdlm(joinpath(fixtures, "cross_lineage_p1_data.csv"), ',', Any; skipstart = 1)
    K, labels = readdlm(joinpath(fixtures, "cross_lineage_p1_K.csv"), ',', Float64; header = true)
    level_names = String.(vec(labels))
    trait_names = String.(unique(raw[:, 2]))
    y = reshape(Float64.(raw[:, 4]), length(trait_names), :)
    observations = raw[1:length(trait_names):end, 3]
    groups = Int[findfirst(==(name), level_names) for name in observations]
    source = SourceCovariance(K; name = :cross, groups, rank = 3)
    fit = gllvm(@formula(value ~ 1), y, NamedTuple(); sources = [source])
    selectors = (; level_names, trait_names, row_traits = (:h_defence, :h_size),
                 col_traits = "p_attack")
    levels = (; row_levels = ["H3", "H1"], col_levels = "P2")
    result = predict_cross_covariance(fit; level = :cross, selectors..., levels..., rho = 0.6)
    @test result.component == fill("cross", 4)
    @test result.row_level == ["H3", "H1", "H3", "H1"]
    @test result.col_level == fill("P2", 4)
    @test result.row_trait == ["h_defence", "h_defence", "h_size", "h_size"]
    @test result.col_trait == fill("p_attack", 4)
    @test result.covariance == result.kernel_value .* result.gamma_shape
    @test result.rho == fill(0.6, 4)
    @test all(result.kernel_includes_rho)
    @test result == predict_cross_covariance(fit; level = :phy, selectors..., levels..., rho = 0.6)

    positional = predict_cross_covariance(fit, K; level = :cross, row_levels = [3, 1],
        col_levels = [10], row_traits = [2, 1], col_traits = [4])
    @test keys(positional) == (:row_level, :col_level, :row_trait, :col_trait, :kernel_value,
                                :gamma_shape, :covariance)
    @test positional.row_level == [3, 3, 1, 1]
    @test result.covariance == positional.covariance[[1, 3, 2, 4]]

    generic = predict_cross_covariance(fit; level = :cross, row_levels = [3, 1], col_levels = [10],
                                       row_traits = [2, 1], col_traits = [4])
    @test generic.row_level == ["3", "1", "3", "1"]
    @test all(ismissing, generic.rho)
    @test all(!, generic.kernel_includes_rho)
    @test generic.covariance == result.covariance

    @test_throws ArgumentError predict_cross_covariance(fit; level = :unknown, selectors..., levels...)
    @test_throws ArgumentError predict_cross_covariance(fit; level = :cross, selectors...)
    @test_throws ArgumentError predict_cross_covariance(fit; level = :cross, selectors...,
                                                         row_levels = ["H1", :H1], col_levels = [10])
    @test_throws ArgumentError predict_cross_covariance(fit; level = :cross, selectors...,
                                                         row_levels = ["unknown"], col_levels = [10])
    @test_throws ArgumentError predict_cross_covariance(fit; level = :cross, selectors..., levels..., rho = 1.1)
    bad_labels = merge(selectors, (; level_names = fill("dup", size(K, 1))))
    @test_throws ArgumentError predict_cross_covariance(fit; level = :cross, bad_labels..., levels...)
end
