using GLLVModels, Test

@testset "Confirmatory interval first crossing" begin
    # An outer bump can straddle the cutoff after an inner refit failed.
    # R uses the first outside point and cannot interpolate its inner gap.
    deviance = [0., NaN, 4., 1., 6.]
    curve = [(profile_value=Float64(i), objective=value, delta_deviance=value)
             for (i,value) in enumerate(deviance)]
    @test ismissing(GLLVModels._loading_bound(curve, 1, 3.))
    @test ismissing(GLLVModels._loading_bound(curve, -1, 3.))
    @test ismissing(GLLVModels._loading_bound(reverse(curve), -1, 3.))
    curve[2] = (profile_value=2., objective=2., delta_deviance=2.)
    @test GLLVModels._loading_bound(curve, 1, 3.) == 2.5
    empty_curve = [(profile_value=1., objective=NaN, delta_deviance=NaN)]
    @test ismissing(GLLVModels._loading_bound(empty_curve, 1, 3.))
end
