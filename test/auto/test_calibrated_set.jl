using Test, GLLVModels

@testset "experimental calibrated set bookkeeping" begin
    grid = [0.,.25,.5,.75,1.]
    f = GLLVModels._calibrated_components
    s = f(grid,[true,false,missing,false,true])
    @test s.status == :partial_set
    @test s.components == [0. .125; .875 1.]
    @test f(grid,trues(5)).status == :full_range
    @test f(grid,falses(5)).status == :empty_set
    @test_throws ArgumentError f([.1,1.],[true,true])
end


@testset "experimental denominator and gap states" begin
    status = GLLVModels._calibrated_fit_status
    @test status(0,:ok) == :undefined_fraction
    @test status(.1,:uncertified_fraction) == :unresolved_fit
    @test isnothing(status(.1,:ok))
    set = GLLVModels._calibrated_components(collect(0:.25:1),[true,false,false,false,true])
    @test set.status == :resolved_set
    @test size(set.components,1) == 2
end
