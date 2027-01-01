using Test, GLLVModels

@testset "COM-Poisson rank scoring needs a measurement for every trait" begin
    Y = [1 2; 0 3]
    measured = Bool[1 1; 0 0]
    @test_throws ArgumentError GLLVModels._compoisson_rank_observed(Y, measured)

    # A single measured zero is enough for scoring, even if fitting needs more.
    measured[2, 1] = true
    observed = GLLVModels._compoisson_rank_observed(Y, measured)
    @test observed.traits == [1, 2, 1]
    @test observed.y == [1.0, 0.0, 2.0]
end
