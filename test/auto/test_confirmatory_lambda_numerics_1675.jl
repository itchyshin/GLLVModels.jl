using GLLVModels, LinearAlgebra, Test

@testset "Varimax accepts a zero loading row" begin
    L = [1.0 0.0; 0.0 0.0; 0.2 1.0]
    rotation = GLLVModels._slc_stats_varimax(L)
    @test all(isfinite, rotation)
    @test rotation' * rotation ≈ I
end

@testset "Auto anchors skip groups with no species" begin
    constraints = @test_logs (:warn, r"absent.*no matching species") (
        confirmatory_lambda(["a"], ["A"], 1;
            loads_on=["absent" => 1, "A" => 1], anchors=nothing)
    )
    @test constraints == ones(1, 1)
end
