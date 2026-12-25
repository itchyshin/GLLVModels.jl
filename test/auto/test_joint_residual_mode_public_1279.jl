using Test
using GLLVModels
using LinearAlgebra
using SparseArrays

# The public fit_gllvm route hands residual_mode to the joint phylogenetic and grouping fitter.
@testset "fit_gllvm forwards residual_mode to the joint grouping route (#1279)" begin
    Q = sparse(Matrix{Float64}(I, 3, 3))
    phy = PrecisionPhy(findnz(Q)..., 3, 3, ["t1", "t2", "t3"], 0.0, 1.0, collect(1:3))
    Y = [0.4 -0.2 0.9 0.1 -0.6 0.3; -0.5 0.8 0.2 -0.1 0.6 -0.9]
    common = (; phylo = phy, species_id = [1, 2, 3, 1, 2, 3], unit = [1, 1, 2, 2, 3, 3],
        grouping = [GroupingTerm(:unit; mode = :indep, common = false)], iterations = 0)

    default = fit_gllvm(Y; common...)
    trait = fit_gllvm(Y; common..., residual_mode = :trait)
    shared = fit_gllvm(Y; common..., residual_mode = :shared)

    @test default.residual_mode === :trait
    @test default.parameters == trait.parameters
    @test default.loglik === trait.loglik
    @test shared.residual_mode === :shared
    @test length(shared.parameters) == length(default.parameters) - 1
    @test allequal(shared.residual_variance)
    @test_throws ArgumentError fit_gllvm(Y; common..., residual_mode = :pooled)
end
