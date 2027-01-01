using GLLVModels, Test, Random, LinearAlgebra
using GLLVModels: PrecisionPhy, random_balanced_tree, GroupingTerm

# `residual_mode` through the public route `fit_gllvm(...; phylo, grouping)`: one residual variance
# for all traits is a constrained version of one per trait (refs #1115).
@testset "fit_gllvm: residual_mode with phylo and grouping" begin
    rng = MersenneTwister(1115)
    phy = PrecisionPhy(random_balanced_tree(8; branch_length = 0.3))
    p, m = 2, 48
    species = repeat(1:8, inner = 6)
    unit = repeat(1:12, outer = 4)
    a, u = randn(rng, 8), 0.5 .* randn(rng, p, 12)
    Y = [[0.8, 0.5][t] * a[species[i]] + u[t, unit[i]] + [0.4, 0.9][t] * randn(rng) for t in 1:p, i in 1:m]
    call(; kw...) = fit_gllvm(Y; family = GLLVModels.Normal(), phylo = phy, species_id = species,
                              grouping = [GroupingTerm(:unit; mode = :indep)], unit = unit, kw...)
    default, trait, shared = call(), call(residual_mode = :trait), call(residual_mode = :shared)
    @test default.residual_mode === :trait
    @test default.parameters == trait.parameters
    @test default.loglik === trait.loglik
    @test shared isa JointPhyloGroupedGaussianFit
    @test shared.residual_mode === :shared
    @test allequal(shared.residual_variance)
    @test !allequal(trait.residual_variance)
    @test length(shared.parameters) == length(trait.parameters) - (p - 1)
    # The shared model is nested in the per-trait one, and these data have unequal residuals.
    @test shared.loglik < trait.loglik
    @test_throws ArgumentError call(residual_mode = :pooled)
    # The mask refusal of the route still comes first.
    @test_throws ArgumentError call(residual_mode = :shared, mask = trues(p, m))
end
