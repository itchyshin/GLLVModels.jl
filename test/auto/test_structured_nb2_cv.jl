using GLLVModels, LinearAlgebra, Test

@testset "Structured NB2 held-block scoring" begin
    Y = [3 0 5]
    family = GLLVModels.NegativeBinomial(1.4, 0.5)
    sources = [SourceCovariance([0.8^abs(i-j) for i in 1:3, j in 1:3];
                                groups=1:3, name=:phy, mode=:indep)]
    design = ones(3, 1)
    function training_fit(data, restricted, train_design)
        @test data == [3;;]
        @test size(restricted[1].projection, 1) == 1
        @test train_design == ones(1, 1)
        return GLLVModels.LaplaceRankSourcesFit([log(3.0)], [fill(0.42, 1, 1)], Float64[],
            -2.27676573469017, 1, true, 0.0, 1, NamedTuple[], [1.4], Float64[], Float64[])
    end
    held_score = GLLVModels._structured_nb2_cv_score(Y, design, [1], sources, training_fit)
    @test held_score ≈ -4.4977513198682 atol=1e-9

    data = [2 0 1 3 4 2 3 1; 1 3 2 5 0 7 3 2; 4 2 0 4 2 5 0 1]
    groups = repeat(1:4; inner=2)
    sources = [
        SourceCovariance([0.8^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    ]
    ranks = (phy=[0, 1], tip=[1])
    folds = repeat(1:2; inner=4)
    @test_throws ArgumentError select_lv(data, sources; ranks, family, criterion=:blocked_cv, folds, iterations=0)
    @test_throws ArgumentError select_lv(data, sources; ranks, family, criterion=:blocked_cv,
                                         folds=[1, 2, 1, 1, 2, 2, 2, 2], site_groups=groups, iterations=0)
    result = select_lv(data, sources; ranks, family, criterion=:blocked_cv,
                       folds, site_groups=groups, iterations=0)
    @test !result.complete && result.best === nothing
    @test length(result.attempts) == 2
    @test all(row -> row.status === :incomplete && length(row.folds) == 2, result.attempts)
end
