using GLLVModels, LinearAlgebra, Test

@testset "Structured grouped-binomial held-block scoring" begin
    family = GLLVModels.Binomial()
    Y, N = [4 3 6], [11 7 9]
    source = SourceCovariance(0.65 .* [0.8^abs(i-j) for i in 1:3, j in 1:3];
                              groups=1:3, name=:phy, mode=:indep)
    design = Matrix{Float64}(I, 3, 3)
    function train(data, trials, sources, train_design)
        @test data == [4;;] && trials == [11;;]
        @test size(only(sources).projection, 1) == 1
        @test train_design == [1.0 0 0]
        return GLLVModels.LaplaceRankSourcesFit([-0.3, -0.1, 0.15], [ones(1, 1)], Float64[],
            -1.93935926918026, 1, true, 0.0, 1, NamedTuple[], Float64[], Float64[], Float64[])
    end
    evaluate(data, counts) =
        GLLVModels._structured_canonical_cv_score(data, counts, design, [1], [source], family, train)
    @test evaluate(Y, N) ≈ -3.34683956872832 atol=1e-9
    @test evaluate(Y, [11 9 10]) ≈ -3.61065964951082 atol=1e-9
    @test evaluate([4 0 8], [11 7 8]) ≈ -8.65675837403451 atol=1e-9

    data = [2 0 1 3 4 2 3 1; 1 3 2 5 0 7 3 2; 4 2 0 4 2 5 0 1]
    groups = repeat(1:4; inner=2)
    sources = [
        SourceCovariance([0.8^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    ]
    ranks = (phy=0:1, tip=[1])
    folds = repeat(1:2; inner=4)
    N = fill(9, size(data))
    options = (; ranks, family, criterion=:blocked_cv, iterations=0)
    @test_throws ArgumentError select_lv(data, sources; options..., N, folds)
    mixed_trials = copy(N)
    mixed_trials[1, 1] = 1
    @test_throws ArgumentError select_lv(data .> 0, sources; options..., N=mixed_trials, folds, site_groups=groups)
    @test_throws ArgumentError select_lv(data, sources; options..., N=N[:, 2:end], folds, site_groups=groups)
    @test_throws ArgumentError select_lv(data, sources; options..., N,
                                         folds=[1, 2, 1, 1, 2, 2, 2, 2], site_groups=groups)
    result = select_lv(data, sources; options..., N, folds, site_groups=groups)
    @test !result.complete && result.best === nothing
    @test length(result.attempts) == 2
    @test all(row -> row.status === :incomplete && length(row.folds) == 2, result.attempts)

    two_groups = repeat(1:2; inner=4)
    shared = SourceCovariance([1.0 0.8; 0.8 1.0]; groups=two_groups, name=:phy, mode=:indep)
    insufficient = select_lv(data, [shared]; family, criterion=:blocked_cv, N,
                              ranks=(phy=[0],), folds=two_groups, site_groups=two_groups, iterations=0)
    @test !insufficient.complete && insufficient.best === nothing
    @test all(fold -> ismissing(fold.log_score) && occursin("at least two groups", fold.message),
              only(insufficient.attempts).folds)
end
