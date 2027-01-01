using GLLVModels, LinearAlgebra, Test

struct NB1CapturedTraining <: Exception end

@testset "NB1 restart admission and training-only PCA" begin
    groups = repeat(1:5; inner=2)
    toeplitz_kernel(decay) = [decay^abs(i-j) for i in 1:5, j in 1:5]
    left = SourceCovariance(toeplitz_kernel(0.3); groups, name=:left, mode=:indep)
    right = SourceCovariance(toeplitz_kernel(0.7); groups, name=:right, mode=:indep)
    sources = [left, right]
    candidates = GLLVModels._structured_candidate_sources(sources, (left=1, right=1))
    y = Float64[
        4 2 3 8 2 12 8 2 1 4
        1 2 8 5 2 1 12 5 5 2
        4 6 2 8 2 8 5 4 3 1
    ]
    mask = trues(size(y))
    mask[1,1] = false
    training = findall(!=(1), groups)
    training_sources = GLLVModels._structured_training_sources(candidates, training)
    training_design = GLLVModels._trait_mean_design(size(y,1), length(training))
    y_train = y[:,training]
    mask_train = mask[:,training]
    mask_train[1,1] = false
    starts = GLLVModels._nb1_training_pc_starts(y_train, mask_train, training_sources, training_design)
    @test starts !== nothing
    @test length.(starts) == (18,18)
    y_train[1,1] = 10000
    @test starts == GLLVModels._nb1_training_pc_starts(y_train, mask_train, training_sources, training_design)
    mask_train[1,2] = false
    @test GLLVModels._nb1_training_pc_starts(y_train, mask_train, training_sources, training_design) === nothing

    tied = Float64[0 0 0 0 3 3 3 3; 0 0 3 3 0 0 3 3]
    tied_design = GLLVModels._trait_mean_design(size(tied)...)
    @test GLLVModels._nb1_training_pc_starts(tied, trues(size(tied)), training_sources, tied_design) === nothing

    design = GLLVModels._trait_mean_design(size(y)...)
    family = GLLVModels.NB1()
    function training_starts(Y)
        observed = GLLVModels._masked_canonical_rank_data(family, Y, mask)
        result = Ref{Any}(nothing)
        function capture(Y_train, _, train_mask, train_sources, train_design)
            result[] = GLLVModels._nb1_training_pc_starts(Y_train, train_mask, train_sources, train_design)
            throw(NB1CapturedTraining())
        end
        @test_throws NB1CapturedTraining GLLVModels._masked_canonical_cv_point(
            family, Y, nothing, mask, observed, design, training, candidates, capture)
        return result[]
    end
    original = training_starts(y)
    changed = copy(y)
    changed[:, groups .== 1] .+= 10_000
    @test original !== nothing
    @test original == training_starts(changed)

    options = (; ranks=(left=0:1,right=0:1), folds=groups, site_groups=groups, nb1_restarts=true)
    family_error = ArgumentError("nb1_restarts requires the NB1 response family")
    @test_throws family_error select_lv(y, sources; options..., mask, criterion=:blocked_cv)
    for unsupported in (GLLVModels.COMPoisson(), GLLVModels.TweedieED(1.0, 1.5),
                        GLLVModels.DeltaLogNormal(), GLLVModels.DeltaGamma())
        @test_throws family_error select_lv(y, sources; options..., mask, family=unsupported, criterion=:blocked_cv)
    end
    @test_throws ArgumentError select_lv(y, sources; options..., family=GLLVModels.NB1(), criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(y, sources; merge(options,(; site_groups=collect(1:10)))...,
                                         family=GLLVModels.NB1(), mask, criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(y, sources; options..., family=GLLVModels.NB1(),
                                         mask, criterion=:blocked_cv, iterations=2)
end
