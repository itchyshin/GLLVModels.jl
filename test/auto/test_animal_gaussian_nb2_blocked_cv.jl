using GLLVModels, LinearAlgebra, DelimitedFiles, Test

@testset "Gaussian–NB2 animal CV matches the source selector" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    data, _ = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-nb2.csv"), ','; header=true)
    A = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-nb2-kernel.csv"), ',', Float64)
    groups, folds = Int.(data[:, 1]), Int.(data[:, 2])
    Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
    sources = [SourceCovariance(A; groups, name=:animal, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, size(A)...); groups, name=:tip, mode=:indep)]
    family = [GLLVModels.Normal(), GLLVModels.NegativeBinomial(2, 0.5),
              GLLVModels.NegativeBinomial(4, 0.5)]
    formula = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=true) +
                 latent(0 + trait | site, d="auto", unique=true))
    auto = gllvm(formula, Y, (; site=groups); family, kernel_env=(;A),
                 kernel_labels=axes(A, 1), ranks=(animal=0:1, tip=0:1),
                 criterion=:blocked_cv, folds, return_selection=true)
    cv = auto.selection
    @test auto.fit.parameters == cv.best.fit.parameters
    @test cv.complete && !cv.provisional
    @test cv.observation_mask == .!ismissing.(Y)
    @test length(cv.attempts) == 4
    for row in cv.attempts
        @test length(row.folds) == 4
        @test all(f -> f.n_train == 351 && f.n_held == 117 && isfinite(f.log_score), row.folds)
        @test row.blocked_cv ≈ -sum(f -> f.log_score, row.folds)

    end
    explicit = select_lv(Y, sources; family, ranks=(animal=0:1, tip=0:1),
                         site_groups=groups, criterion=:blocked_cv, folds)
    @test cv.best.ranks == explicit.best.ranks == (animal=1, tip=1)
    @test [getproperty.(row.folds, :log_score) for row in cv.attempts] ==
          [getproperty.(row.folds, :log_score) for row in explicit.attempts]
    invalid = copy(Y)
    for column in eachindex(folds)
        if folds[column] != 1 && !ismissing(invalid[2,column])
            invalid[2,column] = 0
        end
    end
    incomplete = gllvm(formula, invalid, (; site=groups); family, kernel_env=(;A),
                       kernel_labels=axes(A,1), ranks=(animal=[0],tip=[0]),
                       criterion=:blocked_cv, folds, return_selection=true)
    @test !incomplete.selection.complete
    @test incomplete.selection.best === nothing
    @test incomplete.fit === nothing
    @test ismissing(first(only(incomplete.selection.attempts).folds).log_score)
end
