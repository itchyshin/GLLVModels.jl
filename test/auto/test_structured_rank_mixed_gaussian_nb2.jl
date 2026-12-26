using GLLVModels, LinearAlgebra, DelimitedFiles, Logging, Test

@testset "Gaussian and NB2 named ranks" begin
    G = GLLVModels
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    data, _ = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-nb2.csv"), ','; header=true)
    K = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-nb2-kernel.csv"), ',', Float64)
    groups, folds = Int.(data[:, 1]), Int.(data[:, 2])
    Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, size(K)...); groups, name=:tip, mode=:indep)]
    opts = (; family=[G.Normal(), G.NegativeBinomial(2, 0.5), G.NegativeBinomial(4, 0.5)],
            ranks=(phy=0:1, tip=0:1), site_groups=groups)

    ic = select_lv(Y, sources; opts..., criterion=:bic)
    automatic = fit_gllvm(Y, auto_rank.(sources); family=opts.family, ranks=(0:1, 0:1),
                          criterion=:bic, return_selection=true)
    @test [row.bic for row in automatic.selection.attempts] ≈ [row.bic for row in ic.attempts]
    @test automatic.selection.best.ranks == ic.best.ranks
    @test automatic.fit.parameters ≈ ic.best.fit.parameters
    @test automatic.selection.bic_sample_sizes == (; cells=468, sites=40)
    @test automatic.selection.bic_site_basis === :site_groups
    cv = select_lv(Y, sources; opts..., criterion=:blocked_cv, folds)
    @test ic.complete && cv.complete && !cv.provisional
    @test ic.observation_mask == cv.observation_mask == .!ismissing.(Y)
    @test [r.npar for r in ic.attempts] == [12, 15, 15, 18]
    @test length(cv.attempts) == 4
    for r in ic.attempts
        @test r.nobs == 468
        @test r.bic ≈ -2r.loglik + log(468) * r.npar
        @test r.fit.gaussian_sd > 0
        @test length(r.fit.sizes) == 2 && all(>(0), r.fit.sizes)
    end
    for r in cv.attempts
        @test length(r.folds) == 4
        @test all(f -> f.n_train == 351 && f.n_held == 117 && isfinite(f.log_score), r.folds)
        @test r.blocked_cv ≈ -sum(f -> f.log_score, r.folds)
    end
    logger = Test.TestLogger()
    fit = with_logger(logger) do
        fit_gllvm(Y, sources; opts..., criterion=:blocked_cv, folds)
    end
    logged = only(filter(log -> haskey(log.kwargs, :selection), logger.logs)).kwargs[:selection]
    @test logged.attempts == cv.attempts
    @test fit.parameters == cv.best.fit.parameters

    compare_zero(data) = select_lv(data, sources; opts..., ranks=(phy=0:0, tip=0:0),
                                   criterion=:blocked_cv, folds)
    discrete = copy(Y)
    discrete[1, folds .== 1] .= missing
    discrete_cv = compare_zero(discrete)
    @test discrete_cv.complete
    held = first(only(discrete_cv.attempts).folds)
    @test held.n_held == 78 && held.log_score <= 0

    no_count = copy(Y)
    no_count[3, (folds .!= 1) .& .!ismissing.(Y[3, :])] .= 0
    failed = compare_zero(no_count)
    @test !failed.complete && failed.best === nothing
    fold = first(only(failed.attempts).folds)
    @test ismissing(fold.log_score)
    @test occursin("positive observed count", fold.message)
end

@testset "Gaussian and NB2 normalized likelihood" begin
    G = GLLVModels
    family = G._mixed_rank_response([G.Normal(), G.NegativeBinomial(2, 0.5),
                                     G.NegativeBinomial(4, 0.5)], 3)
    y = [0.0, .2, 5.0, 1.0]
    traits = [2, 1, 3, 2]
    beta = [.19, .8, 1.6]
    design = G._trait_mean_design(3, 1)[traits, :]
    log_dispersion = log.([.25, 2, 4])
    point = G._dispersed_rank_mode_value(family, y, ones(4), design,
        zeros(4, 4), beta, log_dispersion, nothing; traits)
    expected = G.logpdf(G.Normal(.19, .25), .2)
    for (count, eta, size) in ((0, .8, 2), (5, 1.6, 4), (1, .8, 2))
        expected += G.logpdf(G.NegativeBinomial(size, size / (size + exp(eta))), count)
    end
    @test point.value ≈ expected atol=1e-10
end
