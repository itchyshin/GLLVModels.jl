using GLLVModels, LinearAlgebra, DelimitedFiles, Logging, Test

@testset "Gaussian, Gamma, NB2 and Bernoulli ranks" begin
    G = GLLVModels
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    data, _ = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-gamma-nb2-bernoulli.csv"), ','; header=true)
    K = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-nb2-kernel.csv"), ',', Float64)
    groups, folds = Int.(data[:, 1]), Int.(data[:, 2])
    Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, size(K)...); groups, name=:tip, mode=:indep)]
    opts = (; family=[G.Normal(), G.NegativeBinomial(2, 0.5), G.Gamma(3, 1), G.Bernoulli()],
            ranks=(phy=0:1, tip=0:1), site_groups=groups)

    ic = select_lv(Y, sources; opts..., criterion=:bic)
    automatic = fit_gllvm(Y, auto_rank.(sources); family=opts.family, ranks=(0:1, 0:1),
                          criterion=:bic, return_selection=true)
    @test [row.bic for row in automatic.selection.attempts] ≈ [row.bic for row in ic.attempts]
    @test automatic.selection.best.ranks == ic.best.ranks
    @test automatic.fit.parameters ≈ ic.best.fit.parameters
    @test automatic.selection.bic_sample_sizes == (; cells=624, sites=40)
    @test automatic.selection.bic_site_basis === :site_groups
    cv = select_lv(Y, sources; opts..., criterion=:blocked_cv, folds)
    @test ic.complete && cv.complete && !cv.provisional
    @test ic.observation_mask == cv.observation_mask == .!ismissing.(Y)
    @test [r.npar for r in ic.attempts] == [15, 19, 19, 23]
    @test length(cv.attempts) == 4
    for r in ic.attempts
        @test r.nobs == 624
        @test r.bic ≈ -2r.loglik + log(624) * r.npar
        @test r.fit.gaussian_sd > 0
        @test length(r.fit.shapes) == 1 && only(r.fit.shapes) > 0
        @test length(r.fit.sizes) == 1 && all(>(0), r.fit.sizes)
    end
    for r in cv.attempts
        @test length(r.folds) == 4
        @test all(f -> f.n_train == 468 && f.n_held == 156 && isfinite(f.log_score), r.folds)
        @test r.blocked_cv ≈ -sum(f -> f.log_score, r.folds)
    end
    logger = Test.TestLogger()
    fit = with_logger(logger) do
        fit_gllvm(Y, sources; opts..., criterion=:blocked_cv, folds)
    end
    logged = only(filter(log -> haskey(log.kwargs, :selection), logger.logs)).kwargs[:selection]
    @test logged.attempts == cv.attempts
    @test fit.parameters == cv.best.fit.parameters

    invalid = copy(Y)
    invalid[4, (folds .!= 1) .& .!ismissing.(Y[4, :])] .= 0
    failed = select_lv(invalid, sources; family=opts.family, ranks=(0, 0),
                       criterion=:blocked_cv, folds)
    @test !failed.complete && failed.best === nothing
    @test occursin("both outcomes", first(only(failed.attempts).folds).message)
end
