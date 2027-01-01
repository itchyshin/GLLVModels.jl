using DelimitedFiles, GLLVModels, LinearAlgebra, Logging, Test

@testset "Gaussian, Poisson and Gamma named ranks" begin
    G = GLLVModels
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    data, _ = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-poisson-gamma.csv"), ','; header=true)
    K = readdlm(joinpath(assets, "structured-rank-mixed-poisson-gamma-kernel.csv"), ',', Float64)
    groups, folds = Int.(data[:, 1]), Int.(data[:, 2])
    Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
    measured = .!ismissing.(Y)
    @test count(measured) == 392
    sources = [SourceCovariance(K + 1e-8I; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, size(K)...); groups, name=:tip, mode=:indep)]
    family = [G.Normal(), G.Gamma(), G.Normal(), G.Poisson(), G.Gamma()]
    options = (; family, ranks=(phy=0:1, tip=0:1), site_groups=groups)
    ic = select_lv(Y, sources; options..., criterion=:bic)
    @test ic.complete && !ic.provisional
    @test ic.observation_mask == measured
    @test length(ic.attempts) == 4
    @test [row.npar for row in ic.attempts] == [18, 23, 23, 28]
    @test ic.best.ranks == (phy=1, tip=1)
    @test minimum(r -> r.bic_sites, ic.attempts) == ic.best.bic_sites
    for row in ic.attempts
        @test row.status === :ok && row.nobs == count(measured)
        @test row.aic ≈ -2row.loglik + 2row.npar
        @test row.bic ≈ -2row.loglik + log(392) * row.npar
        @test row.bic_sites ≈ -2row.loglik + log(40) * row.npar
        @test isfinite(row.fit.gaussian_sd) && row.fit.gaussian_sd > 0
        @test length(row.fit.shapes) == 2 && all(>(0), row.fit.shapes)
        @test isempty(row.fit.sizes)
    end

    cv = select_lv(Y, sources; options..., criterion=:blocked_cv, folds)
    @test cv.complete && cv.refit_message === nothing && !cv.provisional
    @test cv.observation_mask == measured
    @test cv.best.ranks == (phy=1, tip=1)
    @test G.nobs(cv.best.fit) == count(measured)
    @test cv.best.fit.parameters == ic.best.fit.parameters
    @test length(cv.attempts) == 4
    for row in cv.attempts
        @test row.status === :ok && length(row.folds) == 4
        @test [f.fold for f in row.folds] == collect(1:4)
        @test all(f -> isfinite(f.log_score) && f.message === nothing, row.folds)
        @test all(f -> f.n_train == 294 && f.n_held == 98, row.folds)
        @test all(f -> f.groups_train == 30 && f.groups_held == 10, row.folds)
        @test row.blocked_cv ≈ -sum(f -> f.log_score, row.folds)
    end

    ic_signature(row) = (row.ranks, row.status, row.message, row.loglik, row.npar,
                         row.nobs, row.aic, row.bic, row.bic_sites)
    for (explicit, kwargs) in ((ic, (; criterion=:bic)), (cv, (; criterion=:blocked_cv, folds)))
        logger = Test.TestLogger()
        shortcut = with_logger(logger) do
            fit_gllvm(Y, sources; options..., kwargs...)
        end
        logged = only(filter(log -> haskey(log.kwargs, :selection), logger.logs)).kwargs[:selection]
        @test logged.best.ranks == explicit.best.ranks
        @test logged.observation_mask == measured
        @test shortcut.parameters == logged.best.fit.parameters == explicit.best.fit.parameters
        if explicit.criterion === :bic
            @test ic_signature.(logged.attempts) == ic_signature.(explicit.attempts)
        else
            @test logged.attempts == explicit.attempts
        end
    end

    # The last Gamma trait appears in the full data and the first held fold.
    unavailable_training = copy(Y)
    unavailable_training[5, folds .!= 1] .= missing
    failed = select_lv(unavailable_training, sources; family, site_groups=groups,
        ranks=(phy=0:0, tip=0:0), criterion=:blocked_cv, folds)
    @test !failed.complete && failed.best === nothing && !failed.provisional
    failed_row = only(failed.attempts)
    @test failed_row.status === :incomplete
    @test ismissing(first(failed_row.folds).log_score)
    @test occursin("trait row 5 has none", first(failed_row.folds).message)
end
