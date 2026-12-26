using GLLVModels
using LinearAlgebra
using Logging
using Test

@testset "structured fit shortcut delegates to the selector" begin
    Y = [0.2 0.4 0.1 1.2 1.5 0.7 -0.3 -0.2 0.0 0.8;
         0.5 0.9 0.3 1.7 2.2 0.8  0.1 -0.6 0.5 1.2;
         0.0 0.2 0.4 0.9 1.6 0.2 -0.2  0.6 0.2 1.0]
    n = size(Y, 2)
    K = [0.6^abs(i-j) for i in 1:n, j in 1:n]
    sources = [SourceCovariance(K; groups=1:n, name=:phy, rank=1, unique=true),
               SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip,
                                rank=1, unique=true)]
    options = (; ranks=(phy=0:1, tip=0:1), criterion=:bic, sigma_eps_fixed=0.15)
    scores(result) = map(result.attempts) do row
        (; row.ranks, row.status, row.message, row.loglik, row.npar, row.nobs,
           row.aic, row.bic, row.bic_sites)
    end

    direct = select_lv(Y, sources; options...)
    logger = Test.TestLogger()
    fitted = with_logger(logger) do
        fit_gllvm(Y, sources; options...)
    end
    log = only(logger.logs)
    recorded = log.kwargs[:selection]
    @test log.level == Logging.Info
    @test occursin("chose structured ranks", log.message)
    @test recorded.criterion == direct.criterion == :bic
    @test isequal(scores(recorded), scores(direct)) && length(recorded.attempts) == 4
    @test recorded.provisional == direct.provisional && recorded.complete == direct.complete
    @test [row.ranks for row in recorded.ties] == [row.ranks for row in direct.ties]
    @test recorded.best.ranks == direct.best.ranks
    @test fitted === recorded.best.fit
    @test fitted.parameters == direct.best.fit.parameters
    @test GLLVModels.loglikelihood(fitted) == GLLVModels.loglikelihood(direct.best.fit)

    forced = select_lv(Y, sources; options..., iterations=0)
    failed_logger = Test.TestLogger()
    no_fit = with_logger(failed_logger) do
        fit_gllvm(Y, sources; options..., iterations=0)
    end
    failed_log = only(failed_logger.logs)
    failed = failed_log.kwargs[:selection]
    @test no_fit === nothing && failed.best === nothing
    @test !failed.complete && !failed.provisional
    @test all(row -> row.status === :nonconverged, failed.attempts)
    @test isequal(scores(failed), scores(forced))
    @test occursin("no eligible structured rank combination", failed_log.message)
    @test_throws ArgumentError fit_gllvm(Y, sources; criterion=:bic)
    default_fit = fit_gllvm(Y, sources; ranks=options.ranks,
                           sigma_eps_fixed=options.sigma_eps_fixed, return_selection=true)
    @test default_fit.selection.criterion === :bic
    @test isequal(scores(default_fit.selection),
                  scores(select_lv(Y, sources; options...)))
    positional_fit = fit_gllvm(Y, sources; ranks=[0, 1],
                              sigma_eps_fixed=options.sigma_eps_fixed, return_selection=true)
    @test only(positional_fit.selection.attempts).ranks == (phy=0,)
    @test positional_fit.selection.source_terms[2].fixed_rank == 1
    @test_throws ArgumentError fit_gllvm(Y, sources; ranks=[0], criterion=:bic)

    folds = repeat(1:2; inner=5)
    cv_options = (; ranks=(phy=0:1,), criterion=:blocked_cv, sigma_eps_fixed=0.15, folds)
    direct_cv = select_lv(Y, sources; cv_options...)
    cv_logger = Test.TestLogger()
    fitted_cv = with_logger(cv_logger) do
        fit_gllvm(Y, sources; cv_options...)
    end
    recorded_cv = only(cv_logger.logs).kwargs[:selection]
    @test direct_cv.complete && direct_cv.best.fit !== nothing
    @test recorded_cv.attempts == direct_cv.attempts
    @test recorded_cv.best.ranks == direct_cv.best.ranks
    @test fitted_cv === recorded_cv.best.fit
    @test fitted_cv.parameters == direct_cv.best.fit.parameters

    failed_cv_logger = Test.TestLogger()
    no_cv_fit = with_logger(failed_cv_logger) do
        fit_gllvm(Y, sources; cv_options..., iterations=0)
    end
    failed_cv = only(failed_cv_logger.logs).kwargs[:selection]
    @test no_cv_fit === nothing && failed_cv.best === nothing && !failed_cv.complete
    @test isequal(failed_cv.attempts, select_lv(Y, sources; cv_options..., iterations=0).attempts)

    legacy_logger = Test.TestLogger()
    estimated = with_logger(legacy_logger) do
        fit_gllvm(Y; Kmax=1)
    end
    legacy_log = only(filter(entry -> occursin("K not supplied", entry.message), legacy_logger.logs))
    @test occursin("chose K = 1 by bic_sites", legacy_log.message)
    @test estimated === legacy_log.kwargs[:sel].best
    numeric_logger = Test.TestLogger()
    fixed = with_logger(numeric_logger) do
        fit_gllvm(Y; K=1)
    end
    @test !any(entry -> occursin("K not supplied", entry.message), numeric_logger.logs)
    @test typeof(fixed) == typeof(estimated)
    @test GLLVModels._loglik(fixed) ≈ GLLVModels._loglik(estimated)
end
