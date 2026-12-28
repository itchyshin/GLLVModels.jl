# #1464: a ZIP or ZINB fit with a species that has no non-zero count keeps its numbers, warns and is
# reported as not converged. Bootstrap refits are not flagged, so no replicate is dropped for it.
using Test, GLLVModels, Distributions, Random, Logging

@testset "issue 1464: ZIP/ZINB all-zero species column => converged false" begin
    Random.seed!(1126)
    Y = rand(Poisson(2), 4, 10)
    Y[2, :] .= 0
    warns(f) = [string(l.message) for l in Test.collect_test_logs(f; min_level = Logging.Warn)[1]
                if occursin("no non-zero count", string(l.message))]

    for fitter in (fit_zip_gllvm, fit_zinb_gllvm)
        local fit, quiet
        w = warns(() -> (fit = fitter(copy(Y); K = 1, iterations = 150)))
        @test length(w) == 1
        @test occursin("$fitter: species column(s) [2]", only(w))
        @test occursin("the fit is reported as not converged", only(w))
        @test occursin("zero-inflation term", only(w))
        @test !fit.converged
        @test isfinite(fit.loglik)
        # the switch that bootstrap refits use: no warning, no flag, the same numbers
        # bootstrap refits also switch off the flat-NB2-size flag (refs #2046)
        size_off = fitter === fit_zinb_gllvm ? (; _flag_flat_size = false) : (;)
        @test isempty(warns(() -> (quiet = fitter(copy(Y); K = 1, iterations = 150,
                                                  _warn_zero_columns = false, size_off...))))
        @test quiet.converged
        @test quiet.loglik == fit.loglik && quiet.βc == fit.βc && quiet.βz == fit.βz && quiet.Λc == fit.Λc
        @test isempty(warns(() -> GLLVModels._family_ci(fit, Y).refit(Y)))
        @test GLLVModels._family_ci(fit, Y).refit(Y).converged
        # one non-zero count is enough: no warning and no flag from this rule
        Y1 = copy(Y); Y1[2, 3] = 1
        @test isempty(warns(() -> fitter(Y1; K = 1, iterations = 150)))
    end
end

@testset "issue 1464: the same with covariates" begin
    rng = Xoshiro(1464)
    Y = [rand(rng) < 0.2 ? 0 : rand(rng, Poisson(2)) for _ in 1:4, _ in 1:40]
    Y[2, :] .= 0
    X = randn(rng, 4, 40, 1)
    warns(f) = [string(l.message) for l in Test.collect_test_logs(f; min_level = Logging.Warn)[1]
                if occursin("no non-zero count", string(l.message))]
    for fitter in (fit_zip_gllvm_cov, fit_zinb_gllvm_cov)
        local fit, quiet
        w = warns(() -> (fit = fitter(Y; X = X, K = 1)))
        @test length(w) == 1
        @test occursin("$fitter: species column(s) [2]", only(w))
        @test occursin("the fit is reported as not converged", only(w))
        @test !fit.converged
        @test isfinite(fit.loglik)
        size_off = fitter === fit_zinb_gllvm_cov ? (; _flag_flat_size = false) : (;)
        @test isempty(warns(() -> (quiet = fitter(Y; X = X, K = 1, _warn_zero_columns = false, size_off...))))
        @test quiet.converged
        @test quiet.loglik == fit.loglik && quiet.βc == fit.βc && quiet.γc == fit.γc && quiet.Λc == fit.Λc
        # a bootstrap refit is not flagged
        @test isempty(warns(() -> GLLVModels._family_ci(fit, Y; X = X).refit(Y)))
        @test GLLVModels._family_ci(fit, Y; X = X).refit(Y).converged
    end
end
