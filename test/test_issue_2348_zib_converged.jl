# #2348: a ZIB fit with a species that has no non-zero count keeps its numbers, warns and is
# reported as not converged, as the ZIP fitters do (#1464). Bootstrap refits are not flagged.
using Test, GLLVModels, Distributions, Random, Logging

@testset "issue 2348: ZIB all-zero species column => converged false" begin
    Random.seed!(1126)
    Y = min.(rand(Poisson(2), 4, 10), 5)
    Y[2, :] .= 0
    X = randn(Xoshiro(1), 4, 10, 1)
    warns(f) = [string(l.message) for l in Test.collect_test_logs(f; min_level = Logging.Warn)[1]
                if occursin("no non-zero count", string(l.message))]

    cases = ((fit_zib_gllvm, "fit_zib_gllvm", (; K = 1, N = 5)),
             (fit_zib_gllvm_cov, "fit_zib_gllvm_cov", (; X = X, K = 1, N = 5)))
    for (fitter, name, kw) in cases
        local fit, quiet
        w = warns(() -> (fit = fitter(copy(Y); kw...)))
        @test length(w) == 1
        @test occursin("$name: species column(s) [2]", only(w))
        @test occursin("the fit is reported as not converged", only(w))
        @test occursin("zero-inflation term", only(w))
        @test !fit.converged
        @test isfinite(fit.loglik)
        # the switch that internal refits use: no warning, no flag, the same numbers
        @test isempty(warns(() -> (quiet = fitter(copy(Y); kw..., _warn_zero_columns = false))))
        @test quiet.converged
        @test quiet.loglik == fit.loglik && quiet.βc == fit.βc && quiet.βz == fit.βz && quiet.Λc == fit.Λc
        # one non-zero count is enough: no warning from this rule
        Y1 = copy(Y); Y1[2, 3] = 1
        @test isempty(warns(() -> fitter(Y1; kw...)))
    end

    # the bootstrap refit (no-covariate fit only; the covariate fit has no interval route)
    fit = fit_zib_gllvm(Y; K = 1, N = 5)
    local r
    @test isempty(warns(() -> (r = GLLVModels._family_ci(fit, Y).refit(Y))))
    @test r.converged
end
