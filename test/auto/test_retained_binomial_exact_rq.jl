using GLLVModels, Test
using Distributions: Binomial, cdf

@testset "Retained grouped-binomial conditional residuals" begin
    data = (; unit=8:-1:1, a=[2, missing, 1, 0, 2, 3, 3, 4],
            b=[1, 2, 2, 3, 2, 0, 1, 0], af=[2, 1, 1, 4, 1, 1, 2, 3],
            bf=[1, 4, 2, 3, 2, 1, 3, 2])
    formula = :(responses(a=cbind(a, af), b=cbind(b, bf)) ~ 1)
    include_fit = gllvm(formula, data; unit=:unit, family=Binomial(), keep_data=true,
                        missing=miss_control(response="include"))
    drop_fit = gllvm(formula, data; unit=:unit, family=Binomial(), keep_data=true,
                     missing=miss_control(response="drop"))

    for (fit, gap) in ((include_fit, 1), (drop_fit, 0))
        report = diagnostic_table(residuals(fit; type=:randomized_quantile,
                                           response="a", scale=:uniform, seed=37))
        ok = report.status .== "ok"
        @test sum(ok) == 7
        @test count(ismissing, report.residual) == gap
        @test isequal(report.u, report.residual)
        probability = fitted(fit)[1, findall(!ismissing, data.a)]
        successes = collect(skipmissing(data.a))
        trials = successes .+ data.af[findall(!ismissing, data.a)]
        laws = Binomial.(trials, probability)
        @test report.cdf_lower[ok] ≈ cdf.(laws, successes .- 1)
        @test report.cdf_upper[ok] ≈ cdf.(laws, successes)
        @test all(report.cdf_lower[ok] .<= report.u[ok] .<= report.cdf_upper[ok])
        @test_throws ArgumentError residuals(fit; type=:randomized_quantile, scale=:response)
        @test size(residuals(fit; type=:pearson)) == size(fitted(fit))
    end
end
