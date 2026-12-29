using GLLVModels, Random, Test
using Distributions: Beta, Gamma

@testset "Exact conditional residuals for retained grouped families" begin
    a = [0.24, missing, 0.44, 0.36, 0.87, 0.12, 0.63, 0.57]
    b = [0.18, 0.34, 0.21, 0.62, 0.33, 0.47, 0.54, 0.29]
    family_cases = ((nbinom1(), [1, missing, 4, 2, 9, 0, 5, 8], [0, 1, 3, 1, 3, 4, 8, 1]),
                    (nbinom2(), [1, missing, 4, 2, 9, 0, 5, 8], [0, 1, 3, 1, 3, 4, 8, 1]),
                    (Gamma(), 4 .* a, 4 .* b), (Beta(), a, b))
    for (family, y1, y2) in family_cases
        discrete = family isa Union{typeof(nbinom1()),typeof(nbinom2())}
        table = (; unit=8:-1:1, a=y1, b=y2)
        fit = gllvm(:(responses(a, b) ~ 1), table; family, unit=:unit, keep_data=true,
                    missing=miss_control(response="include"))
        Random.seed!(882)
        expected_next = rand()
        Random.seed!(882)
        report = diagnostic_table(residuals(fit; type=:randomized_quantile, response="a",
                                           scale=:uniform, seed=discrete ? 97 : nothing))
        @test rand() == expected_next
        @test report.status == ["ok","missing_response","ok","ok","ok","ok","ok","ok"]
        @test report.var".row" == collect(1:2:15)
        @test isequal(report.u, report.residual)
        @test count(ismissing, report.u) == 1
        if discrete
            @test all(report.cdf_lower[3:end] .< report.cdf_upper[3:end])
        else
            @test isequal(report.cdf_lower, report.cdf_upper)
        end
        @test_throws ArgumentError residuals(fit; type=:randomized_quantile, response="not_fitted")
    end
end
