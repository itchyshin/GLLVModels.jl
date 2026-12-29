# Check the printed reports after executing the exact paired Wald guide.
@testset "Ordinary retained long Gaussian and Poisson bridge Wald" begin
    @test response_names_long == ["r1", "r2", "r3", "r4"]
    @test loglikelihood(gaussian_fit) ≈ loglikelihood(gaussian_long) atol=1e-6 rtol=0
    @test loglikelihood(count_fit) ≈ loglikelihood(count_long) atol=1e-6 rtol=0
    for (result, name) in ((gaussian_ci_long, "gaussian"), (count_ci_long, "poisson"))
        oracle, _ = readdlm(joinpath(ARGS[2], "$name.tsv"), '\t', Any; header=true)
        @test result.rownames == oracle[:,1]
        @test Matrix(result.bounds) ≈ Float64.(oracle[:,2:3]) atol=5e-5 rtol=0
        @test result.ci_method == unique(oracle[:,4])
        @test result.ci_status == unique(oracle[:,5])
    end
    @test size(gaussian_ci_long) == (5, 2)
    @test size(count_ci_long) == (3, 2)
    @test count_ci_long[1,:] == count_ci_long[3,:]
    selector = [5, 2, 5]
    selected = confint(gaussian_long; rule=:gllvmtmb_julia, parm=selector)
    @test selected.rownames == gaussian_ci_long.rownames[selector]
    @test Matrix(selected.bounds) == Matrix(gaussian_ci_long.bounds)[selector,:]
    @test_throws ArgumentError confint(gaussian_long; rule=:gllvmtmb_julia, method=:stored)
    @test_throws ArgumentError confint(gaussian_long; rule=:gllvmtmb_julia, method=:profile)
    @test_throws ArgumentError confint(gaussian_long; rule=:gllvmtmb_julia, y=Y_long)
    gaussian_grid = to_long(gaussian_data, response_names_long)
    masked_values = Vector{Union{Missing,Float64}}(gaussian_grid.value)
    masked_values[2] = missing
    masked = gllvm(
        @formula(value ~ 1), merge(gaussian_grid, (; value=masked_values));
        K=1, unit=:unit, response=:response, keep_data=true,
        missing=miss_control(response="include"),
    )
    @test nobs(masked) == length(masked_values) - 1
    @test_throws r"complete response grid" confint(masked; rule=:gllvmtmb_julia)
    native = confint(gaussian_long; y=GLLVModels._gaussian_report_data(gaussian_long).Y,
                     X=GLLVModels._gaussian_report_data(gaussian_long).X)
    @test any(name -> startswith(name, "beta["), native.term)
end
