using GLLVModels, Test
using Distributions: Poisson, logpdf

@testset "Retained long Poisson observation weights" begin
    data = (; unit=[3, 1, 2, 3, 1, 2, 4, 4], response=["b","a","b","a","b","a","b","a"],
            value=[missing,3,4,1,2,5,6,0], weight=[19.0,0.0,1.9,0.6,1.3,0.9,2.0,1.5])
    f = @formula(value ~ 1)
    opts = (; K=0, family=Poisson(), unit=:unit, response=:response, keep_data=true,
            missing=miss_control(response="include"))
    fit = gllvm(f, data; weights=:weight, opts...)
    vector_fit = gllvm(f, data; weights=data.weight, opts...)
    @test fit.fit.weights == vector_fit.fit.weights == [0.0 0.9 0.6 1.5; 1.3 1.9 0.0 2.0]
    @test coef(fit) == coef(vector_fit)
    @test nobs(fit) == 7
    @test_throws ArgumentError loglikelihood(fit)
    rq = diagnostic_table(residuals(fit; type=:randomized_quantile, seed=45))
    @test rq.status[1] == "missing_response"
    @test rq.status[2] == "ok"
    @test count(ismissing, simulate(fit; nsim=2, seed=45)) == 2

    unit_weights = ones(length(data.weight))
    unit_weights[1] = 43.0
    same = gllvm(f, data; weights=unit_weights, opts...)
    default = gllvm(f, data; opts...)
    @test same.fit.weights === nothing
    @test loglikelihood(same) == loglikelihood(default)
    @test coef(same) == coef(default)
    @test_throws ArgumentError gllvm(f, data; weights=:absent, opts...)
    @test_throws ArgumentError gllvm(f, data; weights=[1.0, 0.0], opts...)
    @test_throws ArgumentError gllvm(f, data; weights=-1.0, opts...)
    @test_throws ArgumentError gllvm(f, data; weights=0.0, opts...)
end
