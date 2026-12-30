# Arguments: counts.csv and the pinned R output directory.
using DelimitedFiles, GLLVModels, Test

data = readdlm(ARGS[1], ',', Int; skipstart=1)
@testset "Saved Poisson quadrature fixed-effect profiles" begin
    for scenario in ("complete", "masked")
        Y = Matrix{Union{Missing,Int}}(permutedims(data[:,1:3]))
        if scenario == "masked"
            Y[2,3] = Y[1,6] = missing
            Y[:,end] .= missing
        end
        fit = gllvm(@formula(value ~ 1), Y, (; unit=data[:,4]);
                    family=GLLVModels.Poisson(), K=1, aghq=15)
        @test fit.converged && fit.integration.actual === :aghq
        coords = copy(fit.theta_packed)
        fit_value = loglikelihood(fit)
        options = (; method=:profile, parm="beta[1]", level=0.9)
        interval = confint(fit; options...)
        @test interval == confint(fit, Y; options...)
        @test interval.objective === :aghq && interval.gradient_kind === :frozen_surrogate
        @test interval.term == ["beta[1]"] && interval.status == [:profile]
        @test confint(fit; parm="beta[1]", level=0.9).method === :wald
        @test fit.theta_packed == coords && loglikelihood(fit) == fit_value
        oracle = vec(readdlm(joinpath(ARGS[2], "$scenario-dense.tsv"), '\t', Float64; skipstart=1))
        @test only(interval.estimate) ≈ oracle[1] atol=2e-6 rtol=0
        endpoints = [only(interval.lower), only(interval.upper)]
        @test maximum(abs, endpoints - oracle[2:3]) < 1e-4
        @test maximum(abs, endpoints - oracle[4:5]) < 4e-4
        @test maximum(abs, oracle[6:7] .- oracle[8]) < 0.008
        @test_throws ArgumentError confint(fit; method=:profile, objective=:laplace, parm="beta[1]")
        @test_throws ArgumentError confint(fit; method=:bootstrap, parm="beta[1]")
        println(scenario, " endpoint differences from dense reference: ", endpoints - oracle[2:3])
    end
end
