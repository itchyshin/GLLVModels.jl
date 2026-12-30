# Arguments: counts.csv and the pinned R output directory.
using DelimitedFiles, GLLVModels, Test

data = readdlm(ARGS[1], ',', Int; skipstart=1)
base = permutedims(data[:, 1:3])
@testset "Saved Poisson quadrature counts and criteria" begin
    for scenario in ("complete", "masked")
        Y = Matrix{Union{Missing,Int}}(base)
        if scenario == "masked"
            Y[2, 3] = Y[1, 6] = missing
            Y[:, end] .= missing
        end
        fit = gllvm(@formula(value ~ 1), Y, (; unit=data[:, 4]);
                    family=GLLVModels.Poisson(), K=1, aghq=15)
        @test fit.converged && fit.integration.actual === :aghq
        oracle = vec(readdlm(joinpath(ARGS[2], "$scenario-criteria.tsv"), '\t', Float64; skipstart=1))
        expected_loglik, expected_n, expected_dof, expected_residual, expected_aic, expected_bic = oracle
        @test loglikelihood(fit) ≈ expected_loglik atol=1e-8 rtol=0
        @test nobs(fit) == nobs(fit, Y) == count(!ismissing, Y) == expected_n
        @test dof(fit) == expected_dof
        @test dof_residual(fit) == dof_residual(fit, Y) == expected_residual
        @test aic(fit) ≈ expected_aic atol=2e-8 rtol=0
        @test bic(fit) ≈ expected_bic atol=2e-8 rtol=0
        @test bic(fit) == bic(fit, Int(expected_n)) == bic(fit, Y)
        println(scenario, " logLik gap: ", abs(loglikelihood(fit) - expected_loglik))
    end
end
