# Arguments: counts.csv and the pinned R output directory.
using DelimitedFiles, GLLVModels, Test

data = readdlm(ARGS[1], ',', Int; skipstart=1)
units = string.(data[:, 4])
base = permutedims(data[:, 1:3])
@testset "Saved Poisson quadrature latent modes" begin
    for scenario in ("complete", "masked")
        Y = Matrix{Union{Missing,Int}}(base)
        if scenario == "masked"
            Y[2, 3] = Y[1, 6] = missing
            Y[:, end] .= missing
        end
        fit = gllvm(@formula(value ~ 1), Y, (; unit=data[:, 4]);
                    family=GLLVModels.Poisson(), K=1, aghq=15)
        @test fit.converged && fit.integration.actual === :aghq
        scores = getLV(fit; format=:matrix, unit_names=units)
        @test scores.rownames == units
        @test scores.colnames == ("LV1",)
        @test Matrix(scores) == getLV(fit, Y; rotate=false)
        @test isequal(scores, extract_latent_scores(fit; format=:matrix, unit_names=units))
        @test getLV(fit) == Matrix(scores)
        @test getLV(fit; level="unit_obs") === nothing
        @test_throws ArgumentError getLV(fit; se=true)
        @test_throws ArgumentError getLV(fit; rotate=:varimax)
        @test_throws ArgumentError getLV(fit; format=:matrix, unit_names=fill("duplicate", length(units)))
        @test_throws ArgumentError getLV(fit; unit_names=units)

        expected, _ = readdlm(joinpath(ARGS[2], "$scenario-scores.tsv"), '\t', Any; header=true)
        oracle = Dict(string(row[1]) => Float64(row[2]) for row in eachrow(expected))
        loading_sign = sign(fit.Λ[1, 1] * Float64(expected[1, 3]))
        reference = [oracle[id] for id in scores.rownames]
        gap = maximum(abs, loading_sign .* vec(Matrix(scores)) - reference)
        println(scenario, " score difference after loading sign alignment: ", gap)
        @test gap < 1e-5
        if scenario == "masked"
            @test iszero(last(Matrix(scores))) && iszero(oracle[last(units)])
        end
        copied = getLV(fit)
        copied[1] = 200
        @test getLV(fit) == Matrix(scores)
    end
end
