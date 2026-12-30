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
        labels = ["t1", "t2", "t3"]
        options = (; response_names=labels, unit_names=units)
        ord = extract_ordination(fit; options...)
        innovation = extract_ordination(fit; options..., component="innovation")
        latent_mean = extract_ordination(fit; options..., component=:mean)
        native = extract_ordination(fit; options..., format=:native)
        @test ord.row_id == units == ord.scores.rownames
        @test ord.loadings.rownames == labels
        @test Matrix(ord.scores) == Matrix(scores) == Matrix(innovation.scores)
        @test all(iszero, latent_mean.scores)
        @test Matrix(latent_mean.loadings) == fit.Λ == native.loadings
        @test native.scores == Matrix(scores) && native.row_id == units
        @test extract_ordination(fit; level=:unit_obs) === nothing
        @test_throws ArgumentError extract_ordination(fit; component=:invalid)
        @test_throws ArgumentError extract_ordination(fit; response_names=["t1","t2","t2"])
        expected_loadings, _ = readdlm(joinpath(ARGS[2], "$scenario-loadings.tsv"), '\t', Any; header=true)
        oracle_loadings = Dict(String(row[1]) => Float64(row[2]) for row in eachrow(expected_loadings))
        loading_gap = maximum(abs, loading_sign .* vec(native.loadings) - [oracle_loadings[label] for label in labels])
        println(scenario, " loading difference after sign alignment: ", loading_gap)
        @test loading_gap < 1e-5
        predictor = fit.β .+ native.loadings * native.scores'
        @test predictor ≈ predict(fit, Y; type=:link) atol=1e-14 rtol=0
        native.loadings[1] = 200
        @test extract_ordination(fit; options..., format=:native).loadings == Matrix(ord.loadings)
        if scenario == "masked"
            @test iszero(last(Matrix(scores))) && iszero(oracle[last(units)])
        end
        copied = getLV(fit)
        copied[1] = 200
        @test getLV(fit) == Matrix(scores)
    end
end
