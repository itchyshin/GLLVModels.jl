using DelimitedFiles, GLLVModels, Test
using StatsModels: @formula

@testset "Gaussian temporal conditional prediction parity" begin
    directory = joinpath(@__DIR__, "..", "fixtures", "xverify_temporal_predict")
    tab(name) = first(readdlm(joinpath(directory, name * ".tsv"), '\t'; header = true))
    row_key(series, occasion, trait) = (String(series), Float64(occasion), String(trait))

    for (id, term) in (
        ("ar1-latent", temporal_latent(:(0 + trait | series), :occasion; d = 1, unique = true)),
        ("ou-dependent", temporal_dep(:(0 + trait | series), :occasion; structure = :ou)),
    )
        @testset "$id" begin
            training = tab(id * "-input")
            reference = tab(id * "-predict")
            r_loglik, r_convergence, r_time, r_gradient = only(eachrow(tab(id * "-fit")))
            data = (series = String.(training[:, 1]), occasion = Float64.(training[:, 2]),
                    trait = String.(training[:, 3]), value = Float64.(training[:, 4]))
            fit = fit_temporal_gllvm(data; formula = @formula(value ~ 0 + trait),
                                     temporal = term)
            prediction = predict(fit)

            @test r_convergence == 0
            @test isfinite(r_gradient)
            @test fit.converged
            @test abs(fit.loglik - r_loglik) <= 1e-6
            @test abs(fit.time_value - r_time) <= 1e-6 + 1e-4 * max(abs(fit.time_value), abs(r_time))

            r_keys = [row_key(row[1], row[2], row[3]) for row in eachrow(reference)]
            j_keys = row_key.(prediction.series, prediction.occasion, prediction.trait)
            @test length(r_keys) == length(unique(r_keys)) == length(j_keys) ==
                  length(unique(j_keys)) == length(data.value) == 1440
            @test Set(r_keys) == Set(j_keys)
            by_key = Dict(zip(j_keys, prediction.est))
            estimate = getindex.(Ref(by_key), r_keys)
            expected = Float64.(reference[:, 4])
            bound = 1e-6 .+ 1e-4 .* max.(abs.(estimate), abs.(expected))
            @test maximum(abs.(estimate .- expected) ./ bound) <= 1
        end
    end
end
