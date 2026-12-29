# Run after gaussian_fresh.R. Pass the input CSV and each oracle directory.
using DelimitedFiles, GLLVModels, StatsModels, Test

input, references... = ARGS
values = readdlm(input, ',', Float64; skipstart = 1)
units = Int.(values[:, 1])
labels = ["a", "b", "c"]
wide = (id = units, a = values[:, 2], b = values[:, 3], c = values[:, 4])
x = (units .- sum(units) / length(units)) ./ 10
habitat = ifelse.(isodd.(units), "core", "edge")
long = (id = repeat(units, 3), response = repeat(labels; inner = length(units)),
        value = vec(values[:, 2:4]), x = repeat(x, 3), habitat = repeat(habitat, 3))
wide_fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)), wide; unit = :id)
long_fit = gllvm(@formula(value ~ 1 + x + habitat), long; K = 1, keep_data = true,
                 unit = :id, response = :response,
                 contrasts = Dict(:habitat => DummyCoding(levels = ["edge", "core"])))

@testset "Gaussian newdata against pinned native R fits" begin
    @test wide_fit.fit.converged
    @test long_fit.converged
    for (layout, fit) in (("wide", wide_fit), ("long", long_fit)), reference in references
        @testset "$layout $(basename(reference))" begin
            rows = readdlm(joinpath(reference, "$layout.tsv"), '\t', Any; skipstart = 1)
            fresh = (id = Int.(rows[:, 1]), response = String.(rows[:, 2]),
                     x = Float64.(rows[:, 3]), habitat = String.(rows[:, 4]))
            conditional = predict(fit; newdata = fresh)
            population = predict(fit; newdata = fresh, re_form = :zero)
            @test conditional.id == population.id == fresh.id
            @test conditional.response == population.response == fresh.response
            for (estimate, col) in ((conditional.est, 5), (population.est, 6))
                difference = maximum(abs.(estimate .- rows[:, col]))
                @info "Fresh point difference" layout reference col difference
                @test all(isapprox.(estimate, rows[:, col]; atol = 1e-4, rtol = 1e-4))
            end
            @test conditional.est[[1, 2]] == conditional.est[[4, 5]]
            @test (conditional.est .- population.est)[1] ≈ (conditional.est .- population.est)[6]
            @test all(conditional.est[[2, 5]] .== population.est[[2, 5]])
            @test predict(fit; newdata = fresh, format = :r_table) == merge(fresh, (; est = conditional.est))
            @test predict(fit; newdata = fresh, format = :r_vector, type = "link") == conditional.est
            without_id = (; fresh.response, fresh.x, fresh.habitat)
            @test predict(fit; newdata = without_id, re_form = :zero).est == population.est
            @test_throws ArgumentError predict(fit; newdata = without_id)
            @test_throws ArgumentError predict(fit; newdata = (; fresh.id, fresh.x, fresh.habitat))
            @test_throws ArgumentError predict(fit; newdata = merge(fresh, (; response = fill("absent", 6))))
            alias = (; fresh.id, trait = fresh.response, fresh.x, fresh.habitat)
            @test predict(fit; newdata = alias) == conditional
            if layout == "long"
                unseen = merge(fresh, (; habitat = fill("bog", 6)))
                @test_throws ArgumentError predict(fit; newdata = unseen)
                missing_x = merge(fresh, (; x = [missing; fresh.x[2:end]]))
                missing_prediction = predict(fit; newdata = missing_x)
                @test ismissing(missing_prediction.est[1])
                @test missing_prediction.est[2:end] == conditional.est[2:end]
                @test abs(population.est[1] - population.est[6]) > 1e-3
            end
        end
    end
end
