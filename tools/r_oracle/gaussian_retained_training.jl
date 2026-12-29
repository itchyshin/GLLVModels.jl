# Run after gaussian_retained_training.R. Pass the CSV and R output prefixes.
using DelimitedFiles, GLLVModels, Test

input, references... = ARGS
data = readdlm(input, ',', Float64; skipstart = 1)
units = Int.(data[:, 1])
labels = ["a", "b", "c"]
id = repeat(units, 3)
response = repeat(labels; inner = length(units))
value = Vector{Union{Missing,Float64}}(vec(data[:, 2:4]))
value[only(findall((id .== 4) .& (response .== "b")))] = missing
x = repeat((units .- sum(units) / length(units)) ./ 10, 3)
long = (id = reverse(id), response = reverse(response), value = reverse(value), x = reverse(x))

@testset "Retained Gaussian training predictions against pinned native R" begin
    for policy in ("include", "drop")
        fit = gllvm(@formula(value ~ 1 + x), long; unit = :id, response = :response,
                    K = 1, keep_data = true, missing = miss_control(response = policy))
        @test fit.converged
        @test nobs(fit) == 179
        conditional = predict(fit)
        fixed = predict(fit; re_form = :zero)
        @test fitted(fit) == conditional.est
        @test fitted(fit; re_form = :zero) == fixed.est
        @test fitted(fit; format = :table) == conditional
        @test predict(fit; type = "link", format = :r_table) == conditional
        @test predict(fit; format = :r_vector) == conditional.est
        @test_throws ArgumentError predict(fit; format = :invalid)
        @test_throws ArgumentError predict(fit; re_form = :invalid)
        @test length(conditional.est) == (policy == "include" ? 180 : 179)
        for prefix in references
            reference = readdlm("$prefix-$policy.tsv", '\t', Any; skipstart = 1)
            @test conditional.id == fixed.id == reference[:, 1]
            @test conditional.response == fixed.response == reference[:, 2]
            for (model, col) in ((conditional, 3), (fixed, 4))
                max_difference = maximum(abs.(model.est .- reference[:, col]))
                @info "Retained Gaussian point comparison" prefix policy col max_difference
                @test all(isapprox.(model.est, reference[:, col]; atol = 1e-4, rtol = 1e-4))
            end
        end
    end
end
