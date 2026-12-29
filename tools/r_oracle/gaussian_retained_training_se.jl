# Run after gaussian_retained_training_se.R. Pass the CSV and R fixture prefixes.
using DelimitedFiles, GLLVModels, LinearAlgebra, Test

input, references... = ARGS
data = readdlm(input, ',', Float64; skipstart = 1)
units = Int.(data[:, 1])
labels = ["a", "b", "c"]
id = repeat(units, 3)
response = repeat(labels; inner = length(units))
value = Vector{Union{Missing,Float64}}(vec(data[:, 2:4]))
value[(id .== 4) .| ((id .== 7) .& (response .== "b"))] .= missing
x = repeat((units .- sum(units) / length(units)) ./ 10, 3)
long = (id = reverse(id), response = reverse(response), value = reverse(value), x = reverse(x))

@testset "Retained Gaussian training Wald SE against pinned native R" begin
    for rank in 0:1, policy in ("include", "drop")
        fit = gllvm(@formula(value ~ 1 + x), long; unit = :id, response = :response,
                    K = rank, keep_data = true, missing = miss_control(response = policy))
        @test fit.converged
        @test nobs(fit) == 176
        conditional = predict(fit; se_fit = true)
        fixed = predict(fit; re_form = :zero, var"se.fit" = true)
        @test predict(fit; type = "link", se_fit = true) == conditional
        @test propertynames(predict(fit; format = :r_table, se_fit = true)) ==
              (:id, :response, :est, Symbol("se.fit"))
        @test conditional.est == fitted(fit)
        @test conditional.se_fit == fixed.var"se.fit"
        @test fitted(fit; se_fit = true) == (; conditional.est, conditional.se_fit)
        @test_throws ArgumentError predict(fit; se_fit = true, var"se.fit" = true)
        @test_throws ArgumentError predict(fit; se_fit = 1)
        fresh = (; id = [4, 997], response = ["b", "c"], x = [0.2, 0.4])
        @test_throws ArgumentError predict(fit; newdata = fresh, se_fit = true)
        @test predict(fit; newdata = fresh, se_fit = false) == predict(fit; newdata = fresh)
        masked_unit = conditional.id .== 4
        @test count(masked_unit) == (policy == "include" ? 3 : 0)
        @test conditional.est[masked_unit] ≈ fixed.est[masked_unit]
        if rank == 0
            @test conditional.est == fixed.est
        end

        # Construct the row design independently of the implementation.
        training = GLLVModels._gaussian_report_data(fit)
        beta_covariance = vcov(fit, training.Y; X = training.X)[1:4, 1:4]
        site_x = Dict(units .=> x[1:length(units)])
        for i in eachindex(conditional.id)
            d = Float64.(labels .== conditional.response[i])
            push!(d, site_x[conditional.id[i]])
            @test conditional.se_fit[i] ≈ sqrt(dot(d, beta_covariance * d))
        end
        for prefix in references
            ref = readdlm("$prefix-$rank-$policy.tsv", '\t', Any; skipstart = 1)
            @test conditional.id == fixed.id == ref[:, 1]
            @test conditional.response == fixed.response == ref[:, 2]
            @test all(isapprox.(conditional.est, ref[:, 3]; atol = 1e-4, rtol = 1e-4))
            @test all(isapprox.(fixed.est, ref[:, 4]; atol = 1e-4, rtol = 1e-4))
            gap = maximum(abs.(conditional.se_fit .- ref[:, 5]))
            @info "Training SE gap" rank policy prefix gap
            @test all(isapprox.(conditional.se_fit, ref[:, 5]; atol = 1e-5, rtol = 1e-5))
        end
    end
end
