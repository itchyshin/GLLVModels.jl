using DelimitedFiles, Distributions, GLLVModels, Statistics, Test

out = only(ARGS)
@testset "Rank-zero positive-response fits versus R" begin
    for (label, family, legacy) in (("exp", exponential(), Exponential()),
                                     ("ztp", truncated_poisson(), TruncatedPoisson()))
        rows = readdlm(joinpath(out, "$label-data.csv"), ',', Any; skipstart = 1)
        data = (; unit = Int.(rows[:, 1]), response = String.(rows[:, 2]), value = Float64.(rows[:, 3]))
        fit = gllvm(@formula(value ~ 1), data; K = 0, response = :response, unit = :unit, family)
        expected = readdlm(joinpath(out, "$label-metrics.csv"), ',', Float64; skipstart = 1)
        @test fit.converged
        @test family === legacy
        @test truncated_poisson(; link = "log") === TruncatedPoisson()
        @test truncated_poisson(:log) === TruncatedPoisson()
        @test truncated_poisson(LogLink()) === TruncatedPoisson()
        @test_throws ArgumentError truncated_poisson(link = "identity")
        incorrect = merge(data, (; value = [0.0; data.value[2:end]]))
        @test_throws ArgumentError gllvm(@formula(value ~ 1), incorrect;
            K = 0, response = :response, unit = :unit, family)
        @test fit.β ≈ expected[:, 1] atol = 5e-5 rtol = 0
        @test loglikelihood(fit) ≈ expected[1, 4] atol = 1e-6 rtol = 0
        Y = permutedims(reshape(data.value, :, 2))
        λ = exp.(fit.β)
        means = label == "exp" ? λ : λ ./ -expm1.(-λ)
        @test means ≈ vec(mean(Y; dims = 2)) atol = 5e-5 rtol = 0
        wide = (; unit = sort(unique(data.unit)), a = collect(Y[1, :]), b = collect(Y[2, :]))
        wide_fit = gllvm(:(responses(a, b) ~ 1), wide; unit = "unit", family)
        @test wide_fit.β == fit.β
        @test loglikelihood(wide_fit) == loglikelihood(fit)
        inference = confint(wide_fit, Y; parm = "beta", method = :wald)
        @test inference.pd_hessian
        @test inference.se ≈ expected[:, 5] atol = 2e-5 rtol = 0
        @test_throws ArgumentError gllvm(:(responses(a, b) ~ 1), wide; unit = :a, family)
        pred = readdlm(joinpath(out, "$label-predictions.csv"), ',', Any; skipstart = 1)
        @test Int.(pred[:, 1]) == data.unit
        @test String.(pred[:, 2]) == data.response
        @test vec(permutedims(predict(wide_fit, Y; type = :response))) ≈
            Float64.(pred[:, 3]) atol = 1e-4 rtol = 0
        if label == "ztp"
            @test predict(wide_fit, Y; type = :mean) ≈ repeat(means, 1, size(Y, 2)) atol = 1e-7 rtol = 0
            @test predict(wide_fit, Y; type = :response) ≈ repeat(λ, 1, size(Y, 2)) atol = 1e-7 rtol = 0
        end
        @info "Rank-zero family comparison" label max_coefficient_gap = maximum(abs, fit.β - expected[:, 1])
    end
end
