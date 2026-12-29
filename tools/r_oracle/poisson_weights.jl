# Reuse the Poisson exposure fixture without its offsets.
using DelimitedFiles, GLLVModels, Random, Test
using Distributions: cdf, Normal

data, input_header = readdlm(ARGS[1], ',', Any; header = true)
r, r_header = readdlm(joinpath(ARGS[2], "r-rows.csv"), ',', Any; header = true)
table = (unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = Int.(data[:, 3]))
labels = sort(unique(table.response))
units = sort(unique(table.unit))
p, n = length(labels), length(units)
Y = reshape(table.value, p, n)
weight_pattern = (0.5, 0.85, 1.4, 2.1)
weights = [weight_pattern[1 + mod(unit, length(weight_pattern))] for unit in units]
response_index = Dict(label => i for (i, label) in enumerate(labels))
unit_index = Dict(unit => i for (i, unit) in enumerate(units))
positions = [(response_index[label], unit_index[unit]) for (unit, label) in eachrow(r[:, 1:2])]
aligned(matrix) = [matrix[i, j] for (i, j) in positions]

@testset "Weighted Poisson point prediction and inference boundary" begin
    @test vec(input_header)[1:3] == ["unit", "response", "value"]
    @test vec(r_header) == ["unit", "response", "link", "mean"]
    @test length(unique(positions)) == length(Y)
    @test table.unit == repeat(units; inner = p)
    @test table.response == repeat(labels, n)

    fit = gllvm(@formula(value ~ 1), table; family = GLLVModels.Poisson(), K = 1,
                response = :response, unit = :unit, weights)
    legacy = fit_poisson_gllvm(Y; K = 1, weights)
    @test fit.converged && legacy.converged
    @test nobs(fit, Y) == length(Y) == size(r, 1)
    reverse_cols = n:-1:1
    wide = (unit = units[reverse_cols], a = Y[1, reverse_cols], b = Y[2, reverse_cols],
            c = Y[3, reverse_cols], d = Y[4, reverse_cols])
    formula = :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false))
    family = GLLVModels.Poisson()
    reordered = Y[:, reverse_cols]
    wide_fit = gllvm(formula, wide; unit = :unit, family, weights = weights[reverse_cols])
    @test wide_fit.converged
    @test nobs(wide_fit, reordered) == nobs(fit, Y)
    for method in (loglikelihood, aic, bic)
        @test_throws ArgumentError method(fit)
        @test_throws ArgumentError method(wide_fit)
    end
    @test_throws ArgumentError gllvm(formula, wide; unit = :unit, family, weights = weights[1:end-1])
    @test_throws ArgumentError gllvm(formula, wide; unit = :unit, family, weights = reshape(weights, 1, n))
    @test_throws ArgumentError gllvm(formula, wide; unit = :unit, weights)
    no_weights = gllvm(formula, wide; unit = :unit, family)
    unit_weights = gllvm(formula, wide; unit = :unit, family, weights = ones(n))
    @test no_weights.converged && unit_weights.converged
    @test loglikelihood(no_weights) == loglikelihood(unit_weights)
    @test aic(no_weights) == aic(unit_weights)
    @test bic(no_weights, reordered) == bic(unit_weights, reordered)
    @test_throws ArgumentError loglikelihood(fit_poisson_gllvm(reordered; K = 1, weights = ones(n)))
    @test loglikelihood(no_weights) ≈ loglikelihood(fit_poisson_gllvm(reordered; K = 1))

    for (scale, col) in ((:link, 3), (:response, 4))
        values = predict(fit, Y; type = scale, modes = :training)
        @test values ≈ predict(legacy, Y; type = scale, modes = :training)
        reverse_values = predict(wide_fit, reordered; type = scale, modes = :training)
        @test all(isapprox.(reverse_values[:, reverse_cols], values; atol = 1e-4, rtol = 1e-4))
        difference = maximum(abs.(aligned(values) .- r[:, col]))
        @info "Weighted Poisson conditional prediction difference" scale difference
        @test all(isapprox.(aligned(values), r[:, col]; atol = 1e-4, rtol = 1e-4))
    end
end

@testset "Wide Poisson with zero-weight units" begin
    zero_rows, header = readdlm(joinpath(ARGS[2], "r-zero-rows.csv"), ',', Any; header = true)
    @test vec(header) == ["unit", "response", "link", "lower", "upper"]
    @test length(unique([(unit, label) for (unit, label) in eachrow(zero_rows[:, 1:2])])) == length(Y)
    zeros_at = mod.(units, length(weight_pattern)) .== 1
    zero_weights = ifelse.(zeros_at, 0, weights)
    wide = (unit = units, a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :])
    formula = :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false))
    family = GLLVModels.Poisson()
    fit = gllvm(formula, wide; unit = :unit, family, weights = zero_weights)
    @test fit.converged
    @test count(zeros_at) * p == 100
    @test nobs(fit, Y) == length(Y) == size(zero_rows, 1)
    link = predict(fit, Y; type = :link, modes = :training)
    @test all(isapprox.(link[:, zeros_at], fit.β; atol = 1e-10))
    mu = exp.(link)
    lower = cdf.(GLLVModels.Poisson.(mu), Y .- 1)
    upper = cdf.(GLLVModels.Poisson.(mu), Y)
    zero_positions = [(response_index[label], unit_index[unit])
                      for (unit, label) in eachrow(zero_rows[:, 1:2])]
    for (matrix, col) in ((link, 3), (lower, 4), (upper, 5))
        ordered = [matrix[i, j] for (i, j) in zero_positions]
        @test all(isapprox.(ordered, zero_rows[:, col]; atol = 1e-4, rtol = 1e-4))
    end
    rq = residuals(fit, Y; rng = Xoshiro(43))
    uniforms = cdf.(Ref(Normal()), rq)
    @test all(isfinite, rq)
    @test all(lower .- eps() .<= uniforms .<= upper .+ eps())
    @test_throws ArgumentError loglikelihood(fit)
end
