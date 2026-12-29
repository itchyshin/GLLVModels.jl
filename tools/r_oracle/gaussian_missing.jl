# Compare training reconstruction when the input grid contains measured and missing cells.
using DelimitedFiles, GLLVModels, Random, Test

out = ARGS[1]
data, header = readdlm(joinpath(out, "masked.csv"), ',', Any; header = true)
@assert vec(header) == ["unit", "response", "value"]
values = Union{Float64,Missing}[v == "NA" ? missing : v for v in data[:, 3]]
table = (unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = values)
labels = sort(unique(table.response))
units = sort(unique(table.unit))
p, n = length(labels), length(units)
Y = reshape(values, p, n)
r, r_header = readdlm(joinpath(out, "r-rows.csv"), ',', Any; header = true)
lookup = Dict(label => i for (i, label) in enumerate(labels))
positions = [(lookup[label], unit) for (unit, label) in eachrow(r[:, 1:2])]
aligned(matrix) = [matrix[i, j] for (i, j) in positions]

@testset "Gaussian fit with unmeasured responses on a complete grid" begin
    @test vec(r_header) == ["unit", "response", "mean", "residual"]
    @test length(unique(positions)) == p * n
    @test table.unit == repeat(units; inner = p)
    @test table.response == repeat(labels, n)
    fit = gllvm(@formula(value ~ 1), table; K = 1, response = :response, unit = :unit)
    @test fit.converged
    predicted = predict(fit, Y)
    rq = residuals(fit, Y)
    @test all(isfinite, predicted)
    @test isequal(isnan.(rq), ismissing.(Y))
    @test fitted(fit, Y) == predicted
    metrics, names = readdlm(joinpath(out, "r-fit.csv"), ',', Float64; header = true)
    @test vec(names) == ["loglik", "nobs", "dof", "aic", "bic"]
    ll, nn, k, aa, bb = vec(metrics)
    @test loglikelihood(fit) ≈ ll rtol = 1e-6
    @test nobs(fit, Y) == nn == count(!ismissing, Y)
    @test dof(fit) == k
    @test aic(fit) ≈ aa rtol = 1e-6
    @test bic(fit, Y) ≈ bb rtol = 1e-6
    difference = maximum(abs.(aligned(predicted) .- r[:, 3]))
    @info "Maximum absolute Gaussian reconstruction difference" difference
    @test difference < 1e-4
    observed = r[:, 4] .!= "NA"
    @test observed == .!ismissing.(aligned(Y))
    @test maximum(abs.(aligned(rq)[observed] .- r[observed, 4])) < 1e-4
    if "--wide" in ARGS
        wide = (unit = units, a = Y[1, :], b = Y[2, :], c = Y[3, :])
        formula = :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
        wide_fit = gllvm(formula, wide; unit = :unit)
        @test wide_fit.fit.converged
        @test loglikelihood(wide_fit) ≈ loglikelihood(fit) atol = 1e-6
        @test nobs(wide_fit) == nn
        @test maximum(abs.(predict(wide_fit) .- predicted)) < 1e-4
        @test isequal(isnan.(residuals(wide_fit)), ismissing.(Y))
        for condition_on_RE in (false, true)
            draws = simulate(wide_fit; nsim = 2, condition_on_RE, rng = Xoshiro(612))
            @test size(draws) == (p, n, 2)
            @test ismissing.(draws[:, :, 1]) == ismissing.(Y)
            @test ismissing.(draws[:, :, 2]) == ismissing.(Y)
        end

        @test_throws ArgumentError gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit)),
                                         wide; unit = :unit)
    end
end
