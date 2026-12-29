# Run after gaussian_postfit.R. Pass matched-gaussian.csv and the R result CSV.
using DelimitedFiles, GLLVModels, Test

input, reference = ARGS
values, header = readdlm(input, ',', Float64; header = true)
@assert vec(header) == ["id", "a", "b", "c"]
units = Int.(values[:, 1])
wide = (id = units, a = values[:, 2], b = values[:, 3], c = values[:, 4])
fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)), wide; unit = :id)
reference, header = readdlm(reference, ',', Any; header = true)
unit_idx = Dict(label => i for (i, label) in enumerate(units))
response_idx = Dict(label => i for (i, label) in enumerate(["a", "b", "c"]))
keys = [(response_idx[response], unit_idx[unit]) for (unit, response) in eachrow(reference[:, 1:2])]
aligned(matrix) = [matrix[i, j] for (i, j) in keys]

@testset "Gaussian training post-fit methods on the public fit" begin
    @test vec(header) == ["id", "response", "conditional_mean", "fixed_mean", "residual"]
    @test fit.fit.converged
    conditional = predict(fit)
    fixed = predict(fit; re_form = :zero)
    rq = residuals(fit)
    @test size(conditional) == (3, length(units))
    @test sort(keys) == sort(vec([(i, j) for i in 1:3, j in eachindex(units)]))
    @test fitted(fit) == predict(fit; type = :link, re_form = :all) == conditional
    @test fitted(fit; re_form = :zero) == fixed
    @test any(abs.(conditional - fixed) .> 1e-3)
    @test conditional == predict(fit.fit, fit.responses; X = fit.design)
    @test rq == residuals(fit; type = :pearson)
    @test rq == residuals(fit.fit, fit.responses; X = fit.design)
    @test_throws ArgumentError predict(fit; type = :bad)
    @test_throws ArgumentError predict(fit; re_form = :bad)
    @test_throws ArgumentError residuals(fit; type = :bad)
    for (matrix, col) in ((conditional, 3), (fixed, 4), (rq, 5))
        difference = maximum(abs.(aligned(matrix) .- reference[:, col]))
        @info "Maximum absolute Gaussian post-fit difference" quantity = header[col] difference
        @test all(isapprox.(aligned(matrix), reference[:, col]; atol = 1e-4, rtol = 1e-4))
    end
end
