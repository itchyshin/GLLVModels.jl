# Run with the candidate GLLVModels project and matched-gaussian.csv.
using DelimitedFiles, GLLVModels, Test

values, header = readdlm(only(ARGS), ',', Float64; header = true)
@test vec(header) == ["id", "a", "b", "c"]
units = Int.(values[:, 1])
wide = (unit = units, a = values[:, 2], b = values[:, 3], c = values[:, 4])
labels = ["a", "b", "c"]
Y = permutedims(values[:, 2:4])
long = (value = vec(Y), response = repeat(labels, length(units)), unit = repeat(units; inner = 3))
legacy = (value = long.value, species = long.response, site = long.unit)

@testset "Gaussian wide and long response naming" begin
    wide_fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit, unique = false)), wide; unit = :unit)
    old_wide = gllvm(:(traits(a, b, c) ~ 1 + latent(1 | unit, unique = false)), wide; unit = :unit)
    long_fit = gllvm(@formula(value ~ 1), long; K = 1, response = :response, unit = :unit)
    old_long = gllvm(@formula(value ~ 1), legacy; K = 1)

    @test wide_fit.fit.converged && old_wide.fit.converged && long_fit.converged && old_long.converged
    @test wide_fit.traits == labels
    @test loglikelihood(wide_fit) ≈ loglikelihood(old_wide) atol = 1e-8
    @test loglikelihood(long_fit) ≈ loglikelihood(old_long) atol = 1e-8
    @test loglikelihood(wide_fit) ≈ loglikelihood(long_fit) atol = 1e-6
    @test Matrix(extract_Sigma(wide_fit).Sigma) ≈ extract_Sigma(long_fit).Sigma atol = 1e-5
    @test loglikelihood(wide_fit) ≈ -214.9776265364866 atol = 1e-6 rtol = 0
end
println("Julia Gaussian response naming comparisons passed")
