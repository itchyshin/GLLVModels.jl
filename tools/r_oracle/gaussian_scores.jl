# Compare unit labels and latent scores up to the rank-one sign convention.
using DelimitedFiles, GLLVModels, LinearAlgebra, Printf, Test

fixture, reference, model = ARGS
unique_component = model == "unique"
values, header = readdlm(fixture, ',', Float64; header = true)
values = reverse(values; dims = 1)
names = Tuple(Symbol.(vec(header)))
units = [@sprintf("unit-%03d", i) for i in Int.(values[:, 1])]
wide = NamedTuple{names}((units, eachcol(values[:, 2:end])...))
formula = unique_component ?
    :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = true)) :
    :(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false))
fit = gllvm(formula, wide; unit = :id)

@testset "Gaussian scores for $model" begin
    r, header = readdlm(reference, ',', Any; header = true)
    @test vec(header) == ["unit", "LV1"]
    @test fit.fit.converged
    scores = extract_latent_scores(fit)
    named = extract_latent_scores(fit; level = "unit", format = :matrix)
    @test scores isa Matrix{Float64}
    @test named.rownames == units
    @test named.colnames == ("LV1",)
    @test Matrix(named) == scores
    @test named[first(units), "LV1"] == scores[1, 1]
    @test extract_latent_scores(fit; level = :unit_obs) === nothing
    @test extract_latent_scores(fit; level = "unit_obs", format = :matrix) === nothing
    @test (@test_logs (:warn, r"level B is deprecated") extract_latent_scores(fit; level = "B")) == scores
    @test (@test_logs (:warn, r"level W is deprecated") extract_latent_scores(fit; level = :W)) === nothing
    @test_throws ArgumentError extract_latent_scores(fit; level = :unsupported)
    @test_throws ArgumentError extract_latent_scores(fit; format = :unsupported)
    lookup = Dict(r[:, 1] .=> r[:, 2])
    @test Set(keys(lookup)) == Set(units)
    target = Float64[lookup[label] for label in units]
    signs = sign(dot(vec(scores), target))
    error = maximum(abs.(signs .* vec(scores) .- target))
    @info "Maximum absolute Gaussian latent-score difference after sign alignment" model error
    @test error < 1e-4
end
