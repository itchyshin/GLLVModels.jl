using DelimitedFiles, GLLVModels, Test

@testset "Fresh Gaussian predictions keep the full fitted unit grid" begin
    path = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "gaussian-model-comparison.csv")
    rows = readdlm(path, ',', Float64; skipstart = 1)
    wide = (id = Int.(rows[:, 1]), a = rows[:, 2],
            b = Vector{Union{Missing,Float64}}(rows[:, 3]), c = rows[:, 4])
    wide.b[4] = missing
    fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)),
                wide; unit = :id, missing = miss_control(response = "drop"))
    @test ismissing(fit.responses[2, 4])
    grid = (id = [4, 4, 997, missing], response = ["b", "a", "b", "a"])
    conditional = predict(fit; newdata = grid)
    population = predict(fit; newdata = grid, re_form = :zero)
    training = predict(fit)
    @test isequal(conditional.id, grid.id)
    @test conditional.response == grid.response
    @test conditional.est[1:2] ≈ training[[2, 1], 4]
    @test abs(conditional.est[1] - population.est[1]) > 1e-3
    @test conditional.est[3:4] == population.est[3:4]

    fixed = gllvm(:(responses(a, b, c) ~ 1), wide; unit = :id,
                  missing = miss_control(response = "include"))
    no_unit = (response = ["b", "a", "b"],)
    @test predict(fixed; newdata = no_unit).est ≈ predict(fixed)[[2, 1, 2], 4]
    @test predict(fixed; newdata = no_unit) == predict(fixed; newdata = no_unit, re_form = :zero)
end
