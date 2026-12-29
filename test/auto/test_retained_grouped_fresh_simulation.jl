using GLLVModels, Random, Test
using Distributions: Beta, Gamma

@testset "Retained grouped-family fresh simulation" begin
    table = (; unit=8:-1:1,
             a=[0.24, missing, 0.44, 0.36, 0.87, 0.12, 0.63, 0.57],
             b=[0.18, 0.34, 0.21, 0.62, 0.33, 0.47, 0.54, 0.29])
    grid = (; unit=[5, 9, 5], response=["b","a","b"])
    formula = :(responses(a, b) ~ 1)
    for family in (Beta(), Gamma())
        options = family isa Gamma ? (; disp_group=:response) : (;)
        fit = gllvm(formula, table; family, options..., unit=:unit, keep_data=true,
                    missing=miss_control(response="include"))
        μ = predict(fit,grid; format=:r_vector)
        dispersion = GLLVModels._bridge_grouped_dispersion(fit.fit)[[2,1,2]]
        law = family isa Beta ? Beta.(μ .* dispersion,(1 .- μ) .* dispersion) :
                                Gamma.(dispersion,μ ./ dispersion)
        generator = Xoshiro(87)
        expected = [rand(generator, d) for d in law, _ in 1:3]
        @test simulate(fit; newdata=grid, nsim=3, rng=Xoshiro(87)) == expected
        singleton = simulate(fit; newdata=(; unit=[5],response=["b"]), nsim=3, seed=81)
        @test size(singleton) == (3,1)
        @test_throws ArgumentError simulate(fit; newdata=(; unit=[5],response=["absent"]), seed=81)
        @test_throws ArgumentError simulate(fit; newdata=grid, seed=81, level_order=[5,9])
    end
end
