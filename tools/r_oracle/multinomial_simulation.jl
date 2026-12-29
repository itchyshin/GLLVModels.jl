using CategoricalArrays, DelimitedFiles, GLLVModels, Random, StatsModels, Test

@testset "Seeded multinomial categorical sampler" begin
    lower = 0.924394314473909
    rounding_tie = [nextfloat(lower), lower, 0.7304221233100424]
    cases = ([1., 1., 1.], [1., 3., 3., 1., 0.], [0.1, 0.2, 0.3, 0.4], [0., 0., 1.],
             rounding_tie,
             ones(300), repeat([1., 3., 0., 5.], 80))
    for reference in ARGS[2:end]
        expected = readdlm(joinpath(reference, "sampler.tsv"), '\t', Int)
        for (i, p) in enumerate(cases)
            stream = GLLVModels._RUniformStream(328)
            table = GLLVModels._multinomial_sampling_table(p)
            observed = [GLLVModels._multinomial_sample_category(table, GLLVModels._r_uniform!(stream))
                        for _ in 1:size(expected, 2)]
            @test observed == expected[i, :]
        end
    end
end

@testset "Ordinary multinomial training simulation" begin
    raw = readdlm(ARGS[1], '\t'; skipstart = 1)
    order = [5:120; 1:4]
    unit = Int.(raw[order, 1])
    value = categorical(Union{Missing,String}[u == 29 ? missing : String(v)
                                               for (u, v) in zip(unit, raw[order, 3])];
                        levels = ["frugivore", "insectivore", "granivore", "unused"])
    data = (; unit, response = String.(raw[order, 2]), value, bill = Float64.(raw[order, 4]))
    importance = repeat([1., 0.5, 0.], 40)
    importance[unit .== 29] .= 2
    for policy in ("drop", "include"), weighted in (false, true)
        fit = gllvm(@formula(value ~ 1 + bill), data; unit = :unit, response = :response,
                    family = multinomial(baseline = "granivore"), missing = miss_control(response = policy),
                    weights = weighted ? repeat(importance; inner = 2) : nothing)
        draws = simulate(fit; nsim = 3, seed = 90210)
        links = predict(fit; type = :link)
        @test isequal(draws, simulate(fit, 3; seed = 90210, condition_on_RE = true))
        @test isequal(simulate(fit; seed = 90210), draws[:, 1:1])
        @test isequal(simulate(fit; nsim = 2, rng = Xoshiro(12)),
                      simulate(fit; nsim = 2, rng = Xoshiro(12)))
        @test_throws ArgumentError simulate(fit; newdata = data)
        @test_throws ArgumentError simulate(fit; nsim = 0)
        @test_throws ArgumentError simulate(fit; nsim = Inf)
        @test_throws ArgumentError simulate(fit; n = 2)
        @test_throws ArgumentError simulate(fit, 1; nsim = 1)
        @test_throws ArgumentError simulate(fit; seed = 3, rng = Xoshiro(12))
        which = weighted ? "TRUE" : "FALSE"
        for reference in ARGS[2:end]
            expected = readdlm(joinpath(reference, "sim-pilot-$policy-$which.tsv"), '\t'; skipstart = 1)
            rows = map(x -> x == "NA" ? missing : Float64(x), expected[:, 5:end])
            @test links.unit == expected[:, 1]
            @test links.category == expected[:, 4]
            @test isequal(draws, rows)
        end
    end
end
