using CategoricalArrays, DelimitedFiles, GLLVModels, StatsModels, Test

function multinomial_reference(folder, name)
    return readdlm(joinpath(folder, name * ".tsv"), '\t'; skipstart = 1)
end

function check_multinomial_formula(fit, directory, name)
    @test fit.fit.converged
    metrics = multinomial_reference(directory, name * "-metrics")
    @test loglikelihood(fit) ≈ metrics[1] atol=1e-7 rtol=0
    @test nobs(fit) == metrics[2]
    @test dof(fit) == metrics[3]
    for type in ("response", "link")
        got = predict(fit; type)
        expected = multinomial_reference(directory, name * "-" * type)
        @test keys(got) == (:unit, :response, :category, :est)
        @test got.unit == expected[:, 1]
        @test got.response == expected[:, 2]
        @test got.category == expected[:, 3]
        @test maximum(abs, got.est - Float64.(expected[:, 4])) < 4e-6
        @test got.est == fitted(fit; type)
    end
    @test predict(fit) == predict(fit; type = :link)
    @test fitted(fit) == predict(fit; type = :response).est
end

@testset "Ordinary formula multinomial baseline and reports" begin
    raw = multinomial_reference(first(ARGS), "input")
    categories = ["frugivore", "insectivore", "granivore", "unused"]
    data = (unit = Int.(raw[:, 1]), response = String.(raw[:, 2]),
            value = categorical(String.(raw[:, 3]); levels = categories), bill = Float64.(raw[:, 4]))
    order = [5:120; 1:4]
    shuffled = map(col -> col[order], data)
    observed = categorical(Union{Missing,String}[String(v) for v in shuffled.value]; levels = categories)
    observed[findfirst(==(29), shuffled.unit)] = missing
    shuffled = merge(shuffled, (; value = observed))
    recipe = @formula(value ~ 1 + bill)
    for (kind, tbl) in (("complete", data), ("shuffled", shuffled), ("include", shuffled)), base in ("default", "granivore")
        family = base == "default" ? multinomial() : multinomial(baseline = base)
        policy = miss_control(response = kind == "include" ? "include" : "drop")
        fit = gllvm(recipe, tbl; response = :response, unit = :unit, family, missing = policy)
        quoted = gllvm(:(value ~ 0 + response + ((0 + response):bill)), tbl; family, missing = policy)
        @test (29 in predict(fit).unit) == (kind != "shuffled")
        @test predict(fit) == predict(quoted)
        @test_throws ArgumentError predict(fit, tbl)
        @test_throws ArgumentError predict(fit; newdata = tbl)
        @test_throws ArgumentError predict(fit; se_fit = true)
        for directory in ARGS
            check_multinomial_formula(fit, directory, kind * "-" * base)
        end
    end
    @test_throws ArgumentError multinomial(link = "probit")
    @test_throws ArgumentError gllvm(recipe, data; family = multinomial(baseline = "unused"))
    @test_throws ArgumentError gllvm(recipe, data; family = multinomial(), K = 1)
    @test_throws ArgumentError gllvm(:(value ~ 0 + response + latent(1 | unit)), data; family = multinomial())
    @test_throws ArgumentError gllvm(:(value ~ 0 + response + bill), data; family = multinomial())
end
