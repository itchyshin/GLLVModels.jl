using DelimitedFiles, GLLVModels, StatsModels, Test

@testset "Gaussian missing-predictor constructor" begin
    models = (
        "default" => impute_model(@formula(x ~ 1)),
        "explicit" => impute_model(@formula(x ~ z + w); family = GLLVModels.Normal()),
        "zero-intercept" => impute_model(@formula(x ~ 0 + z)),
    )
    for file in ARGS
        refs = readdlm(file, '\t'; skipstart = 1)
        for (index, (name, model)) in enumerate(models)
            @test refs[index, 1] == name
            @test String(model.lhs) == refs[index, 2]
            @test join(model.rhs, "|") == refs[index, 3]
            @test string(model.intercept) == lowercase(string(refs[index, 4]))
            @test String(model.family) == refs[index, 5]
        end
    end
    @test_throws ArgumentError impute_model(FormulaTerm(ConstantTerm(0), Term(:z)))
    @test_throws ArgumentError impute_model(@formula(x ~ z); family = GLLVModels.Poisson())
end
