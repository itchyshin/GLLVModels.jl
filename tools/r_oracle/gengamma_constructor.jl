using DelimitedFiles, GLLVModels, Test

@testset "Generalized gamma links and formula admission" begin
    models = (gengamma(), gengamma(link = "log"),
              gengamma(link = "identity"), gengamma(link = "inverse"))
    for file in ARGS
        reference = readdlm(file, '\t'; skipstart = 1)
        for (i, model) in enumerate(models)
            @test model isa GLLVModels.GenGamma
            @test reference[i, 1] == "gengamma"
            @test reference[i, 2] == ("log", "log", "identity", "inverse")[i]
            @test GLLVModels.linkinv.(Ref(model.link), [0.25, 1.5]) ≈ Float64.(reference[i, 3:4])
            @test GLLVModels.linkfun.(Ref(model.link), [0.5, 3.0]) ≈ Float64.(reference[i, 5:6])
        end
    end
    wide = (unit = 1:8, a = (1:8) ./ 3, b = (8:-1:1) ./ 5)
    for model in models
        @test_throws ArgumentError gllvm(:(responses(a, b) ~ 1), wide; family = model)
    end
    @test_throws ArgumentError gengamma(link = "logit")
end
