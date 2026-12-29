using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Ordinary replicated Gaussian ordination" begin
    raw, head = readdlm(joinpath(@__DIR__,"..","..","docs","src","assets",
                                "replicated-gaussian.csv"),',',Any;header=true)
    columns = NamedTuple{Tuple(Symbol.(vec(head)))}(Tuple(eachcol(raw)))
    formula = :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=true) +
                 latent(1|unit_obs,d=1,unique=true))
    fit = gllvm(formula,columns;unit=:unit,unit_obs=:unit_obs,known_sigma_eps=.6)
    for (tier,groups) in ((:unit,columns.unit),(:unit_obs,columns.unit_obs))
        levels = reverse(sort(unique(groups)))
        ord = extract_ordination(fit;level=tier,level_order=levels)
        @test ord.row_id == levels
        @test ord.scores.rownames == levels
        @test ord.loadings.rownames == ["a","b","c"]
        @test size(ord.scores) == (length(levels),1)
        flipped = extract_ordination(fit;level=tier,level_order=levels,loading_signs=[-1])
        @test Matrix(flipped.scores) ≈ -Matrix(ord.scores)
        @test Matrix(flipped.loadings) == -Matrix(ord.loadings)
        @test Matrix(extract_latent_scores(fit;level=tier,level_order=levels)) == Matrix(ord.scores)
        @test_throws "each fitted level once" extract_ordination(fit;level=tier,level_order=levels[1:2])
        @test_throws ArgumentError getLV(fit;level=tier,se=true,rotate=:promax)
        inference = @test_logs (:warn,r"unique-variance boundary") getLV(fit;level=tier,se=true,level_order=levels)
        @test inference.scores == ord.scores
        @test all(isnan,inference.se)
    end
end
