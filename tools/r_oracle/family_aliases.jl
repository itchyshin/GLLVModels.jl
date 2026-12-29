using GLLVModels, Test

@testset "Family names from gllvmTMB" begin
    for (make, native, label, link, wrong) in (
        (nbinom1, NB1(), :log, LogLink(), "identity"),
        (nbinom2, GLLVModels.NegativeBinomial(), :log, LogLink(), "identity"),
        (betabinomial, BetaBinom(), :logit, LogitLink(), "cloglog"),
    )
        @test nameof(make) in names(GLLVModels)
        @test make() === native
        @test make(link = String(label)) === native
        @test make(label) === native
        @test make(link) === native
        @test_throws ArgumentError make(link = wrong)
    end
end
