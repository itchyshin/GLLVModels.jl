using GLLVModels, Random, Test

@testset "Temporal bootstrap R seed stream" begin
    @test GLLVModels._r_temporal_bootstrap_seeds(260931,3) ==
          [560641,1302267164,1709810938]
    @test_throws TemporalContractError bootstrap_temporal(nothing; rule=:gllvmtmb)
end
