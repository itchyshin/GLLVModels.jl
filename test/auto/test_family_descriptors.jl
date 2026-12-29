using GLLVModels, Test

@testset "Constructor-only family descriptors" begin
    mixture = gamma_mix(LogLink(); p_extreme=0.23)
    @test family(mixture) == (; family="gamma_mix", link="log", p_extreme=0.23)
    delta = delta_lognormal_mix(:cloglog, :log; type="standard", p_extreme=0.25)
    @test family(delta).family == ("binomial", "lognormal_mix")
    @test family(delta).components == ("binomial", "lognormal")
    @test GLLVModels.linkinv(delta,0.2; component=2) == exp(0.2)
    @test_throws ArgumentError GLLVModels.linkinv(truncated_nbinom1(),0.2)
    @test_throws ArgumentError lognormal_mix(; p_extreme=true)
    @test_throws ArgumentError delta_gengamma(; type="unsupported")
    @test_throws ArgumentError delta_gengamma(; link1=nothing)

    data = (; unit=1:4, a=[0.1,0.2,0.3,0.4], b=[0.2,0.3,0.4,0.5])
    @test_throws r"Unsupported delta family: .*Beta" gllvm(
        :(responses(a,b) ~ 1), data; unit=:unit, family=delta_beta())
    @test_throws r"Unsupported family: .*gamma_mix" fit_gllvm(
        [0.1 0.4; 0.2 0.5]; family=mixture, K=0)
    @test delta_gamma() isa DeltaGamma
    @test delta_lognormal() isa DeltaLogNormal
    @test BetaHurdle() isa BetaHurdle
end
