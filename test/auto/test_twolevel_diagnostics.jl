using DelimitedFiles, GLLVModels, Random, Test

@testset "Ordinary replicated Gaussian simulation and residual controls" begin
    raw, header = readdlm(joinpath(@__DIR__,"..","..","docs","src","assets",
                                  "replicated-gaussian.csv"),',',Any;header=true)
    wide = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(raw)))
    formula = :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=true) +
                 latent(1|unit_obs,d=1,unique=true))
    combined = gllvm(formula,wide;unit=:unit,unit_obs=:unit_obs)
    fit = gllvm(formula,wide;unit=:unit,unit_obs=:unit_obs,known_sigma_eps=.05)
    @test simulate(combined; nsim=2,condition_on_RE=true) == repeat(fitted(combined),1,2)
    ties = diagnostic_table(GLLVModels.residuals(combined;type=:simulation_rank,
                                scale=:uniform,seed=9,nsim=3,condition_on_RE=true))
    @test fitted(combined) == combined.frame[combined.measured_key]
    @test ties.u == GLLVModels._coefficient_r_uniforms(10,432)
    @test_throws "positive known_sigma_eps" GLLVModels.residuals(combined)
    @test size(diagnostic_table(GLLVModels.residuals(combined;type=:simulation_rank,
                scale=:uniform,seed=9,nsim=3,condition_on_RE=false)).u) == (432,)
    conditional = simulate(fit; condition_on_RE=true,seed=7,nsim=2)
    @test size(conditional) == (432,2)
    @test conditional == simulate(fit,2; condition_on_RE=true,seed=7)
    @test simulate(fit; rng=MersenneTwister(7)) == simulate(fit; rng=MersenneTwister(7))
    @test simulate(fit; seed=7,nsim=2) != conditional
    @test_throws ArgumentError simulate(fit; seed=7,rng=MersenneTwister(7))
    @test_throws ArgumentError simulate(fit,2; nsim=2)
    @test_throws ArgumentError simulate(fit; nsim=0)
    @test_throws "each fitted level once" simulate(fit;unit_levels=["u01"])
    @test_throws "each fitted level once" simulate(fit;unit_obs_levels=["o001"])
    @test_throws "one +1 or -1" simulate(fit;loading_signs=(unit=[0],))
    @test_throws "marginal training" simulate(fit;condition_on_RE=true,unit_levels=unique(wide.unit))
    @test_throws "No fitted rows matched" GLLVModels.residuals(fit;response="unknown")
    @test_throws "at least 2" GLLVModels.residuals(fit;type=:simulation_rank,nsim=1)
    @test_throws ArgumentError GLLVModels.residuals(fit;type=:simulation_rank,nsim=2,ndraws=3)

    # Same known keys in a different order reuse the fitted conditional means.
    training = predict(fit;format=:table)
    rows = [15,1,8]
    fresh = (unit=training.unit[rows],unit_obs=training.unit_obs[rows],
             response=training.response[rows])
    @test predict(fit,fresh) ≈ training.est[rows] atol=1e-12 rtol=0
    @test_logs (:warn,r"within-unit") simulate(fit;seed=9,
        newdata=(unit=fresh.unit,response=fresh.response))
    @test_throws "unseen observation-record" simulate(fit;newdata=merge(fresh,
                                     (unit_obs=fill("unseen",3),)),seed=9)
    ranks = diagnostic_table(GLLVModels.residuals(fit;type=:simulation_rank,nsim=3,
                             seed=9,response=["a","unseen"],scale=:uniform))
    @test all(==("a"),ranks.trait)
    @test ranks.unit_obs == wide.unit_obs
    @test all(u -> 0 < u < 1,ranks.u)
end
