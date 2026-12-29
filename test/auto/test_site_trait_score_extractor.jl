using GLLVModels, Test

@testset "Extract site-trait simulator scores" begin
    inputs = (; n_sites = 12, n_species = 2, n_traits = 3, n_predictors = 0, seed = 91)
    B = reshape([0.8, -0.3, 0.4], :, 1)
    W = [0.7 -0.5; 0.1 0.2; 0.4 0.5]
    sim = simulate_site_trait(; inputs..., Lambda_B = B, Lambda_W = W)
    unit = extract_latent_scores(sim)
    within = extract_latent_scores(sim; level = :unit_obs)
    @test unit == sim.truth.z_B
    @test within == sim.truth.z_W
    @test unit !== sim.truth.z_B
    @test within !== sim.truth.z_W
    @test (@test_logs (:warn, r"level B is deprecated") extract_latent_scores(sim; level = "B")) == unit
    @test (@test_logs (:warn, r"level W is deprecated") extract_latent_scores(sim; level = :W)) == within

    only_unit = simulate_site_trait(; inputs..., Lambda_B = B)
    only_observation = simulate_site_trait(; inputs..., Lambda_W = W)
    empty = simulate_site_trait(; inputs...)
    @test extract_latent_scores(only_unit; level = :unit_obs) === nothing
    @test extract_latent_scores(only_observation; format = :matrix) === nothing
    @test extract_latent_scores(empty) === nothing
    @test extract_latent_scores(empty; level = :unit_obs, format = :matrix) === nothing
    @test extract_latent_scores(only_unit) == only_unit.truth.z_B
    @test extract_latent_scores(only_observation; level = :unit_obs) == only_observation.truth.z_W

    @test_throws ArgumentError extract_latent_scores(sim; level = :unknown)
    @test_throws ArgumentError extract_latent_scores(sim; level = missing)
    @test_throws ArgumentError extract_latent_scores(sim; format = :unknown)
    @test_throws ArgumentError extract_latent_scores((; data = nothing, truth = nothing,
                                                       sim.Cphy, sim.coords))
end
