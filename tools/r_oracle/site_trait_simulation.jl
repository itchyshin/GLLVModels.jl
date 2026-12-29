using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Pinned site-trait simulation design" begin
    dir = only(ARGS)
    n, p = 16, 3
    alpha = [-1.0, 0.5, 2.0]
    flat = simulate_site_trait(; n_sites = n, n_species = 1, n_traits = p,
                                n_predictors = 0, alpha, sigma2_eps = 0, seed = 91)
    pinned, header = readdlm(joinpath(dir, "flat.csv"), ',', Any; header = true)
    @test string.(collect(keys(flat.data))) == vec(header)
    for (i, column) in enumerate(values(flat.data))
        @test column == pinned[:, i]
    end
    @test flat.truth.z_B === flat.truth.z_W === nothing
    @test flat.Cphy === flat.coords === nothing

    B = reshape([0.7, -0.3, 0.4], :, 1)
    W = [0.6 -0.3; 0.5 0.4; -0.2 0.8]
    beta = [0.25 0.2; -0.5 -0.1; 0.1 0.25]
    options = (; n_sites = n, n_species = 4, n_traits = p, mean_species_per_site = 1000,
               n_predictors = 2, alpha, beta, Lambda_B = B, Lambda_W = W, sigma2_eps = 0, seed = 92)
    sim = simulate_site_trait(; options...)
    @test isequal(sim, simulate_site_trait(; options...))
    data = sim.data
    reference, names = readdlm(joinpath(dir, "design.csv"), ',', Any; header = true)
    columns = Tuple(Symbol.(vec(names)))
    @test [Tuple(getproperty(data, col)[i] for col in columns) for i in eachindex(data.site)] ==
        collect(Tuple.(eachrow(reference)))
    @test size(sim.truth.z_B) == (n, 1)
    @test size(sim.truth.z_W) == (n * 4, 2)
    order = Dict(label => i for (i, label) in enumerate(unique(data.site_species)))
    reconstructed = map(eachindex(data.value)) do i
        t = parse(Int, last(split(data.trait[i], '_')))
        alpha[t] + dot(beta[t, :], (data.env_1[i], data.env_2[i])) +
            dot(B[t, :], sim.truth.z_B[data.site[i], :]) +
            dot(W[t, :], sim.truth.z_W[order[data.site_species[i]], :])
    end
    @test maximum(abs, reconstructed - data.value) < 1e-12
end

@testset "Simulated scores in pinned R row and column order" begin
    dir = only(ARGS)
    sim = simulate_site_trait(; n_sites = 16, n_species = 4, n_traits = 3,
        mean_species_per_site = 1000, n_predictors = 2, alpha = [-1.0, 0.5, 2.0],
        beta = [0.25 0.2; -0.5 -0.1; 0.1 0.25], Lambda_B = reshape([0.7, -0.3, 0.4], :, 1),
        Lambda_W = [0.6 -0.3; 0.5 0.4; -0.2 0.8], sigma2_eps = 0, seed = 92)
    for (level, file, truth, labels) in (
        (:unit, "unit-scores.csv", sim.truth.z_B, string.(unique(sim.data.site))),
        (:unit_obs, "observation-scores.csv", sim.truth.z_W, unique(sim.data.site_species)),
    )
        r, header = readdlm(joinpath(dir, file), ',', Any; header = true)
        native = extract_latent_scores(sim; level)
        named = extract_latent_scores(sim; level = String(level), format = :matrix)
        @test size(named) == (size(r, 1), size(r, 2) - 1)
        @test named.rownames == string.(r[:, 1])
        @test named.colnames == Tuple(vec(header)[2:end])
        @test native == truth
        @test all(named[key, "LV1"] == truth[i, 1] for (i, key) in pairs(labels))
        @test String(level) == "unit" || labels != named.rownames
    end
    @test_throws r"no extract_latent_scores method" extract_latent_scores(3)
end

@testset "Simulated observation keys with two-digit components" begin
    sim = simulate_site_trait(; n_sites = 12, n_species = 12, n_traits = 3,
                              mean_species_per_site = 1000,
                              Lambda_W = [0.6 -0.3; 0.5 0.4; -0.2 0.8], seed = 19)
    named = extract_latent_scores(sim; level = :unit_obs, format = :matrix)
    r, _ = readdlm(joinpath(only(ARGS), "two-digit-keys.csv"), ',', String; header = true)
    @test named.rownames == vec(r)
    @test named.rownames[1:4] == ["1_1", "1_10", "1_11", "1_12"]
end
