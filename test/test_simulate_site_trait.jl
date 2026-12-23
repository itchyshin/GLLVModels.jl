using GLLVModels, Test, Random, LinearAlgebra

@testset "G10 simulate_site_trait (R parity)" begin
    @testset "defaults and seed reproducibility" begin
        s1 = simulate_site_trait(; n_sites = 12, n_species = 6, n_traits = 3,
                                 mean_species_per_site = 3, seed = 42)
        s2 = simulate_site_trait(; n_sites = 12, n_species = 6, n_traits = 3,
                                 mean_species_per_site = 3, seed = 42)
        @test s1.data.value == s2.data.value
        @test s1.data.site == s2.data.site
        @test s1.data.species == s2.data.species
        @test s1.truth.alpha == s2.truth.alpha
        @test hasproperty(s1.data, :env_1) && hasproperty(s1.data, :env_2)
        @test !hasproperty(s1.data, :lon)
        @test Set(s1.data.trait) == Set(["trait_1", "trait_2", "trait_3"])
        @test length(s1.data.value) % 3 == 0
    end

    @testset "covariate-free n_predictors = 0" begin
        s0 = simulate_site_trait(; n_sites = 8, n_species = 4, n_traits = 2,
                                 n_predictors = 0, seed = 7)
        @test size(s0.truth.beta) == (2, 0)
        @test !hasproperty(s0.data, :env_1)
    end

    @testset "full random-effect tiers: between, within, phylo, species, spatial" begin
        ns, nsp, nt = 15, 6, 3
        ΛB = [0.8 0.1; 0.5 -0.4; -0.2 0.7]
        ΛW = reshape([0.4, -0.3, 0.5], nt, 1)
        A = 0.3 .* ones(nsp, nsp) + 0.7 * I
        coords = hcat(collect(range(0.0, 1.0; length = ns)), zeros(ns))
        sf = simulate_site_trait(; n_sites = ns, n_species = nsp, n_traits = nt,
                                 mean_species_per_site = 4,
                                 Lambda_B = ΛB, Lambda_W = ΛW,
                                 psi_B = 0.2, psi_W = [0.1, 0.2, 0.3],
                                 Cphy = A, sigma2_phy = 0.4, sigma2_sp = 0.15,
                                 spatial_range = 0.5, sigma2_spa = 0.25,
                                 coords = coords, seed = 99)
        @test size(sf.truth.z_B) == (ns, 2)
        @test sf.truth.z_W !== nothing && size(sf.truth.z_W, 2) == 1
        @test sf.truth.psi_B == fill(0.2, nt)
        @test sf.truth.sigma2_phy == fill(0.4, nt)
        @test sf.truth.sigma2_spa == fill(0.25, nt)
        @test hasproperty(sf.data, :lon) && hasproperty(sf.data, :lat)
        @test sf.Cphy == A
        @test sf.coords == coords
        @test all(isfinite, sf.data.value)
    end

    @testset "R argument validation guards" begin
        @test_throws ArgumentError simulate_site_trait(; n_predictors = -1)
        @test_throws ArgumentError simulate_site_trait(; spatial_range = 0.5)
        @test_throws ArgumentError simulate_site_trait(; sigma2_spa = 0.5)
        @test_throws ArgumentError simulate_site_trait(; sigma2_phy = 0.5)
        @test_throws ArgumentError simulate_site_trait(; n_species = 5, Cphy = Matrix(1.0I, 4, 4))
    end
end
