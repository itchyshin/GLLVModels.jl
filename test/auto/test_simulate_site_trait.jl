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

    # One term at a time, everything else switched off (alpha = 0, no covariates,
    # sigma2_eps = 0), so `value` is that term alone.
    @testset "each term enters `value` with the stated size" begin
        nt = 2
        off = (n_traits = nt, n_predictors = 0, alpha = zeros(nt), sigma2_eps = 0.0)
        tr(s, t) = s.data.value[s.data.trait .== "trait_$t"]
        # Fixed part: alpha + beta * env, exactly.
        β = [0.5 -1.0; 2.0 0.3]
        sx = simulate_site_trait(; n_sites = 9, n_species = 4, n_traits = nt, n_predictors = 2,
                                 alpha = [1.0, -2.0], beta = β, sigma2_eps = 0.0, seed = 1)
        for t in 1:nt
            r = sx.data.trait .== "trait_$t"
            @test sx.data.value[r] ≈ [1.0, -2.0][t] .+ β[t, 1] .* sx.data.env_1[r] .+ β[t, 2] .* sx.data.env_2[r]
        end
        # Latent terms, exactly: rows of z_B by site, rows of z_W by first appearance.
        ΛB = [0.8 0.1; 0.5 -0.4]
        sb = simulate_site_trait(; n_sites = 12, n_species = 5, off..., Lambda_B = ΛB, seed = 2)
        ΛW = reshape([0.4, -0.3], nt, 1)
        sw = simulate_site_trait(; n_sites = 12, n_species = 15, off..., Lambda_W = ΛW, seed = 3)
        @test size(sw.truth.z_W, 1) == length(unique(sw.data.site_species))
        for t in 1:nt
            r = sb.data.trait .== "trait_$t"
            @test tr(sb, t) ≈ (sb.truth.z_B * ΛB')[sb.data.site[r], t]
            @test tr(sw, t) ≈ sw.truth.z_W * ΛW[t, :]
        end

        # Variances. Each limit is about 5 standard errors of a sample variance,
        # sqrt(2 / m) relative, for m independent draws.
        near(v, target, m) = isapprox(v, target; rtol = 5 * sqrt(2 / m))
        m = 2000
        msq(x) = sum(abs2, x) / length(x)
        big = 1e6                       # every species occurs at every site
        se = simulate_site_trait(; n_sites = 1, n_species = m, mean_species_per_site = big,
                                 off..., sigma2_eps = 0.6, seed = 4)
        spw = simulate_site_trait(; n_sites = 1, n_species = m, mean_species_per_site = big,
                                  off..., psi_W = [0.3, 1.2], seed = 5)
        spb = simulate_site_trait(; n_sites = m, n_species = 2, mean_species_per_site = big,
                                  off..., psi_B = [0.3, 1.2], seed = 6)
        ssp = simulate_site_trait(; n_sites = 2, n_species = m, mean_species_per_site = big,
                                  off..., sigma2_sp = [0.3, 1.2], seed = 7)
        for (t, v) in ((1, 0.3), (2, 1.2))
            @test near(msq(tr(se, t)), 0.6, m)
            @test near(msq(tr(spw, t)), v, m)
            b = reshape(tr(spb, t), 2, m)               # species within site
            @test b[1, :] == b[2, :]                    # shared by the whole site
            @test near(msq(b[1, :]), v, m)
            q = reshape(tr(ssp, t), m, 2)
            @test q[:, 1] == q[:, 2]                    # the same species at both sites
            @test near(msq(q[:, 1]), v, m)
        end

        # Correlated terms, on independent pairs: phylogenetic correlation 0.6, and
        # exp(-0.25 / 0.5) for two sites 0.25 apart (pairs are 100 apart).
        np = 500
        A = Matrix(1.0I, 2np, 2np)
        for i in 1:np; A[2i - 1, 2i] = A[2i, 2i - 1] = 0.6; end
        sphy = simulate_site_trait(; n_sites = 1, n_species = 2np, mean_species_per_site = big,
                                   off..., Cphy = A, sigma2_phy = [0.4, 1.5], seed = 8)
        xy = zeros(2np, 2)
        for i in 1:np; xy[2i - 1, 1] = 100.0 * i; xy[2i, 1] = 100.0 * i + 0.25; end
        sspa = simulate_site_trait(; n_sites = 2np, n_species = 1, off..., coords = xy,
                                   spatial_range = 0.5, sigma2_spa = [0.4, 1.5], seed = 9)
        for (s, ρ) in ((sphy, 0.6), (sspa, exp(-0.5))), (t, v) in ((1, 0.4), (2, 1.5))
            x = reshape(tr(s, t), 2, np)
            @test near(msq(x), v, np)
            @test isapprox(sum(x[1, :] .* x[2, :]) / np, ρ * v; atol = 5 * v * sqrt((1 + ρ^2) / np))
        end
    end

    @testset "R argument validation guards" begin
        @test_throws ArgumentError simulate_site_trait(; n_predictors = -1)
        @test_throws ArgumentError simulate_site_trait(; spatial_range = 0.5)
        @test_throws ArgumentError simulate_site_trait(; sigma2_spa = 0.5)
        @test_throws ArgumentError simulate_site_trait(; sigma2_phy = 0.5)
        @test_throws ArgumentError simulate_site_trait(; n_species = 5, Cphy = Matrix(1.0I, 4, 4))
    end
end
