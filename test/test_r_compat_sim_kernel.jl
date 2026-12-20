using GLLVModels, Test, Random, LinearAlgebra

@testset "R-compatible options: simulate_unit_trait (G18) and diagnose_kernel_separability (G23)" begin
    @testset "G18 simulate_unit_trait keeps Julia defaults and adds seed / r_defaults / format=:long" begin
        s1 = simulate_unit_trait(MersenneTwister(11); n_units = 10, n_obs_per_unit = 2, n_traits = 3)
        s2 = simulate_unit_trait(; n_units = 10, n_obs_per_unit = 2, n_traits = 3, seed = 11)
        @test s1.Y == s2.Y
        @test s1.individual == s2.individual
        @test s1.truth.alpha == zeros(3)
        @test s1.truth.psi_B == fill(0.5, 3)

        sr = simulate_unit_trait(; n_units = 8, n_obs_per_unit = 2, n_traits = 3,
                                 seed = 12, r_defaults = true)
        @test any(!=(0.0), sr.truth.alpha)
        @test size(sr.truth.Lambda_B) == (3, 0)
        @test size(sr.truth.Lambda_W) == (3, 0)
        @test sr.truth.psi_B == zeros(3)
        @test sr.truth.psi_W == zeros(3)

        sl = simulate_unit_trait(; n_units = 5, n_obs_per_unit = 2, n_traits = 3,
                                 seed = 13, format = "long")
        @test hasproperty(sl, :data) && hasproperty(sl, :truth)
        @test length(sl.data.y) == 5 * 2 * 3
        @test Set(sl.data.unit) == Set(1:5)
        @test Set(sl.data.trait) == Set(1:3)
        @test_throws ArgumentError simulate_unit_trait(; format = :bogus)
    end

    @testset "G23 diagnose_kernel_separability adds R kernel-matrix overload and keeps fit method" begin
        # Two identical kernels -> similarity 1.0 (:high)
        K1 = [1.0 0.6 0.2; 0.6 1.0 0.5; 0.2 0.5 1.0]
        K2 = copy(K1)
        # Orthogonal off-diagonal kernel
        K3 = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
        res = diagnose_kernel_separability(K1, K2, K3; names = ["phylo", "phylo2", "iid"])
        @test size(res.similarity) == (3, 3)
        @test res.similarity[1, 2] ≈ 1.0
        @test res.similarity[1, 3] ≈ 0.0
        @test res.pairs.overlap_class[1] == :high
        @test res.pairs.recommendation[1] == :collapse_or_single_covariance
        @test res.pairs.overlap_class[2] == :near_orthogonal
        @test res.pairs.recommendation[2] == :separable_candidate

        @test_throws ArgumentError diagnose_kernel_separability(K1, zeros(2, 2))
        @test_throws ArgumentError diagnose_kernel_separability(K1, K2; thresholds = (near_orthogonal = 0.8, high = 0.5))
        @test_throws ArgumentError diagnose_kernel_separability(K1, K2; thresholds = (near_orthogonal = 0.25, high = 1.0))
        @test_throws ArgumentError diagnose_kernel_separability(K1, K2; names = ["dup", "dup"])
        @test res.note isa String && occursin("Frobenius-style", res.note)
        @test diagnose_kernel_separability(K1, K2).names == ["K1", "K2"]

        # Asymmetric kernel is symmetrised as (K + K') / 2 matching R .kernel_separability_matrix
        Kasym = [1.0 0.8 0.0; 0.4 1.0 0.2; 0.4 0.8 1.0]
        Ksym = 0.5 .* (Kasym .+ Kasym')
        @test diagnose_kernel_separability(Kasym, Ksym).similarity[1, 2] ≈ 1.0

        # level_names alignment reorders kernels to the first kernel's level order
        perm = [3, 1, 2]
        K1_perm = K1[perm, perm]
        res_al = diagnose_kernel_separability(K1, K1_perm;
            level_names = (["a", "b", "c"], ["c", "a", "b"]))
        @test res_al.similarity[1, 2] ≈ 1.0
        @test_throws ArgumentError diagnose_kernel_separability(K1, K1_perm;
            level_names = (["a", "b", "c"], ["a", "b", "z"]))

        # Existing single-argument fit method still works unchanged
        Random.seed!(3)
        y = randn(3, 40)
        fit = fit_gaussian_gllvm(y; K = 1)
        fit_diag = diagnose_kernel_separability(fit)
        @test fit_diag isa NamedTuple
    end
end
