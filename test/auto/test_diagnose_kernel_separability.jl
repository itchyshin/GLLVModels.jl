using GLLVModels, Test, LinearAlgebra

# Fixed-kernel diagnose_kernel_separability, matching gllvmTMB
# R/kernel-helpers.R (.kernel_pair_similarity and the class thresholds).
# The fit method stays covered by test/test_diagnostics.jl.

struct _LabeledKernel <: AbstractMatrix{Float64}
    parent::Matrix{Float64}
    rownames::Union{Nothing,Vector{String}}
    colnames::Union{Nothing,Vector{String}}
end
Base.size(A::_LabeledKernel) = size(A.parent)
Base.getindex(A::_LabeledKernel, i::Int, j::Int) = A.parent[i, j]

struct _DimnamedKernel <: AbstractMatrix{Float64}
    parent::Matrix{Float64}
    dimnames::Tuple
end
Base.size(A::_DimnamedKernel) = size(A.parent)
Base.getindex(A::_DimnamedKernel, i::Int, j::Int) = A.parent[i, j]

struct _NotAKernelFit end

const _SEP_NOTE =
    "Off-diagonal Frobenius-style similarity between fixed kernel tiers. " *
    "High overlap means component-specific Gamma_shape separation is weak evidence; " *
    "report one network-conditioned covariance unless simulations justify the split."

function _labeled(A::AbstractMatrix, rows, cols=rows)
    return _LabeledKernel(Matrix{Float64}(A), String.(rows), cols === nothing ? nothing : String.(cols))
end

@testset "diagnose_kernel_separability fixed kernels" begin
    K_id = [1.0 0.5; 0.5 1.0]
    K_anti = [1.0 -0.5; -0.5 1.0]
    K_diag = [2.0 0.0; 0.0 3.0]
    K_other_diag = [4.0 0.0 0.0; 0.0 5.0 0.0; 0.0 0.0 6.0]
    K_orth_a = [1.0 1.0 0.0;
                1.0 1.0 0.0;
                0.0 0.0 1.0]
    K_orth_b = [1.0 0.0 1.0;
                0.0 1.0 0.0;
                1.0 0.0 1.0]
    s15 = sqrt(15.0)
    s51 = sqrt(51.0)
    K_025 = [1.0 1.0 s15;
             1.0 1.0 0.0;
             s15 0.0 1.0]
    K_070 = [1.0 7.0 s51;
             7.0 1.0 0.0;
             s51 0.0 1.0]
    K_low = [1.0 1.0 4.0;
             1.0 1.0 0.0;
             4.0 0.0 1.0]
    K_mod = ones(3, 3)

    @testset "off-diagonal Frobenius values" begin
        same = diagnose_kernel_separability(K_id, K_id)
        @test same.pairs[1].similarity == 1.0
        @test same.pairs[1].overlap_class == "high"
        @test same.pairs[1].recommendation == "collapse_or_single_covariance"
        @test same.similarity == [1.0 1.0; 1.0 1.0]
        @test same.names == same.kernel_names == ["K1", "K2"]
        @test same.thresholds == (near_orthogonal = 0.25, high = 0.7)
        @test same.note == _SEP_NOTE
        @test keys(same.pairs[1]) == (:level_1, :level_2, :similarity, :overlap_class, :recommendation)

        anti = diagnose_kernel_separability(K_id, K_anti)
        @test anti.pairs[1].similarity == -1.0
        @test anti.pairs[1].overlap_class == "near_orthogonal"
        @test anti.pairs[1].recommendation == "separable_candidate"

        orth = diagnose_kernel_separability(K_orth_a, K_orth_b)
        @test orth.pairs[1].similarity == 0.0
        @test orth.pairs[1].overlap_class == "near_orthogonal"

        both_diag = diagnose_kernel_separability(K_diag, [9.0 0.0; 0.0 8.0])
        @test both_diag.pairs[1].similarity == 1.0
        one_diag = diagnose_kernel_separability(K_diag, K_id)
        @test one_diag.pairs[1].similarity == 0.0
        @test one_diag.pairs[1].overlap_class == "near_orthogonal"

        # 1e-12 is the R cutoff, and it is strict.
        Z = [1.0 0.0; 0.0 1.0]
        tiny = [1.0 1e-13; 1e-13 1.0]
        edge = [1.0 1e-12; 1e-12 1.0]
        @test diagnose_kernel_separability(Z, Z).pairs[1].similarity == 1.0
        @test diagnose_kernel_separability(Z, tiny).pairs[1].similarity == 1.0
        @test diagnose_kernel_separability(Z, edge).pairs[1].similarity == 0.0
        @test diagnose_kernel_separability(fill(3.0, 1, 1), fill(-2.0, 1, 1)).pairs[1].similarity == 1.0

        # Raw off-diagonals are orthogonal; (K+K')/2 makes the pair identical.
        A = [1.0 1.0; 0.0 1.0]
        B = [1.0 0.0; 1.0 1.0]
        @test diagnose_kernel_separability(A, B).pairs[1].similarity == 1.0

        # Integer matrices take the same numeric path.
        @test diagnose_kernel_separability([1 1; 1 1], [1 0; 0 1]).pairs[1].similarity == 0.0
    end

    @testset "threshold boundaries" begin
        at_near = diagnose_kernel_separability(K_orth_a, K_025)
        @test at_near.pairs[1].similarity == 0.25
        @test at_near.pairs[1].overlap_class == "moderate"
        @test at_near.pairs[1].recommendation == "sensitivity_required"

        at_high = diagnose_kernel_separability(K_orth_a, K_070)
        @test at_high.pairs[1].similarity == 0.7
        @test at_high.pairs[1].overlap_class == "high"
        @test at_high.pairs[1].recommendation == "collapse_or_single_covariance"

        below = diagnose_kernel_separability(K_orth_a, K_low)
        @test below.pairs[1].similarity < 0.25
        @test below.pairs[1].overlap_class == "near_orthogonal"
        @test below.pairs[1].recommendation == "separable_candidate"

        mid = diagnose_kernel_separability(K_orth_a, K_mod)
        @test 0.25 < mid.pairs[1].similarity < 0.70
        @test mid.pairs[1].overlap_class == "moderate"
        @test mid.pairs[1].recommendation == "sensitivity_required"

        # Equality uses the higher class when the caller moves the cut.
        promoted = diagnose_kernel_separability(K_orth_a, K_025;
                                                thresholds=(near_orthogonal=0.10, high=0.25))
        @test promoted.pairs[1].overlap_class == "high"
        @test promoted.pairs[1].recommendation == "collapse_or_single_covariance"
        @test promoted.thresholds == (near_orthogonal = 0.10, high = 0.25)

        still_mod = diagnose_kernel_separability(K_orth_a, K_025;
                                                 thresholds=Dict("near_orthogonal" => 0.25, "high" => 0.5))
        @test still_mod.pairs[1].overlap_class == "moderate"
        @test still_mod.thresholds.near_orthogonal == 0.25
        @test still_mod.thresholds.high == 0.5
    end

    @testset "three kernels, names, and calling forms" begin
        third = [1.0 0.2 0.0; 0.2 1.0 0.3; 0.0 0.3 1.0]
        by_args = diagnose_kernel_separability(K_orth_a, K_orth_b, third)
        by_vec = diagnose_kernel_separability([K_orth_a, K_orth_b, third])
        by_nt = diagnose_kernel_separability((phylo=K_orth_a, spatial=K_orth_b, env=third))
        @test by_args.similarity == by_vec.similarity == by_nt.similarity
        @test by_args.names == ["K1", "K2", "K3"]
        @test by_nt.names == by_nt.kernel_names == ["phylo", "spatial", "env"]
        @test length(by_args.pairs) == 3
        @test [(p.level_1, p.level_2) for p in by_args.pairs] ==
              [("K1", "K2"), ("K1", "K3"), ("K2", "K3")]
        @test by_args.similarity == transpose(by_args.similarity)
        @test all(diag(by_args.similarity) .== 1.0)
        @test by_args.pairs[1].similarity == 0.0
        @test by_args.pairs[1].level_1 == "K1"

        named = diagnose_kernel_separability(K_id, K_anti, K_diag;
                                             names=["phy", "", "sp"])
        @test named.names == ["phy", "K2", "sp"]
        @test named.pairs[1].level_1 == "phy"
        @test named.pairs[1].level_2 == "K2"
        @test named.pairs[2].level_2 == "sp"

        # A blank name uses that kernel's position, so it can collide.
        @test_throws "unique" diagnose_kernel_separability(K_id, K_anti; names=["K2", ""])
        @test_throws "unique" diagnose_kernel_separability(K_id, K_anti; names=["phy", "phy"])
        @test_throws "one entry per kernel" diagnose_kernel_separability(K_id, K_anti; names=["only"])
        @test_throws MethodError diagnose_kernel_separability((phylo=K_id, spatial=K_anti); names=["a", "b"])
    end

    @testset "level names align to the first kernel" begin
        K = [1.0 0.2 0.4 0.6;
             0.2 1.0 0.3 0.5;
             0.4 0.3 1.0 0.7;
             0.6 0.5 0.7 1.0]
        labs = ["a", "b", "c", "d"]
        perm = [3, 1, 4, 2]  # c, a, d, b
        Kp = K[perm, perm]
        bare = diagnose_kernel_separability(K, Kp; names=["reference", "permuted"])
        @test bare.pairs[1].similarity < 1.0

        aligned = diagnose_kernel_separability(K, Kp; names=["reference", "permuted"],
                                               levels=[labs, labs[perm]])
        @test aligned.pairs[1].similarity == 1.0
        @test aligned.pairs[1].overlap_class == "high"
        @test aligned.names == ["reference", "permuted"]

        via_fields = diagnose_kernel_separability(
            _labeled(K, labs),
            _labeled(Kp, labs[perm]);
            names=["reference", "permuted"])
        @test via_fields.pairs[1].similarity == 1.0

        via_dimnames = diagnose_kernel_separability(
            _DimnamedKernel(K, (labs, labs)),
            _DimnamedKernel(Kp, (labs[perm], labs[perm])))
        @test via_dimnames.pairs[1].similarity == 1.0

        shared = diagnose_kernel_separability(K, K; levels=labs)
        @test shared.pairs[1].similarity == 1.0

        @test_throws "same level set" diagnose_kernel_separability(
            K, K; names=["reference", "bad"], levels=[labs, ["a", "b", "c", "x"]])
        @test_throws "Row names and column names" diagnose_kernel_separability(
            _labeled(K, labs), _labeled(K, labs, nothing))
        @test_throws "Row names and column names" diagnose_kernel_separability(
            _labeled(K, labs), _labeled(K, labs, ["a", "b", "d", "c"]))
        @test_throws "duplicated level" diagnose_kernel_separability(
            K, K; levels=[["a", "b", "b", "d"], ["a", "b", "b", "d"]])
        @test_throws "empty or missing level" diagnose_kernel_separability(
            K, K; levels=[["a", "", "c", "d"], ["a", "", "c", "d"]])
        @test_throws "matching dimnames or all be unnamed" diagnose_kernel_separability(
            _labeled(K, labs), K)
        @test_throws "one entry per row" diagnose_kernel_separability(
            K, K; levels=[["a", "b"], ["a", "b"]])
    end

    @testset "ArgumentError validation" begin
        @test_throws "at least two" diagnose_kernel_separability(K_id)
        @test_throws "at least two" diagnose_kernel_separability(Matrix{Float64}[])
        @test_throws "at least two" diagnose_kernel_separability([K_id])
        @test_throws "at least two" diagnose_kernel_separability((phylo=K_id,))
        @test_throws "at least two" diagnose_kernel_separability((phylo=1,))
        @test_throws "square" diagnose_kernel_separability(ones(2, 3), ones(2, 3))
        @test_throws "square" diagnose_kernel_separability(ones(1, 4), ones(1, 4))
        @test_throws "square" diagnose_kernel_separability(K_id, Any[1.0 0.2; 0.2 1.0])
        @test_throws "square" diagnose_kernel_separability(K_id, ones(ComplexF64, 2, 2))
        @test_throws "same dimensions" diagnose_kernel_separability(K_id, K_orth_a)
        @test_throws "finite" diagnose_kernel_separability([1.0 NaN; NaN 1.0], K_id)
        @test_throws "finite" diagnose_kernel_separability([1.0 Inf; Inf 1.0], K_id)
        @test_throws "finite" diagnose_kernel_separability([1.0 -Inf; -Inf 1.0], K_id)

        missing_mat = Matrix{Union{Missing,Float64}}(undef, 2, 2)
        missing_mat .= K_id
        missing_mat[1, 2] = missing
        @test_throws "finite" diagnose_kernel_separability(missing_mat, K_id)

        present = Matrix{Union{Missing,Float64}}(undef, 2, 2)
        present .= K_id
        @test diagnose_kernel_separability(present, K_id).pairs[1].similarity == 1.0

        @test_throws "square" diagnose_kernel_separability((phylo=K_id, spatial=1))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(near_orthogonal=0.25,))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(high=0.7,))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(near_orthogonal=0.0, high=0.7))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(near_orthogonal=0.8, high=0.7))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(near_orthogonal=0.2, high=1.0))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(near_orthogonal=0.2, high=1.1))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(near_orthogonal=-0.1, high=0.7))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(near_orthogonal=NaN, high=0.7))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(near_orthogonal=Inf, high=0.7))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=(near_orthogonal=0.25, high=0.25))
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=[0.25, 0.70])
        @test_throws "thresholds" diagnose_kernel_separability(K_id, K_anti; thresholds=0.5)
        @test_throws "square" diagnose_kernel_separability(trues(2, 2), trues(2, 2))
    end

    @testset "fit method is unchanged for a non-kernel argument" begin
        r = diagnose_kernel_separability(_NotAKernelFit())
        @test r.separable === missing
        @test r.min_principal_angle === missing
        @test occursin("nothing to separate", r.message)
        r2 = diagnose_kernel_separability(_NotAKernelFit(); angle_tol=1e-2)
        @test r2.separable === missing
        @test_throws MethodError diagnose_kernel_separability(K_id, K_anti; angle_tol=1e-3)
    end

    # Three-by-three diagonal pair: both off-diagonals are exactly zero.
    @testset "larger diagonal kernels" begin
        D1 = diagm([1.0, 2.0, 3.0])
        D2 = diagm([4.0, 5.0, 6.0])
        @test diagnose_kernel_separability(D1, D2).pairs[1].similarity == 1.0
        @test size(K_other_diag) == (3, 3)
    end
end
