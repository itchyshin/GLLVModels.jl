module TestW17ACrossLineageGammaCorrGuards

using Test
using Random
using LinearAlgebra
using GLLVModels

# No optimization, external data, or modifications to the global random stream.
function fake_phylo_fit(L)
    p = L === nothing ? 5 : size(L, 1)
    k = L === nothing ? 0 : size(L, 2)
    model = GllvmModel(p, 1, 0, false, k, false)
    pars = (σ_eps = 1.0, Λ = zeros(p, 1), β = nothing, Λ_W = nothing,
            σ²_B = nothing, σ²_W = nothing, Λ_phy = L, σ_phy = nothing,
            θ_packed = Float64[])
    return GllvmFit(model, pars, -1.0, 1, true, nothing, 0.0)
end

@testset "W17A cross-lineage Gamma and correlation guards" begin
    rng = Random.Xoshiro(0x17a)

    @testset "Phylogenetic Gamma: ordered blocks and orthogonal invariance" begin
        L = randn(rng, 5, 2)
        saved = copy(L)
        fit = fake_phylo_fit(L)
        ri = Int32[3, 1, 2]
        ci = UInt8[5, 4]
        Γ = GLLVModels.extract_Gamma(fit; row_traits=ri, col_traits=ci)
        @test Γ isa Matrix{Float64}
        @test size(Γ) == (3, 2)
        @test Γ ≈ (L * L')[ri, ci]
        @test L == saved
        @test ri == Int32[3, 1, 2]
        @test ci == UInt8[5, 4]

        Q = [0.0 -1.0; 1.0 0.0]
        rotated = GLLVModels.extract_Gamma(fake_phylo_fit(L * Q);
                                            row_traits=ri, col_traits=ci)
        @test rotated ≈ Γ atol=1e-12
        reverse_block = GLLVModels.extract_Gamma(fit; row_traits=ci, col_traits=ri)
        @test reverse_block ≈ Γ'
        @test GLLVModels.extract_Gamma(fit; row_traits=1:3, col_traits=4:5) ≈
              (L * L')[1:3, 4:5]
        one = GLLVModels.extract_Gamma(fit; row_traits=[2], col_traits=[2])
        @test size(one) == (1, 1)
        @test one[1, 1] ≈ sum(abs2, L[2, :])
        @test GLLVModels.extract_Gamma(fake_phylo_fit(zeros(5, 2));
                                       row_traits=[1], col_traits=[5]) == zeros(1, 1)

        # This positional overload historically follows ordinary matrix slicing.
        @test size(GLLVModels.extract_Gamma(fit;
            row_traits=Int[], col_traits=[5, 4])) == (0, 2)
        @test size(GLLVModels.extract_Gamma(fit;
            row_traits=[1, 2], col_traits=Int[])) == (2, 0)
        @test size(GLLVModels.extract_Gamma(fit;
            row_traits=Int[], col_traits=Int[])) == (0, 0)
        repeated_rows = [3, 1, 3]
        repeated_cols = [5, 5, 4]
        @test GLLVModels.extract_Gamma(fit;
            row_traits=repeated_rows, col_traits=repeated_cols) ≈
            (L * L')[repeated_rows, repeated_cols]
        @test GLLVModels.extract_Gamma(fit;
            row_traits=view(ri, 1:2), col_traits=view(ci, 1:2)) ≈
            (L * L')[ri[1:2], ci[1:2]]
        wide = Matrix{Union{Missing,Float64}}(L)
        @test GLLVModels.extract_Gamma(fake_phylo_fit(wide);
            row_traits=ri, col_traits=ci) ≈ Γ
        wide[1, 1] = missing
        @test_throws ArgumentError GLLVModels.extract_Gamma(fake_phylo_fit(wide);
            row_traits=ri, col_traits=ci)
    end

    @testset "Phylogenetic Gamma: invalid selectors and loadings" begin
        L = randn(rng, 5, 2)
        fit = fake_phylo_fit(L)
        for bad in ([0], [-1], [6], Bool[true],
                    BitVector([true, false, false, false, false]),
                    Integer[1, true], UInt64[typemax(UInt64)])
            @test_throws ArgumentError GLLVModels.extract_Gamma(fit;
                row_traits=bad, col_traits=[5])
            @test_throws ArgumentError GLLVModels.extract_Gamma(fit;
                row_traits=[1], col_traits=bad)
        end
        @test_throws ArgumentError GLLVModels.extract_Gamma(fake_phylo_fit(nothing);
            row_traits=[1], col_traits=[5])
        @test_throws ArgumentError GLLVModels.extract_Gamma(fake_phylo_fit(zeros(5, 0));
            row_traits=[1], col_traits=[5])
        for v in (NaN, Inf, -Inf)
            bad = copy(L)
            bad[3, 1] = v
            @test_throws ArgumentError GLLVModels.extract_Gamma(fake_phylo_fit(bad);
                row_traits=[1], col_traits=[5])
        end
        huge = ones(5, 1)
        huge[1, 1] = floatmax(Float64)
        huge[5, 1] = 2.0
        @test_throws ArgumentError GLLVModels.extract_Gamma(fake_phylo_fit(huge);
            row_traits=[1], col_traits=[5])
        # Overflow in an unrequested diagonal is not a reason to form the full Gram matrix.
        @test GLLVModels.extract_Gamma(fake_phylo_fit(huge);
            row_traits=[2], col_traits=[5]) == fill(2.0, 1, 1)
    end

    @testset "Nominal block: formula, partner order and covariance scaling" begin
        R = [1.0 0.3 0.4 -0.2;
             0.3 1.0 0.1 0.5;
             0.4 0.1 1.0 0.1;
             -0.2 0.5 0.1 1.0]
        saved = copy(R)
        block = Int32[2, 1]
        partners = UInt8[4, 3]
        labels = (:a, :b, :c, :d)
        out = GLLVModels.extract_cross_correlations(R, block;
            partner_idx=partners, names=labels)
        @test out.pairs === out.table
        @test out.block_indices == [2, 1]
        @test out.partner_indices == [4, 3]
        @test out.block_indices isa Vector{Int}
        @test out.partner_indices isa Vector{Int}
        @test out.R_block ≈ R[block, block]
        @test [x.partner for x in out.pairs] == [:d, :c]
        for (row, j) in zip(out.pairs, partners)
            r = R[block, j]
            q = dot(r, R[block, block] \ r)
            @test row.r_squared ≈ q atol=1e-12
            @test row.multiple_r ≈ sqrt(q) atol=1e-12
            @test 0.0 <= row.multiple_r <= 1.0
            @test row.multiple_r^2 ≈ row.r_squared atol=1e-14
        end
        @test R == saved
        D = Diagonal([0.25, 3.0, 2.0, 10.0])
        S = D * R * D
        scaled = GLLVModels.extract_cross_correlations(S, block;
            partner_idx=partners, names=collect(labels), is_covariance=true)
        @test scaled.R_block ≈ out.R_block
        @test [x.multiple_r for x in scaled.pairs] ≈ [x.multiple_r for x in out.pairs]
        @test [x.r_squared for x in scaled.pairs] ≈ [x.r_squared for x in out.pairs]
        default = GLLVModels.extract_cross_correlations(R, 2:2)
        @test default.partner_indices == [1, 3, 4]
        @test [x.partner for x in default.table] == [1, 3, 4]
        @test [x.multiple_r for x in default.pairs] ≈ abs.(R[2, [1, 3, 4]])
        @test [x.r_squared for x in default.pairs] ≈ R[2, [1, 3, 4]].^2
    end

    @testset "Nominal block: singular, near-singular and zero association" begin
        R = [1.0 1.0 0.4 -0.6;
             1.0 1.0 0.4 -0.6;
             0.4 0.4 1.0 0.0;
             -0.6 -0.6 0.0 1.0]
        out = GLLVModels.extract_cross_correlations(R, [1, 2])
        @test [x.multiple_r for x in out.pairs] ≈ [0.4, 0.6] atol=1e-12
        @test [x.r_squared for x in out.pairs] ≈ [0.16, 0.36] atol=1e-12
        for j in (3, 4)
            r = R[1:2, j]
            expected = dot(r, pinv(R[1:2, 1:2]) * r)
            @test GLLVModels._multiple_r_squared(R[1:2, 1:2], r) ≈ expected atol=1e-12
        end
        nearly = [1.0 1.0 + 1e-12; 1.0 + 1e-12 1.0]
        @test GLLVModels._multiple_r_squared(nearly, [0.5, 0.5]) ≈ 0.25 atol=1e-10
        @test_throws ArgumentError GLLVModels._multiple_r_squared(
            [1.0 1.1; 1.1 1.0], [0.2, 0.2])
        @test GLLVModels._multiple_r_squared(ones(1, 1), [1.0 + 1e-12]) == 1.0
        @test GLLVModels._multiple_r_squared(ones(1, 1), [0.0]) == 0.0
        I4 = Matrix{Float64}(I, 4, 4)
        independent = GLLVModels.extract_cross_correlations(I4, [1, 3])
        @test all(x -> x.multiple_r == 0.0 && x.r_squared == 0.0, independent.pairs)
    end

    @testset "Nominal block: selector and label validation" begin
        R = Matrix{Float64}(I, 4, 4)
        for bad in (Int[], [0], [-2], [5], [2, 2], Bool[true], Bool[false],
                    BitVector([false, true, false, false]), Integer[true, 2],
                    UInt64[typemax(UInt64)])
            @test_throws ArgumentError GLLVModels.extract_cross_correlations(R, bad)
            @test_throws ArgumentError GLLVModels.extract_cross_correlations(R, [3];
                partner_idx=bad)
        end
        for bad in (2, :x, "2", [2.0], (2, 3), reshape([2, 3], 1, 2))
            @test_throws ArgumentError GLLVModels.extract_cross_correlations(R, [1];
                partner_idx=bad)
        end
        @test_throws ArgumentError GLLVModels.extract_cross_correlations(R, 1:4)
        @test_throws ArgumentError GLLVModels.extract_cross_correlations(R, [1, 2];
            partner_idx=[3, 2])
        for bad in ("abcd", [:a, :b], [:a, :b, :c, :d, :e], :a)
            @test_throws ArgumentError GLLVModels.extract_cross_correlations(R, [1]; names=bad)
        end
        @test GLLVModels._cross_column_indices(UInt8[4, 2], 4, "block_idx") == [4, 2]
        @test_throws ArgumentError GLLVModels._cross_column_indices(Bool[true], 4, "block_idx")
    end

    @testset "Nominal block: matrix and arithmetic diagnostics" begin
        @test_throws ArgumentError GLLVModels.extract_cross_correlations(zeros(0, 0), [1])
        @test_throws ArgumentError GLLVModels.extract_cross_correlations(ones(2, 3), [1])
        @test_throws ArgumentError GLLVModels.extract_cross_correlations(
            [1.0 0.1; 0.5 1.0], [1])
        @test_throws ArgumentError GLLVModels.extract_cross_correlations(
            [2.0 0.1; 0.1 1.0], [1])
        for v in (0.0, -1.0)
            @test_throws ArgumentError GLLVModels.extract_cross_correlations(
                [1.0 0.0; 0.0 v], [1]; is_covariance=true)
        end
        for v in (NaN, Inf, -Inf)
            for covariance in (false, true)
                @test_throws ArgumentError GLLVModels.extract_cross_correlations(
                    [1.0 v; v 1.0], [1]; is_covariance=covariance)
                @test_throws ArgumentError GLLVModels.extract_cross_correlations(
                    [v 0.0; 0.0 1.0], [1]; is_covariance=covariance)
            end
            @test_throws ArgumentError GLLVModels._multiple_r_squared(
                [1.0 v; v 1.0], [0.0, 0.0])
            @test_throws ArgumentError GLLVModels._multiple_r_squared(ones(1, 1), [v])
        end
        @test_throws ArgumentError GLLVModels._multiple_r_squared(zeros(0, 0), Float64[])
        @test_throws ArgumentError GLLVModels._multiple_r_squared(ones(2, 3), ones(2))
        @test_throws ArgumentError GLLVModels._multiple_r_squared(ones(1, 1), ones(2))
        @test_throws ArgumentError GLLVModels._multiple_r_squared(ones(1, 1), [1e200])
        badblock = [1.0 0.9 0.9 0.0;
                    0.9 1.0 -0.9 0.0;
                    0.9 -0.9 1.0 0.0;
                    0.0 0.0 0.0 1.0]
        @test_throws ArgumentError GLLVModels.extract_cross_correlations(badblock, 1:3)
    end

    @testset "Cross-lineage trait resolution and normalized uniqueness" begin
        names = ["host", "defence", "partner", "attack"]
        idx, labels = GLLVModels._cross_lineage_traits(
            Any[:attack, "host"], "row_traits", 4, names)
        @test idx == [4, 1]
        @test idx isa Vector{Int}
        @test labels == ["attack", "host"]
        @test labels isa Vector{String}
        @test GLLVModels._cross_lineage_traits([:partner, :host], "col_traits", 4,
            (:host, :defence, :partner, :attack)) == ([3, 1], ["partner", "host"])
        @test GLLVModels._cross_lineage_traits(Int32[4, 2], "row_traits", 4,
            nothing) == ([4, 2], [4, 2])
        @test GLLVModels._cross_lineage_traits(2:4, "row_traits", 4,
            names) == ([2, 3, 4], [2, 3, 4])
        @test GLLVModels._cross_lineage_traits(Any[UInt8(2), Int32(1)],
            "row_traits", 4, nothing) == ([2, 1], [2, 1])
        for bad in (nothing, 1, "host", Int[], String[], [0], [-1], [5], [2, 2],
                    Bool[true], Integer[true, 2], Any[1, :host], [1.0], [missing],
                    [:host, :host], Any[:host, "host"], [""], [:unknown])
            @test_throws ArgumentError GLLVModels._cross_lineage_traits(
                bad, "row_traits", 4, names)
        end
        for badnames in (nothing, "abcd", [:host, :other],
                         ["host", "host", "b", "c"],
                         Any[:host, "host", :b, :c],
                         reshape(names, 2, 2))
            @test_throws ArgumentError GLLVModels._cross_lineage_traits(
                [:host], "col_traits", 4, badnames)
        end
        # Names are compared after `string`, whatever their type or container, and
        # only a selected name has to be unambiguous.
        for (selector, given) in (
                (["1"], [1, 2, 3, 4]),
                (["a"], ['a', 'b', 'c', 'd']),
                ([:host], (n for n in names)),
                ([:host], ["host", "b", "b", "c"]),
                ([:host], ["host", "a", "", "c"]),
                ([:host], Any[:host, :a, missing, :c]),
                ([:host], Any[:host, :a, 2, :c]))
            @test GLLVModels._cross_lineage_traits(
                selector, "row_traits", 4, given) == ([1], [string(only(selector))])
        end
        # Keep useful context in failed name lookups.
        err = try
            GLLVModels._cross_lineage_traits([:absent], "row_traits", 4, names)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        if err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin("row_traits", msg)
            @test occursin("absent", msg)
            @test occursin("host", msg)
        end
    end

    @testset "Cross-lineage level, scale and kernel-value contracts" begin
        @test GLLVModels._cross_lineage_scale(:shape) === nothing
        @test GLLVModels._cross_lineage_scale("shape") === nothing
        for bad in (:effect, "effect", :unknown, "", nothing, true, 1)
            @test_throws ArgumentError GLLVModels._cross_lineage_scale(bad)
        end
        @test GLLVModels._cross_levels(1:3, "row_levels", 3) === nothing
        @test GLLVModels._cross_levels(UInt8[3, 1], "col_levels", 3) === nothing
        for bad in (nothing, 1, Int[], [0], [-2], [4], [1.0], Bool[true],
                    Integer[1, true], Any[1, missing])
            @test_throws ArgumentError GLLVModels._cross_levels(bad, "row_levels", 3)
        end
        @test GLLVModels._cross_kernel_value(-0.75, 1, 2) === -0.75
        @test GLLVModels._cross_kernel_value(0, 2, 3) === 0.0
        @test GLLVModels._cross_kernel_value(1 // 4, 2, 3) === 0.25
        for bad in (NaN, Inf, -Inf, missing, nothing, "1", 1.0 + 2.0im)
            @test_throws ArgumentError GLLVModels._cross_kernel_value(bad, 2, 3)
        end
    end

    @testset "Relative inverse square root: rank and numerical guards" begin
        tol = sqrt(eps(Float64))
        A = [4.0 0.0; 0.0 9.0]
        original = copy(A)
        W = GLLVModels._matrix_inv_sqrt_rel(A, tol, "row_traits")
        @test W ≈ Diagonal([0.5, 1 / 3]) atol=1e-13
        @test W * A * W ≈ Matrix{Float64}(I, 2, 2) atol=1e-12
        @test A == original
        B = [1.0 1.0; 1.0 1.0]
        WB = GLLVModels._matrix_inv_sqrt_rel(B, tol, "col_traits")
        @test WB ≈ WB' atol=1e-14
        @test WB * B * WB ≈ fill(0.5, 2, 2) atol=1e-12
        @test WB * WB ≈ pinv(B) atol=1e-12
        # Small negative and positive modes inside the relative cutoff are dropped.
        for tiny in (-1e-12, 0.0, 1e-12)
            X = [4.0 0.0; 0.0 tiny]
            @test GLLVModels._matrix_inv_sqrt_rel(X, tol, "row_traits") ≈
                  Diagonal([0.5, 0.0]) atol=1e-12
        end
        @test_throws ArgumentError GLLVModels._matrix_inv_sqrt_rel(
            [1.0 0.0; 0.0 -0.1], tol, "row_traits")
        @test_throws ArgumentError GLLVModels._matrix_inv_sqrt_rel(zeros(2, 2), tol, "col_traits")
        @test_throws ArgumentError GLLVModels._matrix_inv_sqrt_rel(
            fill(1e-15, 1, 1), tol, "row_traits")
        for invalid in (0.0, -1.0, NaN, Inf, -Inf, true, false)
            @test_throws ArgumentError GLLVModels._matrix_inv_sqrt_rel(A, invalid, "row_traits")
        end
        for invalid in (zeros(0, 0), ones(2, 3), fill(NaN, 1, 1),
                        fill(Inf, 1, 1), fill(-Inf, 1, 1),
                        fill(missing, 1, 1), fill(1.0 + 2.0im, 1, 1))
            @test_throws ArgumentError GLLVModels._matrix_inv_sqrt_rel(
                invalid, tol, "col_traits")
        end
        # Adding the two triangles before halving would overflow this input.
        huge = floatmax(Float64)
        Wbig = GLLVModels._matrix_inv_sqrt_rel(fill(huge, 1, 1), tol, "row_traits")
        @test isfinite(Wbig[1, 1])
        @test Wbig[1, 1] > 0
        @test Wbig[1, 1] ≈ inv(sqrt(huge)) rtol=1e-12 atol=0.0
    end

    @testset "Coevolution axis table layout" begin
        M = [0.0 1.0; 1.0 0.0; 0.0 0.0]
        axes = GLLVModels._coevolution_axes(M, ["a", "b", "c"],
            ["module_1", "module_2"], "cross", "row")
        @test propertynames(axes) == (:component, :side, :module, :trait, :loading)
        @test axes.component == fill("cross", 6)
        @test axes.side == fill("row", 6)
        @test getproperty(axes, :module) == repeat(["module_1", "module_2"]; inner=3)
        @test axes.trait == ["a", "b", "c", "a", "b", "c"]
        @test axes.loading == vec(M)
        first_axis = GLLVModels._coevolution_axes(M, [3, 1, 2],
            ["module_1"], "cross", "column")
        @test first_axis.trait == [3, 1, 2]
        @test first_axis.loading == M[:, 1]
        @test first_axis.side == fill("column", 3)
    end
end

end # module TestW17ACrossLineageGammaCorrGuards
