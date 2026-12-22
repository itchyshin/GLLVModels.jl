using GLLVModels, Test, LinearAlgebra, Random
using Test: detect_ambiguities

# Independent oracle: squared multiple correlation via a dense inverse.
# Used only for positive-definite blocks, where it matches R_BB \ r.
function _oracle_r2(R, block, j)
    Rbb = R[block, block]
    r = R[block, j]
    q = dot(r, Rbb \ r)
    return clamp(q, 0.0, 1.0)
end

function _argument_message(f)
    try
        f()
        error("expected ArgumentError, got a return value")
    catch err
        err isa ArgumentError || rethrow()
        return sprint(showerror, err)
    end
end

@testset "block multiple-R extract_cross_correlations" begin
    # Hand matrix. Block columns 1:2 have correlation 0.5.
    # Partner 3: r = [0.3, 0.4], r' inv(R_BB) r = 0.52/3.
    # Partner 4: r = [0.2, 0.1], r' inv(R_BB) r = 0.04.
    R = [
        1.0  0.5  0.3  0.2
        0.5  1.0  0.4  0.1
        0.3  0.4  1.0  0.0
        0.2  0.1  0.0  1.0
    ]

    @testset "one-column block reduces to abs(r)" begin
        out = extract_cross_correlations(R, [2])
        @test out.block_indices == [2]
        @test out.partner_indices == [1, 3, 4]
        @test out.pairs === out.table
        @test out.R_block ≈ [1.0]
        for (row, j) in zip(out.table, [1, 3, 4])
            q = R[2, j]^2
            @test row.partner == j
            @test row.r_squared ≈ q atol = 1e-12
            @test row.multiple_r ≈ abs(R[2, j]) atol = 1e-12
            @test row.multiple_r ≈ sqrt(_oracle_r2(R, [2], j)) atol = 1e-12
            @test 0 <= row.multiple_r <= 1
        end
    end

    @testset "two-column correlated block" begin
        out = extract_cross_correlations(R, 1:2)
        @test out.partner_indices == [3, 4]
        @test out.R_block ≈ R[1:2, 1:2]
        @test out.table[1].partner == 3
        @test out.table[1].r_squared ≈ 0.52 / 3 atol = 1e-12
        @test out.table[1].multiple_r ≈ sqrt(0.52 / 3) atol = 1e-12
        @test out.table[2].r_squared ≈ 0.04 atol = 1e-12
        @test out.table[2].multiple_r ≈ 0.2 atol = 1e-12
        for (row, j) in zip(out.table, [3, 4])
            q = _oracle_r2(R, [1, 2], j)
            @test row.r_squared ≈ q atol = 1e-12
            @test row.multiple_r ≈ sqrt(q) atol = 1e-12
        end
        # Column order inside the block does not change the span.
        swapped = extract_cross_correlations(R, [2, 1])
        @test swapped.table[1].multiple_r ≈ out.table[1].multiple_r atol = 1e-12
        @test swapped.table[2].multiple_r ≈ out.table[2].multiple_r atol = 1e-12
        # Caller order of partners is kept.
        ordered = extract_cross_correlations(R, [1, 2]; partner_idx = [4, 3])
        @test ordered.partner_indices == [4, 3]
        @test ordered.table[1].multiple_r ≈ 0.2 atol = 1e-12
        @test ordered.table[2].r_squared ≈ 0.52 / 3 atol = 1e-12
    end

    @testset "three-column correlated block" begin
        R3 = Matrix{Float64}(I, 4, 4)
        R3[1, 2] = R3[2, 1] = 0.2
        R3[1, 3] = R3[3, 1] = 0.3
        R3[2, 3] = R3[3, 2] = 0.4
        R3[1, 4] = R3[4, 1] = 0.25
        R3[2, 4] = R3[4, 2] = -0.15
        R3[3, 4] = R3[4, 3] = 0.05
        block = [1, 2, 3]
        @test isposdef(R3[block, block])
        out = extract_cross_correlations(R3, block)
        q = _oracle_r2(R3, block, 4)
        @test length(out.table) == 1
        @test out.table[1].partner == 4
        @test out.table[1].r_squared ≈ q atol = 1e-12
        @test out.table[1].multiple_r ≈ sqrt(q) atol = 1e-12
        @test out.R_block ≈ R3[block, block]
        # Diagonal three-column block: q = 0.1^2 + 0.2^2 + 0.3^2 = 0.14.
        Rd = Matrix{Float64}(I, 4, 4)
        Rd[1, 4] = Rd[4, 1] = 0.1
        Rd[2, 4] = Rd[4, 2] = 0.2
        Rd[3, 4] = Rd[4, 3] = 0.3
        diag_out = extract_cross_correlations(Rd, [1, 2, 3])
        @test diag_out.table[1].r_squared ≈ 0.14 atol = 1e-12
        @test diag_out.table[1].multiple_r ≈ sqrt(0.14) atol = 1e-12
    end

    @testset "orthogonal partner and perfectly spanned partner" begin
        s = 1 / sqrt(2)
        Rp = [
            1.0  0.0  s    0.0
            0.0  1.0  s    0.0
            s    s    1.0  0.0
            0.0  0.0  0.0  1.0
        ]
        out = extract_cross_correlations(Rp, [1, 2])
        @test out.table[1].partner == 3
        @test out.table[1].multiple_r ≈ 1.0 atol = 1e-12
        @test out.table[1].r_squared ≈ 1.0 atol = 1e-12
        @test out.table[2].partner == 4
        @test out.table[2].multiple_r ≈ 0.0 atol = 1e-12
        @test out.table[2].r_squared ≈ 0.0 atol = 1e-12
        labelled = extract_cross_correlations(Rp, [1, 2]; names = ["a", "b", "c", "d"])
        @test labelled.table[1].partner == "c"
        @test labelled.table[2].partner == "d"
    end

    @testset "singular PSD block uses the pseudoinverse" begin
        # R_BB = [1 1; 1 1] has eigenvalues 2 and 0. The unit eigenvector
        # for 2 is [1, 1]/√2, and r = [1, 0] has coordinate 1/√2, so
        # r' R_BB^+ r = (1/2) / 2 = 1/4. A ridge would blow up instead.
        Rs = [
            1.0  1.0  1.0
            1.0  1.0  0.0
            1.0  0.0  1.0
        ]
        out = extract_cross_correlations(Rs, [1, 2]; partner_idx = [3])
        @test out.table[1].r_squared ≈ 0.25 atol = 1e-12
        @test out.table[1].multiple_r ≈ 0.5 atol = 1e-12
        # Partner exactly in the column space: multiple_r = 1.
        Rone = ones(3, 3)
        spanned = extract_cross_correlations(Rone, [1, 2]; partner_idx = [3])
        @test spanned.table[1].multiple_r ≈ 1.0 atol = 1e-12
        @test spanned.table[1].r_squared ≈ 1.0 atol = 1e-12
    end

    @testset "a value above 1 is clamped to 1" begin
        # Unit diagonal but not positive semidefinite: r' inv(R_BB) r = 1.62.
        Rbig = [1.0 0.0 0.9; 0.0 1.0 0.9; 0.9 0.9 1.0]
        @test extract_cross_correlations(Rbig, [1, 2]).table[1].multiple_r == 1
    end

    @testset "covariance scaling is invariant" begin
        s = 1 / sqrt(2)
        Rp = [
            1.0  0.0  s    0.0
            0.0  1.0  s    0.0
            s    s    1.0  0.0
            0.0  0.0  0.0  1.0
        ]
        scales = [2.0, 0.5, 4.0, 0.25]
        Σ = Rp .* (scales * scales')
        from_cor = extract_cross_correlations(Rp, [1, 2])
        from_cov = extract_cross_correlations(Σ, [1, 2]; is_covariance = true)
        @test from_cov.partner_indices == from_cor.partner_indices
        @test from_cov.R_block ≈ from_cor.R_block atol = 1e-12
        for (a, b) in zip(from_cov.table, from_cor.table)
            @test a.multiple_r ≈ b.multiple_r atol = 1e-12
            @test a.r_squared ≈ b.r_squared atol = 1e-12
        end
        # A correlation passed with is_covariance = true is unchanged.
        again = extract_cross_correlations(Rp, [1, 2]; is_covariance = true)
        @test again.table[1].multiple_r ≈ 1.0 atol = 1e-12
        @test again.table[2].multiple_r ≈ 0.0 atol = 1e-12
    end

    @testset "ArgumentError validation" begin
        @test occursin("unit diagonal", _argument_message(() -> extract_cross_correlations([4.0 1.0; 1.0 9.0], [1])))
        @test occursin("unit diagonal", _argument_message(() -> extract_cross_correlations([1.0 0.5; 0.5 2.0], [1])))
        @test occursin("square", _argument_message(() -> extract_cross_correlations(ones(2, 3), [1])))
        Rnan = [1.0 NaN; NaN 1.0]
        @test occursin("finite", _argument_message(() -> extract_cross_correlations(Rnan, [1])))
        Rinf = [1.0 Inf; Inf 1.0]
        @test occursin("finite", _argument_message(() -> extract_cross_correlations(Rinf, [1])))
        Rasym = [1.0 0.2; 0.9 1.0]
        @test occursin("symmetric", _argument_message(() -> extract_cross_correlations(Rasym, [1])))
        @test occursin("non-empty", _argument_message(() -> extract_cross_correlations(R, Int[])))
        @test occursin("outside", _argument_message(() -> extract_cross_correlations(R, [0])))
        @test occursin("outside", _argument_message(() -> extract_cross_correlations(R, [5])))
        @test occursin("outside", _argument_message(() -> extract_cross_correlations(R, [-1])))
        @test occursin("duplicate", _argument_message(() -> extract_cross_correlations(R, [1, 1])))
        @test occursin("duplicate", _argument_message(() ->
            extract_cross_correlations(R, [1]; partner_idx = [3, 3])))
        @test occursin("overlap", _argument_message(() ->
            extract_cross_correlations(R, [1, 2]; partner_idx = [2, 4])))
        @test occursin("empty", _argument_message(() -> extract_cross_correlations(R, [1, 2, 3, 4])))
        @test occursin("non-empty", _argument_message(() ->
            extract_cross_correlations(R, [1]; partner_idx = Int[])))
        Rnpd = [
            1.0  1.5  0.0
            1.5  1.0  0.0
            0.0  0.0  1.0
        ]
        @test occursin("positive semidefinite", _argument_message(() ->
            extract_cross_correlations(Rnpd, [1, 2])))
        Σ0 = Matrix{Float64}(I, 3, 3)
        Σ0[2, 2] = 0
        @test occursin("positive diagonal", _argument_message(() ->
            extract_cross_correlations(Σ0, [1]; is_covariance = true)))
        Σneg = Matrix{Float64}(I, 3, 3)
        Σneg[1, 1] = -0.2
        @test occursin("positive diagonal", _argument_message(() ->
            extract_cross_correlations(Σneg, [2]; is_covariance = true)))
        @test occursin("length", _argument_message(() ->
            extract_cross_correlations(R, [1]; names = ["only-one"])))
    end

    @testset "no method ambiguities" begin
        @test isempty(detect_ambiguities(GLLVModels))
    end

    @testset "Gaussian GllvmFit block matches cov2cor(Sigma)" begin
        Random.seed!(1649)
        p, K, n = 4, 2, 80
        y = (0.7 .* randn(p, K)) * randn(K, n) .+ 0.5 .* randn(p, n)
        fit = fit_gaussian_gllvm(y; K = K)
        Σ = extract_Sigma(fit; level = :unit, part = :total).Sigma
        Rc = GLLVModels._cov2cor(Σ)
        @test all(isfinite, Rc)
        @test all(≈(1.0; atol = 1e-10), diag(Rc))

        # Positional submatrix is unchanged.
        sub = extract_cross_correlations(fit; traits_i = [1, 2], traits_j = [3, 4])
        @test sub isa Matrix{Float64}
        @test sub ≈ extract_correlations(fit)[[1, 2], [3, 4]] atol = 1e-12
        @test_throws ArgumentError extract_cross_correlations(fit; level = :unit_obs,
            traits_i = [1], traits_j = [2])
        @test_throws ArgumentError extract_cross_correlations(fit;
            traits_i = [1, 2], traits_j = [3], block_indices = [1])
        @test_throws ArgumentError extract_cross_correlations(fit)
        @test_throws ArgumentError extract_cross_correlations(fit; block_indices = [1, 2],
            level = :unit_obs)

        for block in ([1], [1, 2], [2, 4])
            via = extract_cross_correlations(fit; block_indices = block)
            direct = extract_cross_correlations(Rc, block)
            from_cov = extract_cross_correlations(Σ, block; is_covariance = true)
            @test via.block_indices == block
            @test via.partner_indices == direct.partner_indices
            @test via.R_block ≈ direct.R_block atol = 1e-10
            for (a, b, c) in zip(via.table, direct.table, from_cov.table)
                @test a.partner == b.partner
                @test b.partner == c.partner
                @test a.multiple_r ≈ b.multiple_r atol = 1e-10
                @test a.r_squared ≈ b.r_squared atol = 1e-10
                @test a.multiple_r ≈ c.multiple_r atol = 1e-10
            end
        end
        one = extract_cross_correlations(fit; block_indices = [1], partner_indices = [3, 2])
        @test one.partner_indices == [3, 2]
        @test one.table[1].multiple_r ≈ abs(Rc[1, 3]) atol = 1e-10
        @test one.table[2].multiple_r ≈ abs(Rc[1, 2]) atol = 1e-10
    end

    @testset "one-column block equals the slice when has_diag = true" begin
        Random.seed!(2064)
        p, n = 5, 150
        y = (0.7 .* randn(p, 1)) * randn(1, n) .+ 0.5 .* randn(p, n)
        fit = fit_gaussian_gllvm(y; K = 1, has_diag = true)
        out = extract_cross_correlations(fit; block_indices = [1])
        slice = extract_cross_correlations(fit; traits_i = [1], traits_j = 2:p)
        @test [row.multiple_r for row in out.table] ≈ vec(abs.(slice)) atol = 1e-10
    end

    @testset "TwoLevelFit block reads the requested tier" begin
        Random.seed!(2065)
        p, nu, m = 4, 40, 4
        unit = repeat(1:nu, inner = m)
        ΛB, ΛW = 0.7 .* randn(p, 1), 0.5 .* randn(p, 1)
        B = ΛB * randn(1, nu) .+ 0.4 .* randn(p, nu)
        y = B[:, unit] .+ ΛW * randn(1, nu * m) .+ 0.4 .* randn(p, nu * m)
        fit = fit_twolevel_gaussian(y, unit; K_B = 1, K_W = 1)
        for (level, Σ) in ((:unit, fit.Σ_B), (:unit_obs, fit.Σ_W))
            out = extract_cross_correlations(fit; level = level, block_indices = [1, 2],
                                             partner_indices = [4, 3])
            @test out.partner_indices == [4, 3]
            for (row, j) in zip(out.table, [4, 3])
                q = dot(Σ[[1, 2], j], Σ[[1, 2], [1, 2]] \ Σ[[1, 2], j]) / Σ[j, j]
                @test row.multiple_r ≈ sqrt(q) atol = 1e-10
            end
        end
        @test extract_cross_correlations(fit; level = :unit_obs, traits_i = [1], traits_j = [2, 3]) ≈
              correlation_W(fit)[[1], [2, 3]] atol = 1e-12
        @test_throws ArgumentError extract_cross_correlations(fit; level = :site, block_indices = [1])
        @test_throws ArgumentError extract_cross_correlations(fit; traits_i = [1], block_indices = [1])
        @test_throws ArgumentError extract_cross_correlations(fit)
    end
end
