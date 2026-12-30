# extract_Sigma_table(; measure, entries): R-compat options from gllvmTMB::extract_Sigma_table()
# while preserving the default call shape, ordering, and part = :unique refusal (refs #1649).
using GLLVModels, Test, Random, LinearAlgebra

@testset "extract_Sigma_table R-compat measure/entries options (#1649)" begin
    RowT = NamedTuple{(:trait_i, :trait_j, :value), Tuple{Int, Int, Float64}}

    rng = MersenneTwister(164901)
    p, K, n = 4, 2, 160
    Λ_true = 0.6 .* randn(rng, p, K)
    Y = Λ_true * randn(rng, K, n) .+ 0.4 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(Y; K = K, has_diag = true)

    # This fit has has_diag = true and K_W = 0, where the table reads the fitted split of the
    # two tiers and `extract_Sigma` returns the identified total (#1307).
    split_unit = GLLVModels._extract_sigma_split(fit; level = :unit, part = :total)
    Σ_unit = split_unit.Sigma
    R_unit = split_unit.R
    Σ_shared = extract_Sigma(fit; level = :unit, part = :shared).Sigma
    s_unit = GLLVModels._extract_sigma_split(fit; level = :unit, part = :unique).s
    s_obs = extract_Sigma(fit; level = :unit_obs, part = :unique).s
    R_site = extract_Sigma(fit; level = :site, part = :total).R

    @testset "default call unchanged" begin
        tbl = extract_Sigma_table(fit)
        @test tbl isa Vector{RowT}
        @test length(tbl) == div(p * (p + 1), 2)
        expected_pairs = [(i, j) for i in 1:p for j in i:p]
        @test [(r.trait_i, r.trait_j) for r in tbl] == expected_pairs
        for r in tbl
            @test r.value ≈ Σ_unit[r.trait_i, r.trait_j] atol = 1e-12
        end

        # Explicit default options match the omitted-options call exactly.
        @test extract_Sigma_table(fit; measure = :covariance, entries = :unique) == tbl
        @test extract_Sigma_table(fit; entries = :unique) == tbl
        @test extract_Sigma_table(fit; measure = :covariance) == tbl

        # Default part = :shared matches extract_Sigma(...; part = :shared).Sigma.
        tbl_sh = extract_Sigma_table(fit; level = :unit, part = :shared)
        @test tbl_sh isa Vector{RowT}
        @test [(r.trait_i, r.trait_j) for r in tbl_sh] == expected_pairs
        for r in tbl_sh
            @test r.value ≈ Σ_shared[r.trait_i, r.trait_j] atol = 1e-12
        end

        # Existing refusal of part = :unique when neither measure nor entries is supplied.
        @test_throws ArgumentError extract_Sigma_table(fit; part = :unique)
        @test_throws ArgumentError extract_Sigma_table(fit; part = "unique")
    end

    @testset "the unit tier is the fitted split, not the identified total" begin
        pars = fit.pars
        @test fit.model.K_W == 0
        @test Σ_unit ≈ pars.Λ * pars.Λ' + Diagonal(pars.σ²_B) rtol = 1e-12
        @test s_unit == pars.σ²_B
        Σ_tot = extract_Sigma(fit; level = :unit).Sigma
        @test diag(Σ_tot) .- diag(Σ_unit) ≈ pars.σ²_W .+ pars.σ_eps^2 rtol = 1e-8
        site = extract_Sigma_table(fit; level = :site, entries = :diag)
        @test [r.value for r in site] ≈ diag(Σ_tot) rtol = 1e-12
    end

    @testset "entries subsets: the same cells as gllvmTMB, listed row by row" begin
        cases = (
            (:unique,  [(i, j) for i in 1:p for j in 1:p if i <= j]),
            (:upper,   [(i, j) for i in 1:p for j in 1:p if i < j]),
            (:lower,   [(i, j) for i in 1:p for j in 1:p if i > j]),
            (:all,     [(i, j) for i in 1:p for j in 1:p]),
            (:offdiag, [(i, j) for i in 1:p for j in 1:p if i != j]),
            (:diag,    [(i, i) for i in 1:p]),
        )
        for (ent, expected_pairs) in cases
            tbl = extract_Sigma_table(fit; level = :unit, entries = ent)
            @test tbl isa Vector{RowT}
            @test length(tbl) == length(expected_pairs)
            @test [(r.trait_i, r.trait_j) for r in tbl] == expected_pairs
            for r in tbl
                @test r.value ≈ Σ_unit[r.trait_i, r.trait_j] atol = 1e-12
            end
        end

        # entries with part = :shared.
        tbl_sh_up = extract_Sigma_table(fit; level = :unit, part = :shared, entries = :upper)
        @test length(tbl_sh_up) == div(p * (p - 1), 2)
        for r in tbl_sh_up
            @test r.trait_i < r.trait_j
            @test r.value ≈ Σ_shared[r.trait_i, r.trait_j] atol = 1e-12
        end
    end

    @testset "measure = :correlation against extract_Sigma(...).R" begin
        # Default entries with measure = :correlation is :unique (i <= j).
        tbl_cor = extract_Sigma_table(fit; level = :unit, measure = :correlation)
        @test tbl_cor isa Vector{RowT}
        @test length(tbl_cor) == div(p * (p + 1), 2)
        @test [(r.trait_i, r.trait_j) for r in tbl_cor] ==
              [(i, j) for i in 1:p for j in i:p]
        for r in tbl_cor
            @test r.value ≈ R_unit[r.trait_i, r.trait_j] atol = 1e-12
            r.trait_i == r.trait_j && @test r.value ≈ 1.0 atol = 1e-12
        end

        # Correlation with all / upper / lower / offdiag / diag.
        tbl_all = extract_Sigma_table(fit; level = :unit, measure = :correlation, entries = :all)
        @test length(tbl_all) == p^2
        for r in tbl_all
            @test r.value ≈ R_unit[r.trait_i, r.trait_j] atol = 1e-12
        end

        tbl_off = extract_Sigma_table(fit; level = :unit, measure = :correlation, entries = :offdiag)
        @test length(tbl_off) == p * (p - 1)
        @test all(r -> r.trait_i != r.trait_j, tbl_off)
        for r in tbl_off
            @test r.value ≈ R_unit[r.trait_i, r.trait_j] atol = 1e-12
        end

        # level = :site correlation on GllvmFit.
        tbl_site = extract_Sigma_table(fit; level = :site, measure = :correlation, entries = :upper)
        @test length(tbl_site) == div(p * (p - 1), 2)
        for r in tbl_site
            @test r.trait_i < r.trait_j
            @test r.value ≈ R_site[r.trait_i, r.trait_j] atol = 1e-12
        end

        # Refusals: correlation requires part = :total.
        @test_throws ArgumentError extract_Sigma_table(fit; part = :shared, measure = :correlation)
        @test_throws ArgumentError extract_Sigma_table(fit; part = :unique, measure = :correlation)
        @test_throws ArgumentError extract_Sigma_table(fit; part = "shared", measure = "correlation")
        @test_throws ArgumentError extract_Sigma_table(fit; part = "unique", measure = "correlation")
        @test_throws ArgumentError extract_Sigma_table(
            fit; part = :shared, measure = :correlation, entries = :upper)
    end

    @testset "part = :unique when measure or entries is supplied" begin
        for kw in (
            (; entries = :diag),
            (; entries = :unique),
            (; entries = :all),
            (; entries = :upper),
            (; measure = :covariance),
            (; measure = :covariance, entries = :offdiag),
        )
            tbl_u = extract_Sigma_table(fit; level = :unit, part = :unique, kw...)
            @test tbl_u isa Vector{RowT}
            @test length(tbl_u) == p
            @test [(r.trait_i, r.trait_j) for r in tbl_u] == [(i, i) for i in 1:p]
            @test [r.value for r in tbl_u] ≈ s_unit atol = 1e-12
        end

        tbl_w = extract_Sigma_table(fit; level = :unit_obs, part = :unique, entries = :diag)
        @test tbl_w isa Vector{RowT}
        @test length(tbl_w) == p
        @test [(r.trait_i, r.trait_j) for r in tbl_w] == [(i, i) for i in 1:p]
        @test [r.value for r in tbl_w] ≈ s_obs atol = 1e-12

        # level = :site still refuses part = :unique.
        @test_throws ArgumentError extract_Sigma_table(
            fit; level = :site, part = :unique, entries = :diag)
    end

    @testset "string inputs match Symbol inputs" begin
        @test extract_Sigma_table(fit; level = "unit", part = "total") ==
              extract_Sigma_table(fit; level = :unit, part = :total)
        @test extract_Sigma_table(fit; level = "B", part = "shared") ==
              extract_Sigma_table(fit; level = :B, part = :shared)
        @test extract_Sigma_table(fit; level = "W", part = "total",
                                  measure = "correlation", entries = "all") ==
              extract_Sigma_table(fit; level = :W, part = :total,
                                  measure = :correlation, entries = :all)
        @test extract_Sigma_table(fit; level = "unit", part = "unique",
                                  measure = "covariance", entries = "diag") ==
              extract_Sigma_table(fit; level = :unit, part = :unique,
                                  measure = :covariance, entries = :diag)
        for ent in ("unique", "upper", "lower", "all", "offdiag", "diag")
            @test extract_Sigma_table(fit; level = "unit", entries = ent) ==
                  extract_Sigma_table(fit; level = :unit, entries = Symbol(ent))
        end
        # SubString inputs also accepted via AbstractString.
        sub_cor = SubString("correlation", 1, 11)
        sub_low = SubString("lower", 1, 5)
        @test extract_Sigma_table(fit; level = SubString("unit", 1, 4),
                                  part = SubString("total", 1, 5),
                                  measure = sub_cor, entries = sub_low) ==
              extract_Sigma_table(fit; level = :unit, part = :total,
                                  measure = :correlation, entries = :lower)
    end

    @testset "invalid arguments throw ArgumentError" begin
        @test_throws ArgumentError extract_Sigma_table(fit; measure = :cor)
        @test_throws ArgumentError extract_Sigma_table(fit; measure = "cov")
        @test_throws ArgumentError extract_Sigma_table(fit; measure = 1)
        @test_throws ArgumentError extract_Sigma_table(fit; entries = :triangle)
        @test_throws ArgumentError extract_Sigma_table(fit; entries = "upper_tri")
        @test_throws ArgumentError extract_Sigma_table(fit; entries = 1)
        # Invalid entries still rejected even with part = :unique.
        @test_throws ArgumentError extract_Sigma_table(fit; part = :unique, entries = :bogus)
        @test_throws ArgumentError extract_Sigma_table(fit; level = :bogus, entries = :all)
        @test_throws ArgumentError extract_Sigma_table(fit; level = "bogus")
        @test_throws ArgumentError extract_Sigma_table(fit; level = 1)
        @test_throws ArgumentError extract_Sigma_table(fit; part = :bogus, entries = :all)
        @test_throws ArgumentError extract_Sigma_table(fit; part = "bogus")
        @test_throws ArgumentError extract_Sigma_table(fit; part = 1)
    end

    @testset "TwoLevelFit levels and options" begin
        p2 = 3
        ΛB = reshape([0.8, 0.5, -0.4], p2, 1)
        σB = [0.25, 0.15, 0.30]
        ΛW = reshape([0.3, -0.6, 0.4], p2, 1)
        σW = [0.10, 0.20, 0.05]
        ΣB = Matrix(ΛB * ΛB' + Diagonal(σB))
        ΣW = Matrix(ΛW * ΛW' + Diagonal(σW))
        tl = TwoLevelFit(ΛB, σB, ΛW, σW, ΣB, ΣW, 25, -10.0, true, 5)

        RB = extract_Sigma(tl; level = :unit, part = :total).R
        RW = extract_Sigma(tl; level = :unit_obs, part = :total).R

        # Default calls on both tiers and legacy aliases.
        tbl_B = extract_Sigma_table(tl; level = :unit)
        @test tbl_B isa Vector{RowT}
        @test length(tbl_B) == div(p2 * (p2 + 1), 2)
        @test extract_Sigma_table(tl; level = :B) == tbl_B
        @test extract_Sigma_table(tl; level = "unit") == tbl_B
        for r in tbl_B
            @test r.value ≈ ΣB[r.trait_i, r.trait_j] atol = 1e-12
        end

        tbl_W = extract_Sigma_table(tl; level = :unit_obs)
        @test extract_Sigma_table(tl; level = :W) == tbl_W
        @test extract_Sigma_table(tl; level = "unit_obs") == tbl_W
        for r in tbl_W
            @test r.value ≈ ΣW[r.trait_i, r.trait_j] atol = 1e-12
        end

        # Correlation tables on both tiers.
        cor_B = extract_Sigma_table(tl; level = :unit, measure = :correlation, entries = :upper)
        @test length(cor_B) == div(p2 * (p2 - 1), 2)
        for r in cor_B
            @test r.trait_i < r.trait_j
            @test r.value ≈ RB[r.trait_i, r.trait_j] atol = 1e-12
        end

        cor_W = extract_Sigma_table(tl; level = "W", measure = "correlation", entries = "lower")
        @test length(cor_W) == div(p2 * (p2 - 1), 2)
        for r in cor_W
            @test r.trait_i > r.trait_j
            @test r.value ≈ RW[r.trait_i, r.trait_j] atol = 1e-12
        end

        # Shared and unique parts on both tiers.
        sh_W = extract_Sigma_table(tl; level = :unit_obs, part = :shared, entries = :diag)
        @test [(r.trait_i, r.trait_j) for r in sh_W] == [(i, i) for i in 1:p2]
        @test [r.value for r in sh_W] ≈ diag(ΛW * ΛW') atol = 1e-12

        uq_B = extract_Sigma_table(tl; level = :unit, part = :unique, entries = :diag)
        @test uq_B isa Vector{RowT}
        @test [(r.trait_i, r.trait_j) for r in uq_B] == [(i, i) for i in 1:p2]
        @test [r.value for r in uq_B] ≈ σB atol = 1e-12

        uq_W = extract_Sigma_table(tl; level = "unit_obs", part = "unique", measure = "covariance")
        @test [(r.trait_i, r.trait_j) for r in uq_W] == [(i, i) for i in 1:p2]
        @test [r.value for r in uq_W] ≈ σW atol = 1e-12

        # Refusals on TwoLevelFit.
        @test_throws ArgumentError extract_Sigma_table(tl; part = :unique)
        @test_throws ArgumentError extract_Sigma_table(tl; level = :unit, part = :shared, measure = :correlation)
        @test_throws ArgumentError extract_Sigma_table(tl; level = :unit_obs, part = :unique, measure = :correlation)
        @test_throws ArgumentError extract_Sigma_table(tl; level = :site, entries = :all)
    end
end
