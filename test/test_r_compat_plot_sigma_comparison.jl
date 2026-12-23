using Test
using GLLVModels
using Random
using LinearAlgebra
import Tables

@testset "compare_Sigma_table and plot_Sigma_comparison (R parity)" begin
    @testset "exports and method dispatch without ambiguity" begin
        @test isdefined(GLLVModels, :compare_Sigma_table)
        @test isdefined(GLLVModels, :plot_Sigma_comparison)
        @test :compare_Sigma_table in names(GLLVModels)
        @test :plot_Sigma_comparison in names(GLLVModels)
        ambs = filter(
            a -> a[1].name in (:compare_Sigma_table, :plot_Sigma_comparison),
            Test.detect_ambiguities(GLLVModels),
        )
        @test isempty(ambs)
    end

    # Shared deterministic table and truth covariance/correlation fixtures.
    # truth_cov has variances (4, 1, 4) so cov2cor(truth_cov) has exact
    # off-diagonals: (1,2) = 0.60, (1,3) = -0.05, (2,3) = 0.20.
    truth_cov = [
         4.0  1.2 -0.2;
         1.2  1.0  0.4;
        -0.2  0.4  4.0
    ]
    corr_rows = [
        (level = "unit", trait_i = "length", trait_j = "mass",
         estimate = 0.62, lower = 0.55, upper = 0.70,
         matrix = "R", component = "total", diagonal = false,
         triangle = "upper", scale = "correlation"),
        (level = "unit", trait_i = "length", trait_j = "wing",
         estimate = -0.10, lower = -0.20, upper = -0.02,
         matrix = "R", component = "total", diagonal = false,
         triangle = "upper", scale = "correlation"),
        (level = "unit", trait_i = "mass", trait_j = "wing",
         estimate = 0.28, lower = 0.25, upper = 0.35,
         matrix = "R", component = "total", diagonal = false,
         triangle = "upper", scale = "correlation"),
    ]

    @testset "compare_Sigma_table on table input" begin
        cmp_cor = compare_Sigma_table(corr_rows, truth_cov; measure = :correlation)
        @test cmp_cor isa Vector{NamedTuple}
        @test Tables.istable(cmp_cor)
        @test length(cmp_cor) == 3
        @test [r.truth for r in cmp_cor] ≈ [0.60, -0.05, 0.20]
        @test [r.error for r in cmp_cor] ≈ [0.02, -0.05, 0.08]
        @test [r.abs_error for r in cmp_cor] ≈ [0.02, 0.05, 0.08]
        @test [r.squared_error for r in cmp_cor] ≈ [0.0004, 0.0025, 0.0064]
        @test [r.covered for r in cmp_cor] == [true, true, false]
        @test all(r -> r.comparison_status == "compared", cmp_cor)

        # Covariance scale uses truth directly without cov2cor.
        cmp_cov = compare_Sigma_table(corr_rows, truth_cov; measure = :covariance)
        @test [r.truth for r in cmp_cov] ≈ [1.2, -0.2, 0.4]
        @test [r.error for r in cmp_cov] ≈ [0.62 - 1.2, -0.10 + 0.2, 0.28 - 0.4]
        @test [r.abs_error for r in cmp_cov] ≈ abs.([r.error for r in cmp_cov])
        @test [r.squared_error for r in cmp_cov] ≈ [r.error^2 for r in cmp_cov]
        @test [r.covered for r in cmp_cov] == [false, true, false]

        # Minimal 3-column table (no lower/upper): covered is missing.
        min_rows = [
            (trait_i = "length", trait_j = "mass", estimate = 0.62),
            (trait_i = "length", trait_j = "wing", estimate = -0.10),
            (trait_i = "mass", trait_j = "wing", estimate = 0.28),
        ]
        cmp_min = compare_Sigma_table(min_rows, truth_cov; measure = :correlation)
        @test [r.truth for r in cmp_min] ≈ [0.60, -0.05, 0.20]
        @test all(r -> ismissing(r.covered), cmp_min)
        @test all(r -> r.comparison_status == "compared", cmp_min)

        # Explicit trait_names (reordered and superset matrices, plus Symbol tuple).
        perm = [3, 1, 2]  # wing, length, mass
        truth_perm = truth_cov[perm, perm]
        cmp_perm = compare_Sigma_table(
            corr_rows, truth_perm;
            measure = :correlation,
            trait_names = ["wing", "length", "mass"],
        )
        @test [r.truth for r in cmp_perm] ≈ [0.60, -0.05, 0.20]

        truth_super = [
             4.0  1.2 -0.2  0.0;
             1.2  1.0  0.4  0.0;
            -0.2  0.4  4.0  0.0;
             0.0  0.0  0.0  1.0
        ]
        cmp_super = compare_Sigma_table(
            corr_rows, truth_super;
            measure = :correlation,
            trait_names = (:length, :mass, :wing, :extra),
        )
        @test [r.truth for r in cmp_super] ≈ [0.60, -0.05, 0.20]

        # Non-finite estimates, truth entries, and missing bounds.
        nf_rows = [
            (trait_i = "a", trait_j = "b", estimate = 0.5, lower = 0.2, upper = 0.8),
            (trait_i = "a", trait_j = "c", estimate = missing, lower = 0.2, upper = 0.8),
            (trait_i = "b", trait_j = "c", estimate = 0.3, lower = missing, upper = 0.5),
        ]
        truth_nf = Union{Missing, Float64}[
            1.0  0.4     0.2;
            0.4  1.0     missing;
            0.2  missing 1.0
        ]
        cmp_nf = compare_Sigma_table(nf_rows, truth_nf; measure = :correlation)
        @test cmp_nf[1].comparison_status == "compared" && cmp_nf[1].covered === true
        @test cmp_nf[2].comparison_status == "missing" && isnan(cmp_nf[2].error) && cmp_nf[2].covered === true
        @test cmp_nf[3].comparison_status == "missing" && isnan(cmp_nf[3].truth) && ismissing(cmp_nf[3].covered)

        # String choices match Symbol choices.
        cmp_str = compare_Sigma_table(
            corr_rows, truth_cov;
            part = "total", measure = "correlation", entries = "unique", link_residual = "none",
        )
        @test isequal(cmp_str, cmp_cor)
    end

    @testset "compare_Sigma_table on fitted GllvmFit and deprecated two-fit shim" begin
        Random.seed!(42)
        p, K, n = 4, 1, 80
        Λ_true = reshape([0.8, 0.6, -0.5, 0.3], p, K)
        σ_eps = 0.4
        Y = Λ_true * randn(K, n) .+ σ_eps .* randn(p, n)
        fit = fit_gaussian_gllvm(Y; K = K)
        Σ_true = Λ_true * Λ_true' + Diagonal(fill(σ_eps^2, p))

        # All entries modes.
        @test length(compare_Sigma_table(fit, Σ_true; entries = :unique)) == 10
        @test length(compare_Sigma_table(fit, Σ_true; entries = :all)) == 16
        up = compare_Sigma_table(fit, Σ_true; entries = :upper)
        @test length(up) == 6 && all(r -> r.i < r.j && r.triangle == "upper", up)
        lo = compare_Sigma_table(fit, Σ_true; entries = :lower)
        @test length(lo) == 6 && all(r -> r.i > r.j && r.triangle == "lower", lo)
        off = compare_Sigma_table(fit, Σ_true; entries = :offdiag)
        @test length(off) == 12 && all(r -> r.i != r.j, off)
        dg = compare_Sigma_table(fit, Σ_true; entries = :diag)
        @test length(dg) == 4 && all(r -> r.i == r.j && r.diagonal, dg)

        # Values match extract_Sigma (covariance and correlation).
        Σ_fit = extract_Sigma(fit; level = :unit, part = :total).Sigma
        cmp_fit_cov = compare_Sigma_table(fit, Σ_true; entries = :unique)
        @test all(r -> r.estimate == Σ_fit[r.i, r.j], cmp_fit_cov)
        @test all(r -> r.truth == Σ_true[r.i, r.j], cmp_fit_cov)
        @test all(r -> r.error == r.estimate - r.truth, cmp_fit_cov)
        @test all(r -> r.abs_error == abs(r.error), cmp_fit_cov)
        @test all(r -> r.squared_error == r.error^2, cmp_fit_cov)
        @test all(r -> ismissing(r.covered), cmp_fit_cov)
        @test all(r -> r.comparison_status == "compared", cmp_fit_cov)

        d_inv = 1.0 ./ sqrt.(diag(Σ_true))
        R_true = (d_inv .* Σ_true) .* d_inv'
        R_fit = extract_Sigma(fit; level = :unit, part = :total).R
        cmp_fit_cor = compare_Sigma_table(
            fit, Σ_true;
            measure = :correlation, entries = :unique,
            trait_names = ["t1", "t2", "t3", "t4"],
        )
        @test all(r -> r.matrix == "R" && r.scale == "correlation", cmp_fit_cor)
        @test all(r -> r.trait_i == "t$(r.i)" && r.trait_j == "t$(r.j)", cmp_fit_cor)
        @test all(r -> isapprox(r.estimate, R_fit[r.i, r.j]; atol = 1e-12), cmp_fit_cor)
        @test all(r -> isapprox(r.truth, r.i == r.j ? 1.0 : R_true[r.i, r.j]; atol = 1e-12), cmp_fit_cor)

        # Shared and unique parts, and multi-level extraction.
        cmp_shared = compare_Sigma_table(fit, Σ_true; part = :shared, entries = :upper)
        @test length(cmp_shared) == 6 && all(r -> r.component == "shared", cmp_shared)
        cmp_unique = compare_Sigma_table(fit, Σ_true; part = :unique, entries = :all)
        @test length(cmp_unique) == 4 && all(r -> r.matrix == "Psi" && r.diagonal, cmp_unique)
        cmp_two = compare_Sigma_table(fit, Σ_true; level = [:unit, :unit_obs], entries = :upper)
        @test length(cmp_two) == 12 && unique(r.level for r in cmp_two) == ["unit", "unit_obs"]

        # Deprecated two-fit compare_Sigma_table(fit1, fit2) still works cleanly.
        sc_new = compare_fits_Sigma_table(fit, fit)
        sc_old = @test_deprecated compare_Sigma_table(fit, fit)
        @test sc_old == sc_new
    end

    @testset "compare_Sigma_table validation errors" begin
        @test_throws ArgumentError compare_Sigma_table(corr_rows, zeros(2, 3))
        @test_throws ArgumentError compare_Sigma_table(corr_rows, zeros(0, 0))
        @test_throws ArgumentError compare_Sigma_table(corr_rows, ["a" "b" "c"; "d" "e" "f"; "g" "h" "i"])
        @test_throws ArgumentError compare_Sigma_table(corr_rows, trues(3, 3))
        @test_throws ArgumentError compare_Sigma_table(corr_rows, [0.0 0.1 0.0; 0.1 1.0 0.0; 0.0 0.0 1.0]; measure = :correlation)
        @test_throws ArgumentError compare_Sigma_table(corr_rows, [-1.0 0.1 0.0; 0.1 1.0 0.0; 0.0 0.0 1.0]; measure = :correlation)
        @test_throws ArgumentError compare_Sigma_table(corr_rows, [NaN 0.1 0.0; 0.1 1.0 0.0; 0.0 0.0 1.0]; measure = :correlation)
        @test_throws ArgumentError compare_Sigma_table(corr_rows, [Inf 0.1 0.0; 0.1 1.0 0.0; 0.0 0.0 1.0]; measure = :correlation)
        @test_throws ArgumentError compare_Sigma_table(corr_rows, Matrix{Float64}(I, 2, 2))
        @test_throws ArgumentError compare_Sigma_table(corr_rows, truth_cov; trait_names = ["length", "mass", "other"])
        @test_throws ArgumentError compare_Sigma_table(corr_rows, truth_cov; trait_names = ["length", "length", "wing"])
        @test_throws ArgumentError compare_Sigma_table(corr_rows, truth_cov; trait_names = "abc")
        @test_throws ArgumentError compare_Sigma_table(corr_rows, truth_cov; part = :invalid)
        @test_throws ArgumentError compare_Sigma_table(corr_rows, truth_cov; measure = :precision)
        @test_throws ArgumentError compare_Sigma_table(corr_rows, truth_cov; entries = :middle)
        @test_throws ArgumentError compare_Sigma_table(corr_rows, truth_cov; link_residual = :maybe)
        @test_throws ArgumentError compare_Sigma_table([(trait_i = "a", trait_j = "b")], Matrix{Float64}(I, 2, 2))
        @test_throws ArgumentError compare_Sigma_table(corr_rows[1:0], truth_cov)
        @test_throws ArgumentError compare_Sigma_table(42, truth_cov)

        Random.seed!(43)
        Y = randn(3, 40)
        fit3 = fit_gaussian_gllvm(Y; K = 1)
        @test_throws ArgumentError compare_Sigma_table(fit3, Matrix{Float64}(I, 2, 2))
        @test_throws ArgumentError compare_Sigma_table(fit3, Matrix{Float64}(I, 3, 3); part = :shared, measure = :correlation)
    end

    @testset "plot_Sigma_comparison on precomputed tables and (x, truth)" begin
        cmp = compare_Sigma_table(corr_rows, truth_cov; measure = :correlation)
        p_tbl = plot_Sigma_comparison(cmp; measure = :correlation)
        p_dir = plot_Sigma_comparison(corr_rows, truth_cov; measure = :correlation)

        @test p_tbl.data == p_dir.data
        @test p_tbl.meta.type == "sigma_comparison_difference"
        @test p_tbl.meta.source == "compare_Sigma_table"
        @test p_tbl.meta.interval_status == "not_applicable"
        @test p_tbl.meta.rotation_status == "rotation_invariant"
        @test p_tbl.meta.comparison_status == "compared"
        @test p_tbl.meta.is_correlation === true
        @test p_tbl.meta.level == ["unit"]
        @test p_tbl.meta.style == "difference"
        @test any(n -> occursin("Compared 3 rows", n), p_dir.meta.notes)

        # Default sort = :abs_error -> 0.02 ("length - mass"), 0.05 ("length - wing"), 0.08 ("mass - wing")
        @test [r.pair_label for r in p_tbl.data] == ["length - mass", "length - wing", "mass - wing"]
        @test [r.error_sign for r in p_tbl.data] == ["positive", "negative", "positive"]
        @test [r.y for r in p_tbl.data] == [3, 2, 1]
        @test [r.row_key for r in p_tbl.data] == ["1__length - mass", "2__length - wing", "3__mass - wing"]
        @test all(r -> r.can_compare === true, p_tbl.data)

        # Scatter style.
        p_scat = plot_Sigma_comparison(cmp; measure = :correlation, style = :scatter)
        @test p_scat.meta.type == "sigma_comparison_scatter"
        @test p_scat.meta.style == "scatter"
        @test p_scat.data == p_tbl.data

        # All 6 sort options verified explicitly.
        sort_tbl = [
            (level = "unit", trait_i = "a", trait_j = "b",
             estimate = 0.50, truth = 0.40, error = 0.10, abs_error = 0.10,
             comparison_status = "compared", diagonal = false, matrix = "Sigma"),
            (level = "unit", trait_i = "a", trait_j = "c",
             estimate = 0.10, truth = 0.15, error = -0.05, abs_error = 0.05,
             comparison_status = "compared", diagonal = false, matrix = "Sigma"),
            (level = "unit", trait_i = "b", trait_j = "c",
             estimate = 0.30, truth = 0.80, error = -0.50, abs_error = 0.50,
             comparison_status = "compared", diagonal = false, matrix = "Sigma"),
        ]
        lbls(s) = [r.pair_label for r in plot_Sigma_comparison(sort_tbl; sort = s).data]
        @test lbls(:abs_error) == ["a - c", "a - b", "b - c"]
        @test lbls(:error) == ["b - c", "a - c", "a - b"]
        @test lbls(:estimate) == ["a - c", "b - c", "a - b"]
        @test lbls(:truth) == ["a - c", "a - b", "b - c"]
        @test lbls(:trait) == ["a - b", "a - c", "b - c"]
        @test lbls(:level) == ["a - b", "a - c", "b - c"]

        # include_diagonal = false vs true, and minimal precomputed table defaults.
        minimal_cmp = [
            (trait_i = "a", trait_j = "a", estimate = 1.05, truth = 1.00,
             error = 0.05, abs_error = 0.05, comparison_status = "compared"),
            (trait_i = "a", trait_j = "b", estimate = 0.40, truth = 0.40,
             error = 0.00, abs_error = 0.00, comparison_status = "compared"),
        ]
        p_nodiag = plot_Sigma_comparison(minimal_cmp)
        @test length(p_nodiag.data) == 1
        @test p_nodiag.data[1].pair_label == "a - b"
        @test p_nodiag.data[1].error_sign == "zero"
        @test p_nodiag.data[1].level == "unit"
        @test p_nodiag.data[1].matrix == "Sigma"

        p_diag = plot_Sigma_comparison(minimal_cmp; include_diagonal = true)
        @test length(p_diag.data) == 2
        @test [r.pair_label for r in p_diag.data] == ["a - b", "a variance"]

        # Facet options: :level (with B/W canonicalization), :comparison, :none.
        multi_level = [
            (level = "W", trait_i = "a", trait_j = "b", estimate = 0.2, truth = 0.1,
             error = 0.1, abs_error = 0.1, comparison_status = "compared", diagonal = false, matrix = "Sigma"),
            (level = "B", trait_i = "a", trait_j = "b", estimate = 0.4, truth = 0.1,
             error = 0.3, abs_error = 0.3, comparison_status = "compared", diagonal = false, matrix = "Sigma"),
        ]
        p_lvl = plot_Sigma_comparison(multi_level; facet = :level)
        @test [r.facet for r in p_lvl.data] == ["unit", "unit_obs"]
        @test p_lvl.meta.level == ["unit", "unit_obs"]

        p_none = plot_Sigma_comparison(multi_level; facet = :none, sort = :abs_error)
        @test all(r -> r.facet == "All rows", p_none.data)
        @test [r.pair_label for r in p_none.data] == ["a - b | unit_obs", "a - b | unit"]
        @test p_none.meta.level == ["All rows"]

        comp_rows = [
            (level = "unit", trait_i = "length", trait_j = "mass",
             estimate = 0.70, truth = 0.60, error = 0.10, abs_error = 0.10,
             comparison_status = "compared", comparison = "Model A",
             matrix = "R", diagonal = false, scale = "correlation"),
            (level = "unit", trait_i = "length", trait_j = "wing",
             estimate = -0.16, truth = -0.05, error = -0.11, abs_error = 0.11,
             comparison_status = "compared", comparison = "Model A",
             matrix = "R", diagonal = false, scale = "correlation"),
            (level = "unit", trait_i = "length", trait_j = "mass",
             estimate = 0.62, truth = 0.60, error = 0.02, abs_error = 0.02,
             comparison_status = "compared", comparison = "Model B",
             matrix = "R", diagonal = false, scale = "correlation"),
            (level = "unit", trait_i = "length", trait_j = "wing",
             estimate = -0.08, truth = -0.05, error = -0.03, abs_error = 0.03,
             comparison_status = "compared", comparison = "Model B",
             matrix = "R", diagonal = false, scale = "correlation"),
        ]
        p_comp = plot_Sigma_comparison(comp_rows; measure = :correlation, facet = :comparison, sort = :trait)
        @test p_comp.meta.level == ["Model A", "Model B"]
        y_a = [r.y for r in p_comp.data if r.facet == "Model A"]
        y_b = [r.y for r in p_comp.data if r.facet == "Model B"]
        @test minimum(y_a) > maximum(y_b)

        # Non-finite rows retained in data with can_compare = false and partial status.
        partial_tbl = [
            (level = "unit", trait_i = "a", trait_j = "b", estimate = 0.3, truth = 0.2,
             error = 0.1, abs_error = 0.1, comparison_status = "compared", diagonal = false, matrix = "Sigma"),
            (level = "unit", trait_i = "a", trait_j = "c", estimate = NaN, truth = 0.2,
             error = NaN, abs_error = NaN, comparison_status = "missing", diagonal = false, matrix = "Sigma"),
            (level = "unit", trait_i = "b", trait_j = "c", estimate = 0.1, truth = 0.4,
             error = -0.3, abs_error = 0.3, comparison_status = "compared", diagonal = false, matrix = "Sigma"),
        ]
        p_part = plot_Sigma_comparison(partial_tbl; sort = :abs_error)
        @test length(p_part.data) == 3
        @test p_part.meta.comparison_status == "partial"
        @test [r.can_compare for r in p_part.data] == [true, true, false]
        @test p_part.data[3].pair_label == "a - c"
        @test p_part.data[3].error_sign == "zero"

        # Fitted GllvmFit + truth directly.
        Random.seed!(44)
        p, K, n = 4, 1, 70
        Λ = reshape([0.7, 0.5, -0.4, 0.3], p, K)
        Y = Λ * randn(K, n) .+ 0.4 .* randn(p, n)
        fit = fit_gaussian_gllvm(Y; K = K)
        Σ_true = Λ * Λ' + Diagonal(fill(0.16, p))

        p_fit_up = plot_Sigma_comparison(fit, Σ_true)
        @test length(p_fit_up.data) == 6
        @test all(r -> !r.diagonal && r.can_compare, p_fit_up.data)
        @test p_fit_up.meta.comparison_status == "compared"

        p_fit_all = plot_Sigma_comparison(
            fit, Σ_true;
            measure = :correlation, entries = :unique, include_diagonal = true,
            style = :scatter, trait_names = ["w", "x", "y", "z"],
        )
        @test length(p_fit_all.data) == 10
        @test count(r -> endswith(r.pair_label, " variance"), p_fit_all.data) == 4
        @test p_fit_all.meta.type == "sigma_comparison_scatter"
        @test p_fit_all.meta.is_correlation === true
    end

    @testset "plot_Sigma_comparison validation errors" begin
        Random.seed!(45)
        fit = fit_gaussian_gllvm(randn(3, 40); K = 1)
        cmp = compare_Sigma_table(corr_rows, truth_cov; measure = :correlation)

        @test_throws ArgumentError plot_Sigma_comparison(fit)
        @test_throws ArgumentError plot_Sigma_comparison(42)
        @test_throws ArgumentError plot_Sigma_comparison(corr_rows)
        @test_throws ArgumentError plot_Sigma_comparison(corr_rows, [1.0, 2.0, 3.0])
        @test_throws ArgumentError plot_Sigma_comparison(cmp; facet = :comparison)
        @test_throws ArgumentError plot_Sigma_comparison(cmp; facet = :invalid)
        @test_throws ArgumentError plot_Sigma_comparison(cmp; sort = :invalid)
        @test_throws ArgumentError plot_Sigma_comparison(cmp; style = :boxplot)
        @test_throws ArgumentError plot_Sigma_comparison(cmp; include_diagonal = 1)

        diag_only = [
            (level = "unit", trait_i = "a", trait_j = "a", estimate = 1.0, truth = 1.0,
             error = 0.0, abs_error = 0.0, comparison_status = "compared", diagonal = true, matrix = "Sigma"),
        ]
        @test_throws ArgumentError plot_Sigma_comparison(diag_only; include_diagonal = false)

        all_nan = [
            (level = "unit", trait_i = "a", trait_j = "b", estimate = NaN, truth = 0.5,
             error = NaN, abs_error = NaN, comparison_status = "missing", diagonal = false, matrix = "Sigma"),
        ]
        @test_throws ArgumentError plot_Sigma_comparison(all_nan)
    end
end
