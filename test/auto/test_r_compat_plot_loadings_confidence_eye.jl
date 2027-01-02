using Test
using GLLVModels
using Random
import Tables

# Plot-ready data twin of gllvmTMB::plot_loadings_confidence_eye()
# (R/plot-loadings-confidence-eye.R). Tests both Tables.jl table input and
# confirmatory Gaussian GllvmFit input, reliability classification, sorting,
# CI-availability / pd_failure gating, metadata/labels, and argument validation.

function _lce_sample_rows(; scale = :raw)
    return [
        (trait = "t1", axis = "LV1", estimate = 0.25,  se = 0.12, lower = 0.01,  upper = 0.49,  pinned = false, loading_scale = scale),
        (trait = "t2", axis = "LV1", estimate = -0.80, se = 0.10, lower = -1.00, upper = -0.60, pinned = false, loading_scale = scale),
        (trait = "t3", axis = "LV1", estimate = 0.00,  se = 0.00, lower = 0.00,  upper = 0.00,  pinned = true,  loading_scale = scale),
        (trait = "t1", axis = "LV2", estimate = 0.90,  se = 0.08, lower = 0.74,  upper = 1.06,  pinned = false, loading_scale = scale),
        (trait = "t2", axis = "LV2", estimate = 0.00,  se = 0.00, lower = 0.00,  upper = 0.00,  pinned = true,  loading_scale = scale),
        (trait = "t3", axis = "LV2", estimate = 0.12,  se = 0.15, lower = -0.17, upper = 0.41,  pinned = false, loading_scale = scale),
    ]
end

@testset "plot_loadings_confidence_eye" begin

    @testset "table input: raw & standardized without null_region" begin
        rows_raw = _lce_sample_rows(; scale = :raw)
        res = plot_loadings_confidence_eye(rows_raw)
        @test res isa NamedTuple{(:data, :meta)}
        @test length(res.data) == length(rows_raw)
        @test !hasproperty(res.data[1], :unreliable)
        @test [r.trait for r in res.data] == [r.trait for r in rows_raw]
        @test [r.axis for r in res.data] == [r.axis for r in rows_raw]
        @test [r.reliability for r in res.data] ==
            ["estimated", "estimated", "pinned", "estimated", "pinned", "estimated"]
        @test all(r -> r.loading_scale === :raw, res.data)

        @test res.meta.type == "loadings_confidence_eye"
        @test res.meta.loading_scale === :raw
        @test res.meta.sort_by === :trait_order
        @test res.meta.null_region === nothing
        @test res.meta.ylim === nothing
        @test res.meta.pd_failure === false
        @test res.meta.has_any_ci === true
        @test res.meta.trait_order == ["t1", "t2", "t3"]
        @test res.meta.axes == ["LV1", "LV2"]
        @test res.meta.title == "Raw loading estimates with confidence eyes"
        @test res.meta.subtitle === nothing
        @test res.meta.y_label == "Λ̂"
        @test res.meta.caption === nothing

        # Standardized table with String loading_scale column and String kwarg
        rows_std = _lce_sample_rows(; scale = "standardized")
        res_std = plot_loadings_confidence_eye(rows_std; loading_scale = "standardized")
        @test res_std.meta.loading_scale === :standardized
        @test res_std.meta.title == "Standardized loading estimates with confidence eyes"
        @test res_std.meta.y_label == "ρ̂"
        @test all(r -> r.loading_scale === :standardized, res_std.data)
    end

    @testset "table input: null_region post-hoc flagging and subtitle" begin
        rows = _lce_sample_rows(; scale = :raw)
        res = plot_loadings_confidence_eye(rows; null_region = (-0.1, 0.1))
        @test hasproperty(res.data[1], :unreliable)
        # t1/LV1 [0.01, 0.49] overlaps (-0.1, 0.1) because lower=0.01 <= 0.1 and upper=0.49 >= -0.1
        # t2/LV1 [-1.00, -0.60] excludes (-0.1, 0.1)
        # t3/LV1 pinned -> "pinned"
        # t1/LV2 [0.74, 1.06] excludes (-0.1, 0.1)
        # t2/LV2 pinned -> "pinned"
        # t3/LV2 [-0.17, 0.41] overlaps (-0.1, 0.1)
        @test [r.reliability for r in res.data] == [
            "CI overlaps null",
            "CI excludes null",
            "pinned",
            "CI excludes null",
            "pinned",
            "CI overlaps null",
        ]
        @test res.meta.null_region == (-0.1, 0.1)
        @test res.meta.subtitle ==
            "Eye: pale lens = 95% CI; hollow point = estimate. Band (-0.10, 0.10) = biologically negligible."

        # Vector null_region and custom conf_level
        res90 = plot_loadings_confidence_eye(rows; null_region = [-0.25, 0.25], conf_level = 0.90)
        @test res90.meta.null_region == (-0.25, 0.25)
        @test res90.meta.subtitle ==
            "Eye: pale lens = 90% CI; hollow point = estimate. Band (-0.25, 0.25) = biologically negligible."
    end

    @testset "table input: pre-flagged unreliable & pinned wins last" begin
        # Pinned row explicitly marked unreliable=true must still become "pinned"
        rows = [
            (trait = "t1", axis = "LV1", estimate = 0.0, se = 0.0, lower = 0.0, upper = 0.0,
             pinned = true,  loading_scale = :raw, unreliable = true),
            (trait = "t2", axis = "LV1", estimate = 0.0, se = 0.0, lower = 0.0, upper = 0.0,
             pinned = true,  loading_scale = :raw, unreliable = false),
            (trait = "t3", axis = "LV1", estimate = 0.5, se = 0.1, lower = 0.3, upper = 0.7,
             pinned = false, loading_scale = :raw, unreliable = false),
            (trait = "t4", axis = "LV1", estimate = 0.05, se = 0.1, lower = -0.15, upper = 0.25,
             pinned = false, loading_scale = :raw, unreliable = true),
            (trait = "t5", axis = "LV1", estimate = 0.2, se = NaN, lower = NaN, upper = NaN,
             pinned = false, loading_scale = :raw, unreliable = missing),
        ]
        res = plot_loadings_confidence_eye(rows)
        @test [r.reliability for r in res.data] == [
            "pinned", "pinned", "CI excludes null", "CI overlaps null", "estimated"
        ]
        @test res.meta.has_any_ci === true
        @test res.meta.pd_failure === false
        @test res.meta.subtitle === nothing

        # Pre-flagged table with null_region keeps existing `unreliable` column (matches R)
        res_nr = plot_loadings_confidence_eye(rows; null_region = (-5.0, 5.0))
        @test res_nr.data[3].unreliable === false
        @test res_nr.data[3].reliability == "CI excludes null"
        @test res_nr.meta.subtitle ==
            "Eye: pale lens = 95% CI; hollow point = estimate. Band (-5.00, 5.00) = biologically negligible."
    end

    @testset "table input: sorting by :trait_order vs :magnitude" begin
        rows = _lce_sample_rows(; scale = :raw)
        res_mag = plot_loadings_confidence_eye(rows; sort_by = :magnitude)
        @test res_mag.meta.sort_by === :magnitude
        # Within LV1: |estimate| = 0.80 (t2), 0.25 (t1), 0.00 (t3)
        # Within LV2: |estimate| = 0.90 (t1), 0.12 (t3), 0.00 (t2)
        @test [(r.axis, r.trait) for r in res_mag.data] == [
            ("LV1", "t2"), ("LV1", "t1"), ("LV1", "t3"),
            ("LV2", "t1"), ("LV2", "t3"), ("LV2", "t2"),
        ]
        # Global trait_order: t1 (0.90 on LV2) > t2 (0.80 on LV1) > t3 (0.12 on LV2)
        @test res_mag.meta.trait_order == ["t1", "t2", "t3"]
        @test res_mag.meta.axes == ["LV1", "LV2"]

        # String sort_by matches Symbol sort_by
        res_mag_str = plot_loadings_confidence_eye(rows; sort_by = "magnitude")
        @test isequal(res_mag_str.data, res_mag.data)
        @test res_mag_str.meta == res_mag.meta

        # Stability on ties and NaN estimates sorted last
        tie_rows = [
            (trait = "a", axis = "LV1", estimate = NaN,  se = 0.1, lower = 0.1, upper = 0.3, pinned = false, loading_scale = :raw),
            (trait = "b", axis = "LV1", estimate = 0.5,  se = 0.1, lower = 0.3, upper = 0.7, pinned = false, loading_scale = :raw),
            (trait = "c", axis = "LV1", estimate = -0.5, se = 0.1, lower = -0.7, upper = -0.3, pinned = false, loading_scale = :raw),
        ]
        res_tie = plot_loadings_confidence_eye(tie_rows; sort_by = :magnitude)
        @test [r.trait for r in res_tie.data] == ["b", "c", "a"]
        @test res_tie.meta.trait_order == ["b", "c", "a"]
    end

    @testset "table input: pd_failure CI-availability gate" begin
        # All free rows have NaN bounds, even though pinned row has finite bounds
        rows_nan = [
            (trait = "t1", axis = "LV1", estimate = 0.5, se = NaN, lower = NaN, upper = NaN, pinned = false, loading_scale = :raw),
            (trait = "t2", axis = "LV1", estimate = 0.0, se = 0.0, lower = 0.0, upper = 0.0, pinned = true,  loading_scale = :raw),
            (trait = "t3", axis = "LV1", estimate = 0.3, se = NaN, lower = missing, upper = 0.6, pinned = false, loading_scale = :raw),
        ]
        res = plot_loadings_confidence_eye(rows_nan; null_region = (-0.1, 0.1))
        @test res.meta.has_any_ci === false
        @test res.meta.pd_failure === true
        @test res.meta.subtitle ==
            "Hessian non-PD; CIs unavailable (`?loading_ci`). Hollow points only."
        @test [r.reliability for r in res.data] == ["estimated", "pinned", "estimated"]

        # All rows pinned -> no free CI available -> pd_failure = true
        rows_all_pinned = [
            (trait = "t1", axis = "LV1", estimate = 0.0, se = 0.0, lower = 0.0, upper = 0.0, pinned = true, loading_scale = :raw),
        ]
        res_pin = plot_loadings_confidence_eye(rows_all_pinned)
        @test res_pin.meta.has_any_ci === false
        @test res_pin.meta.pd_failure === true
    end

    @testset "table input: ylim, Symbol/String traits & axes, column table" begin
        # Symbol traits/axes + Vector ylim
        sym_rows = [
            (trait = :sp_a, axis = :LV1, estimate = 0.3,  se = 0.1, lower = 0.1,  upper = 0.5,  pinned = false, loading_scale = "raw"),
            (trait = :sp_b, axis = :LV1, estimate = -0.7, se = 0.1, lower = -0.9, upper = -0.5, pinned = false, loading_scale = :raw),
        ]
        res_sym = plot_loadings_confidence_eye(sym_rows; sort_by = "magnitude", ylim = [-1, 1], loading_scale = :raw)
        @test res_sym.meta.ylim == (-1.0, 1.0)
        @test res_sym.meta.trait_order == [:sp_b, :sp_a]
        @test res_sym.meta.axes == [:LV1]
        @test [r.trait for r in res_sym.data] == [:sp_b, :sp_a]

        # Column-table Tables.jl input (NamedTuple of vectors)
        col_tbl = (
            trait = ["t1", "t2"],
            axis = [1, 1],
            estimate = [0.4, -0.6],
            se = [0.1, 0.1],
            lower = [0.2, -0.8],
            upper = [0.6, -0.4],
            pinned = [false, false],
            loading_scale = ["standardized", "standardized"],
        )
        @test Tables.istable(col_tbl)
        res_col = plot_loadings_confidence_eye(col_tbl; ylim = (-1.2, 1.2), sort_by = :magnitude)
        @test res_col.meta.loading_scale === :standardized
        @test res_col.meta.ylim == (-1.2, 1.2)
        @test [r.trait for r in res_col.data] == ["t2", "t1"]
        @test res_col.meta.axes == [1]

        # Mixed String/Symbol axis values sort cleanly under :magnitude
        mixed_ax = [
            (trait = "t1", axis = "LV2", estimate = 0.4, se = 0.1, lower = 0.2, upper = 0.6, pinned = false, loading_scale = :raw),
            (trait = "t2", axis = :LV1,  estimate = 0.3, se = 0.1, lower = 0.1, upper = 0.5, pinned = false, loading_scale = :raw),
        ]
        res_mix = plot_loadings_confidence_eye(mixed_ax; sort_by = :magnitude)
        @test res_mix.data[1].axis === :LV1
        @test res_mix.data[2].axis == "LV2"
    end

    @testset "table input: ArgumentError validation" begin
        rows = _lce_sample_rows(; scale = :raw)

        # sort_by
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; sort_by = :invalid)
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; sort_by = "random")
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; sort_by = 1)

        # null_region
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; null_region = (0.1,))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; null_region = (-0.1, 0.0, 0.1))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; null_region = (-0.1, NaN))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; null_region = (-Inf, 0.1))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; null_region = (0.1, -0.1))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; null_region = (0.0, 0.0))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; null_region = "wide")
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; null_region = (false, true))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; null_region = (-0.1, missing))

        # ylim
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; ylim = (1.0,))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; ylim = (-1.0, 0.0, 1.0))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; ylim = (-1.0, NaN))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; ylim = (-Inf, 1.0))
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; ylim = "bad")
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; ylim = (false, true))

        # loading_scale kwarg invalid or mismatched with table
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; loading_scale = :bogus)
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; loading_scale = "bogus")
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; loading_scale = :standardized)
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; loading_scale = "standardized")

        # Ambiguous / missing / unknown loading_scale in table
        ambig = [
            (trait = "t1", axis = "LV1", estimate = 0.5, se = 0.1, lower = 0.3, upper = 0.7, pinned = false, loading_scale = :raw),
            (trait = "t2", axis = "LV1", estimate = 0.4, se = 0.1, lower = 0.2, upper = 0.6, pinned = false, loading_scale = :standardized),
        ]
        @test_throws ArgumentError plot_loadings_confidence_eye(ambig)
        all_miss_scale = [
            (trait = "t1", axis = "LV1", estimate = 0.5, se = 0.1, lower = 0.3, upper = 0.7, pinned = false, loading_scale = missing),
        ]
        @test_throws ArgumentError plot_loadings_confidence_eye(all_miss_scale)
        bad_scale_col = [
            (trait = "t1", axis = "LV1", estimate = 0.5, se = 0.1, lower = 0.3, upper = 0.7, pinned = false, loading_scale = :other),
        ]
        @test_throws ArgumentError plot_loadings_confidence_eye(bad_scale_col)

        # Empty / non-table / missing columns
        @test_throws ArgumentError plot_loadings_confidence_eye(NamedTuple[])
        empty_typed = (
            trait = String[], axis = String[], estimate = Float64[], se = Float64[],
            lower = Float64[], upper = Float64[], pinned = Bool[], loading_scale = Symbol[],
        )
        @test_throws ArgumentError plot_loadings_confidence_eye(empty_typed)
        @test_throws ArgumentError plot_loadings_confidence_eye(42)
        @test_throws ArgumentError plot_loadings_confidence_eye([(trait = "t1", axis = "LV1", estimate = 0.1)])

        # conf_level
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; conf_level = 0.0)
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; conf_level = 1.0)
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; conf_level = NaN)
        @test_throws ArgumentError plot_loadings_confidence_eye(rows; conf_level = true)

        # Non-Bool pinned / missing trait or axis
        bad_pin = [(trait = "t1", axis = "LV1", estimate = 0.5, se = 0.1, lower = 0.3, upper = 0.7, pinned = missing, loading_scale = :raw)]
        @test_throws ArgumentError plot_loadings_confidence_eye(bad_pin)
        bad_trait = [(trait = missing, axis = "LV1", estimate = 0.5, se = 0.1, lower = 0.3, upper = 0.7, pinned = false, loading_scale = :raw)]
        @test_throws ArgumentError plot_loadings_confidence_eye(bad_trait)
        bad_axis = [(trait = "t1", axis = missing, estimate = 0.5, se = 0.1, lower = 0.3, upper = 0.7, pinned = false, loading_scale = :raw)]
        @test_throws ArgumentError plot_loadings_confidence_eye(bad_axis)
    end

    @testset "fit input: confirmatory Gaussian GllvmFit" begin
        rng = MersenneTwister(1649)
        p, n, K = 6, 120, 2
        Λ_true = [
            0.9  0.0;
            0.0  0.9;
            0.75 0.0;
            0.0  0.75;
            0.05 0.0;
            0.0  0.6;
        ]
        Y = Λ_true * randn(rng, K, n) .+ 0.5 .* randn(rng, p, n)
        M = fill(NaN, p, K)
        M[1, 2] = 0.0
        M[2, 1] = 0.0
        M[3, 2] = 0.0
        M[4, 1] = 0.0
        M[5, 2] = 0.0
        M[6, 1] = 0.0

        fit = fit_gaussian_gllvm(Y; K = K, lambda_constraint = M)
        @test fit.converged

        # Default raw scale, no null_region
        res0 = plot_loadings_confidence_eye(fit, Y)
        @test length(res0.data) == p * K
        @test res0.meta.type == "loadings_confidence_eye"
        @test res0.meta.loading_scale === :raw
        @test res0.meta.sort_by === :trait_order
        @test res0.meta.null_region === nothing
        @test res0.meta.has_any_ci === true
        @test res0.meta.pd_failure === false
        @test res0.meta.title == "Raw loading estimates with confidence eyes"
        @test res0.meta.subtitle === nothing
        @test res0.meta.y_label == "Λ̂"
        @test res0.meta.caption === nothing
        @test res0.meta.trait_order == collect(1:p)
        @test res0.meta.axes == [1, 2]
        @test !hasproperty(res0.data[1], :unreliable)
        @test count(r -> r.reliability == "pinned", res0.data) == 6
        @test count(r -> r.reliability == "estimated", res0.data) == 6

        # Matches loading_ci(fit, Y) passed back as a table
        lc_raw = loading_ci(fit, Y)
        res0_tbl = plot_loadings_confidence_eye(lc_raw)
        @test isequal(res0.data, res0_tbl.data)
        @test res0.meta == res0_tbl.meta

        # With null_region = (-0.1, 0.1)
        res_nr = plot_loadings_confidence_eye(fit, Y; null_region = (-0.1, 0.1))
        @test hasproperty(res_nr.data[1], :unreliable)
        @test count(r -> r.reliability == "pinned", res_nr.data) == 6
        @test count(r -> r.reliability == "estimated", res_nr.data) == 0
        @test count(r -> r.reliability in ("CI overlaps null", "CI excludes null"), res_nr.data) == 6
        @test res_nr.meta.null_region == (-0.1, 0.1)
        @test res_nr.meta.subtitle ==
            "Eye: pale lens = 95% CI; hollow point = estimate. Band (-0.10, 0.10) = biologically negligible."
        # Matches flag_unreliable_loadings(loading_ci(fit, Y); null_region = (-0.1, 0.1))
        fl = flag_unreliable_loadings(lc_raw; null_region = (-0.1, 0.1))
        @test isequal([r.unreliable for r in res_nr.data], [r.unreliable for r in fl])

        # Standardized scale + sort_by = :magnitude + ylim
        res_std = plot_loadings_confidence_eye(
            fit, Y;
            loading_scale = :standardized,
            sort_by = :magnitude,
            null_region = (-0.1, 0.1),
            ylim = (-1.0, 1.0),
        )
        @test res_std.meta.loading_scale === :standardized
        @test res_std.meta.sort_by === :magnitude
        @test res_std.meta.ylim == (-1.0, 1.0)
        @test res_std.meta.title == "Standardized loading estimates with confidence eyes"
        @test res_std.meta.y_label == "ρ̂"
        for ax in res_std.meta.axes
            ax_rows = filter(r -> r.axis == ax, res_std.data)
            @test issorted([abs(r.estimate) for r in ax_rows]; rev = true)
        end
        ord_global = sortperm(1:length(res_std.data);
                              by = k -> -abs(res_std.data[k].estimate),
                              alg = MergeSort)
        @test res_std.meta.trait_order == unique([res_std.data[k].trait for k in ord_global])

        # String kwargs + method = :wald_asym automatically selects :standardized
        res_asym = plot_loadings_confidence_eye(
            fit, Y;
            level = "unit",
            method = "wald_asym",
            sort_by = "magnitude",
        )
        @test res_asym.meta.loading_scale === :standardized
        @test res_asym.meta.sort_by === :magnitude

        # Fit-input validation errors
        @test_throws ArgumentError plot_loadings_confidence_eye(fit)
        @test_throws ArgumentError plot_loadings_confidence_eye(fit, Y; level = :bad)
        @test_throws ArgumentError plot_loadings_confidence_eye(fit, Y; method = :bad)
        @test_throws ArgumentError plot_loadings_confidence_eye(fit, Y; method = :wald_asym, loading_scale = :raw)
        @test_throws ArgumentError plot_loadings_confidence_eye(fit, Y; null_region = (0.2, -0.2))
        @test_throws ArgumentError plot_loadings_confidence_eye(fit, Y; ylim = (1.0,))
        @test_throws ArgumentError plot_loadings_confidence_eye(fit, Y; conf_level = 1.5)
    end
end
