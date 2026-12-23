# R-compatibility tests for `suggest_lambda_constraint` and `suggest_lambda_constraints`
# (ported from gllvmTMB R/suggest-lambda-constraint.R; refs #1649).

using Test
using GLLVModels
using LinearAlgebra
using Random

@testset "suggest_lambda_constraint & suggest_lambda_constraints (refs #1649)" begin
    @testset "exports" begin
        @test isdefined(GLLVModels, :suggest_lambda_constraint)
        @test isdefined(GLLVModels, :suggest_lambda_constraints)
        @test :suggest_lambda_constraint in names(GLLVModels)
        @test :suggest_lambda_constraints in names(GLLVModels)
    end

    @testset "fit-free (n_traits, K) constructor" begin
        # lower_triangular: T = 5, K = 2 -> 1 pin at (1, 2)
        res = suggest_lambda_constraint(5, 2; trait_names = ["t1", "t2", "t3", "t4", "t5"])
        M = res.constraint
        @test M isa Matrix{Float64}
        @test size(M) == (5, 2)
        @test M[1, 2] == 0.0
        @test isnan(M[1, 1]) && isnan(M[2, 1]) && isnan(M[2, 2])
        @test res.convention === :lower_triangular
        @test res.d == 2
        @test res.n_pins == 1
        @test count(!isnan, M) == 1
        @test occursin("lambda_constraint = result.constraint", res.usage_hint)
        @test isempty(res.unestimable_rows)
        @test res.suggested_axis_order == [1, 2]
        @test res.trait_names == ["t1", "t2", "t3", "t4", "t5"]

        # lower_triangular: T = 4, K = 3 -> K(K-1)/2 = 3 pins
        res3 = suggest_lambda_constraint(4, 3; convention = :lower_triangular)
        M3 = res3.constraint
        @test size(M3) == (4, 3)
        @test res3.n_pins == 3
        @test M3[1, 2] == 0.0 && M3[1, 3] == 0.0 && M3[2, 3] == 0.0
        @test isnan(M3[2, 1]) && isnan(M3[3, 1]) && isnan(M3[3, 3])
        @test count(v -> !isnan(v) && v == 0.0, M3) == 3

        # K = 1 returns all-NaN matrix with K = 1 note
        res1 = suggest_lambda_constraint(3, 1; convention = :lower_triangular)
        @test size(res1.constraint) == (3, 1)
        @test all(isnan, res1.constraint)
        @test res1.n_pins == 0
        @test res1.d == 1
        @test occursin("K = 1", res1.note)

        # pin_top_one: M[1, 1] = 1.0, rest NaN
        res_pin = suggest_lambda_constraint(4, 2; convention = :pin_top_one)
        @test size(res_pin.constraint) == (4, 2)
        @test res_pin.constraint[1, 1] == 1.0
        @test count(!isnan, res_pin.constraint) == 1
        @test res_pin.n_pins == 1
        @test res_pin.convention === :pin_top_one

        # pin_top_one with K = 1 still pins M[1, 1] = 1.0
        res_pin1 = suggest_lambda_constraint(3, 1; convention = :pin_top_one)
        @test res_pin1.constraint[1, 1] == 1.0
        @test res_pin1.n_pins == 1

        # none: all NaN
        res_none = suggest_lambda_constraint(4, 2; convention = :none)
        @test size(res_none.constraint) == (4, 2)
        @test all(isnan, res_none.constraint)
        @test res_none.n_pins == 0
        @test res_none.convention === :none

        # Legacy level alias :B accepted
        res_B = suggest_lambda_constraint(4, 2; level = :B)
        @test res_B.n_pins == 1
        res_W = suggest_lambda_constraint(4, 2; level = :W)
        @test occursin("unit_obs", res_W.usage_hint)
    end

    @testset "exploratory Gaussian fit: varimax_threshold and confirmatory refit" begin
        rng = MersenneTwister(1649)
        p, n, K = 6, 120, 2
        # Interleaved 2-factor structure (mirroring gllvmTMB's example):
        # traits 1, 3, 5 load on axis 1 (larger variance), traits 2, 4, 6 on axis 2,
        # with a moderate cross-loading on trait 5 so threshold = 0.30 vs 0.50 separates it.
        Λ_true = [
            1.05  0.00;
            0.00  0.75;
            0.95  0.00;
            0.00  0.65;
            0.90  0.40;
            0.00  0.60
        ]
        Y = Λ_true * randn(rng, K, n) .+ 0.35 .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(Y; K = K)

        # Structural conventions on a fitted model
        sug_lt = suggest_lambda_constraint(fit; convention = :lower_triangular)
        @test size(sug_lt.constraint) == (p, K)
        @test sug_lt.n_pins == 1
        @test sug_lt.constraint[1, 2] == 0.0
        @test count(!isnan, sug_lt.constraint) == 1

        # lower_triangular plugs directly into fit_gaussian_gllvm
        fit_lt = fit_gaussian_gllvm(Y; K = K, lambda_constraint = sug_lt.constraint)
        @test fit_lt isa GllvmFit
        @test isapprox(fit_lt.logLik, fit.logLik; atol = 1e-8)

        # varimax_threshold at threshold = 0.30 and 0.50
        sug_03 = suggest_lambda_constraint(fit; convention = :varimax_threshold, threshold = 0.30)
        sug_05 = suggest_lambda_constraint(fit; convention = :varimax_threshold, threshold = 0.50)

        @test sug_03.convention === :varimax_threshold
        @test sug_03.d == K
        @test size(sug_03.constraint) == (p, K)
        @test sug_03.n_pins == count(!isnan, sug_03.constraint)
        @test sug_03.n_pins > 0
        @test all(v -> isnan(v) || v == 0.0, sug_03.constraint)
        @test occursin("varimax_threshold", sug_03.note)
        @test occursin("lambda_constraint = result.constraint", sug_03.usage_hint)

        # Exact equivalence to varimax-rotated loadings standardised by extract_Sigma
        L_rot = GLLVModels._varimax_rotated_loadings(fit.pars.Λ)
        Σ = extract_Sigma(fit; level = :unit, part = :total).Sigma
        rho_rot = L_rot ./ sqrt.(diag(Σ))
        @test isnan.(sug_03.constraint) == (abs.(rho_rot) .>= 0.30)
        @test isnan.(sug_05.constraint) == (abs.(rho_rot) .>= 0.50)

        # Higher threshold pins at least every entry pinned by the lower threshold
        @test sug_05.n_pins >= sug_03.n_pins
        @test all(i -> isnan(sug_03.constraint[i]) || !isnan(sug_05.constraint[i]),
                  eachindex(sug_03.constraint))

        # threshold = 0.0 is allowed and pins nothing (since abs(rho) >= 0)
        sug_00 = suggest_lambda_constraint(fit; convention = :varimax_threshold, threshold = 0.0)
        @test sug_00.n_pins == 0
        @test all(isnan, sug_00.constraint)

        # Returned varimax_threshold matrix plugs directly into fit_gaussian_gllvm
        M_use = isempty(sug_03.unestimable_rows) ? sug_03.constraint :
                sug_03.constraint[:, sug_03.suggested_axis_order]
        fit_con = fit_gaussian_gllvm(Y; K = K, lambda_constraint = M_use)
        @test fit_con isa GllvmFit
        @test isfinite(fit_con.logLik)
        @test fit_con.pars.lambda_constraint !== nothing
        for i in 1:p, j in 1:K
            if !isnan(M_use[i, j])
                @test fit_con.pars.Λ[i, j] == 0.0
            end
        end

        # K = 1 exploratory fit: varimax_threshold returns all-NaN with K = 1 note
        fit1 = fit_gaussian_gllvm(Y; K = 1)
        sug_k1 = suggest_lambda_constraint(fit1; convention = :varimax_threshold, threshold = 0.30)
        @test size(sug_k1.constraint) == (p, 1)
        @test all(isnan, sug_k1.constraint)
        @test sug_k1.n_pins == 0
        @test occursin("K = 1", sug_k1.note)
    end

    @testset "unestimable-row detection and engine-frame axis ordering (#1585)" begin
        # Direct checks on helpers
        M_bad = [0.0 NaN; 0.0 NaN; 0.0 NaN; NaN 0.0; NaN 0.0; NaN 0.0]
        @test GLLVModels._lambda_unestimable_rows(M_bad) == [1]
        ord = GLLVModels._lambda_engine_frame_order(M_bad)
        @test ord == [2, 1]
        @test isempty(GLLVModels._lambda_unestimable_rows(M_bad[:, ord]))
        @test isempty(GLLVModels._lambda_unestimable_rows(fill(NaN, 6, 2)))

        # Fit where block 2 (rows 4-6) has larger variance than block 1 (rows 1-3),
        # so varimax axis ordering puts block 2 first and leaves row 1 unestimable.
        rng = MersenneTwister(1585)
        p, n, K = 6, 200, 2
        Λ_swap = [
            0.50  0.00;
            0.70  0.00;
            0.60  0.00;
            0.00  1.10;
            0.00  1.00;
            0.00  0.95
        ]
        Y_swap = Λ_swap * randn(rng, K, n) .+ 0.30 .* randn(rng, p, n)
        fit_swap = fit_gaussian_gllvm(Y_swap; K = K)
        sug_swap = @test_logs (:warn, r"no estimated loading") suggest_lambda_constraint(
            fit_swap; convention = :varimax_threshold, threshold = 0.30)
        @test sug_swap.unestimable_rows == [1]
        @test sug_swap.suggested_axis_order == [2, 1]
        @test isempty(GLLVModels._lambda_unestimable_rows(
            sug_swap.constraint[:, sug_swap.suggested_axis_order]))
    end

    @testset "suggest_lambda_constraints summary and recommendations" begin
        # Fit-free comparison matching R test
        cmp_free = suggest_lambda_constraints(
            4, 2; methods = (:none, :pin_top_one, :lower_triangular))
        @test keys(cmp_free) == (
            :summary, :suggestions, :recommended_method, :recommended, :skipped_methods)
        @test cmp_free.summary isa Vector{NamedTuple}
        @test [r.method for r in cmp_free.summary] == [:none, :pin_top_one, :lower_triangular]
        @test [r.n_entries for r in cmp_free.summary] == [8, 8, 8]
        @test [r.n_pins for r in cmp_free.summary] == [0, 1, 1]
        @test [r.n_free for r in cmp_free.summary] == [8, 7, 7]
        @test [r.cost for r in cmp_free.summary] == ["no refit", "no refit", "no refit"]
        @test cmp_free.recommended_method === :lower_triangular
        @test isequal(cmp_free.recommended.constraint,
                      cmp_free.suggestions.lower_triangular.constraint)
        @test isempty(cmp_free.skipped_methods)

        # Duplicate methods are deduplicated preserving order
        cmp_dup = suggest_lambda_constraints(4, 2; methods = (:none, :lower_triangular, :none))
        @test [r.method for r in cmp_dup.summary] == [:none, :lower_triangular]

        # Fitted model comparison: default skips unported :wald_retention
        rng = MersenneTwister(1649)
        Λ_true = [1.05 0.0; 0.0 0.75; 0.95 0.0; 0.0 0.65; 0.85 0.0; 0.0 0.60]
        Y = Λ_true * randn(rng, 2, 100) .+ 0.35 .* randn(rng, 6, 100)
        fit = fit_gaussian_gllvm(Y; K = 2)

        cmp_default = suggest_lambda_constraints(fit)
        @test cmp_default.skipped_methods == [:wald_retention]
        @test [r.method for r in cmp_default.summary] == [:varimax_threshold]
        @test cmp_default.recommended_method === :varimax_threshold
        @test cmp_default.summary[1].decision_basis == "standardized varimax point threshold"
        @test cmp_default.summary[1].cost == "no refit"
        @test isequal(cmp_default.recommended.constraint,
                      suggest_lambda_constraint(fit; convention = :varimax_threshold).constraint)

        # Explicit ported pair
        cmp_pair = suggest_lambda_constraints(
            fit; methods = (:lower_triangular, :varimax_threshold), threshold = 0.30)
        @test [r.method for r in cmp_pair.summary] == [:lower_triangular, :varimax_threshold]
        @test cmp_pair.recommended_method === :varimax_threshold
        @test isempty(cmp_pair.skipped_methods)
    end

    @testset "validation errors and unported conventions" begin
        rng = MersenneTwister(42)
        Y = randn(rng, 4, 40)
        fit = fit_gaussian_gllvm(Y; K = 2)

        # Invalid convention
        @test_throws ArgumentError suggest_lambda_constraint(4, 2; convention = :banana)
        @test_throws ArgumentError suggest_lambda_constraint(fit; convention = :banana)
        @test_throws ArgumentError suggest_lambda_constraint(4, 2; convention = "lower_triangular")

        # Invalid level
        @test_throws ArgumentError suggest_lambda_constraint(4, 2; level = :site)
        @test_throws ArgumentError suggest_lambda_constraint(4, 2; level = "unit")
        @test_throws ArgumentError suggest_lambda_constraint(fit; level = :site)
        @test_throws ArgumentError suggest_lambda_constraint(fit; level = :unit_obs)

        # K > n_traits and invalid dimensions
        @test_throws ArgumentError suggest_lambda_constraint(2, 3)
        @test_throws ArgumentError suggest_lambda_constraint(0, 1)
        @test_throws ArgumentError suggest_lambda_constraint(3, 0)
        @test_throws ArgumentError suggest_lambda_constraint(true, 1)
        @test_throws ArgumentError suggest_lambda_constraint(3, true)
        @test_throws ArgumentError suggest_lambda_constraint(4, 2; trait_names = ["a", "b"])

        # Invalid threshold (must be finite real in [0, 1))
        for bad_thr in (-0.1, 1.0, 1.5, Inf, -Inf, NaN, true, "0.3", [0.2, 0.3])
            @test_throws ArgumentError suggest_lambda_constraint(
                fit; convention = :varimax_threshold, threshold = bad_thr)
            @test_throws ArgumentError suggest_lambda_constraint(
                4, 2; threshold = bad_thr)
        end

        # Invalid retention_prob (must be finite real in (0, 1))
        for bad_rp in (0.0, 1.0, -0.1, 1.2, Inf, -Inf, NaN, true, "0.9", [0.8, 0.9])
            @test_throws ArgumentError suggest_lambda_constraint(
                fit; convention = :wald_retention, retention_prob = bad_rp)
            @test_throws ArgumentError suggest_lambda_constraint(
                4, 2; retention_prob = bad_rp)
        end

        # Fit-required conventions refused on (n_traits, K)
        for conv in (:varimax_threshold, :wald_retention, :profile_retention)
            @test_throws ArgumentError suggest_lambda_constraint(4, 2; convention = conv)
        end
        @test_throws ArgumentError suggest_lambda_constraints(
            4, 2; methods = (:lower_triangular, :varimax_threshold))

        # Unported conventions throw clear ArgumentError on a fit
        err_wald = try
            suggest_lambda_constraint(fit; convention = :wald_retention)
            nothing
        catch e
            e
        end
        @test err_wald isa ArgumentError
        @test occursin("not yet ported", sprint(showerror, err_wald))

        err_prof = try
            suggest_lambda_constraint(fit; convention = :profile_retention)
            nothing
        catch e
            e
        end
        @test err_prof isa ArgumentError
        @test occursin("not yet ported", sprint(showerror, err_prof))

        # suggest_lambda_constraints refuses unknown, empty, or all-unported methods
        @test_throws ArgumentError suggest_lambda_constraints(fit; methods = (:banana,))
        @test_throws ArgumentError suggest_lambda_constraints(fit; methods = ())
        @test_throws ArgumentError suggest_lambda_constraints(fit; methods = Symbol[])
        @test_throws ArgumentError suggest_lambda_constraints(fit; methods = (:wald_retention,))
        @test_throws ArgumentError suggest_lambda_constraints(fit; methods = (:profile_retention,))
        @test_throws ArgumentError suggest_lambda_constraints(
            fit; methods = (:wald_retention, :profile_retention))

        # Non-fit object refused
        @test_throws ArgumentError suggest_lambda_constraint(Dict())
        @test_throws ArgumentError suggest_lambda_constraint("not a fit")
    end
end
