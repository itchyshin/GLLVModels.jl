using GLLVModels, Test, Random, LinearAlgebra

@testset "R-compatible options: G13, G14, G15, G26" begin
    Random.seed!(7)
    p, K, n = 4, 2, 120
    Λ_true = [0.8 0.1; 0.7 -0.2; -0.1 0.8; 0.2 0.7]
    y = Λ_true * randn(K, n) + 0.4 .* randn(p, n)
    fit = fit_gaussian_gllvm(y; K = K)

    @testset "G13 getLoadings, extract_loadings, getLV keep rotate=true default and add R rotate/level" begin
        @test getLoadings(fit) == getLoadings(fit; rotate = true)
        @test getLoadings(fit; rotate = :none) == getLoadings(fit; rotate = false)
        @test getLoadings(fit; rotate = "none") == getLoadings(fit; rotate = false)
        @test extract_loadings(fit; rotate = "varimax", level = "unit") == getLoadings(fit; rotate = :varimax)

        Λv = getLoadings(fit; rotate = :varimax)
        @test Λv * Λv' ≈ getLoadings(fit; rotate = false) * getLoadings(fit; rotate = false)' atol = 1e-6

        Λp = getLoadings(fit; rotate = :promax)
        @test size(Λp) == (p, K)

        @test getLV(fit, y) == getLV(fit, y; rotate = true)
        @test getLV(fit, y; rotate = :none) == getLV(fit, y; rotate = false)
        @test getLV(fit, y; rotate = "varimax", level = "unit") == getLV(fit, y; rotate = :varimax)
        @test size(getLV(fit, y; rotate = :promax)) == (n, K)

        @test_throws ArgumentError getLoadings(fit; rotate = :bogus)
        @test_throws ArgumentError getLoadings(fit; level = :unit_obs)
        @test_throws ArgumentError getLV(fit, y; level = :unit_obs)
    end

    @testset "G14 extract_lv_effects keeps :trait_effect default and adds r_defaults / string type / level" begin
        X_lv = randn(n, 2)
        fit_lv = fit_gaussian_gllvm(y; K = K, X_lv = X_lv)
        @test extract_lv_effects(fit_lv) == extract_lv_effects(fit_lv; type = :trait_effect)
        @test extract_lv_effects(fit_lv; r_defaults = true) == extract_lv_effects(fit_lv; type = :axis_effect)
        @test extract_lv_effects(fit_lv; type = "axis_effect", level = "unit") == extract_lv_effects(fit_lv; type = :axis_effect)
        @test_throws ArgumentError extract_lv_effects(fit_lv; level = :unit_obs)

        # R-style confidence interval table via method= + conf_level= (delegating to confint_lv_effects)
        ci_tbl = extract_lv_effects(fit_lv; Y = y, X_lv = X_lv, method = "wald", conf_level = 0.90)
        ci_ref = confint_lv_effects(fit_lv, y, X_lv; level = 0.90, method = :wald)
        @test ci_tbl.estimate == ci_ref.estimate
        @test ci_tbl.lower == ci_ref.lower
        @test ci_tbl.upper == ci_ref.upper
        @test_throws ArgumentError extract_lv_effects(fit_lv; method = :wald)
        axis_tbl = extract_lv_effects(fit_lv; type = :axis_effect, Y = y, X_lv = X_lv,
                                      method = :wald, conf_level = 0.90)
        @test axis_tbl.estimate == vec(fit_lv.pars.alpha_lv)
        @test axis_tbl.level == fill("unit", length(fit_lv.pars.alpha_lv))
        @test axis_tbl.axis == ["LV1", "LV1", "LV2", "LV2"]
        @test axis_tbl.predictor == ["x1", "x2", "x1", "x2"]
        @test axis_tbl.rotation_status == fill("axis_scale_rotation_dependent", 4)
        @test axis_tbl.conf_level == 0.90
        @test axis_tbl.method == :wald
        if axis_tbl.pd_hessian
            @test all(isfinite, axis_tbl.std_error)
            @test all(axis_tbl.lower .< axis_tbl.estimate .< axis_tbl.upper)
        else
            @test all(isnan, axis_tbl.std_error)
            @test axis_tbl.uncertainty_status == fill("non_pd_hessian_no_lv_se", 4)
        end
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect, Y = y, X_lv = X_lv, method = :bootstrap)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect, Y = y, X_lv = X_lv, method = :profile)
    end

    @testset "G15 extract_correlations keeps level=:unit default and adds tier= (including :all)" begin
        C_def = extract_correlations(fit)
        @test C_def == extract_correlations(fit; level = :unit)
        @test C_def == extract_correlations(fit; tier = "unit")
        C_all = extract_correlations(fit; tier = :all)
        @test C_all isa NamedTuple
        @test C_all.unit == C_def
        @test_throws ArgumentError extract_correlations(fit; level = :unit, tier = :unit)
        @test_throws ArgumentError extract_correlations(fit; level = 0.95)
    end

    @testset "G26 extract_proportions keeps Vector default on GllvmFit and adds format=:long/:wide" begin
        v_def = extract_proportions(fit)
        @test v_def isa Vector{Float64}
        @test length(v_def) == p

        t_long = extract_proportions(fit; format = :long, link_residual = "none")
        @test t_long isa NamedTuple
        @test Set(propertynames(t_long)) == Set((:trait, :component, :variance, :proportion))
        t_wide = extract_proportions(fit; format = "wide")
        @test t_wide isa NamedTuple
        @test length(t_wide.trait) == p
        @test length(t_wide.total_variance) == p
        @test_throws ArgumentError extract_proportions(fit; format = :bogus)
        @test_throws ArgumentError extract_proportions(fit; link_residual = :trigamma)
    end
end
