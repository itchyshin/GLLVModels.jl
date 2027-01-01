using GLLVModels, Test, Random

@testset "R-compatible options: confint (G12), bootstrap_Sigma (G3), confint_inspect (G24)" begin
    Random.seed!(42)
    p, K, n = 3, 1, 80
    Λ_true = reshape([0.7, 0.5, -0.4], p, K)
    y = Λ_true * randn(K, n) + 0.5 .* randn(p, n)
    fit = fit_gaussian_gllvm(y; K = K)

    @testset "G12 confint keeps :wald default and adds r_defaults = true -> :profile" begin
        ci_default = confint(fit, y; parm = ["sigma_eps"])
        ci_wald = confint(fit, y; parm = ["sigma_eps"], method = :wald)
        @test ci_default.lower == ci_wald.lower
        @test ci_default.upper == ci_wald.upper

        ci_r = confint(fit, y; parm = ["sigma_eps"], r_defaults = true)
        ci_prof = confint(fit, y; parm = ["sigma_eps"], method = :profile)
        @test ci_r.lower == ci_prof.lower
        @test ci_r.upper == ci_prof.upper

        # Explicit method overrides r_defaults
        ci_override = confint(fit, y; parm = ["sigma_eps"], r_defaults = true, method = :wald)
        @test ci_override.lower == ci_wald.lower
    end

    @testset "G3 bootstrap_Sigma keeps Julia defaults and adds r_compat / what delegation" begin
        bs_default = bootstrap_Sigma(fit; y = y, n_boot = 3, seed = 1)
        bs_str = bootstrap_Sigma(fit; y = y, level = "unit", n_boot = 3, seed = 1)
        @test bs_default.estimate == bs_str.estimate
        @test isequal(bs_default.lower, bs_str.lower)
        @test isequal(bs_default.upper, bs_str.upper)

        bs_r = bootstrap_Sigma(fit; y = y, r_compat = true, n_boot = 3, seed = 1,
                               level = :unit, what = :Sigma, verbose = false)
        bs_ref = bootstrap_Sigma_r(fit; y = y, n_boot = 3, seed = 1,
                                   level = :unit, what = :Sigma, progress = false)
        @test isequal(bs_r.point_est, bs_ref.point_est)
        @test isequal(bs_r.ci_lower, bs_ref.ci_lower)
        @test isequal(bs_r.ci_upper, bs_ref.ci_upper)

        @test_throws ArgumentError bootstrap_Sigma(fit; y = y, n_boot = 2, bogus = 1)

        # `what` alone must not switch to the R form (other defaults and return shape).
        bs_what = bootstrap_Sigma(fit; y = y, n_boot = 3, seed = 1, what = :Sigma)
        @test isequal(bs_what, bs_default)
        for w in (:R, "communality", (:Sigma, :R))
            err = try bootstrap_Sigma(fit; y = y, n_boot = 3, seed = 1, what = w) catch e; e end
            @test err isa ArgumentError && occursin("r_compat = true", err.msg)
        end

        # `r_compat = true` without `level` uses every tier the fit has, as bootstrap_Sigma_r does.
        bs_all = bootstrap_Sigma(fit; y = y, r_compat = true, n_boot = 3, seed = 1)
        ref_all = bootstrap_Sigma_r(fit; y = y, n_boot = 3, seed = 1, progress = false)
        @test isequal(bs_all.point_est, ref_all.point_est)
        @test isequal(bs_all.ci_lower, ref_all.ci_lower)
    end

    @testset "G24 confint_inspect keeps Julia default, accepts R parm-first order, wires profile controls, refuses tmbprofile kwargs" begin
        ci_def = confint_inspect(fit, y; parm = ["sigma_eps"])
        ci_pos_yfirst = confint_inspect(fit, y, ["sigma_eps"])
        ci_pos_rorder = confint_inspect(fit, ["sigma_eps"], y)
        @test ci_def.term == ci_pos_yfirst.term == ci_pos_rorder.term
        @test ci_def.wald_lower == ci_pos_yfirst.wald_lower == ci_pos_rorder.wald_lower
        @test ci_def.profile_lower == ci_pos_yfirst.profile_lower == ci_pos_rorder.profile_lower

        # Changing a real profile_ci control (max_bisect = 1 vs 30) changes the profile bounds
        ci_coarse = confint_inspect(fit, y; parm = ["sigma_eps"], max_bisect = 1)
        @test ci_coarse.profile_lower != ci_def.profile_lower || ci_coarse.profile_upper != ci_def.profile_upper

        # Unsupported R tmbprofile() keywords are refused explicitly, not silently ignored
        @test_throws ArgumentError confint_inspect(fit, y; parm = ["sigma_eps"], ystep = 0.5)
        @test_throws ArgumentError confint_inspect(fit, y; parm = ["sigma_eps"], ytol = 1e-4)
        @test_throws ArgumentError confint_inspect(fit, y; parm = ["sigma_eps"], parm_range = (0.01, 5.0))
    end
end
