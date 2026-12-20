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
    end

    @testset "G24 confint_inspect keeps Julia default and accepts positional parm and R keywords" begin
        ci_def = confint_inspect(fit, y; parm = ["sigma_eps"])
        ci_pos = confint_inspect(fit, y, ["sigma_eps"])
        @test ci_def.term == ci_pos.term
        @test ci_def.wald_lower == ci_pos.wald_lower
        @test ci_def.profile_lower == ci_pos.profile_lower

        ci_rkw = confint_inspect(fit, y; parm = ["sigma_eps"], ystep = 0.5, ytol = 1e-4, parm_range = (0.01, 5.0))
        @test ci_rkw.term == ci_def.term
        @test_throws ArgumentError confint_inspect(fit, y; parm = ["sigma_eps"], ystep = -0.1)
        @test_throws ArgumentError confint_inspect(fit, y; parm = ["sigma_eps"], ytol = 0.0)
        @test_throws ArgumentError confint_inspect(fit, y; parm = ["sigma_eps"], parm_range = (2.0, 1.0))
    end
end
