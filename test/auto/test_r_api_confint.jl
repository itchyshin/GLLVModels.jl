using GLLVModels, Random, Test

@testset "Wide Gaussian fixed-effect intervals" begin
    rng = MersenneTwister(1226)
    p, n = 3, 60
    Y = [1.0, 2.0, -1.0] .+ [0.9, 0.7, -0.65] * randn(rng, n)' .+
        0.55 * randn(rng, p, n)
    X = zeros(p, n, p)
    for j in 1:p
        X[j, :, j] .= 1
    end
    fit = fit_gaussian_gllvm(Y; K = 1, X)
    @test fit.converged
    wide = gllvm(:(traits(a, b, c) ~ 1 + latent(1 | id, unique = false)),
                 (id = 1:n, a = Y[1, :], b = Y[2, :], c = Y[3, :]); unit = :id)
    @test loglikelihood(wide) ≈ loglikelihood(fit)
    @test_throws MethodError extract_cutpoints(wide)
    expected_cutpoints = (; trait = String[], cutpoint_index = Int[],
                           cutpoint_label = String[], tau_estimate = Float64[], tau_se = Float64[])
    @test extract_cutpoints(wide; format = :r) == expected_cutpoints


    ci = confint(wide, ["b_fix[3]", "b_fix[1]"]; method = :profile, format = :matrix)
    profile = confint(fit, Y; X, parm = ["beta[1]", "beta[3]"], method = :profile)
    @test size(ci) == (2, 2)
    @test ci.rownames == ["b_fix[1]", "b_fix[3]"]
    @test ci.colnames == ("2.5 %", "97.5 %")
    @test Matrix(ci) == hcat(profile.lower, profile.upper)
    @test ci["b_fix[3]", "97.5 %"] == ci[2, 2]

    selector = "b_fix[1]"
    wald = confint(fit, Y; X, parm = "beta[1]", level = 0.90)
    ci_wald = confint(wide, selector; method = "wald", level = 0.90, format = :matrix)
    @test confint(wide; parm = selector, level = 0.90, format = :matrix) == ci_wald
    @test_throws ArgumentError confint(wide, selector; parm = "beta[2]")
    @test ci_wald.rownames == [selector]
    @test ci_wald.colnames == ("5.0 %", "95.0 %")
    @test Matrix(ci_wald) == hcat(wald.lower, wald.upper)
    wald_95 = confint(fit, Y; X, parm = "beta[1]")
    @test Matrix(ci)[1, :] != [only(wald_95.lower), only(wald_95.upper)]

    @test confint(wide; parm = selector) == wald_95
    @test confint(wide; parm = "beta[1]") == wald_95
    derived = confint(wide; parm = "communality")
    derived_matrix = confint(wide; parm = "communality", format = :matrix)
    @test derived_matrix.rownames == derived.term
    @test Matrix(derived_matrix) == hcat(derived.lower, derived.upper)
    @test_throws ArgumentError confint(wide, selector; method = "unsupported")
    @test_throws ArgumentError confint(wide, selector; method = missing)
    @test_throws ArgumentError confint(wide, selector; level = 1)
    @test_throws ArgumentError confint(wide, "b_fix[5]")
    @test_throws ArgumentError confint(wide, ["Lambda", "b_fix[1]"])
    @test_throws ArgumentError confint(wide; parm = selector, format = :unsupported)

    bridge_ci = confint(wide; rule = :gllvmtmb_julia, parm = [4, 1, 4])
    @test bridge_ci.rownames == ["Lambda_B[3,1]", "sigma_eps", "Lambda_B[3,1]"]
    @test bridge_ci[1, :] == bridge_ci[3, :]
    @test bridge_ci.ci_status == ["available"]
    @test_throws ArgumentError confint(wide; rule = :gllvmtmb_julia, method = missing)
end

@testset "Wide Gaussian interval warnings" begin
    failed = (lower = [NaN, 0.2], upper = [0.9, 1.2], pd_hessian = false,
              status = [:failed, :profile])
    ci = @test_logs (:warn, r"Hessian") (:warn, r"incomplete bounds") GLLVModels._confidence_matrix(
        failed, ["b_fix[1]", "b_fix[2]"], 0.95)
    @test isnan(ci[1, 1])
    @test ci.rownames == ["b_fix[1]", "b_fix[2]"]
end

@testset "Bridge report status describes all intervals" begin
    intervals = (term = ["sigma_eps", "Lambda_B[1,1]"], lower = [0.2, NaN], upper = [0.9, NaN])
    selected = GLLVModels._julia_bridge_wald_matrix(intervals, "sigma_eps", 0.95)
    @test Matrix(selected) == [0.2 0.9]
    @test selected.ci_status == ["unavailable"]
    @test selected.ci_note == ["CI endpoints contain non-finite values"]
end
