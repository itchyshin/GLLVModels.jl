using GLLVModels, Random, Test

@testset "Qualified Gaussian fixed-effect intervals" begin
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

    ci = GLLVModels.R.confint(fit, ["b_fix[3]", "b_fix[1]"]; y = Y, X)
    profile = confint(fit, Y; X, parm = ["beta[1]", "beta[3]"], method = :profile)
    @test size(ci) == (2, 2)
    @test ci.rownames == ["b_fix[1]", "b_fix[3]"]
    @test ci.colnames == ("2.5 %", "97.5 %")
    @test Matrix(ci) == hcat(profile.lower, profile.upper)
    @test ci["b_fix[3]", "97.5 %"] == ci[2, 2]

    selector = "b_fix[1]"
    wald = confint(fit, Y; X, parm = "beta[1]", level = 0.90)
    ci_wald = GLLVModels.R.confint(fit, selector; y = Y, X, method = "wald", level = 0.90)
    @test GLLVModels.R.confint(fit; parm = selector, y = Y, X, method = "wald", level = 0.90) == ci_wald
    @test_throws ArgumentError GLLVModels.R.confint(fit, selector; parm = "beta[2]", y = Y, X)
    @test ci_wald.rownames == [selector]
    @test ci_wald.colnames == ("5.0 %", "95.0 %")
    @test Matrix(ci_wald) == hcat(wald.lower, wald.upper)
    wald_95 = confint(fit, Y; X, parm = "beta[1]")
    @test Matrix(ci)[1, :] != [only(wald_95.lower), only(wald_95.upper)]

    @test_throws ArgumentError GLLVModels.R.confint(fit, selector)
    @test_throws ArgumentError GLLVModels.R.confint(fit, selector; y = Y, X, method = "unsupported")
    @test_throws ArgumentError GLLVModels.R.confint(fit, selector; y = Y, X, method = missing)
    @test_throws ArgumentError GLLVModels.R.confint(fit, selector; y = Y, X, level = 1)
    @test_throws ArgumentError GLLVModels.R.confint(fit, "b_fix[5]"; y = Y, X)
    @test_throws ArgumentError GLLVModels.R.confint(fit, "Lambda"; y = Y, X)

    retained = fit_gaussian_gllvm(Y; K = 1, X, offset = zeros(p, n))
    retained_ci = GLLVModels.R.confint(retained, selector)
    native = confint(retained; parm = "beta[1]", method = :profile)
    @test Matrix(retained_ci) == hcat(native.lower, native.upper)
end

@testset "Qualified interval warnings" begin
    failed = (lower = [NaN, 0.2], upper = [0.9, 1.2], pd_hessian = false,
              status = [:failed, :profile])
    ci = @test_logs (:warn, r"Hessian") (:warn, r"incomplete bounds") GLLVModels.R._confidence_matrix(
        failed, ["b_fix[1]", "b_fix[2]"], 0.95)
    @test isnan(ci[1, 1])
    @test ci.rownames == ["b_fix[1]", "b_fix[2]"]
end
