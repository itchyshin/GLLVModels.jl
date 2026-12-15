using GLLVModels, Test, Random, Statistics, Distributions

# fit_gllvm(Y; family = Normal(), K = 0, priors = table) is a penalised (MAP) estimate.
# confint took the Hessian of the unpenalised likelihood at that estimate and reported
# pd_hessian = true; profile_ci returned :profile; bootstrap_ci returned all-NaN bounds.
# docs/src/priors.md says the interval helpers refuse such a fit.
@testset "Gaussian prior-table fit: interval helpers refuse" begin
    rng = MersenneTwister(1214)
    Y = 3 .+ randn(rng, 3, 25)
    tab = (; prior = ["normal(0, 0.5)"], class = ["fixef"], coef = ["all"],
           dpar = ["mu"], scale = ["link"])
    fit = fit_gllvm(Y; family = Normal(), K = 0, priors = tab)
    @test fit isa GLLVModels.GllvmFit
    # the prior moved the intercepts away from the trait means (the ML estimate)
    @test maximum(abs.(fit.pars.β .- vec(mean(Y, dims = 2)))) > 0.3

    calls = (
        () -> confint(fit, Y),
        () -> confint(fit; y = Y),
        () -> confint(fit, Y; parm = "beta[1]", method = :profile),
        () -> confint(fit, Y; method = :bootstrap, n_boot = 12),
        () -> profile_ci(fit, 1; y = Y),
        () -> profile_ci(fit, "sigma_eps"; y = Y),
        () -> tmbprofile_wrapper(fit, 1; y = Y),
        () -> profile_curve_targets(fit; y = Y),
        () -> bootstrap_ci(fit; y = Y, n_boot = 12),
        () -> vcov(fit, Y),
    )
    for f in calls
        e = try f() catch err; err end
        @test e isa ArgumentError
        @test e isa ArgumentError && occursin("prior-penalised", e.msg)
    end

    # a residual-SD prior alone is refused too
    tab_sd = (; prior = ["gamma(1, 2)"], class = ["residual_sd"], coef = ["(Intercept)"],
              dpar = ["sigma"], scale = ["natural_sd"])
    fit_sd = fit_gllvm(Y; family = Normal(), K = 0, priors = tab_sd)
    @test_throws ArgumentError confint(fit_sd, Y)
    @test_throws ArgumentError profile_ci(fit_sd, "sigma_eps"; y = Y)

    # fits made without a prior are unchanged
    y = reshape([1.0, 0.8, -0.6], 3, 1) * randn(rng, 1, 40) .+ 0.5 .* randn(rng, 3, 40)
    plain = fit_gaussian_gllvm(y; K = 1)
    c = confint(plain, y)
    @test c.pd_hessian && all(isfinite, c.lower) && all(isfinite, c.upper)
    @test profile_ci(plain, "sigma_eps"; y = y).method === :profile
    @test size(vcov(plain, y)) == (4, 4)
end
