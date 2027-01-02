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

# The refusal covers standard errors and intervals only: tidy and summary still report the
# point estimates, with NaN standard errors and bounds and the reason stated.
@testset "Gaussian prior-table fit: tidy, summary and sanity_multi keep the estimates" begin
    rng = MersenneTwister(1214)
    Y = 3 .+ randn(rng, 3, 25)
    tab = (; prior = ["normal(0, 0.5)"], class = ["fixef"], coef = ["all"],
           dpar = ["mu"], scale = ["link"])
    fit = fit_gllvm(Y; family = Normal(), K = 0, priors = tab)

    for conf_int in (false, true)
        rows = tidy(fit, Y; conf_int = conf_int)
        @test [r.term for r in rows] == ["beta[1]", "beta[2]", "beta[3]"]
        @test [r.estimate for r in rows] == fit.pars.β
        @test all(r -> isnan(r.std_error) && isnan(r.conf_low) && isnan(r.conf_high), rows)
        @test all(r -> haskey(r, :se_reason) && occursin("prior-penalised", r.se_reason), rows)
    end

    s = summary(fit, Y)
    @test [r.estimate for r in s.fixef] == fit.pars.β
    @test all(r -> isnan(r.std_error) && isnan(r.conf_low) && isnan(r.conf_high), s.fixef)
    @test s.se_status === :prior_penalised
    text = sprint(show, s)
    @test occursin("unavailable", text) && occursin("prior-penalised", text)

    io = IOBuffer()
    r = sanity_multi(fit; y = Y, io = io)
    @test r.max_se === missing
    @test haskey(r, :max_se_reason) && occursin("prior-penalised", r.max_se_reason)
    @test occursin("prior-penalised", String(take!(io)))

    # the refusal stays where standard errors or intervals are asked for
    @test_throws ArgumentError confint(fit, Y)
    @test_throws ArgumentError stderror(fit, Y)
    @test_throws ArgumentError coeftable(fit, Y)
    @test_throws ArgumentError coef_table(fit, Y)

    # unpenalised fits are unchanged: finite standard errors and no reason field
    y = reshape([1.0, 0.8, -0.6], 3, 1) * randn(rng, 1, 40) .+ 0.5 .* randn(rng, 3, 40)
    plain = fit_gllvm(3 .+ y; family = Normal(), K = 1)
    prow = tidy(plain, 3 .+ y)
    @test !isempty(prow) && all(r -> isfinite(r.std_error) && !haskey(r, :se_reason), prow)
    @test summary(plain, 3 .+ y).se_status === :ok
    @test !haskey(sanity_multi(plain; y = 3 .+ y), :max_se_reason)
end

# convergence_status(fit; y = Y) ran the curvature check on the unpenalised Hessian, which is
# refused for a prior fit and was wrong for a strong prior. It returns the fit's own verdict.
@testset "Gaussian prior-table fit: convergence_status with data returns the verdict" begin
    rng = MersenneTwister(1214)
    Y = 3 .+ randn(rng, 3, 25)
    table(sd) = (; prior = ["normal(0, $sd)"], class = ["fixef"], coef = ["all"],
                 dpar = ["mu"], scale = ["link"])

    for sd in (100.0, 0.5, 0.01)
        fit = fit_gllvm(Y; family = Normal(), K = 0, priors = table(sd))
        @test convergence_status(fit) === :converged
        @test convergence_status(fit; y = Y) === :converged
        # a matrix with the wrong number of traits is still refused
        @test_throws ArgumentError convergence_status(fit; y = Y[1:2, :])
    end

    stopped = fit_gllvm(Y; family = Normal(), K = 0, priors = table(0.5), iterations = 1)
    @test !stopped.converged
    @test convergence_status(stopped) === :not_converged
    @test convergence_status(stopped; y = Y) === :not_converged
end
