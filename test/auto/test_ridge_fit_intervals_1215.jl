using GLLVModels, Test, Random

# A Gaussian fit made with a finite loading_ridge is a penalised (MAP) estimate. On main the fit
# kept no record of the ridge, so confint took the unpenalised Hessian at the penalised estimate
# and reported pd_hessian = true, and profile / bootstrap refits dropped the ridge.
@testset "Gaussian loading_ridge fit: intervals refused, ridge recorded" begin
    rng = MersenneTwister(1215)
    p, n = 5, 120
    Λ0 = reshape([0.9, 0.7, 0.5, 0.8, 0.6], p, 1)
    y = Λ0 * randn(rng, 1, n) .+ 0.6 .* randn(rng, p, n)

    fit = fit_gaussian_gllvm(y; K = 1, loading_ridge = 0.3)
    @test fit.pars.loading_ridge == 0.3

    calls = (
        () -> confint(fit, y),
        () -> confint(fit; y = y),
        () -> confint(fit, y; method = :profile, parm = "sigma_eps"),
        () -> confint(fit, y; method = :bootstrap, n_boot = 8),
        () -> vcov(fit, y),
        () -> profile_ci(fit, "sigma_eps"; y = y),
        () -> tmbprofile_wrapper(fit, 1; y = y),
        () -> bootstrap_ci(fit; y = y, n_boot = 8),
        () -> GLLVModels.bootstrap_ci_derived(fit, ft -> ft.pars.σ_eps; y = y, n_boot = 8),
        () -> GLLVModels.profile_ci_derived(fit, θ -> θ[1]; y = y),
    )
    for f in calls
        e = try f() catch err; err end
        @test e isa ArgumentError
        @test e isa ArgumentError && occursin("loading_ridge", e.msg)
    end

    # the same data without a ridge give intervals as before
    plain = fit_gaussian_gllvm(y; K = 1)
    @test !haskey(plain.pars, :loading_ridge) || plain.pars.loading_ridge == Inf
    c = confint(plain, y)
    @test c.pd_hessian && all(isfinite, c.lower) && all(isfinite, c.upper)
    @test profile_ci(plain, "sigma_eps"; y = y).method === :profile
    inf = fit_gaussian_gllvm(y; K = 1, loading_ridge = Inf)
    @test confint(inf, y).pd_hessian
end
