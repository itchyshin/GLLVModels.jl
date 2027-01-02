# refs #780 decision B: Wald confint/vcov refuse non-converged input fits.
using Test, GLLVModels, Random, Distributions

@testset "Wald confint/vcov refuse non-converged fit (refs #780)" begin
    Random.seed!(3)
    Y = rand(Poisson(3), 5, 60)
    fit = fit_poisson_gllvm(Y; K = 1, iterations = 2)
    @test fit.converged == false

    @test_throws ArgumentError confint(fit, Y; method = :wald)
    @test_throws ArgumentError vcov(fit, Y)

    ci_p = confint(fit, Y; method = :profile, parm = "beta[1]")
    @test hasproperty(ci_p, :status)

    ci_b = confint(fit, Y; method = :bootstrap, n_boot = 20, seed = 1)
    @test hasproperty(ci_b, :method)
end

@testset "Gaussian confint/vcov refuse non-converged fit, plain and retained record (refs #1608)" begin
    rng = MersenneTwister(1608)
    p, n = 4, 60
    x = randn(rng, n)
    X = zeros(p, n, p + 1)
    for t in 1:p, s in 1:n
        X[t, s, t] = 1.0
        X[t, s, p + 1] = x[s]
    end
    Y = 0.5 .* reshape(x, 1, n) .+ [0.9, -0.6, 0.5, 0.7] * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    mask = trues(p, n); mask[2, 5] = false
    # The masked fit keeps its data record and takes its own Wald and vcov route.
    for kw in ((;), (; mask = mask))
        stopped = fit_gaussian_gllvm(Y; K = 1, X = X, iterations = 1, kw...)
        @test !stopped.converged
        @test_throws "did not converge" confint(stopped, Y; X = X)
        @test_throws "did not converge" vcov(stopped, Y; X = X)
        ci = confint(stopped, Y; X = X, method = :profile, parm = "sigma_eps")
        @test ci.method === :profile
        @test_throws "did not converge" coef_table(stopped, Y; X = X)
        healthy = fit_gaussian_gllvm(Y; K = 1, X = X, kw...)
        @test healthy.converged
        @test confint(healthy, Y; X = X).pd_hessian
        @test all(isfinite, vcov(healthy, Y; X = X))
    end
end

# `tidy` and `summary` read the Wald table. When it is refused they must keep the estimates:
# an empty result means that the fit has no coefficients.
@testset "tidy and summary keep the estimates of a non-converged fit (refs #1608)" begin
    rng = MersenneTwister(1608)
    p, n = 4, 60
    x = randn(rng, n)
    X = zeros(p, n, p + 1)
    for t in 1:p, s in 1:n
        X[t, s, t] = 1.0
        X[t, s, p + 1] = x[s]
    end
    Y = 0.5 .* reshape(x, 1, n) .+ [0.9, -0.6, 0.5, 0.7] * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    mask = trues(p, n); mask[2, 5] = false
    blank(rows) = all(r -> isnan(r.std_error) && isnan(r.conf_low) && isnan(r.conf_high), rows)
    for kw in ((;), (; mask = mask))
        stopped = fit_gaussian_gllvm(Y; K = 1, X = X, iterations = 1, kw...)
        @test !stopped.converged
        rows = tidy(stopped, Y; X = X, conf_int = true)
        @test [r.term for r in rows] == ["beta[$j]" for j in 1:(p + 1)]
        @test [r.estimate for r in rows] == stopped.pars.β
        @test all(r -> r.effect === :fixed && r.link === :identity, rows)
        @test blank(rows)
        s = summary(stopped, Y; X = X)
        @test isequal(s.fixef, rows)
        @test !s.converged && s.se_status === :sdreport_error
    end
    # Standard deviations are reported on the natural scale, as on a converged fit.
    stopped = fit_gaussian_gllvm(Y; K = 1, X = X, has_diag = true, K_W = 1, iterations = 1)
    @test !stopped.converged
    rows = tidy(stopped, Y; X = X, effects = [:fixed, :ran_pars], conf_int = true)
    sd(name) = [r.estimate for r in rows if startswith(r.term, name)]
    @test length(rows) == (p + 1) + 2p && blank(rows)
    @test sd("sigma_B") ≈ sqrt.(stopped.pars.σ²_B)
    @test sd("sigma_W") ≈ sqrt.(stopped.pars.σ²_W)
    # No fixed effects: still no rows.
    @test isempty(tidy(fit_gaussian_gllvm(Y; K = 1, iterations = 1), Y))
end

# An estimated ν above 1e6 always sets `converged = false`. The Wald route conditions that ν
# out, so these fits keep their intervals (refs #1153). Any other failed Student-t fit is refused.
@testset "Student-t at the Gaussian limit of ν is not refused (refs #1608)" begin
    rng = MersenneTwister(1608)
    Y = [0.8, -0.5, 0.6, 0.4] * randn(rng, 1, 120) .+ 0.6 .* randn(rng, 4, 120)
    fit = fit_studentt_gllvm(Y; K = 1, nu = nothing, disp_group = :species)
    @test fit.nu_boundary && !fit.converged && fit.limit_only
    ci = confint(fit, Y; parm = "beta")
    @test length(ci.se) == 4 && all(isfinite, ci.se)
    V = vcov(fit, Y; parm = "beta")
    @test sqrt.([V[i, i] for i in 1:4]) ≈ ci.se
    # `select_lv` reports `false` for such a rank, not `missing`: its interval table exists.
    @test GLLVModels._lv_pd_hessian(fit, Y, (;)) === false
    for nu in (nothing, 5.0)
        stopped = fit_studentt_gllvm(Y; K = 1, nu = nu, disp_group = :species, iterations = 1)
        @test !stopped.nu_boundary && !stopped.converged
        @test_throws "did not converge" confint(stopped, Y)
        @test_throws "did not converge" vcov(stopped, Y)
        @test ismissing(GLLVModels._lv_pd_hessian(stopped, Y, (;)))
    end
    # At the limit AND stopped at the iteration limit: a second fault, so refused.
    capped = fit_studentt_gllvm(Y; K = 1, nu = nothing, disp_group = :species,
                                iterations = (2 * fit.iterations) ÷ 3)
    @test capped.nu_boundary && !capped.converged && !capped.limit_only
    @test_throws "did not converge" confint(capped, Y)
    @test_throws "did not converge" vcov(capped, Y)
end
