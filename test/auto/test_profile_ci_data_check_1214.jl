using GLLVModels, Test, Random, LinearAlgebra, Logging

# profile_ci must be given the data the fit was made on. Before the check, data of
# the wrong shape or a missing Σ_phy returned (NaN, NaN, :failed) with no message,
# and a different y of the right shape could return a wrong interval labelled
# :profile with no warning.
@testset "profile_ci refuses data that are not the fit's data" begin
    rng = MersenneTwister(1214)
    p, n = 5, 80
    Λ = reshape([1.0, 0.8, -0.6, 0.5, 0.3], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)

    ok = profile_ci(fit, "sigma_eps"; y = y)
    @test ok.method === :profile
    @test ok.lower < fit.pars.σ_eps < ok.upper

    # wrong number of rows, and the transpose
    e = try profile_ci(fit, "sigma_eps"; y = y[1:4, :]) catch err; err end
    @test e isa ArgumentError
    @test occursin("rows", e.msg)
    @test_throws ArgumentError profile_ci(fit, 1; y = collect(transpose(y)))

    # right shape, different data that score below the fit's own log-likelihood at
    # the fitted parameters (the direction nothing else reports): a shifted y, a
    # rescaled y
    e = try profile_ci(fit, "sigma_eps"; y = y .+ 1.0) catch err; err end
    @test e isa ArgumentError
    @test occursin("not the data the fit was made on", e.msg)
    @test_throws ArgumentError profile_ci(fit, "Lambda_B[2,1]"; y = y .* 3.0)
    # data that score above it are left to the negative-deviance warning (#1185)
    @test_logs (:warn, r"profile_ci: .*not the maximum") match_mode = :any begin
        profile_ci(fit, "sigma_eps"; y = y[:, 1:40])
    end

    # the confint route reaches the same check
    @test_throws ArgumentError confint(fit, y .+ 1.0; parm = "sigma_eps", method = :profile)

    # phylogenetic fit: Σ_phy missing, or of the wrong size
    A = randn(rng, p, p)
    Σ = A * A' ./ p + I
    d = sqrt.(diag(Σ))
    Σ = Σ ./ (d * d')
    yp = y .+ 0.8 .* (cholesky(Symmetric(Σ)).L * randn(rng, p))
    fp = fit_gaussian_gllvm(yp; K = 1, has_phy_unique = true, Σ_phy = Σ)
    e = try profile_ci(fp, "sigma_eps"; y = yp) catch err; err end
    @test e isa ArgumentError
    @test occursin("Σ_phy", e.msg)
    @test_throws ArgumentError profile_ci(fp, "sigma_eps"; y = yp, Σ_phy = Σ[1:4, 1:4])
    okp = profile_ci(fp, "sigma_eps"; y = yp, Σ_phy = Σ)
    @test okp.method === :profile
    @test okp.lower < fp.pars.σ_eps < okp.upper

    # a covariate fit with its own X still profiles; another X is refused
    X = randn(rng, p, n, 2)
    yx = y .+ 0.7 .* X[:, :, 1] .- 0.4 .* X[:, :, 2]
    fx = fit_gaussian_gllvm(yx; K = 1, X = X)
    okx = profile_ci(fx, "beta[1]"; y = yx, X = X)
    @test okx.method === :profile
    @test okx.lower < fx.pars.β[1] < okx.upper
    @test_throws ArgumentError profile_ci(fx, "beta[1]"; y = yx, X = X .+ 0.5)
    @test_throws ArgumentError profile_ci(fx, "beta[1]"; y = yx, X = X[:, 1:40, :])

    # an intercept-design fit (no caller X) is unaffected
    fi = fit_gllvm(y; family = GLLVModels.Normal(), K = 1)
    oki = profile_ci(fi, "sigma_eps"; y = y)
    @test oki.method === :profile
end
