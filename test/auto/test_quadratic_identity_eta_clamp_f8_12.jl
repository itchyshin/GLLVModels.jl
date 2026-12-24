# fit_quadratic_gllvm under an identity link: the per-site mode search and the site
# Laplace value clamped the linear predictor to [-30, 30] whatever the link. Under the
# identity link the linear predictor is the mean, so every cell with a mean above 30 was
# scored against a mean of 30: on main the fit below returned converged = true at a
# log-likelihood of -17140 (the log-link fit of the same data reaches -2667).
# The three sites now use the link-aware clamp (#1154).
using Test, Random, LinearAlgebra
using GLLVModels
using Distributions: Poisson, logpdf

@testset "quadratic GLLVM, identity link, means above 30 (f8-12)" begin
    G = GLLVModels
    idl = G.IdentityLink()

    @testset "site value with zero loading and zero curvature (closed form)" begin
        L0 = zeros(1, 1)
        for m in (20.0, 70.0, 500.0)
            y = [m + 2.0]
            v = G.quadratic_loglik_site(Poisson(), y, [1], L0, L0, [m], idl)
            @test v ≈ logpdf(Poisson(m), Int(y[1])) atol = 1e-8
        end
        # Log link keeps the overflow cap.
        @test G.quadratic_loglik_site(Poisson(), [3.0], [1], L0, L0, [1.2], G.LogLink()) ≈
              logpdf(Poisson(exp(1.2)), 3) atol = 1e-8
    end

    @testset "fit, means 60 to 80" begin
        rng = MersenneTwister(7)
        p, n = 5, 150
        z = randn(rng, n)
        lam = [3.0, -2.0, 2.5, 1.5, -3.0]
        d = [-1.0, -0.5, -1.5, -0.8, -1.2]
        beta = [60.0, 65.0, 70.0, 75.0, 80.0]
        mu = [beta[t] + lam[t] * z[s] + d[t] * z[s]^2 for t in 1:p, s in 1:n]
        Y = [float(rand(rng, Poisson(mu[t, s]))) for t in 1:p, s in 1:n]
        fid = fit_quadratic_gllvm(Y; family = Poisson(), K = 1, link = idl)
        flog = fit_quadratic_gllvm(Y; family = Poisson(), K = 1)
        @test isfinite(fid.loglik)
        @test fid.converged
        # The truth is quadratic on the mean scale, so the identity-link fit cannot be
        # far below the log-link fit of the same data (main: 14000 below).
        @test fid.loglik > flog.loglik - 5.0
        @test maximum(abs.(fid.β .- beta)) < 3.0
        # predict on the response scale is the linear predictor itself.
        @test predict(fid, Y) == predict(fid, Y; type = :link) ||
              maximum(predict(fid, Y; type = :link)) > 30.0
    end
end
