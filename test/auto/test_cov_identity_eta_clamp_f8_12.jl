# fit_gllvm_cov under an identity link: the per-site Laplace kernel of covariates.jl
# clamped the linear predictor to [-30, 30] whatever the link. Under the identity link
# eta IS the mean, so a trait with a mean above 30 was scored against a mean of 30.
# The kernel now uses the link-aware clamp (#1154), as the generic Laplace core does.
#
# These are kernel checks with a zero loading, where the site marginal has a closed
# form (the latent integrates to 1, so the marginal is the plain log-density at the
# mean). A full identity-link fit also needs the same change in the line-search helper
# `_laplace_mode_logpost` of src/families/laplace.jl (draft PR #1881).
using Test
using GLLVModels
using Distributions: Gamma, Poisson, logpdf

@testset "covariates.jl kernel, identity link, mean above 30 (f8-12)" begin
    G = GLLVModels
    idl = G.IdentityLink()
    L0 = zeros(1, 1)
    a = 20.0
    for m in (20.0, 70.0, 500.0)
        y = [m + 2.0]
        v = G._laplace_site_off(Gamma(a, 1.0), y, [1], L0, [m], idl)
        @test v ≈ logpdf(Gamma(a, m / a), y[1]) atol = 1e-8
        vp = G._laplace_site_off(Poisson(), y, [1], L0, [m], idl)
        @test vp ≈ logpdf(Poisson(m), Int(y[1])) atol = 1e-8
        # The differentiable twin used by the analytic gradient reads the same mean.
        vd = G._cov_site_diffable([Poisson()], y, [1], L0, [m], idl, [0.0],
                                  (t, μ, me, η) -> G._glm_weight(Poisson(), μ, 1, me))
        @test vd ≈ logpdf(Poisson(m), Int(y[1])) atol = 1e-8
    end
    # The mode search itself: the score at z = 0 must be the score at the true mean,
    # so a site sitting exactly at its mean has its mode at 0 and is certified.
    z, ok = G._laplace_mode_off_conv(Poisson(), [70.0, 80.0], [1, 1], reshape([1.0, 1.0], 2, 1),
                                     [70.0, 80.0], idl)
    @test ok
    @test abs(z[1]) < 1e-8
    # Log and logit links keep their overflow cap.
    @test G._clamp_eta(G.LogLink(), 70.0) == 30.0
    @test G._laplace_site_off(Poisson(), [3.0], [1], L0, [1.2], G.LogLink()) ≈
          logpdf(Poisson(exp(1.2)), 3) atol = 1e-8
end
