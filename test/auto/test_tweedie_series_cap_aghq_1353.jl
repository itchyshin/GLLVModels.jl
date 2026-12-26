# The Tweedie normalising series at small dispersion, in both routines (refs #1177, #1353):
# `_tweedie_logA` (the density and the Laplace fitters) and `_tweedie_logA_ad` (the ForwardDiff
# copy of the AGHQ fitter). At p = 3/2 the density has a closed form in a Bessel function.
using Test, GLLVModels
using ForwardDiff
using SpecialFunctions: besselix

const _GTsc = GLLVModels

@testset "Tweedie series at small dispersion: both routines (#1177)" begin
    # log a(y, φ, 3/2) = log(√x I₁(2√x) / y), x = 4y/φ²
    closed(y, φ) = (x = 4y / φ^2; 0.5 * log(x) + 2sqrt(x) + log(besselix(1, 2sqrt(x))) - log(y))
    for (y, φ) in ((2.0, 1e-4), (2.0, 1e-6), (2.0, 1e-7), (8.0, 1e-7), (0.5, 1e-7))
        # log a is near 4√y/φ, up to 1e8 here, so 1e-6 is about 1e-14 relative
        @test _GTsc._tweedie_logA(y, φ, 1.5) ≈ closed(y, φ) atol = 1e-6
        @test _GTsc._tweedie_logA_ad(y, φ, 1.5) ≈ closed(y, φ) atol = 1e-6
    end
    for (y, φ, p) in ((0.57, 1.5e-6, 1.9496), (1.2, 3e-7, 1.2936), (2.0, 0.5, 1.4))
        @test _GTsc._tweedie_logA_ad(y, φ, p) ≈ _GTsc._tweedie_logA(y, φ, p) rtol = 1e-13 atol = 1e-8
    end
    # the derivative in log φ, on the same window, against the closed form's
    d(f, φ) = ForwardDiff.derivative(l -> f(exp(l)), log(φ))
    h = 1e-3; φ0 = 1e-7
    fd = (closed(2.0, φ0 * exp(h)) - closed(2.0, φ0 * exp(-h))) / (2h)
    @test d(φ -> _GTsc._tweedie_logA_ad(2.0, φ, 1.5), φ0) ≈ fd rtol = 1e-5
    # ordinary dispersion keeps the old cap
    @test _GTsc._tweedie_series_cap(1) == 5000
    @test _GTsc._tweedie_series_cap(240_000) == 5000
    @test _GTsc._tweedie_series_cap(10^12) == 400_000
end
