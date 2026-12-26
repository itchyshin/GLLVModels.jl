# The parametric-bootstrap simulators of five identity-link-capable fit types in
# src/confint_family.jl (Gamma, GP-1, Tweedie, Exponential, random row effect) passed the
# linear predictor through the link-blind `_clamp_eta(η)`, which caps it at ±30. Under the
# identity link the predictor is the mean, so `confint(fit, Y; method = :bootstrap)` drew
# every trait whose mean is above 30 from a mean of 30. The link-aware clamp (#1154)
# leaves identity-link predictors alone.
using Test, GLLVModels, Random, Statistics, Distributions

@testset "bootstrap simulators: identity-link mean above 30 is not capped (f8-24)" begin
    p, n = 4, 600
    β = [80.0, 60.0, 12.0, 45.0]          # three traits beyond the old cap, one inside it
    Λ = reshape([0.5, -0.4, 0.3, 0.2], p, 1)
    idl = IdentityLink()
    Y0 = ones(p, n)                        # only its size is used by the simulators
    rowmeans(fit) = vec(mean(GLLVModels._family_ci(fit, Y0).simulate(MersenneTwister(1)); dims = 2))

    # Fits are built directly at known identity-link parameters, so this test does not
    # depend on any fitter.
    gam = GLLVModels.GammaFit(β, Λ, 20.0, idl, 0.0, true, 0, nothing, Float64[], :observed, nothing)
    @test maximum(abs.(rowmeans(gam) .- β)) < 2.0

    gp1 = GLLVModels.GP1Fit(β, Λ, 0.01, idl, 0.0, true, 0, :observed, nothing)
    @test maximum(abs.(rowmeans(gp1) .- β)) < 2.5

    tw = GLLVModels.TweedieFit(β, Λ, 0.5, 1.5, idl, 0.0, true, 0, :observed)
    @test maximum(abs.(rowmeans(tw) .- β)) < 2.0

    ex = GLLVModels.ExponentialFit(β, Λ, idl, 0.0, true, 0, :observed, nothing)
    @test maximum(abs.(rowmeans(ex) .- β) ./ β) < 0.2      # exponential: sd = mean

    rr = GLLVModels.RowRandomFit(Poisson(), β, Λ, 0.3, NaN, idl, 0.0, true, 0)
    @test maximum(abs.(rowmeans(rr) .- β)) < 2.0

    # Log link: the ±30 overflow guard is unchanged (η = 31 is still drawn at exp(30)).
    hi = GLLVModels.GammaFit([31.0, 1.0], zeros(2, 1), 20.0, LogLink(), 0.0, true, 0, nothing,
                             Float64[], :observed, nothing)
    lo = GLLVModels.GammaFit([30.0, 1.0], zeros(2, 1), 20.0, LogLink(), 0.0, true, 0, nothing,
                             Float64[], :observed, nothing)
    @test GLLVModels._family_ci(hi, ones(2, 5)).simulate(MersenneTwister(2)) ==
          GLLVModels._family_ci(lo, ones(2, 5)).simulate(MersenneTwister(2))
end
