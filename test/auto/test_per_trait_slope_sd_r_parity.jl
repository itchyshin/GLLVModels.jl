# fit_per_trait_random_slope_gaussian and its slope_sd_ci against gllvmTMB 0.9.3:
#   gllvmTMB(value ~ 0 + trait + unique(0 + trait + (0 + trait):x | unit), unit = "unit")
# Generator and recorded numbers: test/fixtures/per_trait_slope_sd/.
# Comparator: |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).
using GLLVModels, Test, TOML, DelimitedFiles

@testset "per-trait random slopes vs gllvmTMB" begin
    dir = joinpath(@__DIR__, "..", "fixtures", "per_trait_slope_sd")
    near(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
    r = TOML.parsefile(joinpath(dir, "per_trait_slope_sd.toml"))
    D = readdlm(joinpath(dir, "per_trait_slope_sd.csv"), ',', Float64; skipstart = 1)
    unit, x, Y = Int.(D[:, 1]), D[:, 2], permutedims(D[:, 3:5])
    fit = fit_per_trait_random_slope_gaussian(Y, unit, [ones(length(x)) x])
    @test fit.converged
    @test abs(fit.loglik - r["loglik"]) <= 1e-6
    @test all(near.(fit.intercepts, r["b_fix"]))
    @test near(fit.sigma_eps, r["sigma_eps"])
    # Rows and gllvmTMB's parameters share one order: intercept then slope, trait by trait.
    ci = slope_sd_ci(fit; scale = :log)
    @test [c.term for c in ci] == repeat(["intercept", "slope"], 3)
    @test all(near.([c.estimate for c in ci], r["theta"]))
    @test all(near.([c.se_transformed for c in ci], r["se_theta"]))
end
