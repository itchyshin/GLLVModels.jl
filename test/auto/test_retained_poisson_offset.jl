using GLLVModels, Test, Random, LinearAlgebra
using Distributions: Poisson, cdf

@testset "Retained Poisson exposures through ordinary table formulas" begin
    rng = MersenneTwister(64)
    unit = collect(1:16)
    exposure = 0.4 .* sin.(unit)
    counts = rand.(Ref(rng), Poisson.(exp.([0.7, 1.1] .+ exposure')))
    wide = (; unit, a=counts[1, :], b=counts[2, :], exposure)
    long = (; unit=reverse(repeat(unit; inner=2)), response=reverse(repeat(["a", "b"], length(unit))),
             value=reverse(vec(counts)), exposure=reverse(repeat(exposure; inner=2)))
    fw = gllvm(:(responses(a, b) ~ 1), wide; unit=:unit, family=Poisson(),
               keep_data=true, offset=:exposure)
    fl = gllvm(@formula(value ~ 1), long; unit=:unit, response=:response, family=Poisson(),
               keep_data=true, K=0, offset=:exposure)
    baseline = fit_gllvm(counts; family=Poisson(), K=0, offset=reshape(exposure, 1, :))

    for fit in (fw, fl)
        @test nobs(fit) == length(counts)
        @test loglikelihood(fit) == loglikelihood(baseline)
        @test coef(fit) == coef(baseline)
        @test predict(fit; type=:link) ≈ coef(fit) .+ exposure'
        @test predict(fit; type=:link, re_form=:zero) == predict(fit; type=:link)
        @test fitted(fit) ≈ exp.(coef(fit) .+ exposure')
        @test vcov(fit) ≈ vcov(baseline, counts; parm="beta", offset=reshape(exposure, 1, :))
        @test predict(fit; se_fit=true, type=:link).se_fit ≈ repeat(sqrt.(diag(vcov(fit))), 1, length(unit))
        @test summary(fit; rule=:gllvmtmb).header.nobs == length(counts)
        @test size(GLLVModels.modelmatrix(fit)) == (length(counts), 2)

        grid = (; unit=[16, 2, 2, 400], response=["a", "b", "b", "b"],
                exposure=[0.2, 0.3, 0.8, 0.7])
        expected = coef(fit)[[1, 2, 2, 2]] .+ grid.exposure
        prediction = predict(fit, grid; type=:link, format=:r_table)
        @test prediction.unit == grid.unit
        @test prediction.exposure == grid.exposure
        @test prediction.est ≈ expected
        bare = (; grid.unit, grid.response)
        @test predict(fit, bare; type=:link, format=:r_vector, offset=grid.exposure) ≈ expected
        @test predict(fit, bare; format=:r_vector, offset=0.2) ≈ exp.(coef(fit)[[1, 2, 2, 2]] .+ 0.2)
        @test_throws ArgumentError predict(fit, bare)
        @test_throws DimensionMismatch predict(fit, bare; offset=[0.2])
        @test_throws ArgumentError predict(fit, bare; offset=[0.0, 0.2, Inf, 0.5])
        @test_throws ArgumentError predict(fit; offset=1)
        @test_throws ArgumentError simulate(fit; newdata=bare, seed=7)
        @test simulate(fit; newdata=grid, seed=7, nsim=3) ==
              simulate(fit; newdata=bare, seed=7, nsim=3, offset=grid.exposure)

        diag_table = diagnostic_table(residuals(fit; type=:randomized_quantile, scale=:uniform, seed=8))
        flat_means = vec(predict(fit))
        means = fit === fw ? flat_means : reverse(flat_means)
        @test diag_table.cdf_upper ≈ [cdf(Poisson(μ), y) for (μ, y) in zip(means, diag_table.observed)]
        @test all(isfinite, diag_table.residual)
    end
    @test GLLVModels.modelframe(fw).exposure == repeat(exposure; inner=2)
    @test GLLVModels.modelframe(fl).exposure == long.exposure
    numeric = gllvm(:(responses(a, b) ~ 1), wide; unit=:unit, family=Poisson(),
                    keep_data=true, offset=reshape(exposure, 1, :))
    @test loglikelihood(numeric) == loglikelihood(fw)
    @test_throws ArgumentError predict(numeric, (; unit=[1], response=["a"]))
    @test predict(numeric, (; unit=[1], response=["a"]); format=:r_vector, offset=0.3) ≈
          [exp(coef(fw)[1] + 0.3)]
end
