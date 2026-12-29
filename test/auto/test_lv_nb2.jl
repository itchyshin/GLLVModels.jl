using GLLVModels, Test, DelimitedFiles, LinearAlgebra

@testset "NB2 latent predictor formulas" begin
    table, header = readdlm(joinpath(@__DIR__, "..", "..", "docs", "src", "assets",
                                   "nb2-latent-predictor.csv"), ',', Any; header=true)
    wide = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(table))))
    n = length(wide.unit)
    long = (unit=reverse(repeat(wide.unit; outer=4)),
            response=reverse(repeat(["a", "b", "c", "d"]; inner=n)),
            x=reverse(repeat(wide.x; outer=4)), value=reverse(vcat(wide.a, wide.b, wide.c, wide.d)))
    forms = (:(responses(a,b,c,d) ~ 1 + latent(1|unit, d=1, lv=~x)),
             :(value ~ 0 + response + latent(0+response|unit, d=1, lv=~x)))
    a = gllvm(forms[1], wide; unit=:unit, family=nbinom2())
    b = gllvm(forms[2], long; unit=:unit, response=:response, family=nbinom2(), se=false)
    @test a.fit.converged && b.fit.converged
    @test nobs(a) == nobs(b) == 4n
    @test loglikelihood(a) ≈ -7319.41531863165 atol=2e-6 rtol=0
    @test loglikelihood(a) ≈ loglikelihood(b) atol=2e-6 rtol=0
    @test all(>(0), a.fit.unique_sd)
    @test maximum(abs, log.(a.fit.sizes ./ [0.85, 1.05, 1.6, 0.65])) < 0.5
    @test a.response_names == ["a", "b", "c", "d"]
    @test maximum(abs, a.fit.sizes - b.fit.sizes) < 2e-4
    effects = extract_lv_effects(a; type=:trait_effect)
    @test effects.trait == a.response_names
    @test maximum(abs, effects.estimate - [0.65, -0.55, 0.55, 0.65]) < 0.2
    @test all(isfinite, effects.var"std.error")
    @test all(ismissing, extract_lv_effects(b).var"std.error")
    @test predict(a).est ≈ log.(fitted(a))
    @test predict(a; type=:response).est ≈ fitted(a)
    @test predict(b).response == long.response
    fitted_covariance = extract_Sigma(a; link_residual=:none).Sigma
    measured_covariance = extract_Sigma(a).Sigma
    @test fitted_covariance.rownames == measured_covariance.rownames == a.response_names
    @test Matrix(measured_covariance)-Matrix(fitted_covariance) ≈ Diagonal(GLLVModels.trigamma.(a.fit.sizes))
    @test GLLVModels.VP(a).colnames == ("rr_B", "diag_B")
    @test_throws ArgumentError gllvm(forms[1], wide; unit=:unit, family=nbinom2(), disp_group=[:a,:a,:b,:b])
    @test_throws ArgumentError gllvm(forms[1], wide; unit=:unit, family=nbinom2(), weights=ones(n))
    @test_throws ArgumentError gllvm(forms[1], wide; unit=:unit, family=nbinom2(), known_sigma_eps=.1)
    @test_throws ArgumentError gllvm(forms[1], merge(wide, (a=wide.a .+ .5,)); unit=:unit, family=nbinom2())
end
