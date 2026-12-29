using GLLVModels, Test, DelimitedFiles, Statistics, LinearAlgebra, Distributions

@testset "Poisson latent predictor formulas" begin
    d, h = readdlm(joinpath(@__DIR__, "..", "..", "docs","src","assets",
                           "poisson-latent-predictor.csv"), ',', Any; header=true)
    wide = NamedTuple{Tuple(Symbol.(vec(h)))}(Tuple(collect.(eachcol(d))))
    n = length(wide.unit)
    long = (unit=reverse(repeat(wide.unit; outer=3)),
            response=reverse(repeat(["a","b","c"]; inner=n)),
            x=reverse(repeat(wide.x; outer=3)),
            value=reverse(vcat(wide.a,wide.b,wide.c)))
    wf = :(responses(a,b,c) ~ 1 + latent(1|unit, d=1, lv=~x))
    lf = :(value ~ 0 + response + latent(0+response|unit, d=1, lv=~x))
    a = gllvm(wf,wide; unit=:unit,family=Poisson())
    b = gllvm(lf,long; unit=:unit,response=:response,family=Poisson(),se=false)
    @test a.fit.converged
    @test nobs(a) == nobs(b) == 3n
    @test loglikelihood(a) ≈ -832.914159781967 atol=1e-7
    @test loglikelihood(b) ≈ loglikelihood(a)
    @test all(>(0),a.fit.unique_sd)
    @test extract_lv_effects(a).estimate ≈ extract_lv_effects(b).estimate
    @test all(isfinite,extract_lv_effects(a).var"std.error")
    @test all(ismissing,extract_lv_effects(b).var"std.error")
    @test getLV(a) ≈ getLV(b)
    @test getLV(a) ≈ extract_ordination(a;component=:mean).scores +
                     extract_ordination(a;component=:innovation).scores
    @test predict(a).est ≈ log.(fitted(a))
    @test predict(a;type=:response).est ≈ fitted(a)
    @test predict(b).response == long.response
    @test predict(a;format=:native) ≈ predict(b;format=:native)
    @test predict(a;re_form=:zero,format=:native) ≈ repeat(coef(a);outer=(1,n))
    @test predict(a;type=:response,newdata=(unit=["u001","new"],response=["a","b"])).est ≈
        [exp(predict(a;format=:native)[1,1]),exp(coef(a)[2])]
    @test GLLVModels.VP(a).colnames == ("rr_B","diag_B")
    Σ = extract_Sigma(a;link_residual=:none).Sigma
    S = extract_Sigma(a).Sigma
    μ = vec(mean(predict(a;type=:response,format=:native);dims=2))
    @test Matrix(S)-Matrix(Σ) ≈ Diagonal(log1p.(1 ./ μ))
    shared = gllvm(:(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=false,lv=~x)),
                   wide;unit=:unit,family=Poisson())
    @test isempty(shared.fit.unique_sd)
    @test GLLVModels.VP(shared).colnames == ("rr_B",)
    @test_throws ArgumentError gllvm(wf,merge(wide,(a=Float64.(wide.a).+.5,));unit=:unit,family=Poisson())
    @test_throws ArgumentError gllvm(wf,wide;unit=:unit,family=Poisson(),known_sigma_eps=.1)
    @test_throws ArgumentError gllvm(wf,wide;unit=:unit,family=Poisson(),weights=ones(n))
end
