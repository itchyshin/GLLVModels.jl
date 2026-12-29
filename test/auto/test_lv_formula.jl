using GLLVModels, Test, DelimitedFiles, Statistics, LinearAlgebra

@testset "Gaussian latent predictor formula" begin
    n = 60
    x = collect(range(2, 4; length=n))
    z = 0.6 .* (x .- 3) .+ sin.(1.8 .* (1:n))
    wide = (unit=string.(1:n), x=x,
            a=0.2 .+ 0.8z .+ 0.15cos.(1.6 .* (1:n)),
            b=-0.1 .- 0.5z .+ 0.13sin.(2.1 .* (1:n)),
            c=0.3 .+ 0.6z .+ 0.19cos.(0.7 .* (1:n)))
    long = (unit=repeat(wide.unit; outer=3), x=repeat(x; outer=3),
            response=repeat(["a","b","c"]; inner=n), value=vcat(wide.a,wide.b,wide.c))
    wf = :(responses(a,b,c) ~ 1 + latent(1 | unit, d=1, unique=false, lv=~x))
    lf = :(value ~ 0 + response + latent(0 + response | unit, d=1, unique=false, lv=~x))
    a = gllvm(wf, wide; unit=:unit)
    b = gllvm(lf, long; unit=:unit, response=:response, se=false)
    @test nobs(a) == nobs(b) == 3n
    @test loglikelihood(a) ≈ loglikelihood(b)
    @test coef(a) ≈ coef(b)
    @test getLV(a) ≈ getLV(b)
    total = extract_ordination(a).scores
    informed = extract_ordination(a; component=:mean).scores
    innovation = extract_ordination(a; component=:innovation).scores
    @test total ≈ informed + innovation
    @test predict(a; format=:native) ≈ predict(b; format=:native)
    @test predict(b).unit == long.unit
    @test predict(b).response == long.response
    @test predict(b; newdata=(unit=["1","never"],response=["a","b"])).est ≈
        [predict(b; format=:native)[1, 1], coef(b)[2]]
    @test predict(b; re_form=:zero).est ≈ repeat(coef(b); inner=n)
    @test haskey(extract_lv_effects(a), :rotation_status)
    result = extract_lv_effects(a; type=:trait_effect)
    @test all(isfinite, result.var"std.error")
    @test result.trait == ["a","b","c"]
    @test extract_lv_effects(a; var"conf.level"=.9) == extract_lv_effects(a; conf_level=.9)
    @test_throws ArgumentError extract_lv_effects(a; var"conf.level"=.9, conf_level=.95)
    skipped = extract_lv_effects(b; type=:trait_effect)
    @test skipped.estimate ≈ result.estimate
    @test all(ismissing, skipped.var"std.error")
    @test all(==("sdreport_skipped_no_lv_se"), skipped.uncertainty_status)
    @test_throws ArgumentError extract_lv_effects(a; method=:profile)
    @test_throws ArgumentError extract_lv_effects(a; level=:unit_obs)
    @test_throws ArgumentError extract_lv_effects(a; conf_level=1)
    @test_throws ArgumentError gllvm(wf, merge(wide,(x=fill(2,n),)); unit=:unit)
    changed_x = copy(long.x)
    changed_x[end] += 1
    @test_throws "constant within" gllvm(lf,merge(long,(x=changed_x,));unit=:unit,response=:response)
    @test_throws ArgumentError gllvm(wf, wide; unit=:misspelled)
    reverse_form = :(responses(c,a,b) ~ 1 + latent(1 | unit, d=1, unique=false, lv=~x))
    reversed = gllvm(reverse_form, wide; unit=:unit)
    @test getLoadings(reversed).rownames == ["c","a","b"]
    @test extract_lv_effects(reversed; type=:trait_effect).trait == ["c","a","b"]
    @test predict(reversed).response == repeat(["c","a","b"]; outer=n)
    @test loglikelihood(reversed) ≈ loglikelihood(a)
    @test predict(reversed; format=:native)[[2,3,1],:] ≈ predict(a; format=:native) atol=1e-5
end

@testset "Default and known Gaussian latent predictor variance" begin
    data, header = readdlm(joinpath(@__DIR__, "..", "..", "docs", "src", "assets",
                                    "gaussian-latent-predictor.csv"), ',', Any; header=true)
    wide = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(data))))
    default = :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,lv=~x))
    added = gllvm(default, wide; unit=:unit)
    @test added.fit.converged
    @test nobs(added) == 180
    @test loglikelihood(added) ≈ -64.6974564792874 atol=1e-8
    @test all(>(0), added.fit.unique_variance)
    @test added.fit.observation_variance ≈ (std(vec(Float64.(data[:,3:end]))) / 1000)^2
    Σ = extract_Sigma(added)
    V = extract_Sigma(added; include_observation=true)
    @test Matrix(V.Sigma - Σ.Sigma) ≈ added.fit.observation_variance*I
    @test extract_Sigma(added;part=:unique).s ≈ added.fit.unique_variance
    @test GLLVModels.VP(added).colnames == ("rr_B","diag_B","residual")
    @test vec(sum(GLLVModels.VP(added); dims=2)) ≈ ones(3)
    @test all(isfinite, extract_lv_effects(added).var"std.error")
    conditional = predict(added; format=:native)
    @test maximum(abs, conditional - permutedims(Float64.(data[:,3:end]))) < 1e-3
    shared_only = coef(added) .+ Matrix(getLoadings(added)) * Matrix(getLV(added))'
    @test maximum(abs, conditional - shared_only) > 0.1
    @test_throws ArgumentError extract_Sigma(added; part=:unique, include_observation=true)
    @test_throws ArgumentError gllvm(default,wide;unit=:unit,known_sigma_eps=0)
    @test_throws ArgumentError gllvm(default,wide;unit=:unit,known_sigma_eps=-1)
    @test_throws ArgumentError gllvm(default,wide;unit=:unit,known_sigma_eps=NaN)
    known = gllvm(default, wide; unit=:unit, known_sigma_eps=.08, se=false)
    @test known.fit.observation_variance ≈ .08^2
    @test all(ismissing, extract_lv_effects(known; type=:trait_effect).var"std.error")
    fixed = gllvm(:(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=false,lv=~x)),
                  wide; unit=:unit, known_sigma_eps=.20)
    @test isempty(fixed.fit.unique_variance)
    @test fixed.fit.observation_variance ≈ .20^2
    @test GLLVModels.VP(fixed).colnames == ("rr_B","residual")
    @test vec(sum(GLLVModels.VP(fixed);dims=2)) ≈ ones(3)
end
