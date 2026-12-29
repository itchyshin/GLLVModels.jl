# julia --project tools/r_oracle/lv_formula.jl fixture.csv pin-dir [candidate-dir ...]
using DelimitedFiles, GLLVModels, Test

function read_columns(path, sep)
    rows, header = readdlm(path, sep, Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(rows))))
end

data, oracles... = ARGS
wide = read_columns(data, ',')
groups = repeat(["early", "late", "late", "early"]; outer=length(wide.unit) ÷ 4)
wide = merge(wide, (; group=groups))
n = length(wide.unit)
long = (; unit=repeat(wide.unit; outer=3), response=repeat(["a","b","c"]; inner=n),
        x=repeat(wide.x; outer=3), group=repeat(wide.group; outer=3),
        value=vcat(wide.a,wide.b,wide.c))

@testset "Gaussian latent predictors in ordinary formulas" begin
    for dir in oracles, scenario in (:numeric, :factor, :reordered), layout in (:wide, :long)
        scenario === :reordered && layout === :long && continue
        @testset "$scenario $layout $dir" begin
            design = scenario === :factor ? :(~x + group) : :(~x)
            formula = scenario === :reordered ?
                :(responses(c,a,b) ~ 1 + latent(1|unit,d=1,unique=false,lv=~x)) :
                layout === :wide ?
                :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=false,lv=$design)) :
                :(value ~ 0 + response + latent(0+response|unit,d=1,unique=false,lv=$design))
            dataset = layout === :wide ? wide : long
            fit = gllvm(formula, dataset; unit=:unit)
            load(name) = read_columns(joinpath(dir, "$scenario-$layout-$name.tsv"), '\t')
            ref = load("fit")
            @test nobs(fit) == only(ref.count)
            @test loglikelihood(fit) ≈ only(ref.loglik) atol=5e-8 rtol=0
            for target in (:axis, :response)
                effect = target === :axis ? extract_lv_effects(fit) :
                    extract_lv_effects(fit; type=:trait_effect, conf_level=.90)
                want = load(target)
                @test keys(effect) == keys(want)
                for name in (:estimate, Symbol("std.error"), :lower, :upper)
                    @test effect[name] ≈ Float64.(want[name]) atol=2e-5 rtol=0
                end
                for name in setdiff(keys(effect), (:estimate, Symbol("std.error"), :lower, :upper))
                    @test effect[name] == want[name]
                end
            end
            ids = Dict(u => i for (i,u) in enumerate(fit.units))
            for component in (:total, :mean, :innovation)
                want = load(component)
                score = extract_ordination(fit; component).scores
                @test vec(score[[ids[u] for u in want.unit], :]) ≈ want.LV1 atol=2e-5 rtol=0
            end
            for (mode, re_form) in ((:conditional,:all), (:intercept,:zero))
                expect = load(mode)
                got = predict(fit; re_form)
                idx = Dict((u,r) => i for (i,(u,r)) in enumerate(zip(got.unit,got.response)))
                @test Set(zip(got.unit,got.response)) == Set(zip(expect.unit,expect.response))
                @test got.est[[idx[k] for k in zip(expect.unit,expect.response)]] ≈
                    expect.est atol=2e-5 rtol=0
            end
            if scenario === :numeric && layout === :long
                want = load("fresh")
                got = predict(fit; newdata=(unit=want.unit, response=want.response, x=fill(6.0,6)))
                @test got.unit == want.unit
                @test got.response == want.response
                @test got.est ≈ want.est atol=2e-5 rtol=0
                skipped = gllvm(formula, dataset; unit=:unit, se=false)
                want_skipped = load("skipped")
                got_skipped = extract_lv_effects(skipped)
                @test got_skipped.estimate ≈ want_skipped.estimate atol=2e-5 rtol=0
                @test got_skipped.uncertainty_status == want_skipped.uncertainty_status
                @test all(ismissing, got_skipped.var"std.error")
            end
        end
    end
end
