# julia --project tools/r_oracle/lv_unique.jl gaussian-latent-predictor.csv output-dir [...]
using DelimitedFiles, GLLVModels, Test

function read_lvu(path, sep)
    data, header = readdlm(path, sep, Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(data))))
end

fixture, outputs... = ARGS
wide = read_lvu(fixture, ',')

@testset "Fixed observation variance for Gaussian latent predictors" begin
    for out in outputs, case in (:default, :explicit, :known, :fixed, :boundary22, :boundary40, :rank2),
        layout in (:wide, :long)
        @testset "$case $layout" begin
            rank_two = case === :rank2
            boundary = case in (:boundary22, :boundary40)
            data = rank_two ? read_lvu(joinpath(out,"rank-two-data.tsv"), '\t') : wide
            labels = rank_two ? (:a,:b,:c,:d,:e,:f) : (:a,:b,:c)
            declared = rank_two ? labels : (:c,:a,:b)
            n = length(data.unit)
            long = (unit=reverse(repeat(data.unit; outer=length(labels))),
                    response=reverse(repeat(string.(collect(labels)); inner=n)),
                    x=reverse(repeat(data.x; outer=length(labels))),
                    value=reverse(vcat((data[key] for key in labels)...)))
            args = case in (:explicit, :known, :fixed) ?
                   (Expr(:kw, :unique, case !== :fixed),) : ()
            lhs = layout === :wide ? Expr(:call, :responses, declared...) : :value
            fixed = layout === :wide ? (1,) : (0, :response)
            term_lhs = layout === :wide ? 1 : :(0+response)
            latent = Expr(:call, :latent, Expr(:call, :|, term_lhs, :unit),
                          Expr(:kw, :d, rank_two ? 2 : 1), Expr(:kw,:lv,:(~x)), args...)
            formula = Expr(:call, :~, lhs, Expr(:call, :+, fixed..., latent))
            kwargs = case === :known ? (;known_sigma_eps=.08) :
                     case === :fixed ? (;known_sigma_eps=.20) :
                     case === :boundary22 ? (;known_sigma_eps=.22) :
                     case === :boundary40 ? (;known_sigma_eps=.40) : (;)
            model = gllvm(formula, layout === :wide ? data : long; unit=:unit, kwargs...)
            load(field) = read_lvu(joinpath(out, "$case-$layout-$field.tsv"), '\t')
            ref = load(:fit)
            @test model.fit.converged
            @test nobs(model) == only(ref.count)
            # At a binding diagonal floor R stops with a tiny positive
            # variance, so its optimum is slightly below the limiting value.
            @test loglikelihood(model) ≈ only(ref.loglik) atol=(boundary ? 3e-8 : 1e-8) rtol=0
            @test sqrt(model.fit.observation_variance) ≈ only(ref.sigma) atol=1e-14 rtol=0
            for (field, result) in ((:axis, extract_lv_effects(model)),
                                    (:effects, extract_lv_effects(model; type=:trait_effect, conf_level=.9)))
                expected = load(field)
                @test keys(result) == keys(expected)
                for key in keys(expected)
                    if key in (:estimate, Symbol("std.error"), :lower, :upper)
                        @test maximum(abs, result[key] - Float64.(expected[key])) < 2e-5
                    else
                        @test result[key] == expected[key]
                    end
                end
            end
            for part in (:shared, :total)
                ref_matrix = load("sigma-$part")
                Σ = extract_Sigma(model; part).Sigma
                @test Σ.rownames == ref_matrix.response
                @test Σ.colnames == string.(keys(ref_matrix)[2:end])
                @test maximum(abs, Matrix(Σ) - hcat(values(ref_matrix)[2:end]...)) < 2e-5
            end
            if case !== :fixed
                expected = load("sigma-unique")
                d = extract_Sigma(model; part=:unique).s
                @test d.names == expected.response
                @test maximum(abs, d - expected.variance) < 2e-5
                if boundary
                    @test maximum(abs, d) < 1e-8
                    @test maximum(abs, expected.variance) < 1e-8
                end
            end
            vp = GLLVModels.VP(model)
            expected = load(:vp)
            @test vp.rownames == expected.response
            @test vp.colnames == string.(keys(expected)[2:end])
            @test maximum(abs, Matrix(vp) - hcat(values(expected)[2:end]...)) < 2e-5
            for layer in (:mean, :innovation, :total)
                sc = extract_ordination(model; component=layer).scores
                expected = load(layer)
                idx = Dict(unit => i for (i,unit) in enumerate(sc.rownames))
                fitted = sc[[idx[u] for u in expected.unit], :]
                wanted = hcat(values(expected)[2:end]...)
                @test maximum(abs, fitted - wanted) < 2e-5
            end
            if layout === :long
                ref_fresh = load(:fresh)
                fresh = predict(model; newdata=(unit=ref_fresh.unit, response=ref_fresh.response, x=fill(6.0,length(ref_fresh.unit))))
                @test fresh.unit == ref_fresh.unit
                @test fresh.response == ref_fresh.response
                @test maximum(abs, fresh.est - ref_fresh.est) < 2e-5
            end
            for (mode,re_form) in ((:conditional,:all),(:fixed,:zero))
                est = predict(model; re_form)
                source = load(mode)
                idx = Dict((unit,response) => i for (i,(unit,response)) in enumerate(zip(est.unit,est.response)))
                @test Set(keys(idx)) == Set(zip(source.unit, source.response))
                @test maximum(abs, est.est[[idx[k] for k in zip(source.unit,source.response)]] -
                                   source.est) < 2e-5
            end
        end
    end
end
