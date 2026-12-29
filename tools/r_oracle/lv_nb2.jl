# julia --project tools/r_oracle/lv_nb2.jl nb2-latent-predictor.csv output-dir [...]
using DelimitedFiles, Distributions, GLLVModels, Test

function read_nb2_lv(path, delimiter)
    d,h = readdlm(path,delimiter,Any;header=true)
    return NamedTuple{Tuple(Symbol.(vec(h)))}(Tuple(collect.(eachcol(d))))
end

path, outputs... = ARGS
wide = read_nb2_lv(path,',')
n = length(wide.unit)
long = (unit=reverse(repeat(wide.unit;outer=4)),
        response=reverse(repeat(["a","b","c","d"];inner=n)),x=reverse(repeat(wide.x;outer=4)),
        value=reverse(vcat(wide.a,wide.b,wide.c,wide.d)))

@testset "Ordinary NB2 latent predictor formula against pinned R" begin
    for out in outputs, scenario in (:default,:explicit,:shared), layout in (:wide,:long)
        @testset "$scenario $layout" begin
            lhs = layout === :wide ? :(responses(c,a,d,b)) : :value
            fixed = layout === :wide ? (1,) : (0,:response)
            bar = layout === :wide ? :(1|unit) : :(0+response|unit)
            options = scenario === :default ? () : (Expr(:kw,:unique,scenario===:explicit),)
            latent = Expr(:call,:latent,bar,Expr(:kw,:d,1),Expr(:kw,:lv,:(~x)),options...)
            formula = Expr(:call,:~,lhs,Expr(:call,:+,fixed...,latent))
            table = layout === :wide ? wide : long
            model = gllvm(formula,table;unit=:unit,family=nbinom2())
            load(name)=read_nb2_lv(joinpath(out,"$scenario-$layout-$name.tsv"),'\t')
            info=load(:fit)
            @test model.fit.converged
            @test loglikelihood(model) ≈ only(info.loglik) atol=2e-6 rtol=0
            @test nobs(model)==only(info.count)
            for (kind, observed) in ((:axis,extract_lv_effects(model)),
                                      (:effects,extract_lv_effects(model;type=:trait_effect,conf_level=.90)))
                ref = load(kind)
                @test keys(observed)==keys(ref)
                for key in keys(ref)
                    if key in (:estimate, Symbol("std.error"), :lower, :upper)
                        @test maximum(abs,observed[key]-ref[key])<4e-4
                    else
                        @test observed[key]==ref[key]
                    end
                end
            end
            # Isolate posterior-mode extraction from the tolerances of the
            # independent fits, whose likelihood and reports are checked above.
            parameters = load(:parameters)
            @test model.response_names == parameters.response
            @test maximum(abs, model.fit.sizes - parameters.size) < 2e-4
            X, Y = model.design, model.response_matrix
            beta = Float64.(parameters.beta)
            a = reshape(Float64[only(unique(parameters.alpha))],1,1)
            L = reshape(Float64.(parameters.loading),:,1)
            d = scenario===:shared ? Float64[] : Float64.(parameters.sd)
            G = GLLVModels
            sizes = Float64.(parameters.size)
            modes = G._nb2_lv_modes(Int.(Y),X,beta,a,L,sizes,d)
            core = G._CountLVVarianceFit(beta,L,a,d,modes,Float64[],only(info.loglik),true,sizes)
            reference_fit = G._LVFormulaFit(core,model.frame,Y,X,model.design_mean,beta,
                                          model.predictor_names,model.response_names,model.units,
                                          model.order,model.unit_key,model.response_key,false)
            for kind in (:mean,:innovation,:total)
                observed = extract_ordination(reference_fit;component=kind).scores
                ref = load(kind)
                idx = Dict(u=>i for (i,u) in enumerate(observed.rownames))
                @test maximum(abs, vec(observed[[idx[u] for u in ref.unit], :])-ref.LV1)<2e-7
            end
            for scale in (:link,:response), (mode,form) in ((:conditional,:all),(:fixed,:zero))
                ref = load("$scale-$mode")
                obs = predict(model;type=scale,re_form=form)
                idx = Dict((u,t)=>i for (i,(u,t)) in enumerate(zip(obs.unit,obs.response)))
                @test Set(keys(idx))==Set(zip(ref.unit,ref.response))
                errors = abs.(obs.est[[idx[k] for k in zip(ref.unit,ref.response)]] - ref.est)
                @test maximum(errors ./ (scale === :link ? ones(length(errors)) : max.(1, ref.est))) < 3e-4
            end
            ref = load(:fitted)
            tab = predict(model)
            @test tab.est == predict(model;type=:link).est
            idx = Dict((u,t)=>i for (i,(u,t)) in enumerate(zip(tab.unit,tab.response)))
            @test maximum(abs.((fitted(model)[[idx[k] for k in zip(ref.unit,ref.response)]] - ref.est) ./ max.(1, ref.est))) < 3e-4
            if layout === :long
                ref = load(:fresh)
                obs = predict(model;type=:response,newdata=(unit=ref.unit,response=ref.response,x=fill(6.,length(ref.unit))))
                @test obs.unit==ref.unit
                @test obs.response==ref.response
                @test maximum(abs.((obs.est - ref.est) ./ max.(1, ref.est))) < 3e-4
            end
            for mode in (:none,:auto)
                target = load("sigma-$mode")
                Σ = extract_Sigma(model;link_residual=mode).Sigma
                @test Σ.rownames==target.response
                @test Σ.colnames==string.(keys(target)[2:end])
                @test maximum(abs,Matrix(Σ)-hcat(values(target)[2:end]...)) < 4e-4
            end
            expected = load(:vp)
            shares = GLLVModels.VP(model)
            @test shares.rownames==expected.response
            @test shares.colnames==string.(keys(expected)[2:end])
            @test maximum(abs,Matrix(shares)-hcat(values(expected)[2:end]...)) < 4e-4
            if scenario===:default && layout===:long
                skipped = gllvm(formula,table;unit=:unit,family=nbinom2(),se=false)
                effect = extract_lv_effects(skipped)
                ref = load("no-se")
                @test maximum(abs,effect.estimate-ref.estimate) < 4e-4
                @test all(ismissing,effect.var"std.error")
                @test effect.uncertainty_status==ref.uncertainty_status
            end
        end
    end
end
