using GLLVModels, DelimitedFiles, Distributions, Test
const GL = GLLVModels
out = only(ARGS)
function fixture(file)
    return readdlm(joinpath(out,"pin",file * ".tsv"),'\t',Any;header=true)
end

@testset "Pinned prior preview validation and native compatibility" begin
    rule = :gllvmtmb
    build(args...; kwargs...) = fixed_effect_priors(args...; rule,kwargs...)
    observed = [
        "boolean_intercept" => (() -> build("logit","a";standardized=true,intercept_scale=true)),
        "boolean_slope" => (() -> build("logit","a";standardized=true,slope_scale=true)),
        "boolean_variance" => (() -> build("logit","a";standardized=true,additional_variance=false)),
        "positional_boolean" => (() -> build("logit","a","a:x",true,1,true,0)),
        "null_names" => (() -> build("logit";intercepts=nothing,slopes="a:x",standardized=true)),
        "null_scale" => (() -> build("logit","a";standardized=true,intercept_scale=nothing)),
        "null_variance" => (() -> build("logit","a";standardized=true,additional_variance=nothing)),
        "numeric_name" => (() -> build("logit",1;standardized=true)),
        "list_of_names" => (() -> build("logit",("a",);standardized=true)),
        "empty_names" => (() -> build("logit";standardized=true)),
        "duplicate_names" => (() -> build("logit","a","a";standardized=true)),
        "no_confirmation" => (() -> build("logit","a")),
        "numeric_confirmation" => (() -> build("logit","a";standardized=1)),
        "unknown_link" => (() -> build("cloglog","a";standardized=true)),
        "negative_variance" => (() -> build("logit","a";standardized=true,additional_variance=-1)),
        "nonfinite" => (() -> build("logit","a";standardized=true,slope_scale=Inf)),
        "zero_scale" => (() -> build("logit","a";standardized=true,slope_scale=0)),
        "precision_overflow" => (() -> build("logit","a";standardized=true,intercept_scale=1e-220)),
        "precision_underflow" => (() -> build("logit","a";standardized=true,intercept_scale=1e200)),
        "overflow" => (() -> build("logit","a";standardized=true,intercept_scale=1e308,additional_variance=1e308)),
    ]
    reference,_ = fixture("validation")
    @test first.(observed) == reference[:,1]
    @test all(==("FALSE"),reference[:,2])
    for (_,call) in observed
        @test_throws ArgumentError call()
    end
    @test_throws ArgumentError build(:logit,:a;standardized=true)
    @test_throws ArgumentError build("logit",:a;standardized=true)
    native = fixed_effect_priors(:logit,:a;standardized=true,intercept_scale=true,
                                 slope_scale=true,additional_variance=false)
    @test native.sd == [sqrt(π^2/3)]
    @test fixed_effect_priors(:logit,nothing,[:a],true;intercept_scale=nothing).coefficient == ["a"]
    @test_throws ArgumentError fixed_effect_priors("logit","a";standardized=true,rule=:unknown)
end

@testset "Paired previews and ordinary formula fits" begin
    for link in ("logit","probit")
        preview = fixed_effect_priors(; link,intercepts=["response a","response b"],
            slopes="response a:time centered",standardized=true,intercept_scale=1.5,
            slope_scale=.7,additional_variance=.4,rule=:gllvmtmb)
        rows,names = fixture("$link-preview")
        @test GL.Tables.columnnames(preview) == Tuple(Symbol.(vec(names)))
        @test preview.coefficient == rows[:,1]
        @test preview.mean == rows[:,2]
        @test all(isapprox.(preview.sd,Float64.(rows[:,3]);atol=1e-12,rtol=0))
        calibration,labels = fixture("$link-calibration")
        @test propertynames(preview.calibration) == Tuple(Symbol.(vec(labels)))
        for (i,value) in enumerate(preview.calibration)
            expected = calibration[1,i]
            if value isa Bool
                @test uppercase(string(value)) == expected
            elseif value isa Real
                @test value ≈ Float64(expected) atol=1e-13 rtol=0
            else
                @test value == expected
            end
        end
        data = readdlm(joinpath(out,"pin","$link-data.tsv"),'	',Float64)
        x = data[:,1]
        Y = permutedims(Int.(data[:,2:4]))
        prior = fixed_effect_priors(link,"responseb","x";standardized=true,
            intercept_scale=.65,slope_scale=.38,additional_variance=.5,rule=:gllvmtmb)
        r_prior,_ = fixture("$link-fit-priors")
        @test replace.(prior.coefficient,r"^response" => "trait") == r_prior[:,1]
        @test all(isapprox.(prior.sd,Float64.(r_prior[:,3]);atol=1e-12,rtol=0))
        binlink = link == "logit" ? LogitLink() : ProbitLink()
        fit = gllvm(@formula(value ~ 1+x),Y,(;x); family=Binomial(),link=binlink,K=0,
                    response_names=["responsea","responseb","responsec"],g_tol=1e-8,
                    control=gllvmTMBcontrol(fixed_effect_priors=prior))
        target,_ = fixture("$link-fit")
        @test target[:,1] == ["traita","traitb","traitc","x"]
        fixed = vcat(fit.β,fit.γ)
        @test maximum(abs,fixed-Float64.(target[:,2])) < 2e-5
        @test fit.convergence.status === :converged
        objective,_ = fixture("$link-objective")
        densities = Normal.(prior.mean,prior.sd)
        r_nll = -sum(logpdf.(densities,Float64.(target[[2,4],2])))
        @test isapprox(r_nll,Float64(objective[1,2]); atol=1e-12,rtol=0)
        nll = -sum(logpdf.(densities,fixed[[2,4]]))
        @test abs(fit.loglik-Float64(objective[1,1])) < 2e-5
        @test abs(nll-Float64(objective[1,2])) < 2e-5
        @test abs(nll-fit.loglik-Float64(objective[1,3])) < 2e-5
        preds,_ = fixture("$link-predict")
        refs = Dict("a"=>1,"b"=>2,"c"=>3)
        predicted = predict(fit,Y,reshape(repeat(x;inner=3),3,length(x),1))
        @test length(eachrow(preds)) == length(Y)
        @test length(Set((String(row[2]),Int(row[1])) for row in eachrow(preds))) == length(Y)
        @test maximum(abs(predicted[refs[String(row[2])],Int(row[1])]-Float64(row[3])) for row in eachrow(preds)) < 2e-5
    end
end
