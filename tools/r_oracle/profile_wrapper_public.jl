using GLLVModels, DelimitedFiles, Test
dir = only(ARGS)
raw = readdlm(joinpath(dir,"gaussian-data.tsv"),'\t',Float64;header=true)[1]
wide = (unit=Int.(raw[:,1]),a=raw[:,2],b=raw[:,3],c=raw[:,4])
formulas = (:(responses(a,b,c) ~ 1),
            :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=false)),
            :(responses(a,b,c) ~ 1 + latent(1|unit,d=2,unique=false)))
@testset "Public Gaussian keyword profiles" begin
    for (rank, formula) in enumerate(formulas)
        model_rank = rank - 1
        fit = gllvm(formula,wide;unit=:unit)
        bounds = readdlm(joinpath(dir,"rank$(model_rank)-bounds.tsv"),'\t',Any;header=true)[1]
        W = tmbprofile_wrapper
        estimate = fit.fit.pars.β[1]
        contrast = zeros(length(fit.fit.pars.θ_packed))
        contrast[1:2] .= (1,-1)
        entries = (
            W(fit;name="b_fix"),
            W(fit;name=2,level=.9),
            W(fit;name="b_fix",which=2,level=.9),
            W(fit;name="log_sigma_eps",level=.9,transform=exp),
            W(fit;lincomb=contrast,level=.9),
            W(fit;name="b_fix",level=.9,parm_range=(estimate-.05,estimate+.05)),
            W(fit;name="b_fix",level=.9,parm_range=(-Inf,estimate+.05)),
            W(fit;name="b_fix",level=.9,ytol=.05),
            W(fit;name="b_fix",level=.9,ystep=.05),
            W(fit;name="b_fix",level=.9,ystep=.005),
        )
        for (result,row) in zip(entries, eachrow(bounds))
            for (value, expected) in zip(result,row[2:4])
                if expected == "NA"
                    @test ismissing(value)
                else
                    @test value ≈ expected atol=5e-6 rtol=0
                end
            end
        end
    end
end

@testset "Retained long Gaussian and profile admission" begin
    n = size(raw, 1)
    long = (unit=repeat(wide.unit, inner=3), response=repeat(["a","b","c"],n),
            value=vec(permutedims(raw[:,2:4])))
    fit = gllvm(@formula(value ~ 1), long; K=1, response=:response, unit=:unit, keep_data=true)
    wide_fit = gllvm(formulas[2],wide;unit=:unit)
    ll = parse(Float64,readchomp(joinpath(dir,"long-ll.txt")))
    @test loglikelihood(fit) ≈ ll atol=1e-8 rtol=0
    @test loglikelihood(fit) ≈ loglikelihood(wide_fit) atol=1e-8 rtol=0
    plain = tmbprofile_wrapper(wide_fit; name="b_fix",level=.9)
    retained = tmbprofile_wrapper(fit; name="b_fix",level=.9)
    r_bounds = readdlm(joinpath(dir,"long-bounds.tsv"),'\t',Float64;header=true)[1]
    for (a,b,r) in zip(plain,retained,vec(r_bounds))
        @test b ≈ r atol=5e-6 rtol=0
        @test a ≈ b atol=1e-6 rtol=0
    end
    dotted = tmbprofile_wrapper(fit; name="b_fix",level=.9,
        var"parm.range"=(plain.estimate-.05,plain.estimate+.05))
    @test ismissing(dotted.lower) && ismissing(dotted.upper)
    @test_throws ArgumentError tmbprofile_wrapper(fit)
    @test_throws ArgumentError tmbprofile_wrapper(fit;name="bad")
    @test_throws ArgumentError tmbprofile_wrapper(fit;name="b_fix",which=4)
    @test_throws ArgumentError tmbprofile_wrapper(fit;lincomb=[1,2])
    @test_throws ArgumentError tmbprofile_wrapper(fit;name="theta_rr_B")
    @test_throws ArgumentError tmbprofile_wrapper(fit;name=0)
    @test_throws ArgumentError tmbprofile_wrapper(fit;name=1,ystep=0)
    @test_throws ArgumentError tmbprofile_wrapper(fit;name=1,level=NaN)
    @test_throws ArgumentError tmbprofile_wrapper(fit;name=1,parm_range=(0,-1))
    @test_throws ArgumentError tmbprofile_wrapper(fit;name=1,parm_range=(0,1),var"parm.range"=(0,1))
    all_zero = @test_logs (:warn,r"zero linear contrast") tmbprofile_wrapper(fit;lincomb=zeros(7))
    @test isequal(all_zero,(estimate=0.0,lower=missing,upper=missing))
end
