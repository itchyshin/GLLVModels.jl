using DelimitedFiles, GLLVModels, Random, Test, TOML

if first(ARGS) == "--prepare"
    dir = ARGS[2]
    mkpath(dir)
    oracle = TOML.parsefile(joinpath(@__DIR__,"../../test/fixtures/temporal_p1/fits.toml"))
    for name in ("sim_indep","sim_ou")
        panel = oracle["datasets"][name]
        columns = filter(k -> haskey(panel,k),["series","trait","occasion","elapsed","value"])
        open(joinpath(dir,name*".tsv"),"w") do io
            writedlm(io,permutedims(columns),'\t')
            writedlm(io,hcat([panel[k] for k in columns]...),'\t')
        end
    end
else
    dir,out = ARGS
    seeds = GLLVModels._r_temporal_bootstrap_seeds(260931,70000)
    @test seeds == parse.(Int,readlines(joinpath(out,"seeds.txt")))
    @testset "Ordinary seeded temporal bootstrap" begin
        for (name,file,structure,time) in (("ar","sim_indep",:ar1,:occasion),("ou","sim_ou",:ou,:elapsed))
            raw, header = readdlm(joinpath(dir,file*".tsv"),'\t',Any;header=true)
            data = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(raw))))
            for column in (time,:value)
                data = merge(data,NamedTuple{(column,)}((Float64.(data[column]),)))
            end
            data = merge(data,(series=String.(data.series),trait=String.(data.trait)))
            fit = gllvm(@formula(value ~ 0 + trait),data; response=:trait,unit=:series,
                        temporal=temporal_indep(:(0+trait|series),time;structure))
            @test loglikelihood(fit) ≈ parse(Float64,readchomp(joinpath(out,name*"-ll.txt"))) atol=1e-7
            table, header = readdlm(joinpath(out,name*"-boot.tsv"),'\t',Any;header=true)
            Random.seed!(341)
            expect_next = rand()
            Random.seed!(341)
            result = bootstrap_temporal(fit;n_boot=3,seed=260931,rule=:gllvmtmb)
            @test rand() == expect_next
            @test collect(keys(result)) == Symbol.(vec(header))
            @test result.replicate == Int.(table[:,1])
            @test result.seed == Int.(table[:,2]) == seeds[1:3]
            @test result.convergence == Int.(table[:,3])
            @test all(isempty,result.error)
            @test result.objective ≈ Float64.(table[:,4]) atol=.002 rtol=0
            @test result.time_estimate ≈ Float64.(table[:,5]) atol=1e-4 rtol=0
            reference = readdlm(joinpath(out,name*"-draws.tsv"),'\t',Float64)
            for j in eachindex(result.seed)
                stream = GLLVModels._RTemporalNormalRNG(GLLVModels._RUniformStream(result.seed[j]))
                y = simulate(fit;rng=stream)[:,1]
                @test maximum(abs,y-reference[:,j]) < 1e-4
                same_draw = GLLVModels._temporal_refit(fit,merge(fit.data,(value=reference[:,j],)))
                @test same_draw.converged
                @test -loglikelihood(same_draw) ≈ Float64(table[j,4]) atol=1e-7 rtol=0
                @test same_draw.time_value ≈ Float64(table[j,5]) atol=3e-5 rtol=0
            end
        end
    end
end
