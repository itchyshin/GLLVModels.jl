using DelimitedFiles, GLLVModels, Statistics, Test

length(ARGS)==4 || error("Usage: confirmatory_loading_formula.jl INPUT PIN NAMING_CANDIDATE SVG_DIR")
input, pin, candidate, output = ARGS
mkpath(output)
raw, _ = readdlm(input,',',Float64;header=true)
Y = raw[:,2:4] .- mean(raw[:,2:4];dims=1)
wide = (unit=Int.(raw[:,1]),a=Y[:,1],b=Y[:,2],c=Y[:,3])
long = map(reverse,(unit=repeat(wide.unit,3),response=repeat(["a","b","c"];inner=size(Y,1)),value=vec(Y)))
constraint = (unit=reshape(Union{Missing,Float64}[.65,missing,missing],3,1),)
wf = :(responses(a,b,c) ~ 0 + latent(1 | unit,d=1,unique=false))
lf = :(value ~ 0 + latent(0 + response | unit,d=1,unique=false))

function table(dir, key)
    raw, header = readdlm(joinpath(dir,"$key.tsv"),'\t',Any;header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(raw)))
end

@testset "Confirmatory loading profiles through gllvm" begin
    for (layout, data, formula) in (("wide",wide,wf),("long",long,lf))
        fit = gllvm(formula,data;lambda_constraint=constraint,iterations=250,g_tol=1e-8)
        @test fit.traits==["a","b","c"]
        @test fit.fit.converged
        reference = vec(readdlm(joinpath(pin,"$layout-fit.tsv"),Float64))
        @test loglikelihood(fit) ≈ reference[1] atol=2e-9 rtol=0
        @test vec(fit.fit.pars.Λ) ≈ reference[2:4] atol=1e-7 rtol=0
        @test_throws ArgumentError loading_profile(fit;entries=reshape([1,1],1,2))
        @test_throws ArgumentError loading_profile(fit;level="unit_obs")
        @test_throws ArgumentError gllvm(formula,data;lambda_constraint=ones(4,1))
        for (mode, entries, grid, extent) in (("narrow",reshape([2,1],1,2),5,2),
                                             ("both",[2 1;3 1],7,6))
            key = "$layout-$mode"
            profile = loading_profile(fit;level="unit",entries,n_grid=grid,grid_extent=extent,conf_level=.9)
            @test profile.grid_extent==extent
            @test profile.level===:unit
            @test all(row.converged for row in profile.table)
            expected = table(candidate,key)
            @test propertynames(first(profile.table)) == (keys(expected)...,:converged)
            for col in (:trait,:axis,:i,:k,:conf_level)
                @test [row[col] for row in profile.table] == expected[col]
            end
            for col in (:profile_value,:estimate,:objective,:delta_deviance)
                reference_column = Float64.(expected[col])
                errors = [row[col] for row in profile.table] - reference_column
                gap = maximum(abs,errors)
                println(key," ",col," gap ",gap)
                @test gap <= (col in (:estimate,:profile_value) ? 1e-7 : 8e-6)
            end
            svg = repr(MIME"image/svg+xml"(),profile.plot)
            write(joinpath(output,"$key.svg"),svg)
            @test count("class=\"sampled-point\"",svg)==length(profile.table)
            @test count("class=\"profile-curve\"",svg)==size(entries,1)
            @test count("class=\"cutoff\"",svg)==size(entries,1)
            @test occursin("b | LV1",svg)
            @test occursin("c | LV1",svg)==(mode=="both")
            bounds = table(pin,"$key-bounds")
            for side in ("lower","upper")
                marks = collect(eachmatch(Regex("class=\"profile-$side\" data-value=\"([^\"]+)\""),svg))
                pinned = filter(!=("NA"),bounds[Symbol(side)])
                @test length(marks)==length(pinned)
                @test maximum(abs,[parse(Float64,m[1]) for m in marks]-Float64.(pinned);init=0.) < 2e-7
            end
        end
    end
end
