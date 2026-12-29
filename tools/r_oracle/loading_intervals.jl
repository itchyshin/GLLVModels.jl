using GLLVModels, DelimitedFiles, Test

out = only(ARGS)
labels = ["d","b","a","c"]
raw, header = readdlm(joinpath(out,"centered.csv"),',',Any;header=true)
data = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(raw)))
Y = permutedims(hcat((Float64.(getproperty(data,Symbol(name))) for name in labels)...))
M = fill(NaN,4,2)
M[1,2] = 0
fit = gllvm(@formula(value ~ 0),Y,(;);K=2,lambda_constraint=M)

function check_table(result, key)
    expected, header = readdlm(joinpath(out,"$key.tsv"),'\t',Any;header=true)
    @test collect(keys(result)) == Symbol.(vec(header))
    for (i, field) in enumerate(keys(result))
        got, ref = result[i], expected[:,i]
        if field in (:estimate,:se,:lower,:upper,:null_region_lo,:null_region_hi)
            @test all(zip(got,ref)) do (a,b)
                b == "NA" ? ismissing(a) : isapprox(a, Float64(b); atol=3e-5, rtol=0)
            end
        elseif field in (:pinned,:pd_hessian,:unreliable)
            @test isequal(got,[v == "NA" ? missing : v == "TRUE" for v in ref])
        else
            @test got == ref
        end
    end
end

@testset "Pinned named Gaussian loading intervals and flags" begin
    @test fit.converged
    ll = parse(Float64,only(readlines(joinpath(out,"loglik.txt"))))
    @test loglikelihood(fit) ≈ ll atol=1e-6 rtol=0
    for (scale,method) in (("raw","wald"),("standardized","wald"),("standardized","wald_asym"))
        options = (; y=Y, response_names=labels, method, loading_scale=scale)
        result = loading_ci(fit; options...)
        check_table(result,"$scale-$method")
        flagged = flag_unreliable_loadings(fit; options...,null_region=(-.2,.2))
        check_table(flagged,"$scale-$method-flags")
        @test isequal(flagged,flag_unreliable_loadings(result;null_region=(-.2,.2),loading_scale=scale))
    end
    check_table(loading_ci(fit;y=Y,response_names=labels,method="wald_asym",conf_level=.90),
                "asym-default-90")
    table = (estimate=zeros(4), lower=[missing,missing,-.2,-.2], upper=[-.3,.4,.2,.2],
             pinned=[false,false,false,true], loading_scale=fill("raw",4))
    check_table(flag_unreliable_loadings(table;null_region=(-.2,.2)),"missing-flags")
    exploratory = gllvm(@formula(value ~ 0),Y,(;);K=2)
    @test_throws r"confirmatory pin" loading_ci(exploratory;y=Y)
    @test loading_ci(fit,Y)[1].trait == 1
    @test_throws ArgumentError loading_ci(fit;y=Y,method="wald_asym",loading_scale="raw")
    @test_throws ArgumentError loading_ci(fit;y=Y,method="profile")
    zero_pins = copy(M)
    zero_pins[1,:] .= 0
    zero_unit = gllvm(@formula(value ~ 0),Y,(;);K=2,lambda_constraint=zero_pins)
    @test_throws r"positive finite fitted unit variance" loading_ci(zero_unit;
                                                                    y=Y,loading_scale="standardized")
    @test_throws ArgumentError flag_unreliable_loadings(table;loading_scale="standardized")
    @test_throws ArgumentError flag_unreliable_loadings(merge(table,(loading_scale=["raw","standardized","raw","raw"],)))
end
