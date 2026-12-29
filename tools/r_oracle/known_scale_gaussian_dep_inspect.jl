using DelimitedFiles, GLLVModels, Test

length(ARGS)==4 || error("Usage: known_scale_gaussian_dep_inspect.jl INPUT PIN_DIR CANDIDATE_DIR SVG_DIR")
input, pin, candidate, output = ARGS
mkpath(output)
raw, _ = readdlm(input,',',Float64;header=true)
wide = (unit=Int.(raw[:,1]),a=raw[:,2],b=raw[:,3],c=raw[:,4],d=raw[:,5])
n = length(wide.unit)
long = map(reverse,(unit=repeat(wide.unit,4),
                    response=repeat(["a","b","c","d"];inner=n),
                    value=vcat(wide.a,wide.b,wide.c,wide.d)))

function read_table(dir,key)
    rows, labels = readdlm(joinpath(dir,"$key.tsv"),'\t',Any;header=true)
    return NamedTuple{Tuple(Symbol.(vec(labels)))}(Tuple(eachcol(rows)))
end

function compare_table(actual,expected;atol=1e-7)
    @test keys(actual)==keys(expected)
    for key in keys(actual)
        got, want = actual[key],expected[key]
        @test size(got)==size(want)
        retained = findall(!=("NA"),want)
        @test ismissing.(got)==(want .== "NA")
        if !isempty(retained)
            a, b = got[retained],want[retained]
            first(a) isa Bool && (b = b .== "TRUE")
            if first(a) isa Real && !(first(a) isa Bool)
                @test maximum(abs, Float64.(a) - Float64.(b)) <= atol
            else
                @test a==b
            end
        end
    end
end

function check_figure(result, key, correction)
    svg = repr(MIME"image/svg+xml"(),result.plot)
    write(joinpath(output,"$key.svg"),svg)
    path = read_table(pin,"$key-layer-1")
    @test maximum(abs,result.curve.parm_value_natural-Float64.(path.x)) < 1e-7
    @test maximum(abs,result.curve.deviance_drop-Float64.(path.y)-correction) < 5e-8
    vertices = split(only(eachmatch(r"""class="profile-curve" points="([^"]+)" """,svg))[1])
    @test length(vertices)==length(path.x)
    xy = [parse.(Float64,split(vertex,',')) for vertex in vertices]
    @test issorted(first.(xy))
    @test all(point -> all(isfinite,point) && 70 <= point[1] <= 560 && 88 <= point[2] <= 295,xy)
    @test occursin("Likelihood-ratio distance",svg)
    @test count("class=\"profile-curve\"",svg)==1
    @test count("class=\"sampled-point\"",svg)==length(path.x)
    cutoff = only(eachmatch(r"class=\"cutoff\" data-value=\"([^\"]+)\"",svg))
    @test parse(Float64,cutoff[1]) ≈ only(read_table(pin,"$key-layer-3").yintercept) atol=1e-13
    marks = collect(eachmatch(r"class=\"(estimate|profile-[^\"]+|wald-[^\"]+)\" data-value=\"([^\"]+)\" x1=\"([^\"]+)\"",svg))
    files = [joinpath(pin,"$key-layer-$i.tsv") for i in 4:8]
    @test length(marks)==count(isfile,files)
    for (i,mark) in enumerate(marks)
        expected = only(read_table(pin,"$key-layer-$(i+3)").xintercept)
        @test parse(Float64,mark[2]) ≈ expected atol=1e-7 rtol=0
        @test 70 <= parse(Float64,mark[3]) <= 560
    end
    @test occursin("Orange: Wald bounds",svg)==!ismissing(only(result.bounds.wald_lower_natural))
end

@testset "Known-SD Gaussian inspection report and rendered profile" begin
    for layout in ("wide","long")
        for scenario in ("interior","floor","skipped")
            sd = scenario=="floor" ? .65 : .30
            fit = layout=="wide" ? gllvm(:(responses(a,b,c,d) ~ 1 + dep(1|unit)),wide;known_sigma_eps=sd) :
                  gllvm(:(value ~ 0 + response + dep(0 + response|unit)),long;known_sigma_eps=sd)
            checks = Tuple{String,NamedTuple}[(scenario,(; se=scenario!="skipped"))]
            if scenario=="interior"
                append!(checks, [("clipped",(;parm_range=(-Inf,2.1))),
                                 ("tight",(;parm_range=(1.99998,2.00002))),
                                 ("budget",(;ystep=.25,ytol=.9))])
            end
            for (label,kwargs) in checks
                key = "$layout-$label"
                report = confint_inspect(fit;parm="b_fix[2]",level=.9,kwargs...)
                @test propertynames(report)==(:curve,:bounds,:plot,:diagnostics,:call)
                @test report.call.parm=="b_fix[2]"
                expected_status = vec(readdlm(joinpath(pin,"$key-diagnostics.tsv"),String))
                @test report.diagnostics==expected_status
                printed = sprint(show,report)
                @test occursin("confint_inspect for b_fix[2]",printed)
                @test occursin(join(expected_status,", "),printed)
                compare_table(report.bounds,read_table(candidate,"$key-bounds"))
                if isempty(report.curve.parm)
                    @test report.plot===nothing
                    @test report.diagnostics==["profile_failed"]
                else
                    expected = read_table(pin,"$key-curve")
                    factor = (fit.responses .- coef(fit)) ./ sqrt(n)
                    mean_at = coef(fit)[2]
                    distance(x) = n * GLLVModels._known_scale_dep_profile_deviance(factor,sd^2,2,x-mean_at)
                    correction = distance.(report.curve.parm_value_natural) .-
                                 distance.(Float64.(expected.parm_value_natural))
                    adjusted = merge(expected,(;
                        nll=Float64.(expected.nll) .+ correction ./ 2,
                        deviance_drop=Float64.(expected.deviance_drop) .+ correction,
                        excess_over_threshold=Float64.(expected.excess_over_threshold) .+ correction))
                    @test maximum(abs,report.curve.deviance_drop-Float64.(expected.deviance_drop)) < 4e-6
                    compare_table(report.curve,adjusted)
                    check_figure(report,key,correction)
                end
            end
            @test_throws ArgumentError confint_inspect(fit,"Lambda_B_packed[1]")
            @test_throws ArgumentError confint_inspect(fit,"missing")
            @test_throws ArgumentError confint_inspect(fit,"b_fix[2]";ystep=0)
            @test_throws ArgumentError confint_inspect(fit,"b_fix[2]";parm_range=(2.,1.))
        end
    end
end
