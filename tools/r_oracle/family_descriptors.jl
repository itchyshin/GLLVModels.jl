using DelimitedFiles, GLLVModels, Test

const ROOT = only(ARGS)
rows(path) = first(readdlm(joinpath(ROOT,path), '\t', Any; header=true))
const wide = (; unit=1:20, a=[2+i%6 for i in 1:20], b=[1+i%5 for i in 1:20])
const long = (; unit=repeat(1:20,2), value=[wide.a; wide.b],
              response=repeat(["a","b"]; inner=20))

function decode(input)
    input == "NULL" && return nothing
    input == "TRUE" && return true
    input == "vector" && return [0.2, 0.4]
    return input
end

constructor(name) = getproperty(GLLVModels, Symbol(name))

function fit_status(f, layout)
    result = try
        if layout === :wide
            gllvm(:(responses(a,b) ~ 1),wide; family=f, unit=:unit)
        else
            gllvm(:(value ~ 0 + response), long; family=f, response=:response, unit=:unit)
        end
    catch err
        err isa ArgumentError || rethrow()
        return occursin("Unsupported delta family",err.msg) ? "delta_family" :
               occursin("Unsupported family",err.msg) ? "family" :
               occursin("standard",err.msg) && occursin("logit",err.msg) ? "delta_type" :
               rethrow()
    end
    return "admitted"
end

function check_numeric_links(f, ref)
    info = family(f)
    components = get(info, :delta, false) ? (1, 2) : (nothing,)
    for (index, component) in enumerate(components)
        name = component === nothing ? info.family : info.family[component]
        phi = name in ("truncated_nbinom1","truncated_nbinom2") ? 0.8 : nothing
        @test GLLVModels.linkfun(f,0.4; component) ≈ ref[10+2index-1] atol=2e-14 rtol=2e-14
        @test GLLVModels.linkinv(f,0.3; component, phi) ≈ ref[10+2index] atol=2e-14 rtol=2e-14
    end
end

@testset "Pinned family constructor contracts" begin
    for ref in eachrow(rows("constructors.tsv"))
        name, argument, input, accepted = ref[1:4]
        @testset "$name $argument=$input" begin
            @test Base.isexported(GLLVModels,Symbol(name))
            options = argument == "-" ? (;) : (; Symbol(argument)=>decode(input))
            ctor = constructor(name)
            if string(accepted) == "false"
                @test_throws ArgumentError ctor(; options...)
                continue
            end
            f = ctor(; options...)
            info = family(f)
            @test join(info.family isa Tuple ? info.family : (info.family,), '|') == ref[5]
            @test join(info.link isa Tuple ? info.link : (info.link,), '|') == ref[6]
            @test join(get(info,:components,(info.family,)), '|') == ref[7]
            @test get(info,:type,"-") == ref[8]
            expected_probability = ref[9] == "NULL" ? nothing : ref[9]
            @test get(info,:p_extreme,"-") == expected_probability
            @test get(info,:clean_name,"-") == ref[10]
            check_numeric_links(f,ref)
            if ref[15] != "-"
                @test fit_status(f,:wide) == ref[15]
                @test fit_status(f,:long) == ref[16]
            end
        end
    end
end

@testset "Deprecated R Poisson-link replacements" begin
    for ref in eachrow(rows("aliases.tsv"))
        old, ordinary, link1, link2, mode, wide_status, long_status = ref
        @test !Base.isexported(GLLVModels, Symbol(old))
        f = constructor(ordinary)(; link1, link2, type="poisson-link")
        @test (string(f.link1),string(f.link2),string(f.type)) == (link1,link2,mode)
        @test fit_status(f,:wide) == wide_status
        @test fit_status(f,:long) == long_status
    end
end
