using DelimitedFiles, GLLVModels, Test
using Distributions: Binomial, Poisson

length(ARGS) == 1 || error("Usage: screen_design_report.jl ORACLE_DIR")
root = only(ARGS)

function compare_screen_table(report, name, file=name)
    expected, header = readdlm(joinpath(root, "$file.tsv"), '\t', String; header=true)
    observed = screen_table(report, name)
    @test collect(keys(observed)) == Symbol.(vec(header))
    @test all(length(col) == size(expected, 1) for col in observed)
    for (j, column) in enumerate(observed), (i, value) in enumerate(column)
        reference = expected[i, j]
        if ismissing(value)
            @test reference == "NA"
        elseif value isa Bool
            @test reference == (value ? "TRUE" : "FALSE")
        elseif value isa Real
            @test value ≈ parse(Float64, reference) atol=1e-12 rtol=1e-12
        else
            @test value == reference
        end
    end
end

@testset "Pinned screen controls and report design" begin
    for (tag, control) in (
        ("default", screen_control()),
        ("explicit", screen_control(rare_warn_n=9.8, discordant_strong_n=0.9,
                                    prevalence_warn=(0,1), phi_warn=0, phi_strong=1)),
    )
        for line in eachline(joinpath(root, "$tag-control.tsv"))
            key, values = split(line, '\t')
            field = key == "module" ? :screening_module : Symbol(key)
            julia = getproperty(control, field)
            if julia isa AbstractString
                @test julia == values
            elseif julia isa Tuple
                @test julia == Tuple(parse.(Float64, split(values, ',')))
            else
                @test julia == parse(Float64, values)
            end
        end
    end
    x = repeat([0, 1], 6)
    report = screen_gllvmtmb(permutedims([x 1 .- x]); trait_names=["a", "b"],
                             unit=eachindex(x), latent_rank=2,
                             intercept=true, X=[x x])
    @test screen_table(report) == screen_table(report, :summary)
    for name in ("summary", "design", "traits", "pairs", "recommendations")
        compare_screen_table(report, name)
    end
    design = screen_table(report, :design)
    index = findfirst(==("fixed_effect_rank"), design.component)
    @test design.status[index] == "FAIL"
    @test design.value[index] == 4
    @test design.threshold[index] == 6
end

@testset "Quoted formula screens against pinned R" begin
    unit = collect(1:16)
    a = repeat([0,1,0,1], 4)
    b = repeat([0,0,1,1], 4)
    x = repeat(collect(1:4); inner=4)
    w = repeat([1,2,1,3], 4)
    f_a, f_b = 3 .- a, 4 .- b
    wide = (; unit, a, b, x, w, f_a, f_b)
    long = map(reverse, (; unit = vcat(unit,unit), response = repeat(["a","b"]; inner=16),
                         value=vcat(a,b), failures=vcat(f_a,f_b), x=vcat(x,x), w=vcat(w,w)))
    wide_f = :(responses(a,b) ~ 1 + x + latent(1 | unit, d=1, unique=false))
    long_f = :(value ~ 0 + response + (response & x) + latent(0 + response | unit, d=1, unique=false))
    y1 = Union{Missing,Int}[wide.a...]; y1[[2,5]] .= missing
    y2 = Union{Missing,Int}[long.value...]; y2[[4,11]] .= missing
    wide_missing = merge(wide, (; a=y1))
    long_missing = merge(long, (; value=y2))
    cases = [
        "wide" => screen_gllvmTMB(wide_f, wide; family=Binomial(), link=ProbitLink()),
        "long" => screen_gllvmTMB(long_f, long; family=Binomial(), unit=:unit, response=:response),
        "wide-weight" => screen_gllvmTMB(wide_f, wide; family=Binomial(), weights=:w),
        "long-weight" => screen_gllvmTMB(long_f, long; family=Binomial(), weights=long.w),
        "wide-pair" => screen_gllvmTMB(:(responses(a=cbind(a,f_a),b=cbind(b,f_b)) ~ 1+x), wide;
                                       family=Binomial()),
        "long-pair" => screen_gllvmTMB(:(cbind(value,failures) ~ 0 + response + (response & x) +
                                       latent(0+response | unit,d=1,unique=false)), long; family=Binomial()),
        "wide-masked" => screen_gllvmTMB(wide_f, wide_missing; family=Binomial()),
        "long-masked" => screen_gllvmTMB(long_f, long_missing; family=Binomial()),
        "unitless" => screen_gllvmTMB(:(responses(a,b) ~ 1), (; a=y1, b); family=Binomial()),
    ]
    for (tag, report) in cases
        @testset "$tag" begin
            for table in GLLVModels._SCREEN_TABLES
                compare_screen_table(report, String(table), "$tag-$table")
            end
        end
    end
    @test_throws ArgumentError screen_gllvmTMB(
        :(responses(a,b) ~ 1 + latent(1 | unit, d="auto", unique=false)), wide; family=Binomial())
    @test screen_gllvmTMB === screen_gllvmtmb
    @test_throws ArgumentError screen_gllvmTMB(wide_f, wide; family=Binomial(), unit=:absent)
    @test_throws ArgumentError screen_gllvmTMB(wide_f, wide; family=Binomial(), weights=[1])
    @test_throws ArgumentError screen_gllvmTMB(long_f, long; family=Binomial(), response=:absent)
    @test_throws ArgumentError screen_gllvmTMB(wide_f, wide; family=Binomial(),
                                              missing=miss_control(response="include"))
end

@testset "Invalid responses do not shift usable-unit counts" begin
    data = (unit=repeat(collect(1:6); inner=2),
            response=repeat(["a","b"], 6),
            value=[0,1,5,0,1,1,0,0,1,1,0,1])
    for order in (collect(eachindex(data.unit)), sortperm(data.response))
        long = map(column -> column[order], data)
        screen = screen_gllvmTMB(:(value ~ 0 + response), long; family=Binomial())
        rows = screen_table(screen, :traits)
        @test rows.n_units == [5,6]
        @test rows.n_valid == [5,6]
        @test rows.invalid_n == [1,0]
    end
end

@testset "Additional formula designs" begin
    unit = collect(1:16)
    a = repeat([0,1,0,1], 4)
    b = repeat([0,0,1,1], 4)
    x = repeat(collect(1:4); inner=4)
    wide = (; unit,a,b,x,habitat=repeat(["open","forest","urban","forest"],4))
    long = map(reverse, (; unit=vcat(unit,unit), response=repeat(["a","b"]; inner=16),
                         value=vcat(a,b), x=vcat(x,x)))
    cases = [
        "factor" => screen_gllvmTMB(:(responses(a,b) ~ 1 + habitat), wide; family=Binomial()),
        "reversed" => screen_gllvmTMB(:(responses(b,a) ~ 1 + latent(1 | unit,d=1.0,unique=false)), wide;
                                  family=Binomial()),
        "common" => screen_gllvmTMB(:(value ~ 1 + x),long; family=Binomial()),
        "poisson" => screen_gllvmTMB(:(responses(a,b) ~ 1),wide; family=Poisson()),
    ]
    for (tag, report) in cases
        @testset "$tag" begin
            for table in GLLVModels._SCREEN_TABLES
                compare_screen_table(report,String(table),"$tag-$table")
            end
        end
    end
end
