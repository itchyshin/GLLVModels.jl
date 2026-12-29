using DelimitedFiles, GLLVModels, Test
using GLLVModels: Beta, linkfun, linkinv

oracle, fixture = ARGS

@testset "Truncated count constructor and fit admission" begin
    @test read(joinpath(oracle, "pin.tsv")) == read(joinpath(oracle, "naming.tsv"))
    cases, header = readdlm(joinpath(oracle, "pin.tsv"), '\t', Any; header = true)
    @test vec(header) == ["family", "link", "forward", "inverse"]
    @test size(cases) == (16, 4)
    wide = (; unit=1:12, a=repeat([1, 1, 1, 2, 3, 12], 2),
             b=repeat([1, 1, 2, 4, 6, 18], 2))
    Y = permutedims(hcat(wide.a, wide.b))
    long = (; unit=repeat(wide.unit; inner=2),
             response=repeat(["a","b"], 12), value=vec(Y))
    for row in eachrow(cases)
        name, link, forward, inverse = row
        constructor = name == "truncated_poisson" ? truncated_poisson : truncated_nbinom2
        descriptor = constructor(; link, rule=:gllvmtmb)
        @test family(descriptor) == (; family=name, link)
        @test family(constructor(Symbol(link); rule=:gllvmtmb)) == family(descriptor)
        @test linkfun(descriptor, 0.4) ≈ forward atol=1e-13 rtol=0
        inverse_result = if name == "truncated_poisson"
            linkinv(descriptor, 0.8)
        else
            linkinv(descriptor, 0.8; phi=2.5)
        end
        @test inverse_result ≈ inverse atol=1e-13 rtol=0
        @test_throws ArgumentError constructor(link)
        refusal = Regex(name * ": only the log link")
        @test_throws refusal gllvm(:(responses(a,b) ~ 1), wide; unit=:unit, family=descriptor)
        @test_throws refusal gllvm(@formula(value ~ 1), long;
                                   unit=:unit, response=:response, K=0, family=descriptor)
        @test_throws refusal gllvm(@formula(value ~ 1), Y, (; unit=wide.unit); K=0, family=descriptor)
        @test_throws refusal fit_gllvm(Y; K=0, family=descriptor, disp_group=:species)
    end

    for constructor in (truncated_poisson, truncated_nbinom2)
        @test constructor(; rule=:gllvmtmb) === constructor()
        @test constructor(LogLink(); rule=:gllvmtmb) === constructor()
        @test_throws ArgumentError constructor("invalid"; rule=:gllvmtmb)
        @test_throws ArgumentError constructor(; rule=:unknown)
    end
end

function beta_table(fixture, layout)
    rows, header = readdlm(joinpath(fixture, "beta-$layout-input.csv"), ',', Any; header=true)
    names = Tuple(Symbol.(vec(header)))
    columns = map(enumerate(names)) do (index, name)
        data = rows[:, index]
        return name == :unit ? Int.(data) : name == :response ? string.(data) :
               map(value -> value == "NA" ? missing : Float64(value), data)
    end
    return NamedTuple{names}(Tuple(columns))
end

@testset "Ordinary retained Beta update refusal" begin
    policy = miss_control(response="include")
    wide = gllvm(:(responses(c,b,a) ~ 1), beta_table(fixture, "wide");
                 family=Beta(), unit=:unit, keep_data=true, missing=policy)
    long = gllvm(@formula(value ~ 1), beta_table(fixture, "long"); family=Beta(), K=0,
                 unit=:unit, response=:response, keep_data=true, missing=policy)
    for fit in (wide, long)
        @test nobs(fit) == 355
        @test_throws r"requires a temporal or prior-table fit" update(fit)
        @test_throws r"requires a temporal or prior-table fit" update(fit; evaluate=false)
    end
end
