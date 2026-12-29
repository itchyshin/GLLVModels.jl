using DelimitedFiles
using GLLVModels
using Logging
using Test

const runtime, out = ARGS[1:2]
@assert realpath(pathof(GLLVModels)) == realpath("src/GLLVModels.jl")


function started_csv(parts...)
    values, names = readdlm(joinpath(runtime, parts...), ',', Any; header = true)
    return values, Tuple(Symbol.(vec(names)))
end

schema, schema_header = readdlm(joinpath(out, "r-schema.tsv"), '\t', String; header = true)
@assert vec(schema_header) == ["name", "type"]
const column_types = Dict("character" => String, "integer" => Int, "double" => Float64)
const expected_names = Tuple(Symbol.(schema[:, 1]))
const expected_types = Tuple(column_types[name] for name in schema[:, 2])

function check_empty(fit)
    @test_throws MethodError extract_cutpoints(fit)
    @test_throws MethodError extract_cutpoints(fit; format = :native)
    @test_throws ArgumentError extract_cutpoints(fit; format = :table)
    for quiet in (false, true)
        got = @test_logs min_level=Logging.Info extract_cutpoints(fit; format = :r, quiet)
        @test keys(got) == expected_names
        @test all(isempty, values(got))
        @test eltype.(values(got)) == expected_types
    end
end

@testset "Explicit empty cutpoint table follows pinned R" begin
    gaussian, header = started_csv("layout-audit", "matched-gaussian.csv")
    @test header == (:id, :a, :b, :c)
    data = (unit = Int.(gaussian[:, 1]), a = Float64.(gaussian[:, 2]),
            b = Float64.(gaussian[:, 3]), c = Float64.(gaussian[:, 4]))
    formula = :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
    normal = gllvm(formula, data; unit = :unit)
    @test normal.fit.converged
    check_empty(normal)
    check_empty(normal.fit)

    poisson, header = started_csv("poisson-training-frame-1229", "pin", "wide.csv")
    @test header == (:unit, :a, :b, :c)
    count_column(column) = [value == "NA" ? missing : Int(value) for value in column]
    table = (unit = Int.(poisson[:, 1]), a = count_column(poisson[:, 2]),
             b = count_column(poisson[:, 3]), c = count_column(poisson[:, 4]))
    measured = .!ismissing.(table.a) .& .!ismissing.(table.b) .& .!ismissing.(table.c)
    complete = (unit = table.unit[measured], a = Int.(table.a[measured]),
                b = Int.(table.b[measured]), c = Int.(table.c[measured]))
    options = (; unit = :unit, family = GLLVModels.Poisson())
    count = gllvm(formula, complete; options...)
    @test count.converged
    check_empty(count)
    masked = gllvm(formula, table; options..., keep_data = true,
                   missing = miss_control(response = "include"))
    @test masked.fit.converged
    check_empty(masked)
    unit_weighted = gllvm(formula, table; options..., keep_data = true,
                          weights = ones(length(table.unit)),
                          missing = miss_control(response = "include"))
    @test loglikelihood(unit_weighted) == loglikelihood(masked)
    @test unit_weighted.fit.weights === nothing
    check_empty(unit_weighted)
    check_empty(gllvm(formula, complete; options..., weights = ones(length(complete.unit))))
    check_empty(gllvm(formula, complete; options..., weights = fill(1 + 1e-10, length(complete.unit))))
    active = gllvm(formula, complete; options...,
                   weights = [id % 4 == 1 ? 0.0 : 1.0 for id in complete.unit])
    @test_throws ArgumentError extract_cutpoints(active; format = :r)

    panel, _ = started_csv("prior-replay", "pin", "panel.csv")
    data = (response = String.(panel[:, 1]), unit = Int.(panel[:, 2]), value = Float64.(panel[:, 3]))
    prior = (prior = ["normal(0,0.6)"], class = ["fixef"], dpar = ["mu"],
             coef = ["a::(Intercept)"], scale = ["link"])
    prior_fit = gllvm(@formula(value ~ 1), data; K = 0, unit = :unit,
                      response = :response, control = gllvmTMBcontrol(priors = prior))
    @test prior_fit.prior_metadata !== nothing
    @test_throws ArgumentError extract_cutpoints(prior_fit; format = :r)
    quad, header = started_csv("aghq-profile-paired-1229", "counts.csv")
    @test header == (:t1, :t2, :t3, :unit)
    Y = permutedims(Int.(quad[:, 1:3]))
    aghq = gllvm(@formula(y ~ 1), Y, (unit = Int.(quad[:, 4]),);
                 family = GLLVModels.Poisson(), K = 1, aghq = 15)
    @test aghq.integration.actual === :aghq
    @test aghq.integration.node_count == 15
    check_empty(aghq)
    @test_throws MethodError extract_cutpoints([1, 2]; format = :r)
end
