import CategoricalArrays
using DelimitedFiles, GLLVModels, StatsModels, Test

function read_table(filename)
    values, labels = readdlm(filename, ',', String; header = true)
    return NamedTuple{Tuple(Symbol.(vec(labels)))}(Tuple(eachcol(values)))
end

number(value) = parse(Float64, value)
response_value(value) = value == "NA" ? missing : number(value)

@testset "Shared response slopes in discrete predictor fits" begin
    root, pinned, candidate = ARGS
    for fixture in ("complete", "masked-drop", "masked-include"),
        (case, ordered, levels, family) in (
            ("categorical", false, ["forest", "grass", "wetland"], categorical()),
            ("ordered", true, ["low", "medium", "high"], cumulative_logit()))
        raw = read_table(joinpath(root, fixture, "$case-data.csv"))
        unit = parse.(Int, raw.unit)
        x = CategoricalArrays.categorical([value == "NA" ? missing : value for value in raw.x];
                                           levels, ordered)
        long = (unit = repeat(unit; inner = 2),
                response = repeat(["t1", "t2"], length(unit)),
                value = vec(permutedims(hcat(response_value.(raw.t1), response_value.(raw.t2)))),
                z = repeat(number.(raw.z); inner = 2),
                w = repeat(number.(raw.w); inner = 2),
                x = repeat(x; inner = 2))
        order = [5:length(long.unit); 1:4]
        long = map(col -> col[order], long)
        impute = impute_model(@formula(x ~ z + w); family)
        policy = miss_control(predictor = "model", response = endswith(fixture, "include") ? "include" : "drop")
        for (tag, formula) in (("long_shared", :(value ~ 0 + response + z + mi(x))),
                               ("long_mixed", :(value ~ 0 + response + z + ((0 + response):w) + mi(x))))
            fit = gllvm(formula, long; response = :response, unit = :unit, missing = policy, impute)
            @test fit.fit.converged
            @test allequal(fit.fit.slopes[:, 1])
            for oracle in (pinned, candidate)
                dir = joinpath(oracle, fixture)
                summary = read_table(joinpath(dir, "summary.csv"))
                row = only(findall((summary.design .== case) .& (summary.kind .== tag)))
                @test loglikelihood(fit) ≈ number(summary.logLik[row]) atol=1e-7 rtol=0
                @test nobs(fit) == parse(Int, summary.nobs[row])
                fixed = read_table(joinpath(dir, "$case-$tag-fixed.csv"))
                shared = only(fixed.estimate[fixed.term .== "z"])
                @test maximum(abs, fit.fit.slopes[:, 1] .- number(shared)) < 2e-5
                if tag == "long_mixed"
                    separate = map(label -> only(fixed.estimate[fixed.term .== "$label:w"]), ("t1", "t2"))
                    @test maximum(abs, fit.fit.slopes[:, 2] - collect(number.(separate))) < 2e-5
                end
                reference = read_table(joinpath(dir, "$case-$tag-posterior.csv"))
                report = imputed(fit)
                @test report.level_id == reference.level_id
                probabilities = hcat((number.(getproperty(reference, Symbol(label))) for label in levels)...)
                @test maximum(abs, fit.fit.state_probs - probabilities) < 3e-5
                score = ordered ? probabilities * collect(eachindex(levels)) :
                    [argmax(row) for row in eachrow(probabilities)]
                @test maximum(abs, report.estimate - score) < 3e-5
            end
        end
    end
end

@testset "Shared response parameter layout" begin
    index, nslopes = GLLVModels._mi_discrete_slope_index(3, [false, true, false])
    @test index == [1 4 5; 2 4 6; 3 4 7]
    @test nslopes == 7
    @test_throws ArgumentError fit_mi_discrete_gllvm(ones(2, 4), [1, 2, 3, missing];
                                                     shared_slopes = [true])
end
