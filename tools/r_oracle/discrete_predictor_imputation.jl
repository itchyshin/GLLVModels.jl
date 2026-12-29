import CategoricalArrays
using DelimitedFiles, GLLVModels, StatsModels, Test

function read_table(filename)
    values, labels = readdlm(filename, ',', String; header = true)
    return NamedTuple{Tuple(Symbol.(vec(labels)))}(Tuple(eachcol(values)))
end

as_value(value) = value == "NA" ? missing : parse(Float64, value)
keep_report(row, ref) = string(row) == string(ref)

@testset "Ordinary discrete missing predictors" begin
    @test Base.isexported(GLLVModels, :categorical)
    @test Base.isexported(GLLVModels, :cumulative_logit)
    for fixture in ("complete", "masked-drop", "masked-include",
                    "slopes-complete", "slopes-masked-drop", "slopes-masked-include"),
        (name, ordered, levels, family) in (
            ("categorical", false, ["forest", "grass", "wetland"], categorical()),
            ("ordered", true, ["low", "medium", "high"], cumulative_logit()))
        pin = joinpath(ARGS[1], fixture)
        comparator = joinpath(ARGS[2], fixture)
        raw = read_table(joinpath(pin, "$name-data.csv"))
        response = map(as_value, raw.t1), map(as_value, raw.t2)
        x = CategoricalArrays.categorical(
            [value == "NA" ? missing : String(value) for value in raw.x]; levels, ordered)
        wide = (unit = parse.(Int, raw.unit), t1 = response[1], t2 = response[2],
                z = parse.(Float64, raw.z), w = parse.(Float64, raw.w), x = x)
        long = (unit = repeat(wide.unit; inner = 2),
                response = repeat(["t1", "t2"], length(wide.unit)),
                value = vec(permutedims(hcat(wide.t1, wide.t2))),
                z = repeat(wide.z; inner = 2), w = repeat(wide.w; inner = 2),
                x = repeat(wide.x; inner = 2))
        control = miss_control(predictor = "model", response = endswith(fixture, "include") ? "include" : "drop")
        model = impute_model(@formula(x ~ z + w); family)
        slopes = startswith(fixture, "slopes-")
        fm = slopes ?
            (:(responses(t1, t2) ~ 1 + z + mi(x)), :(value ~ 0 + response + ((0 + response):z) + mi(x))) :
            (:(responses(t1, t2) ~ 1 + mi(x)), :(value ~ 0 + response + mi(x)))
        fits = (gllvm(fm[1], wide; unit = :unit, missing = control, impute = model),
                gllvm(fm[2], long; unit = :unit, response = :response, missing = control, impute = model))
        @test loglikelihood(fits[1]) ≈ loglikelihood(fits[2]) atol=1e-10 rtol=0
        @test isequal(imputed(fits[1]), imputed(fits[2]))
        if fixture == "complete"
            scores = map(v -> ismissing(v) ? missing : findfirst(==(String(v)), levels), wide.x)
            coded = merge(wide, (; x = scores))
            coded_fit = gllvm(fm[1], coded; unit = :unit, missing = control, impute = model)
            @test isequal(imputed(coded_fit), imputed(fits[1]))
            @test loglikelihood(coded_fit) == loglikelihood(fits[1])
            @test_throws ArgumentError imputed(fits[1]; variable = :other)
            @test_throws ArgumentError imputed(fits[1]; rows = :other)
            wrong_order = impute_model(@formula(x ~ z + w);
                                       family = ordered ? categorical() : cumulative_logit())
            @test_throws ArgumentError gllvm(fm[1], wide; unit = :unit, missing = control, impute = wrong_order)
            @test_throws ArgumentError gllvm(fm[1], merge(wide, (; z = fill(missing, length(wide.unit))));
                                            unit = :unit, missing = control, impute = model)
            bad = copy(long.z)
            bad[2] += 1
            @test_throws ArgumentError gllvm(fm[2], merge(long, (; z = bad));
                                            unit = :unit, response = :response, missing = control, impute = model)
        end
        for (format, fit) in zip(("wide", "long"), fits)
            @test fit.fit.converged
            @test fit.fit.levels == levels
            for dir in (pin, comparator)
                metric = read_table(joinpath(dir, "$name-$format-metrics.csv"))
                @test loglikelihood(fit) ≈ parse(Float64, only(metric.logLik)) atol=1e-7 rtol=0
                @test nobs(fit) == parse(Int, only(metric.nobs))
                if slopes
                    expected_slopes = read_table(joinpath(dir, "$name-$format-slopes.csv"))
                    @test maximum(abs, fit.fit.slopes[:, 1] - parse.(Float64, expected_slopes.slope)) < 2e-5
                end
                posterior = read_table(joinpath(dir, "$name-$format-posterior.csv"))
                @test imputed(fit).level_id == posterior.level_id
                expected = hcat((parse.(Float64, getproperty(posterior, Symbol(level))) for level in levels)...)
                @test maximum(abs, fit.fit.state_probs - expected) < 2e-5
                for (source, rows) in (("imputed", "missing"), ("observed", "all"))
                    reference = read_table(joinpath(dir, "$name-$format-$source.csv"))
                    result = imputed(fit; rows, se = rows == "missing")
                    @test propertynames(result) == propertynames(reference)
                    for field in (:variable, :level, :level_id, :original_row, :model_row, :source, :uncertainty_status)
                        @test all(keep_report.(getproperty(result, field), getproperty(reference, field)))
                    end
                    @test result.observed == (reference.observed .== "TRUE")
                    @test maximum(abs, result.estimate - parse.(Float64, reference.estimate)) < 3e-5
                    @test all(isnan, result.std_error)
                end
            end
        end
    end
end
