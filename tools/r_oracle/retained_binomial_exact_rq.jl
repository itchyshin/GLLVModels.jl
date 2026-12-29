using DelimitedFiles, GLLVModels, Random, Test
using Distributions: Binomial, cdf

fixture, oracle = ARGS

function table(path, delimiter)
    values, header = readdlm(path, delimiter, Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(values))))
end

function training_table(file)
    return map(table(file, ',')) do column
        map(x -> x == "NA" ? missing : x, column)
    end
end

@testset "Pinned retained grouped-binomial exact CDF diagnostics" begin
    for layout in ("wide", "long"), policy in ("include", "drop")
        data = training_table(joinpath(fixture, layout * ".csv"))
        options = (; family=Binomial(), unit=:unit, keep_data=true,
                   missing=miss_control(response=policy))
        fit = if layout == "wide"
            gllvm(:(responses(c=cbind(c, cf), b=cbind(b, bf), a=cbind(a, af)) ~
                    1 + latent(1 | unit, d=1, unique=false)), data; options...)
        else
            gllvm(:(cbind(value, failure) ~ 1), data; response=:response, K=1, options...)
        end
        @test nobs(fit) == 353
        prefix = layout * "-" * policy
        for scale in (:normal, :uniform)
            reference = table(joinpath(oracle, prefix * "." * string(scale) * ".tsv"), '\t')
            selection = scale === :uniform ? ["a", "c"] : nothing
            Random.seed!(908)
            expected_next = rand()
            Random.seed!(908)
            result = residuals(fit; type=:randomized_quantile, seed=4371, scale, response=selection)
            @test rand() == expected_next
            actual = diagnostic_table(result)
            ok = reference.status .== "ok"
            for column in (Symbol(".row"), :trait, :trait_id, :family_id, :family, :link_id,
                           :observed, :status, :scale, :method, :seed)
                @test actual[column] == reference[column]
            end
            @test ismissing.(actual.residual) == .!ok
            p = length(fit.response_labels)
            order = GLLVModels._retained_report_rows(fit)
            cells = order[actual.var".row"]
            @test fit.units[cld.(cells, p)] == reference.unit
            @test fit.trials[cells[ok]] == reference.trials[ok]
            probability = predict(fit)[cells[ok]]
            laws = Binomial.(fit.trials[cells[ok]], probability)
            @test maximum(abs, cdf.(laws, actual.observed[ok] .- 1) .- actual.cdf_lower[ok]) < 1e-12
            @test maximum(abs, cdf.(laws, actual.observed[ok]) .- actual.cdf_upper[ok]) < 1e-12
            for column in (:cdf_lower, :cdf_upper, :u, :residual)
                @test all(ismissing, actual[column][.!ok])
                gap = maximum(abs, actual[column][ok] .- reference[column][ok])
                @info "Paired grouped Binomial residual error" layout policy scale column gap
                tolerance = column === :residual && scale === :normal ? 1e-4 : 3e-5
                @test gap < tolerance
            end
        end
        plot = predictive_check(fit; response="c", seed=4371)
        report = residuals(fit; type=:randomized_quantile, response="c", seed=4371)
        @test isequal(diagnostic_table(plot), diagnostic_table(report))
        @test occursin("Binomial residual Q–Q", repr(MIME"image/svg+xml"(), plot))
        reference_points = table(joinpath(oracle, prefix * ".qq.tsv"), '\t')
        panel = only(plot.panels)
        @test panel.label == "c"
        @test maximum(abs, panel.theoretical .- reference_points.x) < 1e-12
        @test maximum(abs, panel.sample .- reference_points.y) < 1e-4
        @test size(residuals(fit; type=:pearson)) == size(fit.responses)
        @test_throws ArgumentError residuals(fit; type=:randomized_quantile, response="unknown")
    end
end
