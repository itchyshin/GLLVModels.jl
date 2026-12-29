# Reuse the saved AR1 panel and compare both the original fit and update.
using DelimitedFiles, GLLVModels, Test
include(joinpath(@__DIR__, "../../test/fixtures/temporal_p1/fixture_helpers.jl"))

mode, out = ARGS
if mode == "generate"
    source = temporal_p1_load("fits.toml")["datasets"]["sim_indep"]
    data = temporal_p1_table(source)
    @assert temporal_p1_value_sha(data) == source["value_sha256"]
    mkpath(out)
    open(joinpath(out, "panel.csv"), "w") do io
        println(io, "series,occasion,response,value")
        for row in zip(data.series, data.occasion, data.trait, data.value)
            println(io, join(row, ','))
        end
    end
elseif mode == "compare"
    table, header = readdlm(joinpath(out, "panel.csv"), ',', Any; header = true)
    @assert vec(header) == ["series", "occasion", "response", "value"]
    data = (series = String.(table[:, 1]), occasion = Float64.(table[:, 2]),
            response = String.(table[:, 3]), value = Float64.(table[:, 4]))
    term = temporal_indep(:(0 + response | series), :occasion; structure = :ar1)
    formula = @formula(value ~ 0 + response)
    labels = sort(unique(data.response))
    response_index = Dict(label => i for (i, label) in enumerate(labels))
    changed = merge(data, (value = data.value .+ 0.035 .* cos.(data.occasion .+
                    [response_index[label] for label in data.response]),))
    @testset "Ordinary Gaussian temporal fit and replay" begin
        fit = gllvm(formula, data; temporal = term, response = :response, unit = :series)
        previous = fit_temporal_gllvm(data; formula, temporal = term, trait = :response, unit = :series)
        @test fit isa TemporalGaussianFit
        @test fit.converged && previous.converged
        @test loglikelihood(fit) == loglikelihood(previous)
        @test predict(fit) == predict(previous)
        revised = update(fit; data = changed)
        call = update(fit; data = changed, evaluate = false)
        @test call isa Expr && call.head === :call
        replayed = eval(call)
        @test loglikelihood(replayed) == loglikelihood(revised)
        @test predict(replayed) == predict(revised)
        @test revised.y == changed.value
        @test abs(loglikelihood(fit) - loglikelihood(revised)) > 1e-3
        @test_throws ArgumentError gllvm(formula, data; family = GLLVModels.Poisson(), temporal = term,
                                         response = :response, unit = :series)
        @test_throws ArgumentError gllvm(formula, data; K = 1, temporal = term,
                                         response = :response, unit = :series)
        forecast, forecast_header = readdlm(joinpath(out, "r-forecast.csv"), ',', Any; header = true)
        @test vec(forecast_header) == ["series", "occasion", "trait", "est", "se.fit"]
        future = (series = String.(forecast[:, 1]), occasion = Float64.(forecast[:, 2]),
                  response = String.(forecast[:, 3]))
        predicted = forecast_temporal(fit, future; se_fit = true)
        @test keys(predicted) == (:series, :occasion, :response, :est, :se_fit)
        @test predicted.series == future.series
        @test predicted.occasion == future.occasion
        @test predicted.response == future.response
        @test predicted.est == forecast_temporal(fit, future).est
        @test all(>(0), predicted.se_fit)
        @info "Temporal future prediction differences" est = maximum(abs.(predicted.est .- forecast[:, 4])) sd = maximum(abs.(predicted.se_fit .- forecast[:, 5]))
        @test all(isapprox.(predicted.est, forecast[:, 4]; atol = 1e-4, rtol = 1e-4))
        @test all(isapprox.(predicted.se_fit, forecast[:, 5]; atol = 1e-4, rtol = 1e-4))
        @test_throws TemporalContractError forecast_temporal(fit, map(x -> x[2:end], future))
        @test_throws TemporalContractError forecast_temporal(fit, merge(future, (occasion = future.occasion .- 4,)))

        for (case, model) in (("original", fit), ("changed", revised))
            ref, headers = readdlm(joinpath(out, "$case-r-summary.csv"), ',', Float64; header = true)
            @test vec(headers) == ["loglik", "nobs", "dof", "persistence", "n_series", "n_pairs"]
            ll, nn, k, rho, ns, np = vec(ref)
            result = extract_temporal(model)
            @test model.converged
            @info "Temporal fit differences" case likelihood = abs(loglikelihood(model) - ll) persistence = abs(result.time.value - rho)
            @test loglikelihood(model) ≈ ll rtol = 1e-6
            @test nobs(model) == nn && dof(model) == k
            @test result.time.value ≈ rho atol = 1e-4
            @test result.parameters.n_series == ns && result.parameters.n_pairs == np
            variance = readdlm(joinpath(out, "$case-r-variance.csv"), ',', Any; skipstart = 1)
            @test variance[:, 1] == result.variance.trait
            @test variance[:, 3] == result.variance.component
            @test all(isapprox.(result.variance.value, variance[:, 2]; atol = 1e-4, rtol = 1e-4))
        end
    end
else
    error("Choose generate or compare.")
end
