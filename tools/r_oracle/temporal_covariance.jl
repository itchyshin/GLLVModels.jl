using DelimitedFiles, GLLVModels, LinearAlgebra, Test
using StatsModels: @formula

input_directory, oracles... = ARGS
@assert !isempty(oracles)
@assert realpath(pathof(GLLVModels)) == realpath(joinpath(@__DIR__, "..", "..", "src", "GLLVModels.jl"))
bar = :(0 + response | series)

@testset "Ordinary OU dependent and AR1 latent fits" begin
    @test temporal_indep(bar; time=:occasion) == temporal_indep(bar, :occasion)
    for (name, term, positional) in (
        ("ar1-latent", temporal_latent(bar; time=:occasion, unique=true),
                       temporal_latent(bar, :occasion; d=1, unique=true)),
        ("ou-dependent", temporal_dep(bar; time=:occasion, structure="ou"),
                         temporal_dep(bar, :occasion; structure=:ou)),
    )
        @testset "$name" begin
            @test term == positional
            training, _ = readdlm(joinpath(input_directory, "$name-input.tsv"), '\t', Any; header=true)
            data = (series=String.(training[:,1]), occasion=Float64.(training[:,2]),
                    response=String.(training[:,3]), value=Float64.(training[:,4]))
            fit = gllvm(@formula(value ~ 0 + response), data; temporal=term,
                        response=:response, unit=:series)
            @test fit.converged
            extracted = extract_temporal(fit)
            cov = extracted.loadings * extracted.loadings'
            isempty(extracted.variance.value) || (cov += Diagonal(extracted.variance.value))
            result = predict(fit)
            by_key = Dict(zip(zip(result.series, result.occasion, result.response), result.est))
            @test length(by_key) == nobs(fit) == 1440
            labels = sort(unique(data.response))
            future = (series=fill(first(data.series), length(labels)), response=labels,
                      occasion=fill(maximum(data.occasion)+2, length(labels)))
            @test_throws TemporalContractError forecast_temporal(fit,future)
            reference_rows = findall(==("t1"), data.response)
            key(row) = (data.series[row], data.occasion[row])
            values = Dict((key(row)..., data.response[row]) => data.value[row]
                          for row in eachindex(data.value))
            wide = (series=data.series[reference_rows], occasion=data.occasion[reference_rows],
                    t1=[values[(key(i)..., "t1")] for i in reference_rows],
                    t2=[values[(key(i)..., "t2")] for i in reference_rows],
                    t3=[values[(key(i)..., "t3")] for i in reference_rows])
            wide_term = if name == "ar1-latent"
                temporal_latent(:(1 | series); time=:occasion, unique=true)
            else
                temporal_dep(:(1 | series); time=:occasion, structure=:ou)
            end
            wide_fit = gllvm(:(responses(t1, t2, t3) ~ 1), wide; temporal=wide_term, unit=:series)
            @test wide_fit.converged && nobs(wide_fit) == nobs(fit)
            @test loglikelihood(wide_fit) ≈ loglikelihood(fit) atol=1e-7 rtol=0
            wide_extract = extract_temporal(wide_fit)
            wide_cov = wide_extract.loadings * wide_extract.loadings'
            isempty(wide_extract.variance.value) || (wide_cov += Diagonal(wide_extract.variance.value))
            @test wide_extract.time.value ≈ extracted.time.value atol=1e-6 rtol=1e-4
            @test wide_cov ≈ cov atol=1e-4 rtol=1e-4
            wide_result = predict(wide_fit)
            wide_by_key = Dict(zip(zip(wide_result.series, wide_result.occasion, wide_result.response),
                                   wide_result.est))
            @test keys(wide_by_key) == keys(by_key)
            @test all(isapprox(wide_by_key[k], by_key[k]; atol=1e-6, rtol=1e-4) for k in keys(by_key))
            @test_throws ArgumentError gllvm(:(responses(t1, t2, t3) ~ 1 + x), wide; temporal=wide_term)
            @test_throws ArgumentError gllvm(:(responses(t1, t2, t3) ~ 1), wide; temporal=term)
            ragged = merge(wide, (t2=[wide.t2; 1.0],))
            @test_throws "Wide temporal column `t2` must have 480 rows" gllvm(
                :(responses(t1, t2, t3) ~ 1), ragged; temporal=wide_term)
            reserved = merge(wide, (response=wide.series,))
            @test_throws "Rename the `response` metadata column" gllvm(
                :(responses(t1, t2, t3) ~ 1), reserved; temporal=wide_term, unit=:response)
            for oracle in oracles
                path(kind) = joinpath(oracle, "$name-$kind.tsv")
                ll, parameters, measured, persistence, n_series, n_pairs = vec(readdlm(path("fit"), Float64))
                @test loglikelihood(fit) ≈ ll atol=1e-6 rtol=0
                @test dof(fit) == parameters && nobs(fit) == measured
                @test extracted.parameters.n_series == n_series && extracted.parameters.n_pairs == n_pairs
                @test extracted.time.value ≈ persistence atol=1e-6 rtol=1e-4
                @test cov ≈ readdlm(path("covariance"), '\t', Float64) atol=1e-4 rtol=1e-4
                prediction, header = readdlm(path("prediction"), '\t', Any; header=true)
                @test vec(header) == ["series","occasion","response","est"]
                keys_r = [(String(row[1]),Float64(row[2]),String(row[3])) for row in eachrow(prediction)]
                @test Set(keys_r) == Set(keys(by_key))
                @test loglikelihood(wide_fit) ≈ only(readdlm(path("wide-likelihood"), Float64)) atol=1e-6 rtol=0
                wide_prediction, wide_header = readdlm(path("wide-prediction"), '\t', Any; header=true)
                @test vec(wide_header) == vec(header)
                wide_keys_r = [(String(row[1]),Float64(row[2]),String(row[3])) for row in eachrow(wide_prediction)]
                @test Set(wide_keys_r) == Set(keys(wide_by_key))
                @test all(isapprox.(getindex.(Ref(wide_by_key), wide_keys_r), Float64.(wide_prediction[:,4]);
                                    atol=1e-6, rtol=1e-4))
                actual = getindex.(Ref(by_key), keys_r)
                @test all(isapprox.(actual, Float64.(prediction[:,4]); atol=1e-6, rtol=1e-4))
            end
        end
    end
end
