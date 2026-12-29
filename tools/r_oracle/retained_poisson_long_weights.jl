using DelimitedFiles, GLLVModels, Random, Test
using Distributions: Poisson, cdf, logpdf

const GL = GLLVModels
source, oracle = ARGS
function report(path)
    rows, header = readdlm(path, '\t', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(rows))))
end

data = readdlm(source, ',', Any; skipstart=1)
unit = Int.(data[:, 1])
response = String.(data[:, 2])
value = Union{Missing,Int}[Int(x) for x in data[:, 3]]
offset = Float64.(data[:, 4])
weights = [unit[i] % 17 == 0 || (unit[i] % 11 == 0 && response[i] == "b") ?
           0.0 : (0.5, 0.8, 1.2, 1.7)[1 + (unit[i] + 2 * (only(response[i]) - 'a' + 1)) % 4]
           for i in eachindex(unit)]
value[[17, 142, 396]] .= missing
long = (; unit=reverse(unit), response=reverse(response), value=reverse(value),
        log_exposure=reverse(offset), case_weight=reverse(weights))
opts = (; family=Poisson(), unit=:unit, response=:response, keep_data=true,
        offset=:log_exposure)

@testset "Pinned weighted retained long Poisson" begin
    for rank in 0:1, policy in ("include", "drop")
        stem = "$rank-$policy"
        ref = report(joinpath(oracle, stem * ".tsv"))
        stored = report(joinpath(oracle, stem * ".fit"))
        fit = gllvm(@formula(value ~ 1), long; K=rank, weights=:case_weight, opts...,
                    missing=miss_control(response=policy))
        @test fit.fit.converged
        @test nobs(fit) == stored.nobs[1] == 397
        rows = GL._retained_report_rows(fit)
        measured = .!ismissing.(fit.responses[rows])
        @test measured == [x === true || x == "TRUE" for x in ref.measured]
        @test fit.units[cld.(rows, 4)] == ref.unit
        @test fit.response_labels[mod1.(rows, 4)] == ref.response
        @test fit.fit.weights[rows[measured]] == ref.weight[measured]
        @test count(iszero, ref.weight[measured]) == 29
        @test fit.fit.offset[rows] == offset[rows]
        @test maximum(abs, coef(fit) .- stored.coefficient) < 2e-5
        @test abs(-fit.fit.loglik - stored.objective[1]) < 2e-5
        link = predict(fit; type=:link)[rows]
        fixed = predict(fit; type=:link, re_form=:zero)[rows]
        means = fitted(fit)[rows]
        gaps = map((link, fixed, means), (ref.link, ref.fixed, ref.mean)) do result, reference
            maximum(abs, result .- reference)
        end
        @info "Weighted retained Poisson point gaps" rank policy gaps
        @test gaps[1] < 5e-5
        @test gaps[2] < 2e-5
        @test gaps[3] < 3e-4
        @test_throws ArgumentError loglikelihood(fit)
        @test_throws ArgumentError aic(fit)
        @test_throws ArgumentError bic(fit)
        @test_throws ArgumentError vcov(fit)
        @test_throws ArgumentError predict(fit; se_fit=true)

        residual_table = diagnostic_table(residuals(fit; type=:randomized_quantile, seed=173))
        @test residual_table.status == ref.status
        @test count(==("missing_response"), residual_table.status) == (policy == "include" ? 3 : 0)
        @test all(==("ok"), residual_table.status[(ref.weight .== 0) .& measured])
        @test maximum(abs, residual_table.cdf_lower[measured] .- ref.lower[measured]) < 5e-5
        @test maximum(abs, residual_table.cdf_upper[measured] .- ref.upper[measured]) < 5e-5
        @test maximum(abs, residual_table.u[measured] .- ref.u[measured]) < 5e-5
        @test maximum(abs, residual_table.residual[measured] .- ref.residual[measured]) < 2e-4
        expected_draws = map(x -> x == "NA" ? missing : Float64(x), hcat(ref.X1, ref.X2, ref.X3))
        Random.seed!(618)
        expected_next = rand()
        Random.seed!(618)
        actual_draws = simulate(fit; nsim=3, seed=173, condition_on_RE=true)
        @test isequal(actual_draws, expected_draws)
        @test rand() == expected_next

        if rank == 0
            y = fit.responses[rows[measured]]
            contribution = ref.weight[measured] .* logpdf.(Poisson.(means[measured]), y)
            @test isapprox(sum(contribution), fit.fit.loglik; atol=1e-9, rtol=0)
        end
    end
end
