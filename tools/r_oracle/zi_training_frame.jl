# Run after the paired fit and design guide. ARGS[2] is the pinned R output.
import StatsModels

@testset "Zero-inflated fitted training frames" begin
    empty_cutpoints = (; trait=String[], cutpoint_index=Int[], cutpoint_label=String[],
                        tau_estimate=Float64[], tau_se=Float64[])
    for (i, fit) in enumerate(fits)
        for quiet in (true, false)
            report = @test_logs extract_cutpoints(fit; format=:r, quiet)
            @test typeof(report) === typeof(empty_cutpoints)
            @test report == empty_cutpoints
        end
        @test_throws MethodError extract_cutpoints(fit)
        @test_throws ArgumentError extract_cutpoints(fit; format=:invalid)
        expected, _ = readdlm(joinpath(ARGS[2], "frame-$i.tsv"), '\t', Any; header=true)
        pinned = Dict((string(row[1]), string(row[2])) => row[3:end] for row in eachrow(expected))
        frame = modelframe(fit)
        r_frame = modelframe(fit; format=:r_table)
        keys_fitted = collect(zip(repeat(fit.training.units; inner=3), frame[end]))
        @test length(keys_fitted) == nobs(fit) == length(pinned)
        measured = reduce(hcat, (pinned[key] for key in keys_fitted))'
        @test first(frame) == measured[:, 1]
        @test keys(r_frame) == Tuple(Symbol.(readlines(joinpath(ARGS[2], "columns-$i.txt"))))
        @test frame[end] == r_frame[end]
        @test StatsModels.omitsintercept(terms(fit))
        r_terms = terms(fit; format=:r_table)
        @test last(StatsModels.termvars(r_terms)) == last(keys(r_frame))
        @test StatsModels.omitsintercept(r_terms)
        @test Tuple(StatsModels.termvars(terms(fit))) == keys(frame)
        @test modelmatrix(fit) == Float64.(frame[end] .== ["a" "b" "c"])
        if i in (3, 6)
            @test frame[2] == measured[:, 2]
            @test first(r_frame) == measured
            count_columns = i == 3 ? (Symbol(".succ_wide_"), Symbol(".fail_wide_")) : (:value, :failures)
            @test r_terms.lhs.exorig == Expr(:call, :cbind, count_columns...)
        else
            @test first(r_frame) == measured[:, 1]
        end
        first(frame)[1] = -1
        @test first(modelframe(fit))[1] == measured[1, 1]
    end

    data = (; binomial_long..., trials=binomial_long.value .+ binomial_long.failures)
    args = (; K=1, response=:response, unit=:unit, family=zi_binomial())
    total_fit = gllvm(:(cbind(value, trials - value) ~ 1), data; args...)
    @test loglikelihood(total_fit) == loglikelihood(binomial_fit_long)
    @test keys(modelframe(total_fit)) == (:value, :trials, :response)
    @test terms(total_fit).lhs.exorig == :(cbind(value, trials - value))
    @test first(modelframe(total_fit; format=:r_table)) == first(modelframe(binomial_fit_long; format=:r_table))
    totals = copy(binomial_fit_long.trials)
    explicit = gllvm(@formula(value ~ 1), data; args..., trials=totals)
    @test loglikelihood(explicit) == loglikelihood(binomial_fit_long)
    @test modelframe(explicit) == modelframe(binomial_fit_long)
    @test_throws ArgumentError gllvm(:(cbind(value, failures) ~ 1), data; args..., trials=totals)
    zero_values = copy(data.value)
    zero_failures = copy(data.failures)
    zero_values[2] = zero_failures[2] = totals[1, 2] = 0
    zero = merge(data, (; value=zero_values, failures=zero_failures))
    @test_throws ArgumentError gllvm(:(cbind(value, failures) ~ 1), zero; args...)
    zero_fit = gllvm(@formula(value ~ 1), zero; args..., trials=totals)
    @test nobs(zero_fit) == length(zero_values)
    @test sum(modelframe(zero_fit).value .+ modelframe(zero_fit).failures .== 0) == 1
    @test_throws ArgumentError modelframe(explicit; format=:unknown)
    @test_throws ArgumentError terms(explicit; format=:unknown)

    fit = poisson_fit
    bare = ZiFit(fit.family, fit.β, fit.Λ, fit.logit_zi, fit.zi, fit.phi, fit.trials,
                 fit.loglik, fit.converged, fit.iterations, fit.min_site_eigen, fit.eigmin_floor)
    @test_throws ArgumentError modelframe(bare)
    @test_throws ArgumentError terms(bare)
end
