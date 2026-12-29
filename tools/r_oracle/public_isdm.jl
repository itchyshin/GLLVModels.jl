using GLLVModels, Distributions, Test, Logging

root = only(ARGS)
function read_oracle(name)
    lines = readlines(joinpath(root, name * ".tsv"))
    columns = Symbol.(split(first(lines), '\t'))
    values = permutedims(reduce(hcat, split.(lines[2:end], '\t')))
    return NamedTuple{Tuple(columns)}(Tuple(String.(col) for col in eachcol(values)))
end

maxgap(actual, expected) = maximum(abs, actual .- parse.(Float64, expected))

@testset "Public integrated-source GLLVM" begin
    raw = read_oracle("data")
    data = (; raw.unit, raw.response, raw.isdm_source, value=parse.(Float64, raw.value),
             obs=parse.(Float64, raw.obs), env=parse.(Float64, raw.env),
             log_support=parse.(Float64, raw.log_support))
    counts = Poisson()
    detection = (Binomial(), CLogLogLink())
    family = isdm_sources(
        literature=isdm_source(counts; observation=:(~ 1 + obs)),
        survey=detection,
        gbif=isdm_source(counts; observation=:(~ 1 + obs)),
    )
    @test family.names == [:literature, :survey, :gbif]
    @test family.fid == [2, 1, 2]
    @test family.lid == [0, 2, 0]

    formula = :(value ~ 0 + response + response & env + offset(log_support) +
                latent(0 + response | unit, d=1, unique=false))
    fit = gllvm(formula, data; family)
    legacy = fit_isdm_gllvm(formula, data; family, trait=:response, unit=:unit)
    @test fit isa IsdmFit
    @test fit.converged && all(fit.cell_converged)
    @test fit.b_names == legacy.b_names
    @test fit.table.X == legacy.table.X
    @test fit.b_fix == legacy.b_fix
    @test fit.Λ == legacy.Λ
    @test fit.zhat == legacy.zhat
    @test fit.eta == legacy.eta
    @test fit.loglik == legacy.loglik
    @test fit.table.trait == :response && fit.table.unit == :unit
    @test size(fit.Λ) == (2, 1) && !fit.unique

    metric = read_oracle("metrics")
    @test nobs(fit) == parse(Int, only(metric.nobs))
    likelihood_gap = abs(loglikelihood(fit) - parse(Float64, only(metric.loglik)))
    @test likelihood_gap <= 1e-6

    fixed = read_oracle("coefficients")
    @test Set(fit.b_names) == Set(fixed.column)
    @test fit.b_names != fixed.column  # Julia retains the declaration order.
    estimate = Dict(zip(fixed.column, fixed.estimate))
    fixed_gap = maxgap(coef(fit), [estimate[name] for name in fit.b_names])
    @test fixed_gap <= 1e-4
    for source in ("gbif", "literature")
        columns = startswith.(fit.b_names, "isdm_source:$source:")
        @test count(columns) == 2
        @test all(iszero, fit.table.X[data.isdm_source .!= source, columns])
    end

    covariance = read_oracle("covariance")
    expected_cov = hcat(parse.(Float64, covariance.V1), parse.(Float64, covariance.V2))
    actual_cov = fit.Λ * fit.Λ'
    @test all(isapprox.(actual_cov, expected_cov; atol=1e-6, rtol=1e-4))

    training = predict(fit)
    @test keys(training) == (:unit, :response, :isdm_source, :est)
    @test training.unit == data.unit
    @test training.response == data.response
    @test training.isdm_source == data.isdm_source
    @test fitted(fit; type=:link) == training
    ref = read_oracle("prediction")
    rows = parse.(Int, ref.row)
    selected = map(col -> col[rows], data)
    conditional = predict(fit; newdata=selected)
    population = predict(fit; newdata=selected, re_form=:zero)
    fresh = predict(fit; newdata=merge(selected, (; unit=fill("new-unit", length(rows)))))
    response_scale = predict(fit; newdata=selected, type=:response)
    @test conditional.isdm_source == ref.source
    @test conditional.response == ref.response_label
    @test conditional.unit == selected.unit
    @test conditional.est ≈ training.est[rows] atol=1e-12 rtol=0
    @test fresh.est == population.est
    @test maximum(abs, conditional.est .- population.est) > 0.05
    gaps = (training=maxgap(training.est[rows], ref.training),
            conditional=maxgap(conditional.est, ref.conditional),
            population=maxgap(population.est, ref.population),
            fresh=maxgap(fresh.est, ref.fresh),
            response=maxgap(response_scale.est, ref.response))
    @test all(gap -> gap <= 1e-4, gaps)

    dropped_ref = read_oracle("dropped")
    retained = parse.(Int, dropped_ref.row)
    dropped_values = Vector{Union{Missing,Float64}}(data.value)
    dropped_values[setdiff(eachindex(data.value), retained)] .= missing
    dropped_data = merge(data, (; value=dropped_values))
    dropped = @test_logs (:warn, r"dropped 3 row") min_level=Logging.Warn gllvm(
        formula, dropped_data; family, response="response", unit="unit",
        integration=:laplace, missing=miss_control())
    @test dropped.converged
    dropped_metric = read_oracle("dropped-metrics")
    @test nobs(dropped) == parse(Int, only(dropped_metric.nobs))
    dropped_likelihood_gap = abs(loglikelihood(dropped) - parse(Float64, only(dropped_metric.loglik)))
    @test dropped_likelihood_gap <= 1e-6
    dropped_pred = predict(dropped)
    @test dropped_pred.unit == data.unit[retained]
    @test dropped_pred.response == data.response[retained]
    @test dropped_pred.isdm_source == data.isdm_source[retained]
    dropped_gap = maxgap(dropped_pred.est, dropped_ref.eta)
    @test dropped_gap <= 1e-4

    guards = read_oracle("guards")
    @test guards.guard == ["unnamed", "duplicate", "detection_only", "inadmissible_law", "two_sided", "weights"]
    refusals = (
        ("needs at least two named sources", () -> isdm_sources(counts, detection)),
        ("Source names must be unique", () -> isdm_sources(:a => counts, :a => counts)),
        ("needs at least one count arm", () -> isdm_sources(a=detection, b=detection)),
        ("an observation law that is not admitted", () -> isdm_sources(a=counts, b=Binomial())),
        ("must be a one-sided formula", () -> isdm_source(counts; observation=:(y ~ obs))),
        ("weights` is not admitted", () -> gllvm(formula, data; family, weights=ones(nobs(fit)))),
    )
    for ((fragment, call), r_failure) in zip(refusals, guards.failure)
        @test occursin(fragment, r_failure)
        error = try
            call()
        catch caught
            caught
        end
        @test error isa ArgumentError
        @test occursin(fragment, sprint(showerror, error))
    end
    @test_throws ArgumentError gllvm(formula, data; family, offset=:log_support)
    @test_throws ArgumentError gllvm(formula, data; family, integration=:va)
    @test_throws ArgumentError gllvm(formula, data; family, disp_group=:response)
    @test_throws ArgumentError gllvm(formula, data; family, response=:response, trait=:other)
    @test_throws ArgumentError gllvm(formula, data; family, unit=1)
    @test_throws ArgumentError gllvm(formula, data; family, missing=miss_control(response="include"))
    @test_throws ArgumentError check_auto_residual(fit; rule=:gllvmtmb)

    println("Complete fit gaps ", (; likelihood_gap, fixed_gap, gaps))
    println("Dropped fit gaps ", (; dropped_likelihood_gap, dropped_gap))
end
