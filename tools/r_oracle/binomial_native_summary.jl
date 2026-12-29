using DelimitedFiles, GLLVModels, Test
using Distributions: Binomial

input, reference = ARGS

function read_count_table(file)
    rows, names = readdlm(file, ',', Any; header = true)
    columns = Tuple(Symbol.(vec(names)))
    values = map(enumerate(columns)) do (j, name)
        name === :response && return string.(rows[:, j])
        return map(x -> x == "NA" ? missing : Int(x), rows[:, j])
    end
    return NamedTuple{columns}(Tuple(values))
end

function native_binomial_report_fit(layout, scenario; total = false)
    grouped = scenario != "bernoulli"
    filename = (grouped ? "" : "bernoulli-") * layout * ".csv"
    data = read_count_table(joinpath(input, filename))
    if scenario == "complete"
        has_missing = map(eachindex(data.unit)) do i
            any(column -> ismissing(column[i]), values(data))
        end
        incomplete_units = Set(data.unit[has_missing])
        keep = map(unit -> !(unit in incomplete_units), data.unit)
        data = map(column -> column[keep], data)
    end
    rank = scenario in ("rank-zero", "bernoulli") ? 0 : 1
    missing = miss_control(response = scenario == "drop" ? "drop" : "include")
    options = (; family = Binomial(), unit = :unit, keep_data = true, missing)
    if layout == "wide"
        lhs = grouped ? :(responses(c = cbind(c, cf), b = cbind(b, bf), a = cbind(a, af))) :
                        :(responses(c, b, a))
        rhs = rank == 0 ? 1 : :(1 + latent(1 | unit, d = 1, unique = false))
        return gllvm(Expr(:call, :~, lhs, rhs), data; options...)
    end
    formula = if total
        data = merge(data, (; trials = data.value .+ data.failure))
        :(cbind(value, trials - value) ~ 1)
    elseif grouped
        :(cbind(value, failure) ~ 1)
    else
        @formula(value ~ 1)
    end
    return gllvm(formula, data; response = :response, K = rank, options...)
end

function binomial_reference(prefix, scenario, field)
    rows, names = readdlm(joinpath(reference, prefix, "$scenario-$field.tsv"), '\t', Any;
                          header = true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(eachcol(rows)))
end

@testset "Native binomial Laplace summary" begin
    for layout in ("wide", "long"),
        scenario in ("complete", "include", "drop", "skipped", "rank-zero", "bernoulli")
        @testset "$layout $scenario" begin
            model = native_binomial_report_fit(layout, scenario)
            has_rank = !(scenario in ("rank-zero", "bernoulli"))
            se = scenario != "skipped"
            report = summary(model; rule = :gllvmtmb, se)
            labels = layout == "wide" ? ["c", "b", "a"] : ["a", "b", "c"]
            @test summary(model) isa String
            @test summary(model) == summary(model; rule = :native)
            @test report.header.estimator == "ML" && report.header.engine == "Laplace"
            @test report.header.use.rr_B == has_rank
            @test report.header.converged
            @test report.se_status.available == se
            @test (report.se_status.reason === nothing) == se
            @test report.fixef.term == string.(layout == "wide" ? "trait" : "response", labels)
            frame = modelframe(model; format = :r_table)
            outcome = first(frame)
            trials = scenario == "bernoulli" ? ones(Int, length(outcome)) : vec(sum(outcome; dims = 2))
            successes = scenario == "bernoulli" ? outcome : outcome[:, 1]
            if scenario != "bernoulli"
                @test all(>(0), trials) && length(unique(trials)) > 1
                @test any(==(0), successes)
            end
            if !has_rank
                for (j, label) in enumerate(labels)
                    selected = string.(last(frame)) .== label
                    success = sum(successes[selected])
                    failure = sum(trials[selected]) - success
                    @test report.fixef.Estimate[j] ≈ log(success / failure) atol = 1e-7 rtol = 0
                    p = inv(1 + exp(-report.fixef.Estimate[j]))
                    analytic_se = inv(sqrt((success + failure) * p * (1 - p)))
                    # The finite-difference Wald routine differs from analytic
                    # Bernoulli curvature by up to 2.6e-7 on this fixture.
                    tolerance = scenario == "bernoulli" ? 5e-7 : 1e-7
                    @test report.fixef.var"Std.Err"[j] ≈ analytic_se atol = tolerance rtol = 0
                end
            end

            for build in ("pin", "naming")
                prefix = "$build-$layout"
                header = binomial_reference(prefix, scenario, "header")
                dropped_wide = layout == "wide" && scenario == "drop"
                @test report.header.n_traits == only(header.n_traits)
                @test report.header.n_sites == only(header.n_sites) + dropped_wide
                @test report.header.nobs == nobs(model) == only(header.nobs) == length(trials)
                @test sum(trials) == only(header.trials)
                @test report.header.logLik ≈ only(header.logLik) atol = 3e-6 rtol = 0
                @test report.se_status.available == (only(header.se) == "TRUE")
                fixed = binomial_reference(prefix, scenario, "fixed")
                @test keys(report.fixef) == keys(fixed)
                @test report.fixef.term == fixed.term
                @test report.fixef.status == fixed.status
                @test report.fixef.Estimate ≈ Float64.(fixed.Estimate) atol = 2e-5 rtol = 0
                if se
                    @test report.fixef.var"Std.Err" ≈ Float64.(fixed.var"Std.Err") atol = 2e-5 rtol = 0
                else
                    @test all(isnan, report.fixef.var"Std.Err") && all(==("NA"), fixed.var"Std.Err")
                end
                if has_rank
                    expected = binomial_reference(prefix, scenario, "covariance")
                    @test expected.row == repeat(labels; outer = length(labels))
                    @test expected.col == repeat(labels; inner = length(labels))
                    @test report.Sigma_B.Sigma_B.rownames == labels
                    @test report.Sigma_B.Sigma_B.colnames == Tuple(labels)
                    @test vec(report.Sigma_B.Sigma_B) ≈ Float64.(expected.covariance) atol = 4e-5 rtol = 0
                    @test vec(report.Sigma_B.R_B) ≈ Float64.(expected.correlation) atol = 1e-14 rtol = 0
                    share = binomial_reference(prefix, scenario, "communality")
                    @test report.communality_B.names == share.response == labels
                    @test collect(report.communality_B) ≈ Float64.(share.share) atol = 2e-5 rtol = 0
                else
                    @test report.Sigma_B === report.communality_B === nothing
                end
                if scenario == "complete"
                    @test !haskey(report, :missing)
                else
                    expected = map(only, binomial_reference(prefix, scenario, "missing"))
                    @test report.missing.response == (scenario == "drop" ? "drop" : "include")
                    if dropped_wide
                        @test expected == (; n_total = 353, n_model_rows = 353, n_observed = 353,
                                             n_missing_response = 7, n_dropped = 0)
                        @test report.missing.counts == (; n_total = 360, n_model_rows = 353,
                            n_observed = 353, n_missing_response = 7, n_dropped = 7)
                    else
                        @test report.missing.counts == expected
                    end
                end
            end
            if layout == "long" && scenario == "include"
                total_fit = native_binomial_report_fit(layout, scenario; total = true)
                total_report = summary(total_fit; rule = :gllvmtmb)
                @test total_report.header == report.header
                @test total_report.fixef == report.fixef
                @test total_report.Sigma_B == report.Sigma_B
                @test total_report.communality_B == report.communality_B
                @test total_report.missing == report.missing
            end
        end
    end
end
