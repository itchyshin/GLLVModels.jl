using DelimitedFiles, GLLVModels, Statistics, Test

fixture, references = ARGS

function nb1_input(layout)
    rows, names = readdlm(joinpath(fixture, "nb1-$layout-input.csv"), ',', Any; header = true)
    columns = Tuple(Symbol.(vec(names)))
    values = map(enumerate(columns)) do (j, name)
        name === :response && return string.(rows[:, j])
        return map(x -> x == "NA" ? missing : Int(x), rows[:, j])
    end
    return NamedTuple{columns}(Tuple(values))
end

function fit_nb1_report(layout, scenario)
    data = nb1_input(layout)
    if scenario == "complete"
        missing_units = Set(data.unit[i] for i in eachindex(data.unit)
                            if any(c -> ismissing(c[i]), values(data)))
        keep = map(u -> !(u in missing_units), data.unit)
        data = map(column -> column[keep], data)
    end
    rank = scenario == "rank-zero" ? 0 : 1
    policy = miss_control(response = scenario == "drop" ? "drop" : "include")
    options = (; family = nbinom1(), unit = :unit, keep_data = true, missing = policy)
    if layout == "wide"
        formula = rank == 0 ? :(responses(c, b, a) ~ 1) :
                  :(responses(c, b, a) ~ 1 + latent(1 | unit, d = 1, unique = false))
        return gllvm(formula, data; options...)
    end
    return gllvm(@formula(value ~ 1), data; response = :response, K = rank, options...)
end

function nb1_reference(prefix, scenario, field)
    rows, names = readdlm(joinpath(references, prefix, "$scenario-$field.tsv"), '\t', Any;
                          header = true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(eachcol(rows)))
end

@testset "Native NB1 Laplace summary" begin
    for layout in ("wide", "long"), scenario in ("complete", "include", "drop", "skipped", "rank-zero")
        @testset "$layout $scenario" begin
            model = fit_nb1_report(layout, scenario)
            has_rank = scenario != "rank-zero"
            se = scenario != "skipped"
            labels = layout == "wide" ? ["c", "b", "a"] : ["a", "b", "c"]
            report = summary(model; rule = :gllvmtmb, se)
            @test summary(model) == summary(model; rule = :native)
            @test report.header.converged
            @test report.header.use.rr_B == has_rank
            @test report.header.estimator == "ML" && report.header.engine == "Laplace"
            @test report.se_status.available == se
            @test count(iszero, first(modelframe(model))) > 0
            @test report.fixef.term == string.(layout == "wide" ? "trait" : "response", labels)

            if has_rank
                predicted = predict(model; type = :response)
                model_means = if scenario == "drop"
                    [mean(predicted[j, .!ismissing.(model.responses[j, :])]) for j in eachindex(labels)]
                else
                    vec(mean(predicted; dims = 2))
                end
                dispersion = model.fit.φ[model.fit.group]
            end

            for build in ("pin", "naming")
                prefix = "$build-$layout"
                head = nb1_reference(prefix, scenario, "header")
                dropped_wide = layout == "wide" && scenario == "drop"
                @test report.header.n_traits == only(head.n_traits)
                @test report.header.n_sites == only(head.n_sites) + dropped_wide
                @test report.header.nobs == nobs(model) == only(head.nobs)
                @test report.header.logLik ≈ only(head.logLik) atol = 3e-6 rtol = 0
                @test report.se_status.available == (only(head.se) == "TRUE")
                fixed = nb1_reference(prefix, scenario, "fixed")
                @test keys(report.fixef) == keys(fixed)
                @test report.fixef.term == fixed.term
                @test report.fixef.status == fixed.status
                @test report.fixef.Estimate ≈ Float64.(fixed.Estimate) atol = 6e-5 rtol = 0
                if se
                    @test report.fixef.var"Std.Err" ≈ Float64.(fixed.var"Std.Err") atol = 1e-4 rtol = 0
                else
                    @test all(isnan, report.fixef.var"Std.Err") && all(==("NA"), fixed.var"Std.Err")
                end

                if has_rank
                    covariance = nb1_reference(prefix, scenario, "covariance")
                    @test covariance.row == repeat(labels; outer = length(labels))
                    @test covariance.col == repeat(labels; inner = length(labels))
                    @test report.Sigma_B.Sigma_B.rownames == labels
                    @test report.Sigma_B.Sigma_B.colnames == Tuple(labels)
                    @test vec(report.Sigma_B.Sigma_B) ≈ Float64.(covariance.covariance) atol = 8e-5 rtol = 0
                    @test vec(report.Sigma_B.R_B) ≈ Float64.(covariance.correlation) atol = 2e-14 rtol = 0
                    parts = nb1_reference(prefix, scenario, "components")
                    @test report.communality_B.names == labels == parts.response
                    @test dispersion ≈ Float64.(parts.dispersion) atol = 3e-4 rtol = 0
                    @test model_means ≈ Float64.(parts.mean) atol = 2e-4 rtol = 0
                    @test collect(report.communality_B) ≈ Float64.(parts.share) atol = 6e-5 rtol = 0
                else
                    @test report.Sigma_B === report.communality_B === nothing
                end

                if scenario == "complete"
                    @test !haskey(report, :missing)
                else
                    observed = map(only, nb1_reference(prefix, scenario, "missing"))
                    @test report.missing.response == (scenario == "drop" ? "drop" : "include")
                    if dropped_wide
                        @test observed == (; n_total = 355, n_model_rows = 355, n_observed = 355,
                                              n_missing_response = 5, n_dropped = 0)
                        @test report.missing.counts == (; n_total = 360, n_model_rows = 355,
                            n_observed = 355, n_missing_response = 5, n_dropped = 5)
                    else
                        @test report.missing.counts == observed
                    end
                end
            end
        end
    end
end
