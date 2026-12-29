using DelimitedFiles, GLLVModels, Test
using Distributions: Poisson

input, reference = ARGS
rows, columns = readdlm(input, ',', Any; header = true)
@assert vec(columns) == ["unit", "response", "value"]
labels = ["a", "b", "c", "d"]
units = sort(unique(Int.(rows[:, 1])))
@assert vec(rows[:, 1]) == repeat(units; inner = length(labels))
@assert vec(rows[:, 2]) == repeat(labels; outer = length(units))

function native_poisson_report(layout, scenario)
    counts = Matrix{Union{Missing,Int}}(reshape(Int.(rows[:, 3]), length(labels), :))
    if scenario in ("include", "drop")
        counts[[3, 31, 57]] .= missing
        counts[:, findfirst(==(23), units)] .= missing
    end
    rank = scenario == "rank-zero" ? 0 : 1
    missing_policy = miss_control(response = scenario == "drop" ? "drop" : "include")
    if layout == "wide"
        form = rank == 0 ? :(responses(a, b, c, d) ~ 1) :
                           :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false))
        data = (unit = units, a = counts[1, :], b = counts[2, :], c = counts[3, :], d = counts[4, :])
        model = gllvm(form, data; family = Poisson(), unit = :unit,
                      keep_data = true, missing = missing_policy)
    else
        data = (unit = Int.(rows[:, 1]), response = String.(rows[:, 2]), value = vec(counts))
        model = gllvm(@formula(value ~ 1), data; family = Poisson(), K = rank,
                      unit = :unit, response = :response, keep_data = true, missing = missing_policy)
    end
    return model
end

function reference_table(build, scenario, field)
    data, names = readdlm(joinpath(reference, build, "$scenario-$field.tsv"), '\t', Any;
                         header = true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(eachcol(data)))
end

@testset "Native Poisson Laplace summary" begin
    for layout in ("wide", "long"), scenario in ("complete", "include", "drop", "skipped", "rank-zero")
        @testset "$layout $scenario" begin
            model = native_poisson_report(layout, scenario)
            se = scenario != "skipped"
            report = summary(model; rule = :gllvmtmb, se)
            @test summary(model) isa String
            @test summary(model) == summary(model; rule = :native)
            @test report.header.estimator == "ML" && report.header.engine == "Laplace"
            @test report.header.use.rr_B == (scenario != "rank-zero")
            @test report.header.converged
            @test report.se_status.available == se
            @test (report.se_status.reason === nothing) == se
            @test report.fixef.term == string.(layout == "wide" ? "trait" : "response", labels)
            for build in ("pin", "naming")
                prefix = "$build-$layout"
                header = reference_table(prefix, scenario, "header")
                @test report.header.n_traits == only(header.n_traits)
                # R wide drops the empty unit before recording n_sites.
                # The retained Julia report describes the original grid.
                dropped_wide = layout == "wide" && scenario == "drop"
                @test report.header.n_sites == only(header.n_sites) + dropped_wide
                @test report.header.nobs == nobs(model) == only(header.nobs)
                @test report.header.logLik ≈ only(header.logLik) atol = 1e-6 rtol = 0
                @test report.se_status.available == (only(header.se) == "TRUE")
                fixed = reference_table(prefix, scenario, "fixed")
                @test keys(report.fixef) == keys(fixed)
                @test fixed.term == (build == "naming" || layout == "wide" ?
                      report.fixef.term : string.("trait", labels))
                @test report.fixef.status == fixed.status
                @test report.fixef.Estimate ≈ Float64.(fixed.Estimate) atol = 4e-5 rtol = 0
                if se
                    @test report.fixef.var"Std.Err" ≈ Float64.(fixed.var"Std.Err") atol = 2e-5 rtol = 0
                else
                    @test all(isnan, report.fixef.var"Std.Err") && all(==("NA"), fixed.var"Std.Err")
                end
                if scenario == "rank-zero"
                    @test report.Sigma_B === report.communality_B === nothing
                else
                    covariance = reference_table(prefix, scenario, "covariance")
                    @test covariance.row == repeat(labels; outer = length(labels))
                    @test covariance.col == repeat(labels; inner = length(labels))
                    @test report.Sigma_B.Sigma_B.rownames == labels
                    @test report.Sigma_B.Sigma_B.colnames == Tuple(labels)
                    @test vec(report.Sigma_B.Sigma_B) ≈ Float64.(covariance.covariance) atol = 7e-5 rtol = 0
                    @test vec(report.Sigma_B.R_B) ≈ Float64.(covariance.rho) atol = 2e-14 rtol = 0
                    share = reference_table(prefix, scenario, "communality")
                    @test report.communality_B.names == labels == share.response
                    @test collect(report.communality_B) ≈ Float64.(share.communality) atol = 5e-5 rtol = 0
                end
                if scenario in ("include", "drop")
                    observed = map(only, reference_table(prefix, scenario, "missing"))
                    @test report.missing.response == scenario
                    if dropped_wide
                        @test observed == (; n_total = 393, n_model_rows = 393, n_observed = 393,
                                              n_missing_response = 7, n_dropped = 0)
                        @test report.missing.counts == (; n_total = 400, n_model_rows = 393,
                            n_observed = 393, n_missing_response = 7, n_dropped = 7)
                    else
                        @test report.missing.counts == observed
                    end
                else
                    @test !haskey(report, :missing)
                end
            end
            if scenario == "complete"
                skipped = summary(model; rule = :gllvmtmb, se = false)
                @test skipped.header == report.header
                @test skipped.fixef.Estimate == report.fixef.Estimate
                @test skipped.Sigma_B == report.Sigma_B
                @test skipped.communality_B == report.communality_B
                @test !skipped.se_status.available
                @test_throws ArgumentError summary(model; rule = :unknown)
            end
        end
    end
end
