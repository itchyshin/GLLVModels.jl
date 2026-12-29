using DelimitedFiles, GLLVModels, Test
using GLLVModels: trigamma

input, references = ARGS
data, header = readdlm(input, ',', Any; header = true)
@assert vec(header) == ["unit", "trait", "value"]
labels = string.(collect('a':'e'))
units = sort(unique(Int.(data[:, 1])))
@assert data[:, 1] == repeat(units; inner = length(labels))
@assert data[:, 2] == repeat(labels; outer = length(units))

function fit_nb2_summary(layout, scenario)
    y = Union{Missing,Int}[Int(x) for x in data[:, 3]]
    if scenario in ("include", "drop")
        y[[2, 9]] .= missing
        y[data[:, 1] .== 23] .= missing
    end
    rank = scenario == "rank-zero" ? 0 : 2
    missing_policy = miss_control(response = scenario == "drop" ? "drop" : "include")
    options = (; family = nbinom2(), unit = :unit, keep_data = true, missing = missing_policy)
    if layout == "wide"
        Y = reshape(y, length(labels), :)
        wide = (; unit = units, a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :], e = Y[5, :])
        formula = rank == 0 ? :(responses(a, b, c, d, e) ~ 1) :
                  :(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 2, unique = false))
        return gllvm(formula, wide; options...)
    end
    long = (; unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = y)
    return gllvm(@formula(value ~ 1), long; response = :response, K = rank, options...)
end

function nb2_reference(prefix, scenario, field)
    rows, names = readdlm(joinpath(references, prefix, "$scenario-$field.tsv"), '\t', Any;
                          header = true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(eachcol(rows)))
end

@testset "Native NB2 Laplace summary" begin
    for layout in ("wide", "long"), scenario in ("complete", "include", "drop", "skipped", "rank-zero")
        @testset "$layout $scenario" begin
            model = fit_nb2_summary(layout, scenario)
            se = scenario != "skipped"
            has_rank = scenario != "rank-zero"
            report = summary(model; rule = :gllvmtmb, se)
            @test summary(model) isa String
            @test summary(model) == summary(model; rule = :native)
            @test report.header.estimator == "ML" && report.header.engine == "Laplace"
            @test report.header.use.rr_B == has_rank
            @test report.header.converged
            @test report.se_status.available == se
            @test (report.se_status.reason === nothing) == se
            @test report.fixef.term == string.(layout == "wide" ? "trait" : "response", labels)
            size_by_response = model.fit.r_group[model.fit.group]
            @test length(unique(size_by_response)) == length(labels)
            @test all(!, model.fit.dispersion_boundary)
            for build in ("pin", "naming")
                prefix = "$build-$layout"
                head = nb2_reference(prefix, scenario, "header")
                dropped_wide = layout == "wide" && scenario == "drop"
                @test report.header.n_traits == only(head.n_traits)
                @test report.header.n_sites == only(head.n_sites) + dropped_wide
                @test report.header.nobs == nobs(model) == only(head.nobs)
                @test report.header.logLik ≈ only(head.logLik) atol = 5e-6 rtol = 0
                @test report.se_status.available == (only(head.se) == "TRUE")
                fixed = nb2_reference(prefix, scenario, "fixed")
                @test keys(report.fixef) == keys(fixed)
                @test fixed.term == (build == "naming" || layout == "wide" ?
                      report.fixef.term : string.("trait", labels))
                @test report.fixef.status == fixed.status
                @test report.fixef.Estimate ≈ Float64.(fixed.Estimate) atol = 6e-5 rtol = 0
                if se
                    @test report.fixef.var"Std.Err" ≈ Float64.(fixed.var"Std.Err") atol = 8e-5 rtol = 0
                else
                    @test all(isnan, report.fixef.var"Std.Err") && all(==("NA"), fixed.var"Std.Err")
                end
                size_ref = nb2_reference(prefix, scenario, "size")
                @test size_ref.response == labels
                @test size_by_response ≈ Float64.(size_ref.size) atol = 1e-4 rtol = 0
                if has_rank
                    covariance = nb2_reference(prefix, scenario, "covariance")
                    @test covariance.row == repeat(labels; outer = length(labels))
                    @test covariance.col == repeat(labels; inner = length(labels))
                    @test report.Sigma_B.Sigma_B.rownames == labels
                    @test report.Sigma_B.Sigma_B.colnames == Tuple(labels)
                    @test vec(report.Sigma_B.Sigma_B) ≈ Float64.(covariance.covariance) atol = 1e-4 rtol = 0
                    @test vec(report.Sigma_B.R_B) ≈ Float64.(covariance.correlation) atol = 3e-4 rtol = 0
                    share = nb2_reference(prefix, scenario, "communality")
                    @test report.communality_B.names == labels == share.response
                    @test collect(report.communality_B) ≈ Float64.(share.share) atol = 5e-5 rtol = 0
                else
                    @test report.Sigma_B === report.communality_B === nothing
                end
                if scenario in ("include", "drop")
                    observed = map(only, nb2_reference(prefix, scenario, "missing"))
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
        end
    end

    @testset "NB2 shared dispersion group" begin
        long = (; unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = Int.(data[:, 3]))
        model = gllvm(@formula(value ~ 1), long; family = nbinom2(), K = 1,
                      response = :response, unit = :unit, keep_data = true, disp_group = nothing)
        report = summary(model; rule = :gllvmtmb, se = false)
        size = only(model.fit.r_group)
        @test model.fit.group == ones(Int, length(labels))
        @test isfinite(size) && size > 0
        @test report.header.converged
        @test report.communality_B.names == labels
        variance = [report.Sigma_B.Sigma_B[label, label] for label in labels]
        @test collect(report.communality_B) ≈ variance ./ (variance .+ trigamma(size))
    end
end
