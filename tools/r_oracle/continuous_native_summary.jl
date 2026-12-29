using DelimitedFiles, GLLVModels, Test
using Distributions: Beta, Gamma

beta_input, gamma_input, references = ARGS

function continuous_summary_fixture(kind)
    if kind == "beta"
        rows, names = readdlm(beta_input, ',', Any; header = true)
        @assert vec(names) == ["unit", "response", "value"]
        units = sort(unique(Int.(rows[:, 1])))
        labels = string.(collect('a':'e'))
        @assert rows[:, 1] == repeat(units; inner = length(labels))
        @assert rows[:, 2] == repeat(labels; outer = length(units))
        Y = reshape(Float64.(rows[:, 3]), length(labels), :)
    else
        rows = readdlm(gamma_input, '\t', Any)
        units = String.(rows[:, 1])
        labels = string.("r", 1:4)
        Y = Matrix(transpose(Float64.(rows[:, 2:5])))
    end
    return (; units, labels, Y)
end

function fit_continuous_summary(kind, fixture, layout, scenario)
    (; units, labels) = fixture
    Y = Matrix{Union{Missing,Float64}}(fixture.Y)
    if scenario in ("include", "drop")
        Y[[2, 9]] .= missing
        Y[:, 9] .= missing
    end
    rank = scenario == "rank-zero" ? 0 : 1
    family = kind == "beta" ? Beta() : Gamma()
    missing_policy = miss_control(response = scenario == "drop" ? "drop" : "include")
    options = (; family, unit = :unit, keep_data = true, missing = missing_policy)
    kind == "gamma" && (options = merge(options, (; disp_group = :response)))
    if layout == "wide"
        columns = NamedTuple{Tuple(Symbol.(labels))}(Tuple(eachrow(Y)))
        data = merge((; unit = units), columns)
        lhs = Expr(:call, :responses, Symbol.(labels)...)
        rhs = rank == 0 ? 1 : :(1 + latent(1 | unit, d = 1, unique = false))
        return gllvm(Expr(:call, :~, lhs, rhs), data; options...)
    end
    data = (; unit = repeat(units; inner = length(labels)),
              response = repeat(labels; outer = length(units)), value = vec(Y))
    return gllvm(@formula(value ~ 1), data; response = :response, K = rank, options...)
end

function continuous_reference(prefix, kind, scenario, field)
    values, names = readdlm(joinpath(references, prefix, "$kind-$scenario-$field.tsv"), '\t', Any;
                           header = true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(eachcol(values)))
end

@testset "Native Beta and Gamma Laplace summaries" begin
    for kind in ("beta", "gamma")
        fixture = continuous_summary_fixture(kind)
        (; labels, units) = fixture
        for layout in ("wide", "long"),
            scenario in ("complete", "include", "drop", "skipped", "rank-zero")
            @testset "$kind $layout $scenario" begin
                model = fit_continuous_summary(kind, fixture, layout, scenario)
                se = scenario != "skipped"
                has_rank = scenario != "rank-zero"
                report = summary(model; rule = :gllvmtmb, se)
                @test summary(model) == summary(model; rule = :native)
                @test report.header.estimator == "ML" && report.header.engine == "Laplace"
                @test report.header.use.rr_B == has_rank
                @test report.header.converged
                @test report.se_status.available == se
                @test (report.se_status.reason === nothing) == se
                @test report.fixef.term == string.(layout == "wide" ? "trait" : "response", labels)
                groups = model.fit.group
                dispersion = (kind == "beta" ? model.fit.φ : model.fit.α)[groups]
                @test length(unique(dispersion)) == length(labels)
                @test all(!, model.fit.dispersion_boundary)

                for build in ("pin", "naming")
                    prefix = "$build-$layout"
                    header = continuous_reference(prefix, kind, scenario, "header")
                    dropped_wide = layout == "wide" && scenario == "drop"
                    @test report.header.n_traits == only(header.n_traits)
                    @test report.header.n_sites == only(header.n_sites) + dropped_wide
                    @test report.header.nobs == nobs(model) == only(header.nobs)
                    @test report.header.logLik ≈ only(header.logLik) atol = 5e-6 rtol = 0
                    @test report.se_status.available == (only(header.se) == "TRUE")
                    fixed = continuous_reference(prefix, kind, scenario, "fixed")
                    @test keys(report.fixef) == keys(fixed)
                    @test fixed.term == (build == "naming" || layout == "wide" ?
                          report.fixef.term : string.("trait", labels))
                    @test report.fixef.status == fixed.status
                    @test report.fixef.Estimate ≈ Float64.(fixed.Estimate) atol = 8e-5 rtol = 0
                    if se
                        @test report.fixef.var"Std.Err" ≈ Float64.(fixed.var"Std.Err") atol = 1e-4 rtol = 0
                    else
                        @test all(isnan, report.fixef.var"Std.Err") && all(==("NA"), fixed.var"Std.Err")
                    end
                    dispersion_ref = continuous_reference(prefix, kind, scenario, "dispersion")
                    @test dispersion_ref.response == labels
                    @test all(isapprox.(dispersion, Float64.(dispersion_ref.dispersion); atol = 1e-4, rtol = 1e-4))
                    if has_rank
                        covariance = continuous_reference(prefix, kind, scenario, "covariance")
                        @test covariance.row == repeat(labels; outer = length(labels))
                        @test covariance.col == repeat(labels; inner = length(labels))
                        @test report.Sigma_B.Sigma_B.rownames == labels
                        @test report.Sigma_B.Sigma_B.colnames == Tuple(labels)
                        @test vec(report.Sigma_B.Sigma_B) ≈ Float64.(covariance.covariance) atol = 1e-4 rtol = 0
                        @test vec(report.Sigma_B.R_B) ≈ Float64.(covariance.correlation) atol = 2e-14 rtol = 0
                        share = continuous_reference(prefix, kind, scenario, "communality")
                        @test report.communality_B.names == labels == share.response
                        @test collect(report.communality_B) ≈ Float64.(share.share) atol = 8e-5 rtol = 0
                    else
                        @test report.Sigma_B === report.communality_B === nothing
                    end
                    if scenario in ("include", "drop")
                        observed = map(only, continuous_reference(prefix, kind, scenario, "missing"))
                        @test report.missing.response == scenario
                        if dropped_wide
                            total = length(units) * length(labels)
                            dropped = length(labels) + 2
                            measured = total - dropped
                            @test observed == (; n_total = measured, n_model_rows = measured, n_observed = measured,
                                                  n_missing_response = dropped, n_dropped = 0)
                            @test report.missing.counts == (; n_total = total, n_model_rows = measured,
                                n_observed = measured, n_missing_response = dropped, n_dropped = dropped)
                        else
                            @test report.missing.counts == observed
                        end
                    else
                        @test !haskey(report, :missing)
                    end
                end
            end
        end
    end
end
