using DelimitedFiles
using GLLVModels
using Test

const runtime = ARGS[1]
const out = ARGS[2]
const fixture = joinpath(runtime, "saved-se", "ordinal-latent", "final-pin")
const labels = ["a", "b", "c"]
const indices = [CartesianIndex(1, 2), CartesianIndex(1, 3), CartesianIndex(2, 2),
                 CartesianIndex(3, 2), CartesianIndex(3, 3)]
const report_traits = ["a", "a", "b", "c", "c"]
const report_indices = [2, 3, 2, 2, 3]
const report_labels = ["cutpoint_$c" for c in report_indices]

@assert realpath(pathof(GLLVModels)) == realpath("src/GLLVModels.jl")

function read_csv(path)
    values, header = readdlm(path, ',', Any; header = true)
    return values, vec(header)
end

function compare_report(report, reference; expected_se)
    @test keys(report) == (:trait, :cutpoint_index, :cutpoint_label, :tau_estimate, :tau_se)
    @test report.trait == reference[:, 1] == report_traits
    @test report.cutpoint_index == reference[:, 2] == report_indices
    @test report.cutpoint_label == reference[:, 3] == report_labels
    @test all(isfinite, report.tau_estimate)
    @test (expected_se ? all(isfinite, report.tau_se) : all(ismissing, report.tau_se))
end

@testset "Rank-one ordinal AGHQ point cutpoints" begin
    data, header = read_csv(joinpath(fixture, "complete-data.csv"))
    @test header == ["unit", "trait", "value"]
    table = (unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = Int.(data[:, 3]))
    @test table.response == repeat(labels, 160)
    @test table.unit == repeat(1:160; inner = 3)
    Y = reshape(table.value, 3, :)
    opts = (; K = 1, family = ordinal_probit(), response = :response, unit = :unit)
    base = gllvm(@formula(value ~ 1), table; opts...)
    @test base isa GLLVModels.OrdinalPerTraitFit && base.converged
    numeric, header = read_csv(joinpath(out, "R-k0.csv"))
    @test header == ["trait", "cutpoint_index", "cutpoint_label", "tau_estimate", "tau_se"]
    baseline = extract_cutpoints(base, Y; format = :r, response_names = labels)
    compare_report(baseline, numeric; expected_se = true)
    @test baseline.tau_estimate == base.τ[indices]
    @test maximum(abs, baseline.tau_estimate - Float64.(numeric[:, 4])) < 3e-4
    @test maximum(abs, baseline.tau_se - Float64.(numeric[:, 5])) < 3e-4

    rstatus, header = read_csv(joinpath(out, "R-status.csv"))
    @test header == ["requested", "actual", "actual_nodes", "converged", "nobs", "loglik", "warnings", "detail"]
    @test rstatus[:, 1] == [0, 3, 5]
    @test rstatus[1, 2] == "laplace"
    @test rstatus[2:3, 2] == ["aghq", "aghq"]
    @test rstatus[2:3, 3] == [3, 5]
    @test uppercase.(string.(rstatus[2:3, 4])) == ["FALSE", "TRUE"]
    @test rstatus[1, 5] == length(Y)
    @test abs(loglikelihood(base) - Float64(rstatus[1, 6])) < 2e-5

    linked = 0
    for nodes in (3, 5)
        rindex = only(findall(==(nodes), rstatus[:, 1]))
        rroute = rstatus[rindex, 2]
        fit = gllvm(@formula(value ~ 1), table; opts..., aghq = nodes)
        @test fit isa GLLVModels.OrdinalPerTraitAGHQFit
        @test fit.integration.requested_k == nodes
        actual = fit.integration.actual
        @test actual in (:aghq, :laplace)
        @test fit.C == [4, 3, 4]
        @test all(iszero, fit.τ[:, 1])
        @test isnan(fit.τ[2, 3])
        @test all(isfinite, fit.τ[indices])

        packed_spacings = exp.(fit.theta_packed[end-4:end])
        independent = vcat(cumsum(packed_spacings[1:2]), packed_spacings[3],
                           cumsum(packed_spacings[4:5]))
        @test fit.τ[indices] ≈ independent atol = 1e-12 rtol = 0
        @info "Ordinal quadrature route" nodes rroute r_detail = rstatus[rindex, 8] actual julia_reason = fit.integration.reason julia_converged = fit.converged

        if actual === :aghq
            @test fit.integration.k == fit.integration.node_count == nodes
            @test fit.integration.data.responses == Y
            @test all(fit.integration.data.mask)
            @test fit.integration.data.probit
            @test !fit.integration.penalised
        else
            @test fit.integration.k == fit.integration.node_count == 1
            @test fit.integration.reason !== :laplace_rule
            @test fit.τ[indices] ≈ baseline.tau_estimate atol = 3e-4 rtol = 0
        end

        @test fit.converged == (nodes == 5)
        report = @test_logs extract_cutpoints(fit; format = :r, response_names = labels, quiet = true)
        default = extract_cutpoints(fit)
        @test isequal(default.τ, fit.τ) && default.C == fit.C
        @test default.τ !== fit.τ && default.C !== fit.C
        @test_throws ArgumentError extract_cutpoints(fit; response_names = labels)
        @test_throws ArgumentError extract_cutpoints(fit; format = :r, response_names = ["a","a","c"])
        @test_throws MethodError extract_cutpoints(fit, Y; format = :r)
        native = @test_logs (:info, r"standard errors are unavailable") extract_cutpoints(
            fit; format = :table, response_names = labels)
        @test native.response == labels[[1,1,2,3,3]]
        @test native.tau_estimate == report.tau_estimate
        schema = hcat(report_traits, report_indices, report_labels)
        compare_report(report, schema; expected_se = false)
        @test report.tau_estimate == fit.τ[indices]

        if rroute == "aghq" && actual === :aghq &&
           rstatus[rindex, 4] in ("TRUE", true) && fit.converged
            rreport, _ = read_csv(joinpath(out, "R-k$nodes.csv"))
            @test rreport[:, 1] == report_traits && rreport[:, 2] == report_indices
            @test all(==("NA"), rreport[:, 5])
            @test rstatus[rindex, 3] == nodes && rstatus[rindex, 5] == length(Y)
            point_gap = maximum(abs, fit.τ[indices] - Float64.(rreport[:, 4]))
            ll_gap = abs(loglikelihood(fit) - Float64(rstatus[rindex, 6]))
            @info "Fitted ordinal quadrature point comparison" nodes point_gap ll_gap
            @test point_gap < 3e-4
            @test ll_gap < 2e-5
            linked += 1
        end
    end
    @info "Genuine converged paired ordinal AGHQ fits" count = linked
    @test linked == 1
end
