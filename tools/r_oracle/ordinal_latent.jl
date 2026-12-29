using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
@testset "Ordinal latent probit with complete or masked responses" begin
    for case in ("complete", "masked")
        data = readdlm(joinpath(out, "$case-data.csv"), ',', Any; skipstart = 1)
        values = Union{Missing,Int}[v == "NA" ? missing : Int(v) for v in data[:, 3]]
        table = (; unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = values)
        Y = reshape(values, 3, :)
        fit = gllvm(@formula(value ~ 1), table; K = 1, family = ordinal_probit(),
                    response = :response, unit = :unit)
        @test fit.converged
        τ, C = extract_cutpoints(fit)
        @test C == [4, 3, 4]
        r = readdlm(joinpath(out, "$case-cutpoints.csv"), ',', Any; skipstart = 1)
        @test r[:, 1] == ["a", "a", "b", "c", "c"]
        @test r[:, 2] == [2, 3, 2, 2, 3]
        idx = [CartesianIndex(1, 2), CartesianIndex(1, 3), CartesianIndex(2, 2),
               CartesianIndex(3, 2), CartesianIndex(3, 3)]
        terms = ["tau[$t,$c]" for (t,c) in Tuple.(idx)]
        se = confint(fit, Y; parm = terms, method = :wald)
        @test se.pd_hessian && se.term == terms
        metrics = readdlm(joinpath(out, "$case-metrics.csv"), ',', Float64; skipstart = 1)
        r_cov = readdlm(joinpath(out, "$case-covariance.csv"), ',', Float64; skipstart = 1)
        @test count(!ismissing, Y) == metrics[1, 2]
        covariance_gap = maximum(abs, fit.Λ * fit.Λ' - r_cov)
        cutpoint_gap = maximum(abs, τ[idx] - Float64.(r[:, 4]))
        se_gap = maximum(abs, se.se - Float64.(r[:, 5]))
        ll_gap = abs(loglikelihood(fit) - metrics[1, 1])
        @info "Ordinal latent R comparison" case ll_gap covariance_gap cutpoint_gap se_gap
        @test ll_gap < 2e-5
        @test covariance_gap < 8e-4
        @test cutpoint_gap < 3e-4
        @test se_gap < 3e-4
        reported = extract_cutpoints(fit, Y; format = :r, response_names = ["a", "b", "c"])
        @test reported.trait == r[:, 1]
        @test reported.cutpoint_index == r[:, 2]
        @test reported.cutpoint_label == r[:, 3]
        @test reported.tau_estimate == τ[idx]
        @test reported.tau_se == se.se
    end
end
