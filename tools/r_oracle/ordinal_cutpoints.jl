using DelimitedFiles, Distributions, GLLVModels, Test

out = first(ARGS)
logit = "--logit" in ARGS[2:end]
matrix, header = readdlm(joinpath(out, "ordinal.csv"), ',', Int; header = true)
@assert vec(header) == ["unit", "a", "b", "c"]
Y = permutedims(matrix[:, 2:end])
n = size(Y, 2)
table = (; unit = repeat(matrix[:, 1]; inner = 3),
          response = repeat(["a", "b", "c"], n), value = vec(Y))
formula = @formula(value ~ 1)
options = (; K = 0, response = :response, unit = :unit)
fit = if logit
    gllvm(formula, table; options..., family = ordinal_logit())
else
    gllvm(formula, table; options..., family = ordinal_probit())
end

@testset "Ordinal free cutpoints and Wald standard errors" begin
    if logit
        @test fit.link isa LogitLink
        @test_throws ArgumentError ordinal_logit(; link = ProbitLink())
        @test_throws ArgumentError gllvm(formula, table; options..., family = ordinal_logit(), link = ProbitLink())
    else
        @test fit.link isa ProbitLink
        @test ordinal_probit("probit") isa OrdinalProbit
        @test ordinal_probit(; link = :probit) isa OrdinalProbit
        @test ordinal_probit(; link = ProbitLink()) isa OrdinalProbit
        @test_throws ArgumentError ordinal_probit("logit")
        @test_throws ArgumentError gllvm(formula, table; options..., family = ordinal_probit(), link = LogitLink())
        previous = gllvm(formula, table; options..., family = GLLVModels.Ordinal(), link = ProbitLink())
        @test isequal(extract_cutpoints(previous), extract_cutpoints(fit))
        @test loglikelihood(previous) == loglikelihood(fit)
        matrix_fit = fit_gllvm(Y; K = 0, family = ordinal_probit(), link = "probit")
        @test loglikelihood(matrix_fit) == loglikelihood(fit)
        binary_Y = Y[1:1, :]
        binary = fit_gllvm(binary_Y; K = 0, family = ordinal_probit())
        empty_report = @test_logs extract_cutpoints(binary; format = :table)
        @test isempty(empty_report.cutpoint_index)
        @test isempty(extract_cutpoints(binary, binary_Y).tau_se)
    end
    @test fit.converged
    @test fit isa OrdinalPerTraitFit
    τ, C = extract_cutpoints(fit)
    @test C == [2, 3, 4]
    @test τ[:, 1] == zeros(3)
    r = readdlm(joinpath(out, "r-cutpoints.csv"), ',', Any; skipstart = 1)
    @test r[:, 1] == ["b", "c", "c"]
    @test r[:, 2] == [2, 2, 3]
    @test r[:, 3] == ["cutpoint_2", "cutpoint_2", "cutpoint_3"]

    indices = [CartesianIndex(2, 2), CartesianIndex(3, 2), CartesianIndex(3, 3)]
    observed = τ[indices]
    # With K=0 the cutpoints are differences of empirical link quantiles.
    # Compare both engines to this independent scale anchor.
    distribution = logit ? Logistic() : Normal()
    anchor(t, c) = quantile(distribution, count(<=(c), view(Y, t, :)) / n)
    exact = [anchor(t, c) - anchor(t, 1) for (t, c) in Tuple.(indices)]
    @test maximum(abs, observed - exact) < 2e-5
    @test maximum(abs, Float64.(r[:, 4]) - exact) < 2e-5
    @test maximum(abs, observed - Float64.(r[:, 4])) < 2e-5
    r_ll = parse(Float64, strip(read(joinpath(out, "r-loglik.txt"), String)))
    @test loglikelihood(fit) ≈ r_ll atol = 1e-6 rtol = 0

    uncertainty = confint(fit, Y; method = :wald, parm = ["tau[2,2]", "tau[3,2]", "tau[3,3]"])
    @test uncertainty.term == ["tau[2,2]", "tau[3,2]", "tau[3,3]"]
    @test uncertainty.pd_hessian
    gap = maximum(abs, uncertainty.se - Float64.(r[:, 5]))
    @info "Ordinal cutpoint and Wald SE differences" estimates = maximum(abs, observed - Float64.(r[:, 4])) se = gap
    @test gap < 1e-5
    response_names = ["a", "b", "c"]
    report = extract_cutpoints(fit, Y; format = :r, response_names)
    @test keys(report) == (:trait, :cutpoint_index, :cutpoint_label, :tau_estimate, :tau_se)
    @test report.trait == r[:, 1]
    @test report.cutpoint_index == r[:, 2]
    @test report.cutpoint_label == r[:, 3]
    @test report.tau_estimate == observed
    @test report.tau_se == uncertainty.se
    renamed = extract_cutpoints(fit, Y; response_names)
    @test keys(renamed) == (:response, :cutpoint_index, :cutpoint_label, :tau_estimate, :tau_se)
    @test renamed.response == report.trait
    @test renamed.tau_se == report.tau_se
    without_se = @test_logs (:info, r"Cutpoint standard errors are missing") extract_cutpoints(
        fit; format = :table, response_names)
    @test all(ismissing, without_se.tau_se)
    @test ( @test_logs extract_cutpoints(fit; format = :r, response_names, quiet = true) ).tau_estimate == observed
    @test_throws ArgumentError extract_cutpoints(fit, Y; response_names = ["a", "a", "c"])
    @test_throws ArgumentError extract_cutpoints(fit, Y; response_names = "abc")
    @test_throws DimensionMismatch extract_cutpoints(fit, Y[1:2, :])
    wrong = copy(Y)
    wrong[1, 1] = 2
    @test_throws ArgumentError extract_cutpoints(fit, wrong)
    @test_throws ArgumentError extract_cutpoints(fit; format = :invalid)
    native = extract_cutpoints(fit)
    native.τ[1] = 100
    @test extract_cutpoints(fit).τ[1] == 0
end
