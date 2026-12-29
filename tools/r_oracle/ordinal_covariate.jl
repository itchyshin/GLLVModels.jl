using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Ordinal probit with one shared covariate" begin
    input, out = ARGS
    wide = readdlm(input, ',', Int; skipstart = 1)
    Y = permutedims(wide[:, 2:4])
    n = size(Y, 2)
    x = sin.(wide[:, 1] .* 0.33)
    data = (; unit = repeat(wide[:, 1]; inner = 3), response = repeat(["a", "b", "c"], n),
            value = vec(Y), x = repeat(x; inner = 3))
    formula = @formula(value ~ 1 + x)
    kwargs = (; K = 0, response = :response, unit = :unit)
    fit = gllvm(formula, data; kwargs..., family = ordinal_probit())
    reference = gllvm(formula, data; kwargs..., family = Ordinal(), link = ProbitLink())
    @test fit isa OrdinalPerTraitCovFit && fit.converged
    @test fit.link isa ProbitLink
    @test loglikelihood(fit) == loglikelihood(reference)
    @test_throws ArgumentError gllvm(formula, data; kwargs..., family = ordinal_probit(), link = LogitLink())
    r = readdlm(joinpath(out, "r-cutpoints.csv"), ',', Any; skipstart = 1)
    metrics = vec(readdlm(joinpath(out, "r-metrics.csv"), ',', Float64; skipstart = 1))
    X = reshape(repeat(x; inner = 3), 3, n, 1)
    report = extract_cutpoints(fit, Y; X, response_names = ["a", "b", "c"])
    @test report.response == r[:, 1]
    @test report.cutpoint_index == r[:, 2]
    @test report.cutpoint_label == r[:, 3]
    @test maximum(abs, report.tau_estimate - Float64.(r[:, 4])) < 1e-4
    @test maximum(abs, Float64.(report.tau_se) - Float64.(r[:, 5])) < 1e-5
    @test loglikelihood(fit) ≈ metrics[1] atol = 1e-6 rtol = 0
    @test only(fit.γ) ≈ metrics[2] atol = 1e-4 rtol = 0
    @test_throws ArgumentError extract_cutpoints(fit, Y)

    # Check the structured rank entry point against the existing explicit link.
    y = [1 2 3 1 2 3 1 2 3 1 2 3; 1 2 3 4 2 4 3 1 1 3 4 2]
    groups = repeat(1:6; inner = 2)
    sources = [
        SourceCovariance([0.6^abs(i-j) for i in 1:6, j in 1:6]; groups, name = :phy, mode = :indep),
        SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name = :tip, mode = :indep),
    ]
    options = (; ranks = (phy = [0], tip = [0]), criterion = :bic, site_groups = groups, iterations = 0)
    selected = select_lv(y, sources; options..., family = ordinal_probit())
    native = select_lv(y, sources; options..., family = Ordinal(), link = ProbitLink())
    @test only(selected.attempts).fit.link isa ProbitLink
    @test only(selected.attempts).loglik == only(native.attempts).loglik
    @test_throws ArgumentError select_lv(y, sources; options..., family = ordinal_probit(), link = LogitLink())
end
