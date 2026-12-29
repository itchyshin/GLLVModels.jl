# Compare the Julia Bernoulli fit against binomial_checkpoint.R.
using DelimitedFiles, Distributions, GLLVModels, Random, Test

directory = only(ARGS)
data, header = readdlm(joinpath(directory, "responses.csv"), ',', Any; header = true)
reference, reference_header = readdlm(joinpath(directory, "r-rows.csv"), ',', Any; header = true)
table = (unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = Int.(data[:, 3]))
responses = sort(unique(table.response))
units = sort(unique(table.unit))
response_index = Dict(label => idx for (idx, label) in enumerate(responses))
unit_index = Dict(label => idx for (idx, label) in enumerate(units))
Y = Matrix{Int}(undef, length(responses), length(units))
for (unit, response, value) in zip(table.unit, table.response, table.value)
    Y[response_index[response], unit_index[unit]] = value
end
keys = [(response_index[label], unit_index[unit]) for (unit, label) in eachrow(reference[:, 1:2])]
row_values(matrix) = [matrix[i, j] for (i, j) in keys]

@testset "One-axis Bernoulli Laplace parity" begin
    @test vec(header) == ["unit", "response", "value"]
    @test vec(reference_header) == ["unit", "response", "link", "probability",
                                    "fixed_link", "pearson", "cdf_lower", "cdf_upper"]
    @test sort(keys) == sort(vec([(i, j) for i in axes(Y, 1), j in axes(Y, 2)]))
    fit = gllvm(@formula(value ~ 1), table; family = Binomial(), K = 1,
                response = :response, unit = :unit, hessian = :observed)
    legacy = fit_binomial_gllvm(Y; K = 1, hessian = :observed)
    @test fit.converged && legacy.converged
    @test fit.link isa LogitLink
    @test size(fit.Λ) == (length(responses), 1)
    @test loglikelihood(fit) == loglikelihood(legacy)
    @test predict(fit, Y) == predict(legacy, Y)
    wide = (unit = units, a = Y[1, :], b = Y[2, :], c = Y[3, :])
    wide_formula = :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
    wide_fit = gllvm(wide_formula, wide; family = Binomial(), unit = :unit)
    @test wide_fit isa typeof(legacy)
    @test loglikelihood(wide_fit) ≈ loglikelihood(legacy) atol = 1e-8 rtol = 0
    @test predict(wide_fit, Y) ≈ predict(legacy, Y)
    @test_throws ArgumentError gllvm(wide_formula, wide; family = Binomial(2, 0.5), unit = :unit)
    @test_throws ArgumentError gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit)),
                                     wide; family = Binomial(), unit = :unit)
    @test_throws ArgumentError gllvm(wide_formula, merge(wide, (a = wide.a .+ 1,));
                                     family = Binomial(), unit = :unit)

    metrics, names = readdlm(joinpath(directory, "r-fit-metrics.csv"), ',', Float64; header = true)
    @test vec(names) == ["loglik", "nobs", "dof", "aic", "bic"]
    r_loglik, r_nobs, r_dof, r_aic, r_bic = vec(metrics)
    @info "Absolute Bernoulli log-likelihood difference" error = abs(loglikelihood(fit) - r_loglik)
    @test loglikelihood(fit) ≈ r_loglik rtol = 1e-6
    @test nobs(fit, Y) == r_nobs == length(Y)
    @test dof(fit) == r_dof == 2 * length(responses)
    @test aic(fit) ≈ r_aic rtol = 1e-6
    @test bic(fit, Y) ≈ r_bic rtol = 1e-6

    r_covariance = readdlm(joinpath(directory, "r-covariance.csv"), ',', Float64)
    covariance = fit.Λ * fit.Λ'
    @info "Maximum absolute Bernoulli covariance difference" error = maximum(abs.(covariance .- r_covariance))
    @test all(isapprox.(covariance, r_covariance; atol = 1e-4, rtol = 1e-4))
    link = predict(fit, Y; type = :link, modes = :training)
    probability = predict(fit, Y; type = :response, modes = :training)
    @test predict(fit, Y) == predict(fit, Y; type = :response, modes = :refit)
    @test fitted(fit, Y) ≈ probability
    @test probability ≈ 1 ./ (1 .+ exp.(-link))
    fixed_link = repeat(fit.β, 1, size(Y, 2))
    pearson = residuals(fit, Y; type = :pearson)
    @test pearson ≈ (Y .- probability) ./ sqrt.(probability .* (1 .- probability))
    lower = cdf.(Binomial.(1, probability), Y .- 1)
    upper = cdf.(Binomial.(1, probability), Y)
    for (matrix, column) in ((link, 3), (probability, 4), (fixed_link, 5), (pearson, 6), (lower, 7), (upper, 8))
        error = maximum(abs.(row_values(matrix) .- reference[:, column]))
        @info "Maximum absolute Bernoulli difference" quantity = reference_header[column] error
        @test all(isapprox.(row_values(matrix), reference[:, column]; atol = 1e-4, rtol = 1e-4))
    end
    ds = residuals(fit, Y; type = :dunnsmyth, rng = MersenneTwister(92))
    @test ds == residuals(fit, Y; rng = MersenneTwister(92))
    pit = cdf.(Ref(Normal()), ds)
    @test all(lower .- eps() .<= pit .<= upper .+ eps())
    health = fit_diagnostic_table(fit; y = Y)
    statuses = Dict(zip(health.check, health.status))
    @test statuses["converged"] == :pass
    @test statuses["loadings_finite"] == :pass
    r_health, _ = readdlm(joinpath(directory, "r-health.csv"), ',', String; header = true)
    r_statuses = Dict(component => status for (component, status) in eachrow(r_health))
    @test r_statuses["optimizer_convergence"] == "PASS"
    @test r_statuses["pd_hessian"] == "PASS"
    @test r_statuses["max_gradient"] == "PASS"
    @test statuses["pd_hessian"] == :unavailable
    @test statuses["gradient_ok"] == :unavailable
end
