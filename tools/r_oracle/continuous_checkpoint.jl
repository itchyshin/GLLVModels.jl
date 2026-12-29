# Use the frozen Beta and Gamma matrices already used by the parity suite.
using DelimitedFiles, GLLVModels, SHA, Test, TOML
import Distributions

kind, directory = ARGS
fixtures = joinpath(@__DIR__, "../../test/fixtures")
case = TOML.parsefile(joinpath(fixtures, "frozen_parity_739.toml"))[kind]
path = joinpath(fixtures, case["data_file"])
p, n = case["n_trait"], case["n_unit"]
data = readdlm(path, ',', Float64; skipstart = 1)
labels = string.(collect('a':'e'))
table = (unit = Int.(data[:, 1]), response = labels[Int.(data[:, 2])], value = data[:, 3])
Y = reshape(table.value, p, n)
is_beta = kind == "beta"
family = is_beta ? Distributions.Beta() : Distributions.Gamma()
options = is_beta ? (; g_tol = 1e-7, iterations = 800) : (; disp_group = :species)
formula = :(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 1, unique = false))
wide = (unit = 1:n, a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :], e = Y[5, :])

@testset "Continuous $kind per-response-dispersion parity" begin
    @test bytes2hex(sha256(read(path))) == case["data_sha256"]
    @test table.unit == repeat(1:n; inner = p)
    @test table.response == repeat(labels, n)
    fit = gllvm(@formula(value ~ 1), table; family, K = 1, response = :response,
                unit = :unit, options...)
    legacy = fit_gllvm(Y; family, K = 1, options...)
    @test fit.converged && legacy.converged
    @test fit isa (is_beta ? BetaGroupedFit : GammaGroupedFit)
    @test fit.link isa (is_beta ? LogitLink : LogLink)
    @test loglikelihood(fit) == loglikelihood(legacy)

    wide_fit = is_beta ? gllvm(formula, wide; family, unit = :unit) :
                         gllvm(formula, wide; family, unit = :unit, disp_group = :species)
    @test typeof(wide_fit) == typeof(fit)
    @test wide_fit.converged
    @test loglikelihood(wide_fit) ≈ loglikelihood(fit) rtol = 1e-6
    @test all(isapprox.(predict(wide_fit, Y), predict(fit, Y); atol = 1e-3, rtol = 1e-3))
    @test_throws ArgumentError gllvm(:(responses(a, b, c, d, e) ~ 1 + latent(1 | unit)),
                                     wide; family, unit = :unit)
    if !is_beta
        shared = gllvm(formula, wide; family, unit = :unit)
        shared_legacy = fit_gllvm(Y; family, K = 1)
        @test shared isa GammaFit
        @test loglikelihood(shared) == loglikelihood(shared_legacy)
        @test predict(shared, Y) == predict(shared_legacy, Y)
    end

    metrics, header = readdlm(joinpath(directory, "r-fit-metrics.csv"), ',', Float64; header = true)
    @test vec(header) == ["loglik", "nobs", "dof", "aic", "bic"]
    ll, nn, k, aa, bb = vec(metrics)
    @info "Absolute continuous log-likelihood difference" kind error = abs(loglikelihood(fit) - ll)
    @test loglikelihood(fit) ≈ ll rtol = 1e-6
    @test nobs(fit, Y) == nn == length(Y)
    @test dof(fit) == k == 3 * p
    @test aic(fit) ≈ aa rtol = 1e-6
    @test bic(fit, Y) ≈ bb rtol = 1e-6

    reference, header = readdlm(joinpath(directory, "r-rows.csv"), ',', Any; header = true)
    @test vec(header) == ["unit", "response", "link", "mean", "fixed_link", "dispersion", "cdf"]
    index = Dict(label => i for (i, label) in enumerate(labels))
    positions = [(index[label], unit) for (unit, label) in eachrow(reference[:, 1:2])]
    @test length(unique(positions)) == p * n
    aligned(x) = [x[i, j] for (i, j) in positions]
    link = predict(fit, Y; type = :link, modes = :training)
    means = predict(fit, Y; type = :response, modes = :training)
    @test predict(fit, Y) == predict(fit, Y; type = :response, modes = :refit)
    @test fitted(fit, Y) ≈ means
    fixed = repeat(coef(fit), 1, n)
    shape = repeat((is_beta ? fit.φ : fit.α)[fit.group], 1, n)
    dist = is_beta ? Distributions.Beta.(means .* shape, (1 .- means) .* shape) :
                     Distributions.Gamma.(shape, means ./ shape)
    cdf = Distributions.cdf.(dist, Y)
    rq = residuals(fit, Y)
    @test Distributions.cdf.(Ref(Distributions.Normal()), rq) ≈ cdf
    for (matrix, col) in ((link, 3), (means, 4), (fixed, 5), (shape, 6), (cdf, 7))
        error = maximum(abs.(aligned(matrix) .- reference[:, col]))
        @info "Maximum absolute continuous fit difference" kind quantity = header[col] error
        @test all(isapprox.(aligned(matrix), reference[:, col]; atol = 1e-3, rtol = 1e-3))
    end
    covariance = fit.Λ * fit.Λ'
    r_covariance = readdlm(joinpath(directory, "r-covariance.csv"), ',', Float64)
    @info "Maximum absolute continuous covariance difference" kind error = maximum(abs.(covariance .- r_covariance))
    @test all(isapprox.(covariance, r_covariance; atol = 1e-3, rtol = 1e-3))
end
