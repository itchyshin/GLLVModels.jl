# Compare the public and native per-response-dispersion NB2 fits to the R oracle.
using DelimitedFiles, GLLVModels, Random, SHA, Statistics, Test, TOML
import Distributions

directory = only(ARGS)
fixture = TOML.parsefile(joinpath(@__DIR__, "../../test/parity/fixtures/nb2_smoke_data.toml"))
p, n, K = fixture["p"], fixture["n"], fixture["K"]
Y = reshape(Int.(fixture["Y_column_major"]), p, n)
labels = string.(collect('a':'e'))
table = (unit = repeat(1:n; inner = p), response = repeat(labels, n), value = vec(Y))
reference, header = readdlm(joinpath(directory, "r-rows.csv"), ',', Any; header = true)
lookup = Dict(label => i for (i, label) in enumerate(labels))
keys = [(lookup[label], unit) for (unit, label) in eachrow(reference[:, 1:2])]
aligned(matrix) = [matrix[i, j] for (i, j) in keys]

@testset "NB2 with per-response dispersion and a two-axis latent term" begin
    @test bytes2hex(sha256(reinterpret(UInt8, vec(Float64.(Y))))) ==
          fixture["data_sha256"] == "2bf2d819802a66e9836600caefec6e50802cac047db5d1a14611b4152ff1837c"
    @test vec(header) == ["unit", "response", "link", "mean", "fixed_link", "size", "cdf_lower", "cdf_upper"]
    @test sort(keys) == sort(vec([(i, j) for i in 1:p, j in 1:n]))
    family = nbinom2()
    fit = gllvm(@formula(value ~ 1), table; family, K, response = :response, unit = :unit,
                g_tol = 1e-7, iterations = 800)
    legacy = fit_gllvm(Y; family = GLLVModels.NegativeBinomial(), K, disp_group = :species, g_tol = 1e-7, iterations = 800)
    @test fit isa NBGroupedFit
    @test fit.converged && legacy.converged
    @test loglikelihood(fit) == loglikelihood(legacy)
    @test predict(fit, Y) == predict(legacy, Y)
    @test all(!, fit.dispersion_boundary)
    @test length(fit.r_group) == p

    wide = (unit = 1:n, a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :], e = Y[5, :])
    wide_formula = :(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 2, unique = false))
    wide_fit = gllvm(wide_formula, wide; unit = :unit, family)
    @test wide_fit isa NBGroupedFit && wide_fit.converged
    @test loglikelihood(wide_fit) ≈ loglikelihood(legacy) rtol = 1e-6
    @test all(isapprox.(predict(wide_fit, Y), predict(legacy, Y); atol = 1e-3, rtol = 1e-3))
    @test_throws ArgumentError gllvm(:(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 2)),
                                     wide; unit = :unit, family)
    shared = gllvm(@formula(value ~ 1), table; family, K, response = :response, unit = :unit,
                   disp_group = nothing)
    shared_legacy = fit_gllvm(Y; family, K)
    @test shared isa typeof(shared_legacy) && shared.converged && shared_legacy.converged
    @test loglikelihood(shared) == loglikelihood(shared_legacy)
    @test predict(shared, Y) == predict(shared_legacy, Y)


    metrics, names = readdlm(joinpath(directory, "r-fit-metrics.csv"), ',', Float64; header = true)
    @test vec(names) == ["loglik", "nobs", "dof", "aic", "bic"]
    r_loglik, r_nobs, r_dof, r_aic, r_bic = vec(metrics)
    @info "Absolute NB2 log-likelihood difference" error = abs(loglikelihood(fit) - r_loglik)
    @test loglikelihood(fit) ≈ r_loglik rtol = 1e-6
    @test nobs(fit, Y) == r_nobs == length(Y)
    @test dof(fit) == r_dof == p * (2 + K) - div(K * (K - 1), 2)
    @test aic(fit) ≈ r_aic rtol = 1e-6
    @test bic(fit, Y) ≈ r_bic rtol = 1e-6

    r_covariance = readdlm(joinpath(directory, "r-covariance.csv"), ',', Float64)
    covariance = fit.Λ * fit.Λ'
    @info "Maximum absolute NB2 covariance difference" error = maximum(abs.(covariance .- r_covariance))
    @test all(isapprox.(covariance, r_covariance; atol = 1e-3, rtol = 1e-3))
    link = predict(fit, Y; type = :link, modes = :training)
    means = predict(fit, Y; type = :response, modes = :training)
    @test predict(fit, Y) == predict(fit, Y; type = :response, modes = :refit)
    @test fitted(fit, Y) ≈ means
    @test exp.(link) ≈ means
    fixed = repeat(fit.β, 1, n)
    size_per_cell = repeat(fit.r_group[fit.group], 1, n)
    dist = Distributions.NegativeBinomial.(size_per_cell, size_per_cell ./ (size_per_cell .+ means))
    lower = Distributions.cdf.(dist, Y .- 1)
    upper = Distributions.cdf.(dist, Y)
    for (matrix, col) in ((link, 3), (means, 4), (fixed, 5), (size_per_cell, 6), (lower, 7), (upper, 8))
        error = maximum(abs.(aligned(matrix) .- reference[:, col]))
        @info "Maximum absolute NB2 difference" quantity = header[col] error
        @test all(isapprox.(aligned(matrix), reference[:, col]; atol = 1e-3, rtol = 1e-3))
    end
    rq = residuals(fit, Y; type = :dunnsmyth, rng = MersenneTwister(92))
    u = Distributions.cdf.(Ref(Distributions.Normal()), rq)
    @test all(lower .- eps() .<= u .<= upper .+ eps())
    health = fit_diagnostic_table(fit; y = Y)
    @test Dict(zip(health.check, health.status))["converged"] == :pass
    r_health, _ = readdlm(joinpath(directory, "r-health.csv"), ',', String; header = true)
    @test Dict(component => status for (component, status) in eachrow(r_health))["convergence_status"] == "PASS"
end
