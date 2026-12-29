# Compare fixed effects and model criteria from the ordinary wide Gaussian fit.
using DelimitedFiles, GLLVModels, LinearAlgebra, Test

input, directory = ARGS
values, header = readdlm(input, ',', Float64; header = true)
@assert vec(header) == ["id", "a", "b", "c"]
wide = (id = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3], c = values[:, 4])
fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)), wide; unit = :id)

@testset "Wide Gaussian fixed effects and model criteria" begin
    @test fit.fit.converged
    estimates, names = readdlm(joinpath(directory, "r-coef.csv"), ',', Any; header = true)
    @test vec(names) == ["response", "estimate"]
    @test estimates[:, 1] == fit.traits
    @test coef(fit) == coef(fit.fit)
    @test all(isapprox.(coef(fit), estimates[:, 2]; atol = 1e-5, rtol = 0))
    full = vcov(fit)
    @test full == vcov(fit.fit, fit.responses; X = fit.design)
    @test size(full) == (dof(fit), dof(fit))
    selected = vcov(fit; parm = :fixed)
    @test selected == vcov(fit; parm = ["beta[1]", "beta[2]", "beta[3]"])
    @test selected == full[1:3, 1:3]
    for (what, actual, tolerance) in (("covariance", selected, 1e-6),
                                     ("correlation", vcov(fit; parm = :fixed, corr = true), 1e-5))
        reference = readdlm(joinpath(directory, "r-fixed-$what.csv"), ',', Float64)
        @info "Maximum Gaussian fixed-effect difference" what error = maximum(abs.(actual .- reference))
        @test size(actual) == size(reference) == (3, 3)
        @test maximum(abs.(actual .- reference)) < tolerance
    end
    @test diag(vcov(fit; parm = :fixed, corr = true)) == ones(3)
    @test_throws ArgumentError vcov(fit; parm = :does_not_exist)
    metrics, names = readdlm(joinpath(directory, "r-gaussian-metrics.csv"), ',', Float64; header = true)
    @test vec(names) == ["loglik", "nobs", "dof", "aic", "bic", "deviance"]
    r_loglik, r_nobs, r_dof, r_aic, r_bic, r_deviance = vec(metrics)
    @test loglikelihood(fit) ≈ r_loglik atol = 1e-6
    @test nobs(fit) == r_nobs == length(fit.responses)
    @test dof(fit) == r_dof == 7
    @test aic(fit) ≈ r_aic atol = 1e-6
    @test bic(fit) ≈ r_bic atol = 1e-6
    @test deviance(fit) ≈ r_deviance atol = 1e-6
end
