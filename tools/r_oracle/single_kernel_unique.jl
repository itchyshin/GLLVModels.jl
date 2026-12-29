using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
K, names = readdlm(joinpath(out, "kernel.csv"), ',', Float64; header = true)
kernel_labels = vec(names)
data = readdlm(joinpath(out, "latent-unique-data.csv"), ',', Any; skipstart = 1)
long = (; unit = Int.(data[:, 1]), cluster = String.(data[:, 2]),
         response = String.(data[:, 3]), value = Float64.(data[:, 4]))
fit = gllvm(:(value ~ 0 + response + kernel_latent(cluster, K; name = "cross",
                                                       unique = true, rho = 0.72)),
            long; unit = :unit, response = :response, kernel_env = (; K), kernel_labels,
            g_tol = 1e-8, iterations = 2000)
expected = readdlm(joinpath(out, "latent-unique-cov.csv"), ',', Float64; skipstart = 1)
stats = readdlm(joinpath(out, "latent-unique-stats.csv"), ',', Float64; skipstart = 1)
@testset "Pinned attenuated latent and unique components" begin
    @test fit.converged && fit.hessian_positive_definite
    @test only(fit.sources).unique
    @test only(fit.sources).rank == 1
    @test only(fit.sources).covariance ≈ 0.72K + 0.28Diagonal(diag(K)) atol = 1e-14
    @test abs(fit.loglik - stats[1]) < 1e-6
    @test abs(fit.sigma_eps - stats[2]) < 2e-5
    @test maximum(abs, only(fit.trait_covariances) - expected) < 2e-5
end
