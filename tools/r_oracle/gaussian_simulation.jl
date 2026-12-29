# Run after gaussian_postfit.R with its optional output directory argument.
using DelimitedFiles, GLLVModels, LinearAlgebra, Random, Statistics, Test

input, directory = ARGS
values = readdlm(input, ',', Float64; skipstart = 1)
wide = (id = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3], c = values[:, 4])
fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)), wide; unit = :id)
rng() = MersenneTwister(62)
p, n = size(fit.responses)
nsim = 128
@testset "Gaussian simulation of stored training units" begin
    @test fit.fit.converged
    @test size(simulate(fit; rng = rng())) == (p, n, 1)
    marginal = simulate(fit; nsim, rng = rng())
    conditional = simulate(fit; nsim, condition_on_RE = true, rng = rng())
    @test size(marginal) == size(conditional) == (p, n, nsim)
    @test marginal == simulate(fit; nsim, condition_on_RE = false, rng = rng())
    @test marginal[:, :, 1] == simulate(fit.fit, n; rng = rng(), X = fit.design)
    @test reshape(marginal, p * n, nsim) == simulate(fit; nsim, format = :matrix, rng = rng())
    @test_throws ArgumentError simulate(fit; nsim = 0)
    @test_throws ArgumentError simulate(fit; nsim = true)
    @test_throws ArgumentError simulate(fit; nsim = 2.5)
    @test_throws ArgumentError simulate(fit; format = :unsupported)
    marginal_covariance = readdlm(joinpath(directory, "r-marginal-covariance.csv"), ',', Float64)
    conditional_covariance = readdlm(joinpath(directory, "r-conditional-covariance.csv"), ',', Float64)
    @test marginal_covariance ≈ fit.fit.pars.Λ * fit.fit.pars.Λ' + fit.fit.pars.σ_eps^2 * I atol = 1e-4
    @test conditional_covariance ≈ fit.fit.pars.σ_eps^2 * I atol = 1e-4
    for (name, draws, mu, target) in (("conditional", conditional, predict(fit), conditional_covariance),
                                       ("marginal", marginal, predict(fit; re_form = :zero), marginal_covariance))
        centered = reshape(draws .- mu, p, n * nsim)
        se_cov = sqrt.((diag(target) * diag(target)' .+ target .^ 2) ./ size(centered, 2))
        standardized_mean = maximum(abs.(vec(mean(centered; dims = 2))) ./ sqrt.(diag(target) / size(centered, 2)))
        standardized_covariance = maximum(abs.(cov(centered; dims = 2) .- target) ./ se_cov)
        @info "Gaussian simulation moment differences in standard errors" mode = name standardized_mean standardized_covariance
        @test standardized_mean < 6
        @test standardized_covariance < 6
    end
end
