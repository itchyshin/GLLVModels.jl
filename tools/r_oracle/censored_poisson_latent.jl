using DelimitedFiles, GLLVModels, Test

out = only(ARGS)
@testset "Long censored Poisson with latent effects" begin
    for key in ("complete", "masked")
        values = readdlm(joinpath(out, "$key-data.csv"), ',', Any; skipstart = 1)
        flag = Union{Missing,Int}[x == "NA" ? missing : Int(x) for x in values[:, 5]]
        rows = (; unit = Int.(values[:, 1]), response = String.(values[:, 3]),
                 value = Int.(values[:, 4]), flag)
        fit = gllvm(@formula(value ~ 1), rows; K = 1,
                    response = :response, unit = :unit, family = censored_poisson(), censored = :flag)
        @test fit.converged
        @test size(fit.Λ) == (3, 1)
        r_cov = readdlm(joinpath(out, "$key-cov.csv"), ',', Float64; skipstart = 1)
        r_ll, nobs = vec(readdlm(joinpath(out, "$key-fit.csv"), ',', Float64; skipstart = 1))
        @test count(!ismissing, flag) == nobs
        covariance_gap = maximum(abs, fit.Λ * fit.Λ' - r_cov)
        likelihood_gap = abs(loglikelihood(fit) - r_ll)
        @info "Latent censored Poisson against pinned R" key covariance_gap likelihood_gap
        @test covariance_gap < 1e-4
        @test likelihood_gap < 1e-6
        if key == "complete"
            shifted = gllvm(@formula(value ~ 1), rows; K = 1, offset = 0.1,
                            response = :response, unit = :unit, family = censored_poisson(), censored = :flag)
            @test loglikelihood(shifted) ≈ loglikelihood(fit) atol = 1e-6 rtol = 0
            @test shifted.β .+ 0.1 ≈ fit.β atol = 1e-5 rtol = 0
        end
    end
end
