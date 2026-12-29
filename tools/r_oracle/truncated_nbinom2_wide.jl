using DelimitedFiles, GLLVModels, Test

out = only(ARGS)
@testset "Wide zero-truncated NB2 with known offsets" begin
    for key in ("complete", "masked")
        values = readdlm(joinpath(out, "$key-data.csv"), ',', Any; skipstart = 1)
        col(j) = Union{Missing,Int}[x == "NA" ? missing : Int(x) for x in values[:, j]]
        data = (; unit = Int.(values[:, 1]), a = col(3), b = col(4), c = col(5))
        Y = permutedims(hcat(data.a, data.b, data.c))
        offset = reshape(Float64.(values[:, 2]), 1, :)
        family = truncated_nbinom2()
        formula = :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
        fit = gllvm(formula, data; unit = :unit, family, offset)
        @test fit.converged
        @test fit isa TruncatedNegBin2PerTraitFit
        matched = fit_gllvm(Y; K = 1, family, offset, disp_group = :species)
        @test loglikelihood(fit) == loglikelihood(matched)
        @test fit.Λ == matched.Λ
        @test fit.r == matched.r
        r_cov = readdlm(joinpath(out, "$key-cov.csv"), ',', Float64; skipstart = 1)
        r_ll, nobs = vec(readdlm(joinpath(out, "$key-fit.csv"), ',', Float64; skipstart = 1))
        @test count(!ismissing, Y) == nobs
        covariance_gap = maximum(abs, fit.Λ * fit.Λ' - r_cov)
        likelihood_gap = abs(loglikelihood(fit) - r_ll)
        @info "Wide truncated NB2 versus pinned R" key covariance_gap likelihood_gap
        @test covariance_gap < 5e-4
        @test likelihood_gap < 2e-5
    end
end
