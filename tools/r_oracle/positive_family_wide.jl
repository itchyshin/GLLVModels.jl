using DelimitedFiles, GLLVModels, Test

out = only(ARGS)
@testset "Wide positive-response fits with an offset" begin
    for (name, family) in (("exp", exponential()), ("ztp", truncated_poisson()))
        for case in ("complete", "masked")
            key = "$name-$case"
            values = readdlm(joinpath(out, "$key-data.csv"), ',', Any; skipstart = 1)
            col(j) = Union{Missing,Float64}[x == "NA" ? missing : Float64(x) for x in values[:, j]]
            table = (; id = Int.(values[:, 1]), a = col(3), b = col(4), c = col(5))
            Y = permutedims(hcat(table.a, table.b, table.c))
            offset = name == "ztp" ? reshape(Float64.(values[:, 2]), 1, :) : nothing
            formula = :(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false))
            if name == "exp" && case == "complete"
                @test_throws ArgumentError gllvm(formula, table; unit = :id, family, offset = 0.1)
            end
            fit = gllvm(formula, table; unit = :id, family, offset)
            @test fit.converged
            matched = fit_gllvm(Y; K = 1, family, offset)
            @test loglikelihood(fit) == loglikelihood(matched)
            @test fit.Λ == matched.Λ
            if name == "ztp"
                long = (unit = repeat(table.id; inner = 3),
                        response = repeat(["a", "b", "c"], length(table.id)),
                        value = vec(Y))
                long_fit = gllvm(@formula(value ~ 1), long;
                                 K = 1, unit = :unit, response = :response, family, offset)
                @test long_fit.converged
                @test loglikelihood(long_fit) == loglikelihood(fit)
                @test long_fit.Λ * long_fit.Λ' == fit.Λ * fit.Λ'
            end
            r_cov = readdlm(joinpath(out, "$key-cov.csv"), ',', Float64; skipstart = 1)
            r_ll, nobs = vec(readdlm(joinpath(out, "$key-fit.csv"), ',', Float64; skipstart = 1))
            @test count(!ismissing, Y) == nobs
            covariance_gap = maximum(abs, fit.Λ * fit.Λ' - r_cov)
            likelihood_gap = abs(loglikelihood(fit) - r_ll)
            @info "Wide positive-response fit against pinned R" key covariance_gap likelihood_gap
            @test covariance_gap < 5e-4
            @test likelihood_gap < 2e-5
        end
    end
end
