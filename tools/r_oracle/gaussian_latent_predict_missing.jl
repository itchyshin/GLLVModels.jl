using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
function csv(name)
    data, names = readdlm(joinpath(out, name * ".csv"), ',', Any; header = true)
    return data, Tuple(Symbol.(vec(names)))
end

readvalue(x) = x == "NA" ? missing : Float64(x)
wide_data, _ = csv("wide")
wide = (unit = Int.(wide_data[:, 1]), a = readvalue.(wide_data[:, 2]),
        b = readvalue.(wide_data[:, 3]), c = readvalue.(wide_data[:, 4]),
        d = readvalue.(wide_data[:, 5]))
long_data, _ = csv("long")
long = (unit = Int.(long_data[:, 1]), response = String.(long_data[:, 2]),
        value = readvalue.(long_data[:, 3]))

@testset "Latent Gaussian missing-response uncertainty" begin
    for rank in 1:2, layout in ("wide", "long")
        policy = miss_control(response = "include")
        fit = if layout == "wide"
            formula = :(responses(a,b,c,d) ~ 1 + latent(1 | unit, d = $rank, unique = false))
            gllvm(formula, wide; unit = :unit, missing = policy)
        else
            gllvm(@formula(value ~ 1), long; K = rank, unit = :unit, response = :response,
                  keep_data = true, missing = policy)
        end
        base = layout == "wide" ? fit.fit : fit
        expected_metrics, _ = csv("$layout-$rank-metrics")
        @test nobs(fit) == expected_metrics[1, 2] == 376
        @test loglikelihood(fit) ≈ expected_metrics[1, 1] atol = 1e-6 rtol = 0
        @test base.model.K == rank
        for route in (:quad, :joint, :joint_load)
            expected, columns = csv("$layout-$rank-$route")
            got = predict_missing(fit; se = true, se_route = route, format = :r_table)
            @test keys(got) == columns
            @test length(got.est) == 8
            for (j, col) in pairs(columns)
                if j <= 4
                    @test got[col] == expected[:, j]
                else
                    @test got[col] ≈ Float64.(expected[:, j]) atol = 1e-5 rtol = 0
                end
            end
            @test got == predict_missing(fit; type = "response", se = true,
                                          se_route = route, format = :r_table)
            @test got.se_prediction ≈ hypot.(got.se_confidence, base.pars.σ_eps)
        end
        q = predict_missing(fit; se = true)
        j = predict_missing(fit; se = true, se_route = :joint)
        l = predict_missing(fit; se = true, se_route = :joint_load)
        @test q == predict_missing(fit; se = true, se_route = :quad)
        no_measurements = q.unit .== 23
        @test count(no_measurements) == 4
        @test q.se_confidence[no_measurements] ≈ j.se_confidence[no_measurements]
        @test j.se_confidence[no_measurements] ≈ l.se_confidence[no_measurements]
        @test norm(q.se_confidence - j.se_confidence) > 1e-4
        @test norm(j.se_confidence - l.se_confidence) > 1e-4
    end
end
