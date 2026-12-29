using DelimitedFiles, GLLVModels, Test

out = only(ARGS)
function csv(name)
    data, names = readdlm(joinpath(out, name * ".csv"), ',', Any; header = true)
    return data, Tuple(Symbol.(vec(names)))
end

readvalue(x) = x == "NA" ? missing : Float64(x)
wide_data, _ = csv("wide-data")
wide = (unit = String.(wide_data[:, 1]), a = readvalue.(wide_data[:, 2]),
        b = readvalue.(wide_data[:, 3]))
long_data, _ = csv("long-data")
long = (unit = String.(long_data[:, 1]), response = String.(long_data[:, 2]),
        value = readvalue.(long_data[:, 3]), x = Float64.(long_data[:, 4]))

@testset "Gaussian missing-response points and standard errors" begin
    for layout in ("wide", "long"), policy in ("include", "drop")
        control = miss_control(response = policy)
        fit = if layout == "wide"
            gllvm(:(responses(a,b) ~ 1), wide; unit = :unit, missing = control)
        else
            gllvm(@formula(value ~ 1 + x), long; K = 0, unit = :unit, response = :response,
                  keep_data = true, missing = control)
        end
        expected, cols = csv("$layout-$policy")
        metrics, _ = csv("$layout-$policy-fit")
        @test nobs(fit) == metrics[1, 2] == 44
        @test loglikelihood(fit) ≈ metrics[1, 1] atol = 1e-7
        got = predict_missing(fit; se = true, format = :r_table)
        @test keys(got) == cols
        @test length(got.est) == (policy == "include" ? 4 : 0)
        @test predict_missing(fit; type = "response", format = :r_table).est == got.est
        for (i, col) in pairs(cols)
            if i <= 4
                @test got[col] == expected[:, i]
            else
                @test got[col] ≈ Float64.(expected[:, i]) atol = 2e-7 rtol = 0
            end
        end
        preferred = predict_missing(fit)
        @test keys(preferred) == (:original_row, :model_row, :unit, :response, :est)
        @test preferred.est == got.est
        @test all(got.se_prediction .> got.se_confidence)
        @test_throws ArgumentError predict_missing(fit; type = :invalid)
        @test_throws ArgumentError predict_missing(fit; se = true, se_route = :joint)
        @test_throws ArgumentError predict_missing(fit; se_route = :unknown)
        if policy == "include"
            @test length(unique(got.unit)) == 3
            if layout == "wide"
                @test got.original_row == [2, 3, 23, 23]
                @test got.model_row == [3, 6, 45, 46]
            else
                @test got.original_row == [24, 36, 38, 48] == got.model_row
                @test all(ismissing, long.value[got.original_row])
            end
        end
    end
    old = gllvm(:(traits(a,b) ~ 1), wide; unit = :unit)
    @test length(predict_missing(old).est) == 4
    @test_throws ArgumentError predict_missing(gllvm(@formula(value ~ 1 + x), long;
                                                    K = 0, unit = :unit, response = :response))
end
