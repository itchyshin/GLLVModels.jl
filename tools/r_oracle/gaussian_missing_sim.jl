using DelimitedFiles, GLLVModels, Random, Test

out = only(ARGS)
function csv(name)
    data, names = readdlm(joinpath(out, name * ".csv"), ',', Any; header = true)
    return data, Tuple(Symbol.(vec(names)))
end

readvalue(x) = x == "NA" ? missing : Float64(x)
function wide_data(name)
    data, _ = csv(name)
    return (unit = Int.(data[:, 1]), a = readvalue.(data[:, 2]),
            b = readvalue.(data[:, 3]), c = readvalue.(data[:, 4]), d = readvalue.(data[:, 5]))
end
wide = wide_data("wide")
long_data, _ = csv("long")
long = (unit = Int.(long_data[:, 1]), response = String.(long_data[:, 2]),
        value = readvalue.(long_data[:, 3]))

function compare_report(got, name)
    expected, columns = csv(name)
    @test keys(got) == columns
    @test length(got.est) == size(expected, 1)
    for (j, col) in pairs(columns)
        if j <= 4
            @test got[col] == expected[:, j]
        else
            @test got[col] ≈ Float64.(expected[:, j]) atol = 1e-5 rtol = 0
        end
    end
end

@testset "Gaussian missing-response simulation" begin
    for rank in 1:2, layout in ("wide", "long")
        missing = miss_control(response = "include")
        fit = if layout == "wide"
            formula = :(responses(a,b,c,d) ~ 1 + latent(1 | unit, d = $rank, unique = false))
            gllvm(formula, wide; unit = :unit, missing)
        else
            gllvm(@formula(value ~ 1), long; K = rank, unit = :unit, response = :response,
                  keep_data = true, missing)
        end
        options = (; se = true, se_route = :sim, format = :r_table, n_sim = 128, sim_seed = 7159)
        Random.seed!(465)
        expected_rng = rand()
        Random.seed!(465)
        got = predict_missing(fit; options...)
        @test rand() == expected_rng
        compare_report(got, "$layout-$rank-sim")
        @test got == predict_missing(fit; options..., type = "response")
        @test got.est == predict_missing(fit; format = :r_table).est
        @test all(got.q_lo_conf .< got.q_lo_conf90)
        @test all(got.q_hi_pred90 .< got.q_hi_pred)
    end

    partial = wide_data("partial")
    formula = :(responses(a,b,c,d) ~ 1 + latent(1 | unit, d = 2, unique = false))
    fit = gllvm(formula, partial; unit = :unit, missing = miss_control(response = "include"))
    sim = predict_missing(fit; se = true, se_route = :sim, n_sim = 32,
                          sim_seed = 190, format = :r_table)
    compare_report(sim, "partial-include")
    @test Set(sim.trait) == Set(["a", "b"])
    @test sim.original_row == [94, 95]
    a = predict_missing(fit; se = true, se_route = :sim, n_sim = 32)
    b = predict_missing(fit; se = true, se_route = :sim, n_sim = 32)
    @test a == b
    @test predict_missing(fit; se = true, se_route = :sim) ==
          predict_missing(fit; se = true, se_route = :sim, n_sim = 2000)
    @test_throws ArgumentError predict_missing(fit; se = true, se_route = :sim, n_sim = 1)
    @test_throws ArgumentError predict_missing(fit; se = true, se_route = :sim, n_sim = Inf)
    @test_throws ArgumentError predict_missing(fit; se = true, se_route = :sim, sim_seed = Inf)

    drop = gllvm(formula, partial; unit = :unit, missing = miss_control())
    empty = predict_missing(drop; se = true, se_route = :sim, format = :r_table, n_sim = 1)
    compare_report(empty, "partial-drop")
    @test all(isempty, values(empty))
    rank_zero = :(responses(a,b,c,d) ~ 1)
    no_latent = gllvm(rank_zero, partial; unit = :unit, missing = miss_control(response = "include"))
    @test_throws ArgumentError predict_missing(no_latent; se = true, se_route = :sim)
    no_latent_drop = gllvm(rank_zero, partial; unit = :unit, missing = miss_control())
    @test isempty(predict_missing(no_latent_drop; se = true, se_route = :sim).q_hi_pred90)
end
