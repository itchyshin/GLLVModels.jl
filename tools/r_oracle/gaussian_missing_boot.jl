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
reversed = wide_data("reversed")
raw, _ = csv("long")
long = (unit = Int.(raw[:, 1]), response = String.(raw[:, 2]), value = readvalue.(raw[:, 3]))

function compare_report(got, name)
    expected, columns = csv(name)
    @test keys(got) == columns
    @test length(got.est) == size(expected, 1)
    for (j, col) in pairs(columns)
        if j <= 4 || col == :n_boot_ok
            @test got[col] == expected[:, j]
        else
            @test maximum(abs, got[col] - Float64.(expected[:, j]); init = 0.0) < 1e-4
        end
    end
end

@testset "Gaussian missing-response bootstrap" begin
    policy = miss_control(response = "include")
    for (layout, rank) in (("wide",1), ("wide",2), ("long",1), ("long",2), ("reversed",1))
        fit = if layout == "long"
            gllvm(@formula(value ~ 1), long; K = rank, unit = :unit, response = :response,
                  keep_data = true, missing = policy)
        else
            formula = :(responses(a,b,c,d) ~ 1 + latent(1 | unit, d = $rank, unique = false))
            gllvm(formula, layout == "wide" ? wide : reversed; unit = :unit, missing = policy)
        end
        for world in ("ml", "reml")
            opts = (; se = true, se_route = :boot, format = :r_table, n_boot = 6, boot_seed = 818,
                    boot_dgp = world)
            Random.seed!(465)
            expected_rng = rand()
            Random.seed!(465)
            got = predict_missing(fit; opts...)
            @test rand() == expected_rng
            compare_report(got, "$layout-$rank-$world")
            @test all(==(6), got.n_boot_ok)
            @test got.est == predict_missing(fit; format = :r_table).est
            @test all(got.q_lo_conf .< got.q_lo_conf90)
            @test all(got.q_hi_pred90 .< got.q_hi_pred)
        end
        if layout == "wide" && rank == 1
            opts = (; se = true, se_route = :boot, n_boot = 2)
            @test isequal(predict_missing(fit; opts...), predict_missing(fit; opts...))
            @test_throws ArgumentError predict_missing(fit; opts..., boot_dgp = :other)
            @test_throws ArgumentError predict_missing(fit; se = true, se_route = :boot, n_boot = 1)
            @test_throws ArgumentError predict_missing(fit; opts..., boot_seed = Inf)
        end
    end
    rank_zero = :(responses(a,b,c,d) ~ 1)
    no_latent = gllvm(rank_zero, wide; unit = :unit, missing = policy)
    @test_throws ArgumentError predict_missing(no_latent; se = true, se_route = :boot)
    no_latent_drop = gllvm(rank_zero, wide; unit = :unit, missing = miss_control())
    empty = predict_missing(no_latent_drop; se = true, se_route = :boot, format = :r_table, n_boot = 1)
    compare_report(empty, "empty")
    @test empty.n_boot_ok isa Vector{Int}
end
