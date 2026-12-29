using GLLVModels, Test

@testset "Ordinary Gaussian simulation preserves the retained grid" begin
    data = (; unit=5:-1:1, a=[1.2, missing, 2.1, 1.4, -0.3],
            b=[1.4, 5.1, 2.3, 1.1, 2.5])
    formula = :(responses(a, b) ~ 1)
    keep = gllvm(formula, data; unit=:unit, missing=miss_control(response="include"))
    drop = gllvm(formula, data; unit=:unit, missing=miss_control(response="drop"))

    for (fit, total, missing_rows) in ((keep, 10, 1), (drop, 9, 0))
        draws = simulate(fit; rule=:gllvmtmb, seed=9, nsim=3, condition_on_RE=true)
        @test size(draws) == (total, 3)
        @test count(ismissing, draws) == 3missing_rows
        @test isequal(draws, simulate(fit; rule=:gllvmtmb, seed=9, nsim=3))
        rank = diagnostic_table(residuals(fit; type=:simulation_rank, seed=9, nsim=3))
        @test length(rank.u) == total
        @test count(ismissing, rank.u) == missing_rows
        @test count(==("missing_response"), rank.status) == missing_rows
        @test size(simulate(fit; nsim=3)) == (2, 5, 3)
        @test_throws ArgumentError simulate(fit; rule=:gllvmtmb, nsim=0)
        fresh = (; unit=[1, 9, 1], response=["a", "b", "a"])
        @test size(simulate(fit; rule=:gllvmtmb, seed=9, nsim=3, newdata=fresh)) == (3, 3)
        @test_throws ArgumentError simulate(fit; rule=:gllvmtmb, newdata=fresh, level_order=1:5)
    end
end
