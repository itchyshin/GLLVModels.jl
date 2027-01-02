module TestW20AFlagUnreliableLoadingsParity

using Test, Random, GLLVModels

@testset "flag_unreliable_loadings keyword parity" begin
    rng = Random.Xoshiro(1226)
    y = [0.9, 0.0, -0.5, 0.7] * randn(rng, 1, 120) + 0.4 * randn(rng, 4, 120)
    y .-= sum(y; dims = 2) ./ size(y, 2)
    M = fill(NaN, 4, 1)
    M[2, 1] = 0.0
    fit = fit_gaussian_gllvm(y; K = 1, lambda_constraint = M)
    baseline = flag_unreliable_loadings(fit, y)
    @test all(r -> r.pd_hessian, baseline)
    @test ismissing(baseline[2].unreliable)
    for level in (:unit, :B, "unit", "B")
        for (method, scale) in ((:wald, :raw), ("wald", "raw"), ("wald", nothing))
            @test isequal(baseline, flag_unreliable_loadings(fit, y; level, method,
                                                            loading_scale = scale))
        end
    end
    for level in (:unit_obs, "b")
        @test_throws ArgumentError flag_unreliable_loadings(fit, y; level)
    end
    for method in (:profile, "profile", :wald_asym)
        @test_throws ArgumentError flag_unreliable_loadings(fit, y; method)
    end
    for loading_scale in (:standardized, "standardized", :other, "other")
        @test_throws ArgumentError flag_unreliable_loadings(fit, y; loading_scale)
    end
    for conf_level in (true, false, NaN, Inf, -Inf, 0, 1, -0.1, 1.1)
        @test_throws ArgumentError flag_unreliable_loadings(fit, y; conf_level)
    end
    for value in (NaN, Inf, -Inf)
        bad = copy(y)
        bad[end] = value
        @test_throws ArgumentError flag_unreliable_loadings(fit, bad)
    end
    # A missing cell is refused by the shared complete-data check, which names the cell.
    for (hole, kind) in ((missing, "missing"), (NaN, "NaN"))
        holed = convert(Matrix{Union{Missing, Float64}}, y)
        holed[3, 7] = hole
        @test_throws "$kind cell(s), first at (row, column) = (3, 7)" flag_unreliable_loadings(
            fit, holed)
    end
end

@testset "interval scales and null bounds" begin
    row = (estimate = 0.2, lower = 0.1, upper = 0.3, pinned = false)
    tagged(scale) = merge(row, (; loading_scale = scale))
    @test only(flag_unreliable_loadings([row])).unreliable
    for scale in (:raw, :standardized)
        rows = [tagged(scale), tagged(String(scale)), tagged(missing)]
        for loading_scale in (nothing, scale, String(scale))
            out = flag_unreliable_loadings(rows; loading_scale, null_region = [-0.1, 0.1])
            @test all(r -> r.unreliable, out)
            @test isequal(getproperty.(out, :loading_scale), getproperty.(rows, :loading_scale))
        end
    end
    @test_throws ArgumentError flag_unreliable_loadings([tagged(:raw)]; loading_scale = "standardized")
    @test_throws ArgumentError flag_unreliable_loadings([tagged("standardized")]; loading_scale = :raw)
    @test_throws ArgumentError flag_unreliable_loadings([row]; loading_scale = :other)
    for rows in ([tagged(:raw), tagged("standardized")], [tagged(missing)], [tagged(:other)])
        @test_throws ArgumentError flag_unreliable_loadings(rows)
    end
    for null_region in ((false, 1), (0, true), (NaN, 1), (-Inf, 1), (0, Inf),
                        (), (0,), (0, 1, 2), (1, 1), (2, 1), (missing, 1), nothing)
        @test_throws ArgumentError flag_unreliable_loadings([row]; null_region)
    end
end

end
