module TestLoadingProfileApiParity

using Test, Random, GLLVModels

@testset "loading_profile API parity" begin
    rng = Random.Xoshiro(49)
    y = [1.0, 0.7, -0.4, 0.6] * randn(rng, 1, 60) + 0.5 * randn(rng, 4, 60)
    pins = fill(NaN, 4, 1)
    pins[1, 1] = 1.0
    fit = fit_gaussian_gllvm(y; K = 1, lambda_constraint = pins)
    opts = (entries = [2 1], n_grid = 3, grid_extent = 1.5, conf_level = 0.9)

    @testset "same profile for both response forms and all level aliases" begin
        reference = loading_profile(fit; y, opts...)
        @test reference.level === :unit
        @test reference.entries == [(2, 1)]
        @test length(reference.table) == 3
        @test any(row -> row.converged && isfinite(row.objective), reference.table)
        @test isequal(loading_profile(fit, y; opts...), reference)
        for level in (:unit, "unit", :B, "B", SubString("unit", 1, 4))
            @test isequal(loading_profile(fit; y, level, opts...), reference)
            @test isequal(loading_profile(fit, y; level, opts...), reference)
        end
    end

    @testset "unsupported and unknown levels" begin
        for level in (:unit_obs, "unit_obs", :W, "W")
            @test_throws ArgumentError loading_profile(fit; y, level)
            @test_throws "within-unit" loading_profile(fit, y; level)
        end
        for level in (:other, "other", "")
            @test_throws ArgumentError loading_profile(fit; y, level)
            @test_throws "invalid level" loading_profile(fit, y; level)
        end
    end

    @testset "grid and confidence limits" begin
        for value in (true, false, Inf, -Inf, NaN, 0.0, -1.0)
            @test_throws ArgumentError loading_profile(fit; y, grid_extent = value)
            @test_throws ArgumentError loading_profile(fit, y; conf_level = value)
        end
        for value in (1.0, 1.1)
            @test_throws ArgumentError loading_profile(fit; y, conf_level = value)
        end
        for n_grid in (true, false, -1, 0, 1, 2)
            @test_throws ArgumentError loading_profile(fit, y; n_grid)
        end
        # Nonfinite floats fail the Integer keyword annotation before validation.
        for n_grid in (Inf, -Inf, NaN)
            @test_throws TypeError loading_profile(fit; y, n_grid)
        end
    end
end

end
