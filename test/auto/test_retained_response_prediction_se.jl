using GLLVModels, Test
using Distributions: Poisson

@testset "Retained prediction SE preserves point methods and row labels" begin
    y = (unit = 8:-1:1, a = [2, missing, 1, 0, 2, 3, 3, 4],
         b = [1, 2, 2, 3, 2, 0, 1, 0])
    f = :(responses(a, b) ~ 1)
    fit = gllvm(f, y; unit = :unit, family = Poisson(), keep_data = true,
                missing = miss_control(response = "drop"))
    point = predict(fit)
    @test predict(fit; se_fit = false) == point
    native = predict(fit; se_fit = true)
    @test size(native.est) == size(native.se_fit) == size(point)
    @test native.est == point
    @test fitted(fit; se_fit = true) == native
    native_keys = predict(fit; format = :r_table)
    @test length(native_keys.est) == 16
    @test propertynames(native_keys) == (:trait, :unit, :est)
    with_se = fitted(fit; format = :r_table, se_fit = true)
    @test length(with_se.est) == nobs(fit) == 15
    @test with_se.unit == [8, 8, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1]
    labeled = predict(fit; format = :r_matrix, se_fit = true)
    @test labeled.se_fit["a", "7"] == native.se_fit[1, 2]
    @test_throws ArgumentError predict(fit; se_fit = true, var"se.fit" = true)
    weighted = gllvm(f, y; unit = :unit, family = Poisson(), keep_data = true,
                     weights = [2.0; ones(length(y.unit)-1)],
                     missing = miss_control(response = "include"))
    @test_throws ArgumentError predict(weighted; se_fit = true)
end
