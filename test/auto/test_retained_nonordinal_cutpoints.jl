using GLLVModels, Test
using Distributions: Binomial

@testset "Empty cutpoint report for a retained nonordinal fit" begin
    data = (unit = 1:8, a = [0, 1, 1, 0, 1, 1, 0, 0],
            b = [1, 1, 0, 1, 0, 1, 0, 1])
    fit = gllvm(:(responses(a, b) ~ 1), data; unit = :unit,
                family = Binomial(), keep_data = true)
    expected = (trait = String[], cutpoint_index = Int[], cutpoint_label = String[],
                tau_estimate = Float64[], tau_se = Float64[])
    @test extract_cutpoints(fit; format = :r) == expected
    @test extract_cutpoints(fit; format = :r, quiet = true) == expected
    @test_throws MethodError extract_cutpoints(fit)
    @test_throws MethodError extract_cutpoints(fit.fit; format = :r)
    @test dof_residual(fit) == 14
end
