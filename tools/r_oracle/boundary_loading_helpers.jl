using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
@testset "Variance likelihood ratios versus pinned R" begin
    grid = readdlm(joinpath(out, "variance-lrt.csv"), ',', Float64; skipstart = 1)
    for (full, q, reduced, lrt, p) in eachrow(grid)
        report = variance_lrt(full, reduced; n_boundary = Int(q))
        @test report.LRT ≈ lrt atol = 1e-12 rtol = 0
        @test report.pvalue ≈ p atol = 1e-13 rtol = 0
        @test report.n_boundary == q
    end
    @test variance_lrt(-99, -100) == variance_lrt(-99, -100; n_boundary = 1)
    @test_throws ArgumentError variance_lrt(-100, NaN)
    @test_throws ArgumentError variance_lrt(-95, -100; n_boundary = 0)
end
@testset "Positional loading-matrix alignment versus pinned R" begin
    for key in ("rotated", "reflected", "perturbed")
        values = readdlm(joinpath(out, "$key-values.csv"), ',', Float64; skipstart = 1)
        R = readdlm(joinpath(out, "$key-rotation.csv"), ',', Float64; skipstart = 1)
        agreement = readdlm(joinpath(out, "$key-agreement.csv"), ',', Float64; skipstart = 1)
        A, B = values[:, 1:2], values[:, 3:4]
        result = compare_loadings(A, B)
        @test result.R ≈ R atol = 1e-12 rtol = 0
        @test result.R' * result.R ≈ I atol = 1e-12 rtol = 0
        @test result.Lambda_a_rot ≈ values[:, 5:6] atol = 1e-12 rtol = 0
        @test result.frobenius ≈ agreement[1, 1] atol = 1e-12 rtol = 0
        @test result.cor_per_factor ≈ agreement[:, 2] atol = 1e-12 rtol = 0
        @test result.Lambda_a_rot * result.Lambda_a_rot' ≈ A * A' atol = 1e-12 rtol = 0
    end
    @test_throws ArgumentError compare_loadings(ones(4, 2), ones(4, 1))
end
