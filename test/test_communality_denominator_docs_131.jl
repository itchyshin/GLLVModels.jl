# Issue #131 (rec B): document which denominator communality vs extract_communality use.
using Test
using GLLVModels, Random

@testset "#131 communality denominator docs regression" begin
    Random.seed!(131)
    p, n, K = 4, 40, 1
    Y = randn(p, n)
    fit = fit_gaussian_gllvm(Y; K = K, has_diag = true, iterations = 80)
    c_tot = communality(fit)
    c_unit = extract_communality(fit; level = :unit)
    c_total = extract_communality(fit; level = :total)
    @test all(0 .< c_tot .<= 1)
    @test c_unit ≈ c_tot atol = 1e-10
    @test c_total ≈ c_tot atol = 1e-10
end
