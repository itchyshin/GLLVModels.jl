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

    # The page "Working with a fit": on the default fit (no diagonal term) the default
    # denominator is the unit tier, so the value is 1; `:site` is the `:total` level.
    fit0 = fit_gaussian_gllvm(Y; K = K, iterations = 80)
    @test communality(fit0) == extract_communality(fit0; level = :unit)
    @test all(communality(fit0) .≈ 1)
    @test communality(fit0; denominator = :site) == extract_communality(fit0; level = :total)
    @test all(communality(fit0; denominator = :site) .< 1)
    page = read(joinpath(pkgdir(GLLVModels), "docs", "src", "working-with-a-fit.md"), String)
    @test occursin("communality(fit; denominator = :site)", page)
end
