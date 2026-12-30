using Test, GLLVModels, Random, LinearAlgebra

# ordination()/ordiplot() scoring fewer sites than latent axes (n < K): the
# rotation stays K×K and orthogonal, no axis is dropped, the fitted linear
# predictor S * L' is unchanged, and axis_prop has one entry per axis.
@testset "ordination and ordiplot with fewer sites than axes" begin
    Random.seed!(1)
    p, n, K = 6, 30, 3
    Y = randn(K, p)' * randn(K, n) .+ 0.3 .* randn(p, n)
    fit = fit_gllvm(Y; K = K)
    for nn in (1, 2)
        Ys = Y[:, 1:nn]
        raw = ordination(fit, Ys; rotate = false)
        o = ordination(fit, Ys)
        @test size(o.sites) == (nn, K)
        @test size(o.species) == (p, K)
        @test size(o.rotation) == (K, K)
        @test o.rotation' * o.rotation ≈ Matrix(I, K, K) atol = 1e-10
        @test o.sites * o.species' ≈ raw.sites * raw.species' atol = 1e-8
        for rot in (true, false)
            d = ordiplot(fit, Ys; rotate = rot)
            @test size(d.sites) == (nn, K)
            @test length(d.axis_prop) == K
            @test all(>=(0), d.axis_prop)
            @test sum(d.axis_prop) ≈ 1
        end
    end
    # n >= K is unchanged: the full and thin SVD give the same K×K rotation.
    o = ordination(fit, Y)
    raw = ordination(fit, Y; rotate = false)
    Sc = raw.sites .- sum(raw.sites; dims = 1) ./ n
    @test o.rotation ≈ Matrix(svd(Sc).V)
    @test length(ordiplot(fit, Y).axis_prop) == K
end

# Memory grows with the number of sites, not with its square: the full SVD is only for
# n < K. An n×n matrix at n = 4000 is 128 MB; one call must stay below a quarter of that.
@testset "ordination memory with many sites" begin
    Random.seed!(2)
    p, n, K = 6, 30, 3
    Y = randn(K, p)' * randn(K, n) .+ 0.3 .* randn(p, n)
    fit = fit_gllvm(Y; K = K)
    m = 4000
    Ym = randn(K, p)' * randn(K, m) .+ 0.3 .* randn(p, m)
    ordination(fit, Ym[:, 1:10]); ordiplot(fit, Ym[:, 1:10])   # compile first
    @test (@allocated ordination(fit, Ym)) < 8 * m^2 / 4
    @test (@allocated ordiplot(fit, Ym)) < 8 * m^2 / 4
end
