using GLLVModels, Test, Random, Distributions, Logging

# An AGHQ Poisson or binomial fit was built without the `offset` field, so `fit.offset` was
# `nothing` ("fitted without an offset") on a fit that used one. `link_residual` has no AGHQ
# branch and reads `fit.offset`: on a Poisson fit with a log-exposure offset it computed the
# fitted means without the offset, here about 50 times too small.
@testset "AGHQ Poisson and binomial fits keep the training offset" begin
    quiet(f) = with_logger(f, NullLogger())
    rng = Xoshiro(5); p, n = 4, 60
    z = randn(rng, n); lam = [0.8, -0.5, 0.6, 0.3]
    off = fill(log(50.0), p, n) .+ 0.3 .* randn(rng, p, n)
    eta = [-2.0, -2.5, -1.8, -2.2] .+ lam * transpose(z) .+ off
    Y = [rand(rng, Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]

    lap = quiet(() -> fit_poisson_gllvm(Y; K = 1, offset = off))
    agh = quiet(() -> fit_poisson_gllvm(Y; K = 1, offset = off, aghq = 7))
    @test agh.integration.actual === :aghq
    @test lap.offset == off
    @test agh.offset == off
    # Poisson link residual is log(1 + 1/mean): it must be computed at the fitted means
    # (trait means of Y are about 5 to 12 here), as on the Laplace fit of the same data.
    @test isapprox(link_residual(agh, Y), link_residual(lap, Y); rtol = 0.02)
    @test all(<(0.5), link_residual(agh, Y))

    # No offset in, none stored.
    @test quiet(() -> fit_poisson_gllvm(Y; K = 1, aghq = 7)).offset === nothing

    # A masked fit with a non-finite offset at the hidden cell stores a finite matrix.
    m = trues(p, n); m[2, 3] = false
    offn = copy(off); offn[2, 3] = NaN
    aghm = quiet(() -> fit_poisson_gllvm(Y; K = 1, offset = offn, mask = m, aghq = 7))
    @test aghm.integration.actual === :aghq
    @test all(isfinite, aghm.offset)
    @test aghm.offset[m] == off[m]

    # Binomial: same field, same rule.
    N = fill(8, p, n); offb = 1.5 .+ 0.2 .* randn(rng, p, n)
    etab = [-1.0, -2.0, -1.5, -0.5] .+ lam * transpose(z) .+ offb
    Yb = [rand(rng, Binomial(8, 1 / (1 + exp(-etab[t, s])))) for t in 1:p, s in 1:n]
    bag = quiet(() -> fit_binomial_gllvm(Yb; K = 1, N = N, offset = offb, aghq = 7))
    @test bag.integration.actual === :aghq
    @test bag.offset == offb
    @test bag.loading_ridge == Inf
    @test quiet(() -> fit_binomial_gllvm(Yb; K = 1, N = N, aghq = 7)).offset === nothing
    # Post-fit on the AGHQ fit still uses its own stored data (unchanged values).
    @test size(predict(bag, Yb)) == (p, n)
    @test all(isfinite, predict(agh, Y))
end
