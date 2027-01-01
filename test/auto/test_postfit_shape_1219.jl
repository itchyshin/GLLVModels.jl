using Test, GLLVModels, Random, Distributions

# `mask`, `N` and `X` were read under `@inbounds` with no size check, so a small array was
# read past its end and a large one was used in part.
@testset "getLV and predict refuse a mask, N or X of the wrong size (refs #1219)" begin
    rng = MersenneTwister(2)
    p, n = 5, 100
    Y = [rand(rng, Binomial(5, 0.3)) for _ in 1:p, _ in 1:n]
    small, large = trues(p, 3), trues(p, n + 3)

    fits = (poisson = (fit_poisson_gllvm(Y; K = 1), Y),
            nb = (fit_nb_gllvm(Y; K = 1), Y),
            gamma = (fit_gamma_gllvm(Y .+ 0.5; K = 1), Y .+ 0.5),
            beta = (fit_beta_gllvm((Y .+ 0.5) ./ 6; K = 1), (Y .+ 0.5) ./ 6))
    @testset "mask, $name" for (name, (fit, Yf)) in pairs(fits), M in (small, large)
        @test_throws DimensionMismatch getLV(fit, Yf; mask = M)
    end
    fp, _ = fits.poisson; fg, Yg = fits.gamma
    for M in (small, large)
        @test_throws DimensionMismatch predict(fp, Y; mask = M)
        @test_throws DimensionMismatch residuals(fp, Y; mask = M)
        @test_throws DimensionMismatch predict(fg, Yg; mask = M)
    end
    # the right shape changes nothing
    @test getLV(fp, Y; mask = trues(p, n)) == getLV(fp, Y)
    # `N` is documented as ignored for Poisson, so its shape is not checked
    @test getLV(fp, Y; N = fill(5, p, 3)) == getLV(fp, Y)
    @test predict(fp, Y; N = fill(5, p, 3)) == predict(fp, Y)

    N = fill(5, p, n)
    fb = fit_binomial_gllvm(Y; K = 1, N = N)
    for bad in (fill(5, p, 3), fill(5, p, n + 3))
        @test_throws DimensionMismatch getLV(fb, Y; N = bad)
        @test_throws DimensionMismatch predict(fb, Y; N = bad)
    end
    @test_throws DimensionMismatch predict(fb, Y; N = N, mask = small)

    X = repeat(randn(rng, 1, n), p, 1) |> x -> reshape(x, p, n, 1)
    fc = fit_gllvm_cov(Y; family = Binomial(), X = X, K = 1, N = N)
    for bad in (X[:, 1:10, :], cat(X, X; dims = 2))
        @test_throws DimensionMismatch getLV(fc, Y, bad; N = N)
        @test_throws DimensionMismatch predict(fc, Y, bad; N = N)
    end
    @test_throws DimensionMismatch getLV(fc, Y, X; N = N[:, 1:10])

    Yo = clamp.(Y, 0, 2) .+ 1
    fo = fit_ordinal_gllvm_pertrait_cov(Yo; X = X, K = 1, iterations = 30)
    @test_throws DimensionMismatch getLV(fo, Yo, X[:, 1:10, :])
    @test size(getLV(fo, Yo, X)) == (n, 1)
end
