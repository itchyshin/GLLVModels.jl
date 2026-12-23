using GLLVModels, Test, Random, Distributions

# simulate(fit, n; X_lv = M) on a Laplace fit made without X_lv returned ordinary draws and
# never read M, with no message. It now throws an ArgumentError, as the AGHQ routes already do.
@testset "simulate: X_lv given to a fit made without X_lv" begin
    rng = MersenneTwister(1215)
    p, n, K = 4, 60, 1
    Λ0 = reshape([0.6, -0.4, 0.5, 0.3], p, 1)
    β = [0.8, 1.2, 0.5, 1.0]
    Z = randn(rng, n)
    η = β .+ Λ0 * Z'
    Xlv = randn(rng, n, 2)

    Yp = rand.(rng, Poisson.(exp.(η)))
    Yn = rand.(rng, NegativeBinomial.(5.0, 5.0 ./ (5.0 .+ exp.(η))))
    Yg = rand.(rng, Gamma.(3.0, exp.(η) ./ 3.0))
    Yb = rand.(rng, Binomial.(5, 1 ./ (1 .+ exp.(-η))))
    Ybe = clamp.(rand.(rng, Beta.(2 .* (1 ./ (1 .+ exp.(-η))), 2 .* (1 .- 1 ./ (1 .+ exp.(-η))))), 0.01, 0.99)
    Yo = [1 + sum(rand(rng) .> 1 ./ (1 .+ exp.(-([-1.0, 0.2, 1.3] .- Λ0[t] * Z[s])))) for t in 1:p, s in 1:n]

    ys = (Yp, Yn, Yg, Yb, Ybe, Yo)
    fits = (PoissonFit  => fit_poisson_gllvm(Yp; K = K),
            NBFit       => fit_nb_gllvm(Yn; K = K),
            GammaFit    => fit_gamma_gllvm(Yg; K = K),
            BinomialFit => fit_binomial_gllvm(Yb; K = K, N = fill(5, p, n)),
            BetaFit     => fit_beta_gllvm(Ybe; K = K),
            OrdinalFit  => fit_ordinal_gllvm(Yo; K = K))
    for ((T, f), Y) in zip(fits, ys)
        @test f isa T
        # predict and getLV still accept the same X_lv on this fit and ignore it, as the news says
        kw = T === BinomialFit ? (; N = fill(5, p, n)) : (;)
        @test predict(f, Y; X_lv = Xlv, kw...) == predict(f, Y; kw...)
        @test getLV(f, Y; X_lv = Xlv, kw...) == getLV(f, Y; kw...)
        @test f.alpha_lv === nothing
        e = try simulate(f, n; X_lv = Xlv) catch err; err end
        @test e isa ArgumentError
        @test occursin("was not made with X_lv", e.msg)
        @test occursin(string(T), e.msg)
        # the call without X_lv is unchanged
        @test size(simulate(f, n; rng = MersenneTwister(1))) == (p, n)
    end

    # predictive_check forwards X_lv to simulate, so it refuses too
    @test_throws ArgumentError GLLVModels.predictive_check(fits[1][2], Yp; nsim = 3, X_lv = Xlv)

    # a fit made with X_lv still needs the matching X_lv
    fx = fit_poisson_gllvm(Yp; K = K, X_lv = Xlv)
    @test size(simulate(fx, n; X_lv = Xlv, rng = MersenneTwister(1))) == (p, n)
    @test_throws ArgumentError simulate(fx, n)
end
