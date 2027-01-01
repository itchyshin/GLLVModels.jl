using GLLVModels, Test, Random

# Issue #1552 repro: one-hot multinomial counts, K=4, n=40, seed 99.
function _m1552_onehot_Y(; Kcat::Int = 4, n::Int = 40, seed::Int = 99)
    rng = MersenneTwister(seed)
    Y = zeros(Int, Kcat, n)
    for j in 1:n
        Y[rand(rng, 1:Kcat), j] = 1
    end
    return Y
end

function _m1552_try(thunk)
    try
        return (true, thunk())
    catch e
        return (false, e)
    end
end

@testset "MultinomialFit post-fit methods (refs #1552)" begin
    Y = _m1552_onehot_Y()
    n = size(Y, 2)
    Kcat = size(Y, 1)
    fit = fit_multinomial_gllvm(Y; iterations = 100)
    @test fit.converged
    @test isfinite(loglikelihood(fit))
    @test isfinite(aic(fit))
    @test nobs(fit, vec(Y)) == length(Y)

    pred_ok, pred = _m1552_try(() -> predict(fit, Y))
    @test pred_ok
    @test pred isa Matrix{Int}
    @test size(pred) == (1, n)
    @test all(1 .<= pred[1, :] .<= Kcat)

    fitd_ok, fitd = _m1552_try(() -> fitted(fit, Y))
    @test fitd_ok
    @test fitd == pred

    rng = MersenneTwister(1552)
    resid_ok, R = _m1552_try(() -> residuals(fit, Y; rng = rng))
    @test resid_ok
    @test size(R) == (1, n)
    @test all(isfinite, R)

    lv_ok, Z = _m1552_try(() -> getLV(fit, Y))
    @test lv_ok
    @test Z isa Matrix{Float64}
    @test size(Z) == (n, 0)
    @test getLV(fit, Y; rotate = false) == Z
    @test extract_latent_scores(fit, Y) == Z

    sim_ok, Ysim = _m1552_try(() -> simulate(fit, 10; rng = MersenneTwister(1553)))
    @test sim_ok
    @test size(Ysim) == (1, 10)
    @test all(1 .<= Ysim[1, :] .<= Kcat)

    yvec = [findfirst(isone, view(Y, :, j)) for j in 1:n]
    @test size(getLV(fit, yvec)) == (n, 0)
    @test size(predict(fit, yvec)) == (1, n)

    @testset "getLV rejects a response whose implied K differs from the fit" begin
        Ybad = zeros(Int, 3, n)
        for j in 1:n
            Ybad[mod1(j, 3), j] = 1
        end
        @test_throws DimensionMismatch getLV(fit, Ybad)
    end
end
