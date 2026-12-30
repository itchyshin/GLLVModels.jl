using GLLVModels, Test, Random, Distributions

# select_lv(Y; weights = W) fitted K = 1 first and then stopped with the `aic` error for weighted
# fits, which does not say that select_lv is the call to change. It now refuses at entry.
@testset "select_lv: weights are refused up front" begin
    rng = MersenneTwister(1215)
    p, n = 5, 40
    Λ0 = reshape([0.6, -0.4, 0.5, 0.3, 0.2], p, 1)
    Y = rand.(rng, Poisson.(exp.(0.5 .+ Λ0 * randn(rng, 1, n))))
    W = ones(p, n)

    for w in (W, ones(n), 2.0)
        e = try select_lv(Y; family = Poisson(), Kmax = 2, weights = w) catch err; err end
        @test e isa ArgumentError
        @test occursin("select_lv", e.msg)
        @test occursin("weights are not supported for an estimated K", e.msg)
    end

    # weights = nothing and the call without weights are unchanged
    sel = select_lv(Y; family = Poisson(), Kmax = 2, weights = nothing)
    @test sel.best_k in 1:2
    # a single weighted fit with K supplied is still allowed
    @test fit_gllvm(Y; family = Poisson(), K = 1, weights = W) isa PoissonFit
end
