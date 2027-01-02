# #1556: `simulate(fit::GllvmCovFit, n::Integer)` was a raw MethodError. It is now an
# ArgumentError that says to pass the covariate array `X`; `simulate(fit, X)` is unchanged.
using Test, Random, GLLVModels, Distributions

@testset "simulate(::GllvmCovFit, n::Integer) gives guidance (#1556)" begin
    rng = MersenneTwister(1556)
    p, n, q = 4, 40, 1
    X = randn(rng, p, n, q)
    eta = 0.3 .+ 0.5 .* X[:, :, 1] .+ [0.6, -0.4, 0.5, 0.3] * randn(rng, n)'
    Y = [rand(rng, Poisson(exp(e))) for e in eta]
    fit = fit_gllvm_cov(Y; X = X, family = Poisson(), K = 1)

    for call in (() -> simulate(fit, n),
                 () -> simulate(fit, 7),
                 () -> simulate(fit, n; rng = MersenneTwister(1)))
        err = try call(); nothing catch e; e end
        @test err isa ArgumentError
        @test !(err isa MethodError)
        msg = sprint(showerror, err)
        @test occursin("GllvmCovFit", msg)
        @test occursin("covariate", msg)
        @test occursin("(p, n, q)", msg)
    end

    # predictive_check has no way to pass X, so it keeps its own message.
    err = try predictive_check(fit, Y; nsim = 5); nothing catch e; e end
    @test err isa ArgumentError
    @test occursin("predictive_check has no simulate", sprint(showerror, err))

    # The X method still works and takes n from size(X, 2).
    Ys = simulate(fit, X; rng = MersenneTwister(2))
    @test size(Ys) == (p, n)
    @test Ys == simulate(fit, X; rng = MersenneTwister(2))
    @test size(simulate(fit, X[:, 1:10, :]; rng = MersenneTwister(3))) == (p, 10)
end
