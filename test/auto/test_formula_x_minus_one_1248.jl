using Test, GLLVModels, StatsModels, Distributions, Random

@testset "gllvm refuses x - 1 as shifted covariate (refs 1248)" begin
    rng = MersenneTwister(7)
    p, n = 5, 60
    x = randn(rng, n)
    Y = [0.2j + 0.5x[i] + 0.3randn(rng) for j in 1:p, i in 1:n]
    D = (x = x,)
    f = eval(Meta.parse("@formula(y ~ x - 1)"))
    err = try; gllvm(f, Y, D; family = Normal(), K = 1); nothing; catch e; e; end
    @test err isa ArgumentError
    @test occursin("0 + x", err.msg)
    @test occursin("formula term `x - 1` is", err.msg)
    g0 = gllvm(@formula(y ~ 0 + x), Y, D; family = Normal(), K = 1)
    @test dof(g0) == 7

    # Every gllvm formula route refuses it, not only the default one.
    perr = try; gllvm(f, Y, D; family = Normal(), K = 1, pervar = true); nothing; catch e; e; end
    @test perr isa ArgumentError
    @test occursin("shifted by one", perr.msg)

    # `1 + x - 1` is the same shift; the long-format call and a formula with more terms too.
    for g in (@formula(y ~ 1 + x - 1), @formula(y ~ x - 1 + z), @formula(y ~ z + (x - 1)))
        gerr = try; gllvm(g, Y, (x = x, z = randn(rng, n)); family = Normal(), K = 1); nothing; catch e; e; end
        @test gerr isa ArgumentError
        @test occursin("shifted by one", gerr.msg)
    end
    long = (y = vec(Y), species = repeat(1:p, n), site = repeat(1:n, inner = p), x = repeat(x, inner = p))
    lerr = try; gllvm(@formula(y ~ x - 1), long; family = Normal(), K = 1); nothing; catch e; e; end
    @test lerr isa ArgumentError
    @test occursin("shifted by one", lerr.msg)

    # A family that keeps species intercepts is not told to write `0 + x`.
    Yc = [Float64(rand(rng, Poisson(exp(0.3 * x[i])))) for j in 1:p, i in 1:n]
    cerr = try; gllvm(f, Yc, D; family = Poisson(), K = 1); nothing; catch e; e; end
    @test cerr isa ArgumentError
    @test occursin("`1 + x`", cerr.msg)
    @test !occursin("0 + x", cerr.msg)
end
