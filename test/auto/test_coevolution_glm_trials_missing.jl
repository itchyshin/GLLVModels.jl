using GLLVModels, Test, Random, LinearAlgebra, Distributions

# fit_coevolution_glm documents block-NA responses (`missing` in Y, each lineage measuring its
# own traits). With a Binomial family the trial matrix N naturally has the same pattern, but
# `Matrix{Float64}(N)` then raised a raw MethodError (cannot convert Missing to Float64),
# although the masked cells are never read: the same N with NaN in those cells fitted.

@testset "fit_coevolution_glm: trial counts missing where Y is missing" begin
    decay(p, c) = [exp(-c * abs(i - j)) for i in 1:p, j in 1:p]
    nH, nP = 8, 8
    W = [exp(-abs(i - j) / 3) for i in 1:nH, j in 1:nP]
    K = Matrix(make_cross_kernel(decay(nH, 0.4), decay(nP, 0.4), W; rho = 0.5))
    n = nH + nP; T = 4
    rng = MersenneTwister(5)
    Nfull = fill(10, T, n)
    Yfull = [rand(rng, Binomial(10, 0.4)) for t in 1:T, j in 1:n]
    Y = Matrix{Union{Missing, Int}}(Yfull)
    Y[1:2, (nH + 1):n] .= missing
    Y[3:4, 1:nH] .= missing
    N = Matrix{Union{Missing, Int}}(Nfull)
    N[ismissing.(Y)] .= missing

    Random.seed!(1)
    ref = fit_coevolution_glm(Y, K; family = Binomial(), N = Nfull, d = 1)
    Random.seed!(1)
    f = fit_coevolution_glm(Y, K; family = Binomial(), N = N, d = 1)     # was a MethodError
    @test f.loglik == ref.loglik
    @test f.Λ == ref.Λ && f.β == ref.β
    @test f.converged == ref.converged

    # a Union{Missing, Int} matrix with nothing missing is the plain matrix
    Random.seed!(1)
    g = fit_coevolution_glm(Y, K; family = Binomial(), N = Matrix{Union{Missing, Int}}(Nfull), d = 1)
    @test g.loglik == ref.loglik

    # missing at an observed cell is named, with and without a mask
    Nbad = copy(N); Nbad[1, 1] = missing
    err = try
        fit_coevolution_glm(Y, K; family = Binomial(), N = Nbad, d = 1); nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("(1, 1)", sprint(showerror, err))
    Nbad2 = Matrix{Union{Missing, Int}}(Nfull); Nbad2[2, 3] = missing
    @test_throws ArgumentError fit_coevolution_glm(Yfull, K; family = Binomial(), N = Nbad2, d = 1)

    @test GLLVModels._coevolution_glm_trials([1 2; 3 4], nothing) == [1.0 2.0; 3.0 4.0]
end
