using GLLVModels, Test, Random, Distributions, StatsModels

@testset "Binomial(n) family marker vs N keyword (refs #1523)" begin
    Random.seed!(2702)
    p, n, K = 3, 40, 1
    Y = rand(0:3, p, n)
    data = (z = zeros(n),)

    err = try
        gllvm(@formula(y ~ 1), Y, data; family = Binomial(10), K = K, iterations = 5)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("`N`", err.msg)
    @test occursin("Binomial(10)", err.msg)

    err2 = try
        fit_gllvm(Y; family = Binomial(10), K = K, N = fill(5, p, n))
        nothing
    catch e
        e
    end
    @test err2 isa ArgumentError
    @test occursin("conflicts", err2.msg)

    @test fit_gllvm(Y; family = Binomial(), K = K, N = fill(10, p, n),
        iterations = 50) isa BinomialFit
    @test fit_gllvm(Y; family = Binomial(10), K = K, N = fill(10, p, n),
        iterations = 50) isa BinomialFit
end

# Every other fitter that reads trials from `N` has the same check (refs #1523).
@testset "Binomial(n) marker is checked by the other fitters that take N (refs #1523)" begin
    Random.seed!(2703)
    p, n = 4, 12
    Y = rand(0:3, p, n)
    bad = Binomial(10)
    N5 = fill(5, p, n)
    X3 = randn(p, n, 1)
    Xs = randn(n, 1)
    TR = randn(p, 1)
    Kstar = Matrix{Float64}(GLLVModels.I, n, n)
    phy = GLLVModels.augmented_phy("((A:0.5,B:0.5):0.5,(C:0.5,D:0.5):0.5);")
    nodes = [0.0 0.0; 1.0 0.0; 0.0 1.0; 1.0 1.0]
    tris = [1 2 3; 2 4 3]
    locs = rand(n, 2)
    term = GLLVModels.GroupingTerm
    calls = [
        ("fit_gllvm_cov", N -> fit_gllvm_cov(Y; family = bad, X = X3, K = 1, N = N)),
        ("fit_row_random_gllvm", N -> fit_row_random_gllvm(Y; family = bad, K = 1, N = N)),
        ("fit_roweffect_gllvm", N -> fit_roweffect_gllvm(Y; family = bad, K = 1, N = N)),
        ("fit_gllvm_speciescov", N -> fit_gllvm_speciescov(Y; family = bad, X = X3, K = 1, N = N)),
        ("fit_fourthcorner_gllvm", N -> fit_fourthcorner_gllvm(Y; family = bad, Xenv = Xs, TR = TR, K = 1, N = N)),
        ("fit_constrained_gllvm", N -> fit_constrained_gllvm(Y; family = bad, X = Xs, K = 1, N = N)),
        ("fit_quadratic_gllvm", N -> fit_quadratic_gllvm(Y; family = bad, K = 1, N = N)),
        ("fit_rrr_gllvm", N -> fit_rrr_gllvm(Y; family = bad, X = Xs, K = 1, N = N)),
        ("fit_coevolution_glm", N -> fit_coevolution_glm(Y, Kstar; family = bad, N = N)),
        ("fit_phylo_glm", N -> fit_phylo_glm(Y, phy; family = bad, N = N)),
        ("fit_spde_latent_gllvm", N -> fit_spde_latent_gllvm(Y, nodes, tris, locs; family = bad, N = N)),
        ("fit_grouped_nongaussian", N -> GLLVModels.fit_grouped_nongaussian(Y; family = bad, terms = term[], N = N)),
        ("fit_gllvm_mi", N -> fit_gllvm_mi(bad, Y, randn(n); K = 1, N = N)),
        ("fit_gllvm_mi_multi", N -> fit_gllvm_mi_multi(bad, Y, Xs; K = 1, N = N)),
        ("cv_gllvm", N -> cv_gllvm(Y; family = bad, K = 1, N = N)),
    ]
    @testset "$name" for (name, call) in calls
        for (N, want) in ((nothing, "does not set trial counts"), (N5, "conflicts"))
            err = try
                call(N)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            err isa ArgumentError &&
                @test occursin(name, err.msg) && occursin(want, err.msg)
        end
    end
    # A marker that agrees with `N` is still accepted.
    @test fit_row_random_gllvm(Y; family = bad, K = 1, N = fill(10, p, n),
        iterations = 20) !== nothing
end

# A cell that is not observed has no trial count to agree with (refs #1523).
@testset "Binomial(n) marker does not check N at unobserved cells (refs #1523)" begin
    Random.seed!(2704)
    p, n = 3, 30
    Y = rand(0:10, p, n)
    N = fill(10, p, n)
    mask = trues(p, n)
    mask[1, 2] = false
    N[1, 2] = 0
    marked = fit_gllvm(Y; family = Binomial(10), K = 1, N = N, mask = mask, iterations = 50)
    plain = fit_gllvm(Y; family = Binomial(), K = 1, N = N, mask = mask, iterations = 50)
    @test marked.loglik == plain.loglik
    # `missing` in `Y` marks an unobserved cell too; an observed cell is still checked.
    check = GLLVModels._validate_binomial_family_trials
    Ym = Matrix{Union{Missing,Int}}(Y)
    Ym[1, 2] = missing
    @test check(Binomial(10), Ym; N = N) === nothing
    @test_throws ArgumentError check(Binomial(10), Y; N = N)
    N[2, 3] = 5
    @test_throws ArgumentError check(Binomial(10), Ym; N = N, mask = mask)
end
