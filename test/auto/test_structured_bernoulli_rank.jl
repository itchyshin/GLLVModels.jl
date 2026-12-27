using GLLVModels, LinearAlgebra, Test

@testset "Bernoulli information criteria for structured ranks" begin
    Y = [1 0 1 0 0 1; 0 1 1 1 0 0; 0 0 1 1 0 1]
    p, n = size(Y)
    groups = collect(axes(Y, 2))
    family = GLLVModels.Binomial()
    K = [0.5^abs(i-j) for i in groups, j in groups]
    tip = Matrix{Float64}(I, n, n)
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(tip; groups, name=:tip, rank=1, unique=true)]
    options = (; ranks=(phy=[0, 1], tip=[1]), family, criterion=:bic, iterations=0)
    implicit = select_lv(Y, sources; options...)
    explicit = select_lv(Y, sources; options..., N=ones(Int, p, n))
    @test length(explicit.attempts) == 2
    @test explicit.best === implicit.best === nothing
    for (first, second) in zip(implicit.attempts, explicit.attempts)
        @test first.status === second.status === :nonconverged
        @test first.loglik == second.loglik
        @test first.nobs == length(Y)
    end
    @test_throws ArgumentError select_lv(Y .+ 1, sources; options...)
    @test_throws ArgumentError select_lv(zeros(Int, p, n), sources; options...)
    mixed = ones(Int, p, n)
    mixed[1, 1] = 2
    @test_throws ArgumentError select_lv(Y, sources; options..., N=mixed)

    # Large isolated loadings and large link-scale variation have different
    # signatures. Check each arm using source parameters in their fitted order.
    for (loadings, expected) in (([3.0, 0.03, 0.04], "loading ratio"),
                                  ([10.0, 10.0, 10.0], "link-scale SD"))
        covparams = vcat(fill(log(0.5), p), loadings, fill(log(0.5), p))
        fit = (; converged=true, beta=zeros(p), parameters=vcat(zeros(p), covparams),
                trait_covariances=GLLVModels._source_trait_covariances(sources, p, covparams))
        @test occursin(expected, GLLVModels._bernoulli_rank_diagnostic(fit, Y, sources, nothing))
    end

    rare = [1 1 1 1 1 1 1 1 1 0; 0 1 0 1 0 1 0 1 0 1; 1 0 1 0 1 0 1 0 1 0]
    units = 1:size(rare, 2)
    unit_kernel = Matrix{Float64}(I, length(units), length(units))
    rare_sources = [SourceCovariance(unit_kernel; groups=units, name=:tip, rank=1, unique=true)]
    beta = [log(200.0), 0.0, 0.0]
    covparams = vcat([0.2, 0.2, 0.3], fill(log(0.3), p))
    saturated = (; converged=true, beta, parameters=vcat(beta, covparams),
                  trait_covariances=GLLVModels._source_trait_covariances(rare_sources, p, covparams))
    @test occursin("saturation diagnostic",
                   GLLVModels._bernoulli_rank_diagnostic(saturated, rare, rare_sources, nothing))
end

@testset "Bernoulli held-block score and training outcome checks" begin
    G = GLLVModels
    family = G.Binomial()
    Y = [1 0 1]
    N = ones(Int, size(Y))
    source = SourceCovariance(0.65 .* [0.8^abs(i-j) for i in 1:3, j in 1:3];
                              groups=1:3, name=:phy, mode=:indep)
    design = Matrix{Float64}(I, 3, 3)
    function train(data, trials, sources, train_design)
        @test data == [1;;] && trials == [1;;]
        @test size(only(sources).projection, 1) == 1
        @test train_design == [1.0 0 0]
        return G.LaplaceRankSourcesFit([-0.3, -0.1, 0.15], [ones(1, 1)], Float64[],
            -0.837242732468306, 1, true, 0.0, 1, NamedTuple[], Float64[], Float64[], Float64[])
    end
    evaluate(data) = G._structured_canonical_cv_score(data, N, design, [1], [source], family, train)
    @test evaluate(Y) ≈ -1.40750394024714 atol=1e-9
    @test evaluate([1 1 1]) ≈ -1.10773693038941 atol=1e-9

    data = [0 0 0 0 1 1 1 1; 0 1 1 0 1 0 0 1]
    groups = repeat(1:4; inner=2)
    source = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups,
                              name=:phy, mode=:indep)
    folds = repeat(1:2; inner=4)
    options = (; ranks=(phy=[0],), family, criterion=:blocked_cv, iterations=0)
    @test_throws ArgumentError select_lv(data, [source]; options..., folds)
    @test_throws ArgumentError select_lv(data, [source]; options..., site_groups=groups,
                                         folds=[1, 2, 1, 1, 2, 2, 2, 2])
    for response in (data, zeros(Int, size(data)))
        failed = select_lv(response, [source]; options..., folds, site_groups=groups)
        @test !failed.complete && failed.best === nothing
        @test all(f -> ismissing(f.log_score) && occursin("both successes and failures", f.message),
                  only(failed.attempts).folds)
    end
end
