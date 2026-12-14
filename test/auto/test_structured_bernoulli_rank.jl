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
