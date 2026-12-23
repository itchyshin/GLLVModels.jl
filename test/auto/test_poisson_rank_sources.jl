using GLLVModels
using LinearAlgebra
using Test

@testset "structured Poisson rank source fit" begin
    Y = [1 4 2 2 5 3 2 3; 2 3 1 3 1 4 3 2; 1 0 2 2 3 1 2 3]
    p, n = size(Y)
    K = [0.6^abs(i-j) for i in 1:n, j in 1:n]
    sources = [SourceCovariance(K; groups=1:n, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip, rank=1, unique=true)]
    design = GLLVModels._trait_mean_design(p, n)
    start = GLLVModels._laplace_rank_start(Y, design, sources)
    covariance(parameters) = sum(kron(s.covariance, B) for (s, B) in zip(
        sources, GLLVModels._source_trait_covariances(sources, p, parameters[p+1:end])))
    score(parameters) = GLLVModels._laplace_rank_point(
        vec(Y), ones(length(Y)), design, covariance(parameters), parameters[1:p])
    fit = GLLVModels._fit_laplace_rank_sources(Y; sources, iterations=60)
    @test isfinite(fit.loglik) && fit.loglik > score(start)
    @test fit.loglik ≈ score(fit.parameters)
    @test GLLVModels.nobs(fit) == length(Y)
    @test GLLVModels.dof(fit) == 4p
    @test isdiag(fit.trait_covariances[1])
    short = GLLVModels._fit_laplace_rank_sources(Y; sources, iterations=0)
    @test !short.converged
    @test !only(short.optimizer_diagnostics).accepted
    @test only(short.optimizer_diagnostics).start_kind === :initial
    @test only(short.optimizer_diagnostics).iterations == 0
    redundant = vcat(sources, [SourceCovariance(K; groups=1:n, name=:other, mode=:indep)])
    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y; sources=redundant)
    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y .+ 0.1; sources)
    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(zeros(size(Y)); sources)
end

@testset "structured Poisson marginal gradient" begin
    Y = [1.0 4 2 2; 2 3 1 3; 1 0 2 2]
    p, n = size(Y)
    K = [0.6^abs(i-j) for i in 1:n, j in 1:n]
    sources = [SourceCovariance(K; groups=1:n, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip, rank=2, unique=true)]
    design = GLLVModels._trait_mean_design(p, n)
    start = GLLVModels._laplace_rank_start(Y, design, sources)
    y = vec(Y)
    trials = ones(length(y))
    projected = [s.covariance for s in sources]
    fg!(F, G, theta) = GLLVModels._laplace_rank_fg!(F, G, theta, y, trials, design, projected, sources, p)
    for theta in (start, start + 0.06sin.(eachindex(start)))
        gradient = zeros(length(theta))
        @test isfinite(fg!(true, gradient, theta))
        delta = 1e-5
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = delta
            numeric = (fg!(true, nothing, theta + step) - fg!(true, nothing, theta - step)) / (2delta)
            @test isapprox(gradient[j], numeric; atol=1e-6, rtol=1e-6)
        end
    end
end

@testset "Poisson rank selection dispatch fences" begin
    source = SourceCovariance(Matrix{Float64}(I, 4, 4); groups=1:4, name=:phy, mode=:indep)
    options = (; family=GLLVModels.Poisson(), ranks=(phy=0:1,))
    @test_throws ArgumentError select_lv(ones(3, 4), [source]; options..., criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(ones(3, 4), [source]; options..., criterion=:bic,
                                        sigma_eps_fixed=0.2)
    @test_throws ArgumentError select_lv(fill(0.5, 3, 4), [source]; options..., criterion=:bic)
end

@testset "Poisson information scores with a covariance singular through rounding" begin
    # Two measurements per group and no measurement-level source, so the
    # covariance of the 24 counts has many eigenvalues that are zero up to rounding.
    Y = [1 2 4 5 2 1 3 4; 2 3 3 2 1 1 4 5; 1 1 0 2 2 3 3 2]
    p, n = size(Y)
    groups = repeat(1:4; inner=2)
    K = [0.6^abs(i-j) for i in 1:4, j in 1:4]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)]
    for criterion in (:aic, :bic, :bic_sites)
        result = select_lv(Y, sources; ranks=(tip=0:1,), family=GLLVModels.Poisson(),
                           criterion, site_groups=groups)
        @test result.complete
        @test all(a -> a.status === :ok && isfinite(getproperty(a, criterion)), result.attempts)
    end
    design = GLLVModels._trait_mean_design(p, n)
    beta = GLLVModels._laplace_rank_start(Y, design, sources)[1:p]
    covariance = sum(kron(s.projection * s.covariance * s.projection', Matrix(0.2I, p, p))
                     for s in sources)
    value(V) = GLLVModels._laplace_rank_point(vec(Float64.(Y)), ones(length(Y)), design, V, beta;
                                              allow_roundoff_psd=true)
    @test isfinite(value(covariance))
    @test value(covariance - 0.01I) == -Inf
end
