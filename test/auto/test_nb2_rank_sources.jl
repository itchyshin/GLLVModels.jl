using GLLVModels
using LinearAlgebra
using Test

@testset "structured NB2 rank fit and log-size gradients" begin
    Y = [0 2 6 0 8 1 0 5; 4 0 7 1 0 2 0 6; 2 1 0 3 11 0 1 2]
    family = GLLVModels.NegativeBinomial(1.5, 0.5)
    p, n = size(Y)
    design = GLLVModels._trait_mean_design(p, n)
    y = vec(Float64.(Y))
    trials = ones(length(y))
    for groups in (collect(1:n), repeat(1:(n÷2); inner=2))
        k = maximum(groups)
        K = [0.6^abs(i-j) for i in 1:k, j in 1:k]
        sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
                   SourceCovariance(Matrix{Float64}(I, k, k); groups, name=:tip, rank=1, unique=true)]
        kernels = [s.projection * s.covariance * s.projection' for s in sources]
        projected, lift = GLLVModels._rank_source_span(sources, kernels, p)
        @test (lift === nothing) == (k == n)
        if lift !== nothing
            @test lift * kron(projected[1], Matrix{Float64}(I, p, p)) * lift' ≈
                kron(kernels[1], Matrix{Float64}(I, p, p))
        end
        start = GLLVModels._laplace_rank_start(Y, design, sources; family)
        fg!(F, G, theta) = GLLVModels._laplace_rank_fg!(
            F, G, theta, y, trials, design, projected, sources, p; family, lift)
        for theta in (start, start + 0.2sin.(eachindex(start)))
            gradient = similar(theta)
            @test isfinite(fg!(true, gradient, theta))
            for j in eachindex(theta)
                step = zeros(length(theta))
                step[j] = 1e-5
                numeric = (fg!(true, nothing, theta + step) - fg!(true, nothing, theta - step)) / 2e-5
                @test isapprox(gradient[j], numeric; atol=1e-6, rtol=1e-6)
            end
        end
        short = GLLVModels._fit_laplace_rank_sources(Y; sources, family, iterations=0)
        @test !short.converged && short.sizes ≈ fill(family.r, p)
        fit = GLLVModels._fit_laplace_rank_sources(Y; sources, family, iterations=80)
        fresh = similar(fit.parameters)
        @test fit.loglik > short.loglik && fit.loglik ≈ -fg!(true, fresh, fit.parameters)
        @test fit.gradient_norm ≈ norm(fresh, Inf)
        @test GLLVModels.nobs(fit) == length(Y)
        @test GLLVModels.dof(fit) == 5p
        @test length(fit.sizes) == p && all(>(0), fit.sizes)
        @test maximum(fit.sizes) > minimum(fit.sizes)
        @test isdiag(fit.trait_covariances[1]) && all(>(0), diag(fit.trait_covariances[1]))
        @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y .+ 0.5; sources, family)
        @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(fill(2^53 + 1, p, n); sources, family)
        @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y; sources, family, N=ones(p, n))
    end
end

@testset "covariance span accounts for source scaling" begin
    sources = [SourceCovariance(ones(1, 1), reshape([1.0, 0.0], 2, 1); name=:a, mode=:indep),
               SourceCovariance(fill(1e34, 1, 1), reshape([0.0, 1e-17], 2, 1); name=:b, mode=:indep)]
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = GLLVModels._rank_source_span(sources, projected, 3)
    @test lift === nothing && reduced == projected
end

@testset "NB2 selector scores and dispersion diagnostics" begin
    Y = [0 2 6 0 8 1 0 5; 4 0 7 1 0 2 0 6; 2 1 0 3 11 0 1 2]
    p, n = size(Y)
    groups = repeat(1:(n÷2); inner=2)
    source = SourceCovariance(Matrix{Float64}(I, n÷2, n÷2); groups, name=:tip, mode=:indep)
    family = GLLVModels.NegativeBinomial(1.0, 0.5)
    options = (; family, ranks=(tip=0:1,))
    @test_throws ArgumentError select_lv(Y, [source]; options..., criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(Y, [source]; options..., criterion=:bic, N=ones(p, n))
    @test_throws ArgumentError select_lv(Y, [source]; options..., criterion=:bic, site_groups=groups[2:end])
    @test_throws ArgumentError select_lv(Y, [source]; options..., criterion=:bic_sites, site_groups=ones(n))
    short = select_lv(Y, [source]; options..., criterion=:bic, site_groups=groups, iterations=0)
    @test length(short.attempts) == 2 && all(row -> row.status === :nonconverged, short.attempts)
    @test short.best === nothing
    @test all(row -> row.nobs == p*n && row.bic ≈ -2row.loglik + log(p*n)*row.npar, short.attempts)
    @test all(row -> row.bic_sites ≈ -2row.loglik + log(n÷2)*row.npar, short.attempts)

    good = first(short.attempts).fit
    @test GLLVModels._nb2_rank_diagnostic(good, p) === nothing
    @test GLLVModels._nb2_rank_diagnostic((; sizes=[1.0, Inf, 2.0]), p) !== nothing
    flagged = GLLVModels.LaplaceRankSourcesFit(good.beta, good.trait_covariances, good.parameters,
        good.loglik, good.observations, true, 0.0, 0, NamedTuple[], [1.0, 1e4, 2.0], Float64[])
    result = GLLVModels._select_structured_ranks(_ -> flagged, [source], (tip=[0],);
        criterion=:bic, ntraits=p, cells=length(Y), sites=n÷2,
        check_fit=fit -> GLLVModels._nb2_rank_diagnostic(fit, p))
    row = only(result.attempts)
    @test row.status === :diagnostic_failure
    @test occursin("Poisson-limit", row.message) && occursin("trait rows 2", row.message)
    @test isfinite(row.bic) && row.fit === flagged
    @test result.best === nothing
end
