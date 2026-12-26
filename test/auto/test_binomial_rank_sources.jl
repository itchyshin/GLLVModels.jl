using GLLVModels
using LinearAlgebra
using Test

@testset "structured multi-trial binomial rank fit" begin
    Y = [0 3 4 2 4 2; 4 2 6 0 3 5; 2 1 5 3 1 0]
    N = [5 5 6 5 5 5; 7 9 8 8 8 8; 6 5 7 6 6 6]
    family = GLLVModels.Binomial()
    p, n = size(Y)
    K = [0.6^abs(i-j) for i in 1:n, j in 1:n]
    sources = [SourceCovariance(K; groups=1:n, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip, rank=2, unique=true)]
    design = GLLVModels._trait_mean_design(p, n)
    start = GLLVModels._laplace_rank_start(Y, design, sources; family, N)
    projected = [s.covariance for s in sources]
    fg!(F, G, theta) = GLLVModels._laplace_rank_fg!(
        F, G, theta, vec(Y), vec(N), design, projected, sources, p; family)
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
    sources[2] = SourceCovariance(projected[2]; groups=1:n, name=:tip, rank=1, unique=true)
    fitted_start = GLLVModels._laplace_rank_start(Y, design, sources; family, N)
    fit = GLLVModels._fit_laplace_rank_sources(Y; sources, family, N)
    @test fit.loglik > -fg!(true, nothing, fitted_start)
    fresh = similar(fit.parameters)
    @test fit.loglik ≈ -fg!(true, fresh, fit.parameters)
    @test fit.gradient_norm ≈ norm(fresh, Inf)
    @test fit.converged == any(d -> d.accepted && d.loglik == fit.loglik, fit.optimizer_diagnostics)
    @test GLLVModels.nobs(fit) == length(Y)
    @test GLLVModels.dof(fit) == 4p
    @test isdiag(fit.trait_covariances[1]) && all(>(0), diag(fit.trait_covariances[1]))

    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y; sources, family)
    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y; sources, family, N=ones(Int, p, n))
    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y; sources, family, N=N .+ 0.5)
    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y; sources, family, N=fill(2^53 + 1, p, n))
    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y; sources, family, N=N[:, 2:end])
    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(N .+ 1; sources, family, N)
    @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(N; sources, family, N)

    options = (; family, N, ranks=(phy=0:1,))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:bic, N=nothing)
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=0:1,), N, criterion=:bic)
    short = select_lv(Y, sources; options..., criterion=:bic, iterations=0)
    @test length(short.attempts) == 2 && all(row -> row.status === :nonconverged, short.attempts)
    @test all(row -> row.nobs == length(Y), short.attempts)
    @test short.best === nothing
end
