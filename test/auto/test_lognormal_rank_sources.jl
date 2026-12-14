using GLLVModels
using GLLVModels: Optim
using LinearAlgebra
using Random
using Test

@testset "structured Lognormal rank likelihood includes the response Jacobian" begin
    Z = [0.3 0.8 1.5 0.4 1.7 0.9 1.1 1.6;
         0.9 0.2 1.1 0.8 0.9 1.2 0.5 1.7;
         0.6 0.5 0.4 1.1 1.8 0.2 1.0 0.9]
    Y = exp.(Z)
    p, n = size(Y)
    groups = repeat(1:(n÷2); inner=2)
    K = [0.6^abs(i-j) for i in 1:(n÷2), j in 1:(n÷2)]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, n÷2, n÷2); groups, name=:tip,
                                rank=1, unique=true)]
    @test all(s -> !GLLVModels._lognormal_source_aliases_residual(s, p), sources)
    options = (; family=Lognormal(), ranks=(phy=[0], tip=[1]), site_groups=groups)
    result = select_lv(Y, sources; options..., criterion=:bic, iterations=0)
    row = only(result.attempts)
    fit = row.fit
    gaussian = fit.gaussian_fit
    direct = fit_gaussian_sources(log.(Y); sources, iterations=0)
    @test gaussian.parameters == direct.parameters
    @test fit.sigma_eps == gaussian.sigma_eps > 0 && !gaussian.residual_fixed
    @test fit.converged == gaussian.converged
    @test GLLVModels.coef(fit) == GLLVModels.coef(gaussian)
    @test GLLVModels.nobs(fit) == row.nobs == length(Y)
    @test GLLVModels.dof(fit) == row.npar == 4p + 1
    @test isdiag(gaussian.trait_covariances[1]) && all(>(0), diag(gaussian.trait_covariances[1]))

    V = Matrix{Float64}(I, length(Y), length(Y)) .* fit.sigma_eps^2
    for (source, trait_covariance) in zip(sources, gaussian.trait_covariances)
        V .+= kron(source.projection * source.covariance * source.projection', trait_covariance)
    end
    centered = vec(log.(Y)) - gaussian.mean_design * gaussian.beta
    factor = cholesky(Symmetric(V))
    gaussian_ll = -(length(Y)*log(2pi) + logdet(factor) + dot(centered, factor \ centered)) / 2
    @test gaussian_ll ≈ GLLVModels.loglikelihood(gaussian) atol=1e-10
    expected = gaussian_ll - sum(log, Y)
    @test abs(gaussian_ll - expected) > 1
    @test row.loglik ≈ expected atol=1e-10
    @test GLLVModels.loglikelihood(fit) == row.loglik
    @test row.aic ≈ -2expected + 2row.npar
    @test row.bic ≈ -2expected + log(length(Y))*row.npar
    @test row.bic_sites ≈ -2expected + log(n÷2)*row.npar
    @test row.status === :nonconverged && result.best === nothing

    for rejected in (0.0, -1.0, Inf, NaN)
        @test_throws ArgumentError select_lv(fill(rejected, p, n), sources; options..., criterion=:bic)
    end
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:bic, N=ones(p, n))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:bic, folds=groups)
end

@testset "structured Lognormal exact residual alias check" begin
    Y = [1.2 1.7 2.4 2.1; 2.5 1.9 1.2 1.8; 1.1 1.3 2.7 1.5]
    p, n = size(Y)
    K = Matrix{Float64}(I, n, n)
    identity_source(mode; kwargs...) = SourceCovariance(K; groups=1:n, name=:tip, mode, kwargs...)
    independent = identity_source(:indep)
    @test GLLVModels._lognormal_source_aliases_residual(independent, p)
    @test GLLVModels._lognormal_source_aliases_residual(identity_source(:indep; common=true), p)
    @test GLLVModels._lognormal_source_aliases_residual(identity_source(:dep), p)
    @test GLLVModels._lognormal_source_aliases_residual(identity_source(:latent; rank=p), p)
    @test !GLLVModels._lognormal_source_aliases_residual(identity_source(:latent; rank=1), p)
    unequal = SourceCovariance(Diagonal([1.0, 1.0, 2.0, 2.0]); groups=1:n, name=:tip, mode=:indep)
    @test !GLLVModels._lognormal_source_aliases_residual(unequal, p)
    options = (; family=Lognormal(), ranks=(tip=0:1,), criterion=:bic, iterations=0)
    aliased = select_lv(Y, [independent]; options...)
    @test !aliased.complete && aliased.best === nothing
    @test length(aliased.attempts) == 2
    @test all(row -> row.status === :error && occursin("confounded with source tip", row.message),
              aliased.attempts)
    fixed = select_lv(Y, [independent]; options..., sigma_eps_fixed=0.3)
    @test all(row -> isfinite(row.loglik) && row.fit.sigma_eps == 0.3, fixed.attempts)
    @test first(fixed.attempts).npar == 2p && first(fixed.attempts).fit.gaussian_fit.residual_fixed
    @test GLLVModels._lognormal_rank_diagnostic((; sigma_eps=0.0)) !== nothing
end

@testset "structured Lognormal blocked scores hold out whole groups on the original scale" begin
    rng = MersenneTwister(4821)
    p, num_groups = 3, 24
    groups = repeat(1:num_groups; inner=2)
    folds = repeat(1:4; inner=12)
    K = [0.7^abs(i-j) for i in 1:num_groups, j in 1:num_groups]
    phy = 0.8 .* randn(rng, p, num_groups) * cholesky(Symmetric(K)).U
    ordinary = 0.6 .* randn(rng, p, num_groups)
    sigma = 0.25
    Y = exp.(0.5 .+ phy[:, groups] + ordinary[:, groups] + sigma .* randn(rng, p, length(groups)))
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, num_groups, num_groups); groups, name=:tip, mode=:indep)]
    options = (; family=Lognormal(), ranks=(phy=[0], tip=[0]), criterion=:blocked_cv,
               folds, site_groups=groups, sigma_eps_fixed=sigma)
    result = select_lv(Y, sources; options...)
    @test result.complete && result.best.ranks == (phy=0, tip=0)
    @test result.best.fit isa GLLVModels.LognormalSourcesFit
    row = only(result.attempts)
    @test length(row.folds) == 4 && all(score -> score.message === nothing, row.folds)
    @test row.blocked_cv ≈ -sum(score.log_score for score in row.folds)

    train = findall(!=(1), folds)
    held = findall(==(1), folds)
    train_sources = [SourceCovariance(s.covariance, s.projection[train, :]; s.name, s.mode) for s in sources]
    optimizer = Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking())
    fitted = fit_gaussian_sources(log.(Y[:, train]); sources=train_sources, sigma_eps_fixed=sigma, optimizer)
    covariance = Matrix{Float64}(I, length(Y), length(Y)) .* sigma^2
    for (source, trait_covariance) in zip(sources, fitted.trait_covariances)
        covariance .+= kron(source.projection * source.covariance * source.projection', trait_covariance)
    end
    cells = reshape(1:length(Y), p, :)
    train_cells = vec(cells[:, train])
    held_cells = vec(cells[:, held])
    centered = vec(log.(Y) .- fitted.beta)
    cross = covariance[held_cells, train_cells]
    variance = covariance[held_cells, held_cells] - cross * (covariance[train_cells, train_cells] \ cross')
    offset = cross * (covariance[train_cells, train_cells] \ centered[train_cells])
    factor = cholesky(Symmetric(variance))
    function held_score(values)
        residual = vec(log.(values[:, held]) .- fitted.beta) - offset
        gaussian = -(length(residual) * log(2π) + logdet(factor) + dot(residual, factor \ residual)) / 2
        return gaussian - sum(log, values[:, held])
    end
    @test row.folds[1].log_score ≈ held_score(Y) atol=1e-8

    changed = copy(Y)
    changed[:, held] .*= exp(0.25)
    @test changed[:, train] == Y[:, train]
    changed_result = select_lv(changed, sources; options...)
    changed_score = only(changed_result.attempts).folds[1].log_score
    @test changed_score ≈ held_score(changed) atol=1e-8
    @test abs(changed_score - row.folds[1].log_score) > 1

    split = copy(folds)
    split[2] = 2
    @test_throws ArgumentError select_lv(Y, sources; options..., folds=split)
    failed = select_lv(Y, sources; options..., iterations=0)
    @test !failed.complete && failed.best === nothing
    @test any(score -> ismissing(score.log_score), only(failed.attempts).folds)
end
