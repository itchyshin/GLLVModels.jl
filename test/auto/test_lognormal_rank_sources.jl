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

@testset "structured masked Lognormal likelihood and whole-fold prediction" begin
    rng = MersenneTwister(54821)
    p, g = 3, 16
    groups = repeat(1:g; inner=2)
    n = length(groups)
    folds = repeat(1:4; inner=8)
    K = [0.6^abs(i-j) for i in 1:g, j in 1:g]
    phy = 0.65 .* randn(rng, p, g) * cholesky(Symmetric(K)).U
    tip = 0.55 .* randn(rng, p, g)
    sigma = 0.26
    Y = exp.(0.4 .+ phy[:, groups] + tip[:, groups] + sigma .* randn(rng, p, n))
    sources = [SourceCovariance(K + 1e-8I; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, g, g); groups, name=:tip, mode=:indep)]
    mask = trues(p, n)
    mask[1, 2] = mask[2, 9] = mask[3, 21] = mask[1, 29] = false
    mask[:, end-1:end] .= false
    hidden = copy(Y)
    hidden[.!mask] = repeat([0.0, -1.0, NaN, Inf, -Inf], 2)
    absent = Matrix{Union{Missing,Float64}}(Y)
    absent[.!mask] .= missing
    options = (; family=Lognormal(), ranks=(phy=[0], tip=[0]), site_groups=groups, sigma_eps_fixed=sigma)

    function covariance(fit)
        V = Matrix{Float64}(I, length(Y), length(Y)) .* fit.sigma_eps^2
        for (source, trait_covariance) in zip(sources, fit.trait_covariances)
            V .+= kron(source.projection * source.covariance * source.projection', trait_covariance)
        end
        return V
    end
    function logdensity(V, residual)
        factor = cholesky(Symmetric(V))
        return -(length(residual) * log(2π) + logdet(factor) + dot(residual, factor \ residual)) / 2
    end
    function observed_loglik(fit)
        gaussian = fit.gaussian_fit
        cells = findall(vec(mask))
        residual = vec(log.(Y) .- gaussian.beta)[cells]
        return logdensity(covariance(gaussian)[cells, cells], residual) - sum(log, Y[mask])
    end

    ic = select_lv(hidden, sources; options..., mask, criterion=:bic)
    @test ic.observation_mask == mask
    @test ic.complete && ic.best.status === :ok && ic.best.fit isa GLLVModels.LognormalSourcesFit
    ll = observed_loglik(ic.best.fit)
    @test ic.best.loglik ≈ ll atol=1e-9
    @test ic.best.nobs == GLLVModels.nobs(ic.best.fit) == count(mask)
    @test ic.best.aic ≈ -2ll + 2ic.best.npar
    @test ic.best.bic ≈ -2ll + log(count(mask)) * ic.best.npar
    @test ic.best.bic_sites ≈ -2ll + log(g-1) * ic.best.npar
    inferred = select_lv(absent, sources; options..., criterion=:bic_sites)
    @test inferred.observation_mask == mask
    @test inferred.best.fit.gaussian_fit.parameters == ic.best.fit.gaussian_fit.parameters

    for invalid in (0.0, -1.0, Inf, -Inf, NaN)
        invalid_observed = copy(hidden)
        invalid_observed[1, 1] = invalid
        @test_throws ArgumentError select_lv(invalid_observed, sources; options..., mask, criterion=:aic)
    end
    @test_throws ArgumentError select_lv(absent, sources; options..., mask=trues(size(Y)), criterion=:bic)
    @test_throws ArgumentError select_lv(hidden, sources; options..., mask, criterion=:bic, N=ones(p, n))
    @test_throws ArgumentError select_lv(hidden, sources; options..., mask, criterion=:bic, folds)
    full = select_lv(Y, sources; options..., criterion=:bic, iterations=0)
    full_mask = select_lv(Y, sources; options..., criterion=:bic, iterations=0, mask=trues(size(Y)))
    @test propertynames(full_mask) == propertynames(full)
    @test only(full_mask.attempts).fit.gaussian_fit.parameters ==
          only(full.attempts).fit.gaussian_fit.parameters

    cv_options = (; options..., folds, mask, criterion=:blocked_cv)
    cv = select_lv(hidden, sources; cv_options...)
    @test cv.complete && cv.refit_message === nothing && cv.best.fit isa GLLVModels.LognormalSourcesFit
    @test cv.observation_mask == mask
    @test GLLVModels.loglikelihood(cv.best.fit) ≈ observed_loglik(cv.best.fit) atol=1e-9
    scores = only(cv.attempts).folds
    @test [(s.n_train, s.n_held) for s in scores] ==
          [(count(mask[:, folds .!= f]), count(mask[:, folds .== f])) for f in 1:4]
    @test [(s.groups_train, s.groups_held) for s in scores] == [(11, 4), (11, 4), (11, 4), (12, 3)]
    @test cv.best.blocked_cv ≈ -sum(s.log_score for s in scores)

    training = findall(!=(1), folds)
    training_sources = [SourceCovariance(s.covariance, s.projection[training, :]; s.name, s.mode) for s in sources]
    fit_training(optimizer) = GLLVModels._fit_masked_gaussian_rank(log.(Y[:, training]), mask[:, training],
        training_sources; X=nothing, coefficient_names=nothing, sigma_eps_fixed=sigma, g_tol=1e-6,
        iterations=500, optimizer)
    fit = fit_training(nothing)
    fit.converged || (fit = fit_training(Optim.BFGS()))
    @test fit.converged && fit.gradient_norm <= 1e-6
    train_cells = findall(vec(mask .& reshape(folds .!= 1, 1, :)))
    held_cells = findall(vec(mask .& reshape(folds .== 1, 1, :)))
    V = covariance(fit)
    cross = V[held_cells, train_cells]
    Vtrain = cholesky(Symmetric(V[train_cells, train_cells]))
    conditional = V[held_cells, held_cells] - cross * (Vtrain \ cross')
    function held_density(data)
        residual = vec(log.(data) .- fit.beta)
        held_residual = residual[held_cells] - cross * (Vtrain \ residual[train_cells])
        return logdensity(conditional, held_residual) - sum(log, vec(data)[held_cells])
    end
    @test scores[1].log_score ≈ held_density(Y) atol=1e-8
    shifted = copy(Y)
    shifted[held_cells] .*= 1.3
    shifted_score = only(select_lv(shifted, sources; cv_options...).attempts).folds[1].log_score
    @test shifted_score ≈ held_density(shifted) atol=1e-8
    @test abs(shifted_score - scores[1].log_score) > 0.01
    shortcut = fit_gllvm(hidden, sources; cv_options...)
    @test shortcut.gaussian_fit.parameters == cv.best.fit.gaussian_fit.parameters

    split = copy(folds)
    split[2] = 2
    @test_throws ArgumentError select_lv(Y, sources; cv_options..., folds=split)
    @test_throws ArgumentError select_lv(Y, sources; cv_options..., site_groups=nothing)
    insufficient = mask .& reshape(in.(groups, Ref([1, 5])), 1, :)
    limited = select_lv(Y, sources; cv_options..., mask=insufficient, iterations=0)
    @test !limited.complete && !limited.provisional && limited.best === nothing
    @test limited.observation_mask == insufficient
    limited_scores = only(limited.attempts).folds
    @test limited_scores[1].groups_train == 1 && occursin("at least two observed groups", limited_scores[1].message)
    @test limited_scores[3].n_held == 0 && occursin("masked Lognormal fold has no observed held responses", limited_scores[3].message)
    absent_trait = copy(mask)
    absent_trait[3, folds .!= 1] .= false
    incomplete = select_lv(Y, sources; cv_options..., mask=absent_trait, iterations=0)
    @test incomplete.best === nothing
    @test occursin("trait 3", only(incomplete.attempts).folds[1].message)

    unconverged = select_lv(hidden, sources; cv_options..., iterations=0)
    @test !unconverged.complete && unconverged.best === nothing
    @test all(s -> ismissing(s.log_score) && occursin("masked Lognormal training fit did not converge", s.message),
              only(unconverged.attempts).folds)
    @test fit_gllvm(hidden, sources; cv_options..., iterations=0) === nothing

    identity = SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip, mode=:indep)
    aliased = select_lv(hidden, [identity]; family=Lognormal(), ranks=(tip=[0],), criterion=:bic, mask)
    @test aliased.best === nothing
    @test occursin("residual confounding", only(aliased.attempts).message)
end
