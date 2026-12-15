using GLLVModels, LinearAlgebra, Logging, Random, Test
using Distributions: Gamma, Poisson

@testset "Complete replicated Tweedie structured ranks" begin
    G = GLLVModels
    Y = [0.0 0.4 1.0 0.0 0.2 1.6 0.5 0.9 0.3 1.5 0.2 1.1;
         0.5 0.3 0.0 1.4 2.1 0.2 0.6 0.4 1.3 0.9 2.2 0.5;
         0.8 1.1 0.0 0.5 0.1 0.4 0.9 1.5 1.0 0.3 0.2 0.1]
    p, n = size(Y)
    site_groups = repeat(1:6; inner=2)
    K = [0.65^abs(i-j) for i in 1:6, j in 1:6]
    sources = [SourceCovariance(K; groups=site_groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 6, 6); groups=site_groups, name=:tip, mode=:indep)]
    opts = (; site_groups, ranks=(phy=0:1, tip=0:1), family=G.TweedieED(1.0, 1.5),
             criterion=:bic_sites, iterations=0)
    for mode in (:shared, :species)
        result = select_lv(Y,sources; opts..., power_group=mode)
        offset = mode === :species ? p : 0
        @test getproperty.(result.attempts, :npar) == [12, 15, 15, 18] .+ offset
        @test all(r -> r.nobs == length(Y) && r.status === :nonconverged, result.attempts)
        @test !result.complete && result.best === nothing
        r = last(result.attempts)
        fit = r.fit
        @test fit.powers == fill(1.5, p)
        @test fit.dispersion == ones(p)
        @test r.aic ≈ -2r.loglik + 2r.npar
        @test r.bic ≈ -2r.loglik + log(length(Y)) * r.npar
        @test r.bic_sites ≈ -2r.loglik + log(6) * r.npar

        C = kron(K, fit.trait_covariances[1]) + kron(Matrix{Float64}(I, 6, 6), fit.trait_covariances[2])
        cell = vec(hcat([(g-1)*p .+ (1:p) for g in site_groups]...))
        L = Matrix(cholesky(Symmetric(C)).L)[cell,:]
        native = G.tweedie_grouped_marginal_loglik_laplace(reshape(Y, :, 1), L, repeat(fit.beta, n),
            repeat(fit.dispersion, n), repeat(fit.powers, n); hessian=:observed, maxiter=400, tol=1e-9)
        @test r.loglik ≈ native atol=1e-8 rtol=0

        candidate = G._structured_candidate_sources(sources, r.ranks)
        geometry = G._delta_rank_sources(candidate, site_groups, n, p)
        fixed_power = mode === :shared ? 1.5 : nothing
        theta = copy(fit.parameters)
        if mode === :species
            theta[end-p+1:end] .= G._tweedie_rank_raw.([1.3, 1.48, 1.68])
        end
        objective(t, g=nothing) = G._tweedie_rank_fg!(true, g, t, Y, candidate, geometry, fixed_power)
        gradient = similar(theta)
        @test isfinite(objective(theta, gradient))
        for j in eachindex(theta)
            plus, minus = copy(theta), copy(theta)
            plus[j] += 2e-5
            minus[j] -= 2e-5
            @test gradient[j] ≈ (objective(plus) - objective(minus)) / 4e-5 atol=4e-6
        end

        mask = trues(size(Y))
        mask[1, [2, 11]] .= false
        mask[3, 5] = false
        omitted = copy(Y)
        omitted[.!mask] .= -9.0
        observed = G._delta_rank_observed(omitted, mask)
        measured(t, g=nothing) = G._tweedie_rank_fg!(true, g, t, omitted, candidate, geometry, fixed_power; observed)
        @test isfinite(measured(theta, gradient))
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = 2e-5
            @test gradient[j] ≈ (measured(theta + step) - measured(theta - step)) / 4e-5 atol=4e-6
        end
        powers = fixed_power === nothing ? G._tweedie_rank_power.(theta[end-p+1:end]) : fill(fixed_power, p)
        native = G.tweedie_grouped_marginal_loglik_laplace(reshape(Y[mask], :, 1), L[observed.cells, :],
            fit.beta[observed.traits], fit.dispersion[observed.traits], powers[observed.traits];
            hessian=:observed, maxiter=400, tol=1e-9)
        @test -measured(theta) ≈ native atol=1e-8 rtol=0
    end
    fixed = select_lv(Y .+ 0.01, sources; opts..., power=1.45, ranks=(phy=[0], tip=[0]))
    @test only(fixed.attempts).fit.powers == fill(1.45, p)
    all_measured = select_lv(Y, sources; opts..., mask=trues(size(Y)))
    @test all(row -> row.nobs == length(Y), all_measured.attempts)
    @test_throws ArgumentError select_lv(Y, sources; opts..., mask=ones(Int, size(Y)))
    missing_y = Matrix{Union{Missing,Float64}}(Y)
    missing_y[1, 1] = missing
    @test_throws r"marks.*observed" select_lv(missing_y, sources; opts..., mask=trues(size(Y)))
    positive_only = select_lv(Y, sources; opts..., mask=Y .> 0)
    @test all(row -> row.nobs == count(>(0), Y), positive_only.attempts)
    @test_throws r"native interior power" select_lv(Y,sources; opts..., power=1.0)
    @test_throws r"power cannot fix" select_lv(Y,sources; opts..., power=1.5, power_group=:species)
    @test_throws r"requires LogLink" select_lv(Y,sources; opts..., link=ProbitLink())
    @test_throws r"Tweedie.*site_groups" select_lv(Y,sources; opts..., site_groups=nothing)
    shortcut = @test_logs (:info, r"no eligible structured rank combination") begin
        fit_gllvm(Y,sources; opts...)
    end
    @test shortcut === nothing
end

@testset "Replicated Tweedie blocked CV" begin
    G = GLLVModels
    p, n_groups, reps = 3, 24, 6
    rng = MersenneTwister(123192)
    groups = repeat(1:n_groups; inner=reps)
    folds = mod1.(groups, 2)
    K = [0.6^abs(i-j) for i in 1:n_groups, j in 1:n_groups]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, n_groups, n_groups); groups, name=:tip, mode=:indep)]
    eta = 0.38 .* (randn(rng, p, n_groups) * cholesky(K).U) + 0.33 .* randn(rng, p, n_groups)
    mu = exp.(eta[:, groups])
    powers, dispersions = [1.44, 1.52, 1.59], [0.63, 0.89, 1.1]
    Y = map(CartesianIndices(mu)) do cell
        trait = cell[1]
        pw, phi, mean = powers[trait], dispersions[trait], mu[cell]
        events = rand(rng, Poisson(mean^(2-pw) / (phi * (2-pw))))
        return iszero(events) ? 0.0 : rand(rng, Gamma(events * (2-pw) / (pw-1), phi * (pw-1) * mean^(pw-1)))
    end
    training = findall(!=(1), folds)
    held = findall(==(1), folds)
    geometry = G._delta_rank_sources(sources, groups, length(groups), p)
    options = (; ranks=(phy=[0], tip=[0]), site_groups=groups,
                family=G.TweedieED(1.0, 1.5), criterion=:blocked_cv, folds)

    for (power_group, fixed_power) in ((:shared, 1.5), (:species, nothing))
        result = select_lv(Y, sources; options..., power_group)
        @test result.complete && result.best.fit !== nothing
        candidate = only(result.attempts)
        @test candidate.status === :ok
        @test candidate.blocked_cv == -sum(row -> row.log_score, candidate.folds)

        training_fit(data) = G._tweedie_rank_cv_point(data, sources, geometry, training, 1.5, fixed_power;
                                                     g_tol=1e-6, iterations=500, optimizer=nothing)
        original = training_fit(Y)
        changed = copy(Y)
        changed[1, first(held)] += 0.47
        perturbed = training_fit(changed)
        @test original.fit.parameters == perturbed.fit.parameters
        @test original.fit.dispersion == perturbed.fit.dispersion
        @test original.fit.powers == perturbed.fit.powers
        @test original.training_loglik == perturbed.training_loglik
        @test original.joint_loglik != perturbed.joint_loglik
        @test original.held_score ≈ candidate.folds[1].log_score atol=1e-8 rtol=0
        @test G.nobs(original.fit) == length(training) * p
        @test G.dof(original.fit) == (fixed_power === nothing ? 5p : 4p)
    end

    @testset "Measured Tweedie fits and predicts with both power specifications" begin
        mask = trues(size(Y))
        for fold in unique(folds)
            cols = findall(==(fold), folds)
            mask[1, cols[1]] = false
            mask[3, cols[2]] = false
        end
        mask[1, 4] = false
        omitted = copy(Y)
        omitted[.!mask] .= -9.0
        missing_y = Matrix{Union{Missing,Float64}}(Y)
        missing_y[.!mask] .= missing
        ic_options = (; options..., criterion=:bic_sites, folds=nothing)

        for (power_group, fixed_power) in ((:shared, 1.5), (:species, nothing))
            explicit = select_lv(omitted, sources; ic_options..., power_group, mask)
            implicit = select_lv(missing_y, sources; ic_options..., power_group, criterion=:bic)
            @test explicit.complete && implicit.complete
            @test explicit.observation_mask == implicit.observation_mask == mask
            @test explicit.best.fit.parameters == implicit.best.fit.parameters
            row = explicit.best
            @test row.nobs == count(mask) && row.npar == (fixed_power === nothing ? 5p : 4p)
            @test row.aic ≈ -2row.loglik + 2row.npar
            @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
            @test row.bic_sites ≈ -2row.loglik + log(n_groups) * row.npar
            @test all(B -> isdiag(B) && all(>(0), diag(B)), row.fit.trait_covariances)
            if fixed_power === nothing
                @test length(unique(row.fit.powers)) == p && all(x -> 1 < x < 2, row.fit.powers)
            else
                @test row.fit.powers == fill(fixed_power, p)
            end

            comparison = select_lv(omitted, sources; options..., power_group, mask)
            @test comparison.complete && comparison.best.fit.parameters == row.fit.parameters
            @test comparison.best.blocked_cv ≈ -sum(f -> f.log_score, comparison.best.folds)
            for fold in comparison.best.folds
                held_mask = mask .& reshape(folds .== fold.fold, 1, :)
                train_mask = mask .& .!held_mask
                @test fold.n_train == count(train_mask) && fold.n_held == count(held_mask)
                @test fold.groups_train + fold.groups_held == n_groups
                @test fold.zeros_train == count(iszero, Y[train_mask])
                @test fold.zeros_held == count(iszero, Y[held_mask])
            end
            shortcut = with_logger(NullLogger()) do
                fit_gllvm(missing_y, sources; options..., power_group)
            end
            @test shortcut.parameters == comparison.best.fit.parameters

            cv_point(data) = G._tweedie_rank_cv_point(data, sources, geometry, training, 1.5, fixed_power;
                                                     g_tol=1e-6, iterations=500, optimizer=nothing, mask)
            original = cv_point(omitted)
            changed = copy(omitted)
            held_positive = findfirst(mask .& reshape(folds .== 1, 1, :) .& (Y .> 0))
            changed[held_positive] *= 1.7
            perturbed = cv_point(changed)
            @test original.fit.parameters == perturbed.fit.parameters
            @test original.training_loglik == perturbed.training_loglik
            @test abs(original.held_score - perturbed.held_score) > 1e-6
            @test original.held_score == first(comparison.best.folds).log_score
        end

        one_positive = copy(mask)
        many = [col for col in training if mask[1, col] && Y[1, col] > 0]
        one_positive[1, many[2:end]] .= false
        failed = select_lv(Y, sources; options..., mask=one_positive)
        failed_fold = first(only(failed.attempts).folds)
        @test !failed.complete && failed.best === nothing && ismissing(failed_fold.log_score)
        @test failed_fold.n_train == count(one_positive[:, training])
        @test occursin("training data requires at least two distinct positive amounts", failed_fold.message)
        @test isfinite(last(only(failed.attempts).folds).log_score)
        no_fit = @test_logs (:info, r"no eligible structured rank combination") begin
            fit_gllvm(Y, sources; options..., mask=one_positive)
        end
        @test no_fit === nothing

        no_held = copy(mask)
        no_held[:, held] .= false
        failed_held = select_lv(Y, sources; options..., mask=no_held, iterations=0)
        fold = first(only(failed_held.attempts).folds)
        @test !failed_held.complete && failed_held.best === nothing && ismissing(fold.log_score)
        @test fold.n_held == fold.groups_held == 0
        @test occursin("no observed held responses", fold.message)
    end

    unsupported = copy(Y)
    unsupported[1, training] .= 0.3
    result = select_lv(unsupported, sources; options...)
    row = only(result.attempts)
    @test !result.complete && result.best === nothing
    @test row.status === :incomplete && ismissing(row.blocked_cv)
    @test ismissing(row.folds[1].log_score)
    @test occursin("training data requires at least two distinct positive amounts", row.folds[1].message)
    @test isfinite(row.folds[2].log_score)
    no_winner = @test_logs (:info, r"no eligible structured rank combination") begin
        fit_gllvm(unsupported, sources; options...)
    end
    @test no_winner === nothing
    split = copy(folds)
    split[1] = 2
    @test_throws r"group .* belongs to more than one fold" select_lv(Y, sources; options..., folds=split)
    @test_throws r"supply one fold label" select_lv(Y, sources; options..., folds=nothing)
    @test_throws r"fold assignments require" select_lv(Y, sources; options..., criterion=:aic)
end

@testset "Tweedie blocked score admits positive log density" begin
    G = GLLVModels
    groups = [1, 1, 2, 2, 3]
    K = [0.6^abs(i-j) for i in 1:3, j in 1:3]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 3, 3); groups, name=:tip, mode=:indep)]
    Y = reshape([0.07, 0.09, 0.084, 0.062, 0.025], 1, :)
    geometry = G._delta_rank_sources(sources, groups, length(groups), 1)
    training = 1:4
    Y_train = Y[:, training]
    training_geometry = G._delta_rank_training_geometry(geometry, training, 1)
    sd = log(sqrt(0.0026))
    for (phi, power, fixed) in ((0.43, 1.5, true), (0.62, 1.7, false))
        theta = [-2.2, sd, sd, log(phi)]
        power_spec = fixed ? power : nothing
        fixed || push!(theta, G._tweedie_rank_raw(power))
        train = G._tweedie_rank_point(theta, Y_train, sources, training_geometry, power_spec)
        point = G._tweedie_rank_held_point(theta, Y, sources, geometry, Y_train, training_geometry,
                                           power_spec, train.value)
        @test point.held_score > 0
        @test point.held_score == point.joint_loglik - point.training_loglik
    end
end
