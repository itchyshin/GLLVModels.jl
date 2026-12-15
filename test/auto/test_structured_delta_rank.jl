using GLLVModels, LinearAlgebra, Logging, Random, Test

@testset "Complete structured Delta information criteria" begin
    G = GLLVModels
    p, sites, reps = 3, 16, 6
    rng = MersenneTwister(20261215)
    groups = repeat(1:sites; inner=reps)
    kernel = [0.65^abs(i-j) for i in 1:sites, j in 1:sites]
    sources = [SourceCovariance(kernel; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, sites, sites); groups, name=:tip, mode=:indep)]
    eta_group = [0.0, 0.35, 0.2] .+ 0.45 .* (randn(rng, p, sites) * cholesky(kernel).U) .+
        0.4 .* randn(rng, p, sites)
    eta = eta_group[:, groups]
    present = rand(rng, size(eta)...) .< inv.(1 .+ exp.(-eta))
    lognormal = present .* exp.(eta .+ 0.55 .* randn(rng, size(eta)...))
    # Shape 3, using the sum of three independent unit exponential variates.
    gamma = present .* exp.(eta) .* sum(randexp(rng, p, length(groups), 3); dims=3)[:, :, 1] ./ 3
    ranks = (phy=0:1, tip=0:1)
    options = (; criterion=:bic_sites, site_groups=groups, predictor=:shared)

    for (Y, family) in ((lognormal, DeltaLogNormal()), (gamma, DeltaGamma()))
        initial = select_lv(Y, sources; options..., ranks, family, iterations=0)
        @test [row.npar for row in initial.attempts] == [12, 15, 15, 18]
        @test all(row -> row.status === :nonconverged && row.nobs == length(Y), initial.attempts)
        @test all(row -> occursin("maximum outer gradient", row.message), initial.attempts)
        @test initial.best === nothing && !initial.complete
        candidate = last(initial.attempts)
        fit = candidate.fit
        @test length(fit.dispersion) == p && all(>(0), fit.dispersion)
        @test all(B -> all(>(0), diag(B)), fit.trait_covariances)

        expanded = [SourceCovariance(s.covariance, s.projection; name=s.name, rank=1, unique=true) for s in sources]
        geometry = G._delta_rank_sources(expanded, groups, length(groups), p)
        log_Y = log.(Y)
        theta = fit.parameters
        function fg(t, gradient=nothing)
            return G._delta_rank_fg!(true, gradient, t, family, log_Y, geometry.projected,
                                      expanded, geometry.lift, geometry.kernel_factors)
        end
        gradient = similar(theta)
        @test isfinite(fg(theta, gradient))
        for j in eachindex(theta)
            plus, minus = copy(theta), copy(theta)
            plus[j] += 2e-5
            minus[j] -= 2e-5
            @test gradient[j] ≈ (fg(plus) - fg(minus)) / 4e-5 atol=4e-6
        end

        C = kron(kernel, fit.trait_covariances[1]) +
            kron(Matrix{Float64}(I, sites, sites), fit.trait_covariances[2])
        row_ids = vcat([collect((g-1)*p+1:g*p) for g in groups]...)
        loading = Matrix(cholesky(Symmetric(C)).L)[row_ids, :]
        beta = repeat(fit.beta, length(groups))
        dispersion = repeat(fit.dispersion, length(groups))
        y = reshape(vec(Y), :, 1)
        native = family isa DeltaGamma ?
            G.delta_gamma_marginal_loglik_laplace(y, loading, beta, beta, dispersion;
                Λz=loading, hessian=:observed, maxiter=400, tol=1e-9) :
            G.delta_lognormal_marginal_loglik_laplace(y, loading, beta, beta, dispersion;
                Λz=loading, maxiter=400, tol=1e-9)
        @test candidate.loglik ≈ native atol=1e-8 rtol=0

        rank_zero = (phy=[0], tip=[0])
        selected = select_lv(Y, sources; options..., ranks=rank_zero, family)
        @test selected.complete && selected.best === only(selected.attempts)
        row = selected.best
        @test row.nobs == length(Y) && row.npar == 4p
        @test row.aic ≈ -2row.loglik + 2row.npar
        @test row.bic ≈ -2row.loglik + log(length(Y)) * row.npar
        @test row.bic_sites ≈ -2row.loglik + log(sites) * row.npar
        @test row.fit.gradient_norm <= 1e-6
        @test row.fit.mode_gradient <= 1e-10
        @test norm(row.fit.beta - [0.0, 0.35, 0.2], Inf) < 0.65
        expected_dispersion = family isa DeltaGamma ? 3.0 : 0.55
        @test norm(log.(row.fit.dispersion ./ expected_dispersion), Inf) < 0.65

        shortcut = @test_logs (:info, r"chose structured ranks") begin
            fit_gllvm(Y, sources; options..., ranks=rank_zero, family)
        end
        @test shortcut.parameters ≈ row.fit.parameters
    end

    constants = G._delta_rank_amount_constants(DeltaLogNormal(), log(0.14))
    @test G._delta_rank_cell(DeltaLogNormal(), -1.3, -1.3, constants).logdensity > 0
    @test G._delta_rank_cell(DeltaLogNormal(), -Inf, 40.0, constants).logdensity ≈ -40.0
    constants = G._delta_rank_amount_constants(DeltaGamma(), log(9.0))
    @test G._delta_rank_cell(DeltaGamma(), -3.0, -3.0, constants).logdensity > 0

    # A positive derivative in a source variance can be hidden by its log-SD scale.
    latent_tip = SourceCovariance(last(sources).covariance; groups, name=:tip, rank=1, unique=true)
    theta = zeros(5p)
    theta[3p+1:4p] .= -60.0
    objective(t) = (exp(2t[3p+1]) - 0.04)^2
    restart = G._delta_rank_boundary_start(objective, theta, objective(theta),
                                           [first(sources), latent_tip], p)
    @test restart[3p+1] ≈ log(0.05)
    @test all(i -> i == 3p+1 || restart[i] == theta[i], eachindex(theta))
    @test objective(restart) < objective(theta)

    delta = (; options..., ranks, family=DeltaGamma(), iterations=0)
    @test_throws r"predictor=:shared" select_lv(gamma, sources; delta..., predictor=:separate)
    complete_mask = select_lv(gamma, sources; delta..., mask=trues(size(gamma)))
    @test all(row -> row.nobs == length(gamma), complete_mask.attempts)
    @test_throws ArgumentError select_lv(gamma, sources; delta..., mask=ones(Int, size(gamma)))
    incomplete = Matrix{Union{Missing,Float64}}(gamma)
    incomplete[1, 1] = missing
    @test_throws r"marks.*observed" select_lv(incomplete, sources; delta..., mask=trues(size(gamma)))
    @test_throws r"site_groups" select_lv(gamma, sources; delta..., site_groups=nothing)
    different_groups = copy(groups)
    different_groups[1] = sites
    @test_throws r"projections must match" select_lv(gamma, sources; delta..., site_groups=different_groups)
    @test_throws r"logit occurrence" select_lv(gamma, sources; delta..., link=ProbitLink())
    no_diagonal = SourceCovariance(kernel; groups, name=:phy, rank=1)
    @test_throws ArgumentError select_lv(gamma, [no_diagonal, last(sources)]; delta...)

    @testset "Whole-group blocked CV uses only training data" begin
        folds = mod1.(groups, 2)
        training = findall(!=(1), folds)
        held = findall(==(1), folds)
        rank_zero = (phy=[0], tip=[0])
        for (Y, family) in ((lognormal, DeltaLogNormal()), (gamma, DeltaGamma()))
            selected = select_lv(Y, sources; options..., criterion=:blocked_cv, family, folds, ranks=rank_zero)
            @test selected.complete && selected.best.fit !== nothing
            row = only(selected.attempts)
            @test row.status === :ok && length(row.folds) == 2
            @test row.blocked_cv ≈ -sum(fold -> fold.log_score, row.folds)

            log_data = log.(Y)
            geometry = G._delta_rank_sources(sources, groups, length(groups), p)
            cv_point(log_data) = G._delta_rank_cv_point(family, log_data, sources, geometry, training;
                                                       g_tol=1e-6, iterations=500, optimizer=nothing)
            original = cv_point(log_data)
            changed = copy(Y)
            changed[1, first(held)] += 0.47
            perturbed = cv_point(log.(changed))
            @test original.fit.parameters == perturbed.fit.parameters
            @test original.training_loglik == perturbed.training_loglik
            @test original.joint_loglik != perturbed.joint_loglik
            @test original.held_score ≈ row.folds[1].log_score atol=1e-8 rtol=0
        end

        unsupported = copy(gamma)
        unsupported[1, training] .= 0.3 .+ unsupported[1, training]
        failed = select_lv(unsupported, sources; delta..., criterion=:blocked_cv, folds, ranks=rank_zero)
        row = only(failed.attempts)
        @test !failed.complete && failed.best === nothing
        @test row.status === :incomplete && ismissing(row.blocked_cv)
        @test ismissing(row.folds[1].log_score)
        @test occursin("training responses require zeros", row.folds[1].message)
        @test ismissing(row.folds[2].log_score)
        @test occursin("training fold", row.folds[2].message)
        one_failed = select_lv(unsupported, sources; delta..., criterion=:blocked_cv, folds,
                                ranks=rank_zero, iterations=500)
        @test !one_failed.complete && one_failed.best === nothing
        @test ismissing(only(one_failed.attempts).folds[1].log_score)
        @test isfinite(only(one_failed.attempts).folds[2].log_score)
        split_group = copy(folds)
        split_group[1] = 2
        @test_throws r"group .* belongs to more than one fold" select_lv(gamma, sources;
            delta..., criterion=:blocked_cv, folds=split_group)
        @test_throws r"supply one fold label" select_lv(gamma, sources; delta..., criterion=:blocked_cv)
        @test_throws r"fold assignments require" select_lv(gamma, sources; delta..., folds)
    end

    @testset "Measured Delta criteria, scores and ragged gradients" begin
        folds = mod1.(groups, 2)
        training = findall(!=(1), folds)
        held = findall(==(1), folds)
        mask = trues(size(gamma))
        for fold in unique(folds)
            columns = findall(==(fold), folds)
            mask[1, columns[1]] = false
            mask[3, columns[2]] = false
        end
        # Unequal row lengths and a wholly omitted group exercise both count scales.
        mask[1, 4] = false
        mask[:, groups .== 4] .= false
        geometry = G._delta_rank_sources(sources, groups, length(groups), p)
        expanded = [SourceCovariance(s.covariance, s.projection; name=s.name, rank=1, unique=true) for s in sources]
        expanded_geometry = G._delta_rank_sources(expanded, groups, length(groups), p)
        rank_zero = (phy=[0], tip=[0])
        for (Y, family) in ((lognormal, DeltaLogNormal()), (gamma, DeltaGamma()))
            excluded = copy(Y)
            excluded[.!mask] .= -9
            missing_y = Matrix{Union{Missing,Float64}}(Y)
            missing_y[.!mask] .= missing
            selected = select_lv(excluded, sources; options..., ranks=rank_zero, family, mask)
            inferred = select_lv(missing_y, sources; options..., ranks=rank_zero, family, criterion=:bic)
            @test selected.complete && inferred.complete
            @test selected.observation_mask == inferred.observation_mask == mask
            @test selected.best.fit.parameters == inferred.best.fit.parameters
            row = selected.best
            @test row.nobs == count(mask) && row.npar == 4p
            @test row.aic ≈ -2row.loglik + 2row.npar
            @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
            @test row.bic_sites ≈ -2row.loglik + log(sites - 1) * row.npar

            log_data = fill(NaN, size(Y))
            log_data[mask] .= log.(Y[mask])
            observed = G._delta_rank_observed(log_data, mask)
            lift = expanded_geometry.lift[observed.cells, :]
            start = G._delta_rank_start(family, log_data, expanded, geometry.ids; observed)
            fg(t, gradient=nothing) =
                G._delta_rank_fg!(true, gradient, t, family, log_data, expanded_geometry.projected,
                                  expanded, lift, expanded_geometry.kernel_factors; observed)
            gradient = similar(start)
            @test isfinite(fg(start, gradient))
            for j in eachindex(start)
                step = zeros(length(start))
                step[j] = 2e-5
                @test gradient[j] ≈ (fg(start + step) - fg(start - step)) / 4e-5 atol=4e-6
            end

            covariances = G._source_trait_covariances(expanded, p, start[p+1:end-p])
            C = kron(kernel, covariances[1]) + kron(Matrix{Float64}(I, sites, sites), covariances[2])
            row_ids = (groups[observed.units] .- 1) .* p .+ observed.traits
            loading = Matrix(cholesky(Symmetric(C)).L)[row_ids, :]
            beta = start[observed.traits]
            dispersion = exp.(start[length(start)-p .+ observed.traits])
            y = reshape(Y[mask], :, 1)
            native = family isa DeltaGamma ?
                G.delta_gamma_marginal_loglik_laplace(y, loading, beta, beta, dispersion;
                    Λz=loading, hessian=:observed, maxiter=400, tol=1e-9) :
                G.delta_lognormal_marginal_loglik_laplace(y, loading, beta, beta, dispersion;
                    Λz=loading, maxiter=400, tol=1e-9)
            @test -fg(start) ≈ native atol=1e-8 rtol=0

            cv_options = (; options..., criterion=:blocked_cv, folds, family, ranks=rank_zero)
            comparison = select_lv(excluded, sources; cv_options..., mask)
            @test comparison.complete && comparison.best.fit.parameters == row.fit.parameters
            @test comparison.best.blocked_cv ≈ -sum(f -> f.log_score, comparison.best.folds)
            for fold in comparison.best.folds
                held_mask = mask .& reshape(folds .== fold.fold, 1, :)
                train_mask = mask .& .!held_mask
                @test fold.n_train == count(train_mask) && fold.n_held == count(held_mask)
                @test fold.groups_train + fold.groups_held == sites - 1
                @test fold.zeros_train == count(iszero, Y[train_mask])
                @test fold.zeros_held == count(iszero, Y[held_mask])
            end
            shortcut = with_logger(NullLogger()) do
                fit_gllvm(missing_y, sources; cv_options...)
            end
            @test shortcut.parameters == comparison.best.fit.parameters

            controls = (; g_tol=1e-6, iterations=500, optimizer=nothing, mask)
            original = G._delta_rank_cv_point(family, log_data, sources, geometry, training; controls...)
            changed = copy(log_data)
            held_cell = findfirst(mask .& reshape(folds .== 1, 1, :) .& (Y .> 0))
            changed[held_cell] += log(1.7)
            perturbed = G._delta_rank_cv_point(family, changed, sources, geometry, training; controls...)
            @test original.fit.parameters == perturbed.fit.parameters
            @test original.training_loglik == perturbed.training_loglik
            @test abs(original.held_score - perturbed.held_score) > 1e-6
            @test original.held_score == first(comparison.best.folds).log_score
        end

        no_training_zero = copy(mask)
        no_training_zero[1, training] .= no_training_zero[1, training] .& .!iszero.(gamma[1, training])
        failed_options = (; delta..., criterion=:blocked_cv, folds, ranks=rank_zero, mask=no_training_zero)
        failed = select_lv(gamma, sources; failed_options...)
        failed_fold = first(only(failed.attempts).folds)
        @test !failed.complete && failed.best === nothing && ismissing(failed_fold.log_score)
        @test occursin("training responses require zeros", failed_fold.message)
        @test failed_fold.n_train == count(no_training_zero[:, training])
        no_fit = @test_logs (:info, r"no eligible structured rank combination") begin
            fit_gllvm(gamma, sources; failed_options...)
        end
        @test no_fit === nothing

        no_hold = copy(mask)
        no_hold[:, held] .= false
        failed_hold = select_lv(gamma, sources; failed_options..., mask=no_hold)
        failed_hold_fold = first(only(failed_hold.attempts).folds)
        @test !failed_hold.complete && failed_hold.best === nothing && ismissing(failed_hold_fold.log_score)
        @test failed_hold_fold.n_held == failed_hold_fold.groups_held == 0
        @test occursin("no observed held responses", failed_hold_fold.message)
    end

    @testset "Blocked Delta score admits positive held log density" begin
        tiny_groups = [1, 1, 2, 2, 3]
        tiny_sources = [SourceCovariance([0.6^abs(i-j) for i in 1:3, j in 1:3];
                                          groups=tiny_groups, name=:phy, mode=:indep),
                        SourceCovariance(Matrix{Float64}(I, 3, 3);
                                          groups=tiny_groups, name=:tip, mode=:indep)]
        log_data = log.(reshape([0.0, 0.07, 0.0, 0.10, 0.08], 1, :))
        training = 1:4
        log_training = log_data[:, training]
        geometry = G._delta_rank_sources(tiny_sources, tiny_groups, length(tiny_groups), 1)
        train = G._delta_rank_training_geometry(geometry, training, 1)
        for (family, dispersion) in ((DeltaLogNormal(), 0.14), (DeltaGamma(), 30.0))
            theta = log.([0.08, 0.02, 0.02, dispersion])
            train_point = G._delta_rank_point(theta, family, log_training, tiny_sources, train.lift, train.kernel_factors)
            point = G._delta_rank_held_point(theta, family, log_data, tiny_sources, geometry, log_training,
                                             train, train_point.value)
            @test point.held_score > 0
            @test point.held_score ≈ point.joint_loglik - point.training_loglik
        end
    end
end
