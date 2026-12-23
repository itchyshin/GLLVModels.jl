using GLLVModels, LinearAlgebra, Test

@testset "fixed-df Student-t structured rank" begin
    G = GLLVModels
    Y = [0.2 0.55 0.8 1.15 -0.65 -0.23 -0.32 2.8;
         0.8 0.45 -0.46 -0.82 0.61 0.2 -0.9 -0.47;
         0.24 -0.2 0.57 0.66 -0.75 -0.4 0.42 0.71]
    p, n = size(Y)
    groups = repeat(1:4; inner=2)
    family = StudentTFamily(7.0, 0.55)
    phy = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    design = G._trait_mean_design(p, n)
    projected = [source.projection * source.covariance * source.projection' for source in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    θ = G._laplace_rank_start(Y, design, sources; family)
    trials = ones(length(Y))
    fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, vec(Y), trials,
        design, reduced, sources, p; family, lift)
    gradient = similar(θ)
    @test isfinite(fg(θ, gradient))
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 2e-5
        @test gradient[i] ≈ (fg(θ+step) - fg(θ-step)) / 4e-5 atol=4e-6 rtol=4e-6
    end
    fitted = select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family, iterations=0)
    candidate = only(fitted.attempts)
    @test isfinite(candidate.loglik)
    @test candidate.nobs == length(Y)
    @test candidate.npar == 5p
    @test candidate.status === :nonconverged
    @test fitted.best === nothing
    raw = G._fit_laplace_rank_sources(Y; sources, family, iterations=0)
    @test raw.scales ≈ fill(0.55, p)
    @test isfinite(only(raw.optimizer_diagnostics).logdet_change)
    @test only(raw.optimizer_diagnostics).mode_gradient <= 1e-12
    @test only(raw.optimizer_diagnostics).curvature_ratio > 0
    seed = G._student_rank_moment_start(Y, design, sources, projected, θ, family; intercept_only=true)
    @test all(isfinite, seed)
    @test seed[1:p] == vec(G.median(Y; dims=2))
    @test isfinite(fg(seed))
    @test length(seed) == length(θ)
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic,
                                         family=StudentTFamily(1.0))
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:blocked_cv,
                                         family)
end

@testset "Student-t structured likelihood requires resolved signed curvature" begin
    G = GLLVModels
    family = StudentTFamily(7.0, 0.55)
    a = family.ν * family.σ^2
    r = sqrt(3a)
    y = [r, -r]
    w = (family.ν + 1) * (a - r^2) / (a + r^2)^2
    loading_at(δ) = fill(sqrt((1 - δ) / (-2w)), 2, 1)
    score(δ) = G._student_rank_loading_value(family, y, ones(2), loading_at(δ), y, [log(family.σ)])
    regular = score(1e-4)
    @test regular !== nothing
    @test all(<(0), regular.weight)
    @test only(regular.precision) ≈ 1e-4 atol=1e-14
    @test score(1e-12) === nothing
end

@testset "Student-t retry prefers a stationary likelihood" begin
    prefer = GLLVModels._prefer_student_rank_retry
    qualified = (ok=true, value=10.0)
    unresolved = (ok=false, value=8.0)
    @test !prefer(unresolved, qualified)
    @test prefer(qualified, unresolved)
    @test prefer((ok=true, value=9.0), qualified)
    @test !prefer((ok=true, value=11.0), qualified)
    @test prefer(unresolved, (ok=false, value=NaN))
end

@testset "estimated-df Student-t structured rank" begin
    G = GLLVModels
    Y = [0.2 0.55 0.8 1.15 -0.65 -0.23 -0.32 2.8;
         0.8 0.45 -0.46 -0.82 0.61 0.2 -0.9 -0.47;
         0.24 -0.2 0.57 0.66 -0.75 -0.4 0.42 0.71]
    p, n = size(Y)
    groups = repeat(1:4; inner=2)
    phy = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    family = StudentTFamily()
    result = select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family, iterations=0)
    candidate = only(result.attempts)
    @test candidate.nobs == length(Y)
    @test candidate.npar == 6p
    @test candidate.status === :nonconverged
    @test candidate.fit.dfs == fill(3.0, p)
    @test candidate.fit.scales == ones(p)
    @test_throws r"Student-t.*blocked CV" select_lv(Y, sources; ranks=(phy=[0],), criterion=:blocked_cv, family)

    design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    factors = G._rank_kernel_factors(sources, lift, p)
    θ = copy(candidate.fit.parameters)
    θ[end-2p+1:end-p] .= log.([0.55, 0.60, 0.65])
    θ[end-p+1:end] .= log.([0.15, 4.5, 249.0])
    objective(x, g=nothing; family=family) = G._laplace_rank_fg!(true, g, x, vec(Y), ones(length(Y)),
        design, reduced, sources, p; family, lift, kernel_factors=factors)
    gradient = similar(θ)
    @test isfinite(objective(θ, gradient))
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 2e-5
        @test gradient[i] ≈ (objective(θ + step) - objective(θ - step)) / 4e-5 atol=4e-6 rtol=4e-6
    end
    θ[end-p+1:end] .= log(6.0)
    @test objective(θ) ≈ objective(θ[1:end-p]; family=StudentTFamily(7.0)) atol=1e-10

    # Large estimated degrees are a selection diagnostic, not a likelihood cap.
    θ[end] = log(1199.0)
    @test isfinite(objective(θ))
    large = (; scales=ones(p), dfs=[7.0, 7.0, 1200.0])
    @test occursin("Gaussian limit", G._student_rank_diagnostic(large, ones(p), family))
    @test G._student_rank_diagnostic(large, ones(p), StudentTFamily(1200.0)) === nothing
end

@testset "Student-t blocked CV retains unavailable whole-group folds" begin
    groups = repeat(1:4; inner=2)
    folds = repeat(1:2; inner=4)
    Y = [0.2 0.55 0.8 1.15 -0.65 -0.23 -0.32 2.8;
         0.8 0.45 -0.46 -0.82 0.61 0.2 -0.9 -0.47]
    source = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    sources = [source]
    for family in (StudentTFamily(7.0), StudentTFamily())
        args = (; family, ranks=(phy=[0],), criterion=:blocked_cv, site_groups=groups, iterations=0)
        split = repeat(1:2, 4)
        @test_throws r"belongs to more than one fold" select_lv(Y, sources; args..., folds=split)
        missing_y = Matrix{Union{Missing,Float64}}(Y)
        missing_y[1, 1] = missing
        masked = select_lv(missing_y, sources; args..., folds)
        masked_attempt = only(masked.attempts)
        @test !masked.complete && masked.best === nothing
        @test masked_attempt.status === :incomplete
        @test [f.n_train for f in masked_attempt.folds] == [8, 7]
        @test [f.n_held for f in masked_attempt.folds] == [7, 8]
        @test all(f -> ismissing(f.log_score), masked_attempt.folds)
        @test_throws ArgumentError select_lv(Y, sources; args..., folds, N=ones(size(Y)))

        no_trait = copy(missing_y)
        no_trait[1, 1:4] .= missing
        rejected = only(select_lv(no_trait, sources; args..., folds).attempts).folds[2]
        @test ismissing(rejected.log_score)
        @test occursin("requires observations for every trait", rejected.message)

        constant_measured = copy(missing_y)
        constant_measured[1, 2:4] .= 0.5
        rejected = only(select_lv(constant_measured, sources; args..., folds).attempts).folds[2]
        @test ismissing(rejected.log_score)
        @test occursin("constant response", rejected.message)


        result = select_lv(Y, sources; args..., folds)
        attempt = only(result.attempts)
        @test !result.complete && result.best === nothing
        @test attempt.status === :incomplete && ismissing(attempt.blocked_cv)
        @test length(attempt.folds) == 2
        @test all(f -> ismissing(f.log_score) && occursin("training fit did not converge", f.message), attempt.folds)

        constant = copy(Y)
        constant[1, 1:4] .= 0.5
        weak = select_lv(constant, sources; args..., folds)
        rejected = only(weak.attempts).folds[2]
        @test ismissing(rejected.log_score)
        @test occursin("constant response", rejected.message)
        single = select_lv(Y, sources; args..., folds=repeat([1, 2, 2, 2]; inner=2))
        rejected = only(single.attempts).folds[2]
        @test ismissing(rejected.log_score)
        @test occursin("at least two groups", rejected.message)
    end
end

@testset "Student-t blocked CV joint likelihood at fixed training parameters" begin
    G = GLLVModels
    Y = [0.2 -0.7 1.3 0.8 0.25 2.7; 0.8 -0.2 0.45 0.6 -0.5 1.1]
    p, n = size(Y)
    training = 1:4
    held = 5:6
    groups = repeat(1:3; inner=2)
    design = G._trait_mean_design(p, n)
    train_cells = vec(reshape(1:length(Y), size(Y))[:, training])
    kernel = [1.0 0.2 0.0; 0.2 1.0 0.0; 0.0 0.0 1.0]
    crossed = [1.0 0.2 0.35; 0.2 1.0 0.35; 0.35 0.35 1.0]
    tip = SourceCovariance(Matrix{Float64}(I, 3, 3); groups, name=:tip, mode=:indep)
    sources(K) = [SourceCovariance(K; groups, name=:phy, mode=:indep), tip]
    for family in (StudentTFamily(7.0, 0.6), StudentTFamily(nothing, 0.6))
        restricted = G._structured_training_sources(sources(kernel), training)
        raw = G._fit_laplace_rank_sources(Y[:, training]; sources=restricted, X=design[train_cells, :], family, iterations=0)
        # Inject a fixed parameter point to isolate the prediction calculation from optimization.
        point(loglik) = G.LaplaceRankSourcesFit(raw.beta, raw.trait_covariances, raw.parameters, loglik,
            raw.observations, true, 0.0, raw.optimizer_attempts, raw.optimizer_diagnostics,
            raw.sizes, raw.shapes, raw.precisions, raw.nb1_dispersion, raw.gaussian_sd, raw.scales, raw.dfs)
        function training_point(data, train_sources, train_design)
            @test data == Y[:, training]
            @test train_design == design[train_cells, :]
            @test all(a.projection == b.projection for (a, b) in zip(train_sources, restricted))
            @test all(a.covariance[1:2, 1:2] == b.covariance[1:2, 1:2] for (a, b) in zip(train_sources, restricted))
            return point(raw.loglik)
        end
        independent = G._structured_dispersed_cv_score(Y, design, training, sources(kernel), training_point, family)
        held_cells = vec(reshape(1:length(Y), size(Y))[:, held])
        isolated = G._structured_dispersed_cv_point(Y[:, held], design[held_cells, :],
            G._structured_training_sources(sources(kernel), held), point(raw.loglik), family)
        @test independent ≈ isolated.value atol=1e-9
        correlated = G._structured_dispersed_cv_score(Y, design, training, sources(crossed), training_point, family)
        @test abs(correlated - independent) > 1e-4
        changed = copy(Y)
        changed[:, held] .+= 0.7
        perturbed = G._structured_dispersed_cv_score(changed, design, training, sources(crossed), training_point, family)
        @test abs(perturbed - correlated) > 1e-4
        @test_throws r"different likelihoods" G._structured_dispersed_cv_score(Y, design, training,
            sources(kernel), (args...) -> point(raw.loglik + 0.2), family)
    end
end

@testset "Student-t predictive scores reject a demonstrated missed mode" begin
    G = GLLVModels
    # The training block is independent of the held block. The two extreme
    # held responses share a latent direction and make the zero mode local.
    Y = [0.25 -0.25 -20.0 20.0]
    groups = [1, 1, 2, 2]
    source = SourceCovariance(Matrix{Float64}(I, 2, 2); groups, name=:phy, mode=:indep)
    Ytrain = Y[:, 1:2]
    training = G._structured_training_sources([source], 1:2)
    design = ones(4, 1)
    loading = fill(sqrt(30.0), 2, 1)
    yheld = vec(Y[:, 3:4])
    for (family, dispersion) in ((StudentTFamily(4.0), [0.0]), (StudentTFamily(), [0.0, log(3.0)]))
        local_mode = G._student_rank_loading_value(family, yheld, ones(2), loading, yheld, dispersion)
        @test local_mode.mode_gradient <= 1e-12
        @test only(local_mode.precision) ≈ 30 * 0.009071006110512 atol=1e-14
        @test local_mode.value ≈ -24.386523734201837 atol=1e-11
        # The conditional joint at the full anchored step is already higher.
        conditional_joint(location) = sum(r -> G._glm_logpdf(StudentTFamily(4.0), location, 1, r), yheld) - location^2 / 60
        @test conditional_joint(20.0) - conditional_joint(0.0) > 1.4
        @test conditional_joint(-20.0) - conditional_joint(0.0) > 1.4
        fit_point = (; beta=[0.0], parameters=vcat(0.0, log(30.0) / 2, dispersion))
        train = G._structured_dispersed_cv_point(Ytrain, design[1:2, :], training, fit_point, family)
        @test isfinite(train.value)
        @test_throws r"Student-t predictive conditional mode.*higher log joint" G._structured_dispersed_cv_point(
            Y, design, [source], fit_point, family)
        masked_y = hcat(Y, [1000.0])
        mask = [true true true true false]
        masked_source = SourceCovariance(Matrix{Float64}(I, 2, 2);
            groups=[groups; 2], name=:phy, mode=:indep)
        observed = G._masked_canonical_rank_data(family, masked_y, mask)
        @test_throws r"Student-t predictive conditional mode.*higher log joint" G._structured_dispersed_cv_point(
            masked_y, ones(5, 1), [masked_source], fit_point, family; observed)
    end
end

@testset "measured Student-t likelihood gradients and starts" begin
    G = GLLVModels
    Y = [0.2 0.55 0.8 1.15 -0.65 -0.23 -0.32 2.8;
         0.8 0.45 -0.46 -0.82 0.61 0.2 -0.9 -0.47;
         0.24 -0.2 0.57 0.66 -0.75 -0.4 0.42 0.71]
    p, n = size(Y)
    mask = trues(p, n)
    for cell in (CartesianIndex(1, 1), CartesianIndex(3, 2), CartesianIndex(2, 5), CartesianIndex(1, 8))
        mask[cell] = false
    end
    missing_y = Matrix{Union{Missing,Float64}}(Y)
    missing_y[.!mask] .= missing
    contaminated = copy(Y)
    contaminated[.!mask] .= NaN
    design = G._trait_mean_design(p, n)

    for groups in (repeat(1:4; inner=2), 1:n)
        n_groups = length(unique(groups))
        phy = SourceCovariance([0.7^abs(i-j) for i in 1:n_groups, j in 1:n_groups];
                               groups, name=:phy, mode=:indep)
        tip = SourceCovariance(Matrix{Float64}(I, n_groups, n_groups);
                               groups, name=:tip, rank=1, unique=true)
        sources = [phy, tip]
        kernels = [s.projection * s.covariance * s.projection' for s in sources]
        reduced, lift = G._rank_source_span(sources, kernels, p)
        @test (lift === nothing) == allunique(groups)
        factors = G._rank_kernel_factors(sources, lift, p)

        for family in (StudentTFamily(7.0, 0.55), StudentTFamily(nothing, 0.55))
            observed = G._masked_canonical_rank_data(family, contaminated, mask)
            D = design[observed.cells, :]
            gathered_lift = lift === nothing ? nothing : lift[observed.cells, :]
            theta = G._laplace_rank_start(missing_y, D, sources; family, observed)
            if family.ν === nothing
                theta[end-2p+1:end-p] .= log.([0.55, 0.60, 0.65])
                theta[end-p+1:end] .= log.([0.15, 4.5, 249.0])
            else
                theta[end-p+1:end] .= log.([0.55, 0.60, 0.65])
            end
            objective(x, g=nothing) = G._laplace_rank_fg!(true, g, x, observed.y, observed.trials,
                D, reduced, sources, p; family, lift=gathered_lift, kernel_factors=factors, observed)
            gradient = similar(theta)
            @test isfinite(objective(theta, gradient))
            for i in eachindex(theta)
                step = zeros(length(theta))
                step[i] = 2e-5
                @test gradient[i] ≈ (objective(theta + step) - objective(theta - step)) / 4e-5 atol=4e-6 rtol=4e-6
            end

            seed(data) = G._student_rank_moment_start(data, D, sources, kernels, theta, family;
                                                      intercept_only=true, observed)
            @test seed(missing_y) == seed(contaminated)
            @test seed(missing_y)[1:p] == [G.median(Y[i, mask[i, :]]) for i in 1:p]
            @test isfinite(objective(seed(missing_y)))

            options = (; family, site_groups=groups, ranks=(phy=[0], tip=[1]), criterion=:bic, iterations=0)
            candidate(data; kw...) = only(select_lv(data, sources; options..., kw...).attempts)
            a, b = candidate(missing_y), candidate(contaminated; mask)
            @test a.fit.parameters == b.fit.parameters
            @test a.loglik == b.loglik
            @test a.nobs == b.nobs == count(mask)
            @test a.npar == b.npar == (family.ν === nothing ? 6p : 5p)
            @test a.bic ≈ -2a.loglik + a.npar * log(count(mask))
            @test a.bic_sites ≈ -2a.loglik + a.npar * log(n_groups)
            if !allunique(groups)
                smaller_mask = copy(mask)
                smaller_mask[:, groups .== last(groups)] .= false
                fewer = candidate(contaminated; mask=smaller_mask)
                @test fewer.nobs == count(smaller_mask)
                @test fewer.bic_sites ≈ -2fewer.loglik + fewer.npar * log(n_groups - 1)
            end
            @test isfinite(only(a.fit.optimizer_diagnostics).curvature_ratio)
            complete, explicit = candidate(Y), candidate(Y; mask=trues(size(Y)))
            @test complete.fit.parameters == explicit.fit.parameters
            @test complete.loglik == explicit.loglik
            @test complete.nobs == explicit.nobs == length(Y)
            @test_throws r"finite responses" candidate(replace(contaminated, Y[2, 1] => Inf); mask)
            @test_throws r"does not use trial counts" candidate(contaminated; mask, N=ones(p, n))
        end
    end
end

@testset "measured Student-t held densities use only training parameters" begin
    G = GLLVModels
    Y = 0.03 .* [0.2 -0.7 1.3 0.8 0.25 2.7; 0.8 -0.2 0.45 0.6 -0.5 1.1]
    p, n = size(Y)
    training = 1:4
    groups = repeat(1:3; inner=2)
    design = G._trait_mean_design(p, n)
    train_cells = vec(reshape(1:length(Y), size(Y))[:, training])
    source = SourceCovariance([1.0 0.2 0.35; 0.2 1.0 0.35; 0.35 0.35 1.0];
                              groups, name=:phy, mode=:indep)
    sources = [source]
    restricted = G._structured_training_sources(sources, training)
    D_train = design[train_cells, :]
    mask = trues(p, n)
    mask[1, 1] = mask[2, 5] = false
    for family in (StudentTFamily(7.0, 0.07), StudentTFamily(nothing, 0.07))
        obs_train = G._masked_canonical_rank_data(family, Y[:, training], mask[:, training])
        beta = [0.001, -0.005]
        coordinates = log.([0.014, 0.02])
        dispersion = family.ν === nothing ? log.([0.07, 0.06, 4.5, 8.0]) : log.([0.07, 0.06])
        parameters = vcat(beta, coordinates, dispersion)
        fitted_scales = exp.(dispersion[1:p])
        dfs = family.ν === nothing ? 1 .+ exp.(dispersion[p+1:end]) : fill(family.ν, p)
        fixed_point = (; beta, parameters)
        train = G._structured_dispersed_cv_point(Y[:, training], D_train, restricted, fixed_point, family;
                                                 observed=obs_train)
        fitted = G.LaplaceRankSourcesFit(beta, [Matrix(Diagonal(exp.(2 .* coordinates)))], parameters,
            train.value, length(obs_train.y), true, 0.0, 1, [(; start_kind=:initial)],
            Float64[], Float64[], Float64[], Float64[], nothing, fitted_scales, dfs)
        function fit_training(data, trials, measured, candidates, D)
            @test data == Y[:, training]
            @test measured == mask[:, training]
            @test D == D_train
            @test only(candidates).projection == only(restricted).projection
            @test trials === nothing
            return fitted
        end
        score(data) = G._masked_canonical_cv_point(family, data, nothing, mask,
            G._masked_canonical_rank_data(family, data, mask), design, training, sources, fit_training)
        base = score(Y)
        @test base.held_score > 0
        @test base.held_score ≈ base.joint_loglik - base.training_loglik atol=1e-12
        changed = copy(Y)
        changed[1, 6] += 0.10
        perturbed = score(changed)
        @test perturbed.fit.parameters == base.fit.parameters
        @test perturbed.training_loglik == base.training_loglik
        @test abs(perturbed.held_score - base.held_score) > 0.1
        contaminated = copy(Y)
        contaminated[2, 5] = Inf
        @test score(contaminated).held_score == base.held_score
    end
end
