using GLLVModels, LinearAlgebra, Logging, Test

@testset "Structured noncanonical binomial log probabilities and derivative signs" begin
    G = GLLVModels
    y = [0, 3, 1, 5, 2, 4, 7, 2, 9, 0]
    trials = collect(2:11)
    # Independent multiprecision log-probabilities and their derivatives.
    points = (
        (ProbitLink(), 0.25, (-30.53121276562602, -9.521028097769955, 41.09428392965966, -2.056983607355069)),
        (ProbitLink(), -10.0, (-1741.01717177007, 333.2370767207629, 32.68830253175334, -0.05895121293984473)),
        (ProbitLink(), 10.0, (-1687.7858866195576, -323.1389834868004, 31.697747909579, 0.05716481254772822)),
        (ProbitLink(), -32.0, (-17025.111166452096, 1057.0292456041934, 32.967960743695598, -0.001990841015366831)),
        (ProbitLink(), -150.0, (-371430.06216460783, 4950.219980448789, 32.99853372429965, -1.954513171660980e-5)),
        (CLogLogLink(), 0.25, (-36.17335900974698, -24.861139929587245, 53.677805765496165, 45.96874900166107)),
        (CLogLogLink(), -32.0, (-1040.3847618031591, 32.999999999999386, 6.142120291310666e-13, 6.142120291310658e-13)),
        (CLogLogLink(), 32.0, (-2.5268147258457666e15, -2.5268147258457822e15, 2.5268147258457822e15, 2.5268147258457822e15)),
        (CLogLogLink(), -6.0, (-182.50497283543526, 32.879797416013923, 0.1201856874072962, 0.1201518942601161)),
    )
    for (link, eta, expected) in points
        terms = G._binomial_rank_cell.(y, trials, eta, Ref(link))
        for (field, value) in zip((:logmass, :score, :weight, :weight_eta), expected)
            @test sum(t -> getproperty(t, field), terms) ≈ value rtol=1e-8 atol=0
        end
        point = G._binomial_rank_loading_value(y, trials, zeros(length(y), 1), fill(eta, length(y)), link)
        @test point.value ≈ first(expected) rtol=2e-14
        @test point.mode_gradient == point.logdet_curvature == 0.0
    end
    @test G._binomial_rank_cell(1, 1, -800.0, CLogLogLink()) ==
        (; logmass=-800.0, score=1.0, weight=0.0, weight_eta=0.0)
    @test G._binomial_rank_cell(1, 1, 1e4, CLogLogLink()) ==
        (; logmass=0.0, score=0.0, weight=0.0, weight_eta=0.0)
    @test G._binomial_rank_cell(0, 1, -1e200, ProbitLink()) ==
        (; logmass=0.0, score=0.0, weight=0.0, weight_eta=0.0)
    rare = G._binomial_rank_cell(1, 1, -500.0, CLogLogLink())
    @test rare.weight ≈ exp(-500) / 2 rtol=1e-14 atol=0
    @test rare.weight_eta ≈ rare.weight rtol=1e-14 atol=0
    certain = G._binomial_rank_cell(1, 1, log(725.0), CLogLogLink())
    @test certain.score > 0 && certain.weight > 0 && certain.weight_eta < 0
    @test G._binomial_rank_loading_value([1], [2], zeros(1, 1), [701.0], CLogLogLink()) === nothing
end

@testset "Structured noncanonical binomial rank selection" begin
    G = GLLVModels
    Y = [0 1 2 0 2 3 3 3 2 1 0 0;
         3 2 0 2 2 1 0 1 0 1 3 2;
         2 3 2 2 1 0 1 0 3 3 1 0]
    trials = [3 4 3 4 3 4 3 4 3 4 3 4;
              4 3 4 3 4 3 4 3 4 3 4 3;
              3 4 4 3 4 3 4 3 4 3 4 3]
    binary = Int.(Y .>= 2)
    p, n = size(Y)
    groups = repeat(1:6; inner=2)
    sources = [SourceCovariance([0.6^abs(i-j) for i in 1:6, j in 1:6]; groups, name=:phy, rank=1, unique=true),
               SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep, common=true)]
    kernels = [s.projection * s.covariance * s.projection' for s in sources]
    projected, lift = G._rank_source_span(sources, kernels, p)
    factors = G._rank_kernel_factors(sources, lift, p)
    design = G._trait_mean_design(p, n)
    family = G.Binomial()
    ranks = (phy=[1], tip=[0])
    for link in (ProbitLink(), CLogLogLink())
        for (data, N) in ((Y, trials), (binary, nothing))
            denominators = N === nothing ? ones(Int, p, n) : N
            selected = select_lv(data, sources; family, link, N, ranks, criterion=:bic, site_groups=groups, iterations=0)
            candidate = only(selected.attempts)
            @test candidate.status === :nonconverged
            @test candidate.nobs == length(data) && candidate.npar == 10
            @test candidate.bic ≈ -2candidate.loglik + log(length(data)) * candidate.npar
            @test candidate.aic ≈ -2candidate.loglik + 2candidate.npar
            fit = candidate.fit
            @test fit.link isa typeof(link)
            @test fit.successes == data && fit.trials == denominators
            @test fit.optimizer_attempts == 1
            @test only(fit.optimizer_diagnostics).mode_gradient <= 1e-10
            @test only(fit.optimizer_diagnostics).logdet_curvature >= 0
            theta = fit.parameters
            @test length(theta) == candidate.npar
            fg(t, gradient=nothing) = G._laplace_rank_fg!(
                true, gradient, t, vec(data), vec(denominators), design, projected, sources, p;
                family, lift, binomial_link=link, kernel_factors=factors)
            @test -fg(theta) ≈ candidate.loglik
            point = theta + 0.2sin.(eachindex(theta))
            grad = similar(theta)
            @test isfinite(fg(point, grad))
            for j in eachindex(point)
                step = zeros(length(point))
                step[j] = 2e-5
                @test grad[j] ≈ (fg(point + step) - fg(point - step)) / 4e-5 atol=1e-6 rtol=1e-6
            end
        end
        @test_throws r"observed success and failure" select_lv(Y, sources; family, link, ranks,
            criterion=:aic, mask=Y .== 0, N=trials)
        @test_throws r"all single trials or all grouped trials" select_lv(binary, sources; family, link, ranks,
            criterion=:aic, N=ifelse.(trials .== 3, 1, trials))
        @test_throws r"integer trials" select_lv(Y, sources; family, link, ranks, criterion=:aic, N=trials .+ 0.5)
    end
    @test_throws r"supports LogitLink, ProbitLink or CLogLogLink" select_lv(Y, sources; family, link=LogLink(),
                                                                          ranks, criterion=:aic, N=trials)
    logit_sources = [SourceCovariance([0.6^abs(i-j) for i in 1:n, j in 1:n]; groups=1:n, name=:phy, rank=1, unique=true),
                     SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip, mode=:indep, common=true)]
    default = select_lv(Y, logit_sources; family, ranks, criterion=:aic, N=trials, iterations=0)
    logit = select_lv(Y, logit_sources; family, ranks, criterion=:aic, N=trials, link=LogitLink(), iterations=0)
    @test only(default.attempts).status === only(logit.attempts).status === :nonconverged
    @test only(default.attempts).loglik == only(logit.attempts).loglik
end

@testset "Structured noncanonical binomial scores use actual training fits" begin
    G = GLLVModels
    groups = repeat(1:8; inner=6)
    folds = repeat(1:4; inner=12)
    n = length(groups)
    training = findall(!=(2), folds)
    held = findfirst(==(2), folds)
    correlated = SourceCovariance([0.65^abs(i-j) for i in 1:8, j in 1:8];
                                   groups, name=:phy, mode=:indep)
    sources = [correlated]
    design = G._trait_mean_design(1, n)
    family = G.Binomial()
    ranks = (phy=[0],)
    levels = [0.30, 0.58, 0.42, 0.78, 0.24, 0.63, 0.50, 0.67]
    grouped_trials = reshape([5 + i % 4 for i in 1:n], 1, :)
    grouped = round.(Int, grouped_trials .* reshape(levels[groups], 1, :) .+
                         reshape([(-1)^i for i in 1:n], 1, :))
    counts = [1, 4, 2, 5, 2, 5, 4, 5]
    single = reshape([Int(mod(i-1, 6) < counts[groups[i]]) for i in 1:n], 1, :)
    for link in (ProbitLink(), CLogLogLink()), (Y, N) in ((grouped, grouped_trials), (single, ones(Int, 1, n)))
        training_fits = G.BinomialRankSourcesFit[]
        function fit_fold(data, trials, candidates, train_design)
            fit = G._fit_laplace_rank_sources(data; N=trials, X=train_design, family,
                                               sources=candidates, binomial_link=link, g_tol=1e-6)
            push!(training_fits, fit)
            return fit
        end
        Y_changed = copy(Y)
        Y_changed[held] += Y[held] == N[held] ? -1 : 1
        evaluate(data, trials, X=design) =
            G._structured_binomial_cv_score(data, trials, X, training, sources, link, fit_fold)
        base = evaluate(Y, N)
        changed_successes = evaluate(Y_changed, N)
        @test all(isfinite, (base, changed_successes)) && max(base, changed_successes) <= 0
        @test abs(base - changed_successes) > 1e-6
        if all(>(1), N)
            N_changed = copy(N)
            N_changed[held] += 2
            changed_trials = evaluate(Y, N_changed)
            @test isfinite(changed_trials) && changed_trials <= 0
            @test abs(base - changed_trials) > 1e-6
        end
        fit = first(training_fits)
        @test all(f -> f.parameters == fit.parameters && f.loglik == fit.loglik, training_fits)
        @test all(f -> f.successes == Y[:, training] && f.trials == N[:, training], training_fits)
        @test fit.converged
        if link isa CLogLogLink
            bad_design = copy(design)
            bad_design[held, 1] = sign(fit.beta[1]) * 1e8
            @test_throws r"joint binomial Laplace likelihood failed" evaluate(Y, N, bad_design)
        end

        public_trials = all(isone, N) ? nothing : N
        options = (; family, link, N=public_trials, ranks, criterion=:blocked_cv, site_groups=groups, folds)
        selected = select_lv(Y, sources; options...)
        @test selected.complete
        @test only(selected.attempts).folds[2].log_score == base
        @test selected.best.fit.link isa typeof(link)
        @test selected.best.fit.successes == Y && selected.best.fit.trials == N
        @test selected.best.blocked_cv ≈ -sum(f -> f.log_score, selected.best.folds)
        fitted = with_logger(NullLogger()) do
            fit_gllvm(Y, sources; options...)
        end
        @test fitted.parameters == selected.best.fit.parameters
        @test fitted.loglik == selected.best.fit.loglik

        mask = trues(size(Y))
        mask[1, [2, 15, 29, 48]] .= false
        omitted_y, omitted_n = copy(Y), copy(N)
        omitted_y[.!mask] .= -9
        omitted_n[.!mask] .= -8
        missing_y = Matrix{Union{Missing,Int}}(Y)
        missing_n = public_trials === nothing ? nothing : Matrix{Union{Missing,Int}}(N)
        if missing_n === nothing
            missing_y[.!mask] .= missing
        else
            missing_y[1, [2, 29]] .= missing
            missing_n[1, [15, 48]] .= missing
            @test_throws r"missing trial count as observed" select_lv(Y, sources; options..., N=missing_n,
                mask=trues(size(Y)))
        end
        measured_n = public_trials === nothing ? nothing : omitted_n
        explicit = select_lv(omitted_y, sources; options..., criterion=:bic_sites, folds=nothing, N=measured_n, mask)
        inferred = select_lv(missing_y, sources; options..., criterion=:bic, folds=nothing, N=missing_n)
        @test explicit.complete && inferred.complete
        @test explicit.observation_mask == inferred.observation_mask == mask
        @test explicit.best.fit.parameters == inferred.best.fit.parameters
        @test explicit.observed_trials == inferred.observed_trials == sum(N[mask])
        @test explicit.observed_successes == inferred.observed_successes == sum(Y[mask])
        @test explicit.best.nobs == count(mask) && explicit.best.npar == 2
        @test explicit.best.bic ≈ -2explicit.best.loglik + log(count(mask)) * explicit.best.npar
        @test explicit.best.bic_sites ≈ -2explicit.best.loglik + log(length(unique(groups))) * explicit.best.npar
        @test explicit.best.fit.successes[mask] == Y[mask] && explicit.best.fit.trials[mask] == N[mask]
        @test all(ismissing, explicit.best.fit.successes[.!mask]) && all(ismissing, explicit.best.fit.trials[.!mask])

        cv = select_lv(omitted_y, sources; options..., N=measured_n, mask)
        @test cv.complete && cv.best.fit.parameters == explicit.best.fit.parameters
        @test cv.best.blocked_cv ≈ -sum(row -> row.log_score, cv.best.folds)
        for row in cv.best.folds
            held_pairs = mask .& reshape(folds .== row.fold, 1, :)
            training_pairs = mask .& .!held_pairs
            @test row.n_train == count(training_pairs) && row.n_held == count(held_pairs)
            @test row.groups_train + row.groups_held == length(unique(groups))
            @test row.trials_train == sum(N[training_pairs]) && row.trials_held == sum(N[held_pairs])
            @test row.successes_train == sum(Y[training_pairs]) && row.successes_held == sum(Y[held_pairs])
        end
        shortcut = with_logger(NullLogger()) do
            fit_gllvm(missing_y, sources; options..., N=missing_n)
        end
        @test shortcut.parameters == cv.best.fit.parameters
        @test isequal(shortcut.successes, cv.best.fit.successes) && isequal(shortcut.trials, cv.best.fit.trials)

        function fit_measured(data, trials, training_mask, candidates, train_design)
            @test data == omitted_y[:, training] && training_mask == mask[:, training]
            @test trials == (measured_n === nothing ? nothing : measured_n[:, training])
            return G._fit_laplace_rank_sources(data; N=trials, X=train_design, family,
                mask=training_mask, sources=candidates, binomial_link=link, g_tol=1e-6)
        end
        function measured_score(data, trials)
            observed = G._masked_canonical_rank_data(family, data, mask, trials; require_both_outcomes=false)
            return G._masked_canonical_cv_point(family, data, trials, mask, observed, design, training, sources,
                                                 fit_measured; binomial_link=link)
        end
        @test mask[held]
        changed_y = copy(omitted_y)
        changed_y[held] = Y_changed[held]
        measured_base = measured_score(omitted_y, measured_n)
        measured_changed = measured_score(changed_y, measured_n)
        @test measured_base.fit.parameters == measured_changed.fit.parameters
        @test measured_base.training_loglik == measured_changed.training_loglik
        @test abs(measured_base.held_score - measured_changed.held_score) > 1e-6
        @test measured_base.held_score == cv.best.folds[2].log_score
        if measured_n !== nothing
            changed_n = copy(measured_n)
            changed_n[held] += 2
            measured_changed_trials = measured_score(omitted_y, changed_n)
            @test measured_base.fit.parameters == measured_changed_trials.fit.parameters
            @test measured_base.training_loglik == measured_changed_trials.training_loglik
            @test abs(measured_base.held_score - measured_changed_trials.held_score) > 1e-6
        end
    end
end

@testset "Structured noncanonical binomial declines a required failed fold" begin
    family = GLLVModels.Binomial()
    groups = repeat(1:4; inner=2)
    folds = repeat(1:2; inner=4)
    source = SourceCovariance([0.5^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    binary = [1 1 1 1 0 0 0 0; 0 1 0 1 0 1 0 1]
    N = [3 4 3 4 3 4 3 4; 4 3 4 3 4 3 4 3]
    grouped = (1 .- binary) .* N
    for link in (ProbitLink(), CLogLogLink()), (Y, trials) in ((binary, nothing), (grouped, N))
        options = (; family, link, ranks=(phy=[0],), criterion=:blocked_cv, N=trials, iterations=0)
        @test_throws r"requires site_groups" select_lv(Y, [source]; options..., folds)
        @test_throws r"more than one fold" select_lv(Y, [source]; options..., site_groups=groups,
                                                     folds=[1, 2, 1, 1, 2, 2, 2, 2])
        result = select_lv(Y, [source]; options..., site_groups=groups, folds)
        row = only(result.attempts)
        @test !result.complete && result.best === nothing && row.status === :incomplete
        @test ismissing(row.blocked_cv)
        @test ismissing(row.folds[1].log_score)
        @test occursin("both successes and failures", row.folds[1].message)
        @test with_logger(NullLogger()) do
            fit_gllvm(Y, [source]; options..., site_groups=groups, folds) === nothing
        end
        mask = trues(size(Y))
        mask[2, 2] = false
        measured = select_lv(Y, [source]; options..., site_groups=groups, folds, mask)
        failed = first(only(measured.attempts).folds)
        @test !measured.complete && measured.best === nothing && ismissing(failed.log_score)
        @test occursin("observed success and failure", failed.message)
        @test failed.n_train == count(mask[:, folds .!= 1])
        @test failed.n_held == count(mask[:, folds .== 1])
        @test with_logger(NullLogger()) do
            fit_gllvm(Y, [source]; options..., site_groups=groups, folds, mask) === nothing
        end
        no_held = copy(mask)
        no_held[:, folds .== 1] .= false
        held_failure = select_lv(Y, [source]; options..., site_groups=groups, folds, mask=no_held)
        fold = first(only(held_failure.attempts).folds)
        @test !held_failure.complete && held_failure.best === nothing && ismissing(fold.log_score)
        @test fold.n_held == fold.trials_held == 0
        @test occursin("no observed held responses", fold.message)
    end
end

@testset "Measured binomial link gradients and source geometry" begin
    G = GLLVModels
    family = G.Binomial()
    Y = [0 1 -9 2 3 1; 3 -9 0 1 0 2]
    N = [3 4 -8 5 3 4; 3 -8 5 3 4 5]
    mask = Y .>= 0
    p, n = size(Y)
    observed = G._masked_canonical_rank_data(family, Y, mask, N)
    full_design = G._trait_mean_design(p, n)
    design = full_design[observed.cells, :]
    theta = [0.15, -0.3, 0.29, -0.38, log(0.31), log(0.24)]
    for groups in (1:n, repeat(1:3; inner=2)), link in (ProbitLink(), CLogLogLink())
        ngroups = length(unique(groups))
        K = [0.45^abs(i-j) for i in 1:ngroups, j in 1:ngroups]
        sources = [SourceCovariance(K; groups, name=:phy, rank=1, unique=true)]
        raw = [s.projection * s.covariance * s.projection' for s in sources]
        projected, lift = G._rank_source_span(sources, raw, p)
        factors = G._rank_kernel_factors(sources, lift, p)
        @test (lift === nothing) == (ngroups == n)
        lift === nothing || (lift = lift[observed.cells, :])
        beta = theta[1:p]
        B = only(G._source_trait_covariances(sources, p, theta[p+1:end]))
        group_factor = kron(Matrix(cholesky(Symmetric(K)).L), Matrix(cholesky(Symmetric(B)).L))
        group_rows = (groups[observed.units] .- 1) .* p .+ observed.traits
        L = group_factor[group_rows, :]
        expected = G._binomial_rank_loading_value(observed.y, observed.trials, L, design * beta, link)
        obj(t, grad=nothing) = G._laplace_rank_fg!(true, grad, t, observed.y, observed.trials,
            design, projected, sources, p; family, lift, binomial_link=link, kernel_factors=factors, observed)
        gradient = similar(theta)
        @test obj(theta, gradient) ≈ -expected.value atol=1e-9 rtol=0
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = 2e-5
            @test gradient[j] ≈ (obj(theta + step) - obj(theta - step)) / 4e-5 atol=1e-6 rtol=1e-6
        end
        fit = (; link, beta, parameters=theta)
        @test G._binomial_rank_cv_point(Y, N, full_design, sources, fit; observed).value ≈ expected.value atol=1e-9
    end

    # Masking the only unit with off-diagonal support leaves two confounded sources.
    groups = 1:4
    iid = Matrix{Float64}(I, 4, 4)
    K = copy(iid)
    K[1, 4] = K[4, 1] = 0.5
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(iid; groups, name=:tip, mode=:indep)]
    for link in (ProbitLink(), CLogLogLink())
        y = [0 1 0 1; 0 0 1 0]
        m = trues(size(y))
        m[1, 4] = false
        result = select_lv(y, sources; family, link, ranks=(phy=[0], tip=[0]),
                           criterion=:bic, mask=m, iterations=0)
        @test !result.complete && result.best === nothing
        @test occursin("source diagonals are confounded", only(result.attempts).message)
    end
end

@testset "Measured Bernoulli saturation uses the fitted link" begin
    G = GLLVModels
    Y = ones(1, 20)
    Y[end] = 0.0
    mask = trues(size(Y))
    mask[1] = false
    groups = repeat(1:10; inner=2)
    sources = [SourceCovariance(Matrix{Float64}(I, 10, 10); groups, mode=:indep)]
    observed = G._masked_canonical_rank_data(G.Binomial(), Y, mask)
    for (link, beta) in ((ProbitLink(), 3.0), (CLogLogLink(), 2.0))
        successes = G._binomial_rank_record_observed(Y, observed.cells, observed.y)
        trials = G._binomial_rank_record_observed(Y, observed.cells, observed.trials)
        fit = G.BinomialRankSourcesFit([beta], [fill(1e-6, 1, 1)], [beta, log(1e-3)],
            -2.0, count(mask), true, 0.0, 0, NamedTuple[], link, successes, trials)
        @test occursin("extreme prevalence with loading or saturation",
                      G._bernoulli_rank_diagnostic(fit, Y, sources, nothing; observed))
    end
end
